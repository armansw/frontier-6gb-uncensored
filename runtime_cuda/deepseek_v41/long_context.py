"""Bounded scratch for batch-one offloaded DeepSeek text inference."""
import tempfile
import os
from pathlib import Path

import torch


class MappedRows:
    """Ephemeral, unlinked SSD backing. Only populated pages are touched."""
    def __init__(self, x, capacity):
        directory = Path.home() / ".cache" / "violet-kv"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        size = capacity * x.shape[-1] * x.element_size()
        with tempfile.TemporaryFile(dir=directory) as f:
            os.posix_fallocate(f.fileno(), 0, size)
            import mmap
            self.mapping = mmap.mmap(f.fileno(), size)
        self.data = torch.frombuffer(self.mapping, dtype=torch.uint8).view(x.dtype).reshape(1, capacity, -1)

    def append(self, start, x):
        self.data[:, start:start+x.shape[1]].copy_(x)

    def gather(self, rows, device):
        # Float8 has no CPU gather on some PyTorch builds.
        return self.data.view(torch.uint8).index_select(1, rows).to(device).view(self.data.dtype)


def staged_attention(cache, key, idx, device, fp4):
    rows = idx.clamp_min(0).flatten().to("cpu", torch.long)
    packed = cache[key].gather(rows, device)
    scales = cache[key+".scales"].gather(rows, device) if fp4 else None
    local = torch.arange(rows.numel(), device=device, dtype=idx.dtype).reshape_as(idx)
    return (packed, scales), local.masked_fill_(idx < 0, -1)


def tiled_scores(o, q, keys, w, dtype):
    # Reduce heads before advancing to the next key tile. Keep the original
    # candidate masks and global top-k across the complete sequence.
    length = keys.shape[1]
    out = None
    for j in range(0, length, 16384):
        k = keys[:, None, j:j+16384].float()
        for i in range(0, q.shape[1], 8):
            dots = o.dot(q[:, i:i+8].float(), k)
            part = (dots.to(dtype).clamp_min_(0) * w[:, i:i+8, :, None]).sum(2)
            if out is None:
                out = part.new_empty((*q.shape[:2], length))
            out[:, i:i+8, j:j+16384] = part
            del dots
    return out

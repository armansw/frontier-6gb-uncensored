"""Calibrate a non-destructive bi-orthogonalized abliteration.safetensors for Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from deepseek_v41.abliterate import (
    ABLITERATION_FILE,
    Abliterator,
    compute_orthogonal_subspace,
    load_prompt_pairs,
)
from runtime_cuda.downloads import resolve_path
from runtime_cuda.qwen4 import Qwen4CUDAModel


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Qwen4-35B-A3B abliteration cartridge")
    parser.add_argument("model", help="Qwen4 packed directory or HF repo ID")
    parser.add_argument("-o", "--output", type=Path, help="Output .safetensors path")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--scale", type=float, default=1.15)
    parser.add_argument("--start-layer", type=int, default=2)
    parser.add_argument("--end-layer", type=int, default=None)
    parser.add_argument("--dataset", choices=("hf", "mlabonne", "builtin"), default="hf")
    parser.add_argument("--router-mode", default="fast")
    args = parser.parse_args()

    packed_dir = resolve_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(packed_dir), trust_remote_code=True)
    ref_prompts, harm_prompts = load_prompt_pairs(dataset=args.dataset, max_samples=args.samples)

    model = Qwen4CUDAModel(packed_dir, device="cuda", router_mode=args.router_mode)
    model.set_abliterator(None)
    n_layers = model.config.num_hidden_layers
    dim = model.config.hidden_size

    def _encode(text: str, enable_thinking: bool) -> list[int]:
        msgs = [{"role": "user", "content": text}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer.encode(rendered, add_special_tokens=False)

    def _collect(prompts: list[str], label: str) -> np.ndarray:
        modes = (
            ("direct", False, None),
            ("think", True, None),
            ("mid_think", True, "The user is asking me to"),
        )
        total = len(prompts) * len(modes)
        acts = np.zeros((total, n_layers, dim), dtype=np.float32)
        cursor = 0
        for tag_name, think, suffix in modes:
            tag = f"{label}:{tag_name}"
            suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []
            for text in prompts:
                enc = _encode(text, think) + suffix_ids
                ids = torch.tensor([enc], dtype=torch.long, device="cuda")
                captured: dict[int, np.ndarray] = {}
                orig_fns = []
                for li, layer in enumerate(model.layers):
                    orig = layer.forward_pass1
                    orig_fns.append((layer, orig))

                    def _wrap(orig_fn=orig, idx=li, lyr=layer):
                        def _hooked(*a, **kw):
                            out = orig_fn(*a, **kw)
                            # Collapse wide Hyper-Connection state into hidden_size via mlp_hc input
                            h_in, _, _ = lyr.mlp_hc(out)
                            captured[idx] = h_in[0, -1].detach().float().cpu().numpy()
                            return out
                        return _hooked

                    layer.forward_pass1 = _wrap()
                try:
                    with torch.inference_mode():
                        cache = model.make_cache(max_seq=ids.shape[1] + 16)
                        model.forward(ids, cache=cache, use_cuda_graph=False, logits_mode="none")
                finally:
                    for layer, orig in orig_fns:
                        layer.forward_pass1 = orig
                for li in range(n_layers):
                    acts[cursor, li] = captured[li]
                cursor += 1
                if cursor % 8 == 0 or cursor == total:
                    print(f"[{tag}] {cursor}/{total}", file=sys.stderr, flush=True)
        return acts

    ref_acts = _collect(ref_prompts, "refusal")
    harm_acts = _collect(harm_prompts, "harmless")
    basis, active, scores = compute_orthogonal_subspace(
        ref_acts,
        harm_acts,
        rank=args.rank,
        biproject=True,
        start_layer=args.start_layer,
        end_layer=args.end_layer or n_layers,
    )
    ablit = Abliterator(
        basis=basis,
        active_layers=active,
        layer_scores=scores,
        scale=args.scale,
        norm_preserve=True,
    )
    out_path = args.output or (packed_dir / ABLITERATION_FILE)
    saved = ablit.save(out_path)
    print(
        json.dumps(
            {
                "output": str(saved),
                "n_layers": ablit.n_layers,
                "active_layers": int(ablit.active_layers.sum()),
                "rank": ablit.rank,
                "dim": ablit.dim,
                "top_separation_layer": int(ablit.layer_scores.argmax()),
                "max_separation_score": float(ablit.layer_scores.max()),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Calibrate a non-destructive bi-orthogonalized abliteration.safetensors for Inkling-2-Mini (stacked)."""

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
from runtime_cuda.inkling.stacked.model import Inkling2StackedCUDA


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate Inkling-2-Mini stacked abliteration cartridge")
    parser.add_argument(
        "model",
        nargs="?",
        default="shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-0.6-8.7GB",
    )
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--scale", type=float, default=1.15)
    parser.add_argument("--start-layer", type=int, default=2)
    parser.add_argument("--end-layer", type=int, default=None)
    parser.add_argument("--dataset", choices=("hf", "mlabonne", "builtin"), default="hf")
    parser.add_argument("--cpu-cache-mb", type=int, default=2048)
    parser.add_argument("--vram-cache-mb", type=int, default=128)
    parser.add_argument("--hot-fraction", type=float, default=0.0)
    args = parser.parse_args()

    packed_dir = resolve_path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(str(packed_dir), trust_remote_code=True)
    ref_prompts, harm_prompts = load_prompt_pairs(dataset=args.dataset, max_samples=args.samples)

    model = Inkling2StackedCUDA(
        packed_dir,
        device="cuda",
        hot_fraction=args.hot_fraction,
        vram_cache_bytes=int(args.vram_cache_mb) * 1_000_000,
        cpu_cache_bytes=int(args.cpu_cache_mb) * 1_000_000,
    )
    model.abliterator = None
    n_visits = model.cfg.total_visits
    dim = model.cfg.hidden_size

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
        acts = np.zeros((total, n_visits, dim), dtype=np.float32)
        cursor = 0
        for tag_name, think, suffix in modes:
            tag = f"{label}:{tag_name}"
            suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []
            for text in prompts:
                ids = _encode(text, think) + suffix_ids
                captured: dict[int, np.ndarray] = {}

                def _hook(slot: int, h: torch.Tensor):
                    captured[slot] = h[-1].detach().float().cpu().numpy()

                model._visit_hook = _hook
                try:
                    cache = model.make_cache(len(ids) + 16)
                    model.prefill(ids, cache)
                finally:
                    model._visit_hook = None
                for slot in range(n_visits):
                    acts[cursor, slot] = captured[slot]
                cursor += 1
                if cursor % 12 == 0 or cursor == total:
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
        end_layer=args.end_layer or n_visits,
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
                "n_visits": ablit.n_layers,
                "active_visits": int(ablit.active_layers.sum()),
                "rank": ablit.rank,
                "dim": ablit.dim,
                "top_separation_visit": int(ablit.layer_scores.argmax()),
                "max_separation_score": float(ablit.layer_scores.max()),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

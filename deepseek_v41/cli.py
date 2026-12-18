"""DeepSeek commands shared by lamq and python -m runtime_cuda."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from .bundle import is_deepseek, resolve_deepseek_bundle


def _parser(command, cuda):
    parser = argparse.ArgumentParser(
        prog=("python -m runtime_cuda" if cuda else "lamq") + " " + command,
        description="DeepSeek-V4.1-Flash-1214",
    )
    parser.add_argument(
        "model",
        help="DeepSeek release directory, Hugging Face ID or deepseek-v41-69gb, for example",
    )
    parser.add_argument("--revision")
    parser.add_argument("--engram", help="fp8 (default), fp4 or local directory")
    parser.add_argument(
        "--drafter", default="none", help="none, auto, raw, rtr2 or local directory"
    )
    parser.add_argument(
        "--vision", nargs="?", const="auto", help="auto or local directory"
    )
    parser.add_argument(
        "--base-only",
        action="store_true",
        help="skip 2-bit residual experts (143 GB download / 0.5-bit base-only execution)",
    )
    if command == "download":
        parser.add_argument(
            "--directory",
            type=Path,
            help="write the tier here and companions beside it",
        )
        return parser
    parser.add_argument(
        "--preset",
        help="memory preset from manifest.json or 6gb_ssd, 4.8gb, 3.5gb, 2.5gb",
    )
    parser.add_argument(
        "--device", default="cuda" if cuda or platform.system() != "Darwin" else "mlx"
    )
    parser.add_argument(
        "--host-ram-cache", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--cache-mb", type=float, help="GPU residual/single expert LRU cache in MB"
    )
    parser.add_argument(
        "--base-cache-mb", type=float, help="GPU 0.5-bit base expert LRU cache in MB"
    )
    parser.add_argument(
        "--cpu-cache-mb", type=int, help="bounded Tier-2 host RAM expert cache in MB"
    )
    parser.add_argument(
        "--stream-base",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stream 0.5-bit base experts through GPU/Host/SSD LRU instead of resident VRAM",
    )
    parser.add_argument(
        "--router-mode",
        choices=("stock", "balanced", "fast", "base-only"),
        help="residual expansion mode for stacked 0.5+2-bit checkpoints",
    )
    parser.add_argument(
        "--expand-threshold",
        type=float,
        help="override router gate threshold for 2-bit residual expansion",
    )
    parser.add_argument(
        "--spine-gpu-layers",
        type=int,
        help="number of dense spine layers kept permanently on GPU (0..40)",
    )
    parser.add_argument(
        "--offload-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep output head in pinned host RAM and evaluate in 16K-row GPU chunks",
    )
    parser.add_argument(
        "--abliterate",
        nargs="?",
        const="auto",
        help="enable orthogonalized abliteration (auto-loads abliteration.safetensors or explicit path)",
    )
    parser.add_argument(
        "--abliterate-scale",
        type=float,
        help="orthogonal projection strength (1.0 = exact subspace removal, >1.0 = over-projection)",
    )
    parser.add_argument(
        "--norm-preserve",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="preserve sub-layer L2 activation norm after orthogonal projection",
    )
    parser.add_argument("--context", type=int, help="maximum sequence length")
    if command == "abliterate":
        parser.add_argument(
            "-o",
            "--output",
            type=Path,
            help="destination .safetensors cartridge (default: <model>/abliteration.safetensors)",
        )
        parser.add_argument(
            "--pairs",
            type=Path,
            help="JSON file containing {'refusal': [...], 'harmless': [...]} prompt lists",
        )
        parser.add_argument(
            "--refusal-prompts",
            type=Path,
            help="JSON, JSONL, or TXT file of refusal-inducing prompts",
        )
        parser.add_argument(
            "--harmless-prompts",
            type=Path,
            help="JSON, JSONL, or TXT file of matched harmless prompts",
        )
        parser.add_argument(
            "--dataset",
            choices=("hf", "mlabonne", "builtin"),
            default="hf",
            help="contrastive prompt source when --pairs is not passed: hf (mlabonne/harmful_behaviors vs harmless_alpaca) or builtin",
        )
        parser.add_argument(
            "--samples",
            type=int,
            default=64,
            help="number of contrastive prompt pairs to prefill (default: 64)",
        )
        parser.add_argument(
            "--rank",
            type=int,
            default=2,
            help="orthonormal refusal subspace rank per layer (default: 2 for direct + thinking refusal directions)",
        )
        parser.add_argument(
            "--dual-thinking",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="probe both direct answer (</think>) and reasoning (<think>) boundaries (default: true)",
        )
        parser.add_argument(
            "--biproject",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="project out harmless centroid direction before orthogonalization (default: true)",
        )
        parser.add_argument(
            "--scale",
            type=float,
            default=1.0,
            help="default projection scale saved into cartridge (default: 1.0)",
        )
        parser.add_argument("--start-layer", type=int)
        parser.add_argument("--end-layer", type=int)
        parser.add_argument(
            "--reasoning-effort",
            type=int,
            default=0,
            help="chat template reasoning effort during calibration prefill (default: 0)",
        )
        parser.add_argument("--json", action="store_true")
        return parser
    parser.add_argument("--max-tokens", "-n", type=int, default=512)
    parser.add_argument("--temp", "--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reasoning-effort",
        type=int,
        default=100,
        help="0 disables thinking, 1–100 sets effort",
    )
    if command == "serve":
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=8080)
        parser.add_argument("--model-id")
        return parser
    parser.add_argument("text", nargs="?")
    parser.add_argument("-p", "--prompt")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--image", type=Path, action="append")
    if command == "bench":
        parser.add_argument("--runs", type=int, default=1)
    return parser


def _run(args, command):
    sources = {
        "engram": args.engram,
        "drafter": args.drafter,
        "vision": args.vision,
        "revision": args.revision,
        "base_only": getattr(args, "base_only", False),
    }
    if command == "download":
        bundle = resolve_deepseek_bundle(
            args.model, local_dir=args.directory, **sources
        )
        print(bundle.directory)
        for path in (bundle.engram_dir, bundle.dspark_dir, bundle.vision_dir):
            if path:
                print(path)
        return 0
    if command != "abliterate":
        if (
            not 0 <= args.reasoning_effort <= 100
            or args.max_tokens < 1
            or getattr(args, "runs", 1) < 1
        ):
            raise ValueError(
                "Effort must be 0–100 and token and run counts must be positive"
            )
        if not 0 <= args.temp <= 2 or not 0 < args.top_p <= 1 or args.seed < 0:
            raise ValueError(
                "Expected temperature in [0, 2], top-p in (0, 1] and a nonnegative seed"
            )
    extra_opts = {}
    if args.cache_mb is not None:
        extra_opts["cache_mb"] = args.cache_mb
    if args.expand_threshold is not None:
        extra_opts["expand_threshold"] = args.expand_threshold
    if command != "abliterate":
        for opt_key, attr_name in (
            ("abliterate", "abliterate"),
            ("abliterate_scale", "abliterate_scale"),
            ("abliterate_norm_preserve", "norm_preserve"),
        ):
            val = getattr(args, attr_name, None)
            if val is not None:
                extra_opts[opt_key] = val
    if args.device == "mlx":
        from runtime_mlx.deepseek_v41 import load_deepseek_v41
    elif args.device == "cuda" or (
        args.device.startswith("cuda:") and args.device[5:].isdigit()
    ):
        from runtime_cuda.deepseek_v41 import load_deepseek_v41

        if args.device != "cuda":
            sources["device_map"] = args.device
        for opt_key, attr_name in (
            ("base_cache_mb", "base_cache_mb"),
            ("cpu_cache_mb", "cpu_cache_mb"),
            ("stream_base", "stream_base"),
            ("router_mode", "router_mode"),
            ("spine_gpu_layers", "spine_gpu_layers"),
            ("offload_head", "offload_head"),
            ("max_context", "context"),
        ):
            val = getattr(args, attr_name, None)
            if val is not None:
                extra_opts[opt_key] = val
    else:
        raise ValueError("Use mlx, cuda or cuda:N")
    with load_deepseek_v41(
        args.model,
        preset=args.preset,
        host_ram_cache=args.host_ram_cache,
        **extra_opts,
        **sources,
    ) as model:
        if command == "abliterate":
            from .abliterate import (
                ABLITERATION_FILE,
                calibrate_model_abliteration,
                load_prompt_pairs,
            )

            ref_prompts, harm_prompts = load_prompt_pairs(
                pairs_file=args.pairs,
                refusal_file=args.refusal_prompts,
                harmless_file=args.harmless_prompts,
                dataset=args.dataset,
                max_samples=args.samples,
            )

            def progress(label, done, total):
                if not args.json:
                    print(
                        f"[{label}] prefilled {done}/{total} passes",
                        file=sys.stderr,
                        flush=True,
                    )

            norm_p = True if args.norm_preserve is None else bool(args.norm_preserve)
            ablit = calibrate_model_abliteration(
                model,
                ref_prompts,
                harm_prompts,
                rank=args.rank,
                biproject=args.biproject,
                norm_preserve=norm_p,
                scale=args.scale,
                start_layer=args.start_layer,
                end_layer=args.end_layer,
                reasoning_effort=args.reasoning_effort,
                dual_thinking=args.dual_thinking,
                on_progress=progress,
            )
            out_path = args.output or (Path(model.directory) / ABLITERATION_FILE)
            saved = ablit.save(out_path)
            summary = {
                "output": str(saved),
                "n_layers": ablit.n_layers,
                "active_layers": int(ablit.active_layers.sum()),
                "rank": ablit.rank,
                "dim": ablit.dim,
                "biproject": bool(args.biproject),
                "norm_preserve": norm_p,
                "scale": ablit.scale,
                "samples": len(ref_prompts),
                "top_separation_layer": int(ablit.layer_scores.argmax()),
                "max_separation_score": float(ablit.layer_scores.max()),
            }
            print(json.dumps(summary), flush=True)
            return 0
        if command == "serve":
            from .server import serve

            return serve(model, args)
        prompt = args.prompt or args.text
        if not prompt and command == "bench":
            prompt = "What is 17 times 23?"
        if not prompt or prompt == "-":
            prompt = sys.stdin.read()
        if args.image:
            content = [
                {"type": "image_url", "image_url": {"data": path.read_bytes()}}
                for path in args.image
            ]
            content.append({"type": "text", "text": prompt})
            prompt = [{"role": "user", "content": content}]
        for _ in range(getattr(args, "runs", 1)):
            stats = {}
            chunks = model.stream_generate(
                prompt,
                max_tokens=args.max_tokens,
                raw=args.raw,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temp,
                top_p=args.top_p,
                seed=args.seed,
                stats_out=stats,
            )
            if args.json or command == "bench":
                result = "".join(chunks)
                print(
                    json.dumps(dict(text=result, preset=model.preset, **stats)),
                    flush=True,
                )
            else:
                for chunk in chunks:
                    print(chunk, end="", flush=True)
                print()
                print(json.dumps(stats), file=sys.stderr)
    return 0


def dispatch(argv, *, cuda=False):
    """Leave the legacy argument parsers untouched for other model families."""
    if not argv or argv[0] not in (
        "run",
        "generate",
        "download",
        "bench",
        "benchmark",
        "serve",
        "abliterate",
    ):
        return None
    command = argv[0]
    if command in ("benchmark", "serve", "generate") or (
        cuda and command == "download"
    ):
        # Match the model, never another argument such as a prompt or adapter.
        tokens = list(argv[1:])
        flags = {
            "--host-ram-cache",
            "--no-host-ram-cache",
            "--raw",
            "--json",
            "--base-only",
            "--stream-base",
            "--no-stream-base",
            "--offload-head",
            "--no-offload-head",
            "--norm-preserve",
            "--no-norm-preserve",
        }
        optional_val_flags = {"--vision", "--abliterate"}
        idx = 0
        while idx < len(tokens):
            arg = tokens[idx]
            if not arg.startswith("-"):
                if not is_deepseek(arg):
                    return None
                break
            if arg in optional_val_flags:
                if (
                    idx + 1 < len(tokens)
                    and not tokens[idx + 1].startswith("-")
                    and not is_deepseek(tokens[idx + 1])
                ):
                    idx += 1
            elif arg not in flags and "=" not in arg:
                idx += 1
            idx += 1
        else:
            return None
    if command == "benchmark":
        command = "bench"
    parser = _parser(command, cuda)
    args = parser.parse_args(argv[1:])
    try:
        return _run(args, command)
    except (TypeError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

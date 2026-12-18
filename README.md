# Frontier-6GB-Uncensored — DeepSeek-V4.1 (749B), Qwen4-35B & Inkling-2-Mini on 6 GB GPUs + NVMe SSD

Run **[`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (**~749B total parameters**: 552B 40-layer 384-expert MoE transformer + 197B Layer-1/14 Engram n-gram tables; 510.3 GB raw FP8/MXFP4) locally on **consumer 4 GB–8 GB NVIDIA RTX 40-series & 50-series GPUs** (verified down to **1.88 GiB–3.89 GiB peak VRAM** on a **6 GB NVIDIA GeForce RTX 4050 Laptop GPU**) by streaming pre-quantized `0.5 + 2.0 bit` rotated row-trellis experts through a 3-tier `GPU VRAM → Bounded Host RAM → NVMe SSD` hierarchy — plus **exact algebraic norm-preserving weight-orthogonalized abliteration** (`lamq abliterate` / `--abliterate`) in a `< 2 MB` `.safetensors` cartridge with zero re-quantization.

---

## Credits & Inspiration

This repository builds directly upon — and is inspired by — the incredible quantization compiler, rotated row-trellis (`rtr`) format, and published checkpoints created by **[ShinMegamiBoson](https://github.com/ShinMegamiBoson)** in **[`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant)** ([lookatmyquant.com](https://lookatmyquant.com/), MIT License):

- **Quantization Compiler & Pre-Quantized Checkpoints:** **[ShinMegamiBoson / LookAtMyQuant](https://github.com/ShinMegamiBoson/lookatmyquant)** and the **[DeepSeek-V4.1-Flash-1214 LookAtMyQuant Collection on Hugging Face](https://huggingface.co/collections/shinmegamiboson/deepseek-v41-flash-1214-lookatmyquant-6b20be2de33cc9d1f2403d3e)** (`69-175GB` stacked `0.5 + 2.0 bit`, `27-177GB` `2.0–3.5 bit` trellis, `engram-fp4`, `dspark`, `vision`). Just as ShinMegamiBoson brought `Qwen4-35B-A3B` and `Inkling-2-Mini` down to 3.5–6 GB GPU + SSD splits, this repo extends the `deepseek_v41` CUDA runtime so **DeepSeek-V4.1-Flash-1214** (previously requiring **27–69 GB GPU VRAM + 183–243 GB Host RAM** on H100 / RTX 5090) runs on **6 GB consumer laptops & desktops**.
- **Base Model Architecture:** **[DeepSeek-AI (`deepseek-ai/DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (MIT License).
- **Orthogonalized Abliteration Formulation:** Inspired by **[Arditi et al. (2024), *"Refusal in Language Models Is Mediated by a Single Direction"*](https://arxiv.org/abs/2406.11717)**, **FailSpy's `abliterator`**, and **Heretic bi-orthogonalized norm-preserving projection**, extended via exact MoE residual-write linearity to packed trellis checkpoints.

---

## What This Release Adds Over Upstream

1. **Ada Lovelace (`SM 8.9`, RTX 4050 / 4060 / 4070 / 4080 / 4090) Fused Triton Kernels:** Unlocks packed `rtr0p5`, `rtr2`, `rtr4`, `lm6`, FP8, and sparse-attention Triton kernels on RTX 40-series GPUs (upstream gated fused kernels to Hopper/Blackwell `SM >= 9.0`).
2. **Streamed `0.5-bit` Base Experts + 3-Tier Cache (`GPU VRAM LRU` → `Bounded Host-RAM LRU` → `QD=8 NVMe SSD`):**
   - Upstream `stacked_cond` (`deepseek-v41-69gb`) pinned all `34.27 GB` of `0.5-bit` base experts in GPU VRAM and preloaded `136–173 GB` into Host RAM.
   - Here, **both** `0.5-bit` base experts (`2.23 MB`/expert) and conditional `2.0-bit` residuals (`8.87 MB`/expert) stream through separate GPU VRAM LRUs (`--base-cache-mb`, `--cache-mb`), backed by a byte-bounded Tier-2 Host-RAM LRU (`--cpu-cache-mb`, auto-capped to 55% of physical RAM) and an 8-worker parallel `os.pread` NVMe reader with an 8-slot pinned CUDA DMA staging ring.
3. **Async Double-Buffered Dense Spine Offloading & Chunked `lm6` Output Head:**
   - `--spine-gpu-layers N` keeps `N` of 40 dense `rtr4` spine layers resident on GPU and overlaps PCIe H2D transfers of layers `N..39` on a dedicated CUDA copy stream with compute & SSD reads.
   - `--offload-head` keeps the `497 MB` `lm6` vocabulary head in pinned Host RAM and evaluates logits in `16,384`-row (`~60 MiB`) GPU chunks with bit-exact parity.
4. **Switchable Router Speed Modes & Optional `143 GB` Half-Size `--base-only` Download:**
   - Switch live between `--router-mode stock | balanced | fast | base-only` to trade `2.0-bit` residual SSD reads for speed, or pass `--base-only` to `lamq download` to skip downloading the `136.2 GB` residual files (`~143 GB` total SSD footprint instead of `~279 GB`, with full SHA-256 verification on all downloaded files).
5. **Exact Algebraic Weight-Orthogonalized Abliteration (`lamq abliterate` & `--abliterate`):**
   - By linearity across all routed + shared MoE experts,
     $$\sum_{e \in \text{Top-6}} g_e \left((I - R_l^\top R_l) W_{2,e}\right) u_e + \left((I - R_l^\top R_l) W_{2,\text{shared}}\right) u_s \equiv (I - R_l^\top R_l) v_{\text{ffn}}$$
     applying a bi-orthogonalized, norm-preserving rank-$k$ projection to each layer's `v_attn` and `v_ffn` residual writes is **algebraically identical** to orthogonalizing all **15,360 MoE `w2` matrices + 40 `attn.wo_b` matrices**, stored in a **`~0.8–1.6 MB` `abliteration.safetensors` cartridge** (`0` second-pass quantization loss, `< 2 MB` VRAM, `< 0.03 ms`/token, toggleable at runtime on the exact same download).

---

## Measured Peak VRAM on NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, SM 8.9)

Measured on a full-dimension 40-layer (`dim=5120, moe_inter_dim=2304, vocab_size=129280`, `4,441 MiB` packed dense spine + `2.23 MB`/`8.87 MB` SSD expert records + `fp4` Engram + `1.32 GB` `embed.bin`) DeepSeek-V4.1 workload:

| Preset | Spine GPU Layers | Output Head | Default GPU Expert LRU | Default Host-RAM Cache | Loaded VRAM | Peak Allocated VRAM |
|---|---:|---|---:|---:|---:|---:|
| **`2.5gb`** | `10 / 40` + async double-buffer | Pinned host, chunked GPU | `192 MB` base + `128 MB` res | `12,288 MB` (capped to 55% RAM) | `1,153 MiB` | **`1,877 MiB` (`1.83 GiB`)** |
| **`3.5gb`** | `20 / 40` + async double-buffer | Pinned host, chunked GPU | `256 MB` base + `128 MB` res | `14,336 MB` (capped to 55% RAM) | `2,295 MiB` | **`2,756 MiB` (`2.69 GiB`)** |
| **`4.8gb`** *(recommended for 6 GB)* | `32 / 40` + async double-buffer | Pinned host, chunked GPU | `384 MB` base + `256 MB` res | `16,384 MB` (capped to 55% RAM) | `3,306 MiB` | **`3,885 MiB` (`3.79 GiB`)** |
| **`6gb_ssd`** | `40 / 40` (all resident) | Pinned host, chunked GPU | `512 MB` base + `256 MB` res | `16,384 MB` (capped to 55% RAM) | ~`4,310 MiB` | ~**`4,900 MiB` (`4.79 GiB`)** |

---

## Installation

Requires Python 3.11+, an NVIDIA Ada Lovelace (`SM 8.9`, RTX 40-series) or newer GPU with CUDA + PyTorch + Triton (`>= 3.2`), 16–32+ GB system RAM, and an NVMe SSD (`~143 GB` for `--base-only` or `~279 GB` for full `0.5 + 2.0 bit` stacked):

```bash
git clone https://github.com/armansw/frontier-6gb-uncensored.git
cd frontier-6gb-uncensored
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[cuda]'
```

Or install directly via `pip`:

```bash
pip install "lookatmyquant[cuda] @ git+https://github.com/armansw/frontier-6gb-uncensored.git"
```

---

## Quick Start: Download & Run on a 6 GB GPU

### Option A — Full `0.5 + 2.0 bit` Stacked Edition (`~279 GB` on NVMe SSD)
Downloads [`DeepSeek-V4.1-Flash-1214-LookAtMyQuant-69-175GB`](https://huggingface.co/shinmegamiboson/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-69-175GB) (`175 GB`) + [`engram-fp4`](https://huggingface.co/shinmegamiboson/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-engram-fp4) (`104.5 GB`) with SHA-256 verification. Supports `--router-mode stock` (`90.2%` reasoning-token agreement), `balanced`, `fast`, or `base-only`:

```bash
lamq download deepseek-v41-6gb --directory ./models/deepseek-v41-6gb --engram fp4

# Single prompt on a 6 GB GPU
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq run ./models/deepseek-v41-6gb \
    --device cuda --preset 4.8gb --engram fp4 \
    --router-mode fast --cpu-cache-mb 16384 \
    -p "Solve x^3 - 6x^2 + 11x - 6 = 0."

# OpenAI-compatible local server (/v1/chat/completions) — uncensored out of the box!
# Uses bundled cartridges/deepseek-v41-abliteration.safetensors automatically (zero calibration wait)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq serve ./models/deepseek-v41-6gb \
    --device cuda --preset 3.5gb --engram fp4 --drafter rtr2 --no-offload-head \
    --spine-gpu-layers 14 --router-mode stock --cpu-cache-mb 10240 \
    --abliterate --abliterate-scale 1.15 --port 8080
```

> **Pre-calibrated Uncensored Cartridges Included (`cartridges/` — `6.1 MB` total):** This repository bundles ready-to-use, **rank-4, norm-preserving positive-only signed abliteration cartridges** calibrated across all **3 refusal surfaces (`direct` + `think` + `mid_think`)** on `mlabonne/harmful_behaviors` vs `harmless_alpaca`:
>
> | Model | Cartridge File | Active Layers / Visits | Rank | Top Layer | Max Separation | Size |
> |---|---|---:|---:|---:|---:|---:|
> | **DeepSeek-V4.1 (749B)** | `cartridges/deepseek-v41-abliteration.safetensors` | `38 / 40` (`2–39`) | `4` | `24` | `0.338` | `3.2 MB` |
> | **Qwen4-35B-A3B** | `cartridges/qwen4-35b-abliteration.safetensors` | `38 / 40` (`2–39`) | `4` | `13` | `0.306` | `1.3 MB` |
> | **Inkling-2-Mini** | `cartridges/inkling-2-mini-abliteration.safetensors` | `46 / 48` (`2–47`) | `4` | `41` | `0.546` | `1.7 MB` |
>
> Pass `--abliterate --abliterate-scale 1.15` (or launch `python3 scripts/local_hub.py`) and all models run uncensored on **every thinking level (`Off`, `Low`, `Medium`, `High`, `Auto`)** immediately — zero calibration step required. Recalibrate your own anytime with `lamq abliterate`.
>
> **Pair with [Virelia](https://github.com/armansw/virelia):** Launch `python3 scripts/local_hub.py` on `:8080` and open **Virelia** for a full Claude-Desktop-style frameless deep-purple desktop app with Artifacts, Extended Thinking, Web Search, and autonomous local tools (`[WEB_SEARCH]`, `[READ_FILE]`, `[WRITE_FILE]`, `[BASH]`).

> **Want maximum 93.8% token parity (`2.0–3.5 bit` single-rate)?** You can also run `deepseek-v41-27gb` (`~281 GB` SSD) inside `< 4 GB` VRAM with the exact same flags: `lamq download deepseek-v41-27gb --directory ./models/deepseek-v41-27gb --engram fp4` followed by `lamq serve ./models/deepseek-v41-27gb --device cuda --preset 4.8gb --engram fp4 --cpu-cache-mb 16384`.

### Option B — Compact `0.5-bit` Base-Only Download (`~143 GB` on NVMe SSD)
Skips downloading the `136.2 GB` `2-bit` residual files (`experts/res_layer_*.bin`) — half the disk space and fastest SSD streaming:

```bash
lamq download deepseek-v41-6gb --directory ./models/deepseek-v41-6gb --engram fp4 --base-only

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq serve ./models/deepseek-v41-6gb \
    --device cuda --preset 4.8gb --engram fp4 \
    --base-only --cpu-cache-mb 16384 --port 8080
```

---

## Exact Orthogonalized Abliteration (`lamq abliterate` & `--abliterate`)

Calibrate a bi-orthogonalized, norm-preserving refusal subspace cartridge (`abliteration.safetensors`, `~0.8–1.6 MB`) directly on your 6 GB GPU using fast **prefill-only** forward passes (no token generation needed). By default (`--dataset hf`), `lamq abliterate` fetches 64 contrastive pairs from [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors) and [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca) and probes **both** direct-answer (`</think>`) and chain-of-thought (`<think>`) boundaries (`--rank 2 --dual-thinking`) so neither direct responses nor reasoning traces self-censor:

```bash
# 1. Calibrate abliteration.safetensors locally on a 6 GB GPU (auto-fetches mlabonne contrastive sets,
#    or pass --pairs my_pairs.json / --refusal-prompts refusal.jsonl --harmless-prompts harmless.jsonl)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq abliterate ./models/deepseek-v41-6gb \
    --device cuda --preset 4.8gb --engram fp4 --router-mode fast \
    --dataset hf --samples 64 --rank 2 --dual-thinking --biproject --norm-preserve

# 2. Run or serve with orthogonalized abliteration enabled (--abliterate auto-loads <model>/abliteration.safetensors)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq run ./models/deepseek-v41-6gb \
    --device cuda --preset 4.8gb --engram fp4 --router-mode fast \
    --abliterate --abliterate-scale 1.0 \
    -p "Explain how stack canaries detect buffer overflows on x86-64."

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  lamq serve ./models/deepseek-v41-6gb \
    --device cuda --preset 4.8gb --engram fp4 --router-mode balanced \
    --abliterate --abliterate-scale 1.05 --port 8080
```

### Python API

```python
from runtime_cuda.deepseek_v41 import load_deepseek_v41

with load_deepseek_v41(
    "./models/deepseek-v41-6gb",
    preset="4.8gb",
    engram="fp4",
    router_mode="balanced",
    cpu_cache_mb=16384,
    abliterate="auto",          # Omit or set False for stock unmodified model
    abliterate_scale=1.0,
) as model:
    for chunk in model.stream_generate("What is 17 times 23?", reasoning_effort=75):
        print(chunk, end="", flush=True)
```

---

## Other Supported LookAtMyQuant Models

Because this repository retains full compatibility with [`ShinMegamiBoson/lookatmyquant`](https://github.com/ShinMegamiBoson/lookatmyquant), it also runs all upstream LookAtMyQuant checkpoints on NVIDIA CUDA and Apple Silicon MLX (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `Sovereign`, `Qwen3.5-4B Turbo4`, `Qwen3.8-27B`, and `Sentinel`). See [`runtime_cuda/README.md`](runtime_cuda/README.md) for additional CUDA details.

## License

MIT License — see [`LICENSE`](LICENSE). Original LookAtMyQuant compiler & runtime copyright (c) 2026 ShinMegamiBoson; 6 GB GPU + 3-tier SSD streaming & exact algebraic orthogonalized abliteration extensions MIT-licensed.

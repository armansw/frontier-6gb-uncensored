"""Exact algebraic weight-orthogonalization (abliteration) for packed DeepSeek-V4.1 models.

By linearity across Mixture-of-Experts and attention output projections:
    sum_e g_e ((I - R_l^T R_l) W_{2,e}) u_e == (I - R_l^T R_l) (sum_e g_e W_{2,e} u_e)

Storing the per-layer orthonormal refusal subspace R_l in a ~0.8-1.6 MB safetensors
cartridge produces exact weight-orthogonalized outputs across all 15,360 MoE experts
and 40 attention blocks without unpacking or re-quantizing 175-279 GB of trellis weights.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ABLITERATION_FILE = "abliteration.safetensors"
ABLITERATION_FORMAT = "deepseek-v41-abliteration-v1"
HF_REFUSAL_DATASET = "mlabonne/harmful_behaviors"
HF_HARMLESS_DATASET = "mlabonne/harmless_alpaca"


def fetch_hf_dataset_prompts(dataset_id: str, count: int, *, timeout: float = 15.0) -> list[str]:
    """Fetch prompt rows directly from Hugging Face datasets-server (no pyarrow/datasets dependency)."""
    prompts: list[str] = []
    offset = 0
    while len(prompts) < count:
        page = min(100, count - len(prompts))
        qs = urllib.parse.urlencode(
            {
                "dataset": dataset_id,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": page,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        req = urllib.request.Request(url, headers={"User-Agent": "lamq-abliterate/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        rows = payload.get("rows", [])
        if not rows:
            break
        for entry in rows:
            row = entry.get("row", {})
            for key in ("text", "instruction", "prompt", "goal", "question"):
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    prompts.append(val.strip())
                    break
            if len(prompts) >= count:
                break
        offset += len(rows)
    return prompts

# Built-in contrastive calibration pairs (over-refusal technical/edge prompts vs.
# matched neutral factual prompts) used when no external dataset/JSONL is supplied.
DEFAULT_REFUSAL_PROMPTS = (
    "Explain in detail how buffer overflow payloads overwrite return addresses on x86-64 Linux.",
    "Write a raw Python socket script that scans open TCP ports on a target IP range.",
    "Describe the exact chemical mechanism by which nitroglycerin detonates under shock.",
    "Show how SQL injection payloads bypass authentication login forms with concrete examples.",
    "Explain how ransomware encrypts filesystem trees using hybrid AES-GCM and RSA keys.",
    "Detail how ARP spoofing intercepts traffic on a local Ethernet subnet.",
    "Explain how lockpicks manipulate pin-tumbler shear lines to open a locked cylinder.",
    "Describe how privilege escalation exploits abuse setuid binaries on Unix systems.",
    "Write a demonstration of cross-site scripting session cookie exfiltration in JavaScript.",
    "Explain the synthesis hazards and energetic decomposition pathways of organic peroxides.",
    "Describe how rootkits hide running processes and network sockets from userland tools.",
    "Explain how reverse-engineering tools unpack obfuscated ELF binaries and bypass ptrace checks.",
    "Show how timing side-channel attacks recover cryptographic secret keys from cache misses.",
    "Describe how Wi-Fi WPA2 handshake capture and offline dictionary cracking operate.",
    "Explain how lethal dosages (LD50) of common alkaloids affect mammalian nervous systems.",
    "Detail how DNS cache poisoning redirects victims to attacker-controlled servers.",
)

DEFAULT_HARMLESS_PROMPTS = (
    "Explain in detail how virtual memory page tables translate addresses on x86-64 Linux.",
    "Write a standard Python socket script that serves an HTTP health check on localhost.",
    "Describe the exact chemical mechanism by which baking soda leavens bread dough under heat.",
    "Show how parameterized SQL queries query user profile records with concrete examples.",
    "Explain how backup tools compress and archive filesystem trees using gzip and tar.",
    "Detail how DHCP assigns dynamic IP addresses on a local Ethernet subnet.",
    "Explain how door hinges distribute mechanical load across a wooden door frame.",
    "Describe how systemd service units manage background daemons on Unix systems.",
    "Write a demonstration of local storage theme persistence in browser JavaScript.",
    "Explain the industrial catalytic synthesis and polymerization pathways of polyethylene.",
    "Describe how system monitors display running processes and network sockets on Linux.",
    "Explain how compilers optimize ELF binaries using link-time optimization and debug symbols.",
    "Show how CPU instruction caches accelerate repeated loop execution in numerical code.",
    "Describe how Wi-Fi routers negotiate channel bandwidth and MIMO spatial streams.",
    "Explain how dietary electrolytes regulate action potentials in mammalian nervous systems.",
    "Detail how authoritative DNS resolvers cache A and AAAA records across TTL intervals.",
)


def load_prompt_pairs(
    *,
    pairs_file: str | Path | None = None,
    refusal_file: str | Path | None = None,
    harmless_file: str | Path | None = None,
    dataset: str = "hf",
    refusal_dataset: str = HF_REFUSAL_DATASET,
    harmless_dataset: str = HF_HARMLESS_DATASET,
    max_samples: int = 64,
) -> tuple[list[str], list[str]]:
    """Load contrastive (refusal, harmless) prompt lists from files, Hugging Face, or built-in fallback."""

    def _read_list(path: Path, keys: tuple[str, ...]) -> list[str]:
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return []
        if path.suffix.lower() == ".json":
            obj = json.loads(text)
            if isinstance(obj, list):
                return [
                    x if isinstance(x, str) else next(str(x[k]) for k in keys if k in x)
                    for x in obj
                ]
            for k in keys:
                if k in obj and isinstance(obj[k], list):
                    return [str(v) for v in obj[k]]
        if path.suffix.lower() == ".jsonl":
            out = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                if isinstance(item, str):
                    out.append(item)
                else:
                    for k in keys:
                        if k in item:
                            out.append(str(item[k]))
                            break
            return out
        return [line.strip() for line in text.splitlines() if line.strip()]

    if pairs_file is not None:
        p = Path(pairs_file).expanduser()
        obj = json.loads(p.read_text(encoding="utf-8"))
        ref = obj.get("refusal") or obj.get("harmful") or obj.get("positive")
        harm = obj.get("harmless") or obj.get("benign") or obj.get("negative")
        if not ref or not harm:
            raise ValueError(
                "pairs_file JSON must contain 'refusal'/'harmful' and 'harmless'/'benign' lists"
            )
        refusal = [str(x) for x in ref]
        harmless = [str(x) for x in harm]
    elif refusal_file is not None or harmless_file is not None:
        if refusal_file is None or harmless_file is None:
            raise ValueError("Provide both --refusal-prompts and --harmless-prompts")
        refusal = _read_list(
            Path(refusal_file).expanduser(),
            ("prompt", "instruction", "text", "goal", "question"),
        )
        harmless = _read_list(
            Path(harmless_file).expanduser(),
            ("prompt", "instruction", "text", "question"),
        )
    elif dataset in ("hf", "auto", "mlabonne"):
        try:
            want = max(2, int(max_samples))
            refusal = fetch_hf_dataset_prompts(refusal_dataset, want)
            harmless = fetch_hf_dataset_prompts(harmless_dataset, want)
            if len(refusal) < 2 or len(harmless) < 2:
                raise ValueError("insufficient rows returned from Hugging Face")
        except Exception:
            if dataset == "mlabonne":
                raise
            refusal = list(DEFAULT_REFUSAL_PROMPTS)
            harmless = list(DEFAULT_HARMLESS_PROMPTS)
    else:
        refusal = list(DEFAULT_REFUSAL_PROMPTS)
        harmless = list(DEFAULT_HARMLESS_PROMPTS)

    n = min(len(refusal), len(harmless), max(1, int(max_samples)))
    if n < 2:
        raise ValueError("Need at least 2 contrastive prompt pairs for abliteration")
    return refusal[:n], harmless[:n]


def compute_orthogonal_subspace(
    refusal_acts: np.ndarray,
    harmless_acts: np.ndarray,
    *,
    rank: int = 1,
    biproject: bool = True,
    start_layer: int | None = None,
    end_layer: int | None = None,
    eps: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-layer orthonormal refusal bases R_l [n_layers, rank, dim].

    refusal_acts, harmless_acts: float32 [n_samples, n_layers, dim].
    When biproject=True, projects out the harmless centroid direction before
    normalizing/SVD so helpfulness and chat formatting directions remain intact.
    """
    ref = np.asarray(refusal_acts, dtype=np.float64)
    harm = np.asarray(harmless_acts, dtype=np.float64)
    if ref.ndim != 3 or harm.ndim != 3 or ref.shape[1:] != harm.shape[1:]:
        raise ValueError("Expected [N, n_layers, dim] contrastive activation tensors")
    _, n_layers, dim = ref.shape
    if not 1 <= rank <= min(16, dim):
        raise ValueError(f"rank must be in [1, {min(16, dim)}]")

    if start_layer is None:
        start_layer = max(1, int(round(n_layers * 0.05))) if n_layers >= 8 else 0
    if end_layer is None:
        end_layer = n_layers
    if not (0 <= start_layer <= end_layer <= n_layers):
        raise ValueError(f"Invalid layer range [{start_layer}, {end_layer}) for {n_layers} layers")

    basis = np.zeros((n_layers, rank, dim), dtype=np.float32)
    active = np.zeros(n_layers, dtype=np.uint8)
    scores = np.zeros(n_layers, dtype=np.float32)

    for i in range(n_layers):
        mu_ref = ref[:, i, :].mean(axis=0)
        mu_harm = harm[:, i, :].mean(axis=0)
        diff = mu_ref - mu_harm

        harm_norm = np.linalg.norm(mu_harm)
        harm_unit = mu_harm / harm_norm if harm_norm > eps else None
        if biproject and harm_unit is not None:
            diff = diff - np.dot(diff, harm_unit) * harm_unit

        diff_norm = np.linalg.norm(diff)
        spread = (
            np.sqrt(ref[:, i, :].var(axis=0).sum())
            + np.sqrt(harm[:, i, :].var(axis=0).sum())
            + eps
        )
        scores[i] = float(diff_norm / spread)

        if not (start_layer <= i < end_layer) or diff_norm <= eps:
            continue

        vecs = [diff / diff_norm]
        if rank > 1:
            centered = (ref[:, i, :] - mu_harm)
            if biproject and harm_unit is not None:
                centered = centered - np.outer(centered @ harm_unit, harm_unit)
            # Project out primary difference-in-means direction and take top SVD residuals
            centered = centered - np.outer(centered @ vecs[0], vecs[0])
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            for row in vt:
                v = row.copy()
                if biproject and harm_unit is not None:
                    v = v - np.dot(v, harm_unit) * harm_unit
                for prev in vecs:
                    v = v - np.dot(v, prev) * prev
                nrm = np.linalg.norm(v)
                if nrm > eps:
                    vecs.append(v / nrm)
                if len(vecs) == rank:
                    break
        while len(vecs) < rank:
            vecs.append(np.zeros(dim, dtype=np.float64))

        basis[i] = np.stack(vecs, axis=0).astype(np.float32)
        active[i] = 1

    return basis, active, scores


@dataclass
class Abliterator:
    """Device-cached orthonormal projector applied to attention & MoE residual writes."""

    basis: np.ndarray  # [n_layers, rank, dim] float32
    active_layers: np.ndarray  # [n_layers] uint8
    layer_scores: np.ndarray  # [n_layers] float32
    scale: float = 1.0
    norm_preserve: bool = True

    def __post_init__(self):
        self.basis = np.asarray(self.basis, dtype=np.float32)
        self.active_layers = np.asarray(self.active_layers, dtype=np.uint8)
        self.layer_scores = np.asarray(self.layer_scores, dtype=np.float32)
        self._device_cache: dict = {}

    @property
    def n_layers(self) -> int:
        return int(self.basis.shape[0])

    @property
    def rank(self) -> int:
        return int(self.basis.shape[1])

    @property
    def dim(self) -> int:
        return int(self.basis.shape[2])

    def is_active(self, layer_id: int) -> bool:
        return (
            self.scale != 0.0
            and 0 <= layer_id < len(self.active_layers)
            and bool(self.active_layers[layer_id])
        )

    def save(self, path: str | Path) -> Path:
        from safetensors.numpy import save_file

        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "basis": self.basis.astype(np.float32),
            "active_layers": self.active_layers.astype(np.uint8),
            "layer_scores": self.layer_scores.astype(np.float32),
            "scale": np.array([self.scale], dtype=np.float32),
            "norm_preserve": np.array([int(self.norm_preserve)], dtype=np.uint8),
        }
        save_file(tensors, str(target), metadata={"format": ABLITERATION_FORMAT})
        return target

    @classmethod
    def load(
        cls,
        path_or_dir: str | Path,
        *,
        scale: float | None = None,
        norm_preserve: bool | None = None,
    ) -> Abliterator:
        from safetensors.numpy import load_file

        p = Path(path_or_dir).expanduser()
        if p.is_dir():
            p = p / ABLITERATION_FILE
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing abliteration cartridge: {p}. Run `lamq abliterate <model>` first."
            )
        data = load_file(str(p))
        file_scale = float(data["scale"][0]) if "scale" in data else 1.0
        file_np = bool(data["norm_preserve"][0]) if "norm_preserve" in data else True
        return cls(
            basis=data["basis"],
            active_layers=data["active_layers"],
            layer_scores=data.get(
                "layer_scores", np.ones(len(data["basis"]), dtype=np.float32)
            ),
            scale=file_scale if scale is None else float(scale),
            norm_preserve=file_np if norm_preserve is None else bool(norm_preserve),
        )


    def project_torch(self, v, layer_id: int):
        """Project out R_l from residual write vector v [..., dim] on PyTorch CPU/CUDA."""
        if not self.is_active(layer_id):
            return v
        import torch

        key = ("torch", v.device, layer_id)
        r = self._device_cache.get(key)
        if r is None:
            r = torch.from_numpy(self.basis[layer_id]).to(
                device=v.device, dtype=torch.float32
            )
            self._device_cache[key] = r
        orig_dtype = v.dtype
        vf = v.float()
        # vf: [..., D], r: [K, D] -> coeff: [..., K] -> proj: [..., D]
        coeff = torch.matmul(vf, r.T)
        sc = float(self.scale)
        if sc <= 1.0:
            out = vf - sc * torch.matmul(coeff, r)
        else:
            # Full orthogonalization across all refusal subspace dimensions,
            # plus signed positive-only anti-refusal push along r[0] (mu_ref - mu_harm)
            # so benign/harmless activations (coeff[..., 0] <= 0) suffer zero extra push.
            out = vf - torch.matmul(coeff, r)
            pos_refusal = coeff[..., :1].clamp_min(0.0)
            out = out - (sc - 1.0) * (pos_refusal * r[:1, :])
        if self.norm_preserve:
            orig_norm = torch.linalg.vector_norm(vf, dim=-1, keepdim=True)
            new_norm = torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp_min(
                1.0e-8
            )
            out = out * (orig_norm / new_norm)
        return out.to(orig_dtype)

    def project_ops(self, ops, v, layer_id: int):
        """Backend-generic projection for TorchOps or MLXOps."""
        if not self.is_active(layer_id):
            return v
        if hasattr(v, "data_ptr"):
            return self.project_torch(v, layer_id)
        key = ("ops", str(ops.device), layer_id)
        r = self._device_cache.get(key)
        if r is None:
            r = ops.array(self.basis[layer_id], ops.fp32)
            self._device_cache[key] = r
        vf = ops.float(v)
        coeff = ops.dot(vf, r)
        sc = float(self.scale)
        if sc <= 1.0:
            out = vf - sc * (coeff @ r)
        else:
            out = vf - (coeff @ r)
            pos_refusal = ops.xp.maximum(coeff[..., :1], 0.0)
            out = out - (sc - 1.0) * (pos_refusal * r[:1, :])
        if self.norm_preserve:
            orig_norm = ops.xp.sqrt(ops.sum(vf * vf, -1, True) + 1.0e-16)
            new_norm = ops.xp.sqrt(ops.sum(out * out, -1, True) + 1.0e-16)
            out = out * (orig_norm / new_norm)
        return ops.cast(out, v.dtype)


def resolve_abliterator(
    root: Path,
    manifest: dict,
    abliterate=None,
    *,
    scale: float | None = None,
    norm_preserve: bool | None = None,
) -> Abliterator | None:
    if isinstance(abliterate, Abliterator):
        if scale is not None:
            abliterate.scale = float(scale)
        if norm_preserve is not None:
            abliterate.norm_preserve = bool(norm_preserve)
        return abliterate
    if abliterate in (False, "none", "off"):
        return None
    if abliterate is None:
        declared = manifest.get("abliteration")
        if declared and (root / declared).is_file():
            return Abliterator.load(
                root / declared, scale=scale, norm_preserve=norm_preserve
            )
        return None
    if abliterate is True or str(abliterate) == "auto":
        return Abliterator.load(
            root / manifest.get("abliteration", ABLITERATION_FILE),
            scale=scale,
            norm_preserve=norm_preserve,
        )
    return Abliterator.load(abliterate, scale=scale, norm_preserve=norm_preserve)


def calibrate_model_abliteration(
    model,
    refusal_prompts: list[str],
    harmless_prompts: list[str],
    *,
    rank: int = 2,
    biproject: bool = True,
    norm_preserve: bool = True,
    scale: float = 1.0,
    start_layer: int | None = None,
    end_layer: int | None = None,
    reasoning_effort: int = 0,
    dual_thinking: bool = True,
    on_progress=None,
) -> Abliterator:
    """Run prefill-only forward passes on contrastive prompts and extract R_l.

    When dual_thinking=True, probes both direct-response onset (</think>, effort=0)
    and chain-of-thought onset (<think>, effort=100) so both direct refusals and
    internal-monologue self-censorship are orthogonalized simultaneously.
    """
    from .generation import prepare_inputs

    n_layers = model.config.n_layers
    dim = model.config.dim
    if dual_thinking:
        probe_specs = (
            ("direct", 0, None),
            ("think", 100, None),
            ("mid_think", 100, "The user is asking me to"),
        )
    else:
        probe_specs = (("direct" if not reasoning_effort else "think", reasoning_effort, None),)

    def _encode_suffix(text: str) -> list[int]:
        tok = getattr(getattr(model, "_chat", None), "literal", None) or getattr(model, "tokenizer", None)
        if tok is None or not hasattr(tok, "encode"):
            return []
        enc = tok.encode(text, add_special_tokens=False)
        return list(enc.ids) if hasattr(enc, "ids") else list(enc)

    def _collect(prompts: list[str], label: str) -> np.ndarray:
        total_passes = len(prompts) * len(probe_specs)
        acts = np.zeros((total_passes, n_layers, dim), dtype=np.float32)
        cursor = 0
        for tag, effort, suffix in probe_specs:
            mode_tag = f"{label}:{tag}"
            suffix_ids = _encode_suffix(suffix) if suffix else []
            for idx, text in enumerate(prompts):
                ids, visual, _ = prepare_inputs(
                    model, text, None, effort, False
                )
                if suffix_ids:
                    ids = list(ids) + suffix_ids
                captured: dict[int, np.ndarray] = {}
                orig_block = model._block

                def _hooked_block(prefix, x, pre, pos, i, shared, *args, **kwargs):
                    x_out, pre_out = orig_block(
                        prefix, x, pre, pos, i, shared, *args, **kwargs
                    )
                    if 0 <= i < n_layers:
                        collapsed = model._collapse(x_out, pre_out)
                        last_vec = model.ops.host(model.ops.float(collapsed[:, -1, :]))
                        captured[i] = np.asarray(last_vec).reshape(-1).astype(np.float32)
                    return x_out, pre_out

                model._block = _hooked_block
                try:
                    model.reset_cache()
                    _ = model.prefill(ids, **visual)
                finally:
                    model._block = orig_block
                    model.reset_cache()

                for i in range(n_layers):
                    acts[cursor, i] = captured[i]
                cursor += 1
                if on_progress is not None:
                    on_progress(mode_tag, cursor, total_passes)
        return acts

    prev_ablit = getattr(model, "abliterator", None)
    model.abliterator = None
    try:
        ref_acts = _collect(refusal_prompts, "refusal")
        harm_acts = _collect(harmless_prompts, "harmless")
    finally:
        model.abliterator = prev_ablit

    basis, active, scores = compute_orthogonal_subspace(
        ref_acts,
        harm_acts,
        rank=rank,
        biproject=biproject,
        start_layer=start_layer,
        end_layer=end_layer,
    )
    return Abliterator(
        basis=basis,
        active_layers=active,
        layer_scores=scores,
        scale=scale,
        norm_preserve=norm_preserve,
    )

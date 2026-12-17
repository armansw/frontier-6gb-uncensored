"""Shared lifecycle, cache policy, and throughput counters."""

import math
import os
import resource
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from . import arch
from .bundle import LOW_VRAM_PRESETS, available_presets
from .disk_stores import HostExpertLRU

ROUTER_MODES = {
    "stock": None,
    "balanced": 0.42,
    "fast": 0.60,
    "base-only": math.inf,
}


def _default_cpu_cache_mb(preset_mb: int) -> int:
    """Clamp automatic Tier-2 host cache defaults to 55% of total physical RAM on Linux."""
    if not preset_mb:
        return 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_mb = int(line.split()[1]) // 1024
                    return min(preset_mb, max(512, int(total_mb * 0.55)))
    except OSError:
        pass
    return preset_mb


def settings(manifest, preset, cache_mb, expand_threshold):
    capacity, threshold, _, _, _ = streaming_settings(
        manifest, preset, cache_mb, expand_threshold
    )
    return capacity, threshold


def streaming_settings(
    manifest,
    preset,
    cache_mb,
    expand_threshold,
    *,
    router_mode=None,
    base_cache_mb=None,
    cpu_cache_mb=None,
    stream_base=None,
):
    if router_mode not in (None, *ROUTER_MODES):
        raise ValueError(
            f"Unknown router_mode {router_mode}. Choose from {', '.join(ROUTER_MODES)}"
        )
    choices = available_presets(manifest)
    mb, threshold = choices[preset]
    low = LOW_VRAM_PRESETS.get(preset, {})
    if cache_mb is not None:
        mb = cache_mb
    capacity = (
        int(mb * 1_000_000) if mb is not None else sum(manifest["files"].values())
    )
    if expand_threshold is None:
        expand_threshold = manifest.get("expand_thresholds") or threshold
        if router_mode and ROUTER_MODES[router_mode] is not None:
            floor = ROUTER_MODES[router_mode]
            if math.isinf(floor):
                expand_threshold = math.inf
            elif isinstance(expand_threshold, list):
                expand_threshold = [max(float(t), floor) for t in expand_threshold]
            else:
                expand_threshold = max(float(expand_threshold), floor)
    if stream_base is None:
        stream_base = bool(low.get("stream_base", False)) or (
            base_cache_mb is not None
        )
    if base_cache_mb is None:
        base_cache_mb = low.get("base_cache_mb", 512 if stream_base else 0)
    base_capacity = int((base_cache_mb or 0) * 1_000_000)
    if cpu_cache_mb is None:
        cpu_cache_mb = _default_cpu_cache_mb(int(low.get("cpu_cache_mb", 0)))
    return capacity, expand_threshold, bool(stream_base), base_capacity, int(cpu_cache_mb)


class BundleExpertBank(arch.ExpertBank):
    """Only packed bytes enter the resident slabs and LRU."""

    decode_state = None

    def __init__(
        self,
        root,
        m,
        devices,
        tables,
        capacity,
        threshold,
        host_ram_cache,
        resident,
        *,
        stream_base=False,
        base_capacity=0,
        cpu_cache_mb=0,
    ):
        self.devices, self.tables = devices, tables
        self.reproducible = True
        self.local_tables = {}
        self.packed = {}
        # Streamed QAD scales are separate from the evictable code records.
        self.live_scales = {}
        self.rotations = {}
        self.pending_expansions = {}
        self.config = c = arch.DeepSeekV41Config(**m["config"])
        self.layers = m["layers"]
        self.stock = m["tier"] == "mxfp4"
        self.frozen_spine = root / m["frozen_spine"] if "frozen_spine" in m else None
        self.thresholds = threshold if isinstance(threshold, list) else None
        self.threshold = threshold if m["tier"] == "stacked_cond" else None
        if self.thresholds is not None:
            self.threshold = self.thresholds[0]
        self.routed = self.expanded = 0
        self.host_cache = (
            HostExpertLRU(int(cpu_cache_mb * 1_000_000))
            if cpu_cache_mb and cpu_cache_mb > 0 and not resident
            else None
        )
        if self.host_cache is not None:
            host_ram_cache = False
        self.lru = self.cache_type(
            capacity,
            host_ram_cache=host_ram_cache,
            host_cache=self.host_cache,
            tag="res" if self.threshold is not None else "single",
            upload=self.upload,
        )
        self.base_lru = (
            self.cache_type(
                base_capacity,
                host_ram_cache=False,
                host_cache=self.host_cache,
                tag="base",
                upload=self.upload,
            )
            if stream_base and self.threshold is not None and not resident
            else None
        )
        self.stream_base = self.base_lru is not None
        self.missing_residuals = False
        self.slabs = {}
        self.mxfp4 = {}
        # Stream the host residuals in layer order while the device loads its
        # independent base weights. Only one worker owns the LRU during setup.
        pending = []
        with ThreadPoolExecutor(max_workers=1) as loader:
            for i, layer in enumerate(self.layers):
                if layer.get("source") == "hf":
                    continue
                for part in (
                    ("base", "res") if self.threshold is not None else ("single",)
                ):
                    info = layer[part]
                    file_path = root / info["path"]
                    if part == "res" and not file_path.exists():
                        self.missing_residuals = True
                        continue
                    args = i, file_path, info["stride"], c.n_routed_experts
                    if part == "base" and self.base_lru is not None:
                        self.base_lru.register(*args)
                    elif not resident and part == "res" and host_ram_cache:
                        pending.append(loader.submit(self.lru.register, *args))
                    elif not resident and (part == "res" or m["tier"] == "pure_lru"):
                        self.lru.register(*args)
                    else:
                        self.slabs[i, part] = self.load_slab(*args)
            for job in pending:
                job.result()
        if self.missing_residuals:
            self.thresholds = None
            self.threshold = math.inf

    def _fetch(self, i, e, part):
        if (i, part) in self.slabs:
            raw = self.slabs[i, part][e]
        elif part == "base" and self.base_lru is not None:
            raw = self.base_lru.get(i, e)
        else:
            raw = self.lru.get(i, e)
        live = self.live_scales.get((i, part))
        if live:
            return self.decode(
                i, raw, self.layers[i][part], row_scales=[s[e] for s in live]
            )
        return self.decode(i, raw, self.layers[i][part])

    def get(self, layer_id, expert_id, expand=False):
        i, e = layer_id, expert_id
        if self.layers[i].get("source") == "hf":
            return None
        if self.threshold is None:
            return self._fetch(i, e, "single")
        base = self._fetch(i, e, "base")
        if not expand or i not in self.lru.sources and (i, "res") not in self.slabs:
            return base
        res = self._fetch(i, e, "res")
        return tuple(a + b for a, b in zip(base, res))


def peak_host_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


class BundleRuntime:
    def stream_generate(self, prompt=None, **options):
        from .generation import stream_generate

        return stream_generate(self, prompt, **options)

    def setup(
        self,
        config,
        ops,
        weights,
        devices,
        expert_bank,
        embed,
        stores,
        token_map,
        tokenizer,
        kv_dtype,
    ):
        path = getattr(expert_bank, "frozen_spine", None)
        if path:
            weights = self._read_weights(path, devices) | weights
        super().setup(
            config,
            ops,
            weights,
            devices,
            expert_bank,
            embed,
            stores,
            token_map,
            tokenizer,
            kv_dtype,
        )

    def _moe(self, prefix, x, i, image_mask):
        bank = self.expert_bank
        if getattr(bank, "thresholds", None) is not None and i < self.config.n_layers:
            bank.threshold = bank.thresholds[i]
        return super()._moe(prefix, x, i, image_mask)

    def close(self):
        if hasattr(self, "_release_decode"):
            self._release_decode(discard=True)
        if hasattr(self, "_spine_offloader") and self._spine_offloader is not None:
            self._spine_offloader.close()
            self._spine_offloader = None
        self.expert_bank.lru.close()
        if getattr(self.expert_bank, "base_lru", None) is not None:
            self.expert_bank.base_lru.close()
        if getattr(self.expert_bank, "host_cache", None) is not None:
            self.expert_bank.host_cache.clear()
        if getattr(self, "dense_cache", None) is not None:
            self.dense_cache.clear()
        self.expert_bank.slabs.clear()
        if hasattr(self.expert_bank, "packed"):
            self.expert_bank.packed.clear()
        if hasattr(self.expert_bank, "mxfp4"):
            self.expert_bank.mxfp4.clear()
        if self.embed_store is not None:
            self.embed_store.close()
        for store in self.engram_stores.values():
            store.close()
        self.reset_cache()
        self.weights.clear()
        for attr in ("vision", "aligner", "draft_experts"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def lru(self):
        return self.expert_bank.lru

    def prefill(self, ids, *, chunk_size=128, **kwargs):
        ids = self.ops.host_ids(ids)
        if ids.ndim == 1:
            ids = ids[None]
        if chunk_size <= 0:
            raise ValueError("invalid prefill chunk size")
        # Limit the sparse gather and hierarchical score matrix working set.
        if "images" in kwargs or "token_types" in kwargs:
            chunk_size = ids.shape[1]
        outputs = []
        start = perf_counter()
        for pos in range(0, ids.shape[1], chunk_size):
            logits = self(ids[:, pos : pos + chunk_size], pos, **kwargs)
            self.sync(logits)
            if kwargs.get("full_logits"):
                outputs.append(logits)
        self._prefill = ids.shape[0] * ids.shape[1] / (perf_counter() - start)
        self._decode = self._duration = 0
        return self.ops.cat(outputs, 1) if outputs else logits

    def decode(self, token_ids):
        ids = self.ops.host_ids(token_ids).reshape(self.batch, -1)
        start = perf_counter()
        logits = self(ids, self.position)
        self.sync(logits)
        self._duration = getattr(self, "_duration", 0) + perf_counter() - start
        self._decode = getattr(self, "_decode", 0) + ids.shape[0] * ids.shape[1]
        return logits

    def telemetry(self):
        bank, lru = self.expert_bank, self.lru
        base_lru = getattr(bank, "base_lru", None)
        host_cache = getattr(bank, "host_cache", None)
        n = max(lru.tokens, getattr(base_lru, "tokens", 0), 1)
        expanded = bank.expanded + sum(
            int(count) for count in getattr(bank, "pending_expansions", {}).values()
        )
        cold_bytes = lru.cold_bytes + (base_lru.cold_bytes if base_lru else 0)
        ssd_bytes = lru.ssd_bytes + (base_lru.ssd_bytes if base_lru else 0)
        out = {
            "prefill_tok_s": getattr(self, "_prefill", 0.0),
            "decode_tok_s": getattr(self, "_decode", 0)
            / max(1.0e-12, getattr(self, "_duration", 0)),
            "peak_host_ram_gb": peak_host_bytes() / 1.0e9,
            "cold_io_mb_per_tok": cold_bytes / n / 1.0e6,
            "cold_ssd_mb_per_tok": ssd_bytes / n / 1.0e6,
            "lru_hit_rate": lru.hit_rate,
            "lru_hits": lru.hits,
            "lru_misses": lru.misses,
            "evictions": lru.evictions,
            "cold_bytes": cold_bytes,
            "ssd_bytes": ssd_bytes,
            "expand_frac": expanded / max(bank.routed, 1),
            "engram_io_ms_per_tok": sum(
                store.io_ms for store in self.engram_stores.values()
            )
            / n,
        }
        if base_lru is not None:
            out["base_lru_hit_rate"] = base_lru.hit_rate
            out["base_lru_hits"] = base_lru.hits
            out["base_lru_misses"] = base_lru.misses
        if host_cache is not None:
            total_hc = host_cache.hits + host_cache.misses
            out["host_cache_hit_rate"] = host_cache.hits / max(1, total_hc)
            out["host_cache_hits"] = host_cache.hits
            out["host_cache_used_mb"] = host_cache.used_bytes / 1.0e6
        return out

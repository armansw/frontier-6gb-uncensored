"""Zero-root thermal guard for laptop GPUs, CPUs, and NVMe SSDs during local inference."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


def _read_hwmon_max_c(driver_name: str) -> float | None:
    root = Path("/sys/class/hwmon")
    if not root.is_dir():
        return None
    best: float | None = None
    for hw in root.iterdir():
        try:
            name = (hw / "name").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name != driver_name:
            continue
        for p in hw.glob("temp*_input"):
            try:
                val = int(p.read_text(encoding="utf-8").strip()) / 1000.0
                if 0.0 < val < 150.0 and (best is None or val > best):
                    best = val
            except (OSError, ValueError):
                continue
    return best


def _read_gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            text=True,
        ).strip()
        if out:
            return float(out.splitlines()[0].strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def read_thermals() -> dict[str, float | None]:
    return {
        "gpu_c": _read_gpu_temp_c(),
        "cpu_c": _read_hwmon_max_c("coretemp") or _read_hwmon_max_c("k10temp"),
        "nvme_c": _read_hwmon_max_c("nvme"),
    }


class ThermalGuard:
    """Adaptive per-token cooldown when GPU, CPU, or NVMe exceeds configured °C limits.

    Controlled via env vars:
      LAMQ_MAX_GPU_TEMP  (e.g. 74)
      LAMQ_MAX_CPU_TEMP  (e.g. 80)
      LAMQ_MAX_NVME_TEMP (e.g. 68)
      LAMQ_THERMAL_POLL_S (default 2.0)
    """

    def __init__(
        self,
        *,
        max_gpu_c: float | None = None,
        max_cpu_c: float | None = None,
        max_nvme_c: float | None = None,
        poll_interval_s: float = 2.0,
    ):
        self.max_gpu_c = max_gpu_c
        self.max_cpu_c = max_cpu_c
        self.max_nvme_c = max_nvme_c
        self.poll_interval_s = max(0.5, float(poll_interval_s))
        self._last_poll = 0.0
        self._sleep_s = 0.0
        self.throttled_steps = 0
        self.last_reading: dict[str, float | None] = {}

    @classmethod
    def from_env(cls) -> ThermalGuard | None:
        def _env_float(name: str) -> float | None:
            raw = os.getenv(name)
            if not raw:
                return None
            val = float(raw)
            return val if val > 0 else None

        gpu = _env_float("LAMQ_MAX_GPU_TEMP")
        cpu = _env_float("LAMQ_MAX_CPU_TEMP")
        nvme = _env_float("LAMQ_MAX_NVME_TEMP")
        if gpu is None and cpu is None and nvme is None:
            return None
        poll = _env_float("LAMQ_THERMAL_POLL_S") or 2.0
        return cls(
            max_gpu_c=gpu,
            max_cpu_c=cpu,
            max_nvme_c=nvme,
            poll_interval_s=poll,
        )

    def _compute_overheat(self, reading: dict[str, float | None]) -> float:
        over = 0.0
        for key, limit in (
            ("gpu_c", self.max_gpu_c),
            ("cpu_c", self.max_cpu_c),
            ("nvme_c", self.max_nvme_c),
        ):
            temp = reading.get(key)
            if limit is not None and temp is not None and temp > limit:
                over = max(over, temp - limit)
        return over

    def step(self) -> float:
        """Called once per generated token; sleeps smoothly if above thermal ceiling."""
        now = time.monotonic()
        if now - self._last_poll >= self.poll_interval_s:
            self._last_poll = now
            self.last_reading = read_thermals()
            over = self._compute_overheat(self.last_reading)
            if over > 0.0:
                # 30ms per °C over ceiling, capped at 400ms/token for smooth cooling.
                self._sleep_s = min(0.40, 0.03 * over)
            else:
                self._sleep_s = 0.0
        if self._sleep_s > 0.0:
            self.throttled_steps += 1
            time.sleep(self._sleep_s)
        return self._sleep_s


if __name__ == "__main__":
    import json

    print(json.dumps(read_thermals(), indent=2))

"""Best-effort capture of the machine a benchmark ran on.

Nothing here is required for the tool to work: missing pieces are recorded as
missing and `llama-receipt check` flags them. NVIDIA GPUs come from
`nvidia-smi`; on machines without it the GPU list is simply empty.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

_NVIDIA_GPU_QUERY = "index,name,memory.total,driver_version"
_NVIDIA_USED_QUERY = "index,memory.used"


def _run_quiet(cmd: List[str], timeout: float = 6.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=timeout, text=True, encoding="utf-8", errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def query_gpus() -> List[Dict[str, Any]]:
    """Return basic facts about NVIDIA GPUs via nvidia-smi (empty list if none)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run_quiet([exe, "--query-gpu=" + _NVIDIA_GPU_QUERY,
                      "--format=csv,noheader,nounits"])
    if not out:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "vram_total_mib": float(parts[2]),
                "driver_version": parts[3],
            })
        except ValueError:
            continue
    return gpus


def _cpu_model() -> Optional[str]:
    system = platform.system()
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        _, _, value = line.partition(":")
                        if value.strip():
                            return value.strip()
        except OSError:
            pass
    if system == "Darwin":
        out = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out and out.strip():
            return out.strip()
    if system == "Windows":
        ident = os.environ.get("PROCESSOR_IDENTIFIER")
        if ident:
            return ident.strip()
    return platform.processor() or None


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _ram_gib() -> Optional[float]:
    try:
        if platform.system() == "Linux":
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kib = int(line.split()[1])
                        return round(kib / (1024.0 * 1024.0), 1)
        if platform.system() == "Darwin":
            out = _run_quiet(["sysctl", "-n", "hw.memsize"])
            if out and out.strip().isdigit():
                return round(int(out.strip()) / (1024.0 ** 3), 1)
        if platform.system() == "Windows":
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024.0 ** 3), 1)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def capture_environment() -> Dict[str, Any]:
    """Snapshot of this machine. Missing facts are None / empty, never guessed."""
    return {
        "os": platform.system() or None,
        "os_release": platform.release() or None,
        "os_version": platform.version() or None,
        "machine": platform.machine() or None,
        "python": platform.python_version(),
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count(),
        "ram_gib": _ram_gib(),
        "gpus": query_gpus(),
    }


class GpuSampler(threading.Thread):
    """Poll `nvidia-smi` while a benchmark runs and keep the peak VRAM per GPU."""

    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval = max(0.2, float(interval))
        self._stop = threading.Event()
        self.peaks_mib: Dict[int, float] = {}
        self.samples = 0
        self._failures = 0

    def run(self) -> None:  # pragma: no cover - timing/thread behaviour
        exe = shutil.which("nvidia-smi")
        if not exe:
            return
        while not self._stop.is_set():
            out = _run_quiet([exe, "--query-gpu=" + _NVIDIA_USED_QUERY,
                              "--format=csv,noheader,nounits"], timeout=4.0)
            if out is None:
                self._failures += 1
                if self._failures >= 3:
                    return
            else:
                self._failures = 0
                for line in out.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 2:
                        continue
                    try:
                        idx, used = int(parts[0]), float(parts[1])
                    except ValueError:
                        continue
                    self.samples += 1
                    if used > self.peaks_mib.get(idx, -1.0):
                        self.peaks_mib[idx] = used
            self._stop.wait(self.interval)

    def stop(self) -> None:  # pragma: no cover - timing/thread behaviour
        self._stop.set()
        self.join(timeout=6.0)


def attach_peaks(environment: Dict[str, Any], peaks_mib: Dict[int, float]) -> None:
    """Copy sampled VRAM peaks into the environment's GPU entries."""
    if not peaks_mib:
        return
    gpus = environment.get("gpus") or []
    for gpu in gpus:
        idx = gpu.get("index")
        if idx in peaks_mib and peaks_mib[idx] >= 0:
            gpu["vram_peak_mib"] = round(peaks_mib[idx], 1)


if __name__ == "__main__":  # pragma: no cover
    import json
    json.dump(capture_environment(), sys.stdout, indent=2)
    sys.stdout.write("\n")

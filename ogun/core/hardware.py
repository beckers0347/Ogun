"""Hardware probing and universal PC tiering. Stdlib only; every probe degrades safely."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess

from .types import HardwareProfile

# Candidates are tried in order; the LLM client picks the first one installed.
TIER_MODELS: dict[int, tuple[str, ...]] = {
    1: ("qwen3-coder:3b", "qwen2.5-coder:3b"),
    2: ("qwen3-coder:7b", "qwen2.5-coder:7b"),
    3: ("qwen3-coder:30b-a3b", "qwen3-coder:14b", "qwen3-coder:30b", "qwen2.5-coder:14b"),
}
TIER_CTX: dict[int, int] = {1: 4096, 2: 8192, 3: 16384}


def physical_cores() -> int:
    try:
        import psutil  # optional

        n = psutil.cpu_count(logical=False)
        if n:
            return int(n)
    except Exception:
        pass
    logical = os.cpu_count() or 2
    # Without psutil assume SMT on x86 (2 threads per core).
    machine = platform.machine().lower()
    return max(1, logical // 2) if machine in ("x86_64", "amd64", "i386", "i686") else logical


def total_ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().total / 1024**3
    except Exception:
        pass
    system = platform.system()
    try:
        if system == "Windows":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return stat.ullTotalPhys / 1024**3
        if system == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip()) / 1024**3
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024**2
    except Exception:
        pass
    return 8.0


def gpu_vram_gb() -> tuple[float, str | None]:
    """Largest NVIDIA GPU via nvidia-smi. Apple Silicon reports unified memory as RAM."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0.0, None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        best = (0.0, None)
        for line in out.stdout.strip().splitlines():
            name, mem = [p.strip() for p in line.rsplit(",", 1)]
            gb = float(mem) / 1024
            if gb > best[0]:
                best = (gb, name)
        return best
    except Exception:
        return 0.0, None


def classify_tier(ram_gb: float, vram_gb: float) -> int:
    if ram_gb >= 31 or vram_gb >= 12:
        return 3
    if ram_gb >= 15 or vram_gb >= 6:
        return 2
    return 1


def build_profile(cores: int, ram_gb: float, vram_gb: float, gpu_name: str | None = None) -> HardwareProfile:
    tier = classify_tier(ram_gb, vram_gb)
    # Leave one core for the OS/UI on machines that have spares; never exceed physical cores.
    threads = max(1, cores - 1) if cores > 4 else max(1, cores)
    return HardwareProfile(
        tier=tier,
        physical_cores=cores,
        ram_gb=round(ram_gb, 1),
        vram_gb=round(vram_gb, 1),
        gpu_name=gpu_name,
        model_candidates=TIER_MODELS[tier],
        num_ctx=TIER_CTX[tier],
        num_thread=threads,
    )


def probe() -> HardwareProfile:
    vram, name = gpu_vram_gb()
    return build_profile(physical_cores(), total_ram_gb(), vram, name)

"""Hardware probing and universal PC tiering. Stdlib only; every probe degrades safely."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request

from .types import HardwareProfile

# Candidates are tried in order; the LLM client picks the first one installed.
TIER_MODELS: dict[int, tuple[str, ...]] = {
    # Every tag here must exist on the Ollama registry: a missing one is skipped without a warning.
    1: ("qwen2.5-coder:3b",),
    2: ("qwen2.5-coder:7b",),
    # Benchmarks on a 12 GB card (27 everyday tasks / 10 harder ones; Opus 5.5: 27 / 10):
    #   qwen3.6:35b-a3b-coding  27 / 9   reasoning MoE, ~3B active, ~3.4 min per everyday task
    #   qwen3-coder:30b         24 / 5-6 no reasoning, ~40 s per task (use --model for speed)
    #   qwen3.5:9b              21-23    qwen2.5-coder:14b 18-20
    3: ("qwen3.6:35b-a3b-coding", "qwen3-coder:30b", "qwen3.5:9b", "qwen2.5-coder:14b"),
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


# Context sizes tried from the largest the tier allows down to the smallest useful one.
CTX_STEPS: tuple[int, ...] = (65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096)
MIN_CTX = 4096
# Bytes per KV-cache element for OLLAMA_KV_CACHE_TYPE (q8_0/q4_0 include their block scales).
KV_BYTES: dict[str, float] = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
# Measured on an RTX 5070 (12 GB) with qwen2.5-coder:14b: Ollama's resident size is the GGUF size
# plus the KV cache; keeping ~0.8 GB more free than that avoids Windows paging VRAM to system RAM,
# which cut generation from ~52 to ~2 tokens/s.
COMPUTE_OVERHEAD_GB = 0.3
HEADROOM_GB = 0.5


def gpu_free_gb() -> float | None:
    """Free memory on the largest NVIDIA GPU right now, or None when it cannot be read."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8)
        rows = [[float(x) for x in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]
        return max(rows)[1] / 1024 if rows else None
    except Exception:
        return None


def kv_bytes_per_token(model_info: dict, cache_type: str = "f16") -> float | None:
    """K and V bytes per context token, from Ollama's /api/show ``model_info``."""
    try:
        arch = model_info["general.architecture"]
        layers = int(model_info[f"{arch}.block_count"])
        kv_heads = int(model_info.get(f"{arch}.attention.head_count_kv") or model_info[f"{arch}.attention.head_count"])
        k_len = model_info.get(f"{arch}.attention.key_length")
        v_len = model_info.get(f"{arch}.attention.value_length")
        if not (k_len and v_len):
            k_len = v_len = int(model_info[f"{arch}.embedding_length"]) // int(model_info[f"{arch}.attention.head_count"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return layers * kv_heads * (int(k_len) + int(v_len)) * KV_BYTES.get(cache_type.lower(), 2.0)


def fit_num_ctx(max_ctx: int, weights_gb: float, kv_per_token: float, available_gb: float) -> int:
    """Largest context window whose weights + KV cache + overhead stay inside free VRAM.

    Over-committing does not fail on Windows: the driver pages VRAM to system RAM and the
    model slows down ~25x, so this stays inside the measured free memory instead.

    A model whose weights alone do not fit is split between GPU and CPU by Ollama, whose own
    placement budgets the cache, so shrinking the window there only costs quality: qwen3-coder:30b
    (19 GB) on the 12 GB card ran at 36.8 tokens/s at 16k, and Ogun had cut it to 4k."""
    if weights_gb + COMPUTE_OVERHEAD_GB + HEADROOM_GB > available_gb:
        return max_ctx
    for ctx in CTX_STEPS:
        if ctx > max_ctx:
            continue
        need = weights_gb + ctx * kv_per_token / 1024**3 + COMPUTE_OVERHEAD_GB + HEADROOM_GB
        if need <= available_gb:
            return ctx
    return min(MIN_CTX, max_ctx)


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


def probe_remote(server_url: str, *, timeout: float = 3.0) -> tuple[HardwareProfile, float | None] | None:
    """Query a remote Ogun inference server's ``GET /hardware`` endpoint for its GPU & RAM."""
    url = server_url.rstrip("/") + "/hardware"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
        if not isinstance(data, dict) or not data.get("ok"):
            return None
        cores = max(1, int(data.get("physical_cores") or 4))
        ram_gb = float(data.get("ram_gb") or 16.0)
        vram_gb = float(data.get("vram_gb") or 0.0)
        gpu_name = data.get("gpu_name") or None
        raw_free = data.get("free_vram_gb")
        free_vram = float(raw_free) if raw_free is not None else None
        return build_profile(cores, ram_gb, vram_gb, gpu_name), free_vram
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, TypeError):
        return None


def probe_target(server_url: str | None = None, *, timeout: float = 3.0) -> HardwareProfile:
    """Return remote inference server hardware when reachable, otherwise probe the local PC."""
    if server_url and server_url.strip():
        remote = probe_remote(server_url.strip(), timeout=timeout)
        if remote is not None:
            return remote[0]
    return probe()

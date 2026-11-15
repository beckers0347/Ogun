"""Hybrid chat routing: chat moves to a small CPU model only while the GPU is busy (vendored copy; edit the canonical
shared_kit and re-sync).

Measured 2026-11-14 on a Ryzen 9 5900X + RTX 5070 (12 GB), qwen2.5-coder:
  14B on the GPU 61 tok/s | 14B on the CPU 4.2 tok/s | 7B on the CPU 8.0 tok/s; each switch between load options
  costs a 3-9 s reload when only one model may be loaded.
So chat stays on the GPU model while the GPU is free (the fast path), and goes to the CPU model only while the GPU is
busy, so it neither waits for nor steals VRAM from the GPU job. Owner's choice: "CPU only when GPU busy".

The GPU counts as busy when
  - another live process holds a lease for GPU work (any purpose but a chat turn: plugin builds, 3D, images, GPU
    plugins; see gpu_lease), or
  - the main model would not fit: VRAM used by everything except Ollama's own models leaves less than it needs
    (Unreal, Blender, an image worker...).
The CPU model needs Ollama to keep two models loaded (OLLAMA_MAX_LOADED_MODELS=2, set by the launchers); otherwise
loading it would push the GPU model out of memory in the middle of the GPU job.

  choose_chat(main_model, need_gb, host) -> Route(model, options, on_cpu, reason)

KIT_HYBRID_CHAT: 1 (default) = CPU only while the GPU is busy; always = every answer on the CPU; 0 = never.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .cpu_topology import default_threads
from .gpu_lease import live_holders

CHAT_PURPOSES = {"turn", "chat", "answer"}       # leases that are chat, not GPU work
_CACHE: Dict[str, tuple] = {}
_CACHE_S = 5.0


@dataclass
class Route:
    model: str
    options: Dict[str, int] = field(default_factory=dict)   # extra Ollama options ({} = the app's normal options)
    on_cpu: bool = False
    reason: str = ""


def _cached(key: str, fn):
    hit = _CACHE.get(key)
    if hit and time.monotonic() - hit[0] < _CACHE_S:
        return hit[1]
    value = fn()
    _CACHE[key] = (time.monotonic(), value)
    return value


def _gpu_memory_gb() -> Optional[tuple]:
    """(used, total) GB of the first NVIDIA GPU, or None."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        r = subprocess.run([smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=3,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        used, total = (float(x) / 1024 for x in r.stdout.strip().splitlines()[0].split(","))
        return used, total
    except Exception:  # noqa: BLE001
        return None


def _ollama_get(host: str, path: str) -> dict:
    try:
        with urllib.request.urlopen(host.rstrip("/") + path, timeout=2) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def gpu_job_holders() -> List[dict]:
    """Live leases from OTHER processes that are GPU work, not a chat turn."""
    return [h for h in live_holders(exclude_pid=os.getpid())
            if str(h.get("purpose", "")).strip().lower() not in CHAT_PURPOSES]


def vram_short(need_gb: float, host: str) -> Optional[str]:
    """Why the main model would not fit right now ('' when it fits, None when unknown)."""
    mem = _cached("mem", _gpu_memory_gb)
    if not mem:
        return None
    used, total = mem
    ps = _cached("ps:" + host, lambda: _ollama_get(host, "/api/ps"))
    ollama_vram = sum(float(m.get("size_vram") or 0) for m in ps.get("models", [])) / 1e9
    others = max(0.0, used - ollama_vram)
    room = total - others - 0.5                               # 0.5 GB for the desktop / driver
    return "" if room >= need_gb else (f"{others:.1f} GB of VRAM is used by other programs; the model needs "
                                       f"{need_gb:.1f} GB")


def cpu_chat_model(main_model: str, host: str) -> Optional[str]:
    """KIT_CPU_CHAT_MODEL, else the smallest installed model of the same family that is smaller than the main one."""
    forced = os.environ.get("KIT_CPU_CHAT_MODEL", "").strip()
    if forced:
        return forced
    tags = _cached("tags:" + host, lambda: _ollama_get(host, "/api/tags")).get("models", [])
    family = main_model.split(":")[0]
    sizes = {m.get("name"): float(m.get("size") or 0) for m in tags}
    main_size = sizes.get(main_model) or sizes.get(main_model + ":latest") or float("inf")
    same = sorted((s, n) for n, s in sizes.items() if n and n.split(":")[0] == family and n != main_model
                  and 0 < s < main_size)
    if not same:
        return None
    # The largest of the smaller ones: 7B over 3B (8 tok/s on a desktop CPU, far better answers than 1.5B).
    fitting = [n for s, n in same if s < 6e9]
    return (fitting or [same[0][1]])[-1]


def choose_chat(main_model: str, need_gb: float, host: str = "http://127.0.0.1:11434") -> Route:
    """Where a chat/research answer should run right now (see the module docstring)."""
    mode = os.environ.get("KIT_HYBRID_CHAT", "1").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return Route(main_model, reason="hybrid routing off (KIT_HYBRID_CHAT=0)")
    if mode == "always":
        # The original spec: every chat/research answer on the CPU (num_gpu 0), coding stays on the GPU. Measured
        # 15x slower than the GPU for the same model, so it is opt-in.
        cpu_model = cpu_chat_model(main_model, host) or main_model
        return Route(cpu_model, {"num_gpu": 0, "num_thread": default_threads()}, on_cpu=True,
                     reason=f"chat always on the CPU (KIT_HYBRID_CHAT=always): {cpu_model}")
    holders = gpu_job_holders()
    why = ""
    if holders:
        why = "the GPU is busy: " + ", ".join(f"{h.get('app')} ({h.get('purpose')})" for h in holders[:3])
    else:
        short = vram_short(need_gb, host)
        if short:
            why = "the GPU is short of memory: " + short
    if not why:
        return Route(main_model, reason="GPU free")
    cpu_model = cpu_chat_model(main_model, host)
    if not cpu_model:
        return Route(main_model, reason=why + "; no smaller model installed for the CPU, so the answer waits for the GPU")
    return Route(cpu_model, {"num_gpu": 0, "num_thread": default_threads()}, on_cpu=True,
                 reason=why + f"; answering with {cpu_model} on the CPU")

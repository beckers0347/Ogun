"""Performance-core count for thread allocation (vendored copy; edit the canonical shared_kit and re-sync).

llama.cpp runs one thread per `num_thread`; on a hybrid CPU (Intel 12th gen+: P-cores + E-cores, Apple M-series:
performance + efficiency clusters) threads on the slow cores hold back every matrix step and thrash the shared cache,
and SMT siblings add nothing for this memory-bound work. So the right `num_thread` is the number of PHYSICAL
PERFORMANCE cores: 12 on a Ryzen 9 5900X (12 cores, no E-cores), 8 on a Core i9-13900K (8P + 16E), 4 on an M2 (4P + 4E).

  perf_cores()        physical performance cores (never more than the physical core count; at least 1)
  default_threads()   what num_thread should be for CPU work: perf_cores(), capped at KIT_MAX_THREADS (16)

Detection: Windows GetLogicalProcessorInformationEx (EfficiencyClass per physical core: the highest class is P),
Linux /sys (intel_core vs intel_atom PMUs, else cpu_capacity, else one core per core_id), macOS
hw.perflevel0.physicalcpu. Anything that fails falls back to physical cores (os.cpu_count() // 2 at worst).
"""
from __future__ import annotations

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional


def _windows_cores() -> Optional[tuple]:
    """(physical cores, performance cores) from GetLogicalProcessorInformationEx(RelationProcessorCore)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    size = wintypes.DWORD(0)
    k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))      # RelationProcessorCore = 0
    if not size.value:
        return None
    buf = ctypes.create_string_buffer(size.value)
    if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
        return None
    classes = []
    off = 0
    while off < size.value:
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (DWORD), Size (DWORD), then PROCESSOR_RELATIONSHIP:
        # Flags (BYTE), EfficiencyClass (BYTE), ...
        rel, item = ctypes.c_uint32.from_buffer(buf, off).value, ctypes.c_uint32.from_buffer(buf, off + 4).value
        if item == 0:
            break
        if rel == 0:
            classes.append(ctypes.c_ubyte.from_buffer(buf, off + 9).value)
        off += item
    if not classes:
        return None
    top = max(classes)
    return len(classes), sum(1 for c in classes if c == top)


def _linux_cores() -> Optional[tuple]:
    base = Path("/sys/devices/system/cpu")
    cores = {}
    for cpu in base.glob("cpu[0-9]*"):
        try:
            key = ((cpu / "topology" / "physical_package_id").read_text().strip(),
                   (cpu / "topology" / "core_id").read_text().strip())
        except OSError:
            continue
        cores.setdefault(key, cpu.name)
    if not cores:
        return None
    phys = len(cores)
    pmu = Path("/sys/devices/cpu_core/cpus")                       # Intel hybrid: P-core logical CPU list
    if pmu.exists():
        logical = _expand_cpu_list(pmu.read_text().strip())
        p_cores = {k for k, name in cores.items() if int(name[3:]) in logical}
        if p_cores:
            return phys, len(p_cores)
    caps = {}
    for key, name in cores.items():
        try:
            caps[key] = int((base / name / "cpu_capacity").read_text().strip())
        except (OSError, ValueError):
            pass
    if caps and len(set(caps.values())) > 1:                       # ARM big.LITTLE: the biggest capacity
        top = max(caps.values())
        return phys, sum(1 for v in caps.values() if v == top)
    return phys, phys


def _expand_cpu_list(text: str) -> set:
    out = set()
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part.strip().isdigit():
            out.add(int(part))
    return out


def _mac_cores() -> Optional[tuple]:
    def sysctl(name):
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2)
        return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None
    phys = sysctl("hw.physicalcpu")
    perf = sysctl("hw.perflevel0.physicalcpu")
    return (phys, perf or phys) if phys else None


@lru_cache(maxsize=1)
def cores() -> tuple:
    """(physical cores, performance cores)."""
    found = None
    try:
        if sys.platform == "win32":
            found = _windows_cores()
        elif sys.platform == "darwin":
            found = _mac_cores()
        else:
            found = _linux_cores()
    except Exception:  # noqa: BLE001 - detection is best effort; the fallback is always valid
        found = None
    if not found:
        phys = max(1, (os.cpu_count() or 2) // 2)
        return phys, phys
    phys, perf = found
    phys = max(1, int(phys))
    return phys, max(1, min(int(perf), phys))


def perf_cores() -> int:
    return cores()[1]


def default_threads() -> int:
    try:
        cap = int(os.environ.get("KIT_MAX_THREADS", "16"))
    except ValueError:
        cap = 16
    return max(1, min(perf_cores(), cap))

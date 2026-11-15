"""Shared, app-neutral runtime kit (vendored into each app by sync_shared_kit.py; edit the canonical copy only).

Modules:
  gpu_lease      pinned Ollama load options + a cross-process model lease
  plugin_intent  build-vs-update interpretation of loosely worded plugin requests
  build_kit      staged plugin-builder helpers (test normalization, retry policy, disputed-case handling, shape check)
  deps           what plugins import; installs missing packages; rejects faked results
  cpu_topology   physical performance-core count (num_thread)
  gpu_route      hybrid chat routing: the CPU model only while the GPU is busy
  plugin_runner  isolated plugin runs + the GPU-import guard (requires_gpu)
  plugin_pipeline  Research -> Plan -> Execute, reflection before retries, the 3-attempt cap + clarification
"""
KIT_VERSION = "1.0.0"

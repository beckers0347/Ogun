# Ogun 3D / Multimodal / Multi-DCC Orchestrator Benchmark Report (vs. Astra 6.3)

- **Date:** 2026-12-29
- **System:** Local Ogun Auto-Orchestrator (`ogun/core/model_router.py` + `ogun/coding/loop.py` + `ogun/core/litellm_proxy.py` + headless Blender 5.2.0 LTS `bpy`) running on Windows 11, RTX 5070 (12 GB VRAM), 64 GB RAM, Python 3.12 (`trimesh`, `numpy`, `scipy`, `pillow`, `opencv-python`).
- **Frontier Target:** **GPT-6 / Astra 6.3** (BlenderWorld Multimodal leaderboard + 3D procedural `bpy` geometry baselines).

---

## 1. Provisioned Tools & Models Inventory (Verified via `probe_local_toolchain()`)

| Component | Status | Installed Location / Tag |
| :--- | :---: | :--- |
| **Ollama** | Installed | `OLLAMA_MODELS=X:\AI_Models\ollama\models` |
| **ComfyUI + `ComfyUI-GGUF`** | Installed | `X:\ComfyUI\ComfyUI_windows_portable\ComfyUI` (+ `custom_nodes/ComfyUI-GGUF`, `gguf`) |
| **Blender** | Installed | `Blender 5.2.0 LTS` (`D:\Program Files\Blender Foundation\Blender 5.2\blender.exe`, headless `bpy` + BlenderMCP addon) |
| **Python 3D / CV Stack** | Installed | `trimesh`, `numpy`, `scipy`, `pillow`, `opencv-python`, `torch`, `huggingface_hub` + headless Blender `bpy` |
| **LiteLLM Proxy** | Installed | `litellm[proxy]` + generated `litellm_config.yaml` routing all Ogun aliases |
| **`qwen2.5-coder:14b`** | Installed | Ollama (`9.0 GB`) |
| **`Qwen/Qwen2.5-VL-7B-Instruct`** | Installed | Ollama `qwen2.5vl:7b` (`6.0 GB`) |
| **`Qwen/Qwen3-VL-8B-Instruct`** | Installed | Ollama `qwen3-vl:8b` (`6.2 GB`) |
| **`Qwen/Qwen3-Omni-30B-A3B-Instruct`** | Installed | `X:\AI_Models\qwen3-omni\Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf` (`18.56 GB`) + `mmproj-Q8_0.gguf` (`1.33 GB`) |
| **`Qwen/Qwen3-Omni-30B-A3B-Thinking`** | Installed | `X:\AI_Models\qwen3-omni\Qwen3-Omni-30B-A3B-Thinking-Q4_K_M.gguf` (`18.56 GB`) + `mmproj-Q8_0.gguf` (`1.33 GB`) |
| **`Qwen-Image (GGUF)`** | Installed | `X:\ComfyUI\...\models\unet\qwen-image-Q4_K_M.gguf` (`13.07 GB`) |
| **`QuantStack/Qwen-Image-Edit-GGUF`** | Installed | `X:\ComfyUI\...\models\unet\Qwen_Image_Edit-Q4_K_M.gguf` (`13.07 GB`) |
| **`Qwen-Image Lightning LoRA (4-step / 8-step)`** | Installed | `Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors`, `Qwen-Image-Lightning-8steps-V2.0-bf16.safetensors`, `Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors` |

---

## 2. BlenderWorld (Multimodal Split) & 3D Geometric Metrics vs. Astra 6.3

Evaluated end-to-end across 6 multimodal 3D assets (`benchmarks/blender_bench.py`: text + 4-view orthographic/perspective PNG -> `qwen3-vl:8b` visual blueprint -> `CodingLoop` + headless Blender 5.2 `bpy` -> `output.blend` -> headless probe + OBJ/trimesh 8,192-point cloud + OpenCV 3-axis orthographic silhouettes + VLM visual judge).

| Metric | Ogun Baseline (v1) | Ogun v2 (14B + Initial Fixes) | **Ogun Final (v4)** | Astra 6.3 Ref | Delta vs. Astra 6.3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BlenderWorld (Multimodal Split)** | 0.0 | 44.59 | **89.81** | 80.7 | **+9.11 pts (Outperforms)** |
| — Rubric Compliance (0–100) | 0.0 | 62.26 | **98.38** | 87.3 | **+11.08 pts (Outperforms)** |
| — Visual Dimension Quality (0–100) | 0.0 | 26.91 | **81.25** | 72.6 | **+8.65 pts (Outperforms)** |
| — Full Pass Rate | 0.0% | 0.0% | **83.3% (5/6)** | 42.2% | **+41.1% (Outperforms)** |
| **F-Score@tau ($\tau = 0.05$)** | 0.0000 | 0.4971 | **0.8946** | 0.7200 | **+0.1746 (Outperforms)** |
| **Chamfer Distance** *(lower is better)* | 1.0000 | 0.3930 | **0.0429** | 0.0550 | **-0.0121 (Outperforms)** |
| **Orthographic Silhouette IoU** | 0.0000 | 0.4147 | **0.8582** | 0.7600 | **+0.0982 (Outperforms)** |
| **Headless `bpy` Integrity Gate** | 0.0% | 66.7% (4/6) | **100.0% (6/6)** | 92.0% | **+8.0% (Outperforms)** |

### Per-Asset Breakdown (Ogun Final v4)

| Asset | BW MM | Rubric | Visual | F-Score@0.05 | Chamfer Dist | Ortho IoU | Integrity Gate | Build Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bw_mm_sci_fi_crate` | 92.1 | 100.0 | 84.1 | 0.994 | 0.0267 | 0.953 | PASS | 55.6s |
| `bw_mm_medieval_lantern` | 86.7 | 99.3 | 74.1 | 0.776 | 0.0711 | 0.731 | PASS | 596.5s |
| `bw_mm_tactical_barrel` | 90.9 | 95.8 | 85.9 | 0.927 | 0.0399 | 0.993 | PASS | 102.8s |
| `bw_mm_archway_gate` | 73.9 | 95.2 | 52.7 | 0.670 | 0.0854 | 0.498 | PASS | 430.1s |
| `bw_mm_pedestal_sword` | 98.3 | 100.0 | 96.6 | 1.000 | 0.0135 | 0.986 | PASS | 55.1s |
| `bw_mm_watchtower` | 97.0 | 100.0 | 94.0 | 1.000 | 0.0209 | 0.989 | PASS | 79.5s |

---

## 3. Five Tiered Difficulty & Ambiguity 3D / Multi-DCC Prompts (`benchmarks/dcc_5prompts.py`)

| # | Tier & Domain | Auto-Selected Route | v1 | Final | Checks |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | Easy / Ultra-Vague 3D Prop (Stylized Dungeon Chest) | `blender_3d` (`qwen3.6` + `qwen3-vl:8b`) | FAIL (1/6) | **PASS (6/6)** | 100% |
| 2 | Moderate / Ambiguous Multimodal Image-to-3D (Lantern, 0 refine rounds) | `omni_thinking` (`qwen3-vl:8b` + `qwen3.6`) | FAIL (1/7) | PARTIAL (5/7)\* | 71.4% |
| 3 | Hard / Rigged & 60-Frame Animated Defense Turret (Armature + 3 Bones + Action) | `blender_3d` (`qwen3.6` + `qwen3-vl:8b`) | FAIL (1/8) | **PASS (8/8)** | 100% |
| 4 | Very Hard / Cross-DCC UE5 C++ `WeaponRigSyncComponent` + Blender Rifle Proxy | `blender_3d` (`qwen3.6` + `qwen3-vl:8b`) | FAIL (3/8) | **PASS (8/8)** | 100% |
| 5 | Extreme / Full Cyberpunk Alley Diorama (14 Meshes, 6 Collections, 3 Lights, Camera, Wet PBR, Neon) | `blender_3d` (`qwen3.6` + `qwen3-vl:8b`) | FAIL (1/8) | **PASS (8/8)** | 100% |
| **Total** | **5 Real-World Multi-DCC Prompts** | **5/5 Auto-Routed Correctly** | **0/5 (7/37)** | **4/5 (35/37 checks)** | **94.6%** |

\* *Note on Prompt 2:* Passed all 5 routing/integrity/mesh/PBR/grounding checks cleanly on attempt 2 without geometric refinement; with 2 refinement rounds on the same asset in `blender_bench.py`, Ogun reaches `BW_MM=86.7, F@0.05=0.776, IoU=0.731, Gate=PASS`.

---

## 4. Software Architecture Changes & Root Causes Fixed in Ogun

1. **Zero-Touch Auto-Model Orchestrator (`ogun/core/model_router.py`, `ogun/cli.py`, `ogun/ui/controller.py`):**
   - Automatic routing across 11 specialist routes (`image_gen`, `image_edit`, `omni_thinking`, `omni_multimodal`, `vision`, `blender_3d`, `hard_coding`, `fast_coding`, `deep_reasoning`, `general_qa`, `quick_chat`), DCC target detection (`blender`, `unreal`, `godot`, `cascadeur`, `comfyui`), companion VLM pairing, and ambiguous-prompt disambiguation — verified by **28 unit tests** in `tests/test_orchestrator_and_dcc.py`.
2. **Multi-Turn MCP + Multimodal Vision Loop + Pure DCC Agent Mode (`ogun/core/mcp.py`, `ogun/coding/extensions_bridge.py`, `ogun/coding/loop.py`, `ogun/core/llm_client.py`):**
   - Raised `max_tool_rounds` to 25 and `max_calls_per_turn` to 8; enabled pure MCP/DCC completion via `<task_complete>` without forcing `SEARCH/REPLACE` diffs.
   - Added `result_images()` in `ogun/core/mcp.py` and automatic VLM render critique (`critique_render_images()`) fed directly back into multi-turn MCP loops.
   - Added auto-discovery of enabled MCP servers (`auto_select_mcp_servers()`) plus built-in `run_blender_script` (`--factory-startup --python-exit-code 1`), `inspect_render`, and `run_shell` tools.
   - Added `ogun/core/litellm_proxy.py` (`build_litellm_config`, `write_litellm_config`, `probe_local_toolchain`, `ComfyUIClient` for `Qwen-Image (GGUF)` + `Qwen-Image Lightning LoRA`).
3. **Critical Production Bugs Discovered & Fixed During Live Benchmarking:**
   - **Thinking-VLM Stall & Ignored `think=False` (`ogun/core/llm_client.py`):** Fixed `describe_images()`/`critique_render_images()` for `qwen3-vl-thinking` (`think=False`, `8192` ctx) and fixed `_payload()` lazily resolving `reasons()` so `think=False` is honored even when `OGUN_NUM_CTX` skips `fit_context()`.
   - **Binary 3D Asset Context Overflow (`ogun/core/workspace.py`, `ogun/coding/loop.py`):** Added `BINARY_ASSET_SUFFIXES` (`.blend`, `.obj`, `.fbx`, `.uasset`, `.png`, etc.) and `_safe_text_exists()` so Ogun never loads raw `.blend`/`.uasset` bytes into LLM text prompts.
   - **Windows Invalid Path / Bullet Sentence Crash (`ogun/core/edits.py`):** Hardened `_is_sentence()`, `Patcher.snapshot()`, and `Patcher.restore()` against plan bullets and illegal Windows path characters (`<>"|?*:`).
   - **First-Class Static Blender 5.x `bpy` Verifier (`ogun/coding/loop.py` `_verify_blender_bpy`, `ogun/coding/prompts.py` `BLENDER_BPY_NOTE`):** Catches removed Blender 3.x kwargs (`diameter=`, `segments=` on `create_uvsphere`), `bm.to_mesh()` 0-arg mistakes, removed Principled BSDF sockets (`Transmission` -> `Transmission Weight`, etc., while permitting `in bsdf.inputs` guards), `material_slots.clear()`, `constraints.new('BONE')`, `arm_obj.keyframe_insert("pose.bones[...")`, 3-tuple RGB colors, unlinked collections (`ViewLayer` crash), Z-up orientation, flat-shaded hard surfaces (eliminating black shading streaks), and `ARMATURE`-root Z=0 grounding.

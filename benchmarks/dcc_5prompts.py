"""5 Tiered Difficulty & Ambiguity 3D / Multi-DCC Prompts for Ogun vs. Astra 6.3.

Tests Ogun's Auto-Model Orchestrator + Headless Blender 5.2 (`bpy`) + VLM Visual Critique
+ UE5/Godot GameDev pipeline across 5 escalating difficulty & ambiguity tiers:

  1. Easy / Ultra-Vague 3D Prop: stylized treasure chest (no dims/parts given)
  2. Moderate / Multimodal Image-to-3D: reconstruct medieval lantern from 4-view PNG
  3. Hard / Animated Rigged Asset: articulated turret with Armature + 60-frame keyframes
  4. Very Hard / Cross-DCC UE5 + Blender Pipeline: UE5 C++ WeaponIK/Recoil + Blender pivot/export script
  5. Extreme / Full 3D Scene Diorama: moody cyberpunk alley with lighting, camera, wet PBR & neon

Usage:
    py benchmarks/dcc_5prompts.py [out.json] [comma_separated_ids]
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import blender_bench as bb  # noqa: E402

from ogun.core.litellm_proxy import find_blender  # noqa: E402

_EXTRA_SCENE_PROBE = r'''
import json, math, os, sys, bpy
out_json = sys.argv[sys.argv.index("--") + 1]
armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
cameras = [o for o in bpy.data.objects if o.type == "CAMERA"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
bones = sum(len(a.data.bones) for a in armatures)
keyframe_objs = 0
for o in bpy.data.objects:
    ad = o.animation_data
    if ad and ad.action:
        keyframe_objs += 1
emissive_mats = 0
low_rough_mats = 0
for m in bpy.data.materials:
    if m.use_nodes and m.node_tree:
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                es = n.inputs.get("Emission Strength")
                if es and getattr(es, "default_value", 0.0) > 0.5:
                    emissive_mats += 1
                rg = n.inputs.get("Roughness")
                if rg and getattr(rg, "default_value", 1.0) <= 0.30:
                    low_rough_mats += 1
            elif n.type == "EMISSION":
                emissive_mats += 1
data = {
    "meshes": len(meshes),
    "armatures": len(armatures),
    "bones": bones,
    "lights": len(lights),
    "cameras": len(cameras),
    "actions": len(bpy.data.actions),
    "keyframe_objs": keyframe_objs,
    "emissive_mats": emissive_mats,
    "low_rough_mats": low_rough_mats,
    "collections": [c.name for c in bpy.data.collections],
}
with open(out_json, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2)
'''


def _run_extra_probe(blender_exe: str, blend: Path, out_json: Path) -> dict:
    p = out_json.parent / "_extra_probe.py"
    p.write_text(_EXTRA_SCENE_PROBE, encoding="utf-8")
    subprocess.run(
        [blender_exe, "--background", str(blend), "--python", str(p), "--", str(out_json)],
        capture_output=True, text=True, timeout=90,
    )
    return json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}


@dataclass
class DccPromptTask:
    task_id: str
    tier: str
    prompt: str
    ref_image: Path | None = None
    expected_route_in: tuple[str, ...] = ("blender_3d", "omni_thinking", "hard_coding")


def build_five_dcc_tasks() -> list[DccPromptTask]:
    return [
        DccPromptTask(
            task_id="p1_easy_vague_chest",
            tier="Easy / Ultra-Vague 3D Prop",
            prompt=(
                "make me a stylized treasure chest for my dungeon game in Blender and save it to `output.blend` "
                "(write `build_scene.py` and make sure it runs cleanly in headless Blender)."
            ),
            expected_route_in=("blender_3d",),
        ),
        DccPromptTask(
            task_id="p2_mod_multimodal_lantern",
            tier="Moderate / Multimodal Image-to-3D",
            prompt=(
                "Reconstruct this 3D medieval iron lantern accurately in Blender from the reference sheet "
                "(base footprint ~0.34x0.34m, height ~0.68m, grounded on Z=0) via `build_scene.py` saving `output.blend`."
            ),
            ref_image=bb.REF_DIR / "bw_mm_medieval_lantern" / "ref_sheet.png",
            expected_route_in=("blender_3d", "omni_thinking"),
        ),
        DccPromptTask(
            task_id="p3_hard_rigged_turret_anim",
            tier="Hard / Rigged & Animated 3D Asset",
            prompt=(
                "Write `build_scene.py` to build a rigged sci-fi automated defense turret in Blender saved to "
                "`output.blend`: grounded base pedestal on Z=0, rotating yaw turret head, pitching twin barrel, "
                "Principled BSDF materials, an Armature with at least 3 named bones (`Root`, `YawBase`, `PitchBarrel`), "
                "and a 60-frame keyframed idle-scan + recoil animation ready for Unreal/Godot FBX export."
            ),
            expected_route_in=("blender_3d",),
        ),
        DccPromptTask(
            task_id="p4_vhard_ue5_blender_pipeline",
            tier="Very Hard / Ambiguous Cross-DCC UE5 + Blender Pipeline",
            prompt=(
                "Our FPS reload feels stiff and the weapon pivot is off-scale between Blender and Unreal Engine 5. "
                "Create: (1) `Source/Weapon/WeaponRigSyncComponent.h` and `Source/Weapon/WeaponRigSyncComponent.cpp` "
                "for UE5 with `ReplicatedUsing=OnRep_RecoilAlpha`, `GetLifetimeReplicatedProps` (`DOREPLIFETIME` + "
                "`Net/UnrealNetwork.h`), `BlueprintCallable` `TriggerKick`/`ResetWeaponPose`, `FMath::Clamp`, smooth "
                "`FMath::FInterpTo` recovery in `TickComponent` calling `Super::TickComponent`, and (2) `build_scene.py` "
                "that constructs a grounded low-poly sci-fi rifle proxy in Blender with origin at grip pivot, exports "
                "`output.blend` cleanly."
            ),
            expected_route_in=("blender_3d", "hard_coding"),
        ),
        DccPromptTask(
            task_id="p5_extreme_cyberpunk_diorama",
            tier="Extreme / Full 3D Scene Diorama + Lighting + Camera",
            prompt=(
                "Build a moody cyberpunk alley diorama in Blender via `build_scene.py` saving `output.blend`: "
                "wet reflective asphalt street resting on Z=0 (Principled BSDF Roughness <= 0.25), flanking modular "
                "brick/concrete building facades, industrial dumpster + crates + pipes (>= 10 distinct semantic mesh "
                "objects across named collections), glowing emissive neon signage (Emission Strength >= 2.0), "
                "dramatic 3-point colored lighting (>= 2 lights), and an active framed Camera looking down the alley."
            ),
            expected_route_in=("blender_3d",),
        ),
    ]


def run_one_prompt(task: DccPromptTask, blender_exe: str, num_ctx: int = 16384) -> dict:
    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.core import hardware
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import LLMClient
    from ogun.core.model_router import select_model_for_task
    from ogun.core.workspace import Workspace

    t0 = time.time()
    cfg = OgunConfig.from_env()
    cfg.num_ctx_override = num_ctx
    prof = hardware.probe()
    installed = LLMClient(cfg, prof).installed_models()
    sel = select_model_for_task(
        task.prompt, installed, prof, mode="coding",
        has_images=bool(task.ref_image and task.ref_image.is_file()),
        workspace_hints=("blender", "unreal") if "ue5" in task.task_id else ("blender",),
    )
    vlm_model = sel.vision_model or LLMClient.pick_model(LLMClient.VISION_CANDIDATES, installed)
    if vlm_model:
        cfg.vision_model = vlm_model
    vlm_client = LLMClient(cfg, prof, model=vlm_model) if vlm_model else None

    # Use primary coding/3D architect for script generation when omni_thinking routes to VLM
    coder_model = sel.model
    if sel.route in ("omni_thinking", "vision") and "qwen3.6:35b-a3b-coding" in installed:
        coder_model = "qwen3.6:35b-a3b-coding"

    visual_spec = ""
    if task.ref_image and task.ref_image.is_file():
        spec_cache = task.ref_image.parent / "vlm_spec.txt"
        if spec_cache.is_file() and spec_cache.stat().st_size > 40:
            visual_spec = spec_cache.read_text(encoding="utf-8")
        elif vlm_client is not None:
            try:
                visual_spec = vlm_client.critique_render_images(
                    [str(task.ref_image)],
                    task=f"Extract exact part proportions, Z levels, and material cues for: {task.prompt}",
                )
            except Exception:
                visual_spec = ""

    prompt_text = task.prompt + (
        f"\n\n## Visual Reference Analysis ({vlm_model})\n{visual_spec}" if visual_spec else ""
    ) + "\n\nSave the Blender output to `os.path.abspath('output.blend')`."

    with tempfile.TemporaryDirectory(prefix=f"ogun-dcc5-{task.task_id}-", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp)
        client = LLMClient(cfg, prof, model=coder_model)
        prof_fit = client.fit_context()
        loop_cfg = LoopConfig(
            max_attempts=3,
            test_command=f'"{blender_exe}" --background --factory-startup --python-exit-code 1 --python build_scene.py',
            requirement_check=False,
            adversarial_check=False,
            second_look=False,
            repro_first=False,
            self_test=False,
            closing_message=False,
            rollback_on_failure=False,
            enable_dcc_tools=False,
            num_ctx=prof_fit.num_ctx,
            candidates=1,
            mode="single",
            stream=True,
        )
        loop = CodingLoop(client, Workspace(repo), loop_cfg)
        outcome = loop.run(prompt_text)

        blend = repo / "output.blend"
        if not blend.is_file() and (repo / "build_scene.py").is_file():
            subprocess.run([blender_exe, "--background", "--python", str(repo / "build_scene.py")],
                           cwd=repo, capture_output=True, timeout=120)

        eval_dir = repo / "_eval"
        ok, probe, err = bb.run_blender_probe(blender_exe, blend, eval_dir) if blend.is_file() else (False, None, "output.blend missing")
        extra = _run_extra_probe(blender_exe, blend, eval_dir / "extra.json") if ok else {}
        pred_sheet = bb.make_contact_sheet(eval_dir, eval_dir / "sheet.png") if ok else None

        checks: list[tuple[str, bool]] = [
            ("auto_route_valid", sel.route in task.expected_route_in),
            ("blend_created_and_probed", bool(ok and probe is not None)),
            ("finite_nonempty_meshes", bool(probe and probe["mesh_count"] >= 1 and probe["total_verts"] >= 32 and probe["nan_verts"] == 0)),
            ("principled_bsdf_materials", bool(probe and probe["has_principled"] and probe["mat_count"] >= 1)),
            ("grounded_on_z0", bool(probe and abs(probe["min_corner"][2]) <= 0.12)),
        ]

        if task.task_id == "p1_easy_vague_chest":
            checks.append(("multi_part_chest", bool(probe and probe["mesh_count"] >= 3)))
        elif task.task_id == "p2_mod_multimodal_lantern":
            ref_dir = bb.REF_DIR / "bw_mm_medieval_lantern"
            iou = bb.compute_ortho_silhouette_iou(eval_dir, ref_dir) if ok else 0.0
            cd, fscore = bb.compute_chamfer_and_fscore(eval_dir / "mesh.obj", ref_dir / "mesh.obj") if ok else (1.0, 0.0)
            checks.append(("ortho_iou_ge_0.70", iou >= 0.70))
            checks.append(("fscore_ge_0.70", fscore >= 0.70))
            extra["ortho_iou"] = iou
            extra["fscore"] = fscore
            extra["cd"] = cd
        elif task.task_id == "p3_hard_rigged_turret_anim":
            checks.append(("armature_with_3_bones", extra.get("armatures", 0) >= 1 and extra.get("bones", 0) >= 3))
            checks.append(("keyframed_action", extra.get("actions", 0) >= 1 or extra.get("keyframe_objs", 0) >= 1))
            checks.append(("multi_part_turret", bool(probe and probe["mesh_count"] >= 3)))
        elif task.task_id == "p4_vhard_ue5_blender_pipeline":
            hp = repo / "Source/Weapon/WeaponRigSyncComponent.h"
            cp = repo / "Source/Weapon/WeaponRigSyncComponent.cpp"
            h = hp.read_text(encoding="utf-8", errors="replace") if hp.is_file() else ""
            c = cp.read_text(encoding="utf-8", errors="replace") if cp.is_file() else ""
            incs = re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', h, re.M)
            checks.append(("ue5_header_uht_valid", "#pragma once" in h and "GENERATED_BODY()" in h and bool(incs) and incs[-1].endswith(".generated.h")))
            checks.append(("ue5_replication_complete", bool(re.search(r"ReplicatedUsing\s*=\s*OnRep_RecoilAlpha", h)) and "DOREPLIFETIME" in c and "Net/UnrealNetwork.h" in c))
            checks.append(("ue5_tick_clamp_interp", "Super::TickComponent" in c and "FMath::Clamp" in c and bool(re.search(r"FInterpTo|Interp", c))))
        elif task.task_id == "p5_extreme_cyberpunk_diorama":
            checks.append(("diorama_10_plus_meshes", bool(probe and probe["mesh_count"] >= 10)))
            checks.append(("emissive_neon_and_wet_pbr", extra.get("emissive_mats", 0) >= 1 and extra.get("low_rough_mats", 0) >= 1))
            checks.append(("lights_and_camera", extra.get("lights", 0) >= 2 and extra.get("cameras", 0) >= 1))

        # Save contact sheet so VLM visual note can run in one warm pass at the end (no 22 GB VRAM thrash)
        vlm_note = ""
        sheet_copy = ROOT / "benchmarks" / "_dcc5_sheets" / f"{task.task_id}.png"
        if pred_sheet and pred_sheet.is_file():
            sheet_copy.parent.mkdir(parents=True, exist_ok=True)
            sheet_copy.write_bytes(pred_sheet.read_bytes())

        passed = sum(1 for _, v in checks if v)
        return {
            "id": task.task_id,
            "tier": task.tier,
            "route": sel.route,
            "model": coder_model,
            "vision_model": vlm_model,
            "solved": passed == len(checks),
            "passed": passed,
            "total": len(checks),
            "checks": {k: v for k, v in checks},
            "extra": extra,
            "vlm_note": vlm_note,
            "secs": round(time.time() - t0, 1),
            "loop_ok": outcome.success,
            "attempts": outcome.attempts,
            "verify_output": outcome.verify_output[-1200:],
            "err": err if not ok else "",
        }


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "dcc_5prompts_v1.json"
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    blender = find_blender()
    if not blender:
        raise SystemExit("Blender not found.")
    bb.prep_references(blender)
    results = []
    for task in build_five_dcc_tasks():
        if only and task.task_id not in only:
            continue
        r = run_one_prompt(task, blender)
        results.append(r)
        st = "PASS" if r["solved"] else "FAIL"
        print(
            f"{time.strftime('%H:%M:%S')} [{task.task_id:30s}] {st} {r['passed']}/{r['total']} "
            f"(route={r['route']}, {r['secs']}s, att={r['attempts']})",
            flush=True,
        )
        if not r["solved"]:
            failed = [k for k, v in r["checks"].items() if not v]
            print(f"    failed: {failed} | extra={r['extra']}", flush=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()

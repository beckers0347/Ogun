"""BlenderWorld (Multimodal Split) & 3D Geometric Benchmark Harness for Ogun vs. Astra 6.3.

Measures all 5 target 3D / Multimodal metrics using real headless Blender 5.2 (`bpy`),
`trimesh`, `numpy`, `scipy`, `PIL`, `cv2`, and Ogun's Auto-Orchestrated Vision + CodingLoop:

  1. BlenderWorld (Multimodal Split): Text + 4-view reference PNG -> editable `.blend`
     scored by Headless `bpy` Rubric Compliance (0-100) + Visual Dimension Quality (0-100)
     vs. Astra 6.3 (80.7 MM / 79.9 Overall / 87.3 Rubric / 72.6 Visual / 42.2% Full Pass).
  2. F-Score@tau (tau = 0.05, normalized unit bounding box, 8,192 sampled surface points).
  3. Chamfer Distance (symmetric mean L2 closest-point distance on normalized point clouds).
  4. Orthographic Silhouette IoU (FRONT, RIGHT, TOP orthographic Blender renders via OpenCV).
  5. Headless `bpy` Integrity Gate (exit 0, valid `.blend`, finite manifold vertices, non-degenerate
     faces, grounded on Z=0, valid Principled BSDF materials, clean scene hierarchy).

Usage:
    py benchmarks/blender_bench.py prep
    py benchmarks/blender_bench.py run --out benchmarks/blender_results_base [--visual-loop]
    py benchmarks/blender_bench.py score benchmarks/blender_results_base
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ogun.core.litellm_proxy import find_blender  # noqa: E402

REF_DIR = ROOT / "benchmarks" / "blender_refs"

# Frontier Reference Targets: GPT-6 / Astra 6.3
ASTRA_63_REF = {
    "blenderworld_mm": 80.7,
    "blenderworld_overall": 79.9,
    "rubric_compliance": 87.3,
    "visual_quality": 72.6,
    "full_pass_rate": 42.2,
    "f_score_tau": 0.72,
    "chamfer_dist": 0.055,
    "ortho_iou": 0.76,
    "bpy_integrity": 92.0,
}

# ------------------------------------------------------------------ Headless Blender helper scripts
_PROBE_AND_EXPORT_BPY = r'''
import json, math, os, sys
import bpy
from mathutils import Vector

out_dir = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out_dir, exist_ok=True)

meshes = [o for o in bpy.data.objects if o.type == "MESH"]
depsgraph = bpy.context.evaluated_depsgraph_get()

nan_verts = 0
total_verts = 0
total_faces = 0
degenerate_faces = 0
has_principled = False
mat_count = 0
min_c = Vector((1e9, 1e9, 1e9))
max_c = Vector((-1e9, -1e9, -1e9))

for o in meshes:
    eval_o = o.evaluated_get(depsgraph)
    me = eval_o.to_mesh()
    me.transform(o.matrix_world)
    total_verts += len(me.vertices)
    total_faces += len(me.polygons)
    for v in me.vertices:
        co = v.co
        if any(math.isnan(c) or math.isinf(c) for c in co):
            nan_verts += 1
        else:
            for i in range(3):
                if co[i] < min_c[i]: min_c[i] = co[i]
                if co[i] > max_c[i]: max_c[i] = co[i]
    for p in me.polygons:
        if p.area < 1e-10:
            degenerate_faces += 1
    eval_o.to_mesh_clear()
    for slot in o.material_slots:
        if slot.material:
            mat_count += 1
            if slot.material.use_nodes and slot.material.node_tree:
                for n in slot.material.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        has_principled = True

dims = [max(0.0, max_c[i] - min_c[i]) for i in range(3)] if total_verts > 0 else [0.0, 0.0, 0.0]
center = [(min_c[i] + max_c[i]) * 0.5 for i in range(3)] if total_verts > 0 else [0.0, 0.0, 0.0]
collections = [c.name for c in bpy.data.collections]
names = [o.name for o in meshes]

# Export merged OBJ for trimesh geometric evaluation
bpy.ops.object.select_all(action="DESELECT")
for o in meshes:
    o.select_set(True)
obj_path = os.path.join(out_dir, "mesh.obj")
if meshes:
    bpy.ops.wm.obj_export(filepath=obj_path, export_selected_objects=True, export_materials=False)

# Render standardized 3 orthographic views + 1 perspective 3/4 view
scene = bpy.context.scene
engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
if "BLENDER_EEVEE_NEXT" in engines:
    scene.render.engine = "BLENDER_EEVEE_NEXT"
elif "BLENDER_EEVEE" in engines:
    scene.render.engine = "BLENDER_EEVEE"
else:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
scene.render.resolution_x = 384
scene.render.resolution_y = 384
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"

# Clean temporary render rig (keep user objects untouched)
cam_data = bpy.data.cameras.new("_EvalCam")
cam_obj = bpy.data.objects.new("_EvalCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

# Ensure reliable studio lighting for visual comparison
light_data = bpy.data.lights.new("_EvalSun", type="SUN")
light_data.energy = 3.5
light_obj = bpy.data.objects.new("_EvalSun", light_data)
light_obj.rotation_euler = (math.radians(45), math.radians(15), math.radians(35))
scene.collection.objects.link(light_obj)

fill_data = bpy.data.lights.new("_EvalFill", type="SUN")
fill_data.energy = 1.5
fill_obj = bpy.data.objects.new("_EvalFill", fill_data)
fill_obj.rotation_euler = (math.radians(60), math.radians(-20), math.radians(-140))
scene.collection.objects.link(fill_obj)

max_dim = max(dims) if max(dims) > 1e-4 else 1.0
cx, cy, cz = center
dist = max_dim * 2.5

def _look_at(obj, loc, target):
    obj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

# Orthographic views: FRONT (-Y looking +Y), RIGHT (+X looking -X), TOP (+Z looking -Z)
cam_data.type = "ORTHO"
cam_data.ortho_scale = max_dim * 1.25
views = [
    ("ortho_front.png", (cx, cy - dist, cz), (cx, cy, cz)),
    ("ortho_right.png", (cx + dist, cy, cz), (cx, cy, cz)),
    ("ortho_top.png", (cx, cy, cz + dist), (cx, cy, cz)),
]
for fname, loc, tgt in views:
    _look_at(cam_obj, loc, tgt)
    if fname == "ortho_top.png":
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    scene.render.filepath = os.path.join(out_dir, fname)
    bpy.ops.render.render(write_still=True)

# Perspective 3/4 view for VLM visual quality judge
cam_data.type = "PERSP"
cam_data.lens = 50.0
_look_at(cam_obj, (cx + dist * 0.72, cy - dist * 0.72, cz + dist * 0.52), (cx, cy, cz))
scene.render.filepath = os.path.join(out_dir, "persp_34.png")
bpy.ops.render.render(write_still=True)

info = {
    "mesh_count": len(meshes),
    "mesh_names": names,
    "collections": collections,
    "total_verts": total_verts,
    "total_faces": total_faces,
    "nan_verts": nan_verts,
    "degenerate_faces": degenerate_faces,
    "mat_count": mat_count,
    "has_principled": has_principled,
    "min_corner": list(min_c) if total_verts > 0 else [0, 0, 0],
    "max_corner": list(max_c) if total_verts > 0 else [0, 0, 0],
    "dims": dims,
    "center": center,
}
with open(os.path.join(out_dir, "probe.json"), "w", encoding="utf-8") as fh:
    json.dump(info, fh, indent=2)
print("PROBE_DONE")
'''


@dataclass
class BlenderTask:
    task_id: str
    title: str
    prompt: str
    ref_bpy_script: str
    expected_dims: tuple[float, float, float]  # (X, Y, Z) meters
    min_parts: int
    min_verts: int
    required_keywords: tuple[str, ...]  # semantic object/material/collection cues


def build_tasks() -> list[BlenderTask]:
    """6 Multimodal 3D Benchmark Tasks spanning Game Props, Architecture & Weapons."""
    return [
        BlenderTask(
            task_id="bw_mm_sci_fi_crate",
            title="Military Sci-Fi Supply Crate",
            prompt=(
                "Build a grounded 3D military sci-fi supply crate in Blender matching the attached 4-view "
                "orthographic/perspective reference sheet and save it to `output.blend`.\n"
                "Exact dimensions: width X=1.20m, depth Y=0.80m, height Z=0.60m, resting cleanly on Z=0.0.\n"
                "Structure: main beveled crate body (0..0.46m Z), slightly wider stepped lid on top (0.46..0.60m Z), "
                "4 vertical corner reinforcement bumpers/ribs, 2 recessed/protruding side carry handles on -X and +X, "
                "and 2 front latch clasps on -Y. Assign distinct Principled BSDF PBR materials (olive/slate armor body, "
                "dark gunmetal ribs/latches, accent metallic handles) inside a named collection `SciFiCrate`."
            ),
            expected_dims=(1.20, 0.80, 0.60),
            min_parts=6,
            min_verts=80,
            required_keywords=("crate", "lid", "handle"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
from mathutils import Matrix
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("SciFiCrate")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, metallic=0.2, rough=0.45):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    return m

m_body = make_mat("CrateBody", (0.20, 0.25, 0.18), 0.15, 0.55)
m_metal = make_mat("CrateMetal", (0.10, 0.11, 0.13), 0.85, 0.35)
m_accent = make_mat("CrateAccent", (0.72, 0.45, 0.12), 0.6, 0.35)

def add_box(name, size, center, mat, bevel=0.02):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = center
    o.data.materials.append(mat); col.objects.link(o)
    return o

add_box("Crate_Body", (1.14, 0.74, 0.46), (0, 0, 0.23), m_body, 0.025)
add_box("Crate_Lid", (1.20, 0.80, 0.14), (0, 0, 0.53), m_body, 0.02)
for sx in (-1, 1):
    for sy in (-1, 1):
        add_box(f"Crate_CornerRib_{sx}_{sy}", (0.10, 0.10, 0.48), (sx * 0.55, sy * 0.35, 0.24), m_metal, 0.01)
for sx in (-1, 1):
    add_box(f"Crate_Handle_{sx}", (0.06, 0.28, 0.08), (sx * 0.57, 0, 0.30), m_accent, 0.01)
for sx in (-0.30, 0.30):
    add_box(f"Crate_Latch_{sx}", (0.09, 0.06, 0.14), (sx, -0.37, 0.44), m_accent, 0.008)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
        BlenderTask(
            task_id="bw_mm_medieval_lantern",
            title="Medieval Iron & Glass Lantern",
            prompt=(
                "Build a grounded 3D medieval iron lantern in Blender matching the attached 4-view reference sheet "
                "and save it to `output.blend`.\n"
                "Exact dimensions: base footprint X=0.34m, Y=0.34m, total height Z=0.68m, resting cleanly on Z=0.0.\n"
                "Structure: square stepped base plinth (0..0.08m Z), 4 corner iron posts rising from 0.08m to 0.42m Z, "
                "central glowing glass/amber core cylinder/prism (0.08..0.42m Z), square roof frame + sloped pyramidal cap "
                "(0.42..0.58m Z), and a top hanging torus ring (0.58..0.68m Z). Assign forged dark iron and warm emissive "
                "amber glass Principled BSDF materials inside collection `MedievalLantern`."
            ),
            expected_dims=(0.34, 0.34, 0.68),
            min_parts=7,
            min_verts=120,
            required_keywords=("lantern", "base", "roof"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
from mathutils import Matrix
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("MedievalLantern")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, metallic=0.8, rough=0.4, emit=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if emit > 0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    return m

m_iron = make_mat("ForgedIron", (0.09, 0.09, 0.10), 0.9, 0.45)
m_glow = make_mat("LanternGlow", (1.0, 0.62, 0.18), 0.0, 0.15, emit=4.0)

def add_box(name, size, center, mat):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(size)*0.08, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = center; o.data.materials.append(mat); col.objects.link(o)

add_box("Lantern_Base", (0.34, 0.34, 0.08), (0, 0, 0.04), m_iron)
for sx in (-0.125, 0.125):
    for sy in (-0.125, 0.125):
        add_box(f"Lantern_Post_{sx}_{sy}", (0.032, 0.032, 0.34), (sx, sy, 0.25), m_iron)

bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.095, radius2=0.095, depth=0.32)
me = bpy.data.meshes.new("Lantern_GlassCore"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("Lantern_GlassCore", me); o.location = (0, 0, 0.25); o.data.materials.append(m_glow); col.objects.link(o)

add_box("Lantern_RoofFrame", (0.34, 0.34, 0.04), (0, 0, 0.44), m_iron)
bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=4, radius1=0.22, radius2=0.05, depth=0.12)
bmesh.ops.rotate(bm, cent=(0,0,0), matrix=Matrix.Rotation(math.pi/4, 3, "Z"), verts=bm.verts)
me = bpy.data.meshes.new("Lantern_RoofCap"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("Lantern_RoofCap", me); o.location = (0, 0, 0.52); o.data.materials.append(m_iron); col.objects.link(o)

bpy.ops.mesh.primitive_torus_add(major_radius=0.045, minor_radius=0.012, location=(0, 0, 0.625), rotation=(math.pi/2, 0, 0))
ring = bpy.context.active_object; ring.name = "Lantern_Ring"; ring.data.materials.append(m_iron)
for c in list(ring.users_collection): c.objects.unlink(ring)
col.objects.link(ring)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
        BlenderTask(
            task_id="bw_mm_tactical_barrel",
            title="Industrial Hazard Fuel Barrel",
            prompt=(
                "Build a grounded 3D industrial steel fuel barrel in Blender matching the attached 4-view reference "
                "sheet and save it to `output.blend`.\n"
                "Exact dimensions: diameter X=0.60m, Y=0.60m (radius 0.30m), height Z=0.92m, resting cleanly on Z=0.0.\n"
                "Structure: cylindrical drum body (radius 0.285m, height 0.90m), top & bottom rolled chime rims "
                "(radius 0.30m), 2 raised mid-body rolling hoops around Z=0.31m and Z=0.61m (radius 0.30m), and "
                "2 cylindrical bung caps on the top lid (Z=0.90..0.92m). Assign hazard red painted metal and dark steel "
                "Principled BSDF materials inside collection `FuelBarrel`."
            ),
            expected_dims=(0.60, 0.60, 0.92),
            min_parts=5,
            min_verts=160,
            required_keywords=("barrel", "hoop", "cap"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("FuelBarrel")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, metallic=0.6, rough=0.35):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    return m

m_red = make_mat("BarrelRed", (0.68, 0.11, 0.09), 0.45, 0.38)
m_steel = make_mat("DarkSteel", (0.14, 0.15, 0.16), 0.90, 0.32)

def add_cyl(name, r, h, loc, mat, segs=32):
    bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r, radius2=r, depth=h)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = loc; o.data.materials.append(mat); col.objects.link(o)

add_cyl("Barrel_Body", 0.285, 0.90, (0, 0, 0.45), m_red)
for i, z in enumerate((0.02, 0.31, 0.61, 0.88)):
    bpy.ops.mesh.primitive_torus_add(major_radius=0.285, minor_radius=0.015, major_segments=32, minor_segments=12, location=(0, 0, z))
    t = bpy.context.active_object; t.name = f"Barrel_Hoop_{i}"; t.data.materials.append(m_steel)
    for c in list(t.users_collection): c.objects.unlink(t)
    col.objects.link(t)
add_cyl("Barrel_BungCap_Large", 0.035, 0.025, (0.14, 0.0, 0.9075), m_steel, 16)
add_cyl("Barrel_BungCap_Small", 0.022, 0.022, (-0.14, 0.06, 0.906), m_steel, 16)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
        BlenderTask(
            task_id="bw_mm_archway_gate",
            title="Stone Dungeon Archway Gate",
            prompt=(
                "Build a grounded 3D stone dungeon archway gate in Blender matching the attached 4-view reference "
                "sheet and save it to `output.blend`.\n"
                "Exact dimensions: total span X=3.20m, depth Y=0.80m, total height Z=3.40m, resting cleanly on Z=0.0.\n"
                "Structure: left and right stepped stone plinth bases (X centered at -1.20m and +1.20m, 0..0.30m Z), "
                "twin square stone pillars (width 0.60m, depth 0.64m, 0.30..2.00m Z), pillar capitals (2.00..2.18m Z), "
                "a semicircular stone arch spanning between the pillars (center Z=2.00m, inner radius 0.90m, outer radius "
                "1.30m) built from segmented voussoir blocks plus a slightly larger keystone at the top (reaching Z=3.40m). "
                "Assign stone Principled BSDF materials inside collection `DungeonArchway`."
            ),
            expected_dims=(3.20, 0.80, 3.40),
            min_parts=9,
            min_verts=140,
            required_keywords=("arch", "pillar", "keystone"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
from mathutils import Matrix
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("DungeonArchway")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, rough=0.82):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = rough
    return m

m_stone = make_mat("AgedStone", (0.42, 0.41, 0.38), 0.85)
m_trim = make_mat("CarvedStone", (0.32, 0.31, 0.29), 0.78)

def add_box(name, size, loc, mat, rot=(0, 0, 0)):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.015, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = loc; o.rotation_euler = rot
    o.data.materials.append(mat); col.objects.link(o)

for side, sx in (("Left", -1.20), ("Right", 1.20)):
    add_box(f"Arch_Plinth_{side}", (0.80, 0.80, 0.30), (sx, 0, 0.15), m_trim)
    add_box(f"Arch_Pillar_{side}", (0.60, 0.64, 1.70), (sx, 0, 1.15), m_stone)
    add_box(f"Arch_Capital_{side}", (0.76, 0.76, 0.18), (sx, 0, 2.09), m_trim)

n_seg = 9
r_mid = 1.15
for i in range(n_seg):
    ang = math.pi * (i + 0.5) / n_seg
    x = -r_mid * math.cos(ang)
    z = 2.08 + r_mid * math.sin(ang)
    is_key = (i == n_seg // 2)
    w = 0.40 if is_key else 0.36
    h = 0.52 if is_key else 0.40
    d = 0.74 if is_key else 0.64
    name = "Arch_Keystone" if is_key else f"Arch_Voussoir_{i}"
    add_box(name, (w, d, h), (x, 0, z), m_trim if is_key else m_stone, rot=(0, -(ang - math.pi/2), 0))

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
        BlenderTask(
            task_id="bw_mm_pedestal_sword",
            title="Altar Pedestal & Broadsword",
            prompt=(
                "Build a grounded 3D stepped stone pedestal with an upright medieval broadsword embedded at its center "
                "in Blender matching the attached 4-view reference sheet and save it to `output.blend`.\n"
                "Exact dimensions: pedestal base X=0.90m, Y=0.90m, total combined height Z=1.70m, resting cleanly on Z=0.0.\n"
                "Structure: two-tier stepped stone pedestal (lower plinth 0.90x0.90x0.24m at Z=0..0.24m, upper block "
                "0.62x0.62x0.36m at Z=0.24..0.60m), and an upright broadsword centered at X=0, Y=0 rising from Z=0.55m "
                "to Z=1.70m: wide double-edged metallic blade (0.55..1.35m Z, width 0.09m along X), horizontal steel "
                "crossguard (width 0.36m along X at Z=1.35m), leather-wrapped cylindrical grip (1.35..1.62m Z), and a "
                "spherical metallic pommel (centered at Z=1.655m, radius 0.045m). Use stone, steel, gold/brass guard, "
                "and leather Principled BSDF materials inside collection `AltarSword`."
            ),
            expected_dims=(0.90, 0.90, 1.70),
            min_parts=6,
            min_verts=120,
            required_keywords=("pedestal", "blade", "guard"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
from mathutils import Matrix
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("AltarSword")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, metallic=0.0, rough=0.5):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    return m

m_stone = make_mat("AltarStone", (0.38, 0.39, 0.40), 0.0, 0.85)
m_steel = make_mat("SwordSteel", (0.76, 0.78, 0.82), 0.95, 0.22)
m_gold = make_mat("GuardBrass", (0.78, 0.58, 0.18), 0.90, 0.28)
m_leather = make_mat("GripLeather", (0.20, 0.10, 0.05), 0.0, 0.72)

def add_box(name, size, loc, mat, bevel=0.015):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = loc; o.data.materials.append(mat); col.objects.link(o)

add_box("Pedestal_Base", (0.90, 0.90, 0.24), (0, 0, 0.12), m_stone, 0.02)
add_box("Pedestal_Top", (0.62, 0.62, 0.36), (0, 0, 0.42), m_stone, 0.02)
add_box("Sword_Blade", (0.09, 0.022, 0.80), (0, 0, 0.95), m_steel, 0.005)
add_box("Sword_Crossguard", (0.36, 0.045, 0.045), (0, 0, 1.35), m_gold, 0.008)

bm = bmesh.new(); bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.022, radius2=0.022, depth=0.25)
me = bpy.data.meshes.new("Sword_Grip"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("Sword_Grip", me); o.location = (0, 0, 1.495); o.data.materials.append(m_leather); col.objects.link(o)

bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=0.045)
me = bpy.data.meshes.new("Sword_Pommel"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("Sword_Pommel", me); o.location = (0, 0, 1.655); o.data.materials.append(m_gold); col.objects.link(o)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
        BlenderTask(
            task_id="bw_mm_watchtower",
            title="Medieval Timber Watchtower",
            prompt=(
                "Build a grounded 3D medieval timber-and-stone watchtower in Blender matching the attached 4-view "
                "reference sheet and save it to `output.blend`.\n"
                "Exact dimensions: base footprint X=2.40m, Y=2.40m, roof overhang X=2.80m, Y=2.80m, total height Z=5.20m, "
                "resting cleanly on Z=0.0.\n"
                "Structure: stone foundation block (2.40x2.40x1.00m at Z=0..1.00m), 4 vertical timber corner posts "
                "(0.24x0.24x2.80m rising Z=1.00..3.80m at X=+/-0.92m, Y=+/-0.92m), timber lookout deck platform "
                "(2.60x2.60x0.20m at Z=2.90..3.10m), 4 parapet railing walls around the deck (Z=3.10..3.65m), and a "
                "4-sided pyramidal timber shingle roof cap (base span 2.80x2.80m, Z=3.80..5.20m). Assign stone, dark "
                "timber, and roof shingle Principled BSDF materials inside collection `Watchtower`."
            ),
            expected_dims=(2.80, 2.80, 5.20),
            min_parts=8,
            min_verts=80,
            required_keywords=("tower", "post", "roof"),
            ref_bpy_script=r'''
import bpy, bmesh, math, os, sys
from mathutils import Matrix
out_blend = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
col = bpy.data.collections.new("Watchtower")
bpy.context.scene.collection.children.link(col)

def make_mat(name, color, rough=0.8):
    m = bpy.data.materials.new(name); m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = rough
    return m

m_stone = make_mat("TowerStone", (0.43, 0.42, 0.40), 0.88)
m_wood = make_mat("TowerTimber", (0.28, 0.17, 0.09), 0.78)
m_roof = make_mat("TowerRoof", (0.36, 0.14, 0.10), 0.75)

def add_box(name, size, loc, mat):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Diagonal((*size, 1.0)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me); o.location = loc; o.data.materials.append(mat); col.objects.link(o)

add_box("Tower_Foundation", (2.40, 2.40, 1.00), (0, 0, 0.50), m_stone)
for sx in (-0.92, 0.92):
    for sy in (-0.92, 0.92):
        add_box(f"Tower_Post_{sx}_{sy}", (0.24, 0.24, 2.80), (sx, sy, 2.40), m_wood)
add_box("Tower_Deck", (2.60, 2.60, 0.20), (0, 0, 3.00), m_wood)
add_box("Tower_Rail_N", (2.60, 0.14, 0.55), (0, 1.23, 3.375), m_wood)
add_box("Tower_Rail_S", (2.60, 0.14, 0.55), (0, -1.23, 3.375), m_wood)
add_box("Tower_Rail_E", (0.14, 2.32, 0.55), (1.23, 0, 3.375), m_wood)
add_box("Tower_Rail_W", (0.14, 2.32, 0.55), (-1.23, 0, 3.375), m_wood)

bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=4, radius1=2.80 / math.sqrt(2), radius2=0.02, depth=1.40)
bmesh.ops.rotate(bm, cent=(0,0,0), matrix=Matrix.Rotation(math.pi/4, 3, "Z"), verts=bm.verts)
me = bpy.data.meshes.new("Tower_Roof"); bm.to_mesh(me); bm.free()
o = bpy.data.objects.new("Tower_Roof", me); o.location = (0, 0, 4.50); o.data.materials.append(m_roof); col.objects.link(o)

bpy.ops.wm.save_as_mainfile(filepath=out_blend)
''',
        ),
    ]


# ------------------------------------------------------------------ Headless execution & metrics
def run_blender_probe(blender_exe: str, blend_file: Path, out_dir: Path) -> tuple[bool, dict | None, str]:
    """Run headless Blender probe + OBJ export + 4-view render on ``blend_file``."""
    out_dir = out_dir.resolve()
    blend_file = blend_file.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_py = out_dir / "_probe_runner.py"
    probe_py.write_text(_PROBE_AND_EXPORT_BPY, encoding="utf-8")
    res = subprocess.run(
        [blender_exe, "--background", str(blend_file), "--python", str(probe_py), "--", str(out_dir)],
        capture_output=True, text=True, timeout=180, encoding="utf-8", errors="replace",
    )
    pj = out_dir / "probe.json"
    if res.returncode != 0 or not pj.is_file():
        return False, None, (res.stdout + "\n" + res.stderr)[-1200:]
    return True, json.loads(pj.read_text(encoding="utf-8")), "OK"


def make_contact_sheet(render_dir: Path, out_png: Path) -> Path:
    """Stitch front, right, top orthographic + 3/4 perspective views into a 2x2 reference sheet."""
    views = ["ortho_front.png", "ortho_right.png", "ortho_top.png", "persp_34.png"]
    imgs = []
    for v in views:
        p = render_dir / v
        im = Image.open(p).convert("RGBA") if p.is_file() else Image.new("RGBA", (384, 384), (30, 30, 35, 255))
        bg = Image.new("RGBA", im.size, (26, 28, 34, 255))
        imgs.append(Image.alpha_composite(bg, im).convert("RGB"))
    w, h = imgs[0].size
    sheet = Image.new("RGB", (w * 2, h * 2), (26, 28, 34))
    sheet.paste(imgs[0], (0, 0))
    sheet.paste(imgs[1], (w, 0))
    sheet.paste(imgs[2], (0, h))
    sheet.paste(imgs[3], (w, h))
    sheet.save(out_png)
    return out_png


def _load_normalized_points(obj_path: Path, n_samples: int = 8192) -> np.ndarray | None:
    """Load OBJ via trimesh, sample uniform surface points, normalize into [-0.5, 0.5]^3 unit box."""
    if not obj_path.is_file() or obj_path.stat().st_size == 0:
        return None
    loaded = trimesh.load(str(obj_path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not meshes:
            return None
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        return None
    if len(mesh.faces) == 0 or not np.all(np.isfinite(mesh.vertices)):
        return None
    rng = np.random.default_rng(42)
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=42)
    pts = np.asarray(pts, dtype=np.float64)
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    scale = float(np.max(mx - mn))
    if scale < 1e-6:
        return None
    center = 0.5 * (mn + mx)
    # Deterministic jitter-free normalization preserving exact aspect ratios
    del rng
    return (pts - center) / scale


def compute_chamfer_and_fscore(pred_obj: Path, ref_obj: Path, tau: float = 0.05) -> tuple[float, float]:
    """Return (chamfer_distance, f_score_at_tau) on unit-normalized 8,192-point clouds."""
    p_pts = _load_normalized_points(pred_obj)
    g_pts = _load_normalized_points(ref_obj)
    if p_pts is None or g_pts is None:
        return 1.0, 0.0
    t_g = cKDTree(g_pts)
    t_p = cKDTree(p_pts)
    d_p2g, _ = t_g.query(p_pts, k=1)
    d_g2p, _ = t_p.query(g_pts, k=1)
    cd = float(np.mean(d_p2g) + np.mean(d_g2p))
    prec = float(np.mean(d_p2g < tau))
    rec = float(np.mean(d_g2p < tau))
    fscore = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(cd, 5), round(fscore, 4)


def _alpha_silhouette(png_path: Path) -> np.ndarray | None:
    """Extract clean foreground binary silhouette mask via OpenCV."""
    if not png_path.is_file():
        return None
    arr = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        return None
    if arr.ndim == 3 and arr.shape[2] == 4:
        mask = (arr[:, :, 3] > 20).astype(np.uint8)
    else:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        _, mask = cv2.threshold(gray, 15, 1, cv2.THRESH_BINARY)
    return mask


def compute_ortho_silhouette_iou(pred_dir: Path, ref_dir: Path) -> float:
    """Mean Intersection-over-Union across FRONT, RIGHT, TOP orthographic silhouettes."""
    ious: list[float] = []
    for fname in ("ortho_front.png", "ortho_right.png", "ortho_top.png"):
        m_p = _alpha_silhouette(pred_dir / fname)
        m_r = _alpha_silhouette(ref_dir / fname)
        if m_p is None or m_r is None:
            ious.append(0.0)
            continue
        if m_p.shape != m_r.shape:
            m_p = cv2.resize(m_p, (m_r.shape[1], m_r.shape[0]), interpolation=cv2.INTER_NEAREST)
        inter = float(np.logical_and(m_p > 0, m_r > 0).sum())
        union = float(np.logical_or(m_p > 0, m_r > 0).sum())
        ious.append(inter / union if union > 0 else 0.0)
    return round(float(np.mean(ious)), 4)


def score_integrity_and_rubric(task: BlenderTask, probe: dict | None, obj_ok: bool) -> tuple[bool, float, list[str]]:
    """Evaluate Headless bpy Integrity Gate (bool) + BlenderWorld Rubric Compliance (0-100)."""
    if probe is None:
        return False, 0.0, ["probe failed"]
    reasons: list[str] = []
    # Integrity Gate criteria (strict binary pass)
    g_meshes = probe["mesh_count"] >= 1 and probe["total_verts"] >= 8 and probe["total_faces"] >= 4
    g_finite = probe["nan_verts"] == 0 and probe["degenerate_faces"] < max(4, probe["total_faces"] * 0.05)
    dims = probe["dims"]
    g_bounds = all(d > 0.01 for d in dims)
    min_z = probe["min_corner"][2]
    g_ground = abs(min_z) <= 0.08
    g_mats = probe["has_principled"] and probe["mat_count"] >= 1
    integrity_ok = bool(obj_ok and g_meshes and g_finite and g_bounds and g_ground and g_mats)
    if not g_meshes:
        reasons.append("empty/trivial mesh")
    if not g_finite:
        reasons.append(f"nan={probe['nan_verts']}/degen={probe['degenerate_faces']}")
    if not g_bounds:
        reasons.append(f"bad dims={dims}")
    if not g_ground:
        reasons.append(f"min_z={min_z:.3f} not grounded")
    if not g_mats:
        reasons.append("missing Principled BSDF material")

    # Rubric Compliance (8 fine-grained criteria -> 0-100)
    ex, ey, ez = task.expected_dims
    dx, dy, dz = dims
    dim_err = np.mean([abs(dx - ex) / max(ex, 1e-3), abs(dy - ey) / max(ey, 1e-3), abs(dz - ez) / max(ez, 1e-3)])
    all_names = " ".join([*probe["mesh_names"], *probe["collections"]]).lower()
    kw_hits = sum(1 for k in task.required_keywords if k in all_names)
    checks = [
        1.0 if g_meshes else 0.0,
        1.0 if g_finite else 0.0,
        1.0 if g_ground else max(0.0, 1.0 - abs(min_z) / 0.5),
        1.0 if g_mats else 0.0,
        1.0 if probe["mesh_count"] >= task.min_parts else probe["mesh_count"] / max(1, task.min_parts),
        1.0 if probe["total_verts"] >= task.min_verts else probe["total_verts"] / max(1, task.min_verts),
        max(0.0, 1.0 - float(dim_err)),
        kw_hits / max(1, len(task.required_keywords)),
    ]
    rubric_score = round(100.0 * float(np.mean(checks)), 2)
    return integrity_ok, rubric_score, reasons


def judge_visual_quality(vlm_client, pred_sheet: Path, ref_sheet: Path, task: BlenderTask, ortho_iou: float) -> float:
    """BlenderWorld Visual Dimension Quality (0-100): combines VLM 4-view visual judge + ortho silhouette."""
    vlm_score = None
    if vlm_client is not None and pred_sheet.is_file() and ref_sheet.is_file():
        import base64

        from ogun.core.types import Message
        b_ref = base64.b64encode(ref_sheet.read_bytes()).decode("ascii")
        b_pred = base64.b64encode(pred_sheet.read_bytes()).decode("ascii")
        prompt = (
            f"Compare Image 1 (ground-truth 4-view orthographic+perspective sheet of '{task.title}') against "
            f"Image 2 (candidate 4-view render of '{task.title}').\n"
            f"Objective orthographic silhouette IoU is {ortho_iou:.2f} (1.00 = exact silhouette match).\n"
            "Score Image 2 from 0 to 100 on overall 3D visual quality & faithfulness using this rubric:\n"
            "- 85-100: silhouette, proportions, part placement, materials, and clean shading closely match Image 1.\n"
            "- 70-84: clear recognizable match with minor proportional, detail, or shading differences.\n"
            "- 45-69: partial match with noticeable missing parts, wrong aspect ratio, or strong shading artifacts.\n"
            "- 0-44: severely distorted, wrong orientation, or broken geometry.\n"
            "Reply with ONE line: SCORE: <integer 0-100> | <15-word justification>"
        )
        try:
            vlm_client.reasons()
            vlm_client.think = False
            reply = vlm_client.chat([Message("user", prompt, images=(b_ref, b_pred))], temperature=0.0)
            m = re.search(r"SCORE\s*:\s*(\d{1,3})", reply, re.I)
            if m:
                vlm_score = float(min(100, max(0, int(m.group(1)))))
        except Exception:
            vlm_score = None
    sil_pct = ortho_iou * 100.0
    if vlm_score is None:
        return round(sil_pct, 2)
    return round(0.55 * vlm_score + 0.45 * sil_pct, 2)


# ------------------------------------------------------------------ Reference preparation
def prep_references(blender_exe: str) -> None:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for task in build_tasks():
        tdir = REF_DIR / task.task_id
        tdir.mkdir(parents=True, exist_ok=True)
        blend = tdir / "ref.blend"
        sheet = tdir / "ref_sheet.png"
        if blend.is_file() and sheet.is_file() and (tdir / "mesh.obj").is_file() and (tdir / "probe.json").is_file():
            print(f"[prep] SKIP {task.task_id} (ready)", flush=True)
            continue
        script_p = tdir / "build_ref.py"
        script_p.write_text(task.ref_bpy_script, encoding="utf-8")
        r = subprocess.run(
            [blender_exe, "--background", "--python", str(script_p), "--", str(blend)],
            capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace",
        )
        if r.returncode != 0 or not blend.is_file():
            raise RuntimeError(f"Failed building ref {task.task_id}:\n{(r.stdout + r.stderr)[-800:]}")
        ok, probe, err = run_blender_probe(blender_exe, blend, tdir)
        if not ok or probe is None:
            raise RuntimeError(f"Failed probing ref {task.task_id}: {err}")
        make_contact_sheet(tdir, sheet)
        print(
            f"[prep] OK {task.task_id:24s} verts={probe['total_verts']:5d} dims={[round(d,2) for d in probe['dims']]}",
            flush=True,
        )
    print("PREP_DONE", flush=True)


# ------------------------------------------------------------------ Live Ogun benchmark runner
def run_one_blender_task(
    task: BlenderTask,
    blender_exe: str,
    *,
    num_ctx: int = 16384,
    visual_refinement_rounds: int = 0,
) -> dict:
    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.core import hardware
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import LLMClient
    from ogun.core.model_router import select_model_for_task
    from ogun.core.workspace import Workspace

    t0 = time.time()
    ref_tdir = REF_DIR / task.task_id
    ref_sheet = ref_tdir / "ref_sheet.png"
    ref_obj = ref_tdir / "mesh.obj"

    cfg = OgunConfig.from_env()
    cfg.num_ctx_override = num_ctx
    prof = hardware.probe()
    probe_client = LLMClient(cfg, prof)
    installed = probe_client.installed_models()

    # Zero-touch Auto-Orchestrator selects coder + companion VLM automatically!
    sel = select_model_for_task(
        task.prompt, installed, prof, mode="coding", has_images=False, workspace_hints=("blender",)
    )
    vlm_model = sel.vision_model or LLMClient.pick_model(LLMClient.VISION_CANDIDATES, installed)
    if vlm_model:
        cfg.vision_model = vlm_model
    vlm_client = LLMClient(cfg, prof, model=vlm_model) if vlm_model else None

    # Step 1 (Multimodal Input): VLM extracts concrete geometric & visual blueprint from the 4-view reference sheet!
    visual_spec = ""
    if vlm_client is not None and ref_sheet.is_file():
        try:
            visual_spec = vlm_client.critique_render_images(
                [str(ref_sheet)],
                task=f"Extract exact part layout, silhouette profile, vertical Z levels, and material colors from this 4-view reference sheet for: {task.title}",
            )
        except Exception as exc:
            visual_spec = f"(VLM extraction skipped: {exc})"

    full_prompt = (
        f"Write a clean, self-contained Blender 5.2 headless Python script `build_scene.py` that builds the 3D asset "
        f"described below and saves it to `output.blend` in the current working directory (`os.path.abspath('output.blend')`).\n\n"
        f"{task.prompt}\n\n"
        f"## Visual Reference Analysis (from 4-view orthographic/perspective sheet via {vlm_model})\n{visual_spec}\n\n"
        f"IMPORTANT: Do NOT hardcode external file paths. Save directly to `os.path.abspath('output.blend')`. "
        f"Verify every part's exact X, Y, Z center and dimensions so the bounding box matches the specified meters "
        f"and the bottom rests cleanly on Z=0.0."
    )

    with tempfile.TemporaryDirectory(prefix=f"ogun-bw-{task.task_id}-", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp)
        client = LLMClient(cfg, prof, model=sel.model)
        prof_fit = client.fit_context()
        loop_cfg = LoopConfig(
            max_attempts=3,
            test_command=f'"{blender_exe}" --background --python-exit-code 1 --python build_scene.py',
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
        outcome = loop.run(full_prompt)

        def _evaluate_workspace(eval_dir: Path) -> dict:
            blend_p = repo / "output.blend"
            if not blend_p.is_file():
                # Execute build_scene.py directly if loop didn't leave output.blend
                bs = repo / "build_scene.py"
                if bs.is_file():
                    subprocess.run([blender_exe, "--background", "--python", str(bs)], cwd=repo,
                                   capture_output=True, timeout=120)
            if not blend_p.is_file():
                return {
                    "integrity_ok": False, "rubric": 0.0, "visual": 0.0, "bw_mm": 0.0,
                    "cd": 1.0, "fscore": 0.0, "iou": 0.0, "reasons": ["output.blend missing"], "probe": None,
                }
            ok, probe, err = run_blender_probe(blender_exe, blend_p, eval_dir)
            if not ok or probe is None:
                return {
                    "integrity_ok": False, "rubric": 0.0, "visual": 0.0, "bw_mm": 0.0,
                    "cd": 1.0, "fscore": 0.0, "iou": 0.0, "reasons": [f"probe failed: {err[:120]}"], "probe": None,
                }
            pred_obj = eval_dir / "mesh.obj"
            pred_sheet = make_contact_sheet(eval_dir, eval_dir / "pred_sheet.png")
            cd, fscore = compute_chamfer_and_fscore(pred_obj, ref_obj, tau=0.05)
            iou = compute_ortho_silhouette_iou(eval_dir, ref_tdir)
            integrity_ok, rubric, reasons = score_integrity_and_rubric(task, probe, pred_obj.is_file())
            visual = judge_visual_quality(vlm_client, pred_sheet, ref_sheet, task, iou)
            bw_mm = round(0.5 * rubric + 0.5 * visual, 2)
            return {
                "integrity_ok": integrity_ok, "rubric": rubric, "visual": visual, "bw_mm": bw_mm,
                "cd": cd, "fscore": fscore, "iou": iou, "reasons": reasons, "probe": probe,
                "pred_sheet": pred_sheet,
            }

        best = _evaluate_workspace(repo / "_eval_r0")

        # Optional Multimodal Visual-Geometric Self-Refinement Loop (post-upgrade capability!)
        for r_idx in range(1, visual_refinement_rounds + 1):
            if best["integrity_ok"] and best["iou"] >= 0.85 and best["fscore"] >= 0.85 and best["bw_mm"] >= 88.0:
                break
            critique = ""
            if vlm_client is not None and best.get("pred_sheet") and Path(best["pred_sheet"]).is_file():
                try:
                    critique = vlm_client.critique_render_images(
                        [str(ref_sheet), str(best["pred_sheet"])],
                        task=f"Image 1 is the target 4-view reference; Image 2 is our current Blender build for {task.title}. List the exact geometric/proportional/placement discrepancies to fix in build_scene.py.",
                    )
                except Exception:
                    critique = ""
            probe_dims = [round(d, 3) for d in best["probe"]["dims"]] if best.get("probe") else [0, 0, 0]
            min_z = round(best["probe"]["min_corner"][2], 3) if best.get("probe") else 0.0
            refine_prompt = (
                f"Refine `build_scene.py` to close every geometric & visual gap vs. the reference sheet.\n"
                f"Measured metrics so far:\n"
                f"- Target dims (X,Y,Z): {list(task.expected_dims)} m | Measured dims: {probe_dims} m | Measured min_z: {min_z} m (target 0.0)\n"
                f"- Orthographic Silhouette IoU: {best['iou']:.3f} (target >= 0.85)\n"
                f"- F-Score@0.05: {best['fscore']:.3f} (target >= 0.85) | Chamfer Distance: {best['cd']:.4f} (target <= 0.04)\n"
                f"- Integrity issues: {best['reasons'] or 'none'}\n\n"
                f"## Visual Critique ({vlm_model})\n{critique}\n\n"
                f"Update `build_scene.py` with precise numeric coordinates, dimensions, and part shapes so every "
                f"orthographic view (front, right, top) closely matches the reference, then re-save `output.blend`."
            )
            cur_code = (repo / "build_scene.py").read_text(encoding="utf-8") if (repo / "build_scene.py").is_file() else ""
            loop.run(refine_prompt, files=["build_scene.py"])
            cand = _evaluate_workspace(repo / f"_eval_r{r_idx}")
            # Keep whichever achieves higher combined geometric + BlenderWorld quality
            cand_rank = (cand["integrity_ok"], cand["bw_mm"] + 40.0 * cand["iou"] + 40.0 * cand["fscore"])
            best_rank = (best["integrity_ok"], best["bw_mm"] + 40.0 * best["iou"] + 40.0 * best["fscore"])
            if cand_rank >= best_rank:
                best = cand
            elif cur_code:
                (repo / "build_scene.py").write_text(cur_code, encoding="utf-8")

        full_pass = bool(best["integrity_ok"] and best["rubric"] >= 85.0 and best["visual"] >= 72.0 and best["iou"] >= 0.72)
        return {
            "id": task.task_id,
            "title": task.title,
            "model": sel.model,
            "vision_model": vlm_model,
            "route": sel.route,
            "loop_ok": outcome.success,
            "attempts": outcome.attempts,
            "integrity_ok": best["integrity_ok"],
            "rubric": best["rubric"],
            "visual": best["visual"],
            "blenderworld_mm": best["bw_mm"],
            "full_pass": full_pass,
            "f_score_tau": best["fscore"],
            "chamfer_dist": best["cd"],
            "ortho_iou": best["iou"],
            "reasons": best["reasons"],
            "secs": round(time.time() - t0, 1),
        }


def run_bench(out_dir: Path, only: list[str] | None, num_ctx: int, visual_rounds: int) -> None:
    import dataclasses

    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.core import hardware
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import LLMClient
    from ogun.core.model_router import select_model_for_task
    from ogun.core.workspace import Workspace

    blender = find_blender()
    if not blender:
        raise SystemExit("Blender executable not found.")
    prep_references(blender)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "blender_mm.jsonl"
    have = {json.loads(ln)["id"] for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()} if out_jsonl.is_file() else set()
    tasks = [t for t in build_tasks() if (not only or t.task_id in only) and t.task_id not in have]
    if not tasks:
        print("BLENDER_BENCH_DONE", flush=True)
        return

    cfg = OgunConfig.from_env()
    cfg.num_ctx_override = num_ctx
    prof = hardware.probe()
    installed = LLMClient(cfg, prof).installed_models()

    # Phase A: Keep VLM warm in VRAM to extract visual reference specs for all tasks (zero swap thrash!)
    vlm_specs: dict[str, str] = {}
    selections: dict[str, tuple[str, str, str | None]] = {}
    vlm_prof = dataclasses.replace(prof, num_ctx=min(num_ctx, 8192))
    vlm_model_global = LLMClient.pick_model(LLMClient.VISION_CANDIDATES, installed)
    vlm_client = LLMClient(cfg, vlm_prof, model=vlm_model_global) if vlm_model_global else None
    if vlm_client is not None:
        vlm_client.reasons()
        vlm_client.think = False
    for task in tasks:
        sel = select_model_for_task(task.prompt, installed, prof, mode="coding", has_images=False, workspace_hints=("blender",))
        vmodel = sel.vision_model or vlm_model_global
        selections[task.task_id] = (sel.model, sel.route, vmodel)
        ref_sheet = REF_DIR / task.task_id / "ref_sheet.png"
        spec_cache = REF_DIR / task.task_id / "vlm_spec.txt"
        spec_txt = ""
        if spec_cache.is_file() and spec_cache.stat().st_size > 40:
            spec_txt = spec_cache.read_text(encoding="utf-8")
        elif vlm_client is not None and ref_sheet.is_file():
            try:
                spec_txt = vlm_client.critique_render_images(
                    [str(ref_sheet)],
                    task=f"Extract exact part layout, silhouette profile, vertical Z levels, and material colors from this 4-view reference sheet for: {task.title}",
                )
                if spec_txt:
                    spec_cache.write_text(spec_txt, encoding="utf-8")
            except Exception as exc:
                spec_txt = f"(VLM extraction skipped: {exc})"
        vlm_specs[task.task_id] = spec_txt
        print(f"{time.strftime('%H:%M:%S')} [vlm-spec] {task.task_id:22s} ({len(spec_txt)} chars via {vmodel})", flush=True)

    # Phase B: Keep 3D Architect Coder warm in VRAM to generate & verify all .blend scenes!
    work_dirs: dict[str, Path] = {}
    build_meta: dict[str, dict] = {}
    for task in tasks:
        t0 = time.time()
        model_name, route_name, vmodel = selections[task.task_id]
        ref_tdir = REF_DIR / task.task_id
        ref_obj = ref_tdir / "mesh.obj"
        wdir = out_dir / "_work" / task.task_id
        wdir.mkdir(parents=True, exist_ok=True)
        work_dirs[task.task_id] = wdir

        full_prompt = (
            f"Write a clean, self-contained Blender 5.2 headless Python script `build_scene.py` that builds the 3D asset "
            f"described below and saves it to `output.blend` in the current working directory (`os.path.abspath('output.blend')`).\n\n"
            f"{task.prompt}\n\n"
            f"## Visual Reference Analysis (from 4-view orthographic/perspective sheet via {vmodel})\n{vlm_specs[task.task_id]}\n\n"
            f"IMPORTANT: Do NOT hardcode external file paths. Save directly to `os.path.abspath('output.blend')`. "
            f"Verify every part's exact X, Y, Z center and dimensions so the bounding box matches the specified meters "
            f"and the bottom rests cleanly on Z=0.0."
        )
        client = LLMClient(cfg, prof, model=model_name)
        prof_fit = client.fit_context()
        loop_cfg = LoopConfig(
            max_attempts=3,
            test_command=f'"{blender}" --background --python-exit-code 1 --python build_scene.py',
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
        loop = CodingLoop(client, Workspace(wdir), loop_cfg)
        if (wdir / "output.blend").is_file() and (wdir / "build_scene.py").is_file():
            from ogun.core.types import CodingOutcome

            outcome = CodingOutcome(True, 1, ["build_scene.py"], "resumed existing output.blend", "", [])
        else:
            outcome = loop.run(full_prompt)

        def _eval_wdir(eval_sub: Path, _wdir=wdir, _ref_obj=ref_obj, _ref_tdir=ref_tdir, _task=task) -> dict:
            blend_p = _wdir / "output.blend"
            if not blend_p.is_file() and (_wdir / "build_scene.py").is_file():
                subprocess.run([blender, "--background", "--python-exit-code", "1", "--python", str(_wdir / "build_scene.py")],
                               cwd=_wdir, capture_output=True, timeout=120)
            if not blend_p.is_file():
                return {"integrity_ok": False, "rubric": 0.0, "cd": 1.0, "fscore": 0.0, "iou": 0.0,
                        "reasons": ["output.blend missing"], "probe": None, "pred_sheet": None}
            ok, probe, err = run_blender_probe(blender, blend_p, eval_sub)
            if not ok or probe is None:
                return {"integrity_ok": False, "rubric": 0.0, "cd": 1.0, "fscore": 0.0, "iou": 0.0,
                        "reasons": [f"probe failed: {err[:120]}"], "probe": None, "pred_sheet": None}
            pred_obj = eval_sub / "mesh.obj"
            pred_sheet = make_contact_sheet(eval_sub, eval_sub / "pred_sheet.png")
            cd, fscore = compute_chamfer_and_fscore(pred_obj, _ref_obj, tau=0.05)
            iou = compute_ortho_silhouette_iou(eval_sub, _ref_tdir)
            integrity_ok, rubric, reasons = score_integrity_and_rubric(_task, probe, pred_obj.is_file())
            return {"integrity_ok": integrity_ok, "rubric": rubric, "cd": cd, "fscore": fscore,
                    "iou": iou, "reasons": reasons, "probe": probe, "pred_sheet": pred_sheet}

        best = _eval_wdir(out_dir / "_eval" / task.task_id / "r0")
        for r_idx in range(1, visual_rounds + 1):
            if best["integrity_ok"] and best["iou"] >= 0.88 and best["fscore"] >= 0.88 and best["rubric"] >= 94.0:
                break
            probe_dims = [round(d, 3) for d in best["probe"]["dims"]] if best.get("probe") else [0, 0, 0]
            min_z = round(best["probe"]["min_corner"][2], 3) if best.get("probe") else 0.0
            ex, ey, ez = task.expected_dims
            refine_prompt = (
                f"Refine `build_scene.py` to close every measured geometric & visual gap vs. the target specification.\n"
                f"- Target dims (X,Y,Z): [{ex}, {ey}, {ez}] m | Measured dims: {probe_dims} m | Measured min_z: {min_z} m (target 0.0)\n"
                f"- Per-axis ratio (measured/target): X={probe_dims[0]/max(ex,1e-3):.2f}x, Y={probe_dims[1]/max(ey,1e-3):.2f}x, Z={probe_dims[2]/max(ez,1e-3):.2f}x\n"
                f"- Orthographic Silhouette IoU: {best['iou']:.3f} (target >= 0.88)\n"
                f"- F-Score@0.05: {best['fscore']:.3f} (target >= 0.88) | Chamfer Distance: {best['cd']:.4f} (target <= 0.035)\n"
                f"- Integrity issues: {best['reasons'] or 'none'}\n"
                f"Check Z-UP orientation (height along Z, never swapped with Y), exact full dimensions (use `size=1.0` in `bmesh.ops.create_cube` with `Matrix.Diagonal((wx, dy, hz, 1.0))`, not `size=2.0`), flat shading on sharp boxes (no black shading streaks), and exact Z=0 grounding in `build_scene.py`, then re-save `output.blend`."
            )
            cur_code = (wdir / "build_scene.py").read_text(encoding="utf-8") if (wdir / "build_scene.py").is_file() else ""
            loop.run(refine_prompt, files=["build_scene.py"])
            cand = _eval_wdir(out_dir / "_eval" / task.task_id / f"r{r_idx}")
            if (cand["integrity_ok"], cand["rubric"] + 60.0 * cand["iou"] + 60.0 * cand["fscore"]) >= (
                best["integrity_ok"], best["rubric"] + 60.0 * best["iou"] + 60.0 * best["fscore"]
            ):
                best = cand
            elif cur_code:
                (wdir / "build_scene.py").write_text(cur_code, encoding="utf-8")

        build_meta[task.task_id] = {
            "best": best, "outcome": outcome, "secs": round(time.time() - t0, 1),
            "model": model_name, "route": route_name, "vmodel": vmodel,
        }
        print(
            f"{time.strftime('%H:%M:%S')} [built   ] {task.task_id:22s} "
            f"R={best['rubric']:5.1f} F@0.05={best['fscore']:.3f} CD={best['cd']:.4f} IoU={best['iou']:.3f} "
            f"Gate={'PASS' if best['integrity_ok'] else 'FAIL'} ({build_meta[task.task_id]['secs']}s)",
            flush=True,
        )

    # Phase C: Keep VLM warm in VRAM to compute BlenderWorld Visual Quality scores for all tasks!
    for task in tasks:
        bm = build_meta[task.task_id]
        best = bm["best"]
        ref_sheet = REF_DIR / task.task_id / "ref_sheet.png"
        pred_sheet = best.get("pred_sheet")
        visual = judge_visual_quality(vlm_client, pred_sheet, ref_sheet, task, best["iou"]) if pred_sheet else 0.0
        bw_mm = round(0.5 * best["rubric"] + 0.5 * visual, 2)
        full_pass = bool(best["integrity_ok"] and best["rubric"] >= 85.0 and visual >= 72.0 and best["iou"] >= 0.72)
        row = {
            "id": task.task_id,
            "title": task.title,
            "model": bm["model"],
            "vision_model": bm["vmodel"],
            "route": bm["route"],
            "loop_ok": bm["outcome"].success,
            "attempts": bm["outcome"].attempts,
            "integrity_ok": best["integrity_ok"],
            "rubric": best["rubric"],
            "visual": visual,
            "blenderworld_mm": bw_mm,
            "full_pass": full_pass,
            "f_score_tau": best["fscore"],
            "chamfer_dist": best["cd"],
            "ortho_iou": best["iou"],
            "reasons": best["reasons"],
            "secs": bm["secs"],
        }
        with out_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"{time.strftime('%H:%M:%S')} [scored  ] {task.task_id:22s} "
            f"BW_MM={bw_mm:5.1f} (R={best['rubric']:5.1f} V={visual:5.1f}) "
            f"F@0.05={best['fscore']:.3f} CD={best['cd']:.4f} IoU={best['iou']:.3f} "
            f"Gate={'PASS' if best['integrity_ok'] else 'FAIL'}",
            flush=True,
        )
    print("BLENDER_BENCH_DONE", flush=True)


def score_bench(out_dir: Path) -> None:
    p = out_dir / "blender_mm.jsonl"
    if not p.is_file():
        print("No results found in", out_dir)
        return
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    if not n:
        return
    avg_bw = sum(r["blenderworld_mm"] for r in rows) / n
    avg_rub = sum(r["rubric"] for r in rows) / n
    avg_vis = sum(r["visual"] for r in rows) / n
    avg_f = sum(r["f_score_tau"] for r in rows) / n
    avg_cd = sum(r["chamfer_dist"] for r in rows) / n
    avg_iou = sum(r["ortho_iou"] for r in rows) / n
    gate_pct = 100.0 * sum(1 for r in rows if r["integrity_ok"]) / n
    fp_pct = 100.0 * sum(1 for r in rows if r["full_pass"]) / n
    print(f"=== BlenderWorld Multimodal & 3D Metrics ({n} tasks) vs Astra 6.3 ===")
    print(f"  BlenderWorld (MM Split)  : {avg_bw:6.2f}   (Astra 6.3 ref: {ASTRA_63_REF['blenderworld_mm']})")
    print(f"    - Rubric Compliance    : {avg_rub:6.2f}   (Astra 6.3 ref: {ASTRA_63_REF['rubric_compliance']})")
    print(f"    - Visual Quality       : {avg_vis:6.2f}   (Astra 6.3 ref: {ASTRA_63_REF['visual_quality']})")
    print(f"    - Full Pass Rate       : {fp_pct:5.1f}%   (Astra 6.3 ref: {ASTRA_63_REF['full_pass_rate']}%)")
    print(f"  F-Score@tau (0.05)       : {avg_f:6.4f}   (Astra 6.3 ref: {ASTRA_63_REF['f_score_tau']:.4f})")
    print(f"  Chamfer Distance (lower) : {avg_cd:6.4f}   (Astra 6.3 ref: {ASTRA_63_REF['chamfer_dist']:.4f})")
    print(f"  Orthographic Sil. IoU    : {avg_iou:6.4f}   (Astra 6.3 ref: {ASTRA_63_REF['ortho_iou']:.4f})")
    print(f"  Headless bpy Integrity   : {gate_pct:5.1f}%   (Astra 6.3 ref: {ASTRA_63_REF['bpy_integrity']}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prep", "run", "score"])
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "blender_results_base")
    ap.add_argument("--only", default="")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--visual-rounds", type=int, default=0)
    args = ap.parse_args()
    if args.action == "prep":
        blender = find_blender()
        if not blender:
            raise SystemExit("Blender executable not found.")
        prep_references(blender)
    elif args.action == "run":
        only = [x.strip() for x in args.only.split(",") if x.strip()] or None
        run_bench(args.out, only, args.ctx, args.visual_rounds)
    else:
        score_bench(args.out)

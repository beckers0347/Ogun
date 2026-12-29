"""Tests for Ogun's Automatic Model Orchestrator, Multimodal MCP Image Loop, Pure DCC Agent Mode,
LiteLLM Proxy config generation, and ComfyUI Qwen-Image workflow integration.
"""

from __future__ import annotations

import base64
import json

import pytest

from ogun.coding.extensions_bridge import ExtensionBridge, ToolOutcome
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.hardware import build_profile
from ogun.core.litellm_proxy import ComfyUIClient, build_litellm_config, write_litellm_config
from ogun.core.mcp import MCPRegistry, ServerSpec, result_images
from ogun.core.model_router import detect_dcc_targets, select_model_for_task
from ogun.core.workspace import Workspace

# Full 24 GB VRAM server roster mirroring the user's target production deployment.
SERVER_24GB_MODELS = [
    "qwen3.6:35b-a3b-coding",
    "qwen2.5-coder:14b",
    "qwen3-vl:8b",
    "qwen2.5vl:7b",
    "qwen3-omni-30b-a3b-instruct",
    "qwen3-omni-30b-a3b-thinking",
    "qwen-image-Q4_K_M.gguf",
    "Qwen_Image_Edit-Q4_K_M.gguf",
    "qwen3.5:9b",
]


def _server_24gb():
    return build_profile(16, 64, 24, "NVIDIA GeForce RTX 4090")


@pytest.mark.parametrize(
    ("prompt", "kwargs", "expected_route", "expected_model", "expected_backend"),
    [
        # --- Clear specialist prompts ---
        (
            "Build a multiplayer UE5 C++ inventory component with DOREPLIFETIME and server RPC validation",
            {},
            "hard_coding",
            "qwen3.6:35b-a3b-coding",
            "ollama",
        ),
        (
            "Add a helper to clamp delta time in math_utils.py",
            {},
            "fast_coding",
            "qwen2.5-coder:14b",
            "ollama",
        ),
        (
            "Look at this viewport screenshot render.png and list lighting defects",
            {},
            "vision",
            "qwen3-vl:8b",
            "ollama",
        ),
        (
            "Reconstruct a 3D medieval lantern in Blender matching this orthographic reference",
            {"has_images": True},
            "omni_thinking",
            "qwen3-omni-30b-a3b-thinking",
            "omni",
        ),
        (
            "Transcribe and summarize this boss dialogue audio clip battle_intro.wav",
            {"has_audio_or_video": True},
            "omni_multimodal",
            "qwen3-omni-30b-a3b-instruct",
            "omni",
        ),
        (
            "Analyze the camera pacing and trajectory physics in this cutscene video clip",
            {"has_audio_or_video": True},
            "omni_thinking",
            "qwen3-omni-30b-a3b-thinking",
            "omni",
        ),
        (
            "Generate a sci-fi plasma rifle concept art reference sheet",
            {},
            "image_gen",
            "qwen-image-Q4_K_M.gguf",
            "comfyui",
        ),
        (
            "Edit this armor texture to add battle scratches and rain weathering",
            {"has_images": True},
            "image_edit",
            "Qwen_Image_Edit-Q4_K_M.gguf",
            "comfyui",
        ),
        (
            "Create a low-poly cyberpunk crate in Blender with beveled edges and PBR metal material",
            {},
            "blender_3d",
            "qwen3.6:35b-a3b-coding",
            "ollama",
        ),
        (
            "Retarget the reload animation in Cascadeur using AutoPhysics and export FBX",
            {},
            "blender_3d",
            "qwen3.6:35b-a3b-coding",
            "ollama",
        ),
        # --- Ambiguous prompts resolved cleanly via subtle cues & workspace context ---
        (
            "make it more weathered and metallic",
            {"has_images": True},
            "image_edit",
            "Qwen_Image_Edit-Q4_K_M.gguf",
            "comfyui",
        ),
        (
            "make it more weathered and metallic",
            {"workspace_hints": ("blender",)},
            "blender_3d",
            "qwen3.6:35b-a3b-coding",
            "ollama",
        ),
        (
            "the reload feels stiff and unnatural",
            {"workspace_hints": ("cascadeur",)},
            "blender_3d",
            "qwen3.6:35b-a3b-coding",
            "ollama",
        ),
        (
            "why is the shoulder clipping during the draw frame?",
            {"has_images": True, "workspace_hints": ("blender",)},
            "omni_thinking",
            "qwen3-omni-30b-a3b-thinking",
            "omni",
        ),
        (
            "why does this look washed out?",
            {"has_images": True},
            "vision",
            "qwen3-vl:8b",
            "ollama",
        ),
        (
            "it crashes on empty input",
            {},
            "fast_coding",
            "qwen2.5-coder:14b",
            "ollama",
        ),
        (
            "relight this sunset skybox image to look stormy",
            {},
            "image_edit",
            "Qwen_Image_Edit-Q4_K_M.gguf",
            "comfyui",
        ),
        (
            "use ComfyUI with Qwen-Image Lightning LoRA to make a mossy stone wall texture",
            {},
            "image_gen",
            "qwen-image-Q4_K_M.gguf",
            "comfyui",
        ),
    ],
)
def test_orchestrator_auto_selects_specialist_model_without_user_choice(
    prompt, kwargs, expected_route, expected_model, expected_backend
):
    sel = select_model_for_task(prompt, SERVER_24GB_MODELS, _server_24gb(), **kwargs)
    assert sel.route == expected_route
    assert sel.model == expected_model
    assert sel.backend == expected_backend


def test_orchestrator_attaches_companion_vision_model_for_3d_dcc_tasks():
    sel = select_model_for_task(
        "Build a modular medieval watchtower in Blender and export to Unreal Engine 5",
        SERVER_24GB_MODELS,
        _server_24gb(),
    )
    assert sel.route == "blender_3d"
    assert sel.vision_model == "qwen3-vl:8b"
    assert "blender" in sel.dcc_targets and "unreal" in sel.dcc_targets


def test_detect_dcc_targets_covers_all_four_game_dccs():
    assert detect_dcc_targets("Animate in Cascadeur, refine rig in Blender, import to UE5 and Godot") == (
        "blender",
        "unreal",
        "godot",
        "cascadeur",
    )


def test_mcp_result_images_extracts_base64_payloads():
    sample = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    res = {
        "content": [
            {"type": "text", "text": "Rendered viewport"},
            {"type": "image", "mimeType": "image/png", "data": sample},
        ],
        "isError": False,
    }
    assert result_images(res) == (sample,)


def test_auto_select_mcp_servers_discovers_blender_unreal_godot_cascadeur():
    specs = {
        "blender-mcp": ServerSpec(name="blender-mcp", url="http://127.0.0.1:9876/mcp", transport="http"),
        "unreal-mcp": ServerSpec(name="unreal-mcp", url="http://127.0.0.1:9877/mcp", transport="http"),
        "godot-mcp": ServerSpec(name="godot-mcp", url="http://127.0.0.1:9878/mcp", transport="http"),
        "cascadeur-mcp": ServerSpec(name="cascadeur-mcp", url="http://127.0.0.1:9879/mcp", transport="http"),
        "disabled-mcp": ServerSpec(name="disabled-mcp", url="http://127.0.0.1:9880/mcp", transport="http", disabled=True),
    }
    bridge = ExtensionBridge(mcp=MCPRegistry(specs))
    picked = bridge.auto_select_mcp_servers(
        "Build a crate in Blender and send it to Unreal",
        dcc_targets=("blender", "unreal"),
    )
    assert set(picked) == {"mcp:blender-mcp", "mcp:unreal-mcp"}


def test_pure_mcp_multimodal_render_loop_completes_without_file_diffs(tmp_path):
    """Proves Ogun can execute multi-turn MCP tools, feed MCP images through VLM critique,
    and complete a pure DCC task with <task_complete> without failing on 0 SEARCH/REPLACE blocks."""
    sample_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    seen_prompts: list[str] = []

    class _FakeBridge(ExtensionBridge):
        def auto_select_mcp_servers(self, task: str, dcc_targets: tuple[str, ...] = ()) -> list[str]:
            return ["mcp:blender"]

        def tools_for(self, selected: list[str]):
            from ogun.coding.extensions_bridge import ToolSpecView
            return [ToolSpecView("mcp__blender__render", "Render viewport", {"type": "object", "properties": {}})], []

        def run_calls(self, reply: str, allowed=None):
            return [ToolOutcome("mcp__blender__render", True, "Rendered 512x512", images=(sample_b64,))]

    class _MultimodalLLM:
        def __init__(self):
            self.turn = 0
            self.critiqued = False

        def critique_render_images(self, imgs, task="", context="", focus=""):
            self.critiqued = True
            return "VISUAL_OK: clean silhouette and grounded on Z=0."

        def chat(self, messages, temperature=0.2):
            seen_prompts.append(messages[1].content)
            self.turn += 1
            if self.turn == 1:
                return '<tool_call>{"name": "mcp__blender__render", "arguments": {}}</tool_call>'
            return "<task_complete>Built and visually verified the Blender scene via MCP.</task_complete>"

    llm = _MultimodalLLM()
    cfg = LoopConfig(
        max_attempts=2,
        stream=False,
        use_ruff=False,
        use_typecheck=False,
        auto_tests=False,
        self_test=False,
        requirement_check=False,
        second_look=False,
        mode="single",
    )
    out = CodingLoop(llm, Workspace(tmp_path), cfg, extensions=_FakeBridge()).run(
        "Build and render a stylized crate in Blender"
    )
    assert out.success
    assert llm.critiqued
    assert any("Visual inspection of tool render" in p and "VISUAL_OK" in p for p in seen_prompts)
    assert "mcp__blender__render" in out.verify_output or out.attempts == 1


def test_litellm_config_and_comfyui_qwen_image_workflow(tmp_path):
    cfg = build_litellm_config()
    names = {m["model_name"] for m in cfg["model_list"]}
    assert {
        "ogun-architect",
        "ogun-coder-fast",
        "ogun-vision-v3",
        "ogun-vision-v25",
        "ogun-omni-instruct",
        "ogun-omni-thinking",
    } <= names
    out_path = write_litellm_config(tmp_path / "litellm_config.yaml")
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(parsed["model_list"]) == len(cfg["model_list"])

    wf = ComfyUIClient.qwen_image_workflow("cyberpunk lantern", steps=4)
    assert wf["1"]["class_type"] == "UnetLoaderGGUF"
    assert wf["4"]["inputs"]["lora_name"].endswith(".safetensors")
    assert wf["8"]["inputs"]["steps"] == 4


def test_edits_rejects_bullet_sentence_ending_in_extension():
    from ogun.core.edits import _is_sentence
    assert _is_sentence("- Verify bounding box matches meters and saves output.blend")
    assert _is_sentence("1. Create build_scene.py and save output.blend")
    assert not _is_sentence("build_scene.py")
    assert not _is_sentence("Source/Combat/WeaponRecoilComponent.h")


def test_workspace_skips_binary_3d_assets_in_default_iter_files(tmp_path):
    (tmp_path / "build_scene.py").write_text("import bpy\n", encoding="utf-8")
    (tmp_path / "output.blend").write_bytes(b"BLENDER-v502" + b"\x00" * 512)
    (tmp_path / "mesh.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (tmp_path / "hero.uasset").write_bytes(b"\xc1\x83\x2a\x9e")
    ws = Workspace(tmp_path)
    default_rels = [ws.rel(p) for p in ws.iter_files()]
    assert default_rels == ["build_scene.py"]
    assert [ws.rel(p) for p in ws.iter_files((".blend",))] == ["output.blend"]

    # Even when mentioned explicitly in a prompt, gather_context must NEVER load binary .blend bytes.
    class _DummyLLM:
        def chat(self, messages, temperature=0.2):
            return ""

    loop = CodingLoop(_DummyLLM(), ws, LoopConfig(stream=False))
    ctx, _ = loop.gather_context("Update build_scene.py and re-save output.blend and mesh.obj", ["build_scene.py"])
    assert list(ctx.keys()) == ["build_scene.py"]


def test_verify_blender_bpy_catches_removed_kwargs_and_unsafe_collection_link(tmp_path):
    class _DummyLLM:
        def chat(self, messages, temperature=0.2):
            return ""

    bad = (
        "import bpy, bmesh\n"
        "bm = bmesh.new()\n"
        "bmesh.ops.create_uvsphere(bm, diameter=2.0, segments=16)\n"
        "bpy.ops.mesh.primitive_torus_add()\n"
        "col.objects.link(bpy.context.active_object)\n"
    )
    (tmp_path / "bad_scene.py").write_text(bad, encoding="utf-8")
    good = (
        "import bpy, bmesh\n"
        "bm = bmesh.new()\n"
        "bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0)\n"
        "bpy.ops.mesh.primitive_torus_add()\n"
        "o = bpy.context.active_object\n"
        "for c in list(o.users_collection): c.objects.unlink(o)\n"
        "if o.name not in col.objects: col.objects.link(o)\n"
    )
    (tmp_path / "good_scene.py").write_text(good, encoding="utf-8")
    loop = CodingLoop(_DummyLLM(), Workspace(tmp_path), LoopConfig(stream=False, use_ruff=False, use_typecheck=False, auto_tests=False, self_test=False))
    rep_bad = loop.verify(["bad_scene.py"])
    assert not rep_bad.ok
    assert "create_uvsphere" in rep_bad.output
    assert "already in collection" in rep_bad.output
    assert loop.verify(["good_scene.py"]).ok


def test_llm_client_honors_think_false_even_when_num_ctx_override_skips_fit_context():
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import LLMClient
    from ogun.core.types import Message

    cfg = OgunConfig(num_ctx_override=16384)
    c = LLMClient(cfg, _server_24gb(), model="qwen3.6:35b-a3b-coding")
    c.reasons = lambda: True  # type: ignore[method-assign]
    c.think = False
    _, body = c._payload([Message("user", "hi")], 0.2, stream=True)
    assert body.get("think") is False

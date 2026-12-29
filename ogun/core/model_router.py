"""Task-aware automatic model orchestrator for Ogun (Coding, Chat, Vision, 3D/DCC & Image Gen).

Lives in ``ogun.core`` so ``ogun.coding``, ``ogun.ui``, ``ogun.cli``, and ``ogun.chat`` can
automatically pick the highest-yield specialist model (and companion vision/DCC backend) for
every prompt — including ambiguous prompts — with zero manual model selection required.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .lessons import is_correction_request
from .llm_client import LLMClient
from .types import HardwareProfile

# Priority lists per route — first installed tag wins (prefix/latest matching via LLMClient.pick_model).
ROUTE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "vision": (
        "qwen3-vl:8b",
        "qwen2.5vl:7b",
        "qwen2.5vl:latest",
        "qwen3-omni-30b-a3b-instruct",
        "qwen3-omni:latest",
        "qwen2.5-omni:latest",
        "llama3.2-vision:latest",
        "llava:latest",
        "qwen3.5:9b",
    ),
    "omni_multimodal": (
        "qwen3-omni-30b-a3b-instruct",
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "qwen3-omni:latest",
        "qwen3-vl:8b",
        "qwen2.5vl:7b",
        "qwen2.5-omni:latest",
        "llama3.2-vision:latest",
        "llava:latest",
    ),
    "omni_thinking": (
        "qwen3-omni-30b-a3b-thinking",
        "Qwen/Qwen3-Omni-30B-A3B-Thinking",
        "qwen3-omni:thinking",
        "qwen3-vl:8b",
        "qwen2.5vl:7b",
        "qwen3.6:35b-a3b-coding",
        "llama3.2-vision:latest",
    ),
    "image_gen": (
        "qwen-image-Q4_K_M.gguf",
        "qwen-image-gguf",
        "Qwen-Image",
    ),
    "image_edit": (
        "Qwen_Image_Edit-Q4_K_M.gguf",
        "qwen_image_edit_2511_int8_convrot.safetensors",
        "QuantStack/Qwen-Image-Edit-GGUF",
        "qwen-image-edit",
    ),
    "blender_3d": (
        "qwen3.6:35b-a3b-coding",
        "qwen3-coder:30b",
        "qwen2.5-coder:14b",
        "qwen3-vl:8b",
        "qwen2.5-coder:7b",
    ),
    "hard_coding": (
        "qwen3.6:35b-a3b-coding",
        "qwen3-coder:30b",
        "qwen2.5-coder:32b",
        "qwen2.5-coder:14b",
        "qwen3.5:9b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
    ),
    "fast_coding": (
        "qwen3-coder:30b",
        "qwen2.5-coder:14b",
        "qwen3.6:35b-a3b-coding",
        "qwen3.5:9b",
        "qwen2.5-coder:7b",
        "qwen2.5-coder:3b",
    ),
    "deep_reasoning": (
        "ogun-chat:14b",
        "ogun-chat",
        "qwen3:32b",
        "qwen3:30b-a3b",
        "qwen3.6:35b-a3b-coding",
        "qwen3:14b",
        "qwen3.5:9b",
        "qwen2.5:32b",
        "qwen2.5:14b",
        "gemma3:27b",
    ),
    "general_qa": (
        "ogun-chat:8b",
        "ogun-chat:7b",
        "ogun-chat",
        "qwen3.5:9b",
        "qwen3:8b",
        "qwen3:14b",
        "qwen2.5:14b",
        "qwen2.5:7b",
        "gemma3:12b",
        "llama3.1:8b",
        "qwen3.6:35b-a3b-coding",
    ),
    "quick_chat": (
        "qwen3.5:9b",
        "qwen3:4b",
        "qwen2.5:3b",
        "qwen2.5:7b",
        "llama3.2:3b",
        "gemma3:4b",
    ),
}

# Routes that MUST keep their dedicated specialist model rather than collapsing to SHARED_MODELS.
SPECIALIST_ROUTES = frozenset({"vision", "omni_multimodal", "omni_thinking", "image_gen", "image_edit"})

# One strong mixture-of-experts model answers text/coding on 12 GB GPUs where swapping two 20 GB
# models costs minutes. On 24 GB+ VRAM servers, fast_coding/quick_chat can route independently.
SHARED_MODELS: tuple[str, ...] = ("qwen3.6:35b-a3b-coding",)
SHARED_MIN_RAM_GB = 31.0
DEDICATED_SERVER_VRAM_GB = 20.0

_VISION_RE = re.compile(
    r"\b(?:screenshot|image|picture|photo|diagram|mockup|ui\s+capture|viewport|render(?:ed|ing)?|"
    r"silhouette|orthographic|look\s+at\s+this\s+(?:image|pic|screenshot|render|frame))\b"
    r"|\.(?:png|jpe?g|webp|gif|bmp|exr|tga)\b",
    re.I,
)
_AUDIO_VIDEO_RE = re.compile(
    r"\b(?:audio|voice|speech|sound\s*effect|sfx|podcast|mp3|wav|ogg|flac|video|clip|footage|mp4|mov|webm)\b"
    r"|\.(?:mp3|wav|ogg|flac|mp4|mov|webm|mkv)\b",
    re.I,
)
_IMAGE_GEN_RE = re.compile(
    r"\b(?:generate|create|draw|paint|design|render|make)\s+(?:a|an|me\s+a|me\s+an|some)?\s*"
    r"(?:[\w-]+\s+){0,5}(?:concept\s+art|illustration|portrait|sprite|icon|texture|skybox|decal|"
    r"wallpaper|poster|reference\s+(?:sheet|image|art)|2d\s+art|picture|artwork|banner)\b",
    re.I,
)
_IMAGE_EDIT_RE = re.compile(
    r"\b(?:edit|relight|inpaint|outpaint|repaint|style[- ]?transfer|remove\s+the\s+background|"
    r"make\s+(?:this|the)\s+(?:image|photo|picture|texture|portrait|artwork)\s+\w+|"
    r"change\s+the\s+(?:lighting|background|sky|color|style)\s+(?:in|of)\s+(?:this|the)\s+(?:image|photo|picture|texture)|"
    r"weather(?:ed)?|upscale|paint[- ]?over)\b",
    re.I,
)
_DCC_PATTERNS: dict[str, re.Pattern[str]] = {
    "blender": re.compile(r"\b(?:blender|bpy|bmesh|blend\s+file|geometry\s+nodes?|eevee|cycles|uv\s+unwrap|sculpt(?:ing)?)\b|\.blend\b", re.I),
    "unreal": re.compile(r"\b(?:unreal|ue5|ue4|uclass|uactorcomponent|blueprint|niagara|metahuman|doreplifetime|ubt)\b|\.uproject\b", re.I),
    "godot": re.compile(r"\b(?:godot|gdscript|characterbody|rigidbody|tilemap)\b|\.(?:gd|tscn|tres)\b|project\.godot\b", re.I),
    "cascadeur": re.compile(r"\b(?:cascadeur|autophysics|autoposing|fulcrum|ballistic\s+trajectory|keyframe\s+physics)\b|\.casc\b", re.I),
    "comfyui": re.compile(r"\b(?:comfyui|comfy|qwen[- ]?image|lightning\s+lora|diffusion\s+workflow|ksampler)\b", re.I),
}
_3D_SCENE_RE = re.compile(
    r"\b(?:3d\s+(?:model|asset|scene|mesh|prop|character|environment|world|weapon|room|building)|"
    r"mesh|topology|subdivision|rig(?:ging)?|armature|skeleton|keyframe|walk\s*cycle|reload\s+animation|"
    r"fbx|glb|gltf|obj\s+mesh|pbr\s+material|principled\s+bsdf|shader\s+node|bevel|extrude|low[- ]?poly|"
    r"high[- ]?poly|retopo(?:logy)?|bake\s+normal|chamfer|voxel)\b"
    r"|\.(?:blend|fbx|glb|gltf|obj|stl|usd|usda|usdc)\b",
    re.I,
)
_SPATIAL_THINK_RE = re.compile(
    r"\b(?:reconstruct|from\s+this\s+(?:image|photo|reference|orthographic)|match\s+(?:this|the)\s+(?:silhouette|reference)|"
    r"clipping|intersecting|floating|proportion|anatomy|spatial|trajectory|center\s+of\s+mass|"
    r"critique|diagnose|compare|why\s+(?:does|is)\s+the\s+(?:rig|mesh|lighting|shadow|render|animation|shoulder|hand))\b",
    re.I,
)
_HARD_CODE_RE = re.compile(
    r"\b(?:architect(?:ure)?|refactor|migrate|redesign|multi[- ]?(?:file|milestone)|"
    r"build\s+(?:a|an)\s+(?:[\w-]+\s+){1,4}(?:app|system|engine|platform|pipeline|framework|server|game|tool|component)|"
    r"multiplayer|replication|doreplifetime|server\s+rpc|gameplay\s+ability|uactorcomponent|state\s+machine|"
    r"debug|race\s+condition|deadlock|memory\s+leak|optimi[sz]e|concurrency|async|"
    r"end[- ]to[- ]end|full[- ]stack|benchmark|security\s+audit)\b",
    re.I,
)
_CODE_EDIT_RE = re.compile(
    r"\b(?:code|function|class|method|module|script|bug|error|traceback|exception|stack\s*trace|"
    r"pytest|unittest|test|regex|sql|api|endpoint|cli|json|yaml|toml|html|css|python|rust|typescript|javascript|"
    r"implement|fix|patch|edit|refactor|write\s+(?:a|the)\s+(?:code|script|function|class|test))\b"
    r"|[\w./\\-]+\.(?:py|js|ts|tsx|rs|go|cs|cpp|c|h|hpp|java|lua|gd|sh|ps1)\b",
    re.I,
)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|why|how|when|where|which|who|whose|is|are|was|were|does|do|did|can|could|should|would|"
    r"explain|describe|tell\s+me|summari[sz]e|compare|walk\s+me\s+through|what's|whats)\b",
    re.I,
)
_EDIT_VERB_RE = re.compile(
    r"\b(?:add|create|write|make|build|implement|fix|change|edit|update|refactor|rename|remove|delete|"
    r"replace|generate|convert|port|migrate|rewrite|modify|insert|patch|scaffold|rig|animate|sculpt|render|export|import)\b",
    re.I,
)
_DEEP_REASONING_RE = re.compile(
    r"\b(?:prove|proof|derive|theorem|logic\s+puzzle|riddle|paradox|trade[- ]?offs?|first\s+principles|"
    r"compare\s+and\s+contrast|in[- ]depth|comprehensive|analyze|analyse|critique|evaluate|"
    r"your\s+(?:last\s+|previous\s+)?answer\s+was\s+(?:incorrect|wrong)|fix\s+whatever\s+caused)\b",
    re.I,
)
_QUICK_GREETING_RE = re.compile(
    r"^\s*(?:(?:hi|hello|hey|yo|sup|thanks|thank\s+you|ok|okay|cool|nice|got\s+it|sounds\s+good|"
    r"good\s+(?:morning|afternoon|evening))[\s,!.?]*){1,3}$",
    re.I,
)


@dataclass(frozen=True)
class ModelSelection:
    model: str
    route: str
    reason: str
    vision_model: str | None = None
    backend: str = "ollama"  # "ollama" | "comfyui" | "omni" | "openai"
    dcc_targets: tuple[str, ...] = ()


def detect_dcc_targets(text: str, workspace_hints: Sequence[str] = ()) -> tuple[str, ...]:
    """Identify which DCC/game-engine MCP targets a prompt or workspace references."""
    found: list[str] = []
    combined = (text or "").strip()
    for name, rx in _DCC_PATTERNS.items():
        if rx.search(combined):
            found.append(name)
    hint_set = {h.lower() for h in workspace_hints}
    for name in ("blender", "unreal", "godot", "cascadeur", "comfyui"):
        if name in hint_set and name not in found:
            # Attach workspace DCC hint when the prompt mentions 3D/game concepts or is ambiguous.
            if _3D_SCENE_RE.search(combined) or _SPATIAL_THINK_RE.search(combined) or len(combined.split()) <= 12:
                found.append(name)
    if not found and _3D_SCENE_RE.search(combined):
        found.append("blender")
    return tuple(found)


def classify_task_route(
    text: str,
    *,
    mode: str = "coding",
    scope: str = "auto",
    effort: str = "auto",
    has_images: bool = False,
    has_audio_or_video: bool = False,
    workspace_hints: Sequence[str] = (),
) -> tuple[str, str]:
    """Classify a prompt into ``(route_name, short_reason)`` — including ambiguous prompts."""
    clean = (text or "").strip()
    words = clean.split()
    hints = {h.lower() for h in workspace_hints}
    is_pure_question = (bool(_QUESTION_START_RE.match(clean)) or clean.endswith("?")) and not _EDIT_VERB_RE.search(clean)
    has_3d = bool(_3D_SCENE_RE.search(clean) or _DCC_PATTERNS["blender"].search(clean) or _DCC_PATTERNS["cascadeur"].search(clean))
    has_dcc_workspace = bool(hints & {"blender", "unreal", "godot", "cascadeur"})

    # 1. Image Editing vs. Image Generation (ComfyUI Qwen-Image / Qwen-Image-Edit GGUF + Lightning LoRA)
    if has_images and _IMAGE_EDIT_RE.search(clean) and not has_3d:
        return "image_edit", "image-to-image edit / relight / texture modification"
    if not has_images and _IMAGE_EDIT_RE.search(clean) and re.search(r"\b(?:image|photo|picture|texture|portrait|artwork)\b|\.(?:png|jpe?g|webp)\b", clean, re.I) and not has_3d:
        return "image_edit", "image editing task"
    if _IMAGE_GEN_RE.search(clean) and not has_3d:
        return "image_gen", "2D image / concept art / texture generation"
    if _DCC_PATTERNS["comfyui"].search(clean) and not is_pure_question:
        if "edit" in clean.lower():
            return "image_edit", "ComfyUI Qwen-Image-Edit workflow"
        return "image_gen", "ComfyUI Qwen-Image generation workflow"

    # 2. Multimodal Audio/Video + Complex Spatial/3D Visual Reasoning (Qwen3-Omni Instruct / Thinking)
    if has_audio_or_video or (_AUDIO_VIDEO_RE.search(clean) and not is_pure_question and not _CODE_EDIT_RE.search(clean)):
        if _DEEP_REASONING_RE.search(clean) or _SPATIAL_THINK_RE.search(clean):
            return "omni_thinking", "complex audio/video multimodal reasoning"
        return "omni_multimodal", "audio/video multimodal understanding"

    if has_images and (has_3d or _SPATIAL_THINK_RE.search(clean) or _DEEP_REASONING_RE.search(clean)):
        return "omni_thinking", "multimodal 3D/spatial visual reasoning"

    if has_images or _VISION_RE.search(clean):
        if has_3d and _EDIT_VERB_RE.search(clean):
            return "blender_3d", "3D creation/editing with visual reference"
        if _SPATIAL_THINK_RE.search(clean) and (has_3d or has_dcc_workspace):
            return "omni_thinking", "3D visual/spatial diagnosis"
        return "vision", "visual/image inspection"

    # 3. Blender / 3D Asset, Scene, Rigging & Cascadeur Animation Tasks
    if has_3d and not is_pure_question:
        return "blender_3d", "3D asset, scene, or animation build"

    # Ambiguous short aesthetic/animation prompt inside a 3D/DCC workspace (e.g. "make it feel less stiff", "weathered metal")
    if has_dcc_workspace and not is_pure_question and not _CODE_EDIT_RE.search(clean):
        if re.search(r"\b(?:stiff|weathered|darker|brighter|dramatic|cinematic|metallic|rough|smooth|bigger|smaller|moody|clipping)\b", clean, re.I):
            return "blender_3d", "ambiguous artistic/DCC prompt resolved via workspace context"

    # 4. Chat mode
    if mode == "chat":
        if effort == "quick" or _QUICK_GREETING_RE.match(clean):
            return "quick_chat", "quick conversational turn"
        if effort == "deep" or _DEEP_REASONING_RE.search(clean) or len(words) > 65:
            return "deep_reasoning", "deep analysis or reasoning"
        if _HARD_CODE_RE.search(clean):
            return "hard_coding", "complex coding task in chat"
        if _CODE_EDIT_RE.search(clean) and _EDIT_VERB_RE.search(clean):
            return "fast_coding", "coding request in chat"
        return "general_qa", "general conversation / Q&A"

    # 5. Coding mode ("coding")
    if is_correction_request(clean):
        return "deep_reasoning", "self-correction & root-cause analysis"

    if scope == "milestones":
        return "hard_coding", "multi-milestone build"

    if is_pure_question:
        if _DEEP_REASONING_RE.search(clean) or len(words) > 45:
            return "deep_reasoning", "in-depth question or self-correction"
        return "general_qa", "question / explanation"

    if _DEEP_REASONING_RE.search(clean) and not _CODE_EDIT_RE.search(clean):
        return "deep_reasoning", "reasoning / self-correction"

    if _HARD_CODE_RE.search(clean) or len(words) > 40 or clean.count("\n") >= 4:
        return "hard_coding", "complex coding or architecture"

    return "fast_coding", "focused coding task"


def _pick_companion_vision(installed: Sequence[str]) -> str | None:
    return LLMClient.pick_model(ROUTE_CANDIDATES["vision"], installed)


def select_model_for_task(
    text: str,
    installed: Sequence[str],
    profile: HardwareProfile,
    *,
    mode: str = "coding",
    scope: str = "auto",
    effort: str = "auto",
    has_images: bool = False,
    has_audio_or_video: bool = False,
    workspace_hints: Sequence[str] = (),
    override: str | None = None,
) -> ModelSelection:
    """Choose the best specialist model, companion vision model, and backend automatically."""
    route, reason = classify_task_route(
        text,
        mode=mode,
        scope=scope,
        effort=effort,
        has_images=has_images,
        has_audio_or_video=has_audio_or_video,
        workspace_hints=workspace_hints,
    )
    dcc_targets = detect_dcc_targets(text, workspace_hints)
    installed_list = [m for m in installed if m]
    companion_vlm = _pick_companion_vision(installed_list) if (
        route in ("blender_3d", "omni_thinking", "omni_multimodal", "vision") or bool(dcc_targets)
    ) else None

    if override and override.strip():
        return ModelSelection(
            override.strip(),
            route,
            f"override ({reason})",
            vision_model=companion_vlm,
            dcc_targets=dcc_targets,
        )

    # ComfyUI diffusion routes (Qwen-Image GGUF / QuantStack Qwen-Image-Edit GGUF)
    if route in ("image_gen", "image_edit"):
        candidates = ROUTE_CANDIDATES[route]
        picked = LLMClient.pick_model(candidates, installed_list) or candidates[0]
        return ModelSelection(
            picked,
            route,
            reason,
            vision_model=companion_vlm,
            backend="comfyui",
            dcc_targets=tuple(dict.fromkeys([*dcc_targets, "comfyui"])),
        )

    candidates = ROUTE_CANDIDATES.get(route, ROUTE_CANDIDATES["fast_coding"])
    custom_chat = mode == "chat" and any(m.startswith("ogun-chat") for m in installed_list)
    use_shared = (
        route not in SPECIALIST_ROUTES
        and not custom_chat
        and profile.ram_gb >= SHARED_MIN_RAM_GB
        and profile.vram_gb < DEDICATED_SERVER_VRAM_GB
    )
    if use_shared:
        shared = LLMClient.pick_model(SHARED_MODELS, installed_list)
        if shared:
            return ModelSelection(
                shared,
                route,
                reason,
                vision_model=companion_vlm,
                backend="ollama",
                dcc_targets=dcc_targets,
            )

    picked = LLMClient.pick_model(candidates, installed_list)
    if picked:
        backend = "omni" if "omni" in picked.lower() else "ollama"
        return ModelSelection(
            picked,
            route,
            reason,
            vision_model=companion_vlm,
            backend=backend,
            dcc_targets=dcc_targets,
        )

    # Fallback to hardware profile's ranked candidates, then first installed, then preferred.
    fallback = LLMClient.pick_model(profile.model_candidates, installed_list)
    if fallback:
        return ModelSelection(
            fallback,
            route,
            f"{reason} (profile fallback)",
            vision_model=companion_vlm,
            dcc_targets=dcc_targets,
        )
    if installed_list:
        return ModelSelection(
            installed_list[0],
            route,
            f"{reason} (first installed)",
            vision_model=companion_vlm,
            dcc_targets=dcc_targets,
        )
    return ModelSelection(
        profile.preferred_model,
        route,
        f"{reason} (default)",
        vision_model=companion_vlm,
        dcc_targets=dcc_targets,
    )

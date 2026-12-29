"""LiteLLM Proxy, ComfyUI (Qwen-Image GGUF + Lightning LoRA), and local DCC runtime discovery.

Stdlib only (no mandatory third-party imports) so Ogun starts cleanly on every machine and
automatically discovers local Blender, ComfyUI, LiteLLM, and Ollama/Omni endpoints.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import OgunConfig

DEFAULT_LITELLM_URL = "http://127.0.0.1:4000/v1"
DEFAULT_COMFYUI_URL = "http://127.0.0.1:8188"


@dataclass(frozen=True)
class LocalToolchainStatus:
    blender_exe: str | None
    comfyui_dir: str | None
    comfyui_online: bool
    litellm_online: bool
    ollama_online: bool
    comfy_image_gguf: str | None
    comfy_edit_gguf: str | None
    comfy_lightning_loras: tuple[str, ...]
    omni_ggufs: tuple[str, ...]


def find_blender() -> str | None:
    """Locate Blender executable on PATH or standard Windows/Linux/macOS install directories."""
    env_bin = os.environ.get("OGUN_BLENDER_EXE") or os.environ.get("BLENDER_EXE")
    if env_bin and Path(env_bin).is_file():
        return str(Path(env_bin))
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    roots = [
        Path(r"D:\Program Files\Blender Foundation"),
        Path(r"C:\Program Files\Blender Foundation"),
        Path("/Applications/Blender.app/Contents/MacOS"),
        Path("/usr/local/bin"),
    ]
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        direct = root / ("blender.exe" if os.name == "nt" else "blender")
        if direct.is_file():
            found.append(direct)
        for sub in sorted(root.glob("Blender*"), reverse=True):
            cand = sub / ("blender.exe" if os.name == "nt" else "blender")
            if cand.is_file():
                found.append(cand)
    return str(found[0]) if found else None


def find_comfyui_dir() -> Path | None:
    """Locate a local ComfyUI directory holding `models/`."""
    env_dir = os.environ.get("OGUN_COMFYUI_DIR") or os.environ.get("COMFYUI_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        Path(r"X:\ComfyUI\ComfyUI_windows_portable\ComfyUI"),
        Path(r"D:\ComfyUI\ComfyUI_windows_portable\ComfyUI"),
        Path(r"D:\ComfyUI"),
        Path(r"X:\ComfyUI"),
        Path(r"C:\ComfyUI"),
    ]
    for c in candidates:
        if c and (c / "models").is_dir():
            return c
    return None


def _http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 400
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def loaded_ollama_models(ollama_url: str = "http://127.0.0.1:11434", timeout: float = 5.0) -> list[str]:
    """Return names of models currently resident in Ollama VRAM via ``GET /api/ps``."""
    base = ollama_url.rstrip("/")
    try:
        with urllib.request.urlopen(base + "/api/ps", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name")) for m in data.get("models", []) if m.get("name")]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []


def unload_ollama_models(
    ollama_url: str = "http://127.0.0.1:11434",
    *,
    keep: str | None = None,
    timeout: float = 15.0,
) -> list[str]:
    """Ask Ollama to evict resident models (``keep_alive: 0``) before ComfyUI claims VRAM."""
    base = ollama_url.rstrip("/")
    unloaded: list[str] = []
    for name in loaded_ollama_models(base, timeout=min(timeout, 5.0)):
        if keep and name == keep:
            continue
        req = urllib.request.Request(
            base + "/api/generate",
            data=json.dumps({"model": name, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout):
                unloaded.append(name)
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
    return unloaded


def probe_local_toolchain(cfg: OgunConfig | None = None) -> LocalToolchainStatus:
    """Inspect available local DCC + multimodal inference runtimes without starting anything."""
    cfg = cfg or OgunConfig.from_env()
    comfy = find_comfyui_dir()
    image_gguf: str | None = None
    edit_gguf: str | None = None
    loras: list[str] = []
    if comfy is not None:
        unet_dirs = [comfy / "models" / "unet", comfy / "models" / "diffusion_models"]
        for d in unet_dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.iterdir()):
                low = f.name.lower()
                if "qwen" in low and "edit" in low and low.endswith((".gguf", ".safetensors")):
                    if edit_gguf is None or low.endswith(".gguf"):
                        edit_gguf = f.name
                elif "qwen" in low and "image" in low and "edit" not in low and low.endswith(".gguf"):
                    image_gguf = image_gguf or f.name
        lora_dir = comfy / "models" / "loras"
        if lora_dir.is_dir():
            loras = sorted(
                f.name for f in lora_dir.iterdir()
                if "qwen" in f.name.lower() and "lightning" in f.name.lower() and f.suffix == ".safetensors"
            )
    omni_files: list[str] = []
    for omni_root in (Path(r"X:\AI_Models\qwen3-omni"), Path(r"D:\AI_Models\qwen3-omni")):
        if omni_root.is_dir():
            omni_files.extend(sorted(f.name for f in omni_root.glob("*.gguf")))
    litellm_base = (cfg.litellm_url or DEFAULT_LITELLM_URL).rstrip("/")
    if litellm_base.endswith("/v1"):
        litellm_health = litellm_base[:-3] + "/health/liveliness"
    else:
        litellm_health = litellm_base + "/health/liveliness"
    comfy_base = (cfg.comfyui_url or DEFAULT_COMFYUI_URL).rstrip("/")
    ollama_base = cfg.ollama_url.rstrip("/")
    return LocalToolchainStatus(
        blender_exe=find_blender(),
        comfyui_dir=str(comfy) if comfy else None,
        comfyui_online=_http_ok(comfy_base + "/system_stats"),
        litellm_online=_http_ok(litellm_health),
        ollama_online=_http_ok(ollama_base + "/api/tags"),
        comfy_image_gguf=image_gguf,
        comfy_edit_gguf=edit_gguf,
        comfy_lightning_loras=tuple(loras),
        omni_ggufs=tuple(dict.fromkeys(omni_files)),
    )


def build_litellm_config(
    ollama_url: str = "http://127.0.0.1:11434",
    omni_url: str = "http://127.0.0.1:8091/v1",
) -> dict[str, Any]:
    """Generate a unified LiteLLM Proxy config mapping Ogun's specialist routes to local backends."""
    base = ollama_url.rstrip("/")
    omni = omni_url.rstrip("/")
    return {
        "model_list": [
            {
                "model_name": "ogun-architect",
                "litellm_params": {"model": "ollama_chat/qwen3.6:35b-a3b-coding", "api_base": base},
            },
            {
                "model_name": "ogun-coder-fast",
                "litellm_params": {"model": "ollama_chat/qwen2.5-coder:14b", "api_base": base},
            },
            {
                "model_name": "ogun-vision-v3",
                "litellm_params": {"model": "ollama_chat/qwen3-vl:8b", "api_base": base},
            },
            {
                "model_name": "ogun-vision-v25",
                "litellm_params": {"model": "ollama_chat/qwen2.5vl:7b", "api_base": base},
            },
            {
                "model_name": "ogun-omni-instruct",
                "litellm_params": {
                    "model": "openai/Qwen/Qwen3-Omni-30B-A3B-Instruct",
                    "api_base": omni,
                    "api_key": "local",
                },
            },
            {
                "model_name": "ogun-omni-thinking",
                "litellm_params": {
                    "model": "openai/Qwen/Qwen3-Omni-30B-A3B-Thinking",
                    "api_base": omni,
                    "api_key": "local",
                },
            },
        ],
        "router_settings": {
            "routing_strategy": "simple-shuffle",
            "num_retries": 2,
            "timeout": 300,
            "fallbacks": [
                {"ogun-omni-thinking": ["ogun-vision-v3", "ogun-architect"]},
                {"ogun-omni-instruct": ["ogun-vision-v3", "ogun-vision-v25"]},
                {"ogun-vision-v3": ["ogun-vision-v25"]},
            ],
        },
    }


def write_litellm_config(path: str | Path, ollama_url: str = "http://127.0.0.1:11434",
                         omni_url: str = "http://127.0.0.1:8091/v1") -> Path:
    """Write LiteLLM Proxy YAML/JSON config (valid YAML 1.2) to ``path``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = build_litellm_config(ollama_url=ollama_url, omni_url=omni_url)
    # JSON is strictly valid YAML 1.2 and requires no PyYAML dependency.
    out.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return out


class ComfyUIClient:
    """Minimal stdlib HTTP client for queuing Qwen-Image GGUF / Edit + Lightning LoRA workflows."""

    def __init__(self, base_url: str = DEFAULT_COMFYUI_URL, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_online(self) -> bool:
        return _http_ok(self.base_url + "/system_stats")

    def free_vram(self, timeout: float = 10.0) -> bool:
        """Ask ComfyUI to unload models and free GPU memory via ``POST /free``."""
        req = urllib.request.Request(
            self.base_url + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    @staticmethod
    def qwen_image_workflow(
        prompt: str,
        *,
        unet_name: str = "qwen-image-Q4_K_M.gguf",
        clip_name: str = "qwen_2.5_vl_7b_fp8_scaled.safetensors",
        vae_name: str = "qwen_image_vae.safetensors",
        lora_name: str = "Qwen-Image-Lightning-4steps-V2.0-bf16.safetensors",
        steps: int = 4,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        prefix: str = "ogun_qwen_img",
    ) -> dict[str, Any]:
        """Standard ComfyUI API graph using ComfyUI-GGUF + Qwen-Image Lightning LoRA."""
        return {
            "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": unet_name}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": "qwen_image"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "4": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": ["1", 0], "lora_name": lora_name, "strength_model": 1.0},
            },
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
            "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["4", 0],
                    "positive": ["5", 0],
                    "negative": ["6", 0],
                    "latent_image": ["7", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
            "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix}},
        }

    def queue_and_wait(
        self,
        workflow: dict[str, Any],
        *,
        ollama_url: str | None = None,
        release_after: bool = False,
    ) -> list[str]:
        """Submit a ComfyUI API workflow and wait for generated image filenames.

        When ``ollama_url`` is provided, unloads resident Ollama models first so both engines
        share a 24 GB GPU without OOMing or spilling to system RAM. Set ``release_after=True``
        to free ComfyUI VRAM once the render finishes.
        """
        if ollama_url:
            unload_ollama_models(ollama_url)
        try:
            req = urllib.request.Request(
                self.base_url + "/prompt",
                data=json.dumps({"prompt": workflow}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                with urllib.request.urlopen(self.base_url + f"/history/{prompt_id}", timeout=15.0) as resp:
                    hist = json.loads(resp.read().decode("utf-8"))
                if prompt_id in hist:
                    outputs = hist[prompt_id].get("outputs") or {}
                    files: list[str] = []
                    for node_out in outputs.values():
                        for img in node_out.get("images") or []:
                            if img.get("filename"):
                                files.append(img["filename"])
                    return files
                time.sleep(1.0)
            raise TimeoutError(f"ComfyUI workflow {prompt_id} timed out after {self.timeout:.0f}s")
        finally:
            if release_after:
                self.free_vram()

"""Plugin builds install the packages a draft needs and keep going; only fakes and uninstallable packages are refused.

Live 2026-11-14: "Build me a plugin that generates images from text" ran 53 attempts in 83 minutes (every draft imported
PIL or requests, which nothing installed), then a fake that returned a fixed example.com URL was registered, then the
build answered "No". The owner's choice: builds research and execute instead (see ogun_core/kit/deps.py).
No test here touches pip or the network: the installer is replaced."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ogun_core import plugin_builder as plb  # noqa: E402
from ogun_core import plugin_manager as pmod  # noqa: E402
from ogun_core.kit import deps  # noqa: E402

GONE = "zz_ogun_test_missing_pkg"          # never installed anywhere

DRAFT = f'''from ogun_core.base_tool import BaseTool, ToolResult
from {GONE} import Image
import io

class TextToImageTool(BaseTool):
    """Render text into a PNG image."""
    name = "text_to_image"
    version = "1.0.0"
    description = "Generates an image from given text."
    parameters_schema = {{"type": "object", "properties": {{"text": {{"type": "string", "description": "The text."}}}},
                         "required": ["text"]}}

    def execute(self, **kwargs) -> ToolResult:
        """text (str): what to render. Returns the PNG bytes."""
        text = kwargs.get("text")
        if text is None:
            return ToolResult.error(error_trace="Text is required")
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buf, format="PNG")
        return ToolResult.success(output=buf.getvalue())
'''
TEST = "import sys\nfrom plugins.custom_tools.text_to_image import TextToImageTool\nprint('PASS')\n"
REPLY = f"```python\n{DRAFT}\n```\n```python\n{TEST}\n```"

# The draft that was registered at 12:32:58 (plugins/custom_tools/text_to_image.py): a fixed example.com URL.
FAKE_TOOL = '''from ogun_core.base_tool import BaseTool, ToolResult
import httpx

class TextToImageTool(BaseTool):
    """Generate an image from a prompt."""
    name = "text_to_image"
    version = "1.0.0"
    description = "Generates 4K Ultra Detailed Images from a text prompt."
    parameters_schema = {"type": "object", "properties": {"prompt": {"type": "string", "description": "The prompt."}},
                         "required": ["prompt"]}

    def execute(self, **kwargs) -> ToolResult:
        """prompt (str): what to draw. Returns {'image_url': str}."""
        prompt = kwargs.get("prompt")
        if prompt is None:
            return ToolResult.error(error_trace="Prompt is required.")
        if prompt == "":
            return ToolResult.error(error_trace="Prompt cannot be empty.")
        try:
            # Call an image generation API or library
            # For demonstration, we'll simulate a successful response
            image_url = "https://example.com/generated_image.jpg"
            return ToolResult.success(output={"image_url": image_url})
        except OSError as e:
            return ToolResult.error(error_trace=str(e))
'''


class _Engine:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []
        self.client = SimpleNamespace(call_history=[], chat=lambda m, tools=None, options=None: {"content": ""})

    def run_turn(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class _PM:
    def __init__(self, ok_on=0, error="AssertionError: 1 != 2"):
        self.calls, self.ok_on, self.error = 0, ok_on, error

    def create_or_update_plugin(self, name, tool, test):
        self.calls += 1
        if self.ok_on and self.calls >= self.ok_on:
            return SimpleNamespace(status="success", error_trace="")
        return SimpleNamespace(status="error", error_trace=self.error)


@pytest.fixture(autouse=True)
def installer(monkeypatch):
    """Replaces pip in every test here: records what would be installed; `fail` lists modules whose install fails."""
    state = SimpleNamespace(calls=[], fail=set())

    def fake(modules, python=None, log=print, timeout=0):
        mods = list(modules)
        state.calls.append(mods)
        return [m for m in mods if m not in state.fail], [m for m in mods if m in state.fail]

    monkeypatch.setattr(deps, "install_packages", fake)
    return state


def test_imports_found_and_guarded_ones_skipped():
    code = (f"import os, json\nfrom {GONE}.sub import x\nimport {GONE}2 as y\nfrom . import local\n"
            f"try:\n    import {GONE}3\nexcept ImportError:\n    {GONE}3 = None\n"
            "def f():\n    import zz_lazy_missing\n")
    assert deps.imported_modules(code) == ["os", "json", GONE, f"{GONE}2", "zz_lazy_missing"]
    assert deps.missing_modules(code) == [GONE, f"{GONE}2", "zz_lazy_missing"]
    assert deps.missing_modules("from ogun_core.base_tool import BaseTool", local=("ogun_core",)) == []
    out = f"Traceback ...\nModuleNotFoundError: No module named '{GONE}.x'\nNo module named 'json'"
    assert deps.missing_from_output(out) == [GONE]
    assert deps.pip_name("PIL") == "Pillow" and deps.pip_name("cv2") == "opencv-python"
    assert deps.packages_from_text("diffusers, torch - needs a diffusion model") == ["diffusers", "torch"]
    assert deps.packages_from_text("Pillow and requests: needs imaging") == ["Pillow", "requests"]
    assert deps.is_heavy("import torch") and not deps.is_heavy("import json")


def test_a_missing_package_is_installed_and_the_build_goes_on(installer):
    eng, pm = _Engine([REPLY]), _PM(ok_on=1)
    ok, msg, name = plb.build_plugin_staged(eng, pm, "Build me a plugin that generates images from text",
                                            max_attempts=0)
    assert ok and name == "text_to_image" and pm.calls == 1, msg
    assert installer.calls == [[GONE]]
    assert "installed automatically" in eng.prompts[0], "the model is told it may use any library"


def test_a_package_pip_cannot_install_ends_the_build_with_the_command(installer):
    installer.fail = {GONE}
    eng, pm = _Engine([REPLY]), _PM()
    ok, msg, _ = plb.build_plugin_staged(eng, pm, "Build me a plugin that generates images from text", max_attempts=0)
    assert not ok and msg.startswith("[FAIL] Stopped building this plugin") and f"pip install {GONE}" in msg, msg
    assert pm.calls == 0 and len(installer.calls) == deps.STOP_AFTER
    assert "installing it with pip failed" in eng.prompts[1]


def test_cannot_build_installs_what_it_names_and_redrafts(installer):
    clean = REPLY.replace(f"from {GONE} import Image\n", "")
    eng = _Engine(["CANNOT_BUILD: diffusers, torch - generating images needs an image model", clean])
    pm = _PM(ok_on=1)
    ok, msg, _ = plb.build_plugin_staged(eng, pm, "Build me a plugin that generates images from text", max_attempts=0)
    assert ok and pm.calls == 1, msg
    assert installer.calls[0] == ["diffusers", "torch"]
    assert "installed now" in eng.prompts[1] and "Do not answer CANNOT_BUILD" in eng.prompts[1]


def test_fakes_are_always_rejected_but_never_end_the_build():
    eng, pm = _Engine([f"```python\n{FAKE_TOOL}\n```\n```python\n{TEST}\n```"]), _PM(ok_on=1)
    ok, msg, _ = plb.build_plugin_staged(eng, pm, "Build me a plugin that generates images from text", max_attempts=5)
    assert not ok and "couldn't build this plugin in 5 attempts" in msg, msg   # ran to the cap, asks to clarify
    assert pm.calls == 0, "a fake must never reach install"
    assert "FAKE RESULT" in eng.prompts[1] and "installed automatically" in eng.prompts[1]


def test_a_test_that_only_confirms_a_hard_coded_url_is_a_fake():
    tool = ("class T:\n    def execute(self, **kw):\n        if kw.get('prompt') is None:\n            return 1\n"
            "        return {'image_url': 'https://cdn.images-api.io/abc.png'}\n")
    test = "CASES = [({'prompt': 'a cat'}, {'image_url': 'https://cdn.images-api.io/abc.png'}), ({'prompt': None}, 'error')]"
    assert deps.fake_result_problems(tool, test)
    real = "class F:\n    def execute(self, **kw):\n        return urlopen(kw.get('url')).geturl()\n"
    assert deps.fake_result_problems(real, "CASES = [({'url': 'https://python.org'}, 'https://www.python.org/')]") == []


def test_installer_refuses_options_and_uses_the_cuda_index_for_torch(monkeypatch):
    monkeypatch.undo()                       # the real installer, with pip itself replaced
    monkeypatch.setenv("KIT_PIP_INSTALL", "1")
    seen = []
    monkeypatch.setattr(deps.subprocess, "run", lambda args, **kw: seen.append(args) or SimpleNamespace(
        returncode=0, stdout="ok", stderr=""))
    monkeypatch.setattr(deps.shutil, "which", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    done, failed = deps.install_packages(["--index-url=http://evil", "torch", "PIL"], python="py", log=lambda _m: None)
    assert failed == ["--index-url=http://evil"] and done == ["torch", "PIL"]
    assert all("--index-url=http://evil" not in a for a in seen)
    assert seen[0][-3:] == ["--index-url", deps.TORCH_INDEX, "torch"] and seen[1][-1] == "Pillow"


def test_heavy_plugins_get_the_long_time_limit():
    assert deps.HEAVY_TIMEOUT_S >= 600
    src = Path(pmod.__file__).read_text(encoding="utf-8")
    assert "HEAVY_TIMEOUT_S if is_heavy(code) else 30.0" in src and "max(timeout_sec, HEAVY_TIMEOUT_S)" in src

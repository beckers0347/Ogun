"""2026-11-14 overhaul: hybrid chat routing, P-core threads, GPU-import guard, plugin template, edge-case tests,
plugin-aware routing, web_search and images in the window. Nothing here touches the network or the GPU."""
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ogun_core import research  # noqa: E402
from ogun_core.engine import CoreEngine  # noqa: E402
from ogun_core.kit import build_kit, cpu_topology, gpu_route, plugin_runner  # noqa: E402
from ogun_core.request_kind import matches_tool, request_kind  # noqa: E402
from ogun_core.ui import images  # noqa: E402

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


# --------------------------------------------------------------------------------------------- Phase 1: routing, CPU
def test_threads_are_performance_cores():
    phys, perf = cpu_topology.cores()
    assert 1 <= perf <= phys and 1 <= cpu_topology.default_threads() <= max(perf, 1)
    assert cpu_topology._expand_cpu_list("0-3,8") == {0, 1, 2, 3, 8}


@pytest.fixture
def route(monkeypatch):
    st = SimpleNamespace(holders=[], short="", cpu="qwen2.5-coder:7b")
    monkeypatch.setattr(gpu_route, "gpu_job_holders", lambda: st.holders)
    monkeypatch.setattr(gpu_route, "vram_short", lambda need, host: st.short)
    monkeypatch.setattr(gpu_route, "cpu_chat_model", lambda main, host: st.cpu)
    monkeypatch.delenv("KIT_HYBRID_CHAT", raising=False)
    return st


def test_chat_stays_on_the_gpu_while_it_is_free(route):
    r = gpu_route.choose_chat("qwen2.5-coder:14b", 9.6)
    assert (r.model, r.on_cpu, r.options) == ("qwen2.5-coder:14b", False, {})


def test_chat_moves_to_the_cpu_model_while_a_gpu_job_runs(route):
    route.holders = [{"app": "studio", "purpose": "3d generation"}]
    r = gpu_route.choose_chat("qwen2.5-coder:14b", 9.6)
    assert r.on_cpu and r.model == "qwen2.5-coder:7b" and r.options["num_gpu"] == 0
    assert r.options["num_thread"] == cpu_topology.default_threads() and "3d generation" in r.reason


def test_chat_moves_to_the_cpu_when_vram_is_short_and_waits_without_a_small_model(route):
    route.short = "7.0 GB of VRAM is used by other programs"
    assert gpu_route.choose_chat("m:14b", 9.6).on_cpu
    route.cpu = None
    r = gpu_route.choose_chat("m:14b", 9.6)
    assert not r.on_cpu and "waits for the GPU" in r.reason


def test_hybrid_routing_can_be_turned_off(route, monkeypatch):
    route.holders = [{"app": "x", "purpose": "plugin build"}]
    monkeypatch.setenv("KIT_HYBRID_CHAT", "0")
    assert not gpu_route.choose_chat("m:14b", 9.6).on_cpu


def test_chat_turn_leases_are_not_gpu_jobs(monkeypatch):
    monkeypatch.setattr(gpu_route, "live_holders", lambda exclude_pid=None: [
        {"app": "studio", "purpose": "turn"}, {"app": "ogun", "purpose": "plugin build"}])
    assert [h["purpose"] for h in gpu_route.gpu_job_holders()] == ["plugin build"]


def test_cpu_chat_model_is_the_largest_smaller_model_of_the_family(monkeypatch):
    gpu_route._CACHE.clear()
    monkeypatch.delenv("KIT_CPU_CHAT_MODEL", raising=False)
    monkeypatch.setattr(gpu_route, "_ollama_get", lambda host, path: {"models": [
        {"name": "qwen2.5-coder:14b", "size": 9e9}, {"name": "qwen2.5-coder:7b", "size": 4.7e9},
        {"name": "qwen2.5-coder:3b", "size": 1.9e9}, {"name": "llava:latest", "size": 4.7e9}]})
    assert gpu_route.cpu_chat_model("qwen2.5-coder:14b", "h") == "qwen2.5-coder:7b"
    monkeypatch.setenv("KIT_CPU_CHAT_MODEL", "phi3:mini")
    assert gpu_route.cpu_chat_model("qwen2.5-coder:14b", "h") == "phi3:mini"
    gpu_route._CACHE.clear()


def test_launcher_allows_the_gpu_and_cpu_models_at_once():
    bat = (Path(__file__).resolve().parents[1] / "run_ogun.bat").read_text(encoding="ascii")
    assert 'set "OLLAMA_MAX_LOADED_MODELS=2"' in bat


# --------------------------------------------------------------------------------- Phase 2: plugins
TYPED = '''from typing import Any
from ogun_core.base_tool import BaseTool, ToolResult

class WordCount(BaseTool):
    """Count words."""
    name = "word_count"
    description = "Returns the word count."
    parameters_schema = {"type": "object", "properties": {"text": {"type": "string", "description": "Text."}},
                         "required": ["text"]}

    def execute(self, **kwargs: Any) -> ToolResult:
        """text (str). Returns {'words': int}."""
        text = kwargs.get("text")
        if not isinstance(text, str):
            return ToolResult.error(error_trace="text must be a string")
        return ToolResult.success(output={"words": len(text.split())})
'''


def test_prompt_is_code_only_with_the_template_rules():
    p = build_kit.plugin_prompt("Ogun", "from ogun_core.base_tool import BaseTool, ToolResult")
    for part in ("EXACTLY two fenced", "no other text", "requires_gpu = True", "-> ToolResult", "PEP 484",
                 "never a bare `except:` or `except Exception`", "malformed JSON", "missing required parameter"):
        assert part in p, part
    assert "NEVER use `except Exception`. You MUST catch specific exceptions like `ValueError` or " \
           "`requests.exceptions.RequestException`." in p
    assert len(p) < 4000


def test_quality_rules_for_generated_plugins():
    assert build_kit.plugin_quality_problems(TYPED) == []
    bare = TYPED.replace('    """Count words."""\n', "").replace("-> ToolResult:", ":").replace(
        '"description": "Text."', '"x": 1')
    probs = " ".join(build_kit.plugin_quality_problems(bare))
    assert "class docstring" in probs and "-> ToolResult" in probs and "description" in probs
    broad = TYPED.replace('        text = kwargs.get("text")', '        try:\n            pass\n        except Exception:\n'
                          '            pass\n        text = kwargs.get("text")')
    assert any("except Exception" in p for p in build_kit.plugin_quality_problems(broad))
    assert build_kit.plugin_shape_problems(bare) == [], "hand-written plugins still install"


def test_tests_must_cover_an_edge_case():
    assert build_kit.edge_case_problems('CASES = [({"text": "a b"}, {"words": 2})]')
    assert build_kit.edge_case_problems('CASES = [({"text": "a b"}, {"words": 2}), ({}, "error")]') == []
    assert build_kit.edge_case_problems('CASES = [({"text": None}, "error")]') == []
    assert build_kit.edge_case_problems("assert True") == []        # no CASES list: nothing to judge


def test_gpu_imports_need_requires_gpu_and_are_refused_at_run_time(tmp_path):
    gpu = "import torch\nfrom ogun_core.base_tool import BaseTool, ToolResult\nclass T(BaseTool):\n    name = 't'\n"
    assert plugin_runner.gpu_import_problems(gpu) and not plugin_runner.requires_gpu(gpu)
    flagged = gpu + "    requires_gpu = True\n"
    assert plugin_runner.requires_gpu(flagged) and plugin_runner.gpu_import_problems(flagged) == []
    f = tmp_path / "t.py"
    f.write_text(gpu, encoding="utf-8")
    res = plugin_runner.run_isolated(tmp_path, f, {}, timeout=10)
    assert res["status"] == "error" and "Refused to run" in res["error_trace"] and "torch" in res["error_trace"]


def test_docstrings_reach_the_tool_schema():
    ns = {}
    exec(TYPED, ns)
    d = ns["WordCount"]().to_tool_schema()["function"]["description"]
    assert d.startswith("Returns the word count.") and "Count words." in d and "text (str)" in d
    assert ns["WordCount"].requires_gpu is False


# ------------------------------------------------------------------------- item 7: tools are offered and used
TOOLS = [("text_to_image", "Generates images from a text prompt."), ("roman_numeral", "Roman numerals.")]


def test_a_request_an_installed_tool_can_do_goes_to_the_tool_loop():
    assert matches_tool("generate an image of a cat", TOOLS) == "text_to_image"
    assert request_kind("generate an image of a cat", tools=TOOLS) == "task"
    assert request_kind("How many states are in the US?", tools=TOOLS) == "answer"


def test_a_new_plugin_is_in_the_very_next_requests_tools(tmp_path):
    from ogun_core.plugin_manager import PluginManager
    pm = PluginManager(base_dir=tmp_path)
    eng = CoreEngine(client=SimpleNamespace(chat=lambda *a, **k: {"content": "", "tool_calls": []}),
                     base_dir=tmp_path, plugin_manager=pm)
    before = {s["function"]["name"] for s in eng._get_active_tool_schemas()}
    test = ("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[2]))\n"
            "from plugins.custom_tools.word_count import WordCount\n"
            "assert WordCount().execute(text='a b').output == {'words': 2}\nprint('PASS')\n")
    res = pm.create_or_update_plugin("word_count", TYPED, test)
    assert res.status == "success", res
    after = {s["function"]["name"] for s in eng._get_active_tool_schemas()}
    assert "word_count" in after - before and "web_search" in after


# ------------------------------------------------------------------------- item 9: web_search
def test_web_search_fetches_only_public_addresses():
    assert not research._public_http_url("http://127.0.0.1:5010/")
    assert not research._public_http_url("http://192.168.1.1/")
    assert not research._public_http_url("file:///c:/windows/win.ini")
    assert research.page_text("http://localhost:11434/api/tags") == ""


def test_web_search_combines_backends_and_never_writes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OGUN_CHAT_WEB", "1")
    monkeypatch.setattr(research, "_brave", lambda q, n, t: [])
    monkeypatch.setattr(research, "_searxng", lambda q, n, t: [])
    monkeypatch.setattr(research, "_duckduckgo_html", lambda q, n, t: [])
    monkeypatch.setattr(research, "_official_keyless", lambda q, n, t: [
        ("Fisker Ocean", "https://en.wikipedia.org/wiki/Fisker_Ocean", "A discontinued electric SUV.")])
    monkeypatch.setattr(research, "page_text", lambda u, timeout=10: "The Fisker Ocean is an SUV. " * 20)
    out = research.web_search("fisker ocean", 3)
    assert "Fisker Ocean (https://en.wikipedia.org/wiki/Fisker_Ocean)" in out and "Text of" in out
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv("OGUN_CHAT_WEB", "0")
    assert research.web_search("x").startswith("Error: web search is off")


def test_a_ddg_bot_check_counts_as_no_results(monkeypatch):
    monkeypatch.setattr(research, "_ddg", lambda q, t: "<html>... anomaly-modal ... </html>")
    assert research._duckduckgo_html("x", 3, 5) == []


class _WebClient:
    """Answers a question by calling web_search once, then replying in words."""

    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None, options=None, format=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        if len(self.calls) == 1:
            return {"content": "", "tool_calls": [{"function": {"name": "web_search",
                                                                "arguments": {"query": "fisker ocean"}}}]}
        return {"content": "It is a discontinued electric SUV (en.wikipedia.org).", "tool_calls": []}


def test_an_answer_can_search_the_web(monkeypatch, tmp_path):
    monkeypatch.setattr(research, "web_search", lambda q, n=5: f"Results for: {q}\n- Fisker Ocean (https://x): SUV")
    client = _WebClient()
    out = CoreEngine(client=client, base_dir=tmp_path).run_turn("What is a Fisker Ocean?")
    assert out.startswith("It is a discontinued electric SUV")
    assert [t["function"]["name"] for t in client.calls[0]["tools"]] == ["web_search"]
    assert client.calls[1]["messages"][-1] == {"role": "tool",
                                                "content": "Results for: fisker ocean\n- Fisker Ocean (https://x): SUV"}


# ------------------------------------------------------------------------- item 8: images in the window
def test_images_from_files_data_uris_and_base64_fields(tmp_path):
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace" / "cat.png").write_bytes(PNG)
    (tmp_path / "workspace" / "fake.png").write_bytes(b"not an image at all" * 10)
    b64 = base64.b64encode(PNG * 20).decode()
    found = images.find_images(f'saved to workspace/cat.png and workspace/fake.png; {{"image_base64": "{b64}"}}',
                               tmp_path)
    assert len(found) == 2 and all(u.startswith("data:image/png;base64,") for u in found)
    uri = "data:image/png;base64," + b64
    assert images.find_images(f"here: {uri}", tmp_path) == [uri]


def test_images_outside_the_allowed_folders_are_never_read(tmp_path, monkeypatch):
    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "x.png").write_bytes(PNG)
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setattr(images, "allowed_roots", lambda root: [app.resolve()])
    assert images.find_images(str(outside / "x.png"), app) == []


def test_a_tool_image_is_shown_with_the_reply(tmp_path, monkeypatch):
    from ogun_core.ui import server as ui
    (tmp_path / "out.png").write_bytes(PNG)
    monkeypatch.setattr(images, "allowed_roots", lambda root: [tmp_path.resolve()])
    state = ui.UIState()
    eng = SimpleNamespace(base_dir=tmp_path, dispatch_tool=lambda name, args: json.dumps(
        {"status": "success", "output": str(tmp_path / "out.png")}))
    ui.trace_tools(eng, state)
    state.begin("chat", "Working")
    eng.dispatch_tool("text_to_image", {"prompt": "cat"})
    imgs = state.take_images()
    assert len(imgs) == 1 and imgs[0].startswith("data:image/png;base64,")
    html = (Path(ui.__file__).parent / "index.html").read_text(encoding="utf-8")
    assert "msg-images" in html and "data:image\\/(png|jpeg|gif|webp);base64," in html


def test_a_quoted_path_with_spaces_from_json_output(tmp_path):
    folder = tmp_path / "My Pictures"
    folder.mkdir()
    (folder / "a cat.png").write_bytes(PNG)
    result = json.dumps({"status": "success", "output": {"path": str(folder / "a cat.png")}})
    assert len(images.find_images(result, tmp_path)) == 1


# ------------------------------------------------------------------------- Research -> Plan -> Execute, cap, reflection
def test_research_then_plan_feeds_the_draft():
    from ogun_core.kit import plugin_pipeline as pp
    asked, searched = [], []

    def chat(prompt, n):
        asked.append(prompt)
        if "search queries" in prompt:
            return "1. pillow ImageDraw text example\n2) python Pillow ImageFont truetype docs\n```bad```"
        return "Use Pillow: Image.new, ImageDraw.text. Catch OSError, ValueError. Reject None text."

    notes = pp.research_and_plan(chat, lambda q: searched.append(q) or f"- {q} (https://pillow.readthedocs.io)", "x",
                                 log=lambda m: None)
    assert searched == ["pillow ImageDraw text example", "python Pillow ImageFont truetype docs"]
    assert "=== RESEARCH (web) ===" in notes and "=== PLAN (follow it) ===" in notes and "Catch OSError" in notes
    assert "pillow.readthedocs.io" in asked[-1], "the plan is written from the research"
    assert pp.research_and_plan(lambda p, n: "", None, "x", log=lambda m: None) == ""


def test_reflection_and_clarification():
    from ogun_core.kit import plugin_pipeline as pp
    assert pp.reflection("**REFLECTION:** line 12 used except Exception -> catch ValueError\n```python\n```") == \
        "line 12 used except Exception -> catch ValueError"
    msg = pp.clarification_message(3, "AssertionError: 1 != 2", "catch ValueError")
    assert "in 3 attempts" in msg and "AssertionError: 1 != 2" in msg and "catch ValueError" in msg
    assert "library or web API" in msg and "Nothing was registered" in msg
    assert pp.PLUGIN_MAX_ATTEMPTS == 3


def test_every_fix_prompt_asks_for_a_reflection_first():
    from ogun_core import plugin_builder as plb
    from ogun_core.kit.plugin_pipeline import REFLECTION_RULE

    class Eng:
        def __init__(self):
            self.prompts = []
            self.client = SimpleNamespace(call_history=[], chat=lambda *a, **k: {"content": ""})

        def run_turn(self, p):
            self.prompts.append(p)
            return "REFLECTION: test failed -> fix\n```python\nclass T:\n    name: str = 'adder'\n```\n```python\nassert True\n```"

    class PM:
        def create_or_update_plugin(self, *a):
            return SimpleNamespace(status="error", error_trace="AssertionError: 2 != 3")

    eng = Eng()
    ok, msg, _ = plb.build_plugin_staged(eng, PM(), "Build adder plugin", max_attempts=3)
    assert not ok and "couldn't build this plugin in 3 attempts" in msg and "tell me" in msg
    fixes = [p for p in eng.prompts if "FAILED verification" in p]
    assert fixes and all(REFLECTION_RULE in p for p in fixes)
    assert "Reflection" not in eng.prompts[0]


def test_chat_can_be_sent_to_the_cpu_always(route, monkeypatch):
    monkeypatch.setenv("KIT_HYBRID_CHAT", "always")
    r = gpu_route.choose_chat("qwen2.5-coder:14b", 9.6)
    assert r.on_cpu and r.model == "qwen2.5-coder:7b" and r.options["num_gpu"] == 0
    route.cpu = None
    r = gpu_route.choose_chat("qwen2.5-coder:14b", 9.6)
    assert r.on_cpu and r.model == "qwen2.5-coder:14b" and r.options["num_gpu"] == 0

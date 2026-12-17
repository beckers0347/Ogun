"""Headless tests for the desktop UI: no window is created and no model is called."""

import subprocess
import sys
import threading
import time
from pathlib import Path

from ogun.coding.events import LoopEvent, Step
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.config import OgunConfig
from ogun.core.hardware import build_profile
from ogun.core.llm_client import LLMError
from ogun.core.workspace import Workspace
from ogun.ui.controller import Controller, RunRequest, State, format_event, tier_badge

ROOT = Path(__file__).resolve().parents[1]


def block(path, search, replace):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, temperature=0.2):
        return self.replies.pop(0)


class BlockingStreamLLM:
    """Streams one token, then waits until released: lets a test press Stop mid-reply."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, messages, temperature=0.2):  # pragma: no cover - stream is used
        raise AssertionError

    def stream(self, messages, temperature=0.2):
        yield "thinking"
        self.started.set()
        self.release.wait(5)
        yield block("calc.py", "    return a - b\n", "    return a + b\n")


def wait_done(ctl, timeout=10.0):
    msgs = []
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        msgs.extend(ctl.drain())
        if any(m.kind in ("done", "error") for m in msgs):
            return msgs
        time.sleep(0.01)
    raise AssertionError("worker did not finish")


def make_repo(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return tmp_path


def factory_for(llm):
    def factory(req, sink, cancel):
        return CodingLoop(llm, Workspace(req.repo), LoopConfig(use_ruff=False, test_command=req.test_command),
                          on_event=sink, cancel=cancel)
    return factory


def test_run_streams_events_then_done(tmp_path):
    repo = make_repo(tmp_path)
    ctl = Controller(factory_for(FakeLLM([block("calc.py", "    return a - b\n", "    return a + b\n")])))
    assert ctl.start(RunRequest("fix add", str(repo)))
    assert ctl.state is State.RUNNING
    assert not ctl.start(RunRequest("second task", str(repo)))  # one task at a time
    msgs = wait_done(ctl)
    steps = [m.payload.step for m in msgs if m.kind == "event"]
    assert steps[:6] == [Step.INTERPRETING, Step.SCAN, Step.PLANNING, Step.PATCHING, Step.RESPONSE, Step.PATCH]
    assert Step.SYNTAX in steps and steps[-3:] == [Step.VERIFIED, Step.CRITIQUING, Step.COMPLETED]
    assert msgs[-1].kind == "done" and msgs[-1].payload.success
    assert ctl.state is State.IDLE and ctl.last_outcome.files_changed == ["calc.py"]


def test_stop_cancels_mid_stream_and_rolls_back(tmp_path):
    repo = make_repo(tmp_path)
    llm = BlockingStreamLLM()
    ctl = Controller(factory_for(llm))
    ctl.start(RunRequest("fix add", str(repo)))
    assert llm.started.wait(5)
    ctl.stop()
    assert ctl.state is State.STOPPING
    llm.release.set()
    msgs = wait_done(ctl)
    out = msgs[-1].payload
    assert out.cancelled and not out.success
    assert any(m.kind == "event" and m.payload.step is Step.CANCELLED for m in msgs)
    assert (repo / "calc.py").read_text(encoding="utf-8").endswith("a - b\n")  # nothing applied
    assert ctl.state is State.IDLE


def test_worker_errors_reach_the_ui(tmp_path):
    def factory(req, sink, cancel):
        raise LLMError("Cannot reach local model server")

    ctl = Controller(factory)
    ctl.start(RunRequest("x", str(tmp_path)))
    msgs = wait_done(ctl)
    assert msgs[-1].kind == "error" and "ollama serve" in msgs[-1].payload
    assert ctl.state is State.IDLE


def test_empty_task_is_ignored(tmp_path):
    ctl = Controller(factory_for(FakeLLM([])))
    assert not ctl.start(RunRequest("   ", str(tmp_path)))
    assert ctl.state is State.IDLE


def test_load_models_offline_reports_error():
    ctl = Controller()
    cfg = OgunConfig(ollama_url="http://127.0.0.1:9")  # nothing listens on the discard port
    ctl.load_models(cfg, probe=lambda: build_profile(12, 64, 11.9, "NVIDIA GeForce RTX 5070"))
    end = time.monotonic() + 15
    msgs = []
    while not msgs and time.monotonic() < end:
        msgs = ctl.drain()
        time.sleep(0.02)
    info = msgs[0].payload
    assert msgs[0].kind == "models" and info["installed"] == [] and info["error"]
    assert info["preferred"] == "qwen3.6:35b-a3b-coding"


def test_tier_badge_and_event_formatting():
    prof = build_profile(12, 63.9, 11.9, "NVIDIA GeForce RTX 5070")
    assert tier_badge(prof) == "Tier 3 • 64GB RAM • RTX 5070"
    assert tier_badge(build_profile(4, 8, 0)) == "Tier 1 • 8GB RAM • CPU only"
    assert format_event(LoopEvent(Step.TOKEN, "x", data={"text": "abc"})) == ("transcript", "abc", "model")
    pane, text, tag = format_event(LoopEvent(Step.LINT, "ruff FAILED", 2, False))
    assert pane == "inspector" and text.startswith("[2] lint") and tag == "fail"
    assert format_event(LoopEvent(Step.REPAIRING, "repair turn 2/3", 2))[2] == "step"


def test_controller_does_not_import_tkinter():
    code = "import sys, ogun.ui.controller; print('tkinter' in sys.modules)"
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert res.stdout.strip() == "False", res.stderr


class FakeText:
    def __init__(self):
        self.chunks = []

    def yview(self):
        return (0.0, 1.0)

    def configure(self, **kw):
        pass

    def insert(self, index, text, tag=""):
        self.chunks.append((text, tag))

    def see(self, index):
        pass

    def index(self, what):
        return "1.0"

    def get(self, a, b):
        return "".join(t for t, _ in self.chunks)

    def tag_add(self, *a):
        pass


class FakeVar:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class FakeWidget:
    def __init__(self):
        self.config = {}

    def configure(self, **kw):
        self.config.update(kw)


def test_app_renders_messages_with_fake_widgets():
    """Drive OgunApp.handle() with stand-in widgets: tkinter is never started."""
    from ogun.core.types import CodingOutcome
    from ogun.ui.app import OgunApp
    from ogun.ui.controller import UiMessage

    app = OgunApp.__new__(OgunApp)
    app.ctl = Controller()
    app.transcript, app.inspector = FakeText(), FakeText()
    app.badge, app.status, app.model = FakeVar(), FakeVar(), FakeVar()
    app.model_box, app.run_btn, app.stop_btn = FakeWidget(), FakeWidget(), FakeWidget()
    app._streamed, app._started = False, time.monotonic()

    prof = build_profile(12, 64, 12, "NVIDIA GeForce RTX 5070")
    app.handle(UiMessage("models", {"profile": prof, "installed": ["qwen2.5-coder:14b"],
                                    "preferred": "qwen2.5-coder:14b", "error": ""}))
    assert app.badge.get().startswith("Tier 3") and app.model.get() == "qwen2.5-coder:14b"

    app.handle(UiMessage("event", LoopEvent(Step.PATCHING, "attempt 1/3", 1)))
    app.handle(UiMessage("event", LoopEvent(Step.RESPONSE, "1 block", 1, data={"text": "plan + edits"})))
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"
    app.handle(UiMessage("event", LoopEvent(Step.PATCH, "patched x.py", 1, True, data={"diffs": {"x.py": diff}})))
    tags = {text: tag for text, tag in app.inspector.chunks}
    assert tags["+b\n"] == "add" and tags["-a\n"] == "del" and tags["@@ -1 +1 @@\n"] == "hunk"
    assert ("plan + edits", "model") in app.transcript.chunks  # non-streamed reply still shown

    app.handle(UiMessage("done", CodingOutcome(True, 1, ["x.py"])))
    assert app.run_btn.config["state"] == "normal" and app.stop_btn.config["state"] == "disabled"
    assert app.status.get().startswith("Verified in 1 attempt")

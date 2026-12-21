"""Vague-prompt comparison with Opus and Fable ("it's slow, fix it", "make me a todo app").

Ogun never told the user what it had changed, checked nothing against such requests (they state no
requirements), and answered "numbers seem off, can you look" instead of fixing the numbers."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ogun.chat.engine import ChatConfig, ChatEngine
from ogun.chat.events import ChatStep
from ogun.chat.memory import SessionStore
from ogun.chat.prompts import ARITHMETIC_NOTE, EXAMPLES, REVIEW_SYSTEM
from ogun.chat.quality import classify_effort, example_sums, uncalculated_figures
from ogun.chat.tools import ChatToolbox, ToolCall
from ogun.coding import prompts, side_by_side
from ogun.coding.events import Step
from ogun.coding.loop import CodingLoop, LoopConfig, _marked_lines
from ogun.core.config import OgunConfig
from ogun.core.hardware import build_profile
from ogun.core.llm_client import LLMClient, LLMError
from ogun.core.workspace import Workspace
from ogun.reasoning.interpreter import wants_answer

SOURCE = "def total(xs):\n    \"\"\"Sum, 10% off from 100 up.\"\"\"\n    t = sum(xs)\n    return t * 0.9 if t > 100 else t\n"
FIX = ("shop.py\n<<<<<<< SEARCH\n    return t * 0.9 if t > 100 else t\n=======\n"
       "    return t * 0.9 if t >= 100 else t\n>>>>>>> REPLACE\n")
HALF_FIX = FIX.replace("t >= 100", "t > 99.5")
FIX_AFTER_HALF = FIX.replace("t > 100 else", "t > 99.5 else")


class FakeLLM:
    def __init__(self, coder, looks=(), closing="Totals of exactly 100 now get the discount."):
        self.coder, self.looks, self.closing, self.calls, self.think = list(coder), list(looks), closing, [], None

    def chat(self, messages, temperature=0.2):
        system = messages[0].content
        self.calls.append((system, messages[-1].content, self.think))
        if system == prompts.SECOND_LOOK_SYSTEM:
            return self.looks.pop(0) if self.looks else "NONE"
        if system == prompts.COMPARE_SYSTEM:
            return self.compare
        if system == prompts.DIAGNOSE_SYSTEM:
            return self.diagnosis
        if system == prompts.CLOSING_SYSTEM:
            if isinstance(self.closing, Exception):
                raise self.closing
            return self.closing
        return self.coder.pop(0)

    compare = "no script"
    diagnosis = "NAME: total\nMATCH: yes"

    def seen(self, system):
        return [c for c in self.calls if c[0] == system]


def run(tmp_path, llm, task="the totals are wrong sometimes", events=None, **cfg):
    (tmp_path / "shop.py").write_text(SOURCE, encoding="utf-8")
    opts = {"use_ruff": False, "use_typecheck": False, "second_look": True, "closing_message": True, **cfg}
    sink = events.append if events is not None else None
    return CodingLoop(llm, Workspace(tmp_path), LoopConfig(**opts), on_event=sink).run(task)


def test_short_request_gets_guidance_and_a_closing_message(tmp_path):
    events = []
    llm = FakeLLM([FIX])
    out = run(tmp_path, llm, events=events)
    assert out.success and out.summary == llm.closing
    assert prompts.SHORT_EDIT_NOTE in llm.seen(prompts.SYSTEM_PROMPT)[0][1]
    assert [e.data["text"] for e in events if e.step is Step.SUMMARY] == [llm.closing]
    _, closing, think = llm.seen(prompts.CLOSING_SYSTEM)[0]
    assert "-    return t * 0.9 if t > 100" in closing and "syntax only" in closing
    assert think is False and llm.think is None  # no hidden reasoning for the report, setting restored


def test_second_look_sees_the_original_and_drives_a_repair(tmp_path):
    llm = FakeLLM([HALF_FIX, FIX_AFTER_HALF], looks=["DEFECT: shop.py total: [99.8] is discounted, should not be"])
    out = run(tmp_path, llm)
    assert out.success and out.attempts == 2
    look = llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    assert "t > 100" in look and "t > 99.5" in look
    assert "[99.8] is discounted" in llm.seen(prompts.SYSTEM_PROMPT)[1][1]
    assert "t >= 100" in (tmp_path / "shop.py").read_text(encoding="utf-8")


def test_functions_are_checked_against_their_docstrings_first(tmp_path):
    llm = FakeLLM([FIX])
    llm.diagnosis = "NAME: total\nMATCH: NO\nFIX: total: 100 gets no discount -> 90\n- KEEP: 99 stays 99"
    assert run(tmp_path, llm).success
    assert llm.calls[0][0] == prompts.DIAGNOSE_SYSTEM and llm.calls[0][2] is False
    first_edit = llm.seen(prompts.SYSTEM_PROMPT)[0][1]
    assert "FIX: total: 100 gets no discount -> 90\nKEEP: 99 stays 99" in first_edit and "MATCH" not in first_edit
    look = llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]  # the review knows which changes were intended
    assert "## Planned changes, decided before editing\nFIX: total: 100 gets no discount -> 90" in look
    assert llm.think is None
    clean = FakeLLM([FIX])  # nothing found: no empty section in the prompt
    run(tmp_path, clean)
    assert "What the inspection found" not in clean.seen(prompts.SYSTEM_PROMPT)[0][1]


def test_second_look_sees_what_the_other_candidate_did(tmp_path):
    llm = FakeLLM([HALF_FIX, FIX])
    run(tmp_path, llm, candidates=2)
    look = llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    assert "independent attempt" in look and "t > 99.5" in look and "t >= 100" in look


def test_failed_repair_after_second_look_keeps_the_passing_version(tmp_path):
    llm = FakeLLM([HALF_FIX, "no blocks", "no blocks"], looks=["DEFECT: shop.py total: 99.8"])
    out = run(tmp_path, llm)
    assert out.success and "t > 99.5" in (tmp_path / "shop.py").read_text(encoding="utf-8")
    assert "99.8" in llm.seen(prompts.CLOSING_SYSTEM)[0][1]  # the doubt is passed on to the user


COMPARE = """```python
case("exactly 100", lambda load: load("shop").total([100]))
```"""


def test_old_and_new_versions_run_side_by_side(tmp_path):
    llm = FakeLLM([HALF_FIX.replace("99.5", "100.5"), FIX.replace("t > 100 else", "t > 100.5 else")],
                  looks=["DEFECT: shop.py total: exactly 100 still gets no discount"])
    llm.compare = COMPARE.replace("case(", "from test import case\ncase(", 1)  # an import models add anyway
    out = run(tmp_path, llm)
    assert out.success and out.attempts == 2
    assert "CASE exactly 100 | before: 100 | after: 100" in llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    # the report describes the final files, not the version the second look rejected
    assert "CASE exactly 100 | before: 100 | after: 90.0" in llm.seen(prompts.CLOSING_SYSTEM)[0][1]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shop.py"]


def test_detailed_requests_and_default_config_are_unchanged(tmp_path):
    detailed = ("Change total in shop.py so that a sum of exactly 100 also gets the ten percent discount and "
                "keep every other result the same as it is now.")
    llm = FakeLLM([FIX])
    assert run(tmp_path, llm, detailed).success
    assert prompts.SHORT_EDIT_NOTE not in llm.seen(prompts.SYSTEM_PROMPT)[0][1]
    plain = FakeLLM([FIX])
    out = run(tmp_path, plain, second_look=False, closing_message=False)
    assert out.success and out.summary == "" and len(plain.calls) == 1


def test_a_missing_report_does_not_fail_finished_work(tmp_path):
    out = run(tmp_path, FakeLLM([FIX], closing=LLMError("server gone")))
    assert out.success and out.summary == ""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_html_pages_are_checked(tmp_path):
    loop = CodingLoop(FakeLLM([]), Workspace(tmp_path), LoopConfig())
    good = "<input id=\"a\"><script>document.getElementById('a').focus();</script>"
    (tmp_path / "ok.html").write_text(good, encoding="utf-8")
    assert loop.verify(["ok.html"]).ok
    (tmp_path / "bad.html").write_text(good.replace("focus();", "focus(;"), encoding="utf-8")
    assert "does not parse" in loop.verify(["bad.html"]).output
    (tmp_path / "id.html").write_text(good.replace("id=\"a\"", "id=\"b\""), encoding="utf-8")
    assert "no element has that id" in loop.verify(["id.html"]).output


@pytest.mark.parametrize("text, answer", [
    ("can you look at the report script, numbers seem off", False),
    ("could you check main.py, it keeps crashing", False),
    ("can you explain how the cache works", True),
    ("why is it slow?", True),
])
def test_complaints_are_work_not_questions(text, answer):
    assert wants_answer(text) is answer


def test_thinking_switch_reaches_ollama_only_for_reasoning_models():
    client = LLMClient(OgunConfig(), build_profile(12, 64, 12, "GPU"), model="m")
    client.think = False
    assert "think" not in client._payload([], 0.2, stream=False)[1]
    client._reasons = True
    body = client._payload([], 0.2, stream=False)[1]
    assert body["think"] is False and body["options"]["num_predict"] == 12_000  # and such a reply always ends
    client.think = None
    assert "num_predict" not in client._payload([], 0.2, stream=False)[1]["options"]
    assert "think" not in client._payload([], 0.2, stream=False)[1]


def test_chat_thinks_only_for_the_configured_efforts(tmp_path):
    class ChatLLM:
        think = None

        def __init__(self):
            self.seen = []

        def chat(self, messages, temperature=0.2):
            self.seen.append((self.think, messages[0].content))
            return "Hello."

    llm = ChatLLM()
    engine = ChatEngine(llm, ChatConfig(stream=False, enable_critique=False, think_efforts=("deep",)),
                        store=SessionStore(tmp_path))
    engine.send("hi")
    engine.send("hi", effort_override="deep")
    assert [t for t, _ in llm.seen] == [False, True] and "Today is " in llm.seen[0][1]


def test_money_questions_are_sent_to_the_calculator(tmp_path):
    seen = []

    class LLM:
        def chat(self, messages, temperature=0.7, seed=None):
            seen.append(" ".join(m.content for m in messages))
            return "About $29,450 after ten years at 4%."

    engine = ChatEngine(llm=LLM(), config=ChatConfig(stream=False), store=SessionStore(tmp_path), toolbox=ChatToolbox())
    engine.send("if i put away 200 a month how much will i have")
    engine.send("my 2 cats keep fighting, any ideas")
    assert ARITHMETIC_NOTE.split("{example}")[0] in seen[0] and '"savings_table(200)"' in seen[0]
    assert "This message needs arithmetic" not in seen[-1]


def test_calculator_takes_several_expressions_and_survives_a_bad_one():
    ok, out = ChatToolbox().execute(ToolCall("calculator", {"expressions": ["200*12", "x+", "200*((1+0.04/12)**120-1)/(0.04/12)"]}))
    first, bad, savings = out.splitlines()
    assert ok and first == "200*12 = 2400" and "error" in bad
    assert round(float(savings.split(" = ")[1])) == 29450


@pytest.mark.parametrize("text, effort", [
    ("what is 2 + 2?", "quick"),
    ("hi", "quick"),
    ("is my car dying?", "standard"),  # short, but needs a judgement and not a lookup
    ("why did einstein fail math?", "standard"),
])
def test_only_lookups_skip_thinking(text, effort):
    assert classify_effort(text) == effort


class LoopingLLM:
    """Thinks in circles until thinking is switched off."""

    think = None
    max_think_chars = 0

    def __init__(self, answer="Walk 20 minutes a day."):
        self.answer, self.seen = answer, []

    def chat(self, messages, temperature=0.7, seed=None, include_thinking=True):
        self.seen.append((self.think, self.max_think_chars))
        return "<think>Keep it simple. Keep it simple.</think>" if self.think else self.answer


def test_unfinished_thinking_is_never_shown_as_the_answer(tmp_path):
    llm = LoopingLLM()
    engine = ChatEngine(llm, ChatConfig(stream=False), store=SessionStore(tmp_path))
    out = engine.send("thats too much, simpler please", effort_override="standard")
    assert out.reply == "Walk 20 minutes a day." and "Keep it simple" in out.thinking
    assert [t for t, _ in llm.seen] == [True, False] and llm.seen[0][1] == ChatConfig().max_think_chars
    silent = ChatEngine(LoopingLLM(answer=""), ChatConfig(stream=False), store=SessionStore(tmp_path))
    reply = silent.send("thats too much, simpler please", effort_override="standard").reply
    assert "Keep it simple" not in reply and "ask again" in reply


def compare(tmp_path, cases, before, after):
    root = tmp_path / "a folder\\with Users"  # a backslash-U path is what used to break every generated script
    for name, files in (("before", before), ("after", after)):
        for rel, text in files.items():
            (root / name).mkdir(parents=True, exist_ok=True)
            (root / name / rel).write_text(text, encoding="utf-8")
    (root / "cases.py").write_text(cases, encoding="utf-8")
    shutil.copy(side_by_side.__file__, root / "side_by_side.py")
    out = subprocess.run([sys.executable, "-X", "utf8", "side_by_side.py"], cwd=root, capture_output=True, text=True,
                         encoding="utf-8", timeout=90).stdout
    return dict(line[5:].split(" | ", 1) for line in out.splitlines() if line.startswith("CASE "))


def test_runner_shows_differences_crashes_and_repeated_state(tmp_path):
    old = "def pick(rows, k, seen=[]):\n    seen.append(k)\n    return next(v for a, v in rows if a == k), len(seen)\n"
    new = "def pick(rows, k):\n    return dict(rows)[k], 1\n"
    cases = """
case("same key twice", lambda load: load("m").pick([(1, "A"), (1, "B")], 1))
case("called twice", lambda load: [load("m").pick([(1, "A")], 1) for _ in range(2)][-1])
case("missing key", lambda load: load("m").pick([], 1))
cli("script", "tool.py", ["1"], ["x"], files={"in.csv": "a,b"})
"""
    tool = "import sys\nprint(open('in.csv').read(), int(sys.argv[1]))\n"
    got = compare(tmp_path, cases, {"m.py": old, "tool.py": tool},
                  {"m.py": new, "tool.py": tool.replace("int(sys.argv[1])", "sys.argv[1]")})
    assert got["same key twice"] == "before: ('A', 1) | after: ('B', 1)"
    assert got["called twice"] == "before: ('A', 2) | after: ('A', 1)"
    assert "before: ERROR StopIteration" in got["missing key"] and "after: ERROR KeyError" in got["missing key"]
    before, after = got["script"].split(" | after: ")
    assert "exit 0 a,b 1" in before and "CRASH ValueError" in before
    assert "exit 0 a,b x" in after and "CRASH" not in after


def test_runner_survives_a_case_that_never_ends(tmp_path, monkeypatch):
    fast = Path(side_by_side.__file__).read_text(encoding="utf-8").replace("CASE_TIMEOUT_S = 12.0", "CASE_TIMEOUT_S = 0.5")
    runner = tmp_path / "side_by_side.py"
    runner.write_text(fast, encoding="utf-8")
    monkeypatch.setattr(side_by_side, "__file__", str(runner))
    got = compare(tmp_path, 'case("loop", lambda load: load("m").f())\ncase("next", lambda load: load("m").g())\n',
                  {"m.py": "def f():\n    while True: pass\ndef g(): return 1\n"},
                  {"m.py": "def f(): return 2\ndef g(): return 1\n"})
    lines = list(got.values())
    assert any("before: TIMED OUT" in v and "after: 2" in v for v in lines) and got["next"] == "before: 1 | after: 1"


def test_cases_that_only_fail_are_not_reported_as_equal(tmp_path):
    llm = FakeLLM([FIX])
    llm.compare = '```python\ncase("wrong name", lambda load: load("shopp").total([100]))\n```'
    assert run(tmp_path, llm).success
    assert "wrong name" not in llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    assert "syntax only" in llm.seen(prompts.CLOSING_SYSTEM)[0][1]


def test_calculator_knows_savings_and_loans():
    ok, out = ChatToolbox().execute(ToolCall("calculator", {"expressions": [
        "savings(200, 7, 30)", "savings(200, 0, 1, 500)", "loan_payment(20000, 6, 5)", "savings_table(200)"]}))
    assert ok and "= 243994.2" in out and "= 2900" in out and "= 386.66" in out
    assert "| 10 years | 24,000 | 29,450 | 34,617 |" in out


def test_draft_is_edited_before_it_is_shown(tmp_path):
    draft = "Sleep at the same time every day. " * 8 + "Set your phone to 300% brightness."
    shown = []

    class LLM:
        think = None

        def __init__(self):
            self.calls = []

        def stream(self, messages, temperature=0.7, seed=None, include_thinking=True):
            self.calls.append((messages, self.think))
            yield from ["Keep the same ", "wake-up time."] if messages[0].content == REVIEW_SYSTEM else ["<think>hm</think>", draft]

    llm = LLM()
    engine = ChatEngine(llm, ChatConfig(review_efforts=("standard",), num_ctx=65536), store=SessionStore(tmp_path),
                        on_event=lambda e: shown.append(e.data.get("text", "")) if e.step is ChatStep.TOKEN else None)
    out = engine.send("my sleep is messed up, help")
    assert out.reply == "Keep the same wake-up time." == "".join(shown) and out.revised and out.thinking == "hm"
    assert "300% brightness" in llm.calls[1][0][1].content and llm.calls[1][1] is False
    assert EXAMPLES in llm.calls[0][0][0].content
    assert engine.session.turns[-1].content == out.reply
    small = ChatEngine(LLM(), ChatConfig(num_ctx=8192), store=SessionStore(tmp_path))
    small.send("my sleep is messed up, help")
    assert EXAMPLES not in small.llm.calls[0][0][0].content and len(small.llm.calls) == 1


def test_runner_tries_repeated_keys_by_itself(tmp_path):
    old = ("def join(orders, people):\n    out = []\n    for o in orders:\n"
           "        out.append(next((p['name'] for p in people if p['id'] == o), None))\n    return out\n")
    new = "def join(orders, people):\n    names = {p['id']: p['name'] for p in people}\n    return [names.get(o) for o in orders]\n"
    cases = 'case("plain", lambda load: load("m").join([1, 2], [{"id": 1, "name": "Al"}]))\n'
    got = compare(tmp_path, cases, {"m.py": old}, {"m.py": new})
    assert got["plain"] == "before: ['Al', None] | after: ['Al', None]"
    changed = [f"{k} {v}" for k, v in got.items() if "with argument" in k]
    assert len(changed) == 1 and "a second record with the same 'id'" in changed[0]
    assert "before: ['Al', None] | after: ['Al_2', None]" in changed[0]
    risky = compare(tmp_path, cases, {"m.py": "import subprocess\n" + old}, {"m.py": "import subprocess\n" + new})
    assert list(risky) == ["plain"]  # no made-up arguments for code that can start programs or delete files


@pytest.mark.parametrize("text, sums", [
    ("if i put away 200 a month how much will i have", '"savings_table(200)"'),
    ("saving $50 a week", '"savings_table(216.67)"'),
    ("i invest 1.5k every month", '"savings_table(1500)"'),
    ("rent is 1200 a month, can i afford it on 40k", '"1350*12", "85*0.18"'),
])
def test_saving_questions_name_the_exact_calculation(text, sums):
    assert example_sums(text) == sums


def test_figures_nobody_calculated_are_found():
    tools = "calculator: 29,450 34617.0 243994.2"
    answer = "By 2036 you'd have $29,450, or about $34,600 at 7%, and $78,564 after 20 years (30 years: 243,994)."
    assert uncalculated_figures(answer, tools) == ["78,564"]


def test_variations_still_line_up_after_a_hang_in_one_version(tmp_path, monkeypatch):
    runner = tmp_path / "side_by_side.py"
    runner.write_text(Path(side_by_side.__file__).read_text(encoding="utf-8").replace(
        "CASE_TIMEOUT_S = 12.0", "CASE_TIMEOUT_S = 0.5"), encoding="utf-8")
    monkeypatch.setattr(side_by_side, "__file__", str(runner))
    tail = "def last(rows): return {}\n"
    got = compare(tmp_path, 'case("slow", lambda load: load("m").f([1]))\ncase("ok", lambda load: load("m").last([(1, "A")]))\n',
                  {"m.py": "def f(xs):\n    while True: pass\n" + tail.format("next(v for k, v in rows)")},
                  {"m.py": "def f(xs): return xs\n" + tail.format("dict(rows)[1]")})
    assert any("same item 0" in k and v == "before: A | after: A_2" for k, v in got.items())


def test_endless_thinking_falls_back_to_a_direct_answer(tmp_path):
    class Thinker(FakeLLM):
        max_think_chars = 999
        limits = ()

        def chat(self, messages, temperature=0.2):
            self.limits += ((self.think, self.max_think_chars),)
            if self.think is not False and messages[0].content in (prompts.SYSTEM_PROMPT, prompts.SECOND_LOOK_SYSTEM):
                return ""  # what is left of a reply that was cut off while it was still thinking
            return super().chat(messages, temperature)

    llm = Thinker([FIX])
    out = run(tmp_path, llm)
    assert out.success and out.attempts == 1 and "t >= 100" in (tmp_path / "shop.py").read_text(encoding="utf-8")
    assert {24_000, 10_000} <= {n for think, n in llm.limits if think is None}
    assert (llm.think, llm.max_think_chars) == (None, 999)


@pytest.mark.parametrize("line", ["DEFECT: shop.py total: 100", "DEFECT shop.py total: 100", "- **DEFECT**: shop.py total: 100",
                                  "1. Defect - shop.py total: 100"])
def test_findings_count_however_the_model_punctuates_them(line):
    assert _marked_lines(f"Checked every line.\n{line}\nNo other defects.", "DEFECT") == ["DEFECT: shop.py total: 100"]
    assert _marked_lines("NONE", "DEFECT") == []


def test_badly_written_cases_are_rewritten_once_and_kept_out_of_the_report(tmp_path):
    bad = '```python\ncase("a", lambda load: load("shop").total(5))\ncase("b", lambda load: load("shop").total([]))\n```'
    good = ('```python\ncase("exactly 100", lambda load: load("shop").total([100]))\ncase("small", lambda load: load("shop").total([1]))'
            '\ncase("not a list", lambda load: load("shop").total(5))\n```')
    scripts = [bad, good]

    class LLM(FakeLLM):
        @property
        def compare(self):
            return scripts.pop(0)

    llm = LLM([FIX])
    assert run(tmp_path, llm).success and not scripts
    assert "write all cases again" in llm.seen(prompts.COMPARE_SYSTEM)[1][1]
    assert "CASE exactly 100 | before: 100 | after: 90.0" in llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    closing = llm.seen(prompts.CLOSING_SYSTEM)[0][1]
    assert "exactly 100" in closing and "TypeError" not in closing


def test_the_reason_cases_did_not_run_is_passed_back(tmp_path):
    llm = FakeLLM([FIX])
    llm.compare = '```python\ncase("open", lambda load: (1}\n```'
    assert run(tmp_path, llm).success
    assert "SyntaxError" in llm.seen(prompts.COMPARE_SYSTEM)[1][1]


def test_runner_damages_files_by_itself(tmp_path):
    tool = ("import csv, sys\ntotal = 0\nfor row in csv.DictReader(open(sys.argv[1], encoding='utf-8')):\n"
            "    total += int(row['n'])\nprint(total)\n")
    fixed = tool.replace("int(row['n'])", "int(row.get('n') or 0)")
    cases = 'from cases import case, cli\ncli("sum", "t.py", ["in.csv"], files={"in.csv": "n,b\\n12,x\\n34,y\\n"})\n'
    got = compare(tmp_path, cases, {"t.py": tool}, {"t.py": fixed})
    assert got["sum"] == "before: exit 0 46 | after: exit 0 46" or got["sum"].startswith("before: exit 0 46")
    bom = next(v for k, v in got.items() if "BOM" in k)
    assert "CRASH KeyError" in bom and bom.split(" | after: ")[1].startswith("exit 0 0")  # no crash, but a wrong total
    assert any("missing" in k and "after: exit 1  stderr: CRASH FileNotFoundError" in v for k, v in got.items())


def test_a_rambling_review_is_cut_off(tmp_path):
    class Rambler(FakeLLM):
        said = 0

        def stream(self, messages, temperature=0.2):
            if messages[0].content != prompts.SECOND_LOOK_SYSTEM:
                yield self.chat(messages, temperature)
                return
            for _ in range(10_000):
                self.said += 1
                yield "Wait, let me look at that again. "

    llm = Rambler([FIX])
    assert run(tmp_path, llm).success and llm.said < 200


def test_one_mistyped_case_does_not_cost_the_others(tmp_path):
    code = {"m.py": "def f(xs): return len(xs)\n"}
    got = compare(tmp_path, 'ROWS = [1, 2]\ncase("bad", lambda load: load("m").f([{1: 2]))\n\n'
                            'case("good", lambda load: load("m").f(ROWS))\n', code, code)
    assert got["good"] == "before: 2 | after: 2" and "bad" not in got


def test_cases_can_bring_files_and_a_worse_rewrite_is_ignored(tmp_path):
    code = {"m.py": "def f(p): return open(p).read()\n"}
    got = compare(tmp_path / "a", 'case("reads", lambda load: load("m").f("x.txt"), files={"x.txt": "hello"})\n', code, code)
    assert got["reads"] == "before: hello | after: hello"
    first = ('```python\ncase("exactly 100", lambda load: load("shop").total([100]))\n'
             'case("bad", lambda load: load("shop").total(5))\ncase("bad too", lambda load: load("shop").total(6))\n```')
    scripts = [first, "```python\ncase(nonsense)\n```"]

    class LLM(FakeLLM):
        @property
        def compare(self):
            return scripts.pop(0)

    llm = LLM([FIX])
    (tmp_path / "b").mkdir()
    assert run(tmp_path / "b", llm).success and not scripts
    assert "CASE exactly 100 | before: 100 | after: 90.0" in llm.seen(prompts.SECOND_LOOK_SYSTEM)[0][1]
    assert "CASE exactly 100" in llm.seen(prompts.CLOSING_SYSTEM)[0][1]


def test_praise_is_not_a_defect_and_an_endless_closing_message_is_dropped(tmp_path):
    class LLM(FakeLLM):
        said = 0

        def stream(self, messages, temperature=0.2):
            if messages[0].content != prompts.CLOSING_SYSTEM:
                yield self.chat(messages, temperature)
                return
            for _ in range(10_000):
                self.said += 1
                yield "And it also adds things up. "

    llm = LLM([FIX])
    llm.looks = ["DEFECT: shop.py total: the count uses the full list, which is correct for this label"]
    out = run(tmp_path, llm)
    assert out.success and out.attempts == 1 and llm.said < 200
    assert "And it also" not in out.summary


def test_mixed_up_calls_and_one_failing_call_still_give_results(tmp_path):
    code = {"m.py": "import sys\ndef f(x): return x\nif __name__ == '__main__': print(open(sys.argv[1]).read())\n"}
    got = compare(tmp_path, 'case("script", "m.py", ["a.txt"], files={"a.txt": "hi"})\ncli(nonsense)\n'
                            'case("value", lambda load: load("m").f(3), {})\n', code, code)
    assert got["script"].startswith("before: exit 0 hi") and got["value"] == "before: 3 | after: 3"


def test_one_broken_row_is_tried_too(tmp_path):
    old = {"t.py": "import sys\nprint(sum(int(x.split(',')[1]) for x in open(sys.argv[1])))\n"}
    new = {"t.py": "import sys\nn = 0\nfor x in open(sys.argv[1]):\n    try: n += int(x.split(',')[1])\n"
                   "    except (ValueError, IndexError): pass\nprint(n)\n"}
    got = compare(tmp_path, 'cli("sum", "t.py", ["a.csv"], files={"a.csv": "a,1\\nb,2\\n"})\n', old, new)
    line = next(v for k, v in got.items() if "one broken row" in k)
    assert "CRASH ValueError" in line.split("| after:")[0] and "exit 0 3" in line.split("| after:")[1]

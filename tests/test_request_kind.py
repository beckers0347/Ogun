"""Questions are answered in words; only work on files/code/programs reaches the tool planner (ogun_core/request_kind.py).

Live 2026-11-14: a stock-diversification question was planned as a coding job (a script, its unit test and a .txt)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ogun_core.engine import CoreEngine  # noqa: E402
from ogun_core.request_kind import _rules, request_kind  # noqa: E402

PORTFOLIO = ("If i want to diversify my Stock Portfolio what's the best way to do so for long term growth and large "
             "dividend payouts without investing in high risk stocks.")


@pytest.mark.parametrize("text, want", [
    (PORTFOLIO, "answer"),
    ("How many states are in the united states", "answer"),
    ("What is a Fisker Ocean?", "answer"),
    ("Explain the difference between a list and a tuple", "answer"),
    ("how do I read a csv file in python?", "answer"),
    ("Should I use SQLite or Postgres for a small app?", "answer"),
    ("give me tips for better sleep", "answer"),
    ("Build me a command-line tool called dupefinder that finds duplicate files", "task"),
    ("fix add() in workspace/calc/calc.py so test_calc.py passes", "task"),
    ("make a temperature converter plugin", "task"),
    ("Can you write a script that renames my photos by date?", "task"),
    ("Build me a plugin that generates images from text", "task"),
    ("create a snake game in python", "task"),
    ("why is my test failing?", "task"),
    ("what does the parse function do", "task"),
    ("list the files in the workspace", "task"),
    ("run the tests", "task"),
])
def test_clear_wording_needs_no_model_call(text, want):
    assert _rules(text) == want, text


def test_unclear_wording_asks_the_model_and_falls_back_to_task():
    assert _rules("what does mul do") is None and _rules("write a poem about rain") is None
    seen = []
    assert request_kind("what does mul do", lambda p, s: seen.append(p) or {"kind": "task"},
                        "Projects in the user's workspace: calc") == "task"
    assert "calc" in seen[0], "the model is told what exists locally"
    assert request_kind("write a poem about rain", lambda p, s: {"kind": "answer"}) == "answer"
    assert request_kind("write a poem about rain", lambda p, s: None) == "task"          # check failed: old behaviour
    assert request_kind("write a poem about rain") == "task"                           # no model: old behaviour


class _Client:
    supports_structured = True
    model = "qwen2.5-coder:14b"

    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None, options=None, format=None):
        self.calls.append({"messages": messages, "tools": tools, "format": format})
        if format:
            raise AssertionError("a clear question must not reach the planner or the kind check")
        return {"content": "Spread money across dividend ETFs and sectors...", "tool_calls": []}


def test_a_question_is_answered_in_one_call_without_tools_or_files(tmp_path):
    client = _Client()
    eng = CoreEngine(client=client, base_dir=tmp_path)
    out = eng.run_turn(PORTFOLIO)
    assert out.startswith("Spread money across dividend ETFs")
    assert len(client.calls) == 1
    assert [t["function"]["name"] for t in (client.calls[0]["tools"] or [])] in ([], ["web_search"])  # no file tools
    assert "Answer the user's message directly" in client.calls[0]["messages"][0]["content"]
    assert not (tmp_path / "workspace").exists() or not any((tmp_path / "workspace").rglob("*.py"))
    assert eng.messages[-1] == {"role": "assistant", "content": out}

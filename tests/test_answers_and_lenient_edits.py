"""Replays of the qwen2.5-coder:14b failures that left the user with no output.

* "What does a Python decorator do?" was forced through the edit loop: the correct prose
  answer counted as a failed patch, every retry was flagged a "duplicate", and the run
  ended FAILED.
* "Create todo.py ..." got a complete file, but the model put it in SEARCH as well as
  REPLACE, so the patch was refused with "todo.py does not exist".
* Best-of-N candidates came back identical because every call used the same seed.
"""

from __future__ import annotations

import pytest

from ogun.coding import prompts
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.edits import Patcher, fuzzy_replace
from ogun.core.workspace import Workspace
from ogun.reasoning.interpreter import wants_answer


# ---------------------------------------------------------------- routing
@pytest.mark.parametrize("task", [
    "What does a Python decorator do? Explain briefly.",
    "How does main.py load plugins?",
    "Explain the difference between a list and a tuple",
    "why is my loop slow?",
    "How do I add logging to app.py?",
    "Is asyncio faster than threads for file IO?",
    "the build uses which python version?",
])
def test_questions_get_answers(task):
    assert wants_answer(task)


@pytest.mark.parametrize("task", [
    "Create a Python CLI script todo.py that can add, list and remove todo items",
    "fix add so it sums",
    "Can you add retries to fetch_model()?",
    "Why does test_calc fail? Fix it.",
    "Explain and fix the bug in calc.py",
    "What is wrong with calc.py, then update it to sum",
    "add type hints to utils.py",
    "",
])
def test_edit_requests_stay_in_the_coding_loop(task):
    assert not wants_answer(task)


class ChatOnly:
    """A model with chat() only and no seed parameter, like most test fakes."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, temperature=0.2):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def make_ws(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return Workspace(tmp_path)


def test_question_is_answered_in_prose_without_edits(tmp_path):
    ws = make_ws(tmp_path)
    llm = ChatOnly(["`add` subtracts: it returns a - b."])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("What does add in calc.py do?")
    assert out.success and out.attempts == 0
    assert out.final_response == "`add` subtracts: it returns a - b."
    assert not out.streamed  # chat-only model: the UI must print the answer itself
    assert len(llm.calls) == 1  # no interpreter, planner or retries
    system, user = llm.calls[0]
    assert system.content == prompts.ANSWER_SYSTEM_PROMPT
    assert "### calc.py" in user.content  # grounded in the file the question names
    assert ws.read("calc.py") == "def add(a, b):\n    return a - b\n"


def test_streamed_answer_is_marked_so_it_is_not_printed_twice(tmp_path):
    class Streaming(ChatOnly):
        def stream(self, messages, temperature=0.2):
            self.calls.append(list(messages))
            yield "It "
            yield "subtracts."

    events = []
    out = CodingLoop(Streaming([]), make_ws(tmp_path), LoopConfig(use_ruff=False),
                     on_event=events.append).run("what does add do?")
    assert out.success and out.streamed and out.final_response == "It subtracts."
    assert [e.data["text"] for e in events if e.step.value == "token"] == ["It ", "subtracts."]


def test_forced_milestone_mode_does_not_divert_to_an_answer(tmp_path):
    class Always(ChatOnly):
        def chat(self, messages, temperature=0.2):
            self.calls.append(list(messages))
            return "not json, no blocks"

    llm = Always([])
    CodingLoop(llm, make_ws(tmp_path), LoopConfig(use_ruff=False, mode="milestones", max_attempts=1)
               ).run("what does add do?")
    assert llm.calls and all(c[0].content != prompts.ANSWER_SYSTEM_PROMPT for c in llm.calls)


# ------------------------------------------------------------ no-block replies
def block(path, search, replace):
    return f"{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n"


def test_prose_reply_to_an_edit_task_gets_format_feedback_not_duplicate(tmp_path):
    ws = make_ws(tmp_path)
    prose = "To fix it, change the minus to a plus. Please provide the current file contents."
    llm = ChatOnly([prose, block("calc.py", "    return a - b\n", "    return a + b\n")])
    out = CodingLoop(llm, ws, LoopConfig(use_ruff=False)).run("fix add so it sums")
    assert out.success and out.attempts == 2
    repair = llm.calls[1][1].content
    assert "no SEARCH/REPLACE blocks" in repair
    assert prompts.DUPLICATE_NOTE not in repair


# ---------------------------------------------------------- lenient edits
TODO_FILE = """import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd")
    print(parser.parse_args().cmd)
"""


def test_whole_file_written_into_search_creates_the_file(tmp_path):
    ws = Workspace(tmp_path)
    reply = block("todo.py", f"```python\n{TODO_FILE}```\n", f"```python\n{TODO_FILE}```\n")
    res = Patcher(ws).apply_text(reply)
    assert res.ok and res.created == ["todo.py"]
    assert ws.read("todo.py") == TODO_FILE  # fences stripped


def test_whole_file_for_a_mistyped_path_points_at_the_real_file(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "todo.py").write_text("x = 1\n", encoding="utf-8")
    res = Patcher(Workspace(tmp_path)).apply_text(block("todo.py", TODO_FILE, TODO_FILE))
    assert not res.ok and "Did you mean src/todo.py?" in res.error
    assert not (tmp_path / "todo.py").exists()


def test_indentation_and_trailing_spaces_are_tolerated(tmp_path):
    ws = Workspace(tmp_path)
    ws.write("m.py", "class A:\n    def f(self):\n        return 1\n\n    def g(self):\n        return 2\n")
    # The model quoted the method without its class indentation and with a trailing space.
    reply = block("m.py", "def f(self): \n    return 1\n", "def f(self):\n    return 10\n")
    res = Patcher(ws).apply_text(reply)
    assert res.ok, res.error
    assert ws.read("m.py") == "class A:\n    def f(self):\n        return 10\n\n    def g(self):\n        return 2\n"


def test_tolerant_match_still_refuses_ambiguous_text(tmp_path):
    ws = Workspace(tmp_path)
    ws.write("m.py", "def f():\n    return 1\n\ndef g():\n    return 1\n")
    res = Patcher(ws).apply_text(block("m.py", "  return 1\n", "  return 2\n"))
    assert not res.ok and "occurs 2 times" in res.error


def test_fuzzy_replace_keeps_crlf_and_deletes_cleanly():
    text = "a = 1\r\nb = 2\r\nc = 3\r\n"
    new, n = fuzzy_replace(text, "b = 2  \n", "")
    assert n == 1 and new == "a = 1\r\nc = 3\r\n"


# ------------------------------------------------------------------ seeds
def test_best_of_n_candidates_get_distinct_seeds(tmp_path):
    class Seeded:
        def __init__(self):
            self.seeds = []

        def chat(self, messages, temperature=0.2, seed=None):
            self.seeds.append(seed)
            return block("calc.py", "    return a - b\n", f"    return a + b  # {len(self.seeds)}\n")

    llm = Seeded()
    CodingLoop(llm, make_ws(tmp_path), LoopConfig(use_ruff=False, candidates=2, critic_gate=False,
                                                  mode="single", plan_with_model="never")).run("fix add")
    seeds = [s for s in llm.seeds if s is not None]
    assert len(seeds) >= 2 and len(set(seeds)) == len(seeds)


def test_single_candidate_keeps_the_fixed_seed(tmp_path):
    class Seeded:
        seeds: list = []

        def chat(self, messages, temperature=0.2, seed=None):
            self.seeds.append(seed)
            return block("calc.py", "    return a - b\n", "    return a + b\n")

    llm = Seeded()
    CodingLoop(llm, make_ws(tmp_path), LoopConfig(use_ruff=False, mode="single")).run("fix add")
    assert llm.seeds and all(s is None for s in llm.seeds)  # cache-friendly default seed


# ------------------------------------------- second live run (todo.py, same model)
def test_excerpt_in_search_with_full_file_in_replace_creates_it(tmp_path):
    ws = Workspace(tmp_path)
    excerpt = "import argparse\nimport json\n"
    res = Patcher(ws).apply_text(block("todo.py", excerpt, TODO_FILE))
    assert res.ok and res.created == ["todo.py"] and ws.read("todo.py") == TODO_FILE


@pytest.mark.parametrize("marker", ["(No content)\n", "(empty)\n", "<new file>\n", "None\n"])
def test_empty_markers_in_search_create_the_file(tmp_path, marker):
    ws = Workspace(tmp_path)
    res = Patcher(ws).apply_text(block("todo.py", marker, TODO_FILE))
    assert res.ok and ws.read("todo.py") == TODO_FILE


def test_empty_marker_is_literal_text_in_an_existing_file(tmp_path):
    ws = Workspace(tmp_path)
    ws.write("notes.py", "x = 1\n")
    res = Patcher(ws).apply_text(block("notes.py", "(No content)\n", "y = 2\n"))
    assert not res.ok  # never wipe an existing file because SEARCH said "(No content)"
    assert ws.read("notes.py") == "x = 1\n"


def test_critic_allows_the_word_todo_in_a_todo_app():
    from ogun.reasoning.critic import STUB
    assert not STUB.search("# Todo storage path")
    assert not STUB.search("TODO_FILE = 'todo.json'  # todo list file")
    for marker in ("# TODO: implement", "# todo: later", "# FIXME", "# hack - remove", "raise NotImplementedError",
                   "x = 1  # placeholder"):
        assert STUB.search(marker), marker

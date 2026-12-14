"""Live run of "Create a Python CLI script todo.py ... stored in a todo.json file": the
interpreter split one 60-line file into 5 milestones, and the researcher chose PyYAML
although the user asked for JSON. Milestone 1 failed and the whole run was rolled back."""

from __future__ import annotations

import json

import pytest

from ogun.reasoning.interpreter import GoalInterpreter, classify, code_files
from ogun.reasoning.researcher import TechnicalResearcher, requested_options
from ogun.reasoning.schema import Subsystem

TODO = ("Create a Python CLI script todo.py that can add, list and remove todo items stored in a "
        "todo.json file, with argparse subcommands.")


def test_one_named_source_file_is_a_single_step():
    assert code_files(TODO) == {"todo.py"}  # todo.json is data, not a module
    assert classify(TODO) == "single_step"


def test_big_requests_still_get_milestones():
    assert classify("Build me a program that can 3D Model, Rig, and Animate Characters for games") \
        == "multi_milestone"
    assert classify("Build me a program that can create shapes, scale them, and print a report") \
        == "multi_milestone"


class Scripted:
    def __init__(self, reply):
        self.reply = reply

    def chat(self, messages, temperature=0.2):
        return self.reply


def _spec(milestones):
    return json.dumps({"complexity": "multi_milestone", "goal_summary": "todo CLI", "deliverables": ["todo.py"],
                       "subsystems": [], "milestones": milestones})


def test_model_plan_that_only_touches_one_file_is_collapsed():
    ms = [{"id": i, "title": t, "goal": t, "deliverables": [t], "files_hint": files, "acceptance": [f"{t} works"]}
          for i, (t, files) in enumerate([("Parsing", ["todo.py"]), ("Storage", ["todo.py"]),
                                           ("Add", ["todo.py", "tests/test_todo.py"]), ("Remove", ["./todo.py"])], 1)]
    spec = GoalInterpreter(Scripted(_spec(ms))).interpret("build a todo tool")
    assert spec.complexity == "single_step" and len(spec.milestones) == 1
    m = spec.milestones[0]
    assert m.files_hint == ["todo.py", "tests/test_todo.py", "./todo.py"]
    assert [a for a in m.acceptance if a.endswith("works")] == ["Parsing works", "Storage works", "Add works",
                                                                 "Remove works"]


def test_model_plan_across_several_files_is_kept():
    ms = [{"id": 1, "title": "A", "goal": "a", "deliverables": ["a"], "files_hint": ["a.py"]},
          {"id": 2, "title": "B", "goal": "b", "deliverables": ["b"], "files_hint": ["b.py"]}]
    spec = GoalInterpreter(Scripted(_spec(ms))).interpret("build a and b")
    assert spec.complexity == "multi_milestone" and len(spec.milestones) == 2


def test_model_plan_without_file_hints_is_kept():
    ms = [{"id": 1, "title": "A", "goal": "a", "deliverables": ["a"]},
          {"id": 2, "title": "B", "goal": "b", "deliverables": ["b"], "files_hint": ["b.py"]}]
    spec = GoalInterpreter(Scripted(_spec(ms))).interpret("build a and b")
    assert spec.complexity == "multi_milestone"


# --------------------------------------------------------------- researcher
@pytest.mark.parametrize("request_text, expected", [
    (TODO, ["argparse", "json"]),
    ("save settings to config.yaml", ["PyYAML"]),
    ("use sqlite for storage", ["sqlite3"]),
    ("write a flask api", ["flask"]),
    ("sort a list", []),
])
def test_requested_options(request_text, expected):
    assert requested_options(request_text) == expected


def _researcher(installed):
    return TechnicalResearcher(package_lister=lambda: dict.fromkeys(installed, "1.0"), which=lambda _: None)


def test_storage_format_named_by_the_user_beats_installed_pyyaml():
    r = _researcher(["PyYAML"])
    choice = r.choose(Subsystem("todo_storage", "persist todo items in a json file"), requested_options(TODO))
    assert choice.choice == "json" and choice.kind == "requested"


def test_without_a_request_plain_config_uses_the_standard_library():
    choice = _researcher(["PyYAML"]).choose(Subsystem("settings", "load configuration"))
    assert choice.choice == "json"


def test_requested_package_that_is_missing_comes_with_an_install_hint():
    choice = _researcher([]).choose(Subsystem("api", "web server endpoints"), ["flask"])
    assert choice.choice == "flask" and choice.kind == "requested" and choice.install_hint == "pip install flask"


def test_research_brief_records_what_the_user_named():
    brief = _researcher(["PyYAML"]).research(request=TODO)
    assert any("argparse, json" in n for n in brief.notes)
    assert "(requested)" in brief.summary()


def test_tool_request_copied_from_the_instructions_is_ignored():
    from ogun.reasoning.toolsmith import ToolNeed
    copied = '<tool_request>{"name": "snake_case", "purpose": "Convert strings to snake_case format"}</tool_request>'
    real = '<tool_request>{"name": "csv_diff", "purpose": "Compare two CSV files"}</tool_request>'
    assert [n.name for n in ToolNeed.parse_all(copied + real)] == ["csv_diff"]

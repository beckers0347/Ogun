"""'Clean this up' must not change behaviour (version 14 sorted results, skipped records and returned [] for None)."""
import pytest

from ogun.coding import prompts
from ogun.coding.loop import _changed_cases


@pytest.mark.parametrize("task", [
    "clean this up", "can you clean up users.py", "tidy the report script", "refactor this",
    "make this more readable", "this code is messy", "simplify it", "cleanup please",
])
def test_cleanup_requests_are_recognised(task):
    assert prompts.is_cleanup_request(task)


@pytest.mark.parametrize("task", [
    "something is off with the dates", "it's slow, fix it", "clean this up, it crashes on empty files",
    "the numbers are wrong", "i need a password thing", "add a delete command",
])
def test_fault_reports_and_new_work_are_not_cleanups(task):
    assert not prompts.is_cleanup_request(task)


def test_cleanup_review_has_no_planned_changes():
    msg = prompts.second_look_message("clean this up", {"u.py": "x = 1\n"}, {"u.py": "x = 1\n"},
                                      planned="FIX: proc: sort the results")
    assert "This was a cleanup" in msg
    assert "Planned changes" not in msg
    fix = prompts.second_look_message("something is off", {"u.py": "x = 1\n"}, {"u.py": "x = 1\n"},
                                      planned="FIX: proc: sort the results")
    assert "Planned changes" in fix and "This was a cleanup" not in fix


def test_cleanup_prompts_forbid_behaviour_changes():
    for text in (prompts.CLEANUP_INSPECT_SYSTEM, prompts.SHORT_CLEANUP_NOTE):
        assert "None" in text and "sort" in text
    assert "FIX:" not in prompts.CLEANUP_INSPECT_SYSTEM


def test_every_changed_case_becomes_a_defect():
    observed = """CASE proc_active | before: ['Ann <a@x.com>'] | after: ['Ann <a@x.com>']
CASE proc_bad_type | before: None | after: []
CASE proc_order | before: ['b', 'a'] [0.02 s] | after: ['a', 'b']
CASE proc_missing_key | before: ERROR KeyError: 'active' | after: []
CASE speed | before: 20000 [0.40 s] | after: 20000 [0.10 s]"""
    found = _changed_cases(observed)
    assert [ln.split(":")[1].strip() for ln in found] == ["proc_bad_type", "proc_order", "proc_missing_key"]
    assert "should stay None" in found[0]

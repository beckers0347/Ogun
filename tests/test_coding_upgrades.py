"""Regression tests for Ogun Coding Bot audit & Opus-5.5-beating upgrades."""

from __future__ import annotations

import textwrap

from ogun.coding import prompts as cprompts
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.coding.repo_map import RepoMap, index_python, index_regex
from ogun.core.workspace import Workspace
from ogun.reasoning.critic import DiffCritic
from ogun.reasoning.evaluator import Candidate, CandidateEvaluator
from ogun.reasoning.interpreter import GoalInterpreter, classify, wants_answer
from ogun.reasoning.schema import extract_json


class _QueueLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list] = []

    def chat(self, messages, temperature=0.2, seed=None):
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else ""


def test_critic_allows_cross_file_extraction_and_blocks_negated_deletion():
    diff = textwrap.dedent("""\
        --- /dev/null
        +++ b/money.py
        @@ -0,0 +1,4 @@
        +def format_money(x: float) -> str:  # currency helper
        +    return f"${x:.2f}"
        +def render_input() -> str:
        +    return '<input placeholder="Amount">'
        --- a/orders.py
        +++ b/orders.py
        @@ -1,6 +1,3 @@
        -def format_money(x: float) -> str:
        -    return f"${x:.2f}"
        -def _old_priv(x: float) -> float:
        -    return x
        +from money import format_money
         def order_line(x: float) -> str:
             return format_money(x)
    """)
    critic = DiffCritic()
    # Cross-file move + private helper removal + trailing comment + UI placeholder must all pass!
    res = critic.review(diff, "Move helpers into money.py")
    assert res.approved, res.report()

    # Negated removal must NOT disable the deletion blocker for a truly deleted public function.
    del_diff = textwrap.dedent("""\
        --- a/orders.py
        +++ b/orders.py
        @@ -1,4 +1,2 @@
        -def public_api(x: int) -> int:
        -    return x + 1
         def other(x: int) -> int:
             return x
    """)
    res_neg = critic.review(del_diff, "Fix other() in orders.py. Do NOT delete existing functions.")
    assert not res_neg.approved
    assert any(i.kind == "deletion" for i in res_neg.blockers)


def test_evaluator_fixes_lint_failure_scoring_inversion():
    ev = CandidateEvaluator(2)
    lint_failed = Candidate(1, ["a.py"], syntax_ok=True, lint_ok=False, tests_ok=None, tests_total=None)
    partial_tests = Candidate(2, ["a.py"], syntax_ok=True, lint_ok=True, tests_passed=5, tests_total=10, tests_ok=False)
    assert ev.score(partial_tests).total > ev.score(lint_failed).total
    assert ev.select([lint_failed, partial_tests]).candidate.id == 2


def test_interpreter_routing_classification_and_split_chain():
    # Routing fixes
    assert not wants_answer("Debug why expired trials still get pro access")
    assert not wants_answer("Could we optimize the parser in utils.py?")
    assert wants_answer("What is the difference between delete and remove in Python?")

    # Detailed single-file spec stays single_step (no wasted 70s GoalInterpreter call)
    long_single_spec = "Create sheet.py implementing a spreadsheet " + " ".join(f"rule{i}" for i in range(140))
    assert classify(long_single_spec) == "single_step"
    # Focused 3-file extraction stays single_step
    assert classify("Extract helpers from orders.py into money.py and update invoices.py to import them.") == "single_step"

    # Split milestones chain part 2 -> part 1 and downstream depends on part 2 (not part 1)
    import json

    raw = json.dumps({
        "complexity": "multi_milestone",
        "goal_summary": "App",
        "milestones": [
            {"id": "M1", "title": "Core", "goal": "Core", "files_hint": ["a.py", "b.py", "c.py", "d.py"]},
            {"id": "M2", "title": "CLI", "goal": "CLI", "files_hint": ["cli.py"], "depends_on": 1},
        ],
    })
    spec = GoalInterpreter(_QueueLLM([raw]), num_ctx=4096).interpret("Build a multi-file app")
    assert len(spec.milestones) == 3
    assert spec.milestones[1].depends_on == [1]  # part 2 depends on part 1
    assert spec.milestones[2].depends_on == [2]  # CLI depends on last part of M1 (id=2)


def test_extract_json_ignores_earlier_braces_in_prose():
    reply = 'Think about {x} and {y} first.\nResult: {"ok": true, "items": [1, 2]}'
    assert extract_json(reply) == {"ok": True, "items": [1, 2]}


def test_existing_repo_tests_auto_discovered_and_early_exit_best_of_n(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "extra.py").write_text("HELPER = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    fix = "calc.py\n<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE\n"
    llm = _QueueLLM([fix, fix])
    # candidates=2, NO test_command given: should auto-discover tests/test_calc.py AND early-exit after candidate 1!
    loop = CodingLoop(llm, Workspace(tmp_path), LoopConfig(use_ruff=False, candidates=2, mode="single", stream=False))
    out = loop.run("Fix add in calc.py")
    assert out.success and out.attempts == 1
    # Only 1 candidate call was needed because candidate 1 passed real tests + critic!
    assert len(llm.calls) == 1
    # Built-in exploration tools were advertised because extra.py / test_calc.py were unread.
    assert "grep_code" in llm.calls[0][1].content


def test_adversarial_challenge_wired_into_stage_with_fallback(tmp_path):
    (tmp_path / "mathx.py").write_text("def div(a, b):\n    return a / b\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_mathx.py").write_text(
        "from mathx import div\ndef test_ok():\n    assert div(6, 2) == 3\n",
        encoding="utf-8",
    )
    first_patch = "mathx.py\n<<<<<<< SEARCH\n    return a / b\n=======\n    return a / b  # unchanged\n>>>>>>> REPLACE\n"
    adv_test = (
        "```python\n"
        "import pytest\n"
        "from mathx import div\n"
        "def test_div_zero():\n"
        "    with pytest.raises(ValueError):\n"
        "        div(1, 0)\n"
        "```\n"
    )
    second_patch = (
        "mathx.py\n<<<<<<< SEARCH\n    return a / b  # unchanged\n=======\n"
        "    if b == 0:\n        raise ValueError('zero')\n    return a / b\n>>>>>>> REPLACE\n"
    )
    adv_pass = (
        "```python\n"
        "import pytest\n"
        "from mathx import div\n"
        "def test_div_zero():\n"
        "    with pytest.raises(ValueError):\n"
        "        div(1, 0)\n"
        "```\n"
    )

    class _AdvLLM:
        def __init__(self):
            self.code_replies = [first_patch, second_patch]
            self.adv_replies = [adv_test, adv_pass]

        def chat(self, messages, temperature=0.2, seed=None):
            if messages[0].content == cprompts.ADVERSARIAL_TEST_SYSTEM:
                return self.adv_replies.pop(0)
            if messages[0].content == cprompts.TEST_JUDGE_SYSTEM:
                return "VERDICT: CODE_WRONG"
            return self.code_replies.pop(0)

    ws = Workspace(tmp_path)
    out = CodingLoop(_AdvLLM(), ws, LoopConfig(use_ruff=False, mode="single", stream=False, adversarial_check=True)).run(
        "Update div in mathx.py to raise ValueError on zero"
    )
    assert out.success and out.attempts == 2
    assert "ValueError" in ws.read("mathx.py")


def test_repo_map_multiline_sig_package_init_and_template_lines(tmp_path):
    py_src = "def compute(\n    alpha: int,\n    beta: int,\n) -> int:\n    return alpha + beta\n"
    idx = index_python("m.py", py_src)
    assert "beta: int" in idx.symbols[0].signature

    ts_src = "const s = `line1\nline2\nline3`;\nexport function targetFn(): number { return 1; }\n"
    ts_idx = index_regex("a.ts", ts_src, "typescript")
    assert any(s.name == "targetFn" and s.line == 4 for s in ts_idx.symbols)

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("def exported():\n    return 1\n", encoding="utf-8")
    (tmp_path / "main.py").write_text("import pkg\n\ndef run():\n    return pkg.exported()\n", encoding="utf-8")
    rm = RepoMap(Workspace(tmp_path))
    ego = rm.ego_subgraph(["main.py"], hops=1, max_files=4)
    assert "pkg/__init__.py" in ego


def test_parse_blocks_handles_fenced_new_files_and_flexible_markers(tmp_path):
    from ogun.core.edits import Patcher, parse_blocks

    # Fenced new-file reply without SEARCH/REPLACE markers still creates a new file cleanly
    fenced_reply = "### cron_eval.py\n```python\ndef parse_cron(x):\n    return {}\n```\n"
    blocks = parse_blocks(fenced_reply)
    assert len(blocks) == 1 and blocks[0].path == "cron_eval.py" and blocks[0].search == ""
    ws = Workspace(tmp_path)
    assert Patcher(ws).apply_text(fenced_reply).ok
    assert "def parse_cron" in ws.read("cron_eval.py")

    # Safety: fenced fallback MUST NOT silently overwrite an existing non-rewritable file
    assert not Patcher(ws).apply_text(fenced_reply).ok

    # Flexible marker lengths (6 < instead of 7) still parse and apply
    flex = "cron_eval.py\n<<<<<< SEARCH\n    return {}\n======\n    return {'ok': 1}\n>>>>>> REPLACE\n"
    assert Patcher(ws).apply_text(flex).ok
    assert "'ok': 1" in ws.read("cron_eval.py")

    # Comment-in-SEARCH for a brand-new file is accepted as whole-file creation
    comment_search = (
        "brand_new.py\n<<<<<<< SEARCH\n# brand_new.py\n=======\n"
        "def alpha(x):\n    y = x + 1\n    return y\n>>>>>>> REPLACE\n"
    )
    assert Patcher(ws).apply_text(comment_search).ok
    assert "def alpha(x):" in ws.read("brand_new.py")

    # Full multi-line module in REPLACE with non-empty sketch in SEARCH creates brand-new file
    sketch_body = "\n".join([
        "class Sheet:",
        "    def __init__(self):",
        "        self.cells = {}",
        "    def set_cell(self, ref, val):",
        "        self.cells[ref] = val",
        "    def get_value(self, ref):",
        "        return self.cells.get(ref)",
        "    def clear(self):",
        "        self.cells.clear()",
        "    def keys(self):",
        "        return list(self.cells)",
        "    def __len__(self):",
        "        return len(self.cells)",
    ])
    sketch_block = f"sheet.py\n<<<<<<< SEARCH\nclass Placeholder:\n    pass\n=======\n{sketch_body}\n>>>>>>> REPLACE\n"
    assert Patcher(ws).apply_text(sketch_block).ok
    assert "class Sheet:" in ws.read("sheet.py")


def test_public_api_stub_hides_bodies_and_thinking_loop_guard():
    import io
    import json

    from ogun.coding.loop import _public_api_stub
    from ogun.core.config import OgunConfig
    from ogun.core.hardware import build_profile
    from ogun.core.llm_client import LLMClient

    src = textwrap.dedent("""\
        class Engine:
            \"\"\"Spreadsheet engine.\"\"\"
            def set_cell(self, ref: str, val):
                secret_bug_limit = 366 * 24 * 60
                return secret_bug_limit
            def _private(self):
                return 1
        if __name__ == "__main__":
            print("cli")
    """)
    stub = _public_api_stub(src)
    assert "class Engine:" in stub
    assert "def set_cell(self, ref: str, val):" in stub
    assert "secret_bug_limit" not in stub
    assert "_private" not in stub
    assert "__main__" in stub

    # Runaway thinking loop detector breaks out early instead of hanging indefinitely.
    prof = build_profile(12, 64, 12)
    client = LLMClient(OgunConfig(), prof, model="qwen3.6:35b-a3b-coding")
    loop_chunk = "Wait let me reconsider the same step over and over again without making progress. " * 4
    lines = [json.dumps({"message": {"thinking": loop_chunk}, "done": False}).encode() + b"\n" for _ in range(25)]
    lines.append(json.dumps({"message": {"content": "should not reach"}, "done": True}).encode() + b"\n")
    out = "".join(client._read_stream(io.BytesIO(b"".join(lines)), include_thinking=False))
    assert out == ""


def test_64k_reasoning_context_and_extended_timeouts():
    from ogun.core import hardware
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import REASONING_MIN_CTX, REASONING_TIMEOUT_S, SERVER_ERROR_RETRIES

    assert REASONING_MIN_CTX == 65536
    assert 65536 in hardware.CTX_STEPS
    assert REASONING_TIMEOUT_S >= 14400.0
    assert OgunConfig().request_timeout_s >= 3600.0
    assert SERVER_ERROR_RETRIES >= 3




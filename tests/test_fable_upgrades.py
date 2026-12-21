"""Regression tests for Ogun's Fable-5.2-beating upgrades (Steps 1-4)."""

from __future__ import annotations

from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.coding.repo_map import RepoMap
from ogun.coding.training.train_and_export import TrainConfig, grpo_reward_batch, plan, verifiable_code_reward
from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMClient
from ogun.core.types import HardwareProfile, Message
from ogun.core.workspace import Workspace
from ogun.reasoning.critic import CRITIC_SCHEMA
from ogun.reasoning.evaluator import Candidate, CandidateEvaluator, cross_test_vote
from ogun.reasoning.interpreter import SPEC_SCHEMA
from ogun.reasoning.planner import PLAN_SCHEMA


class _NoopLLM:
    def chat(self, messages, temperature=0.2):
        return ""


def test_multilang_and_json_verify(tmp_path):
    (tmp_path / "bad.json").write_text('{"a": 1, }', encoding="utf-8")
    (tmp_path / "good.json").write_text('{"a": 1}', encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    assert not loop.verify(["bad.json"]).ok
    assert loop.verify(["good.json"]).ok


def test_structured_json_schema_payloads():
    prof = HardwareProfile(3, 8, 32.0, 12.0, "GPU", ("qwen3.5:9b",), 16384, 7)
    ol = LLMClient(OgunConfig(backend="ollama"), prof, model="qwen3.5:9b")
    _, p_ol = ol._payload([Message("user", "hi")], 0.1, False, json_schema=PLAN_SCHEMA)
    assert p_ol["format"] == PLAN_SCHEMA

    oa = LLMClient(OgunConfig(backend="openai"), prof, model="qwen3.5:9b")
    _, p_oa = oa._payload([Message("user", "hi")], 0.1, False, json_schema=SPEC_SCHEMA)
    assert p_oa["response_format"]["type"] == "json_schema"
    assert p_oa["response_format"]["json_schema"]["schema"] == SPEC_SCHEMA
    assert "issues" in CRITIC_SCHEMA["properties"]


def test_pagerank_dampens_hubs_and_tracks_focus(tmp_path):
    files = {
        "core/logger.py": "def log(m):\n    print(m)\n",
        "billing/tax.py": "from core.logger import log\ndef tax(x):\n    log(x)\n    return x * 0.1\n",
        "billing/cart.py": "from billing.tax import tax\ndef total(x):\n    return x + tax(x)\n",
        "ui/a.py": "from core.logger import log\ndef a():\n    log('a')\n",
        "ui/b.py": "from core.logger import log\ndef b():\n    log('b')\n",
        "ui/c.py": "from core.logger import log\ndef c():\n    log('c')\n",
    }
    for rel, body in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    rm = RepoMap(Workspace(tmp_path))
    ranked = [r.file for r in rm.rank("fix crash", focus_files=["billing/tax.py"])]
    assert ranked[0] == "billing/tax.py"
    assert "billing/cart.py" in ranked[:2]


def test_builtin_exploration_tools(tmp_path):
    (tmp_path / "app.py").write_text("def magic_val():\n    return 42\n", encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False))
    ok, out = loop.run_builtin_tool("grep_code", {"pattern": "magic_val"})
    assert ok and "app.py:1" in out
    ok2, out2 = loop.run_builtin_tool("read_lines", {"path": "app.py", "start": 1, "end": 5})
    assert ok2 and "return 42" in out2


def test_cross_test_majority_voting():
    c1 = Candidate(1, ["a.py"], True, True, 2, 3, False, "+a\n")
    c2 = Candidate(2, ["a.py"], True, True, 3, 3, True, "+b\n")
    c3 = Candidate(3, ["a.py"], True, True, 3, 3, True, "+c\n")
    matrix = {1: [True, False, False], 2: [True, True, True], 3: [True, True, True]}
    ranked = cross_test_vote([c1, c2, c3], matrix)
    assert ranked[0].candidate.id in (2, 3)
    assert ranked[0].total > ranked[-1].total
    best = CandidateEvaluator(3).select_by_voting([c1, c2, c3], matrix)
    assert best.candidate.id in (2, 3)


def test_grpo_verifiable_reward_and_plan():
    good = "calc.py\n<<<<<<< SEARCH\n=======\ndef add(a: int, b: int) -> int:\n    return a + b\n>>>>>>> REPLACE\n"
    bad = "calc.py\n<<<<<<< SEARCH\n=======\ndef add(a, b):\n    # TODO\n    pass\n>>>>>>> REPLACE\n"
    r_good = verifiable_code_reward(good)
    r_bad = verifiable_code_reward(bad)
    assert r_good > 0.7 and r_good > r_bad
    assert grpo_reward_batch([good, bad], task=["add", "add"]) == [r_good, r_bad]
    p = plan(TrainConfig())
    assert any("GRPO" in s for s in p["steps"])


def test_repograph_ego_subgraph_and_vague_gather(tmp_path):
    files = {
        "shared/log.py": "def info(m):\n    pass\n",
        "commerce/loyalty.py": "def net_credit_balance(c, r, t):\n    return c\n",
        "commerce/refunds.py": "from commerce.loyalty import net_credit_balance\ndef partial_refund(c, r, t):\n    return net_credit_balance(c, r, t)\n",
        "analytics/m1.py": "from shared.log import info\ndef a1(): info('1')\n",
        "analytics/m2.py": "from shared.log import info\ndef a2(): info('2')\n",
        "analytics/m3.py": "from shared.log import info\ndef a3(): info('3')\n",
        "analytics/m4.py": "from shared.log import info\ndef a4(): info('4')\n",
    }
    for rel, body in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    ws = Workspace(tmp_path)
    rm = RepoMap(ws)
    ego = rm.ego_subgraph(["commerce/refunds.py"], hops=2, max_files=4)
    assert "commerce/loyalty.py" in ego
    loop = CodingLoop(_NoopLLM(), ws, LoopConfig(stream=False))
    ctx, _ = loop.gather_context("loyalty credit balance broken on partial refund")
    assert "commerce/loyalty.py" in ctx


def test_auto_escalation_worker_to_architect(tmp_path):
    import sys

    (tmp_path / "m.py").write_text("def double(x):\n    return x\n", encoding="utf-8")
    (tmp_path / "test_m.py").write_text("from m import double\ndef test_d(): assert double(3) == 6\n", encoding="utf-8")
    calls = {"worker": 0, "arch": 0}

    class BadWorker:
        def chat(self, messages, temperature=0.2):
            calls["worker"] += 1
            return "m.py\n<<<<<<< SEARCH\n    return x\n=======\n    return x + 1\n>>>>>>> REPLACE\n"

    class GoodArch:
        def chat(self, messages, temperature=0.2):
            calls["arch"] += 1
            return "m.py\n<<<<<<< SEARCH\n    return x + 1\n=======\n    return x * 2\n>>>>>>> REPLACE\n"

    cfg = LoopConfig(stream=False, mode="single", max_attempts=3,
                     test_command=f'"{sys.executable}" -m pytest -q test_m.py')
    out = CodingLoop(GoodArch(), Workspace(tmp_path), cfg, worker_llm=BadWorker()).run("fix double in m.py")
    assert out.success and calls["worker"] == 1 and calls["arch"] == 1


def test_multimodal_payload_and_ide_ast_tools_and_contracts(tmp_path):
    from ogun.coding.training.train_and_export import build_grpo_dataset
    from ogun.reasoning.interpreter import GoalInterpreter, draft_contract

    # Multimodal Message payload
    m = Message("user", "Inspect UI", images=("AAAA",))
    prof = HardwareProfile(3, 8, 32.0, 12.0, "GPU", ("llava:latest",), 16384, 7)
    _, p_ol = LLMClient(OgunConfig(backend="ollama"), prof, model="llava:latest")._payload([m], 0.1, False)
    assert p_ol["messages"][0]["images"] == ["AAAA"]

    # Built-in ast_search & inspect_diagnostics
    (tmp_path / "svc.py").write_text("async def fetch_items() -> int:\n    return 'bad'\n", encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False))
    ok_ast, out_ast = loop.run_builtin_tool("ast_search", {"kind": "async_function", "name": "fetch"})
    assert ok_ast and "fetch_items" in out_ast
    ok_diag, _ = loop.run_builtin_tool("inspect_diagnostics", {"path": "svc.py"})
    assert ok_diag

    # Architectural Contract
    spec = GoalInterpreter().interpret("Build a modular queue service with storage and CLI")
    contract = draft_contract(spec).render()
    assert "Invariants:" in contract

    # GRPO dataset builder
    (tmp_path / "dpo_pairs.jsonl").write_text('{"prompt": "fix bug in app.py"}\n', encoding="utf-8")
    grpo_file = build_grpo_dataset(tmp_path)
    assert grpo_file.exists() and "fix bug in app.py" in grpo_file.read_text(encoding="utf-8")



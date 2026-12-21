"""Comprehensive CPU-only tests for Ogun Chat (strictly isolated from ogun.coding)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from ogun.chat import (
    CHAT_TIER_MODELS,
    ChatConfig,
    ChatEngine,
    ChatEvent,
    ChatSession,
    ChatStep,
    ChatToolbox,
    SessionStore,
    build_chat_profile,
    classify_effort,
    safe_calculate,
    score_response,
    split_thinking,
)
from ogun.chat.memory import ChatTurn, fit_history_to_budget
from ogun.chat.quality import critique_and_revise, select_best_candidate
from ogun.chat.repl import ChatPrinter, handle_slash_command
from ogun.chat.tools import ToolCall, parse_tool_calls
from ogun.core import boundary_check
from ogun.core.types import HardwareProfile
from ogun.ui.chat_controller import ChatController, ChatSendRequest

OGUN_PKG = Path(__file__).resolve().parents[1] / "ogun"


def test_chat_imports_only_core_and_never_coding_or_reasoning():
    """Enforce the user's strict isolation rule: ogun/chat uses ONLY ogun.core (nothing from coding)."""
    chat_root = OGUN_PKG / "chat"
    assert boundary_check.check(OGUN_PKG) == []
    for py_file in sorted(chat_root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        for lineno, mod in boundary_check.imported_modules(OGUN_PKG, py_file):
            assert not mod.startswith("ogun.coding"), f"{py_file}:{lineno} imports {mod}"
            assert not mod.startswith("ogun.reasoning"), f"{py_file}:{lineno} imports {mod}"


def test_chat_model_tiering_uses_general_models_not_coder():
    for tier, cands in CHAT_TIER_MODELS.items():
        assert cands[0].startswith("ogun-chat"), f"tier {tier} should prioritize ogun-chat"
        assert not any("coder" in c for c in cands), f"tier {tier} must not default to coder models"
    base = HardwareProfile(3, 8, 32.0, 12.0, "RTX 5070", ("qwen2.5-coder:14b",), 16384, 7)
    chat_prof = build_chat_profile(base)
    assert chat_prof.tier == 3 and chat_prof.model_candidates == CHAT_TIER_MODELS[3]


def test_effort_routing_and_thinking_splitter():
    assert classify_effort("hi!") == "quick"
    assert classify_effort("What is 2 + 2?") == "quick"
    assert classify_effort("Compare and analyze the trade-offs of three macroeconomic theories step by step.") == "deep"
    assert classify_effort("hi!", requested="deep") == "deep"

    th, ans = split_thinking("<think>step 1\nstep 2</think>\n\nFinal crisp answer.")
    assert th == "step 1\nstep 2" and ans == "Final crisp answer."
    th2, ans2 = split_thinking("Prefix <think>cut off thought")
    assert th2 == "cut off thought" and ans2 == "Prefix"


def test_quality_scorer_rewards_frontier_prose_and_penalizes_slop():
    good = (
        "Federalism divides sovereignty between national and regional governments so local "
        "policy can adapt without fracturing shared defense or currency.\n\n"
        "- Advantage: policy experimentation across states.\n"
        "- Trade-off: uneven rights and regulatory friction."
    )
    slop = "Sure! Great question! As an AI language model, let's delve into the tapestry of federalism"
    s_good = score_response("Explain federalism and its trade-offs", good, effort="deep")
    s_slop = score_response("Explain federalism and its trade-offs", slop, effort="deep")
    assert s_good.total > s_slop.total + 0.25
    assert "filler or sycophantic opener" in s_slop.issues

    best, _ = select_best_candidate("Explain federalism", [slop, good], effort="deep")
    assert best == good

    # Numeric answer ending with a digit must not be flagged as abrupt truncation.
    s_num = score_response("Compute 100 + 23", "**Final result:** 123", effort="standard")
    assert "possible abrupt truncation" not in s_num.issues


def test_deterministic_constraint_auditor():
    from ogun.chat.quality import audit_constraints

    issues = audit_constraints(
        "Write a 3-sentence story. Do NOT use the word 'time'.",
        "One sentence about time. Two sentences total.",
    )
    assert any("banned word 'time'" in i for i in issues)
    assert any("Sentence count mismatch" in i for i in issues)
    assert audit_constraints(
        "Write a 2-sentence story. Do NOT use the word 'time'.",
        "Rain hammered the brass dial. The keeper locked the tower door.",
    ) == []


def test_safe_calculator_and_tools(tmp_path):
    assert safe_calculate("sqrt(144) + 2**10") == "1036"
    assert safe_calculate("mean([10, 20, 30])") == "20"
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")

    doc = tmp_path / "notes.txt"
    doc.write_text("Quarterly revenue grew 18%.", encoding="utf-8")
    tb = ChatToolbox()
    ok1, out1 = tb.execute(ToolCall("calculator", {"expression": "19 * 23"}))
    assert ok1 and out1 == "437"
    ok2, out2 = tb.execute(ToolCall("datetime_now", {}))
    assert ok2 and "utc_iso" in out2
    ok3, out3 = tb.execute(ToolCall("read_document", {"path": str(doc)}))
    assert ok3 and "18%" in out3

    calls = parse_tool_calls('Let me check. <tool_call>{"name": "calculator", "arguments": {"expression": "6*7"}}</tool_call>')
    assert len(calls) == 1 and calls[0].name == "calculator" and calls[0].arguments == {"expression": "6*7"}


def test_memory_sessions_and_budget(tmp_path):
    store = SessionStore(tmp_path)
    sess = ChatSession(style="deep")
    sess.add_turn("user", "Help me plan a trip to Kyoto.")
    sess.add_turn("assistant", "Here is a 5-day Kyoto itinerary.", thinking="Consider seasons and transit.")
    store.save(sess)

    loaded = store.load(sess.session_id)
    assert loaded is not None and loaded.title.startswith("Help me plan a trip")
    assert len(loaded.turns) == 2 and loaded.turns[1].thinking == "Consider seasons and transit."
    assert "## User" in loaded.to_markdown() and "## Ogun" in loaded.to_markdown()
    assert len(store.list_sessions()) == 1

    store.add_memory("User prefers concise bullet points.")
    assert store.list_memories() == ["User prefers concise bullet points."]
    assert store.remove_memory(0) and store.list_memories() == []

    turns = [ChatTurn("user" if i % 2 == 0 else "assistant", "word " * 80) for i in range(12)]
    evicted, kept = fit_history_to_budget(turns, budget_tokens=300, keep_recent=2)
    assert evicted and kept and len(evicted) + len(kept) == 12


class _FakeChatLLM:
    def __init__(self, replies: list[str], stream_chunks: list[str] | None = None):
        self.replies = list(replies)
        self.stream_chunks = stream_chunks
        self.calls: list[list] = []

    def chat(self, messages, temperature=0.7, seed=None):
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else "Done."

    def stream(self, messages, temperature=0.7, seed=None):
        self.calls.append(list(messages))
        if self.stream_chunks is not None:
            yield from self.stream_chunks
            return
        reply = self.replies.pop(0) if self.replies else "Done."
        for i in range(0, len(reply), 7):
            yield reply[i : i + 7]


def test_engine_streaming_think_split_and_tools(tmp_path):
    events: list[ChatEvent] = []
    llm = _FakeChatLLM(
        replies=[
            '<tool_call>{"name": "calculator", "arguments": {"expression": "123 * 456"}}</tool_call>',
            "<think>Multiply confirmed as 56088.</think>123 × 456 = 56,088.",
        ]
    )
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(effort="standard", stream=True),
        store=SessionStore(tmp_path),
        on_event=events.append,
    )
    out = eng.send("What is 123 * 456?")
    assert not out.cancelled
    assert out.tool_calls == ["calculator"]
    assert "56,088" in out.reply
    assert "56088" in out.thinking
    assert any(e.step is ChatStep.TOOL_CALL for e in events)
    assert any(e.step is ChatStep.THINKING for e in events)
    assert any(e.step is ChatStep.TOKEN for e in events)


def test_engine_deep_mode_critique_revise_and_dpo_feedback(tmp_path):
    llm = _FakeChatLLM(
        replies=[
            "Sure! Great question! Draft answer without much depth.",
            "1. Remove filler opener.\n2. Provide concrete trade-offs.",
            "Distributed consensus trades latency for fault tolerance.\n\n- Raft favors clarity.\n- Paxos favors generality.",
        ]
    )
    store = SessionStore(tmp_path)
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(effort="deep", deep_candidates=1, enable_critique=True, stream=False),
        store=store,
    )
    out = eng.send("Compare Raft and Paxos trade-offs in depth.")
    assert out.effort_used == "deep" and out.revised is True
    assert "Raft favors clarity" in out.reply
    # Feedback can now record the revised vs initial draft pair!
    assert eng.record_feedback(prefer_latest=True) is True
    assert store.feedback_file.exists()
    assert "Raft favors clarity" in store.feedback_file.read_text(encoding="utf-8")


def test_critique_approved_skips_revision():
    llm = _FakeChatLLM(replies=["APPROVED"])
    final, revised, notes = critique_and_revise(llm, "Explain entropy.", "Entropy measures microstate multiplicity.")
    assert not revised and notes == "APPROVED" and "microstate" in final


def test_engine_rolling_summarization(tmp_path):
    llm = _FakeChatLLM(replies=["User likes hiking and asked about Alps trails.", "Try the Tour du Mont Blanc."])
    sess = ChatSession()
    for i in range(8):
        sess.add_turn("user" if i % 2 == 0 else "assistant", "Long detailed history turn " * 40)
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(num_ctx=1400, response_reserve_tokens=400, effort="quick", stream=False),
        session=sess,
        store=SessionStore(tmp_path),
    )
    out = eng.send("Recommend a hike.")
    assert "Mont Blanc" in out.reply
    assert "Alps" in eng.session.summary


def test_repl_slash_commands(tmp_path):
    llm = _FakeChatLLM(replies=["First reply.", "Second reply."])
    eng = ChatEngine(llm=llm, config=ChatConfig(effort="quick", stream=False), store=SessionStore(tmp_path))
    printer = ChatPrinter()
    assert handle_slash_command("/style creative", eng, printer)[0] and eng.session.style == "creative"
    assert handle_slash_command("/effort deep", eng, printer)[0] and eng.cfg.effort == "deep"
    assert handle_slash_command("/effort quick", eng, printer)[0] and eng.cfg.effort == "quick"
    assert handle_slash_command("/remember I live in Seattle", eng, printer)[0]
    assert "Seattle" in handle_slash_command("/memory", eng, printer)[1]
    eng.send("Hello")
    exp = tmp_path / "chat.md"
    ok, msg = handle_slash_command(f"/export {exp}", eng, printer)
    assert ok and exp.exists() and "First reply." in exp.read_text(encoding="utf-8")
    assert handle_slash_command("/think", eng, printer)[0] and printer.show_thinking is True


def test_chat_controller_headless(tmp_path):
    def factory(req, sink, cancel, store):
        return ChatEngine(
            llm=_FakeChatLLM(replies=["Headless chat reply."]),
            config=ChatConfig(style=req.style, effort="quick", stream=True),
            store=store,
            on_event=sink,
            cancel=cancel,
        )

    ctl = ChatController(storage_dir=tmp_path, engine_factory=factory)
    assert ctl.send(ChatSendRequest("Hello Ogun Chat"))
    deadline = time.time() + 5.0
    msgs = []
    while time.time() < deadline:
        msgs.extend(ctl.drain())
        if any(m.kind == "done" for m in msgs):
            break
        time.sleep(0.02)
    assert any(m.kind == "done" and m.payload.reply == "Headless chat reply." for m in msgs)
    ctl.shutdown()


def test_cli_mode_chat_train_dry_run(capsys):
    from ogun import cli

    rc = cli.main(["--mode", "chat", "--train-dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ogun-chat" in out and "GRPO" in out


def test_verify_logic_solves_three_box_puzzle_and_blocks_unsafe_ast():
    import json

    from ogun.chat import safe_verify_logic

    # Solve Case A: drew an Apple from 'Apples & Oranges' box, all labels wrong
    res = json.loads(
        safe_verify_logic({
            "mode": "solve",
            "variables": {
                "box_apples": ["Apples", "Oranges", "Both"],
                "box_oranges": ["Apples", "Oranges", "Both"],
                "box_both": ["Apples", "Oranges", "Both"],
            },
            "all_different": True,
            "constraints": [
                "box_apples != 'Apples'",
                "box_oranges != 'Oranges'",
                "box_both != 'Both'",
                "box_both == 'Apples'",
            ],
        })
    )
    assert res["solution_count"] == 1
    assert res["solutions"][0] == {
        "box_apples": "Oranges",
        "box_oranges": "Both",
        "box_both": "Apples",
    }

    # Check mode catches the exact swapped-box error
    chk = json.loads(
        safe_verify_logic({
            "mode": "check",
            "assignments": {"box_apples": "Both", "box_oranges": "Oranges", "box_both": "Apples"},
            "constraints": ["box_apples != 'Apples'", "box_oranges != 'Oranges'", "box_both != 'Both'"],
        })
    )
    assert chk["all_satisfied"] is False

    # Rejects unsafe AST
    with pytest.raises(ValueError):
        safe_verify_logic({"mode": "check", "assignments": {"a": 1}, "constraints": ["__import__('os')"]})


def test_independent_cross_model_critic_runs_separate_from_drafter(tmp_path):
    drafter = _FakeChatLLM(replies=["Draft with swapped box.", "Fixed airtight proof."])
    critic = _FakeChatLLM(replies=["1. Case A assigns Oranges to box labeled Oranges, violating all-wrong rule."])
    eng = ChatEngine(
        llm=drafter,
        critic_llm=critic,
        config=ChatConfig(effort="deep", enable_critique=True, stream=False),
        store=SessionStore(tmp_path),
    )
    out = eng.send("Solve the 3-box puzzle with 100% certainty.")
    assert out.revised is True
    assert out.reply == "Fixed airtight proof."
    assert len(critic.calls) == 1 and len(drafter.calls) == 2


def test_presence_penalty_override_and_native_ollama_thinking_stream():
    import io
    import json

    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import REASONING_SAMPLING, LLMClient

    cfg = OgunConfig()
    opts = cfg.ollama_options(8192, 6, 0.7)
    assert opts["presence_penalty"] == 0.0
    assert REASONING_SAMPLING["presence_penalty"] == 0.0

    prof = HardwareProfile(3, 8, 32.0, 12.0, "GPU", ("qwen3.5:9b",), 8192, 7)
    client = LLMClient(cfg, prof, model="qwen3.5:9b")
    stream_lines = [
        json.dumps({"message": {"thinking": "Check cylinder head components only."}, "done": False}).encode() + b"\n",
        json.dumps({"message": {"content": "Inspect valves and guides."}, "done": False}).encode() + b"\n",
        json.dumps({"message": {"content": ""}, "done": True}).encode() + b"\n",
    ]

    # Default keeps coding/JSON callers clean (no <think> tags injected).
    raw_default = "".join(client._read_stream(io.BytesIO(b"".join(stream_lines)), include_thinking=False))
    assert raw_default == "Inspect valves and guides."

    # Chat opt-in surfaces native thinking wrapped in <think>...</think>.
    raw_with_think = "".join(client._read_stream(io.BytesIO(b"".join(stream_lines)), include_thinking=True))
    th, ans = split_thinking(raw_with_think)
    assert "cylinder head components" in th
    assert ans == "Inspect valves and guides."


def test_procedural_questions_not_downgraded_to_quick_and_tool_xml_not_streamed(tmp_path):
    from ogun.chat.prompts import CRITIQUE_PROMPT, SYSTEM_PROMPT

    assert classify_effort("How do I rebuild a car head?") == "standard"
    assert classify_effort("How to replace valve seals?") == "standard"
    assert classify_effort("What is 2 + 2?") == "quick"

    assert "subsystem" in SYSTEM_PROMPT.lower()
    assert "subsystem" in CRITIQUE_PROMPT.lower()
    assert "technical procedures" in ChatToolbox().prompt_block().lower()

    events: list[ChatEvent] = []
    llm = _FakeChatLLM(
        replies=[
            '<ogun_tool>{"name": "calculator", "arguments": {"expression": "10 + 5"}}</ogun_tool>',
            "The result is 15.",
        ]
    )
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(effort="standard", stream=True),
        store=SessionStore(tmp_path),
        on_event=events.append,
    )
    out = eng.send("Compute 10 + 5")
    assert out.tool_calls == ["calculator"]
    assert out.reply == "The result is 15."
    streamed_text = "".join(e.data.get("text", "") for e in events if e.step is ChatStep.TOKEN)
    assert "<ogun_tool>" not in streamed_text
    assert "</ogun_tool>" not in streamed_text
    assert "The result is 15." in streamed_text



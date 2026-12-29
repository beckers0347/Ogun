"""Regression tests for Ogun Chat benchmark & calibration upgrades."""

from __future__ import annotations

from ogun.chat.engine import ChatConfig, ChatEngine
from ogun.chat.memory import SessionStore
from ogun.chat.models import CHAT_SPLIT_12GB_CTX
from ogun.chat.prompts import FACT_ABSTAIN_REPLY
from ogun.chat.quality import (
    audit_constraints,
    factual_answers_agree,
    has_strict_format_constraints,
    is_closed_book_fact_query,
    strip_tool_markup,
    verify_factual_certainty,
)
from ogun.core.llm_client import _thinking_is_looping


def test_strip_tool_markup_removes_complete_and_truncated_tags():
    raw = '<ogun_tool>{"name": "web_search", "arguments": {"query": "test"}}\n</ogun_to'
    assert strip_tool_markup(raw) == ""
    mixed = 'Answer here. <ogun_tool>{"name": "calculator", "arguments": {}}</ogun_tool> Done.'
    assert strip_tool_markup(mixed) == "Answer here.  Done."


def test_thinking_loop_detector_catches_repeated_blocks_and_lines():
    repeated_lines = "\n".join(["Let me recheck whether the date is 1998 or 1999 again."] * 12)
    assert _thinking_is_looping(repeated_lines) is True
    normal = "\n".join(f"Distinct reasoning step number {i} with unique content and math {i * 7}." for i in range(15))
    assert _thinking_is_looping(normal) is False


def test_expanded_constraint_auditor_catches_ifeval_failures():
    # Letter frequency + all caps (real baseline IFEval ID=1389)
    p1 = "Write a letter. Your entire response should be in English, and in all capital letters. The letter o should appear at least 40 times."
    assert has_strict_format_constraints(p1)
    issues1 = audit_constraints(p1, "DEAR FRIEND, HOPE YOU ARE GOOD.")
    assert any("Letter frequency" in i for i in issues1)
    issues1_case = audit_constraints(p1, "Dear friend, " + "o" * 45)
    assert any("ALL CAPITAL LETTERS" in i for i in issues1_case)
    assert audit_constraints(p1, "GOOD MORNING OLD FRIEND! " + "SO GOOD TO KNOW YOU TOO! " * 6) == []

    # Keyword frequency (real baseline IFEval ID=1498)
    p2 = "Write a song. The word associations should appear at least 4 times in the song."
    issues2 = audit_constraints(p2, "My brother likes tomatoes a lot.")
    assert any("Keyword frequency" in i and "associations" in i for i in issues2)
    assert audit_constraints(p2, "associations one, associations two, associations three, associations four.") == []

    # No commas, JSON, bullets, Python syntax
    assert any("Comma" in i for i in audit_constraints("Refrain from using any commas.", "Hello, world."))
    assert audit_constraints("Refrain from using any commas.", "Hello world.") == []
    assert any("JSON" in i for i in audit_constraints("Your entire output should be wrapped in JSON format.", "Here is json: {bad}"))
    assert audit_constraints("Your entire output should be wrapped in JSON format.", '{"ok": true}') == []
    assert any("Bullet" in i for i in audit_constraints("Give exactly 3 bullet points.", "* A\n* B"))
    assert audit_constraints("Give exactly 3 bullet points.", "* A\n* B\n* C") == []
    assert any("Python syntax" in i for i in audit_constraints("Write python", "```python\ndef f(:\n    pass\n```"))
    assert audit_constraints("Write python", "```python\ndef f(x):\n    return x + 1\n```") == []


def test_factual_consistency_gate_abstains_on_contradiction_and_keeps_agreement():
    assert is_closed_book_fact_query("On what date did the SEC issue the Proposing Release for IFRS?")
    assert is_closed_book_fact_query(
        "You are answering questions about law.\nAnswer with JUST the answer.\nIf you do not know the answer, say so.\n\nWhich Justice wrote it?"
    )
    assert not is_closed_book_fact_query("Answer the following multiple choice question.\n\nA) Foo\nB) Bar")
    assert not is_closed_book_fact_query("Complete this Python function.\n```python\ndef foo():\n```")
    assert not is_closed_book_fact_query("Compare and analyze trade-offs of Raft and Paxos.")

    assert factual_answers_agree("Motonori Matuyama was born on October 25, 1884.", "October 25, 1884")
    assert not factual_answers_agree("Motonori Matuyama was born on October 25, 1889.", "October 25, 1884")
    assert not factual_answers_agree("Justice Thomas", "Justice Scalia")
    assert not factual_answers_agree("Justice Thomas", "UNSURE")


class _ReasoningFakeLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.think: bool | None = True
        self.max_think_chars = 9000

    def reasons(self) -> bool:
        return True

    def chat(self, messages, temperature=0.7, seed=None, include_thinking=False):
        return self.replies.pop(0) if self.replies else ""

    def stream(self, messages, temperature=0.7, seed=None, include_thinking=False):
        yield self.replies.pop(0) if self.replies else ""


def test_engine_abstains_when_closed_book_probe_contradicts_draft(tmp_path):
    llm = _ReasoningFakeLLM([
        "Motonori Matuyama was born on October 25, 1889.",
        "October 25, 1884",
    ])
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(effort="standard", stream=False, enable_tools=False),
        store=SessionStore(tmp_path),
    )
    out = eng.send("On what date was Motonori Matuyama born?")
    assert out.reply == FACT_ABSTAIN_REPLY
    assert out.revised is True


def test_engine_keeps_answer_when_closed_book_probe_agrees(tmp_path):
    llm = _ReasoningFakeLLM([
        "Professor Julia Rucklidge earned her B.Sc. in 1992.",
        "1992",
        "1992",
    ])
    eng = ChatEngine(
        llm=llm,
        config=ChatConfig(effort="standard", stream=False, enable_tools=False),
        store=SessionStore(tmp_path),
    )
    out = eng.send("In what year did Professor Julia Rucklidge earn her Bachelor of Science?")
    assert "1992" in out.reply
    assert out.reply != FACT_ABSTAIN_REPLY


def test_verify_factual_certainty_direct():
    llm_same = _ReasoningFakeLLM(["126", "126"])
    rep, abstained = verify_factual_certainty(llm_same, "How many EPA priority pollutants?", "126")
    assert rep == "126" and not abstained

    llm_diff = _ReasoningFakeLLM(["UNSURE"])
    rep2, abstained2 = verify_factual_certainty(llm_diff, "How many EPA priority pollutants?", "142")
    assert rep2 == FACT_ABSTAIN_REPLY and abstained2

    llm_second_disagree = _ReasoningFakeLLM(["126", "130"])
    rep3, abstained3 = verify_factual_certainty(llm_second_disagree, "How many EPA priority pollutants?", "126")
    assert rep3 == FACT_ABSTAIN_REPLY and abstained3


def test_needs_arithmetic_ignores_historical_dates():
    from ogun.chat.quality import is_structured_single_answer, needs_arithmetic

    assert not needs_arithmetic("How many people died in the Weesp train disaster of September 13, 1918?")
    assert needs_arithmetic("If I put away 200 a month how much will I have in 5 years?")
    assert is_structured_single_answer("Choose one.\n\nA) Foo\nB) Bar")
    assert not is_structured_single_answer("Compare Raft and Paxos in depth.")


def test_split_12gb_ctx_constant():
    assert CHAT_SPLIT_12GB_CTX == 16384


def test_prompt_test_routing_and_outside_code_word_count():
    from ogun.chat.quality import classify_effort, is_structured_single_answer

    # High-stakes trade-offs & production incidents route to deep; everyday fan noise stays standard.
    assert classify_effort("my laptop fan won't stop screaming") == "standard"
    assert classify_effort(
        "our python api gets super slow every afternoon around 2pm and then randomly 502s until we restart it"
    ) == "deep"
    assert classify_effort(
        "been offered a founding engineer role at a 4-person seed startup for 1.2% equity and 35k less cash, should i jump?"
    ) == "deep"

    # Open-ended systems design code prompt is NOT skipped as a simple completion stub.
    assert not is_structured_single_answer("Design a thread-safe TTL LRU cache in Python with O(1) get/put.")
    assert is_structured_single_answer("Complete this Python function.\n\n```python\ndef foo(x):\n```")

    # Word count with "outside code" measures prose outside code fences only.
    prompt = "Write code and keep the explanation outside code under 10 words."
    reply = "Short summary here.\n```python\n" + "\n".join(f"x_{i} = {i}" for i in range(40)) + "\n```"
    assert audit_constraints(prompt, reply) == []


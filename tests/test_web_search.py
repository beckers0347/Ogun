"""Tests for web search grounding in Ogun Coding Bot and Ogun Chat."""

from __future__ import annotations

from ogun.chat import tools as chat_tools
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.web_search import WebResult, format_results
from ogun.core.workspace import Workspace


class _FakeLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list] = []

    def chat(self, messages, temperature=0.2):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def test_format_results_respects_budget():
    results = [
        WebResult("Qwen3-Omni", "https://github.com/QwenLM/Qwen3-Omni", "Natively end-to-end omni-modal LLM."),
        WebResult("MiniCPM-o 2.6", "https://github.com/OpenBMB/MiniCPM-o", "Compact 8B omni-modal model."),
    ]
    text = format_results(results, max_chars=2000)
    assert "1. **Qwen3-Omni**" in text
    assert "2. **MiniCPM-o 2.6**" in text
    assert "https://github.com/QwenLM/Qwen3-Omni" in text

    tight = format_results(results, max_chars=120)
    assert "Qwen3-Omni" in tight
    assert len(tight) <= 120


def test_coding_bot_general_question_uses_web_search_not_unrelated_repo_files(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    queries: list[str] = []

    def fake_search(query: str) -> list[WebResult]:
        queries.append(query)
        return [
            WebResult(
                "Qwen3-Omni",
                "https://github.com/QwenLM/Qwen3-Omni",
                "Open-source omni-modal model for text, audio, image, and video.",
            )
        ]

    llm = _FakeLLM(["Qwen3-Omni is an open-source omni-modal model."])
    events = []
    loop = CodingLoop(
        llm,
        ws,
        LoopConfig(use_ruff=False, web_search=True),
        on_event=events.append,
        web_search_fn=fake_search,
    )
    out = loop.run("Are there any open source LLMs that can watch video and hear audio?")
    assert out.success and out.attempts == 0
    assert queries == ["Are there any open source LLMs that can watch video and hear audio?"]
    assert "web_search" in loop.report.tools_called
    assert any(ev.step.value == "tool" and ev.data.get("name") == "web_search" for ev in events)
    user_prompt = llm.calls[0][1].content
    assert "## Web search results" in user_prompt
    assert "Qwen3-Omni" in user_prompt
    assert "### calc.py" not in user_prompt


def test_coding_bot_repo_question_skips_web_search(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    called = []

    def fake_search(query: str) -> list[WebResult]:
        called.append(query)
        return []

    llm = _FakeLLM(["add returns a - b."])
    loop = CodingLoop(llm, ws, LoopConfig(use_ruff=False, web_search=True), web_search_fn=fake_search)
    out = loop.run("What does add in calc.py do?")
    assert out.success
    assert called == []
    assert "### calc.py" in llm.calls[0][1].content


def test_coding_bot_followup_keeps_history_and_enriches_search(tmp_path):
    (tmp_path / "context.py").write_text("class ContextBudget:\n    pass\n", encoding="utf-8")
    ws = Workspace(tmp_path)
    queries: list[str] = []

    def fake_search(query: str) -> list[WebResult]:
        queries.append(query)
        return [WebResult("Qwen3-Omni", "https://github.com/QwenLM/Qwen3-Omni", "30B-A3B MoE omni-modal model.")]

    history = [
        (
            "Are there any open source LLMs that can watch video and hear audio?",
            "Yes, several open-source omni-modal models exist.",
        )
    ]
    llm = _FakeLLM(["The main ones are Qwen3-Omni and MiniCPM-o 2.6."])
    loop = CodingLoop(
        llm,
        ws,
        LoopConfig(use_ruff=False, web_search=True),
        web_search_fn=fake_search,
        answer_history=history,
    )
    out = loop.run("What are they?")
    assert out.success
    assert queries and "watch video and hear audio" in queries[0]
    user_prompt = llm.calls[0][1].content
    assert "## Recent conversation" in user_prompt
    assert "### context.py" not in user_prompt


def test_chat_toolbox_web_search(monkeypatch):
    monkeypatch.setattr(
        chat_tools,
        "search_web",
        lambda q, max_results=5: [WebResult("Qwen3-Omni", "https://github.com/QwenLM/Qwen3-Omni", f"Match for {q}")],
    )
    box = chat_tools.ChatToolbox(enable_extensions=False)
    assert "web_search" in box.prompt_block()
    ok, out = box.execute(chat_tools.ToolCall("web_search", {"query": "Qwen3-Omni"}))
    assert ok and "Qwen3-Omni" in out and "Match for Qwen3-Omni" in out

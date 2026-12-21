"""Tests for Ogun's self-correction & persistent lesson growth across Coding and Chat."""

from __future__ import annotations

import json
from collections.abc import Sequence

from ogun.chat.engine import ChatConfig, ChatEngine
from ogun.chat.memory import SessionStore
from ogun.chat.tools import ChatToolbox, ToolCall
from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.core.config import OgunConfig
from ogun.core.lessons import Lesson, LessonStore, is_correction_request, wants_root_cause_fix
from ogun.core.types import Message
from ogun.core.web_search import WebResult
from ogun.core.workspace import Workspace


class _FakeLLM:
    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def chat(self, messages: Sequence[Message], temperature: float = 0.2, seed: int | None = None) -> str:
        self.calls.append(list(messages))
        return self.replies.pop(0) if self.replies else ""


def test_correction_request_detection():
    prompt = (
        "Your answer was incorrect, look and find me the correct answer "
        "then fix whatever caused you to give me the incorrect answer"
    )
    assert is_correction_request(prompt)
    assert wants_root_cause_fix(prompt)
    assert is_correction_request("That was wrong, search the web and find the right answer")
    assert is_correction_request("You got that wrong, please check and correct it")
    assert not is_correction_request("Fix the bug in app.py")
    assert not is_correction_request("What is Qwen3-Omni?")


def test_lesson_store_persists_lessons_and_dpo(tmp_path):
    store = LessonStore(tmp_path / "lessons.jsonl", tmp_path / "dpo_pairs.jsonl")
    store.record(
        Lesson(
            question="Does Ollama natively support Qwen3-Omni?",
            wrong_answer="Yes, run ollama pull qwen3-omni.",
            correct_answer="No, standard Ollama does not natively support Qwen3-Omni's Thinker-Talker pipeline; use vllm-omni.",
            root_cause="Assumed Ollama registry support without checking.",
            fix_rule="Always verify Ollama model support via web_search before claiming a model can be pulled.",
            source="coding",
        )
    )
    lessons = store.list_lessons()
    assert len(lessons) == 1
    assert "vllm-omni" in lessons[0].correct_answer

    dpo_lines = (tmp_path / "dpo_pairs.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(dpo_lines) == 1
    row = json.loads(dpo_lines[0])
    assert row["chosen"] == lessons[0].correct_answer
    assert row["rejected"] == lessons[0].wrong_answer

    block = store.format_prompt_block("Can Ollama run Qwen3-Omni?")
    assert "Learned corrections" in block
    assert "Always verify Ollama model support" in block


def test_coding_loop_self_correct_searches_saves_and_injects_lesson(tmp_path):
    ws = Workspace(tmp_path)
    store = LessonStore(tmp_path / "lessons.jsonl", tmp_path / "dpo_pairs.jsonl")
    search_queries: list[str] = []

    def fake_search(q: str) -> list[WebResult]:
        search_queries.append(q)
        return [
            WebResult(
                title="Qwen3-Omni Local Inference",
                url="https://example.com/qwen3-omni",
                snippet="Qwen3-Omni requires vLLM-Omni (vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni), not stock Ollama.",
            )
        ]

    correction_json = json.dumps({
        "correct_answer": "Qwen3-Omni is not natively supported by stock Ollama; run it via vllm-omni.",
        "root_cause": "Answered from stale assumptions without verifying Ollama compatibility.",
        "fix_rule": "Verify Ollama model compatibility with web_search before recommending ollama pull.",
        "needs_code_fix": False,
        "code_fix_task": "",
    })
    llm = _FakeLLM([correction_json, "Stock Ollama does not natively support Qwen3-Omni; use vllm-omni."])

    loop = CodingLoop(
        llm,
        ws,
        LoopConfig(web_search=True),
        web_search_fn=fake_search,
        answer_history=[("How do I run Qwen3-Omni in Ollama?", "Just run ollama pull qwen3-omni.")],
        lesson_store=store,
    )

    out = loop.run(
        "Your answer was incorrect, look and find me the correct answer "
        "then fix whatever caused you to give me the incorrect answer"
    )
    assert out.success
    assert search_queries == ["How do I run Qwen3-Omni in Ollama?"]
    assert "Corrected Answer" in out.final_response
    assert "vllm-omni" in out.final_response
    assert len(store.list_lessons()) == 1

    # Next Q&A turn automatically receives the learned correction in its prompt.
    out2 = loop.run("How do I run Qwen3-Omni in Ollama?")
    assert out2.success
    last_user_prompt = llm.calls[-1][-1].content
    assert "Learned corrections" in last_user_prompt
    assert "Verify Ollama model compatibility" in last_user_prompt


def test_chat_record_correction_tool_and_prompt_injection(tmp_path):
    session_store = SessionStore(tmp_path / "chat")
    lesson_store = LessonStore(tmp_path / "lessons.jsonl", session_store.feedback_file)
    recorded: list[Lesson] = []
    toolbox = ChatToolbox(lesson_store=lesson_store, on_lesson=recorded.append)

    ok, msg = toolbox.execute(
        ToolCall(
            name="record_correction",
            arguments={
                "question": "What is the latest Qwen Omni model?",
                "wrong_answer": "Qwen2-Omni",
                "correct_answer": "Qwen3-Omni",
                "root_cause": "Did not run web_search for current releases.",
                "fix_rule": "Always run web_search when asked about latest AI model releases.",
            },
        )
    )
    assert ok
    assert "Saved learned correction" in msg
    assert len(recorded) == 1
    assert len(lesson_store.list_lessons()) == 1

    llm = _FakeLLM(["The latest Qwen Omni model is Qwen3-Omni."])
    engine = ChatEngine(
        llm=llm,
        config=ChatConfig(stream=False, enable_critique=False),
        store=session_store,
        lesson_store=lesson_store,
    )
    res = engine.send("What is the latest Qwen Omni model?")
    assert "Qwen3-Omni" in res.reply
    sys_prompt = llm.calls[0][0].content
    assert "Learned corrections" in sys_prompt
    assert "Always run web_search" in sys_prompt


def test_omni_config_env(monkeypatch):
    monkeypatch.setenv("OGUN_OMNI_MODEL", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
    monkeypatch.setenv("OGUN_OMNI_URL", "http://127.0.0.1:8091/v1")
    cfg = OgunConfig.from_env()
    assert cfg.omni_model == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert cfg.omni_url == "http://127.0.0.1:8091/v1"

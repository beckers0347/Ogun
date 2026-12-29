"""Core conversational engine for Ogun Chat.

Built entirely on ``ogun.core`` (``LLMClient`` / ``ChatModel``, ``Message``,
``HardwareProfile``) with zero imports from ``ogun.coding`` or ``ogun.reasoning``.

Key capabilities:
- Adaptive effort routing (``auto`` / ``quick`` / ``standard`` / ``deep``)
- Token-budgeted context assembly with automatic rolling conversation summarization
- Native streaming with live ``<think>...</think>`` separation
- Safe tool-calling loop (calculator, datetime, document reader, optional core plugins/MCP)
- Deep mode quality boost: Best-of-N candidate selection + editorial Critique -> Revise
- Persistent session storage, cross-session user memory, and local DPO preference capture
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ogun.core.lessons import Lesson, LessonStore, is_correction_request
from ogun.core.llm_client import ChatModel, LLMError
from ogun.core.types import Message

from .events import ChatEvent, ChatStep
from .memory import ChatSession, SessionStore, approx_tokens, fit_history_to_budget
from .prompts import (
    ARITHMETIC_NOTE,
    DEFAULT_STYLE,
    FACT_ABSTAIN_REPLY,
    LOOKUP_NOTE,
    REVIEW_SYSTEM,
    SUMMARY_PROMPT,
    build_system_prompt,
)
from .quality import (
    audit_constraints,
    classify_effort,
    critique_and_revise,
    example_sums,
    has_strict_format_constraints,
    is_closed_book_fact_query,
    is_structured_single_answer,
    needs_arithmetic,
    needs_lookup,
    select_best_candidate,
    split_thinking,
    strip_tool_markup,
    uncalculated_figures,
    verify_factual_certainty,
)
from .tools import ChatToolbox, parse_tool_calls

EventSink = Callable[[ChatEvent], None]


EXAMPLES_MIN_CTX = 16_384  # the example replies cost about 1,300 tokens, too many for a small window
REVIEW_MIN_CHARS = 200     # a one-line answer or question has nothing to edit


@dataclass
class ChatConfig:
    style: str = DEFAULT_STYLE
    effort: str = "auto"  # "auto" | "quick" | "standard" | "deep"
    num_ctx: int = 8192
    temperature: float = 0.7
    deep_candidates: int = 1  # >1 enables Best-of-N in deep mode
    enable_critique: bool = True  # Critique -> Revise pass in deep mode
    enable_fact_check: bool = True  # Semantic-consistency abstention gate on closed-book factual queries
    enable_tools: bool = True
    max_tool_rounds: int = 3
    stream: bool = True
    auto_save: bool = True
    response_reserve_tokens: int = 1536
    think_efforts: tuple[str, ...] = ("standard", "deep")  # efforts where a reasoning model thinks first
    review_drafts: int = 1  # 2: write a second, quick draft too, so the edit can compare them
    review_efforts: tuple[str, ...] = ()  # efforts where the model edits its own draft before it is shown
    max_think_chars: int = 9000  # longer than this without an answer: stop and answer directly (deep gets 5x)


@dataclass
class ChatOutcome:
    reply: str
    thinking: str = ""
    effort_used: str = "standard"
    revised: bool = False
    tool_calls: list[str] = field(default_factory=list)
    cancelled: bool = False
    streamed: bool = False
    session_id: str = ""


class ChatEngine:
    """Stateful, multi-turn frontier-grade local chatbot built on ``ogun.core``."""

    def __init__(
        self,
        llm: ChatModel,
        config: ChatConfig | None = None,
        session: ChatSession | None = None,
        store: SessionStore | None = None,
        toolbox: ChatToolbox | None = None,
        on_event: EventSink | None = None,
        cancel: threading.Event | None = None,
        critic_llm: ChatModel | None = None,
        lesson_store: LessonStore | None = None,
    ):
        self.llm = llm
        self.critic_llm = critic_llm
        self.cfg = config or ChatConfig()
        self.store = store or SessionStore()
        self.lessons = lesson_store or LessonStore(dpo_path=self.store.feedback_file)
        self.session = session or ChatSession(style=self.cfg.style)
        self.toolbox = (
            toolbox
            if toolbox is not None
            else (
                ChatToolbox(lesson_store=self.lessons, on_lesson=self._remember_lesson)
                if self.cfg.enable_tools
                else None
            )
        )
        self._sink = on_event or (lambda _ev: None)
        self._drafting = False  # True while a draft is written that will be edited before it is shown
        self._tool_output: list[str] = []
        self.cancel = cancel or threading.Event()
        self._last_alternatives: list[str] = []

    def _remember_lesson(self, lesson: Lesson) -> None:
        if lesson.fix_rule:
            self.store.add_memory(f"Lesson: {lesson.fix_rule}")

    def _check_cancelled(self) -> bool:
        return self.cancel.is_set()

    def _model_reasons(self) -> bool:
        fn = getattr(self.llm, "reasons", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
        return False

    # ------------------------------------------------------------ context & summary
    def _summarize_evicted(self, evicted: list) -> None:
        if not evicted or self._check_cancelled():
            return
        self._emit(ChatEvent(ChatStep.SUMMARIZING, f"Compressing {len(evicted)} earlier turn(s) into memory"))
        turns_text = "\n".join(f"{t.role.upper()}: {t.content}" for t in evicted)
        prompt = SUMMARY_PROMPT.format(
            previous_summary=self.session.summary or "(none)",
            turns=turns_text,
        )
        try:
            raw = self.llm.chat([Message("user", prompt)], temperature=0.2)
            _, summary = split_thinking(raw)
            if summary.strip():
                self.session.summary = summary.strip()
        except Exception:
            # Never fail a chat turn because background summarization failed.
            pass

    def _emit(self, event: ChatEvent) -> None:
        if not (self._drafting and event.step is ChatStep.TOKEN):
            self._sink(event)

    def _set_thinking(self, effort: str) -> None:
        """Hidden reasoning is worth its wait on real problems, not on quick turns."""
        if hasattr(self.llm, "think"):
            self.llm.think = effort in self.cfg.think_efforts
        if hasattr(self.llm, "max_think_chars"):
            self.llm.max_think_chars = int(self.cfg.max_think_chars * (2.5 if effort == "deep" else 1))

    def _build_messages(self, effort: str, skill_note: str = "") -> list[Message]:
        deep_prompt_think = effort == "deep" and not self._model_reasons()
        tools_prompt = self.toolbox.prompt_block() if self.toolbox is not None else ""
        if skill_note:
            tools_prompt = (tools_prompt + "\n\n" + skill_note).strip()
        memories = self.store.list_memories()
        today = time.strftime("%A, %d %B %Y")
        latest_user = next((t.content for t in reversed(self.session.turns) if t.role == "user"), "")
        learned_lessons = self.lessons.format_prompt_block(latest_user)
        system_text = build_system_prompt(
            style=self.session.style or self.cfg.style,
            custom_instructions=self.session.custom_instructions,
            user_memories=memories,
            conversation_summary=self.session.summary,
            tools_prompt=tools_prompt,
            deep_thinking=deep_prompt_think,
            learned_lessons=learned_lessons,
            today=today,
            examples=self.cfg.num_ctx >= EXAMPLES_MIN_CTX,
        )
        sys_tokens = approx_tokens(system_text)
        history_budget = max(512, self.cfg.num_ctx - sys_tokens - self.cfg.response_reserve_tokens)
        evicted, kept = fit_history_to_budget(self.session.turns, history_budget)
        if evicted:
            self._summarize_evicted(evicted)
            # Keep only the unsummarized turns in active history; summary holds older context.
            self.session.turns = kept
            system_text = build_system_prompt(
                style=self.session.style or self.cfg.style,
                custom_instructions=self.session.custom_instructions,
                user_memories=memories,
                conversation_summary=self.session.summary,
                tools_prompt=tools_prompt,
                deep_thinking=deep_prompt_think,
                learned_lessons=learned_lessons,
                today=today,
            examples=self.cfg.num_ctx >= EXAMPLES_MIN_CTX,
            )
        msgs = [Message("system", system_text)]
        msgs.extend(t.to_message() for t in self.session.turns)
        return msgs

    # ------------------------------------------------------------ generation
    def _generate(self, messages: list[Message], temperature: float, stream_to_user: bool) -> tuple[str, bool]:
        """One reply. When the model only thought (cut off or going in circles), ask again without thinking."""
        raw, streamed = self._generate_once(messages, temperature, stream_to_user)
        thinking, answer = split_thinking(raw)
        if answer or not thinking or self._check_cancelled() or getattr(self.llm, "think", False) is False:
            return raw, streamed
        had, self.llm.think = self.llm.think, False
        try:
            answer, streamed = self._generate_once(messages, temperature, stream_to_user)
        finally:
            self.llm.think = had
        return f"<think>{thinking}</think>\n{answer}", streamed

    def _second_draft(self, messages: list[Message], temperature: float) -> str:
        had = getattr(self.llm, "think", None)
        self._drafting = True
        try:
            if hasattr(self.llm, "think"):
                self.llm.think = False
            raw, _ = self._generate_once(messages, temperature, True, seed=1234)
        except LLMError:
            return ""
        finally:
            self._drafting = False
            if hasattr(self.llm, "think"):
                self.llm.think = had
        return "" if parse_tool_calls(raw) else split_thinking(raw)[1]

    def _edit_draft(self, messages: list[Message], draft: str, second: str = "") -> tuple[str, bool]:
        """Second pass over a draft: a local model is far better at spotting a wrong claim than at not writing it."""
        self._emit(ChatEvent(ChatStep.REFINING, "checking the draft"))
        talk = "\n\n".join(f"{m.role.upper()}: {m.content[:2000]}" for m in messages[1:][-7:])
        tools = "\n\n## Tool results\n" + "\n".join(self._tool_output) if self._tool_output else ""
        extra = ""
        if second:
            extra = ("\n\n## Second draft, written separately\nWhere the drafts disagree, one of them is wrong. Use the "
                     f"best points of both, and keep the reply as short as one draft.\n{second}")
        if self._tool_output and any(o.startswith("calculator") for o in self._tool_output):
            made_up = uncalculated_figures(draft, talk + tools)
            if made_up:
                extra += ("\n\n## Not calculated\nThese figures are in no tool result, so they are probably wrong. Remove "
                          f"them, or replace them with figures from the tool results: {', '.join(made_up[:30])}")
        had = getattr(self.llm, "think", None)
        try:
            if hasattr(self.llm, "think"):
                self.llm.think = False
            raw, streamed = self._generate_once(
                [Message("system", REVIEW_SYSTEM),
                 Message("user", f"## Conversation\n{talk}{tools}\n\n## Draft reply\n{draft}{extra}")], 0.3, True)
        except LLMError:
            return draft, False
        finally:
            if hasattr(self.llm, "think"):
                self.llm.think = had
        edited = split_thinking(raw)[1]
        return (edited, streamed) if edited else (draft, False)

    def _generate_once(
        self,
        messages: list[Message],
        temperature: float,
        stream_to_user: bool,
        seed: int | None = None,
    ) -> tuple[str, bool]:
        """Generate one reply. Returns ``(raw_text, did_stream)``."""
        stream_fn = getattr(self.llm, "stream", None)
        if stream_to_user and self.cfg.stream and callable(stream_fn):
            chunks: list[str] = []
            in_think = False
            tool_close = ""
            buf = ""
            open_tags = (("<think>", "think"), ("<ogun_tool>", "</ogun_tool>"), ("<tool_call>", "</tool_call>"))
            try:
                it = stream_fn(messages, temperature=temperature, seed=seed, include_thinking=True)
            except TypeError:
                try:
                    it = stream_fn(messages, temperature=temperature, seed=seed)
                except TypeError:
                    it = stream_fn(messages, temperature=temperature)
            for piece in it:
                if self._check_cancelled():
                    break
                chunks.append(piece)
                buf += piece
                # Lightweight streaming split of <think>...</think> and suppression of <ogun_tool>/<tool_call> XML.
                while buf:
                    if tool_close:
                        idx = buf.lower().find(tool_close)
                        if idx != -1:
                            buf = buf[idx + len(tool_close):]
                            tool_close = ""
                            continue
                        # Keep only trailing potential close-tag prefix buffered.
                        if "<" in buf and len(buf) - buf.rfind("<") < len(tool_close):
                            buf = buf[buf.rfind("<"):]
                        else:
                            buf = ""
                        break
                    if not in_think:
                        lower_buf = buf.lower()
                        best_idx = -1
                        best_tag = ""
                        best_kind = ""
                        for tag, kind in open_tags:
                            pos = lower_buf.find(tag)
                            if pos != -1 and (best_idx == -1 or pos < best_idx):
                                best_idx = pos
                                best_tag = tag
                                best_kind = kind
                        if best_idx != -1:
                            before = buf[:best_idx]
                            if before:
                                self._emit(ChatEvent(ChatStep.TOKEN, data={"text": before}))
                            buf = buf[best_idx + len(best_tag):]
                            if best_kind == "think":
                                in_think = True
                            else:
                                tool_close = best_kind
                            continue
                        # Keep trailing partial tag prefix buffered if it could begin any known tag.
                        cut = buf.rfind("<")
                        if cut != -1:
                            tail = lower_buf[cut:]
                            if any(tag.startswith(tail) for tag, _ in open_tags):
                                if cut > 0:
                                    self._emit(ChatEvent(ChatStep.TOKEN, data={"text": buf[:cut]}))
                                    buf = buf[cut:]
                                break
                        self._emit(ChatEvent(ChatStep.TOKEN, data={"text": buf}))
                        buf = ""
                    else:
                        idx = buf.lower().find("</think>")
                        if idx != -1:
                            thought = buf[:idx]
                            if thought:
                                self._emit(ChatEvent(ChatStep.THINKING, data={"text": thought}))
                            buf = buf[idx + len("</think>"):]
                            in_think = False
                            continue
                        if "<" in buf and len(buf) - buf.rfind("<") < len("</think>"):
                            cut = buf.rfind("<")
                            if cut > 0:
                                self._emit(ChatEvent(ChatStep.THINKING, data={"text": buf[:cut]}))
                                buf = buf[cut:]
                            break
                        self._emit(ChatEvent(ChatStep.THINKING, data={"text": buf}))
                        buf = ""
            if buf and not tool_close:
                step = ChatStep.THINKING if in_think else ChatStep.TOKEN
                self._emit(ChatEvent(step, data={"text": buf}))
            return "".join(chunks), True

        try:
            raw = self.llm.chat(messages, temperature=temperature, seed=seed, include_thinking=True)
        except TypeError:
            try:
                raw = self.llm.chat(messages, temperature=temperature, seed=seed)
            except TypeError:
                raw = self.llm.chat(messages, temperature=temperature)
        return raw, False

    def _run_tool_loop(
        self,
        messages: list[Message],
        temperature: float,
        stream_final: bool,
    ) -> tuple[str, bool, list[str]]:
        """Execute up to ``max_tool_rounds`` of ``<tool_call>`` turns."""
        tool_names: list[str] = []
        working = list(messages)
        for _ in range(self.cfg.max_tool_rounds + 1):
            if self._check_cancelled():
                return "", False, tool_names
            # Only stream when we are not expecting refinement and tools might not be called.
            raw, streamed = self._generate(working, temperature=temperature, stream_to_user=stream_final)
            if self.toolbox is None:
                return raw, streamed, tool_names
            calls = parse_tool_calls(raw)
            if not calls:
                return raw, streamed, tool_names
            working.append(Message("assistant", raw))
            results: list[str] = []
            for call in calls:
                tool_names.append(call.name)
                self._emit(ChatEvent(ChatStep.TOOL_CALL, f"{call.name}({call.arguments})", data={"name": call.name}))
                ok, output = self.toolbox.execute(call)
                self._emit(
                    ChatEvent(
                        ChatStep.TOOL_RESULT,
                        output[:240],
                        ok=ok,
                        data={"name": call.name, "output": output},
                    )
                )
                self._tool_output.append(f"{call.name}: {output[:3000]}")
                results.append(f"<tool_result name=\"{call.name}\" ok=\"{str(ok).lower()}\">\n{output}\n</tool_result>")
            working.append(Message("user", "\n\n".join(results) + "\n\nUse the tool result above to answer the user."))
        raw, streamed = self._generate(working, temperature=temperature, stream_to_user=stream_final)
        return raw, streamed, tool_names

    # ------------------------------------------------------------ public turn API
    def send(
        self,
        user_message: str,
        images: list[str] | None = None,
        effort_override: str | None = None,
    ) -> ChatOutcome:
        """Send one user message and return the assistant's ``ChatOutcome``."""
        text = (user_message or "").strip()
        if not text:
            return ChatOutcome(reply="", session_id=self.session.session_id)

        effort = classify_effort(text, effort_override or self.cfg.effort)
        if is_correction_request(text) and effort == "quick":
            effort = "standard"
        self._emit(ChatEvent(ChatStep.ROUTING, f"effort={effort} style={self.session.style}", data={"effort": effort}))

        self._set_thinking(effort)
        skill_note = self.toolbox.match_skill_guidance(text) if self.toolbox else ""
        if self.toolbox is not None and needs_arithmetic(text):
            ex_sums = example_sums(text)
            if hasattr(self.llm, "think") and effort != "deep" and ex_sums.startswith('"savings_table('):
                self.llm.think = False  # simple savings tables need no long thinking; multi-step word problems do
            skill_note = f"{skill_note}\n\n{ARITHMETIC_NOTE.replace('{example}', ex_sums)}".strip()
        elif self.toolbox is not None and needs_lookup(text):
            skill_note = f"{skill_note}\n\n{LOOKUP_NOTE}".strip()
        # Optional local vision description for image paths when available.
        attached_note = ""
        if images:
            desc_fn = getattr(self.llm, "describe_images", None)
            if callable(desc_fn):
                try:
                    desc = desc_fn(images, text)
                    if desc:
                        attached_note = f"\n\n[Image context]\n{desc}"
                except (LLMError, OSError):
                    pass

        self.session.add_turn("user", text + attached_note)
        messages = self._build_messages(effort=effort, skill_note=skill_note)

        use_deep_pipeline = effort == "deep" and (self.cfg.deep_candidates > 1 or self.cfg.enable_critique)
        temp = self.cfg.temperature
        if effort == "quick":
            temp = min(temp, 0.5)
        elif self.session.style == "creative":
            temp = max(temp, 0.85)

        revised = False
        tool_names: list[str] = []
        streamed = False
        thinking = ""
        answer = ""
        self._last_alternatives = []

        if use_deep_pipeline:
            # Generate 1..N candidates, score them, and optionally Critique -> Revise.
            n = max(1, self.cfg.deep_candidates)
            candidates: list[str] = []
            thoughts: list[str] = []
            for idx in range(n):
                if self._check_cancelled():
                    break
                raw, _, tnames = self._run_tool_loop(
                    messages,
                    temperature=temp + (0.08 * idx),
                    stream_final=False,
                )
                tool_names.extend(tnames)
                th, ans = split_thinking(raw)
                ans = strip_tool_markup(ans)
                if ans:
                    candidates.append(ans)
                    thoughts.append(th)
            if not candidates and not self._check_cancelled():
                # Fallback if thinking hit cap or only emitted a stripped tool tag.
                had_th = getattr(self.llm, "think", None)
                try:
                    if hasattr(self.llm, "think"):
                        self.llm.think = False
                    fb_raw, _ = self._generate_once(messages, min(temp, 0.5), stream_to_user=False)
                finally:
                    if hasattr(self.llm, "think"):
                        self.llm.think = had_th
                _, fb_ans = split_thinking(fb_raw)
                fb_ans = strip_tool_markup(fb_ans)
                if fb_ans:
                    candidates.append(fb_ans)
                    thoughts.append("")
            if not candidates and not self._check_cancelled():
                answer = (
                    FACT_ABSTAIN_REPLY
                    if is_closed_book_fact_query(text)
                    else "I couldn't finish an answer to that. Please ask again, or add a detail or two."
                )
                self._emit(ChatEvent(ChatStep.TOKEN, data={"text": answer}))
                streamed = True
            if candidates:
                best, _ = select_best_candidate(text, candidates, effort="deep")
                best_idx = candidates.index(best)
                thinking = thoughts[best_idx]
                answer = best
                self._last_alternatives = [c for c in candidates if c != best]
                if self.cfg.enable_critique and not self._check_cancelled():
                    auto_issues = audit_constraints(text, answer)
                    # Skip weaker same-model LLM critic on structured single-answer tasks once a
                    # reasoning model has already thought through its draft (unless deterministic
                    # constraints failed or an independent cross-model critic is configured).
                    skip_llm_critic = (
                        not auto_issues
                        and self._model_reasons()
                        and self.critic_llm is None
                        and is_structured_single_answer(text)
                    )
                    if not skip_llm_critic:
                        prior = "\n".join(f"{t.role.upper()}: {t.content[:300]}" for t in self.session.turns[:-1][-4:])
                        self._emit(ChatEvent(ChatStep.REFINING, "Adversarial constraint audit & refinement"))
                        refined, was_rev, notes = critique_and_revise(
                            self.llm,
                            user_message=text,
                            draft=answer,
                            temperature=max(0.3, temp - 0.15),
                            auto_issues=auto_issues,
                            context_summary=prior,
                            critic_llm=self.critic_llm,
                        )
                        if was_rev:
                            self._last_alternatives.insert(0, answer)
                            answer = refined
                            revised = True
                        # If deterministic formatting violations remain, run one extra targeted repair pass.
                        rem_issues = audit_constraints(text, answer)
                        if rem_issues and not self._check_cancelled():
                            refined2, was_rev2, notes2 = critique_and_revise(
                                self.llm,
                                user_message=text,
                                draft=answer,
                                temperature=0.3,
                                auto_issues=rem_issues,
                                critic_llm=self.critic_llm,
                            )
                            if was_rev2:
                                answer = refined2
                                revised = True
                                notes = notes2
                        self._emit(ChatEvent(ChatStep.REFINING, notes[:160], ok=True, data={"revised": revised}))
                if (
                    self.cfg.enable_fact_check
                    and self._model_reasons()
                    and not tool_names
                    and is_closed_book_fact_query(text)
                    and answer
                    and not self._check_cancelled()
                ):
                    checked, did_abstain = verify_factual_certainty(self.llm, text, answer)
                    if did_abstain:
                        answer = checked
                        revised = True
                if thinking:
                    self._emit(ChatEvent(ChatStep.THINKING, data={"text": thinking}))
                if answer:
                    self._emit(ChatEvent(ChatStep.TOKEN, data={"text": answer}))
                    streamed = True
        else:
            strict_fmt = has_strict_format_constraints(text)
            closed_fact = is_closed_book_fact_query(text)
            review = (effort in self.cfg.review_efforts) and not strict_fmt and not closed_fact
            self._tool_output, self._drafting = [], review or strict_fmt or (closed_fact and self.cfg.enable_fact_check and self._model_reasons())
            try:
                raw, streamed, tool_names = self._run_tool_loop(messages, temperature=temp, stream_final=True)
            finally:
                self._drafting = False
            thinking, answer = split_thinking(raw)
            answer = strip_tool_markup(answer)
            if review:
                draft, streamed = answer, False
                if len(draft) >= REVIEW_MIN_CHARS and "```" not in draft and not self._check_cancelled():
                    second = ""
                    if self.cfg.review_drafts > 1 and not tool_names:
                        second = self._second_draft(messages, temp)
                    answer, streamed = self._edit_draft(messages, draft, second)
                    answer = strip_tool_markup(answer)
                    revised = answer != draft
            elif strict_fmt or (closed_fact and self.cfg.enable_fact_check and self._model_reasons()):
                streamed = False
            if not answer and not self._check_cancelled():
                # Never show the raw thinking or tool markup as if it were the answer.
                answer, streamed = "I couldn't finish an answer to that. Please ask again, or add a detail or two.", False
            # Even in standard mode, auto-repair up to 2 passes if a deterministic constraint was violated.
            if self.cfg.enable_critique and answer and not self._check_cancelled():
                for _repair_pass in range(2):
                    auto_issues = audit_constraints(text, answer)
                    if not auto_issues or self._check_cancelled():
                        break
                    self._emit(ChatEvent(ChatStep.REFINING, f"Auto-fixing constraint violation: {auto_issues[0]}"))
                    refined, was_rev, notes = critique_and_revise(
                        self.llm,
                        user_message=text,
                        draft=answer,
                        temperature=0.3,
                        auto_issues=auto_issues,
                        critic_llm=self.critic_llm,
                    )
                    if was_rev:
                        self._last_alternatives.insert(0, answer)
                        answer = refined
                        revised = True
                        streamed = False
                    self._emit(ChatEvent(ChatStep.REFINING, notes[:160], ok=True, data={"revised": was_rev}))
                    if not was_rev:
                        break
            if (
                self.cfg.enable_fact_check
                and self._model_reasons()
                and not tool_names
                and closed_fact
                and answer
                and not self._check_cancelled()
            ):
                checked, did_abstain = verify_factual_certainty(self.llm, text, answer)
                if did_abstain:
                    answer = checked
                    revised = True
                    streamed = False
            if not streamed:
                if thinking:
                    self._emit(ChatEvent(ChatStep.THINKING, data={"text": thinking}))
                if answer:
                    self._emit(ChatEvent(ChatStep.TOKEN, data={"text": answer}))

        if self._check_cancelled():
            self._emit(ChatEvent(ChatStep.DONE, "cancelled", ok=False))
            return ChatOutcome(
                reply=answer,
                thinking=thinking,
                effort_used=effort,
                revised=revised,
                tool_calls=tool_names,
                cancelled=True,
                streamed=streamed,
                session_id=self.session.session_id,
            )

        self.session.add_turn(
            "assistant",
            answer,
            thinking=thinking,
            metadata={"effort": effort, "revised": revised, "tools": tool_names},
        )
        if self.cfg.auto_save:
            self.store.save(self.session)

        self._emit(ChatEvent(ChatStep.DONE, "ok", ok=True, data={"effort": effort, "revised": revised}))
        return ChatOutcome(
            reply=answer,
            thinking=thinking,
            effort_used=effort,
            revised=revised,
            tool_calls=tool_names,
            cancelled=False,
            streamed=streamed,
            session_id=self.session.session_id,
        )

    def regenerate(self, effort_override: str | None = None) -> ChatOutcome:
        """Drop the last assistant reply, regenerate, and store the old reply for DPO feedback."""
        if len(self.session.turns) < 2 or self.session.turns[-1].role != "assistant":
            return ChatOutcome(reply="", session_id=self.session.session_id)
        old_reply = self.session.turns.pop().content
        last_user = self.session.turns.pop().content
        outcome = self.send(last_user, effort_override=effort_override)
        if old_reply and outcome.reply and old_reply != outcome.reply:
            self._last_alternatives.insert(0, old_reply)
        return outcome

    def record_feedback(self, prefer_latest: bool = True, alternative: str | None = None) -> bool:
        """Log a local DPO preference pair from the last exchange for future fine-tuning."""
        if len(self.session.turns) < 2 or self.session.turns[-1].role != "assistant":
            return False
        prompt = self.session.turns[-2].content
        latest = self.session.turns[-1].content
        other = alternative or (self._last_alternatives[0] if self._last_alternatives else "")
        if not prompt or not latest or not other or latest == other:
            return False
        chosen, rejected = (latest, other) if prefer_latest else (other, latest)
        self.store.record_preference(prompt=prompt, chosen=chosen, rejected=rejected)
        return True

    def new_session(self, style: str | None = None) -> ChatSession:
        self.session = ChatSession(style=style or self.cfg.style)
        self._last_alternatives = []
        return self.session

    def load_session(self, session_id: str) -> bool:
        loaded = self.store.load(session_id)
        if loaded is None:
            return False
        self.session = loaded
        self._last_alternatives = []
        return True

    def shutdown(self) -> None:
        if self.toolbox is not None:
            self.toolbox.shutdown()

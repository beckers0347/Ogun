"""Inference-time quality engine for Ogun Chat.

Provides:
- Adaptive effort classification (quick / standard / deep)
- ``<think>...</think>`` trace separation
- Deterministic Opus/Fable-calibrated response scoring (detects AI slop, sycophancy,
  broken formatting, abrupt truncation, and depth mismatch)
- Best-of-N candidate selection and editorial Critique -> Revise refinement
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ogun.core.llm_client import ChatModel
from ogun.core.types import Message

from .prompts import CRITIQUE_PROMPT, REVISE_PROMPT

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

_SLOP_OPENER = re.compile(
    r"^\s*(?:sure!?|certainly!?|of course!?|absolutely!?|great question!?|"
    r"that'?s a great question!?|happy to help!?|i'?d be happy to help!?|"
    r"as an ai(?: language model)?[,\s])",
    re.IGNORECASE,
)

_AI_CLICHE = re.compile(
    r"\b(?:delve into|it'?s important to note that|it is worth noting that|"
    r"in today'?s fast-paced world|at the end of the day|tapestry of|"
    r"navigate the complexities|ever-evolving landscape)\b",
    re.IGNORECASE,
)

_QUICK_GREETING = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|thanks|thank you|ok|okay|cool|got it|bye|goodbye|"
    r"good morning|good afternoon|good evening)[!.?]*\s*$",
    re.IGNORECASE,
)

_DEEP_SIGNALS = re.compile(
    r"\b(?:compare|contrast|analyze|analyse|critique|evaluate|design|architect|"
    r"prove|derive|strategy|trade-?offs?|pros and cons|essay|research|"
    r"step[- ]by[- ]step|in depth|thoroughly|comprehensive|explain why|"
    r"philosophy|ethics|debate|negotiate|roadmap|business plan|story|novel|chapter|"
    r"puzzle|riddle|deduce|certainty|probability|bayes|paradox|constraint)\b",
    re.IGNORECASE,
)

# Plain lookups can be answered at once. Other short questions ("is my car dying?") need as much thought as long ones.
_LOOKUP = re.compile(r"^\s*(?:what(?:'?s| is| are| was)|who(?:'?s| is| was)|when(?:'?s| is| was| did)|where(?:'?s| is| was)|"
                     r"how (?:many|tall|old|far|big|long is))\b", re.IGNORECASE)

_ARITHMETIC = re.compile(
    r"\b(?:how\s+much|how\s+long|how\s+many|afford|save|saving|savings|put\s+away|interest|percent|loan|mortgage|payments?|"
    r"invest\w*|budget|salary|per\s+(?:hour|day|week|month|year)|(?:a|an)\s+(?:hour|day|week|month|year)|split|tip|cost)\b|%",
    re.IGNORECASE)


_FACT_QUESTION = re.compile(
    r"\b(?:who|when|where|why|how|what\s+year)\s+(?:did|was|were|invented|discovered|wrote|won|founded|made|started|killed)\b",
    re.IGNORECASE)
_ABOUT_US = re.compile(r"\b(?:i|i'm|me|my|mine|we|us|our|you|your|it|this|that|he|she|they|him|her|them)\b", re.IGNORECASE)


def needs_lookup(user_message: str) -> bool:
    """True for "why did einstein win the nobel": a question about the world, and not about the person asking."""
    text = user_message or ""
    return bool(_FACT_QUESTION.search(text)) and not _ABOUT_US.search(text)


_SAVES = re.compile(r"\b(?:sav(?:e|ing)|put(?:ting)?\s+(?:away|aside)|set(?:ting)?\s+aside|invest(?:ing)?|stash)\b", re.IGNORECASE)
_PER_PERIOD = re.compile(r"\$?\s?(\d[\d,]*(?:\.\d+)?)\s*(k?)\s*(?:dollars|bucks|euros|pounds)?\s*(?:a|an|per|each|every|/)\s*"
                         r"(week|fortnight|month|year)", re.IGNORECASE)
_PERIODS_A_MONTH = {"week": 52 / 12, "fortnight": 26 / 12, "month": 1, "year": 1 / 12}


def example_sums(user_message: str) -> str:
    """The calculator arguments to show the model: the actual ones when the question is plainly about saving up."""
    found = _PER_PERIOD.search(user_message or "")
    if found and _SAVES.search(user_message) and "%" not in user_message:
        amount = float(found[1].replace(",", "")) * (1000 if found[2] else 1) * _PERIODS_A_MONTH[found[3].lower()]
        return f'"savings_table({amount:.2f})"'.replace(".00)", ")")
    return '"1350*12", "85*0.18"'


_FIGURE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def _figures(text: str) -> set[float]:
    return {float(f.replace(",", "")) for f in _FIGURE.findall(text or "")}


def uncalculated_figures(answer: str, sources: str) -> list[str]:
    """Figures of 100 or more in ``answer`` that are neither in the question nor in a tool result (rounding allowed)."""
    known = _figures(sources)
    out = []
    for shown in _FIGURE.findall(answer or ""):
        value = float(shown.replace(",", ""))
        year = 1900 <= value <= 2100 and "," not in shown
        if value >= 100 and not year and not any(abs(value - k) <= max(1.0, abs(k) * 0.005) for k in known):
            out.append(shown)
    return list(dict.fromkeys(out))


def needs_arithmetic(user_message: str) -> bool:
    """True for "if i put away 200 a month how much will i have": a figure plus a question about amounts."""
    text = user_message or ""
    return bool(re.search(r"\d", text) and _ARITHMETIC.search(text))


_PROCEDURAL_SIGNALS = re.compile(
    r"\b(?:how\s+(?:do\s+i|to|can\s+i)|rebuild|overhaul|repair|replace|install|"
    r"disassemble|reassemble|diagnose|troubleshoot|calibrate|torque|clearance|"
    r"lap\s+valves|valve\s+job|machining|inspect)\b",
    re.IGNORECASE,
)


def classify_effort(user_message: str, requested: str = "auto") -> str:
    """Decide inference effort: ``'quick'``, ``'standard'``, or ``'deep'``.

    Explicit overrides (``quick`` / ``standard`` / ``deep``) are honored directly.
    ``auto`` routes greetings & short lookups to ``quick`` (instant stream) and
    complex analytical/creative/reasoning prompts to ``deep``.
    """
    req = (requested or "auto").strip().lower()
    if req in ("quick", "standard", "deep"):
        return req
    text = (user_message or "").strip()
    if not text:
        return "quick"
    if _QUICK_GREETING.match(text):
        return "quick"
    words = text.split()
    if len(words) <= 8 and "?" in text and _LOOKUP.match(text) and not _DEEP_SIGNALS.search(text) and not _PROCEDURAL_SIGNALS.search(text):
        return "quick"
    deep_hits = len(_DEEP_SIGNALS.findall(text))
    multi_part = text.count("?") >= 2 or text.count("\n") >= 3
    if deep_hits >= 2 or (deep_hits >= 1 and len(words) >= 18) or len(words) >= 55 or multi_part:
        return "deep"
    return "standard"


def split_thinking(text: str) -> tuple[str, str]:
    """Extract ``<think>...</think>`` blocks from a model reply.

    Returns ``(thinking, answer)``. Handles unclosed ``<think>`` gracefully.
    """
    if not text:
        return "", ""
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            thoughts.append(inner)
        return ""

    answer = _THINK_RE.sub(_collect, text)
    # Handle truncated unclosed <think> tag if model hit token limit while thinking.
    lower = answer.lower()
    if "<think>" in lower and "</think>" not in lower:
        idx = lower.index("<think>")
        dangling = answer[idx + len("<think>"):].strip()
        if dangling:
            thoughts.append(dangling)
        answer = answer[:idx]
    return "\n\n".join(thoughts).strip(), answer.strip()


_BANNED_WORD_RE = re.compile(
    r"(?:do\s+not|don'?t|never|without)\s+(?:use|using|include|including|mention|mentioning)\s+"
    r"(?:the\s+word\s+)?['\"`]([a-zA-Z0-9_-]+)['\"`]",
    re.IGNORECASE,
)

_SENTENCE_COUNT_RE = re.compile(
    r"\b(?:exactly\s+)?(\d+)[- ]sentence\b|\bin\s+(?:exactly\s+)?(\d+)\s+sentences?\b",
    re.IGNORECASE,
)


def audit_constraints(prompt: str, response: str) -> list[str]:
    """Deterministic check for explicit structural/negative constraints in the user prompt."""
    issues: list[str] = []
    p = prompt or ""
    r = (response or "").strip()
    if not r:
        return ["Response is empty."]

    # 1. Negative word bans (e.g. "Do NOT use the word 'time'")
    for banned in _BANNED_WORD_RE.findall(p):
        if re.search(rf"\b{re.escape(banned)}\b", r, re.IGNORECASE):
            issues.append(f"Violated negative constraint: used banned word '{banned}'.")

    # 2. Exact sentence count constraints (e.g. "3-sentence micro-story")
    m = _SENTENCE_COUNT_RE.search(p)
    if m:
        expected = int(m.group(1) or m.group(2))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", r) if s.strip()]
        if len(sentences) != expected:
            issues.append(f"Sentence count mismatch: prompt asked for {expected}, draft has {len(sentences)}.")

    # 3. Unclosed markdown code fence
    if r.count("```") % 2 != 0:
        issues.append("Unclosed markdown code fence.")

    return issues


@dataclass(frozen=True)
class QualityScore:
    total: float
    issues: tuple[str, ...] = field(default_factory=tuple)


def score_response(prompt: str, response: str, effort: str = "standard") -> QualityScore:
    """Deterministic quality rubric in ``[0.0, 1.0]`` for Best-of-N and GRPO reward."""
    text = (response or "").strip()
    if not text:
        return QualityScore(0.0, ("empty response",))

    score = 0.72
    issues: list[str] = []

    # 1. Markdown fence balance
    if text.count("```") % 2 != 0:
        score -= 0.25
        issues.append("unclosed code fence")
    else:
        score += 0.05

    # 2. Penalize sycophantic / AI-slop openers
    if _SLOP_OPENER.match(text):
        score -= 0.14
        issues.append("filler or sycophantic opener")
    else:
        score += 0.06

    # 3. Penalize generic AI clichés
    cliches = _AI_CLICHE.findall(text)
    if cliches:
        score -= min(0.18, 0.06 * len(cliches))
        issues.append(f"AI clichés ({len(cliches)})")

    # 4. Abrupt truncation check (allow digits at end for exact numeric answers)
    last_char = text[-1]
    if len(text) > 40 and last_char not in ".!?\"')]}*`>—…0123456789":
        score -= 0.12
        issues.append("possible abrupt truncation")
    else:
        score += 0.05

    # 5. Depth calibration relative to prompt & effort
    prompt_words = len((prompt or "").split())
    resp_words = len(text.split())
    if effort == "deep" and prompt_words >= 12:
        if resp_words < 35:
            score -= 0.18
            issues.append("too shallow for complex prompt")
        elif resp_words >= 80:
            score += 0.08
    elif effort == "quick" and prompt_words <= 6:
        if resp_words > 220:
            score -= 0.10
            issues.append("overly verbose for simple prompt")
        else:
            score += 0.05

    # 6. Repetitive n-gram loop detection
    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) > 24]
    if len(lines) >= 4:
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.7:
            score -= 0.25
            issues.append("repetitive output")

    # 7. Structure bonus for longer answers
    if resp_words >= 120 and ("\n\n" in text or "\n- " in text or "\n1." in text or "\n##" in text):
        score += 0.04

    return QualityScore(round(max(0.0, min(1.0, score)), 4), tuple(issues))


def select_best_candidate(prompt: str, candidates: Sequence[str], effort: str = "standard") -> tuple[str, QualityScore]:
    """Pick the highest-scoring candidate response using the deterministic rubric."""
    if not candidates:
        return "", QualityScore(0.0, ("no candidates",))
    scored = [(c, score_response(prompt, c, effort=effort)) for c in candidates]
    best_text, best_score = max(scored, key=lambda pair: pair[1].total)
    return best_text, best_score


def critique_and_revise(
    llm: ChatModel,
    user_message: str,
    draft: str,
    temperature: float = 0.4,
    auto_issues: Sequence[str] = (),
    context_summary: str = "",
    critic_llm: ChatModel | None = None,
) -> tuple[str, bool, str]:
    """Run one adversarial Constraint-Verification Critique -> Revise pass.

    When ``critic_llm`` is provided, uses that independent model for the adversarial
    audit (eliminating same-model self-confirmation bias) and ``llm`` for revision.
    Returns ``(final_text, was_revised, critique_notes)``.
    """
    notes_text = "\n".join(f"- {i}" for i in auto_issues) if auto_issues else "None detected."
    full_user = f"Prior conversation context:\n{context_summary}\n\nLatest user message:\n{user_message}" if context_summary else user_message
    auditor = critic_llm or llm
    critique_msgs = [
        Message(
            "user",
            CRITIQUE_PROMPT.format(
                user_message=full_user,
                draft=draft,
                auto_notes=notes_text,
            ),
        )
    ]
    try:
        critique_raw = auditor.chat(critique_msgs, temperature=0.2, seed=108)
    except TypeError:
        critique_raw = auditor.chat(critique_msgs, temperature=0.2)
    _, critique = split_thinking(critique_raw)
    if not auto_issues and (not critique or critique.strip().upper().startswith("APPROVED")):
        return draft, False, "APPROVED"
    effective_critique = critique.strip() if critique and not critique.strip().upper().startswith("APPROVED") else notes_text

    revised_raw = llm.chat(
        [Message("user", REVISE_PROMPT.format(user_message=full_user, draft=draft, critique=effective_critique))],
        temperature=temperature,
    )
    _, revised = split_thinking(revised_raw)
    if not revised.strip():
        return draft, False, effective_critique
    # Only reject a revision if it introduces deterministic constraint violations or severely regresses.
    new_auto = audit_constraints(user_message, revised)
    if new_auto and not auto_issues:
        return draft, False, effective_critique
    if not auto_issues and score_response(user_message, revised, "deep").total + 0.12 < score_response(user_message, draft, "deep").total:
        return draft, False, effective_critique
    return revised.strip(), True, effective_critique

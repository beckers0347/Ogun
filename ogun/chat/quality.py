"""Inference-time quality engine for Ogun Chat.

Provides:
- Adaptive effort classification (quick / standard / deep)
- ``<think>...</think>`` trace separation
- Deterministic Opus/Fable-calibrated response scoring (detects AI slop, sycophancy,
  broken formatting, abrupt truncation, and depth mismatch)
- Best-of-N candidate selection and editorial Critique -> Revise refinement
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ogun.core.llm_client import ChatModel
from ogun.core.types import Message

from .prompts import CRITIQUE_PROMPT, FACT_ABSTAIN_REPLY, FACT_PROBE_PROMPT, REVISE_PROMPT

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
    r"puzzle|riddle|deduce|certainty|probability|bayes|paradox|constraint|"
    r"vs\.?|versus|worth\s+it|should\s+i\s+(?:jump|take|quit|switch|buy|invest|accept)|"
    r"equity|startup|car\s+loan|mortgage|"
    r"50[0234]s?|memory\s+leak|race\s+condition|deadlock|thread-?safe|until\s+we\s+restart|production)\b",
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


_DATE_CONTEXT_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
    r"|\b(?:1\d{3}|20\d{2})\b",
    re.IGNORECASE,
)


def needs_arithmetic(user_message: str) -> bool:
    """True for "if i put away 200 a month how much will i have": a non-date figure plus a question about amounts."""
    text = user_message or ""
    if not _ARITHMETIC.search(text):
        return False
    stripped = _DATE_CONTEXT_RE.sub(" ", text)
    return bool(re.search(r"\d", stripped))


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


_TOOL_XML_FULL_RE = re.compile(
    r"<(?:ogun_tool|tool_call)>.*?</(?:ogun_tool|tool_call)>",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_XML_PARTIAL_RE = re.compile(
    r"<(?:ogun_tool|tool_call)>.*$",
    re.DOTALL | re.IGNORECASE,
)


def strip_tool_markup(text: str) -> str:
    """Remove any leaked complete or truncated tool-call XML tags from user-facing replies."""
    if not text:
        return ""
    cleaned = _TOOL_XML_FULL_RE.sub("", text)
    cleaned = _TOOL_XML_PARTIAL_RE.sub("", cleaned)
    return cleaned.strip()


_BANNED_WORD_RE = re.compile(
    r"(?:do\s+not|don'?t|never|without|avoid|refrain\s+from)\s+(?:use|using|include|including|mention|mentioning)\s+"
    r"(?:the\s+word\s+)?['\"`]([a-zA-Z0-9_-]+)['\"`]",
    re.IGNORECASE,
)
_BANNED_LIST_RE = re.compile(
    r"(?:do\s+not|don'?t|avoid|never)\s+(?:include|use|mention)\s+(?:the\s+)?(?:keywords?|words?)\s*[:\s]*(\[[^\]]+\])",
    re.IGNORECASE,
)
_INCLUDE_LIST_RE = re.compile(
    r"(?<!not\s)(?<!don't\s)(?<!never\s)\binclude\s+(?:the\s+)?(?:keywords?|words?)\s*[:\s]*(\[[^\]]+\])",
    re.IGNORECASE,
)
_KEYWORD_FREQ_RE = re.compile(
    r"(?:the\s+)?(?:word|keyword)\s+['\"`]?([a-zA-Z0-9_-]+)['\"`]?\s+"
    r"(?:should|must)\s+appear\s+(at\s+least|less\s+than|fewer\s+than|at\s+most|no\s+more\s+than|exactly)?\s*(\d+)\s+times?",
    re.IGNORECASE,
)
_LETTER_FREQ_RE = re.compile(
    r"(?:the\s+)?letter\s+['\"`]?([a-zA-Z])['\"`]?\s+"
    r"(?:should|must)\s+appear\s+(at\s+least|less\s+than|fewer\s+than|at\s+most|no\s+more\s+than|exactly)?\s*(\d+)\s+times?",
    re.IGNORECASE,
)
_WORD_COUNT_RE = re.compile(
    r"\b(at\s+least|less\s+than|fewer\s+than|at\s+most|no\s+more\s+than|under|exactly)\s+(\d+)\s+words?\b",
    re.IGNORECASE,
)
_SENTENCE_COUNT_RE = re.compile(
    r"\b(?:exactly\s+)?(\d+)[- ]sentence\b|\bin\s+(?:exactly\s+)?(\d+)\s+sentences?\b",
    re.IGNORECASE,
)
_BULLET_COUNT_RE = re.compile(
    r"\b(?:exactly\s+)?(\d+)\s+bullet\s+points?\b",
    re.IGNORECASE,
)
_HIGHLIGHT_COUNT_RE = re.compile(
    r"highlight\s+(?:at\s+least\s+)?(\d+)\s+sections?",
    re.IGNORECASE,
)
_PLACEHOLDER_COUNT_RE = re.compile(
    r"(?:at\s+least\s+)?(\d+)\s+placeholders?",
    re.IGNORECASE,
)
_PARA_SEP_COUNT_RE = re.compile(
    r"\b(\d+)\s+paragraphs?\b.*?(?:separated\s+by|markdown\s+divider)\s+['\"`]?\*\*\*['\"`]?",
    re.IGNORECASE | re.DOTALL,
)
_NTH_PARA_WORD_RE = re.compile(
    r"\b(\d+)\s+paragraphs?\b.*?(?:paragraph\s+(\d+)|(\d+)(?:st|nd|rd|th)\s+paragraph)\s+"
    r"(?:must|should)\s+start\s+with\s+(?:the\s+word\s+)?['\"`]?([a-zA-Z0-9_-]+)['\"`]?",
    re.IGNORECASE | re.DOTALL,
)
_END_PHRASE_RE = re.compile(
    r"(?:finish|end)\s+your\s+response\s+with\s+(?:this\s+exact\s+phrase|the\s+exact\s+phrase)\s*[:\s]+(.+?)(?:\.?\s*No\s+other|\n|$)",
    re.IGNORECASE,
)
_NO_COMMA_RE = re.compile(
    r"\b(?:no\s+commas?|(?:do\s+not|don'?t|refrain\s+from|avoid)\s+(?:use|using)\s+(?:any\s+)?commas?|without\s+(?:any\s+)?commas?)\b",
    re.IGNORECASE,
)
_ALL_CAPS_RE = re.compile(
    r"\b(?:entire\s+response\s+(?:should\s+be\s+)?(?:in\s+english,?\s+and\s+)?in\s+all\s+capital\s+letters|all\s+capital\s+letters\s+only|entire\s+response\s+in\s+all\s+caps)\b",
    re.IGNORECASE,
)
_ALL_LOWER_RE = re.compile(
    r"\b(?:entire\s+response\s+(?:should\s+be\s+)?(?:in\s+english,?\s+and\s+)?in\s+(?:all\s+)?lowercase|no\s+capital\s+letters\s+are\s+allowed)\b",
    re.IGNORECASE,
)
_CAP_WORD_FREQ_RE = re.compile(
    r"words?\s+with\s+all\s+capital\s+letters\s+(?:should|must)\s+appear\s+"
    r"(at\s+least|less\s+than|fewer\s+than|at\s+most|no\s+more\s+than)\s+(\d+)\s+times?",
    re.IGNORECASE,
)
_JSON_ONLY_RE = re.compile(
    r"\b(?:entire\s+output\s+(?:should\s+be\s+)?wrapped\s+in\s+json|format\s+your\s+entire\s+response\s+as\s+(?:valid\s+)?json|only\s+valid\s+json)\b",
    re.IGNORECASE,
)
_TITLE_ANGLE_RE = re.compile(r"title\s+wrapped\s+in\s+double\s+angular\s+brackets|<<[^>]+>>", re.IGNORECASE)
_DOUBLE_QUOTES_RE = re.compile(r"wrap\s+your\s+entire\s+response\s+(?:with|in)\s+double\s+quotation\s+marks", re.IGNORECASE)
_POSTSCRIPT_RE = re.compile(r"post\s*script\s+starting\s+with\s+(P\.P\.S\.?|P\.S\.?)", re.IGNORECASE)
_TWO_RESPONSES_RE = re.compile(r"give\s+two\s+different\s+responses.*?\*{6}", re.IGNORECASE | re.DOTALL)
_SECTION_RE = re.compile(
    r"(\d+)\s+sections?.*?mark\s+the\s+beginning\s+of\s+each\s+section\s+with\s+([A-Za-z]+)\s+X",
    re.IGNORECASE | re.DOTALL,
)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _parse_bracket_words(raw: str) -> list[str]:
    inner = raw.strip()[1:-1]
    out: list[str] = []
    for part in inner.split(","):
        tok = part.strip().strip("'\"` ")
        if tok:
            out.append(tok)
    return out


def _check_relation(actual: int, rel: str | None, target: int) -> bool:
    r = (rel or "at least").strip().lower()
    if r in ("less than", "fewer than", "under"):
        return actual < target
    if r in ("at most", "no more than"):
        return actual <= target
    if r == "exactly":
        return actual == target
    return actual >= target


def has_strict_format_constraints(prompt: str) -> bool:
    """True when the prompt imposes explicit formatting/casing/count/punctuation rules."""
    p = prompt or ""
    checks = (
        _BANNED_WORD_RE, _BANNED_LIST_RE, _INCLUDE_LIST_RE, _KEYWORD_FREQ_RE,
        _LETTER_FREQ_RE, _WORD_COUNT_RE, _SENTENCE_COUNT_RE, _BULLET_COUNT_RE,
        _HIGHLIGHT_COUNT_RE, _PLACEHOLDER_COUNT_RE, _PARA_SEP_COUNT_RE,
        _NTH_PARA_WORD_RE, _END_PHRASE_RE, _NO_COMMA_RE, _ALL_CAPS_RE,
        _ALL_LOWER_RE, _CAP_WORD_FREQ_RE, _JSON_ONLY_RE, _TITLE_ANGLE_RE,
        _DOUBLE_QUOTES_RE, _POSTSCRIPT_RE, _TWO_RESPONSES_RE, _SECTION_RE,
    )
    return any(rx.search(p) for rx in checks)


def audit_constraints(prompt: str, response: str) -> list[str]:
    """Deterministic check for explicit structural, lexical, casing, count, and syntax constraints."""
    issues: list[str] = []
    p = prompt or ""
    r = (response or "").strip()
    if not r:
        return ["Response is empty."]

    # 1. Negative word bans (quoted or keyword list)
    banned_words: list[str] = list(_BANNED_WORD_RE.findall(p))
    for raw_list in _BANNED_LIST_RE.findall(p):
        banned_words.extend(_parse_bracket_words(raw_list))
    for banned in dict.fromkeys(banned_words):
        if banned and re.search(rf"\b{re.escape(banned)}\b", r, re.IGNORECASE):
            issues.append(f"Violated negative constraint: used banned word '{banned}'.")

    # 2. Required keyword existence
    for raw_list in _INCLUDE_LIST_RE.findall(p):
        for kw in _parse_bracket_words(raw_list):
            if kw and not re.search(re.escape(kw), r, re.IGNORECASE):
                issues.append(f"Missing required keyword '{kw}'.")

    # 3. Keyword frequency
    for word, rel, num_s in _KEYWORD_FREQ_RE.findall(p):
        target = int(num_s)
        actual = len(re.findall(re.escape(word), r, re.IGNORECASE))
        if not _check_relation(actual, rel, target):
            issues.append(
                f"Keyword frequency mismatch: '{word}' appeared {actual} times, "
                f"prompt requires {(rel or 'at least').lower()} {target} times."
            )

    # 4. Letter frequency
    for letter, rel, num_s in _LETTER_FREQ_RE.findall(p):
        target = int(num_s)
        actual = r.lower().count(letter.lower())
        if not _check_relation(actual, rel, target):
            issues.append(
                f"Letter frequency mismatch: letter '{letter}' appeared {actual} times, "
                f"prompt requires {(rel or 'at least').lower()} {target} times."
            )

    # 5. Word count constraints (respect "outside code" scope when requested)
    prose_only = re.sub(r"```.*?```", "", r, flags=re.S) if re.search(r"outside\s+(?:the\s+)?code", p, re.I) else r
    word_count = len(re.findall(r"\w+", prose_only))
    for rel, num_s in _WORD_COUNT_RE.findall(p):
        target = int(num_s)
        if not _check_relation(word_count, rel, target):
            issues.append(
                f"Word count mismatch: response has {word_count} words, "
                f"prompt requires {rel.lower()} {target} words."
            )

    # 6. Exact sentence count constraints (e.g. "3-sentence micro-story")
    m = _SENTENCE_COUNT_RE.search(p)
    if m:
        expected = int(m.group(1) or m.group(2))
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", r) if s.strip()]
        if len(sentences) != expected:
            issues.append(f"Sentence count mismatch: prompt asked for {expected}, draft has {len(sentences)}.")

    # 7. Exact bullet list count
    bm = _BULLET_COUNT_RE.search(p)
    if bm:
        expected = int(bm.group(1))
        actual = len(re.findall(r"^\s*(?:\*[^*].*|-.*)$", r, re.M))
        if actual != expected:
            issues.append(f"Bullet count mismatch: found {actual} markdown bullet items ('* ' or '- '), need exactly {expected}.")

    # 8. Highlighted sections (*...*)
    hm = _HIGHLIGHT_COUNT_RE.search(p)
    if hm:
        expected = int(hm.group(1))
        actual = len([h for h in re.findall(r"\*[^\n*]+\*", r) if h.strip("* ")])
        if actual < expected:
            issues.append(f"Highlighted section mismatch: found {actual} *highlighted* sections, need at least {expected}.")

    # 9. Placeholders ([...])
    pm = _PLACEHOLDER_COUNT_RE.search(p)
    if pm:
        expected = int(pm.group(1))
        actual = len(re.findall(r"\[.*?\]", r))
        if actual < expected:
            issues.append(f"Placeholder count mismatch: found {actual} [placeholders], need at least {expected}.")

    # 10. Paragraphs separated by ***
    psm = _PARA_SEP_COUNT_RE.search(p)
    if psm:
        expected = int(psm.group(1))
        actual = len([seg for seg in re.split(r"\s?\*\*\*\s?", r) if seg.strip()])
        if actual != expected:
            issues.append(f"Paragraph count mismatch: found {actual} paragraphs separated by '***', need exactly {expected}.")

    # 11. N-th paragraph starting word
    npm = _NTH_PARA_WORD_RE.search(p)
    if npm:
        num_p = int(npm.group(1))
        nth = int(npm.group(2) or npm.group(3))
        first_w = npm.group(4)
        parts = [seg for seg in r.split("\n\n") if seg.strip()]
        if len(parts) != num_p:
            issues.append(f"Paragraph count mismatch: found {len(parts)} paragraphs (separated by blank lines), need exactly {num_p}.")
        elif 1 <= nth <= len(parts):
            got = parts[nth - 1].split()[0].strip("\"'*_").rstrip(".,?!\"'*_:;")
            if got.lower() != first_w.lower():
                issues.append(f"Paragraph {nth} starts with '{got}', must start with '{first_w}'.")

    # 12. No commas
    if _NO_COMMA_RE.search(p) and "," in r:
        issues.append(f"Comma constraint violated: found {r.count(',')} comma(s), 0 allowed.")

    # 13. Casing constraints (all caps / all lowercase / all-caps word frequency)
    if _ALL_CAPS_RE.search(p) and r != r.upper():
        issues.append("Casing constraint violated: entire response must be in ALL CAPITAL LETTERS.")
    if _ALL_LOWER_RE.search(p) and r != r.lower():
        issues.append("Casing constraint violated: entire response must be in all lowercase letters (no capitals).")
    cwm = _CAP_WORD_FREQ_RE.search(p)
    if cwm:
        rel, num_s = cwm.group(1), cwm.group(2)
        target = int(num_s)
        actual = len([w for w in re.findall(r"\b[\w'-]+\b", r) if w.isupper()])
        if not _check_relation(actual, rel, target):
            issues.append(f"ALL-CAPS word count mismatch: found {actual}, prompt requires {rel.lower()} {target}.")

    # 14. JSON-only format
    if _JSON_ONLY_RE.search(p):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", r, flags=re.I)
        try:
            json.loads(stripped)
        except ValueError as exc:
            issues.append(f"JSON format violated: response is not valid JSON ({exc}). Output ONLY valid JSON.")

    # 15. Title in <<...>>
    if _TITLE_ANGLE_RE.search(p) and not any(h.strip("<> ") for h in re.findall(r"<<[^\n]+>>", r)):
        issues.append("Title constraint violated: missing a title wrapped in <<double angular brackets>>.")

    # 16. Double quotation wrap
    if _DOUBLE_QUOTES_RE.search(p) and not (len(r) > 1 and r[0] == '"' and r[-1] == '"'):
        issues.append('Quotation constraint violated: entire response must start and end with double quotation marks (").')

    # 17. Exact ending phrase
    epm = _END_PHRASE_RE.search(p)
    if epm:
        phrase = epm.group(1).strip().strip("'\"`")
        if phrase and not r.strip().strip('"').lower().endswith(phrase.lower()):
            issues.append(f"Ending phrase violated: response must end with exact phrase: {phrase}")

    # 18. Postscript marker
    ps = _POSTSCRIPT_RE.search(p)
    if ps:
        marker = ps.group(1)
        pat = r"p\.\s?p\.\s?s" if "p.p" in marker.lower() else r"p\.\s?s\."
        if not re.search(pat, r, re.I):
            issues.append(f"Postscript violated: missing postscript starting with '{marker}'.")

    # 19. Two responses separated by ******
    if _TWO_RESPONSES_RE.search(p):
        parts = r.split("******")
        if not (len(parts) == 2 and all(seg.strip() for seg in parts) and parts[0].strip() != parts[1].strip()):
            issues.append("Two-responses constraint violated: must contain exactly two distinct responses separated by '******'.")

    # 20. Multiple sections
    sm = _SECTION_RE.search(p)
    if sm:
        target = int(sm.group(1))
        splitter = sm.group(2)
        actual = len(re.findall(rf"\s?{re.escape(splitter)}\s?\d+\s?", r))
        if actual < target:
            issues.append(f"Section constraint violated: found {actual} '{splitter} N' markers, need at least {target}.")

    # 21. Unclosed markdown code fence
    if r.count("```") % 2 != 0:
        issues.append("Unclosed markdown code fence.")

    # 22. Python code block syntax verification
    for block in _PY_BLOCK_RE.findall(r):
        if block.strip():
            try:
                ast.parse(block)
            except SyntaxError as exc:
                issues.append(f"Python syntax error in code block (line {exc.lineno}): {exc.msg}.")
                break

    return issues


_MC_OPTIONS_RE = re.compile(r"(?:^|\n)\s*A\)\s+.+(?:\n|\r\n)\s*B\)\s+", re.DOTALL)
_CODE_PROMPT_RE = re.compile(r"```|\bdef\s+\w+\s*\(|\bwrite\s+(?:a\s+)?(?:python|javascript|function|script|code|program)\b", re.I)
_EXPLICIT_CLOSED_FACT_RE = re.compile(
    r"answer\s+with\s+just\s+the\s+answer|if\s+you\s+do\s+not\s+know\s+the\s+answer",
    re.I,
)
_SPECIFIC_FACT_Q_RE = re.compile(
    r"\b(?:what\s+(?:year|date|day|month|exact|percentage|number|single\s+character|property|serialization|compile-time|surname|title|name|was\s+the\s+name|is\s+the\s+name)|"
    r"on\s+what\s+date|in\s+what\s+(?:year|month|city|country|season)|"
    r"when\s+(?:was|were|did)\b|where\s+(?:was|were|did)\b|"
    r"who\s+(?:was|is|were|won|wrote|created|directed|founded|invented|discovered|received|became|served|reported|argued|suggested|played)|"
    r"which\s+(?:justice|psychologist|artist|album|film|country|city|river|university|award|rule|jdk|release|minister|director|production|team|person|chief|tributary)|"
    r"how\s+many\s+(?:people|fatalities|deaths|cds|years|days|numbers|interdependent|criteria|profiles|guns|constants|corporations|priority|studs|episodes|tracks))\b",
    re.I,
)
_ABSTAIN_RE = re.compile(
    r"\b(?:i\s+(?:do\s+not|don't|cannot|can't)\s+know|i(?:'m|\s+am)\s+not\s+(?:sure|certain|confident)|"
    r"unsure|unable\s+to\s+(?:verify|confirm|determine|answer)|don't\s+have\s+(?:that|enough|verified|reliable)|"
    r"do\s+not\s+have\s+(?:that|enough|verified|reliable)|cannot\s+(?:verify|confirm))\b",
    re.I,
)
_FACT_STOPWORDS = frozenset({
    "the", "a", "an", "is", "was", "were", "are", "be", "been", "in", "on", "at", "of",
    "to", "for", "by", "from", "with", "as", "and", "or", "that", "this", "it", "he", "she",
    "they", "his", "her", "their", "answer", "result", "about", "approximately", "around",
})


def is_closed_book_fact_query(prompt: str) -> bool:
    """True for specific factual recall questions (dates, names, obscure trivia) where hallucination risk is high."""
    text = (prompt or "").strip()
    if not text or _MC_OPTIONS_RE.search(text) or _CODE_PROMPT_RE.search(text):
        return False
    if has_strict_format_constraints(text) or "Answer: NUMBER" in text:
        return False
    if _EXPLICIT_CLOSED_FACT_RE.search(text):
        return True
    if _ABOUT_US.search(text) or _PROCEDURAL_SIGNALS.search(text) or _DEEP_SIGNALS.search(text):
        return False
    if len(text.split()) < 6 or len(text.split()) > 95:
        return False
    return bool(_SPECIFIC_FACT_Q_RE.search(text))


def is_abstention(reply: str) -> bool:
    """True when the model already honestly abstained."""
    clean = (reply or "").replace("\u2019", "'").strip()
    if not clean:
        return True
    if clean.upper() == "UNSURE":
        return True
    return bool(_ABSTAIN_RE.search(clean[:300]))


def _extract_fact_tokens(text: str) -> tuple[set[str], set[str]]:
    """Return (numeric_tokens, content_word_tokens) from a short factual answer."""
    clean = re.sub(r"[*_`\"'(),:;!?]", " ", (text or "").lower())
    nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", clean))
    words = {w for w in re.findall(r"[a-z0-9][a-z0-9.-]*", clean) if w not in _FACT_STOPWORDS and len(w) > 1}
    return nums, words


def factual_answers_agree(draft: str, probe: str) -> bool:
    """True when two independent factual answers converge on the same core fact."""
    if is_abstention(probe):
        return False
    # Compare against the opening sentence/line of draft (where the core answer sits) as well as full draft.
    d_head = (draft or "").strip().splitlines()[0] if (draft or "").strip() else ""
    d_nums, d_words = _extract_fact_tokens(draft)
    dh_nums, dh_words = _extract_fact_tokens(d_head)
    p_nums, p_words = _extract_fact_tokens(probe)
    if not p_words and not p_nums:
        # Handle single-character answers like ';'
        return (draft or "").strip() == (probe or "").strip()
    # If the concise probe gives numbers/years, every probe number must be present in the draft
    # (catches date/year/count contradictions like "October 25, 1889" vs "October 25, 1884").
    if p_nums and dh_nums:
        if not p_nums.issubset(dh_nums) and not p_nums.issubset(d_nums):
            return False
    elif p_nums and d_nums:
        if not p_nums.issubset(d_nums):
            return False
    # Check lexical overlap of probe's core tokens inside draft.
    if p_words:
        overlap_head = len(p_words & dh_words) / len(p_words) if dh_words else 0.0
        overlap_all = len(p_words & d_words) / len(p_words) if d_words else 0.0
        return max(overlap_head, overlap_all) >= 0.65
    return True


_CODE_COMPLETION_STUB_RE = re.compile(
    r"complete\s+this\s+python\s+function.*?```(?:python|py)?\s*\n",
    re.IGNORECASE | re.DOTALL,
)


def is_structured_single_answer(prompt: str) -> bool:
    """True for multiple-choice, numeric-answer, single-function completion, or closed-book fact tasks.

    On these tasks a reasoning model's own ``<think>`` pass is far stronger than a weaker
    same-model critic pass, which tends to over-think or hallucinate objections and override
    accurate answers/abstentions. Open-ended architecture/design code prompts keep full critique.
    """
    text = (prompt or "").strip()
    if not text:
        return False
    return bool(
        _MC_OPTIONS_RE.search(text)
        or _CODE_COMPLETION_STUB_RE.search(text)
        or "Answer: NUMBER" in text
        or is_closed_book_fact_query(text)
    )


def verify_factual_certainty(llm: ChatModel, user_message: str, draft: str) -> tuple[str, bool]:
    """Run up to two fast semantic-consistency probes on closed-book factual answers.

    If either independent probe abstains or contradicts the draft (high semantic entropy),
    abstain cleanly instead of returning a fabricated hallucination.
    Returns ``(final_reply, did_abstain)``.
    """
    if not draft or is_abstention(draft):
        return draft, False
    had = getattr(llm, "think", None)
    prompt = FACT_PROBE_PROMPT.format(question=user_message)
    try:
        if hasattr(llm, "think"):
            llm.think = False
        for seed in (777, 999):
            try:
                raw = llm.chat([Message("user", prompt)], temperature=0.75, seed=seed)
            except TypeError:
                raw = llm.chat([Message("user", prompt)], temperature=0.75)
            _, probe = split_thinking(raw)
            probe = strip_tool_markup(probe)
            if not probe or not factual_answers_agree(draft, probe):
                return FACT_ABSTAIN_REPLY, True
    except Exception:
        return draft, False
    finally:
        if hasattr(llm, "think"):
            llm.think = had
    return draft, False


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

    When ``auto_issues`` are already detected deterministically, skips the redundant LLM
    critic and runs a fast targeted repair directly. When no deterministic issues exist,
    runs the critic with hidden thinking disabled on local reasoning models so it catches
    clear errors quickly without burning thousands of tokens to say APPROVED.
    Returns ``(final_text, was_revised, critique_notes)``.
    """
    notes_text = "\n".join(f"- {i}" for i in auto_issues) if auto_issues else "None detected."
    full_user = f"Prior conversation context:\n{context_summary}\n\nLatest user message:\n{user_message}" if context_summary else user_message
    auditor = critic_llm or llm

    if auto_issues:
        effective_critique = notes_text
    else:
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
        had_auditor_think = getattr(auditor, "think", None)
        try:
            if hasattr(auditor, "think"):
                auditor.think = False
            try:
                critique_raw = auditor.chat(critique_msgs, temperature=0.2, seed=108)
            except TypeError:
                critique_raw = auditor.chat(critique_msgs, temperature=0.2)
        finally:
            if hasattr(auditor, "think"):
                auditor.think = had_auditor_think
        _, critique = split_thinking(critique_raw)
        if not critique or critique.strip().upper().startswith("APPROVED"):
            return draft, False, "APPROVED"
        effective_critique = critique.strip()

    had_llm_think = getattr(llm, "think", None)
    try:
        # Mechanical formatting fixes are far faster and cleaner without long hidden thinking.
        if auto_issues and hasattr(llm, "think"):
            llm.think = False
        revised_raw = llm.chat(
            [Message("user", REVISE_PROMPT.format(user_message=full_user, draft=draft, critique=effective_critique))],
            temperature=temperature,
        )
    finally:
        if hasattr(llm, "think"):
            llm.think = had_llm_think
    _, revised = split_thinking(revised_raw)
    revised = strip_tool_markup(revised)
    if not revised:
        return draft, False, effective_critique
    new_auto = audit_constraints(user_message, revised)
    if auto_issues:
        # Accept repair only if it strictly reduces deterministic violations (or keeps 0).
        if len(new_auto) > len(auto_issues):
            return draft, False, effective_critique
        return revised, True, effective_critique
    if new_auto:
        return draft, False, effective_critique
    if score_response(user_message, revised, "deep").total + 0.12 < score_response(user_message, draft, "deep").total:
        return draft, False, effective_critique
    return revised, True, effective_critique

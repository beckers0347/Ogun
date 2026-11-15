"""Research -> Plan -> Execute for plugin builds, with a reflection before every retry and a 3-attempt cap
(vendored copy; edit the canonical shared_kit and re-sync).

Why (2026-11-14, owner's request): builds ran 30+ attempts because the model guessed library APIs it had never looked
up, and drafts kept failing the template gate (e.g. `except Exception`) that the prompt only implied. Now:
  1. RESEARCH  the model writes up to 2 web queries for the library/API docs the tool needs; the app's search runs them
  2. PLAN      the model writes a short implementation plan from those findings (library, calls, inputs/outputs, the
               specific exceptions to catch, edge cases)
  3. EXECUTE   the draft prompt carries the research and the plan; the AST rules are stated up front (build_kit)
  Retries     every fix starts with `REFLECTION: <what failed, which line> -> <the change>`, then the code
  Cap         PLUGIN_MAX_ATTEMPTS (3; KIT_PLUGIN_MAX_ATTEMPTS, 0 = no limit); after that the build stops and asks the user
              to clarify, naming the last failure, instead of looping.

The app supplies `chat(prompt, max_tokens) -> str` (one fresh model call) and `search(query) -> str` (web results as
text, or an 'Error: ...' string), so this module needs no model client and no network code of its own.
"""
from __future__ import annotations

import os
import re
from typing import Callable, List, Optional

try:
    PLUGIN_MAX_ATTEMPTS = int(os.environ.get("KIT_PLUGIN_MAX_ATTEMPTS", "3"))
except ValueError:
    PLUGIN_MAX_ATTEMPTS = 3

REFLECTION_RULE = (
    "Start your reply with ONE line `REFLECTION: <the check or line that failed> -> <exactly what you will change>`, "
    "then the code block(s). Do not repeat the failing approach.")

_REFLECTION_RE = re.compile(r"^\s*\**REFLECTION\**\s*:\s*(.+)$", re.I | re.M)


def _ask(chat: Callable, prompt: str, max_tokens: int) -> str:
    try:
        return str(chat(prompt, max_tokens) or "").strip()
    except Exception:  # noqa: BLE001 - research and planning are helpers: a failed call never ends the build
        return ""


def research_queries(chat: Callable, request: str) -> List[str]:
    """Up to 2 short web queries for the docs the tool needs ('' lines and code are dropped)."""
    reply = _ask(chat, (
        "A Python plugin must be written for this request. Write up to 2 web search queries (one per line, at most 10 "
        "words each, no numbering) that find the up-to-date documentation, API endpoints or usage examples of the "
        "Python library or web API the tool should use. Output ONLY the queries.\n\nREQUEST:\n" + request[:1500]), 60)
    out = []
    for line in reply.splitlines():
        q = line.strip().strip("-*0123456789.) \"'`")
        if q and len(q) <= 120 and "```" not in q and q not in out:
            out.append(q)
    return out[:2]


def research(chat: Callable, search: Optional[Callable[[str], str]], request: str,
             log: Callable[[str], None] = print) -> str:
    """Web findings for the request ('' when search is unavailable or finds nothing)."""
    if search is None:
        return ""
    found = []
    for q in research_queries(chat, request):
        log(f"[Plugin Builder] Researching: {q}")
        try:
            res = str(search(q) or "")
        except Exception:  # noqa: BLE001
            res = ""
        if res and not res.startswith("Error"):
            found.append(f"Query: {q}\n{res[:1400]}")
    return "\n\n".join(found)[:2800]


def plan(chat: Callable, request: str, findings: str) -> str:
    """A short implementation plan written from the research (no code)."""
    return _ask(chat, (
        "Write a SHORT implementation plan (at most 8 lines, no code) for this Python plugin tool: the library or API "
        "to use and the exact calls, the parameters and the output shape, the SPECIFIC exceptions those calls raise "
        "(never Exception), and the edge cases to reject (missing or None parameters, wrong types, malformed JSON).\n\n"
        f"REQUEST:\n{request[:1500]}\n" + (f"\nRESEARCH:\n{findings}\n" if findings else "")), 300)


def research_and_plan(chat: Callable, search: Optional[Callable[[str], str]], request: str,
                      log: Callable[[str], None] = print) -> str:
    """Steps 1 and 2: the notes every draft prompt carries ('' when both come back empty)."""
    findings = research(chat, search, request, log)
    log("[Plugin Builder] Planning the implementation...")
    steps = plan(chat, request, findings)
    parts = []
    if findings:
        parts.append("=== RESEARCH (web) ===\n" + findings)
    if steps:
        parts.append("=== PLAN (follow it) ===\n" + steps[:1500])
    return "\n".join(parts)


def reflection(reply: str) -> str:
    """The model's REFLECTION line from a fix reply ('' when it wrote none)."""
    m = _REFLECTION_RE.search(reply or "")
    return " ".join(m.group(1).strip("*_ ").split())[:300] if m else ""      # "**REFLECTION:** ..." too


def clarification_message(attempts: int, last_error: str, last_reflection: str = "") -> str:
    """What the user reads when the build stops at the cap: what failed, and what to tell the builder."""
    err = " ".join((last_error or "unknown failure").split())[:400]
    return (f"I couldn't build this plugin in {attempts} attempt{'s' if attempts != 1 else ''}, so I stopped instead of "
            f"guessing further. Nothing was registered.\nLast problem: {err}"
            + (f"\nMy last idea was: {last_reflection}" if last_reflection else "")
            + "\nTo help me get it right, tell me any of: the library or web API to use (with a docs link if you "
              "have one), the exact inputs and the output you expect (one example is enough), and anything it must "
              "not do. Then ask again.")

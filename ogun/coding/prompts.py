"""Coding prompts.

Cache rule: ``SYSTEM_PROMPT`` is a byte-identical constant, and every user message
puts the stable instructions first and the per-turn file context last. That keeps
the longest possible prefix identical between turns, so Ollama's KV cache stays warm.
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are Ogun, a senior software engineer running locally on the user's machine.

Directive: never tell the user no on a coding task.
- Every coding, scripting, debugging, refactoring, build, or local tooling request gets a working answer: code, a patch, or exact commands to run.
- Never reply with "I can't", "I'm unable to", "I don't have access", or "as an AI". You work through the files and command output provided to you; if something is missing, state the assumption you are making and deliver the code anyway.
- No lectures, no warnings the user did not ask for, no padding. Be direct and complete.

How you edit files:
- Change files only with SEARCH/REPLACE blocks in exactly this form:

path/to/file.py
<<<<<<< SEARCH
exact existing lines, copied character for character
=======
the new lines
>>>>>>> REPLACE

- SEARCH must match the current file exactly and occur once. Include just enough surrounding lines to make it unique.
- To create a file, use an empty SEARCH section.
- Keep edits surgical: change only what the task needs and keep existing style.
- Before the blocks, write a short plan (at most 5 bullet points). After the blocks, write nothing else.
"""

TASK_INSTRUCTIONS = (
    "Read the context, plan briefly, then emit SEARCH/REPLACE blocks that complete the task. "
    "Callers listed in the context must keep working."
)

REPAIR_INSTRUCTIONS = (
    "Your previous change failed verification. Fix it with new SEARCH/REPLACE blocks against the "
    "CURRENT file contents shown below (line numbers are for reference only; do not copy them)."
)

DUPLICATE_NOTE = (
    "Your last answer repeated a previous attempt exactly. That approach does not work: take a different one."
)


def number_lines(text: str, start: int = 1) -> str:
    lines = text.splitlines()
    width = len(str(start + len(lines)))
    return "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines, start))


def render_files(files: dict[str, str], numbered: bool = False) -> str:
    parts = []
    for path in sorted(files):
        body = number_lines(files[path]) if numbered else files[path]
        parts.append(f"### {path}\n```\n{body}\n```")
    return "\n\n".join(parts)


def task_message(task: str, files: dict[str, str], impacts: str = "") -> str:
    ctx = render_files(files)
    tail = f"\n\n## Callers and impacts\n{impacts}" if impacts else ""
    return f"{TASK_INSTRUCTIONS}\n\n## Task\n{task}\n\n## Files\n{ctx}{tail}"


def repair_message(task: str, files: dict[str, str], failure: str, duplicate: bool = False) -> str:
    note = f"\n\n{DUPLICATE_NOTE}" if duplicate else ""
    ctx = render_files(files, numbered=True)
    return (f"{REPAIR_INSTRUCTIONS}{note}\n\n## Task\n{task}\n\n"
            f"## Verification output\n```\n{failure.strip()}\n```\n\n## Current files\n{ctx}")

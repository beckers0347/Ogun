"""Coding prompts.

Cache rule: ``SYSTEM_PROMPT`` is a byte-identical constant, and every user message
puts the stable instructions first and the per-turn file context last. That keeps
the longest possible prefix identical between turns, so Ollama's KV cache stays warm.
"""

from __future__ import annotations

from collections.abc import Sequence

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

ANSWER_SYSTEM_PROMPT = """You are Ogun, a senior software engineer running locally on the user's machine.

The user asked a question; they did not ask you to change files. Answer it directly.
- Lead with the answer, then a short explanation or example if it helps. No padding, no lectures.
- When files are shown, ground the answer in them and name the file and function you mean.
- If the files do not cover the question, answer from general knowledge and say what you assumed.
- Never write SEARCH/REPLACE blocks here. Code examples go in ordinary fenced code blocks.
"""

NO_BLOCKS_FEEDBACK = """Your reply contained no SEARCH/REPLACE blocks, so nothing was changed. This task needs file edits.

To create a new file, leave SEARCH empty and put the whole file in REPLACE:

path/to/new_file.py
<<<<<<< SEARCH
=======
print("full file contents here")
>>>>>>> REPLACE

To edit an existing file, SEARCH holds the exact current lines and REPLACE holds the new lines.
Use real paths (not path/to/). If a file you need is not shown, create it; do not ask for its contents."""

TASK_INSTRUCTIONS = (
    "Read the context, plan briefly, then emit SEARCH/REPLACE blocks that complete the task. "
    "Callers listed in the context must keep working."
)

REPAIR_INSTRUCTIONS = (
    "Your previous change failed verification. Fix it with new SEARCH/REPLACE blocks against the "
    "CURRENT file contents shown below (line numbers are for reference only; do not copy them)."
)

TOOL_FOLLOWUP = (
    "The tool results you asked for are under '## Tool results'. Use them and now emit the SEARCH/REPLACE "
    "blocks. Do not call the same tool again."
)

TOOLS_NOTE = (
    "Tools are listed under '## Tools'. To use one, reply with only <tool_call>{\"name\": ..., \"arguments\": "
    "{...}}</tool_call> lines; you will get the results in a new message."
)

TOOL_REQUEST_NOTE = (
    "If the task needs a tool Ogun does not have, add <tool_request>{\"name\": \"snake_case\", \"purpose\": "
    "\"...\", \"inputs\": {\"arg\": \"meaning\"}, \"output\": \"...\"}</tool_request> to your reply. "
    "The user decides whether Ogun builds it; still complete as much of the task as you can now."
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


Section = tuple[str, str]


def _render(sections: Sequence[Section]) -> str:
    return "".join(f"\n\n## {title}\n{text}" for title, text in sections if text)


def task_message(task: str, files: dict[str, str], impacts: str = "", background: Sequence[Section] = (),
                 guidance: Sequence[Section] = ()) -> str:
    """Fixed header, then the most stable context first (project, stack, finished milestones),
    then the task, its plan and extensions, and the file contents last."""
    ctx = render_files(files)
    tail = f"\n\n## Callers and impacts\n{impacts}" if impacts else ""
    return (f"{TASK_INSTRUCTIONS}{_render(background)}\n\n## Task\n{task}{_render(guidance)}"
            f"\n\n## Files\n{ctx}{tail}")


def answer_message(question: str, files: dict[str, str]) -> str:
    """The question first, the files it mentions last (same cache rule as task_message)."""
    ctx = f"\n\n## Files\n{render_files(files)}" if files else ""
    return f"## Question\n{question}{ctx}"


def repair_message(task: str, files: dict[str, str], failure: str, duplicate: bool = False,
                   background: Sequence[Section] = (), guidance: Sequence[Section] = ()) -> str:
    note = f"\n\n{DUPLICATE_NOTE}" if duplicate else ""
    ctx = render_files(files, numbered=True)
    return (f"{REPAIR_INSTRUCTIONS}{note}{_render(background)}\n\n## Task\n{task}{_render(guidance)}\n\n"
            f"## Verification output\n```\n{failure.strip()}\n```\n\n## Current files\n{ctx}")

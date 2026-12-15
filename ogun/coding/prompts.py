"""Coding prompts.

Cache rule: ``SYSTEM_PROMPT`` is a byte-identical constant, and every user message
puts the stable instructions first and the per-turn file context last. That keeps
the longest possible prefix identical between turns, so Ollama's KV cache stays warm.
"""

from __future__ import annotations

import re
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

TESTABILITY_NOTE = """## New program checklist
Ogun writes and runs tests for a new program after you write it.
- Put the logic in functions that take arguments and return results; keep sys.argv handling and printing
  under `if __name__ == "__main__":`. Read input from the command line, not input().
- Be strict about input: accept exactly what the task describes and raise ValueError for anything else.
  For text formats, check the WHOLE input against the format (every character accounted for), not just
  whether parts of it look right. Think of at least three malformed inputs and make sure each is rejected.
- Strict is not narrow: every valid form the task describes must still work, including each example it
  gives and the edges of any stated range (for example the largest allowed value).
- Command line: for wrong arguments, a missing file or folder, or invalid input, print a one-line message to
  stderr and exit with status 1. No tracebacks. Exit 0 only on success.
- Before you reply, run each of the task's own examples through your code in your head and check the exact
  result."""

TEST_WRITER_SYSTEM = """You write pytest tests for a program that was just written for a user.
Reply with exactly one ```python code block containing the complete test file, and nothing else."""

SELF_TEST_RULES = """## Rules for the tests
- Import from the program's module as shown (for example `from word_counter import top_words`), and use only
  names that exist in the code shown.
- Test every requirement in the task, and every "make sure it doesn't ..." rule with a test that would fail
  if the rule were broken.
- Use pytest's tmp_path for files and folders, and monkeypatch for input() or sys.argv. Never touch real user
  folders or the network.
- Import every module you use (string, os, pathlib, ...) and take fixtures (tmp_path, capsys, monkeypatch) as
  test function arguments.
- Assert exact results (lengths, counts, names, file contents), not just that no exception was raised.
- If the program has a command-line part (`if __name__ == "__main__":`), add one test that runs it the way the
  task describes and checks the printed output and the exit code. Functions passing is not enough: the
  command line is what the user runs. Locate the program from the test file, never from the current folder:
  PROGRAM = Path(__file__).resolve().parents[1] / "<program>.py"   (the test lives in tests/)
  result = subprocess.run([sys.executable, str(PROGRAM), ...], capture_output=True, text=True)
- Write one test per requirement and one per rule, at most 7 tests. Test only what the task asks for: no extra
  requirements, and no unicode, encoding, special-character or performance cases unless the task mentions them."""

TEST_REPAIR_NOTE = (
    "A test failed. Decide which side is wrong: fix the program if it breaks a requirement, fix the test if the "
    "test is wrong. Never weaken or delete a test that checks a requirement from the task."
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
                 guidance: Sequence[Section] = (), self_tests: bool = False) -> str:
    """Fixed header, then the most stable context first (project, stack, finished milestones),
    then the task, its plan and extensions, and the file contents last."""
    ctx = render_files(files)
    tail = f"\n\n## Callers and impacts\n{impacts}" if impacts else ""
    rules = f"\n\n{TESTABILITY_NOTE}" if self_tests else ""
    return (f"{TASK_INSTRUCTIONS}{rules}{_render(background)}\n\n## Task\n{task}{_render(guidance)}"
            f"\n\n## Files\n{ctx}{tail}")


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


def task_requirements(task: str) -> list[str]:
    """The task's sentences, one requirement each, so every stated rule gets its own test."""
    return [s.strip() for s in _SENTENCE.split(" ".join(task.split())) if len(s.strip()) > 3]


def test_writer_message(task: str, programs: dict[str, str], target: str, problem: str = "") -> str:
    retry = (f"\n\nYour last reply could not be used: {problem}. Reply with one ```python code block "
             "holding the complete test file.") if problem else ""
    reqs = "\n".join(f"{i}. {r}" for i, r in enumerate(task_requirements(task), 1))
    return (f"## Task the program must do\n{task}\n\n## Requirements (write at least one test for each)\n{reqs}"
            f"\n\n## Program\n{render_files(programs)}\n\n{SELF_TEST_RULES}\n\nWork out every expected value by "
            "hand from the task, not from the program, and double-check arithmetic. "
            f"The tests will be saved as {target} and run with `python -m pytest` from the project root; the program is "
            f"{', '.join(sorted(programs))}.{retry}")


REQUIREMENT_CHECK_SYSTEM = """You review a finished change against the task's numbered requirements.
For each requirement, trace the code by hand on a small example input and decide whether it is met.
Reply with one line per requirement, in order:
N. MET
N. NOT MET: <a concrete input and what the code does wrong>
Only write NOT MET when you can name such an input. Requirements about style or wording are MET."""

REQUIREMENTS_MISSED = (
    "The change passes its checks, but a review against the task found requirements it does not meet:\n"
    "{missed}\n\nFix the code so every requirement is met. Keep everything that already works."
)


def requirement_check_message(task: str, reqs: list[str], files: dict[str, str]) -> str:
    numbered = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    return f"## Task\n{task}\n\n## Requirements\n{numbered}\n\n## Code\n{render_files(files)}"


TEST_JUDGE_SYSTEM = """You decide whether a failing unit test is correct for the task it was written for.
The test was written by another assistant and may itself be wrong: wrong arithmetic, a requirement the task
never stated, or an expectation that contradicts the task. Work out the correct expected result from the
task alone, briefly; you are not shown the program, so do not guess what it does. Every example the task
gives is valid input with the result the task states: a test that such an example works is never wrong.
Then end your reply with exactly one line:
VERDICT: TEST_WRONG   (the test expects something the task does not require, or expects a wrong value)
VERDICT: CODE_WRONG   (the test is right and the program breaks the task)"""


def test_judge_message(task: str, programs: dict[str, str], test_source: str, failure: str) -> str:
    # The program is deliberately left out: shown it, a small model sides with the program it can read.
    del programs
    return (f"## Task\n{task}\n\n## Failing test\n```python\n{test_source}\n```\n\n"
            f"## How it failed\n```\n{failure}\n```")


def answer_message(question: str, files: dict[str, str]) -> str:
    """The question first, the files it mentions last (same cache rule as task_message)."""
    ctx = f"\n\n## Files\n{render_files(files)}" if files else ""
    return f"## Question\n{question}{ctx}"


def repair_message(task: str, files: dict[str, str], failure: str, duplicate: bool = False,
                   background: Sequence[Section] = (), guidance: Sequence[Section] = ()) -> str:
    note = f"\n\n{DUPLICATE_NOTE}" if duplicate else ""
    if failure.lstrip().startswith("$ ") and "pytest" in failure.split("\n", 1)[0]:
        note += f"\n\n{TEST_REPAIR_NOTE}"
    ctx = render_files(files, numbered=True)
    return (f"{REPAIR_INSTRUCTIONS}{note}{_render(background)}\n\n## Task\n{task}{_render(guidance)}\n\n"
            f"## Verification output\n```\n{failure.strip()}\n```\n\n## Current files\n{ctx}")

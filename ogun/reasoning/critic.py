"""Read-only adversarial review of a unified diff.

Static rules run first and are authoritative for blockers:
    stub         TODO/FIXME/placeholder text or NotImplementedError in added lines
    empty_body   an added function whose body is only pass / ... / a docstring
    fake_impl    an added function that only returns a constant (warning)
    deletion     a function or class removed (and not re-added) or a whole file deleted,
                 when the request did not ask for removal
    mass_delete  far more lines removed than added (warning)
    unplanned    a file changed that the plan did not list (warning)
    edge_case    a planned edge case with no visible handling (warning)
An optional model review can add warnings; it can never approve a diff the
static rules blocked. The critic never writes files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ogun.core.llm_client import ChatModel
from ogun.core.types import Message

from . import prompts
from .schema import Critique, ExecutionPlan, Issue, ProjectSpecification, extract_json

# A marker is "# TODO", or any case followed by ':', '(' or '-' ("# todo: later"). A plain
# comment such as "# Todo storage path" in a todo-list app is ordinary prose, not a stub.
STUB = re.compile(r"#\s*(?:TODO|FIXME|XXX|HACK)\b|#\s*(?i:todo|fixme|xxx|hack)\s*[:(\-]"
                  r"|(?i:\b(?:placeholder|stub(?:bed)?|not implemented(?: yet)?)\b"
                  r"|raise\s+NotImplementedError|\bmock(?:ed)? (?:data|implementation|response)\b)")
REMOVAL_WORDS = re.compile(r"\b(remove|delete|drop|deprecate|get rid of|strip out|clean ?up|replace|rename|"
                           r"refactor|move)\w*", re.I)
_DEF = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(")
_CLASS = re.compile(r"^(\s*)class\s+(\w+)\b")
_ONE_LINER = re.compile(r"\)\s*(?:->\s*[^:]+)?:\s*(\S.*)$")
_TRIVIAL = re.compile(r"^(pass|\.\.\.|return( None)?)$")
_CONST_RETURN = re.compile(r"^return\s+(True|False|None|0|1|-1|\[\]|\{\}|\(\)|''|\"\"|\d+(\.\d+)?)$")
EDGE_HANDLING: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"missing|unreadable|not found", re.I),
     re.compile(r"FileNotFoundError|OSError|\.exists\(|is_file\(|except")),
    (re.compile(r"\bempty\b", re.I), re.compile(r"if not \w|len\(\w+\)\s*==\s*0|== \[\]|== ''|or \[\]|raise ValueError")),
    (re.compile(r"\bNone\b|null", re.I), re.compile(r"is None|is not None|Optional|\| None")),
    (re.compile(r"timeout|connection", re.I), re.compile(r"timeout|except|retry", re.I)),
    (re.compile(r"negative|zero|boundary", re.I), re.compile(r"[<>]=?\s*0|== 0|ZeroDivisionError|raise ValueError")),
)


@dataclass
class FileDiff:
    path: str
    added: list[tuple[int, str]] = field(default_factory=list)    # (new line no, text)
    removed: list[tuple[int, str]] = field(default_factory=list)  # (old line no, text)
    new_file: bool = False
    deleted_file: bool = False
    context: dict[int, str] = field(default_factory=dict)  # unchanged lines shown: new line no -> text


_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def parse_unified_diff(diff: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    old_no = new_no = 0
    old_path = ""
    for line in diff.splitlines():
        if line.startswith("--- "):
            old_path = line[4:].strip()
            continue
        if line.startswith("+++ "):
            new_path = line[4:].strip()
            deleted = new_path == "/dev/null"
            path = old_path if deleted else new_path
            path = path[2:] if path[:2] in ("a/", "b/") else path
            cur = FileDiff(path, new_file=old_path == "/dev/null", deleted_file=deleted)
            files.append(cur)
            continue
        m = _HUNK.match(line)
        if m:
            old_no, new_no = int(m.group(1)), int(m.group(2))
            continue
        if cur is None:
            continue
        if line.startswith("+"):
            cur.added.append((new_no, line[1:]))
            new_no += 1
        elif line.startswith("-"):
            cur.removed.append((old_no, line[1:]))
            old_no += 1
        elif line.startswith(" ") or line == "":
            cur.context[new_no] = line[1:]
            old_no += 1
            new_no += 1
    return files


def _added_functions(fd: FileDiff) -> list[tuple[str, int, list[str]]]:
    """(name, line, body statements) for functions whose def line is added."""
    out = []
    lines = fd.added
    for i, (no, text) in enumerate(lines):
        m = _DEF.match(text)
        if not m:
            continue
        indent = len(m.group(1))
        one = _ONE_LINER.search(text)
        if one and not one.group(1).startswith("#"):
            out.append((m.group(2), no, [one.group(1).strip()]))  # def f(): ...
            continue
        body: list[str] = []
        j = i + 1
        # Skip continuation lines of a multi-line signature.
        while j < len(lines) and not text.rstrip().endswith(":") and lines[j][0] == lines[j - 1][0] + 1:
            text = lines[j][1]
            j += 1
        dedented = False
        while j < len(lines) and lines[j][0] == lines[j - 1][0] + 1:
            stripped = lines[j][1].strip()
            line_indent = len(lines[j][1]) - len(lines[j][1].lstrip())
            if stripped and line_indent <= indent:
                dedented = True
                break
            if stripped and not stripped.startswith("#"):
                body.append(stripped)
            j += 1
        if not dedented and _body_continues_unchanged(fd, lines[j - 1][0], indent):
            continue  # e.g. a renamed def: its body is unchanged, so the added lines do not show it
        out.append((m.group(2), no, body))
    return out


def _body_continues_unchanged(fd: FileDiff, last_added: int, indent: int) -> bool:
    """True when the unchanged line right after the added run is still inside the function."""
    nxt = fd.context.get(last_added + 1)
    while nxt is not None and not nxt.strip():  # blank lines say nothing; look past them
        last_added += 1
        nxt = fd.context.get(last_added + 1)
    return nxt is not None and len(nxt) - len(nxt.lstrip()) > indent


def _strip_docstring(body: list[str]) -> list[str]:
    if body and body[0][:3] in ('"""', "'''"):
        quote = body[0][:3]
        if body[0].count(quote) >= 2 and len(body[0]) > 3:
            return body[1:]
        for k in range(1, len(body)):
            if quote in body[k]:
                return body[k + 1:]
        return []
    if body and re.match(r"^[rbuf]*['\"]", body[0]):
        return body[1:]
    return body


def _is_test_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path}"


class DiffCritic:
    def __init__(self, llm: ChatModel | None = None, temperature: float = 0.0):
        self.llm = llm
        self.temperature = temperature

    def review(self, diff: str, request: str, spec: ProjectSpecification | None = None,
               plan: ExecutionPlan | None = None) -> Critique:
        files = parse_unified_diff(diff)
        issues: list[Issue] = []
        removal_ok = bool(REMOVAL_WORDS.search(request))
        all_added = "\n".join(t for f in files for _, t in f.added)

        for fd in files:
            is_test = _is_test_file(fd.path)
            for no, text in fd.added:
                if STUB.search(text):
                    issues.append(Issue("blocker", "stub", f"placeholder code: {text.strip()[:80]}", fd.path, no))
            if fd.path.endswith(".py"):
                for name, no, body in _added_functions(fd):
                    real = _strip_docstring(body)
                    if not real or all(_TRIVIAL.match(s) for s in real):
                        if not (name.startswith("__") or is_test or _is_abstract(fd, no)):
                            issues.append(Issue("blocker", "empty_body", f"function '{name}' has no implementation",
                                                fd.path, no))
                    elif len(real) == 1 and _CONST_RETURN.match(real[0]) and not is_test and not name.startswith("_"):
                        issues.append(Issue("warning", "fake_impl", f"function '{name}' only returns a constant",
                                            fd.path, no))
            if fd.deleted_file and not removal_ok:
                issues.append(Issue("blocker", "deletion", "whole file deleted but the request did not ask for it",
                                    fd.path))
            elif not removal_ok:
                added_names = {m.group(2) for _, t in fd.added for m in [_DEF.match(t) or _CLASS.match(t)] if m}
                for no, text in fd.removed:
                    m = _DEF.match(text) or _CLASS.match(text)
                    if m and m.group(2) not in added_names:
                        issues.append(Issue("blocker", "deletion", f"'{m.group(2)}' removed without being asked",
                                            fd.path, no))
            if len(fd.removed) > 20 and len(fd.removed) > 3 * max(1, len(fd.added)) and not fd.deleted_file:
                issues.append(Issue("warning", "mass_delete",
                                    f"{len(fd.removed)} lines removed vs {len(fd.added)} added", fd.path))

        if plan is not None and plan.target_files:
            planned = {p.replace("\\", "/") for p in plan.target_files}
            for fd in files:
                if fd.path not in planned:
                    issues.append(Issue("warning", "unplanned", "file changed but not in the plan", fd.path))
            for case in plan.edge_cases:
                for case_rx, handling_rx in EDGE_HANDLING:
                    if case_rx.search(case) and not handling_rx.search(all_added):
                        issues.append(Issue("warning", "edge_case", f"no visible handling for: {case}"))
                        break

        if self.llm is not None and files:
            issues.extend(self._model_review(diff, request, spec, plan))
        return Critique(_dedupe_issues(issues))

    def _model_review(self, diff: str, request: str, spec: ProjectSpecification | None,
                      plan: ExecutionPlan | None) -> list[Issue]:
        plan_text = ""
        if plan is not None:
            plan_text = (f"Targets: {', '.join(plan.target_files)}\nEdge cases: {'; '.join(plan.edge_cases)}")
        if spec is not None:
            plan_text += f"\nGoal: {spec.goal_summary}"
        reply = self.llm.chat([Message("system", prompts.CRITIC_SYSTEM),
                               Message("user", prompts.critic_message(request, plan_text, diff))],
                              temperature=self.temperature)
        data = extract_json(reply) or {}
        out = []
        for raw in data.get("issues") or []:
            if not isinstance(raw, dict) or not raw.get("message"):
                continue
            # Model findings are advisory: they never block on their own.
            out.append(Issue("warning", f"model:{raw.get('kind', 'review')}", str(raw["message"])[:300],
                             str(raw.get("file") or ""), int(raw.get("line") or 0)))
        return out


def _is_abstract(fd: FileDiff, def_line: int) -> bool:
    """Abstract methods, overloads and Protocol/ABC members are allowed to have no body."""
    prev = [t.strip() for no, t in fd.added if no in (def_line - 1, def_line - 2)]
    if any(p.startswith(("@abstractmethod", "@abc.abstractmethod", "@overload", "@typing.overload")) for p in prev):
        return True
    def_text = next((t for no, t in fd.added if no == def_line), "")
    indent = len(def_text) - len(def_text.lstrip())
    for no, text in sorted(fd.added, reverse=True):
        if no >= def_line:
            continue
        m = _CLASS.match(text)
        if m and len(m.group(1)) < indent:
            return bool(re.search(r"\((?:[^)]*\b)?(Protocol|ABC|ABCMeta)\b", text))
    return False


def _dedupe_issues(issues: list[Issue]) -> list[Issue]:
    seen, out = set(), []
    for i in issues:
        key = (i.severity, i.kind, i.file, i.line, i.message)
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out

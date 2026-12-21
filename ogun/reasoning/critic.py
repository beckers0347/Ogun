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

import inspect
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
_NON_PY_TODO = re.compile(r"(?://|/\*|--)\s*(?:TODO|FIXME|XXX|HACK)\b")
_UI_PLACEHOLDER = re.compile(r"\bplaceholder\s*=")
_TEST_SAFE_STUB = re.compile(r"(?i:\b(?:placeholder|stub(?:bed)?|mock(?:ed)? (?:data|implementation|response))\b|raise\s+NotImplementedError)")
REMOVAL_WORDS = re.compile(
    r"\b(remove|delete|drop|deprecate|get rid of|strip out|clean ?up|replace|rename|"
    r"refactor|move|extract|split|inline|simplify|consolidate|merge)\w*",
    re.I,
)
_NEGATED_REMOVAL = re.compile(
    r"\b(?:do\s+not|don'?t|never|without)\s+(?:\w+\s+){0,2}"
    r"(?:remove|delete|drop|break|alter)\w*",
    re.I,
)
_DEF = re.compile(r"^(\s*)(?:async\s+)?def\s+(\w+)\s*\(")
_CLASS = re.compile(r"^(\s*)class\s+(\w+)\b")
_ONE_LINER = re.compile(r"\)\s*(?:->\s*[^:]+)?:\s*(\S.*)$")
_TRIVIAL = re.compile(r"^(pass|\.\.\.|return( None)?)$")
_CONST_RETURN = re.compile(r"^return\s+(True|False|None|0|1|-1|\[\]|\{\}|\(\)|''|\"\"|\d+(\.\d+)?)$")
EDGE_HANDLING: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"missing|unreadable|not found", re.I),
     re.compile(r"FileNotFoundError|OSError|\.exists\(|is_file\(|except")),
    (re.compile(r"\bempty\b", re.I), re.compile(r"if not \w|len\([^)]+\)\s*==\s*0|== \[\]|== ''|== \"\"|or \[\]|raise ValueError")),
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


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_unified_diff(diff: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    old_no = new_no = 0
    old_rem = new_rem = 0
    old_path = ""
    for line in diff.splitlines():
        in_hunk = old_rem > 0 or new_rem > 0
        if not in_hunk and line.startswith("--- "):
            old_path = line[4:].split("\t", 1)[0].strip()
            continue
        if not in_hunk and line.startswith("+++ "):
            new_path = line[4:].split("\t", 1)[0].strip()
            deleted = new_path == "/dev/null"
            path = old_path if deleted else new_path
            path = path[2:] if path[:2] in ("a/", "b/") else path
            path = path.replace("\\", "/")
            if path.startswith("./"):
                path = path[2:]
            cur = FileDiff(path, new_file=old_path == "/dev/null", deleted_file=deleted)
            files.append(cur)
            continue
        m = _HUNK.match(line)
        if m:
            old_no = int(m.group(1))
            old_rem = int(m.group(2)) if m.group(2) is not None else 1
            new_no = int(m.group(3))
            new_rem = int(m.group(4)) if m.group(4) is not None else 1
            continue
        if cur is None:
            continue
        if line.startswith("+"):
            cur.added.append((new_no, line[1:]))
            new_no += 1
            new_rem = max(0, new_rem - 1)
        elif line.startswith("-"):
            cur.removed.append((old_no, line[1:]))
            old_no += 1
            old_rem = max(0, old_rem - 1)
        elif line.startswith(" ") or line == "":
            cur.context[new_no] = line[1:]
            old_no += 1
            new_no += 1
            old_rem = max(0, old_rem - 1)
            new_rem = max(0, new_rem - 1)
    return files


def _code_before_comment(line: str) -> str:
    """Strip a trailing # comment outside quotes so ``def f():  # note`` ends with ':'."""
    in_q = ""
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_q:
            escaped = True
            continue
        if in_q:
            if ch == in_q:
                in_q = ""
        elif ch in ("'", '"'):
            in_q = ch
        elif ch == "#":
            return line[:idx].rstrip()
    return line.rstrip()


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
        # Skip continuation lines of a multi-line signature (ignoring trailing comments).
        while j < len(lines) and not _code_before_comment(text).endswith(":") and lines[j][0] == lines[j - 1][0] + 1:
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
    if not body:
        return body
    m = re.match(r"^[rbufRBUF]{0,2}(\"\"\"|''')", body[0])
    if m:
        quote = m.group(1)
        rest = body[0][m.end():]
        if quote in rest:
            return body[1:]
        for k in range(1, len(body)):
            if quote in body[k]:
                return body[k + 1:]
        return []
    if re.match(r"^[rbufRBUF]{0,2}['\"]", body[0]):
        return body[1:]
    return body


def _is_test_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path}"


CRITIC_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string"},
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "message": {"type": "string"},
                },
                "required": ["message"],
            },
        },
    },
    "required": ["issues"],
}


class DiffCritic:
    def __init__(self, llm: ChatModel | None = None, temperature: float = 0.0):
        self.llm = llm
        self.temperature = temperature

    def review(self, diff: str, request: str, spec: ProjectSpecification | None = None,
               plan: ExecutionPlan | None = None) -> Critique:
        files = parse_unified_diff(diff)
        issues: list[Issue] = []
        # Strip negated instructions ("do not delete ...") before checking whether removal was requested.
        req_for_removal = _NEGATED_REMOVAL.sub("", request or "")
        removal_ok = bool(REMOVAL_WORDS.search(req_for_removal))
        all_added = "\n".join(t for f in files for _, t in f.added)
        # Cross-file symbol additions so extracting/moving a helper to another file is never flagged as deletion.
        all_added_names = {
            m.group(2)
            for fd in files
            for _, t in fd.added
            for m in [_DEF.match(t) or _CLASS.match(t)]
            if m
        }

        for fd in files:
            is_test = _is_test_file(fd.path)
            is_py = fd.path.endswith(".py")
            for no, text in fd.added:
                if STUB.search(text):
                    # Avoid false blockers on UI attributes (placeholder="...") and test mocks/raises.
                    if _UI_PLACEHOLDER.search(text) and not re.search(r"#\s*(?:TODO|FIXME|XXX|HACK)", text, re.I):
                        continue
                    if is_test and _TEST_SAFE_STUB.search(text) and not re.search(r"#\s*(?:TODO|FIXME|XXX|HACK)", text, re.I):
                        continue
                    issues.append(Issue("blocker", "stub", f"placeholder code: {text.strip()[:80]}", fd.path, no))
                elif not is_py and _NON_PY_TODO.search(text):
                    issues.append(Issue("blocker", "stub", f"placeholder code: {text.strip()[:80]}", fd.path, no))
            if is_py:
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
                for no, text in fd.removed:
                    m = _DEF.match(text) or _CLASS.match(text)
                    if m and m.group(2) not in all_added_names:
                        sym = m.group(2)
                        # Private helper removal during a refactor/bugfix is advisory, not a hard blocker.
                        sev = "warning" if (sym.startswith("_") and not sym.startswith("__")) else "blocker"
                        issues.append(Issue(sev, "deletion", f"'{sym}' removed without being asked",
                                            fd.path, no))
            if len(fd.removed) > 20 and len(fd.removed) > 3 * max(1, len(fd.added)) and not fd.deleted_file:
                issues.append(Issue("warning", "mass_delete",
                                    f"{len(fd.removed)} lines removed vs {len(fd.added)} added", fd.path))

        if plan is not None and plan.target_files:
            planned = {
                (n[2:] if n.startswith("./") else n)
                for p in plan.target_files
                for n in (p.replace("\\", "/"),)
            }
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
        kwargs: dict = {"temperature": self.temperature}
        params = inspect.signature(self.llm.chat).parameters
        if "json_schema" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs["json_schema"] = CRITIC_SCHEMA
        clipped_diff = diff[:16000] if len(diff) > 16000 else diff
        reply = self.llm.chat([Message("system", prompts.CRITIC_SYSTEM),
                               Message("user", prompts.critic_message(request, plan_text, clipped_diff))], **kwargs)
        data = extract_json(reply) or {}
        out = []
        for raw in data.get("issues") or []:
            if not isinstance(raw, dict) or not raw.get("message"):
                continue
            try:
                line_no = int(raw.get("line") or 0)
            except (TypeError, ValueError):
                m_ln = re.search(r"\d+", str(raw.get("line") or ""))
                line_no = int(m_ln.group(0)) if m_ln else 0
            # Model findings are advisory: they never block on their own.
            out.append(Issue("warning", f"model:{raw.get('kind', 'review')}", str(raw["message"])[:300],
                             str(raw.get("file") or ""), line_no))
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

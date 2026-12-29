"""SEARCH/REPLACE edit engine: exact match first, then a whitespace-tolerant match;
all-or-nothing, with rollback.

Lives in core because every layer that changes files uses it: the coding loop for
user tasks and the reasoning layer for user-approved self-upgrades."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .types import PatchResult
from .workspace import Workspace, WorkspaceError

_BLOCK = re.compile(
    r"^(?P<path>[^\n]*?)\s*\n(?:```[^\n]*\n)?[ \t]*<{5,9} SEARCH[ \t]*\n(?P<search>.*?)^[ \t]*={5,9}[ \t]*\n"
    r"(?P<replace>.*?)^[ \t]*>{5,9} REPLACE[ \t]*(?:```)?[ \t]*$",
    re.DOTALL | re.MULTILINE,
)

_FENCED_FILE = re.compile(
    r"^(?:#{1,6}\s+)?(?:\*\*)?`?(?P<path>[\w./\\-]+\.[A-Za-z0-9]{1,8})`?(?:\*\*)?:?[ \t]*\n"
    r"```[^\n]*\n(?P<body>.*?)^```[ \t]*$",
    re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True)
class EditBlock:
    path: str
    search: str
    replace: str


def parse_blocks(text: str) -> list[EditBlock]:
    blocks: list[EditBlock] = []
    for m in _BLOCK.finditer(text):
        path = m.group("path").strip().strip("`*").strip()
        if path.startswith("#"):
            path = path.lstrip("#").strip()
        path = _unexample(path)
        if not path and blocks:  # a second hunk written without repeating the file name
            path = blocks[-1].path
        blocks.append(EditBlock(path, m.group("search"), m.group("replace")))
    if blocks:
        return blocks
    # Fallback when a model writes a whole new file in a named fenced code block instead of SEARCH/REPLACE.
    # Safe: Patcher refuses empty SEARCH on existing files unless they were created earlier in this stage.
    for m in _FENCED_FILE.finditer(text):
        path = _unexample(m.group("path").strip().strip("`*").strip())
        body = m.group("body")
        if path and body.strip():
            blocks.append(EditBlock(path, "", body))
    return blocks


_FENCE = re.compile(r"^\s*```[\w+-]*\s*$")
_NUMBERED = re.compile(r"^\s*\d+\s*\|(?: |$)")
_PROSE_SUFFIXES = (".md", ".markdown", ".rst", ".txt")
# What small models write in SEARCH when they mean "empty" (new file).
_EMPTY_MARKER = re.compile(r"^\s*[(\[<]?\s*(?:no content|empty|nothing|none|new file|file does not exist)"
                           r"\s*[)\]>]?\.?\s*$", re.I)
EXAMPLE_PATH = "path/to/"
EXAMPLE_FILE = "file.py"  # the full example in prompts.SYSTEM_PROMPT


def _unexample(path: str) -> str:
    """'path/to/todo.py' -> 'todo.py': the model kept the example prefix but named a real file.
    The bare example 'path/to/file.py' is left alone so the patcher can refuse it."""
    norm = path.replace("\\", "/")
    if norm.startswith(EXAMPLE_PATH):
        rest = norm[len(EXAMPLE_PATH):]
        if rest and rest != EXAMPLE_FILE:
            return rest
    return path


def _is_sentence(path: str) -> bool:
    """True when the line above a block is the model talking ("- Verify output.blend") and not a file name."""
    line = path.strip()
    if line.startswith(("- ", "* ", "• ")) or re.match(r"^\d+\.\s+", line):
        return True
    if any(ch in line for ch in '<>"|?*:'):
        return True
    return len(line.split()) >= 4 and (
        not re.search(r"\.[A-Za-z0-9]{1,8}$", line) or len(line) > 50 or bool(re.search(r"[,;:()]", line))
    )


def clean_section(text: str) -> str:
    """Undo the two ways models decorate SEARCH/REPLACE text: a surrounding ``` fence and
    the ``NN | `` line-number prefixes copied from a numbered prompt. Used only as a
    fallback when the exact text does not match, so real fences in Markdown stay intact."""
    lines = text.splitlines(keepends=True)
    if lines and _FENCE.match(lines[0]):
        lines = lines[1:]
    if lines and _FENCE.match(lines[-1]):
        lines = lines[:-1]
    body = [ln for ln in lines if ln.strip()]
    if body and all(_NUMBERED.match(ln) for ln in body):
        lines = [_NUMBERED.sub("", ln, count=1) if _NUMBERED.match(ln) else ln for ln in lines]
    return "".join(lines)


def _diagnose(path: str, content: str, search: str) -> str:
    """Point at the closest region of the file so the model can copy it exactly."""
    file_lines = content.splitlines()
    want = search.splitlines() or [""]
    n = len(want)
    best_ratio, best_at = 0.0, 0
    for i in range(max(1, len(file_lines) - n + 1)):
        ratio = difflib.SequenceMatcher(None, "\n".join(want), "\n".join(file_lines[i:i + n])).ratio()
        if ratio > best_ratio:
            best_ratio, best_at = ratio, i
    lo, hi = max(0, best_at - 2), min(len(file_lines), best_at + n + 2)
    excerpt = "\n".join(f"{j + 1:>5} | {file_lines[j]}" for j in range(lo, hi))
    return (f"SEARCH text not found in {path}. Closest match ({best_ratio:.0%} similar) at lines "
            f"{best_at + 1}-{best_at + n}:\n{excerpt}")


def _is_placeholder_search(lines: list[str]) -> bool:
    """True when SEARCH for a brand-new file holds only comment/stub lines like '# cron_eval.py' or '...'."""
    return bool(lines) and all(
        ln.startswith(("#", "//", "--", "/*")) or ln in ("...", "pass", '""', "''")
        for ln in lines
    )


def _looks_like_whole_file(search: str, replace: str) -> bool:
    """A block for a missing file that is really a file write: REPLACE is a substantial body
    and SEARCH is either a draft of it, a comment/placeholder marker, or REPLACE is a full
    multi-line module/script (>= 12 non-empty lines with definitions). A short edit aimed at a
    missing path is more likely a mistyped path, so it stays an error."""
    body = [ln for ln in replace.splitlines() if ln.strip()]
    if len(body) < 3:
        return False
    want = [ln.strip() for ln in search.splitlines() if ln.strip()]
    if not want or _is_placeholder_search(want):
        return True
    have = [ln.strip() for ln in body]
    # A full new module (>=12 lines with top-level def/class/function) for a non-existent file
    # with no same-named twin elsewhere in the repo is clearly intended to create the file.
    if len(body) >= 12 and any(
        ln.startswith(("def ", "async def ", "class ", "function ", "export ", "pub fn ", "fn "))
        for ln in have
    ):
        return True
    # How much of SEARCH reappears in REPLACE: an excerpt of the new file counts, even a short
    # one, as long as REPLACE grows it into a whole file.
    kept = sum(m.size for m in difflib.SequenceMatcher(None, want, have, autojunk=False).get_matching_blocks())
    return kept / len(want) >= 0.6


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def fuzzy_replace(content: str, search: str, replace: str) -> tuple[str | None, int]:
    """Replace ``search`` in ``content`` ignoring leading/trailing whitespace on each line.

    Small models often get indentation or trailing spaces slightly wrong while quoting
    the right lines. Returns (new content, matches); new content is None unless the
    match is unique. REPLACE is re-indented by the offset between the file and SEARCH."""
    want_lines = search.splitlines()
    while want_lines and not want_lines[0].strip():
        want_lines.pop(0)
    while want_lines and not want_lines[-1].strip():
        want_lines.pop()
    if not want_lines:
        return None, 0
    want = [ln.strip() for ln in want_lines]
    have = content.splitlines(keepends=True)
    stripped = [ln.strip() for ln in have]
    n = len(want)
    hits = [i for i in range(len(have) - n + 1) if stripped[i:i + n] == want]
    if len(hits) != 1:
        return None, len(hits)
    i = hits[0]
    file_ind, search_ind = _indent(have[i].rstrip("\r\n")), _indent(want_lines[0])
    newline = "\r\n" if have[i].endswith("\r\n") else "\n"
    out: list[str] = []
    for ln in replace.splitlines():
        if not ln.strip():
            out.append("")
        elif ln.startswith(search_ind):
            out.append(file_ind + ln[len(search_ind):])
        else:  # less indented than SEARCH's first line: keep the model's own indentation
            out.append(ln)
    while out and not out[-1]:
        out.pop()
    text = newline.join(out)
    if out and have[i + n - 1].endswith("\n"):
        text += newline
    return "".join(have[:i]) + text + "".join(have[i + n:]), 1


def unified_diff(path: str, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile=f"a/{path}" if before else "/dev/null", tofile=f"b/{path}"))


class Patcher:
    def __init__(self, workspace: Workspace):
        self.ws = workspace

    def snapshot(self, paths: list[str]) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for p in paths:
            if not p.strip() or _is_sentence(p) or self._is_dir(p):
                continue
            try:
                out[p] = self.ws.read(p) if self.ws.exists(p) else None
            except OSError:
                continue
        return out

    def _is_dir(self, path: str) -> bool:
        try:
            return self.ws.resolve(path).is_dir()
        except (ValueError, WorkspaceError, OSError):
            return False

    def restore(self, snap: dict[str, str | None]) -> None:
        for rel, text in snap.items():
            if not rel.strip() or _is_sentence(rel):
                continue
            try:
                path = self.ws.resolve(rel)
                if text is None:
                    path.unlink(missing_ok=True)
                    self._prune_empty_dirs(path.parent)
                else:
                    self.ws.write(rel, text)
            except OSError:
                continue

    def _prune_empty_dirs(self, folder) -> None:
        """Remove folders a rolled-back new file created, up to the workspace root."""
        while folder != self.ws.root and self.ws.root in folder.parents:
            try:
                folder.rmdir()  # only succeeds when empty
            except OSError:
                return
            folder = folder.parent

    def _same_name_elsewhere(self, rel: str) -> str | None:
        """An existing file with the same name in another folder: a likely mistyped path."""
        name = rel.replace("\\", "/").rsplit("/", 1)[-1]
        try:
            for seen, path in enumerate(self.ws.iter_files()):
                if path.name == name:
                    return self.ws.rel(path)
                if seen > 20_000:  # huge trees: do not stall a patch on the lookup
                    break
        except (OSError, WorkspaceError):
            return None
        return None

    def _file_containing(self, search: str) -> str:
        """The one file that has this SEARCH text, for a block that came without a file name; '' if not exactly one."""
        wanted = clean_section(search)
        if len(wanted.strip()) < 20:
            return ""
        found: list[str] = []
        try:
            for seen, path in enumerate(self.ws.iter_files()):
                if seen > 2_000 or len(found) > 1:
                    return ""
                if path.stat().st_size < 1_000_000 and wanted in path.read_text(encoding="utf-8", errors="ignore"):
                    found.append(self.ws.rel(path))
        except (OSError, WorkspaceError):
            return ""
        return found[0] if len(found) == 1 else ""

    def apply_text(self, text: str, rewritable: frozenset[str] | set[str] = frozenset()) -> PatchResult:
        """``rewritable``: files created earlier in the same task. An empty SEARCH may replace
        such a file whole, as models do when they resend a program they just wrote."""
        blocks = parse_blocks(text)
        if not blocks:
            return PatchResult(ok=False, error="No SEARCH/REPLACE blocks found in the response.")
        return self.apply(blocks, rewritable)

    def preview(self, blocks: list[EditBlock], rewritable: frozenset[str] | set[str] = frozenset()
                ) -> tuple[dict[str, str], dict[str, str | None], str]:
        """Compute every resulting file in memory without writing.

        Returns (new contents, original contents or None for new files, error). On
        error the first two are empty."""
        pending: dict[str, str] = {}
        originals: dict[str, str | None] = {}
        for b in blocks:
            if not b.path.strip() or _is_sentence(b.path):
                b = EditBlock(self._file_containing(b.search), b.search, b.replace)
            if not b.path.strip() or self._is_dir(b.path):
                return {}, {}, ("An edit block has no file name (or names a folder). Put the file's path on the "
                                "line right above every <<<<<<< SEARCH.")
            if b.path.replace("\\", "/").startswith(EXAMPLE_PATH):
                return {}, {}, (f"'{b.path}' is the example path from the instructions. "
                                "Use the real path of the file, exactly as shown in the context.")
            try:
                exists = self.ws.exists(b.path)
            except WorkspaceError as exc:
                return {}, {}, str(exc)
            if b.path not in pending:
                originals[b.path] = self.ws.read(b.path) if exists else None
                pending[b.path] = originals[b.path] or ""
            current = pending[b.path]
            search, replace = b.search, b.replace
            if _EMPTY_MARKER.match(clean_section(search)) and originals[b.path] is None and not current:
                search = ""  # "(No content)" for a file that does not exist yet
            if not clean_section(search).strip():  # create a file (a fenced empty SEARCH counts)
                if originals[b.path] is not None and current.strip() and b.path not in rewritable:
                    return {}, {}, (f"Empty SEARCH but {b.path} already exists and has content. "
                                    "To change it, SEARCH for the exact lines to replace.")
                if not b.path.lower().endswith(_PROSE_SUFFIXES):  # a fence is never part of a code file
                    replace = clean_section(replace)
                pending[b.path] = replace
                continue
            if originals[b.path] is None and not current:  # missing, and no earlier block created it
                # Models often put the whole new file in SEARCH (or both sections). REPLACE is
                # what they want the file to contain, unless the path looks like a typo.
                body = replace if b.path.lower().endswith(_PROSE_SUFFIXES) else clean_section(replace)
                twin = self._same_name_elsewhere(b.path)
                if _looks_like_whole_file(clean_section(search), body) and twin is None:
                    pending[b.path] = body
                    continue
                hint = f" Did you mean {twin}?" if twin else ""
                return {}, {}, (f"{b.path} does not exist.{hint} To create it use an empty SEARCH section; "
                                "to edit a file, use a path shown in the context.")
            count = current.count(search)
            if count == 0:
                cleaned = clean_section(search)
                if cleaned != search and cleaned.strip() and current.count(cleaned) >= 1:
                    search, replace = cleaned, clean_section(replace)
                    count = current.count(search)
            if count == 0:
                code = not b.path.lower().endswith(_PROSE_SUFFIXES)
                fuzzy, matches = fuzzy_replace(current, clean_section(search),
                                               clean_section(replace) if code else replace)
                if fuzzy is not None:
                    pending[b.path] = fuzzy
                    continue
                if matches > 1:
                    return {}, {}, f"SEARCH text occurs {matches} times in {b.path}; add context lines."
                return {}, {}, _diagnose(b.path, current, clean_section(search))
            if count > 1:
                return {}, {}, f"SEARCH text occurs {count} times in {b.path}; add context lines."
            pending[b.path] = current.replace(search, replace, 1)
        return pending, originals, ""

    def apply(self, blocks: list[EditBlock], rewritable: frozenset[str] | set[str] = frozenset()) -> PatchResult:
        # Phase 1: compute every new file in memory. Nothing touches disk on error.
        pending, originals, error = self.preview(blocks, rewritable)
        if error:
            return PatchResult(ok=False, error=error)

        # Phase 2: write; on any failure restore what was already written.
        written: list[str] = []
        try:
            for rel, text in pending.items():
                self.ws.write(rel, text)
                written.append(rel)
        except OSError as exc:
            self.restore({p: originals[p] for p in written})
            return PatchResult(ok=False, error=f"Write failed: {exc}", rolled_back=True)
        created = sorted(p for p in pending if originals[p] is None)
        diffs = {p: unified_diff(p, originals[p] or "", pending[p]) for p in sorted(pending)}
        return PatchResult(ok=True, applied=len(blocks), files=sorted(pending), created=created, diffs=diffs)

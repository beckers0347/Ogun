"""SEARCH/REPLACE edit engine: exact-match only, all-or-nothing, with rollback.

Lives in core because every layer that changes files uses it: the coding loop for
user tasks and the reasoning layer for user-approved self-upgrades."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .types import PatchResult
from .workspace import Workspace, WorkspaceError

_BLOCK = re.compile(
    r"^(?P<path>[^\n]*?)\s*\n(?:```[^\n]*\n)?<{7} SEARCH[ \t]*\n(?P<search>.*?)^={7}[ \t]*\n"
    r"(?P<replace>.*?)^>{7} REPLACE[ \t]*$",
    re.DOTALL | re.MULTILINE,
)


@dataclass(frozen=True)
class EditBlock:
    path: str
    search: str
    replace: str


def parse_blocks(text: str) -> list[EditBlock]:
    blocks = []
    for m in _BLOCK.finditer(text):
        path = m.group("path").strip().strip("`*").strip()
        if path.startswith("#"):
            path = path.lstrip("#").strip()
        blocks.append(EditBlock(path, m.group("search"), m.group("replace")))
    return blocks


_FENCE = re.compile(r"^\s*```[\w+-]*\s*$")
_NUMBERED = re.compile(r"^\s*\d+\s*\|(?: |$)")
_PROSE_SUFFIXES = (".md", ".markdown", ".rst", ".txt")
EXAMPLE_PATH = "path/to/"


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


def unified_diff(path: str, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                        fromfile=f"a/{path}" if before else "/dev/null", tofile=f"b/{path}"))


class Patcher:
    def __init__(self, workspace: Workspace):
        self.ws = workspace

    def snapshot(self, paths: list[str]) -> dict[str, str | None]:
        return {p: (self.ws.read(p) if self.ws.exists(p) else None) for p in paths}

    def restore(self, snap: dict[str, str | None]) -> None:
        for rel, text in snap.items():
            path = self.ws.resolve(rel)
            if text is None:
                path.unlink(missing_ok=True)
                self._prune_empty_dirs(path.parent)
            else:
                self.ws.write(rel, text)

    def _prune_empty_dirs(self, folder) -> None:
        """Remove folders a rolled-back new file created, up to the workspace root."""
        while folder != self.ws.root and self.ws.root in folder.parents:
            try:
                folder.rmdir()  # only succeeds when empty
            except OSError:
                return
            folder = folder.parent

    def apply_text(self, text: str) -> PatchResult:
        blocks = parse_blocks(text)
        if not blocks:
            return PatchResult(ok=False, error="No SEARCH/REPLACE blocks found in the response.")
        return self.apply(blocks)

    def preview(self, blocks: list[EditBlock]) -> tuple[dict[str, str], dict[str, str | None], str]:
        """Compute every resulting file in memory without writing.

        Returns (new contents, original contents or None for new files, error). On
        error the first two are empty."""
        pending: dict[str, str] = {}
        originals: dict[str, str | None] = {}
        for b in blocks:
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
            if not clean_section(search).strip():  # create a file (a fenced empty SEARCH counts)
                if originals[b.path] is not None and current.strip():
                    return {}, {}, (f"Empty SEARCH but {b.path} already exists and has content. "
                                    "To change it, SEARCH for the exact lines to replace.")
                if not b.path.lower().endswith(_PROSE_SUFFIXES):  # a fence is never part of a code file
                    replace = clean_section(replace)
                pending[b.path] = replace
                continue
            if originals[b.path] is None and not current:  # missing, and no earlier block created it
                return {}, {}, (f"{b.path} does not exist. To create it use an empty SEARCH section; "
                                "to edit a file, use a path shown in the context.")
            count = current.count(search)
            if count == 0:
                cleaned = clean_section(search)
                if cleaned != search and cleaned.strip() and current.count(cleaned) >= 1:
                    search, replace = cleaned, clean_section(replace)
                    count = current.count(search)
            if count == 0:
                return {}, {}, _diagnose(b.path, current, clean_section(search))
            if count > 1:
                return {}, {}, f"SEARCH text occurs {count} times in {b.path}; add context lines."
            pending[b.path] = current.replace(search, replace, 1)
        return pending, originals, ""

    def apply(self, blocks: list[EditBlock]) -> PatchResult:
        # Phase 1: compute every new file in memory. Nothing touches disk on error.
        pending, originals, error = self.preview(blocks)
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

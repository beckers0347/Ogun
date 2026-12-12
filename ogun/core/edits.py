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
            try:
                exists = self.ws.exists(b.path)
            except WorkspaceError as exc:
                return {}, {}, str(exc)
            if b.path not in pending:
                originals[b.path] = self.ws.read(b.path) if exists else None
                pending[b.path] = originals[b.path] or ""
            current = pending[b.path]
            if not b.search.strip():
                if originals[b.path] is not None and current.strip():
                    return {}, {}, f"Empty SEARCH but {b.path} already has content."
                pending[b.path] = b.replace
                continue
            count = current.count(b.search)
            if count == 0:
                return {}, {}, _diagnose(b.path, current, b.search)
            if count > 1:
                return {}, {}, f"SEARCH text occurs {count} times in {b.path}; add context lines."
            pending[b.path] = current.replace(b.search, b.replace, 1)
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

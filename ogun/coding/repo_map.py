"""AST symbol and caller index for Python repositories, cached by file mtime."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from ogun.core.workspace import Workspace


@dataclass(frozen=True)
class Symbol:
    name: str  # qualified, e.g. "Class.method"
    kind: str  # "function", "class", "method"
    file: str
    line: int
    end_line: int


@dataclass(frozen=True)
class CallSite:
    file: str
    line: int
    caller: str  # enclosing qualified symbol, or "<module>"
    callee: str  # bare called name


@dataclass
class FileIndex:
    symbols: list[Symbol] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    error: str = ""


class _Visitor(ast.NodeVisitor):
    def __init__(self, rel: str):
        self.rel = rel
        self.stack: list[tuple[str, str]] = []  # (name, kind)
        self.index = FileIndex()

    def _qual(self, name: str) -> str:
        return ".".join([n for n, _ in self.stack] + [name])

    def _def(self, node: ast.AST, name: str, kind: str) -> None:
        self.index.symbols.append(Symbol(self._qual(name), kind, self.rel, node.lineno,
                                         getattr(node, "end_lineno", node.lineno) or node.lineno))
        self.stack.append((name, kind))
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._def(node, node.name, "class")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        kind = "method" if self.stack and self.stack[-1][1] == "class" else "function"
        self._def(node, node.name, kind)

    visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name:
            caller = ".".join(n for n, _ in self.stack) or "<module>"
            self.index.calls.append(CallSite(self.rel, node.lineno, caller, name))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.index.imports.add(alias.name.split(".")[-1])
            if alias.asname:
                self.index.imports.add(alias.asname)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.index.imports.add(alias.name)


class RepoMap:
    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self._cache: dict[str, tuple[float, int, FileIndex]] = {}

    def _index_file(self, path: Path) -> FileIndex:
        rel = self.ws.rel(path)
        st = path.stat()
        hit = self._cache.get(rel)
        if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
            return hit[2]
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
            visitor = _Visitor(rel)
            visitor.visit(tree)
            idx = visitor.index
        except SyntaxError as exc:
            idx = FileIndex(error=f"{rel}:{exc.lineno}: {exc.msg}")
        self._cache[rel] = (st.st_mtime, st.st_size, idx)
        return idx

    def refresh(self) -> dict[str, FileIndex]:
        seen: dict[str, FileIndex] = {}
        for path in self.ws.iter_files((".py",)):
            seen[self.ws.rel(path)] = self._index_file(path)
        for rel in set(self._cache) - set(seen):
            del self._cache[rel]
        return seen

    def find_symbols(self, query: str, exact: bool = False) -> list[Symbol]:
        q = query.lower()
        out = []
        for idx in self.refresh().values():
            for sym in idx.symbols:
                short = sym.name.rsplit(".", 1)[-1]
                if (exact and (sym.name == query or short == query)) or (not exact and q in sym.name.lower()):
                    out.append(sym)
        return sorted(out, key=lambda s: (s.file, s.line))

    def find_callers_and_impacts(self, name: str) -> dict[str, list]:
        """Call sites of ``name`` and files that import it (impact radius of a change)."""
        short = name.rsplit(".", 1)[-1]
        callers: list[CallSite] = []
        importers: list[str] = []
        for rel, idx in self.refresh().items():
            callers.extend(c for c in idx.calls if c.callee == short)
            if short in idx.imports:
                importers.append(rel)
        return {"callers": sorted(callers, key=lambda c: (c.file, c.line)), "importers": sorted(importers)}

    def syntax_errors(self) -> list[str]:
        return [idx.error for idx in self.refresh().values() if idx.error]

"""Static AST guard for Ogun's one-way layer graph:

    core  ->  reasoning  ->  coding  ->  ui / cli

Each layer lists the ogun layers it may import (an allowlist). Anything else,
including an ogun sub-package that is not registered here, is a violation.

    layer       may import
    core        core
    reasoning   core, reasoning
    coding      core, reasoning, coding
    chat        core, reasoning, chat            (reserved future sibling of coding)
    ui          core, reasoning, coding, chat, ui
    app         everything (ogun/cli.py, ogun/__main__.py, ogun/__init__.py)

Run:  python -m ogun.core.boundary_check
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PACKAGE = "ogun"
ALLOWED: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "reasoning": frozenset({"core", "reasoning"}),
    "coding": frozenset({"core", "reasoning", "coding"}),
    "chat": frozenset({"core", "reasoning", "chat"}),
    "server": frozenset({"core", "reasoning", "coding", "chat", "server"}),
    "ui": frozenset({"core", "reasoning", "coding", "chat", "server", "ui"}),
    "app": frozenset({"core", "reasoning", "coding", "chat", "server", "ui", "app"}),
}
APP_MODULES = frozenset({"cli", "__main__", "__init__"})


def _module_parts(pkg_root: Path, file: Path) -> list[str]:
    parts = list(file.relative_to(pkg_root.parent).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def layer_of(pkg_root: Path, file: Path) -> str:
    rel = file.relative_to(pkg_root).parts
    if len(rel) == 1:
        return "app" if Path(rel[0]).stem in APP_MODULES else Path(rel[0]).stem
    return rel[0]


def _target_layer(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != PACKAGE or len(parts) < 2:
        return None
    return "app" if parts[1] in APP_MODULES else parts[1]


def _resolve(node: ast.ImportFrom, module: list[str], is_pkg: bool) -> str:
    if node.level == 0:
        return node.module or ""
    base = module if is_pkg else module[:-1]
    if node.level > 1:
        base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def imported_modules(pkg_root: Path, file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    module = _module_parts(pkg_root, file)
    is_pkg = file.name == "__init__.py"
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(node, module, is_pkg)
            if target == PACKAGE:
                # "from ogun import coding" / "from .. import coding": the names are layers.
                out.extend((node.lineno, f"{PACKAGE}.{a.name}") for a in node.names)
            else:
                out.append((node.lineno, target))
    return out


def check(pkg_root: str | Path) -> list[str]:
    root = Path(pkg_root).resolve()
    violations: list[str] = []
    for file in sorted(root.rglob("*.py")):
        if "__pycache__" in file.parts:
            continue
        rel = file.relative_to(root.parent).as_posix()
        layer = layer_of(root, file)
        allowed = ALLOWED.get(layer)
        if allowed is None:
            violations.append(f"{rel}:1: layer '{layer}' is not registered in boundary_check.ALLOWED")
            continue
        reported: set[int] = set()
        for lineno, mod in imported_modules(root, file):
            target = _target_layer(mod)
            if target is not None and target not in allowed and lineno not in reported:
                reported.add(lineno)
                violations.append(f"{rel}:{lineno}: '{layer}' may not import '{mod}' (layer '{target}')")
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    problems = check(root)
    for p in problems:
        print(p)
    print("boundary check:", "FAILED" if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

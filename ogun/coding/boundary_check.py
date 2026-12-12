"""Static import guard for the layer rules:

    core   must not import coding, chat, ui or cli
    coding may import core only (among ogun packages)
    chat   must not import coding, ui or cli   (future sibling of coding)
    ui     is presentation: may import core and coding, but not cli
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

PACKAGE = "ogun"
FORBIDDEN: dict[str, frozenset[str]] = {
    "core": frozenset({"coding", "chat", "ui", "cli"}),
    "coding": frozenset({"chat", "ui", "cli"}),
    "chat": frozenset({"coding", "ui", "cli"}),
    "ui": frozenset({"cli"}),
}


def _module_name(pkg_root: Path, file: Path) -> list[str]:
    parts = list(file.relative_to(pkg_root.parent).with_suffix("").parts)
    return parts[:-1] if parts[-1] == "__init__" else parts


def _resolve(node: ast.ImportFrom, module: list[str], is_pkg: bool) -> str:
    if node.level == 0:
        return node.module or ""
    base = module if is_pkg else module[:-1]
    base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
    return ".".join(base + ([node.module] if node.module else []))


def imported_modules(pkg_root: Path, file: Path) -> list[tuple[int, str]]:
    tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    module = _module_name(pkg_root, file)
    is_pkg = file.name == "__init__.py"
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _resolve(node, module, is_pkg)
            out.append((node.lineno, target))
            # "from ogun import coding" / "from .. import coding"
            out.extend((node.lineno, f"{target}.{a.name}") for a in node.names)
    return out


def check(pkg_root: str | Path) -> list[str]:
    root = Path(pkg_root).resolve()
    violations = []
    for layer, banned in FORBIDDEN.items():
        layer_dir = root / layer
        if not layer_dir.is_dir():
            continue
        for file in sorted(layer_dir.rglob("*.py")):
            reported: set[int] = set()
            for lineno, mod in imported_modules(root, file):
                parts = mod.split(".")
                if len(parts) >= 2 and parts[0] == PACKAGE and parts[1] in banned and lineno not in reported:
                    reported.add(lineno)
                    rel = file.relative_to(root.parent).as_posix()
                    violations.append(f"{rel}:{lineno}: '{layer}' imports '{mod}'")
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

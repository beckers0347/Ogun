"""Multi-language symbol index with reference-frequency ranking.

Languages: Python, C/C++, TypeScript/JavaScript, Rust, C#, Lua.

Backends, per file, best first:
    Python      ``ast`` (exact qualified names, call sites, imports)
    others      tree-sitter via ``tree_sitter_language_pack`` (or ``tree_sitter_languages``)
                when installed, else regex extraction
Any parser error falls back to the next backend for that file only, so indexing
never crashes on odd code.

Ranking: a symbol's weight is how many *other* files reference it; a file's
weight is the sum over its symbols plus how often it is imported. A query boosts
symbols and paths whose names it mentions. ``build_ranked_context(query,
token_budget)`` renders the top files as compact signature outlines that fit
the budget, instead of whole files.
"""

from __future__ import annotations

import ast
import importlib
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ogun.core.workspace import Workspace

LANGUAGES: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".c": "cpp", ".h": "cpp", ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".ts": "typescript", ".tsx": "tsx", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".rs": "rust", ".cs": "csharp", ".lua": "lua",
    ".gd": "gdscript",
}
MAX_FILE_BYTES = 400_000
CHARS_PER_TOKEN = 3.5
_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")
_KEYWORDS = frozenset(
    "if else elif for while do switch case return break continue try catch finally throw throws new delete "
    "class struct enum union interface trait impl fn function def lambda async await yield import from export "
    "public private protected internal static const let var mut pub use mod namespace using include define "
    "true false null nil None True False self this super base void int float double char bool string str auto "
    "and or not in is as with pass raise global nonlocal local then end elseif repeat until typeof instanceof "
    "sizeof template typename virtual override sealed readonly get set where match loop ref out params unsafe "
    "extern crate type dyn move".split())


def _subtokens(text: str) -> set[str]:
    """Split snake_case, camelCase, and prose into lowercase stems (len >= 3) for lexical matching."""
    out: set[str] = set()
    for ident in _IDENT.findall(text):
        low = ident.lower()
        if len(low) >= 3 and low not in _KEYWORDS:
            out.add(low)
        for part in ident.split("_"):
            for piece in _CAMEL.findall(part):
                p = piece.lower()
                if len(p) >= 3 and p not in _KEYWORDS:
                    out.add(p)
                    if p.endswith("s") and len(p) > 4:
                        out.add(p[:-1])
    return out


@dataclass(frozen=True)
class Symbol:
    name: str  # qualified where the backend knows it, e.g. "Class.method"
    kind: str  # "function", "class", "method", "struct", "enum", "trait", ...
    file: str
    line: int
    end_line: int
    signature: str = ""


@dataclass(frozen=True)
class CallSite:
    file: str
    line: int
    caller: str  # enclosing qualified symbol, or "<module>"
    callee: str  # bare called name


@dataclass
class FileIndex:
    language: str = "python"
    symbols: list[Symbol] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    refs: Counter = field(default_factory=Counter)  # identifier -> occurrences in this file
    error: str = ""
    backend: str = "ast"


# ====================================================================== Python
class _PyVisitor(ast.NodeVisitor):
    def __init__(self, rel: str, lines: list[str]):
        self.rel = rel
        self.lines = lines
        self.stack: list[tuple[str, str]] = []
        self.index = FileIndex("python", backend="ast")

    def _qual(self, name: str) -> str:
        return ".".join([n for n, _ in self.stack] + [name])

    def _def(self, node: Any, name: str, kind: str) -> None:
        if 0 < node.lineno <= len(self.lines):
            body_first = node.body[0].lineno if getattr(node, "body", None) else node.lineno + 1
            header_end = min(len(self.lines), max(node.lineno, body_first - 1), node.lineno + 5)
            parts = [self.lines[i - 1].strip() for i in range(node.lineno, header_end + 1)]
            sig = " ".join(p for p in parts if p and not p.startswith("#"))
        else:
            sig = name
        self.index.symbols.append(Symbol(self._qual(name), kind, self.rel, node.lineno,
                                         getattr(node, "end_lineno", node.lineno) or node.lineno, sig[:160]))
        self.stack.append((name, kind))
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._def(node, node.name, "class")

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        kind = "method" if self.stack and self.stack[-1][1] == "class" else "function"
        self._def(node, node.name, kind)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name:
            caller = ".".join(n for n, _ in self.stack) or "<module>"
            self.index.calls.append(CallSite(self.rel, node.lineno, caller, name))
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self.index.refs[node.id] += 1

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.index.refs[node.attr] += 1
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.index.imports.add(alias.name.split(".")[-1])
            self.index.imports.add(alias.name)
            if alias.asname:
                self.index.imports.add(alias.asname)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            self.index.imports.add(node.module)
            self.index.imports.add(node.module.split(".")[-1])
        for alias in node.names:
            self.index.imports.add(alias.name)
            self.index.refs[alias.name] += 1


def index_python(rel: str, source: str) -> FileIndex:
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        idx = index_regex(rel, source, "python")
        idx.error = f"{rel}:{exc.lineno}: {exc.msg}"
        return idx
    visitor = _PyVisitor(rel, source.splitlines())
    visitor.visit(tree)
    return visitor.index


# ======================================================================= regex
_COMMENTS = {
    "cpp": re.compile(r"//[^\n]*|/\*.*?\*/", re.S), "typescript": re.compile(r"//[^\n]*|/\*.*?\*/", re.S),
    "tsx": re.compile(r"//[^\n]*|/\*.*?\*/", re.S), "javascript": re.compile(r"//[^\n]*|/\*.*?\*/", re.S),
    "rust": re.compile(r"//[^\n]*|/\*.*?\*/", re.S), "csharp": re.compile(r"//[^\n]*|/\*.*?\*/", re.S),
    "lua": re.compile(r"--\[\[.*?\]\]|--[^\n]*", re.S), "python": re.compile(r"#[^\n]*"),
    "gdscript": re.compile(r"#[^\n]*"),
}
_STRINGS = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`", re.S)
_CONTROL = r"(?:if|for|while|switch|catch|return|sizeof|elseif|until|foreach|using|lock|fixed|new)"
_DEFS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "cpp": [
        ("class", re.compile(r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct)\s+(?:\w+\s+)*?(\w+)\s*(?:final\s*)?[:{]", re.M)),
        ("enum", re.compile(r"^\s*enum\s+(?:class\s+)?(\w+)", re.M)),
        ("function", re.compile(rf"^\s*(?!{_CONTROL}\b)(?:[\w:<>,\*&~]+\s+)+\**&?((?:\w+::)*~?\w+)\s*\([^;{{]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?\{{", re.M)),
    ],
    "typescript": [
        ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)", re.M)),
        ("interface", re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+(\w+)", re.M)),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)", re.M)),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|\w+)\s*(?::[^=]+)?=>", re.M)),
        ("method", re.compile(rf"^\s+(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+)*(?!{_CONTROL}\b)(\w+)\s*\([^)]*\)\s*(?::\s*[^{{]+)?\{{", re.M)),
    ],
    "rust": [
        ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"\w+\"\s+)?fn\s+(\w+)", re.M)),
        ("struct", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|union|trait|type)\s+(\w+)", re.M)),
        ("impl", re.compile(r"^\s*impl(?:<[^>]*>)?\s+(?:[\w:<>]+\s+for\s+)?(\w+)", re.M)),
        ("module", re.compile(r"^\s*(?:pub\s+)?mod\s+(\w+)", re.M)),
    ],
    "csharp": [
        ("class", re.compile(r"^\s*(?:\[[^\]]*\]\s*)*(?:(?:public|private|protected|internal|static|sealed|abstract|partial|readonly)\s+)*(?:class|struct|interface|enum|record)\s+(\w+)", re.M)),
        ("method", re.compile(rf"^\s*(?:(?:public|private|protected|internal|static|virtual|override|async|sealed|abstract|extern|unsafe|new)\s+)+(?!{_CONTROL}\b)[\w<>\[\],\.\?\s]+?\s+(\w+)\s*(?:<[^>]*>)?\s*\(", re.M)),
    ],
    "lua": [
        ("function", re.compile(r"^\s*(?:local\s+)?function\s+([\w.:]+)\s*\(", re.M)),
        ("function", re.compile(r"^\s*(?:local\s+)?([\w.]+)\s*=\s*function\s*\(", re.M)),
    ],
    "gdscript": [
        ("class", re.compile(r"^\s*class_name\s+(\w+)", re.M)),
        ("class", re.compile(r"^\s*class\s+(\w+)", re.M)),
        ("signal", re.compile(r"^\s*signal\s+(\w+)", re.M)),
        ("enum", re.compile(r"^\s*enum\s+(\w+)", re.M)),
        ("function", re.compile(r"^\s*(?:static\s+)?func\s+(\w+)\s*\(", re.M)),
    ],
    "python": [
        ("class", re.compile(r"^\s*class\s+(\w+)", re.M)),
        ("function", re.compile(r"^\s*(?:async\s+)?def\s+(\w+)", re.M)),
    ],
}
_DEFS["tsx"] = _DEFS["javascript"] = _DEFS["typescript"]
_IMPORTS: dict[str, re.Pattern[str]] = {
    "cpp": re.compile(r"^\s*#\s*include\s*[\"<]([^\">]+)[\">]", re.M),
    "typescript": re.compile(r"(?:import\s[^'\"]*?from\s*|import\s*\(\s*|require\s*\(\s*|import\s+)['\"]([^'\"]+)['\"]"),
    "rust": re.compile(r"^\s*(?:pub\s+)?(?:use|mod)\s+([\w:]+)", re.M),
    "csharp": re.compile(r"^\s*using\s+(?:static\s+)?([\w.]+)\s*;", re.M),
    "lua": re.compile(r"require\s*\(?\s*['\"]([^'\"]+)['\"]"),
    "gdscript": re.compile(r"(?:(?:pre)?load\s*\(\s*['\"](?:res://)?([^'\"]+)['\"]|^\s*extends\s+(\w+))", re.M),
    "python": re.compile(r"^\s*(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", re.M),
}
_IMPORTS["tsx"] = _IMPORTS["javascript"] = _IMPORTS["typescript"]
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*(?:<[^<>()]*>)?\s*\(")
# A word right before ``name(`` makes it a declaration (``int f(int);``), unless it is one of these.
_CALL_PREFIXES = frozenset("return new await yield throw else case in and or not delete do then typeof".split())
_PREV_WORD = re.compile(r"([A-Za-z_]\w*)[\s\*&]+$")


_TS_NAMED = re.compile(r"import\s+(?:type\s+)?(?:([A-Za-z_$][\w$]*)\s*,?\s*)?(?:\{([^}]*)\}|\*\s+as\s+(\w+))?\s*from")


def collect_imports(source: str, lang: str) -> set[str]:
    """Imported module names plus, for JS/TS, the imported symbol names."""
    names: set[str] = set()
    imp = _IMPORTS.get(lang)
    if imp:
        for m in imp.finditer(source):
            names |= _import_names(next(g for g in m.groups() if g))
    if lang in ("typescript", "tsx", "javascript"):
        for m in _TS_NAMED.finditer(source):
            default, named, star = m.groups()
            names |= {n for n in (default, star) if n}
            for part in (named or "").split(","):
                part = part.strip().removeprefix("type ").strip()
                if part:
                    names.add(part.split(" as ")[0].strip())
    return names


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _import_names(spec: str) -> set[str]:
    """'./models/rig.ts' -> {'./models/rig.ts', 'rig'}; 'std::collections::HashMap' -> {..., 'HashMap'}."""
    stem = re.split(r"[/\\.:]+", spec.strip("./"))
    names = {spec}
    if stem and stem[-1]:
        names.add(stem[-1])
    if len(stem) >= 2 and stem[-1] in ("h", "hpp", "ts", "js", "lua", "rs", "cs", "tsx", "jsx"):
        names.add(stem[-2])
    return names


def index_regex(rel: str, source: str, lang: str) -> FileIndex:
    idx = FileIndex(lang, backend="regex")
    clean = _COMMENTS.get(lang, _COMMENTS["cpp"]).sub(lambda m: "\n" * m.group(0).count("\n"), source)
    clean = _STRINGS.sub(lambda m: '""' + "\n" * m.group(0).count("\n"), clean) if lang != "python" else clean
    lines = source.splitlines()
    seen: set[tuple[str, int]] = set()
    for kind, rx in _DEFS.get(lang, []):
        for m in rx.finditer(clean):
            name = m.group(1)
            line = _line_of(clean, m.start(1))
            if name in _KEYWORDS or (name, line) in seen:
                continue
            seen.add((name, line))
            sig = lines[line - 1].strip() if line <= len(lines) else name
            idx.symbols.append(Symbol(name, kind, rel, line, line, sig[:160]))
    idx.symbols.sort(key=lambda s: s.line)
    idx.imports |= collect_imports(source, lang)
    defined_lines = {(s.name.rsplit("::", 1)[-1].rsplit(".", 1)[-1], s.line) for s in idx.symbols}
    for m in _CALL.finditer(clean):
        name = m.group(1)
        line = _line_of(clean, m.start(1))
        if name in _KEYWORDS or (name, line) in defined_lines:
            continue
        line_start = clean.rfind("\n", 0, m.start(1)) + 1
        prev = _PREV_WORD.search(clean, line_start, m.start(1))
        if prev and prev.group(1) not in _CALL_PREFIXES:
            continue
        idx.calls.append(CallSite(rel, line, _enclosing(idx.symbols, line), name))
    for tok in _IDENT.findall(clean):
        if tok not in _KEYWORDS:
            idx.refs[tok] += 1
    # A definition is not a reference to itself.
    for s in idx.symbols:
        short = re.split(r"::|\.|:", s.name)[-1]
        if idx.refs.get(short):
            idx.refs[short] -= 1
    return idx


def _enclosing(symbols: list[Symbol], line: int) -> str:
    best = "<module>"
    for s in symbols:
        if s.line <= line:
            best = s.name
        else:
            break
    return best


# ================================================================= tree-sitter
_TS_DEFS: dict[str, dict[str, str]] = {
    "cpp": {"function_definition": "function", "class_specifier": "class", "struct_specifier": "struct",
            "enum_specifier": "enum", "namespace_definition": "namespace"},
    "typescript": {"function_declaration": "function", "class_declaration": "class", "method_definition": "method",
                   "interface_declaration": "interface", "type_alias_declaration": "type",
                   "enum_declaration": "enum", "abstract_class_declaration": "class"},
    "rust": {"function_item": "function", "struct_item": "struct", "enum_item": "enum", "trait_item": "trait",
             "impl_item": "impl", "mod_item": "module"},
    "csharp": {"class_declaration": "class", "struct_declaration": "struct", "interface_declaration": "interface",
               "enum_declaration": "enum", "method_declaration": "method", "record_declaration": "class",
               "constructor_declaration": "method"},
    "lua": {"function_declaration": "function", "local_function": "function", "function_definition_statement": "function"},
    "python": {"function_definition": "function", "class_definition": "class"},
}
_TS_DEFS["tsx"] = _TS_DEFS["javascript"] = _TS_DEFS["typescript"]
_TS_CALLS = frozenset({"call_expression", "invocation_expression", "function_call", "call", "macro_invocation",
                       "new_expression", "object_creation_expression"})
_TS_FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "function", "generator_function"})
_TS_IDENTS = frozenset({"identifier", "type_identifier", "field_identifier", "property_identifier"})


TS_LANGUAGES = ("cpp", "typescript", "tsx", "javascript", "rust", "csharp", "lua")
_PACK: Any = None


def _ts_pack() -> Any | None:
    """tree_sitter_language_pack >= 2 (grammars are downloaded on demand into a cache)."""
    global _PACK
    if _PACK is None:
        try:
            import tree_sitter_language_pack as tslp

            cache = os.environ.get("OGUN_TS_CACHE")
            _PACK = tslp.pack_with_config(tslp.PackConfig(cache_dir=cache) if cache else None)
        except Exception:  # noqa: BLE001 - not installed, or an incompatible version
            _PACK = False
    return _PACK or None


def _ts_get_parser(lang: str) -> Any | None:
    """A tree-sitter parser for ``lang`` or None. Never touches the network: bundled
    grammars (tree_sitter_languages, tree_sitter_language_pack < 2) or grammars already
    in the language pack's cache. ``fetch_grammars()`` downloads them on request."""
    for module in ("tree_sitter_language_pack", "tree_sitter_languages"):
        try:
            mod = importlib.import_module(module)
        except ImportError:
            continue
        get_parser = getattr(mod, "get_parser", None)
        if get_parser is not None:
            try:
                return get_parser(lang)
            except Exception:  # noqa: BLE001 - missing grammar or ABI mismatch
                continue
    pack = _ts_pack()
    if pack is None:
        return None
    try:
        from tree_sitter import Parser

        return Parser(pack.language_cache_only(lang))
    except Exception:  # noqa: BLE001 - grammar not cached yet, or ABI mismatch
        return None


def fetch_grammars(languages: Sequence[str] = TS_LANGUAGES) -> list[str]:
    """Download tree-sitter grammars (network). Only called when the user asks for it."""
    pack = _ts_pack()
    if pack is None:
        raise RuntimeError("tree-sitter-language-pack is not installed: pip install tree-sitter-language-pack")
    pack.download(list(languages))
    return sorted(set(pack.downloaded_languages()) & set(languages))


def _node_text(node: Any, source: bytes) -> str:
    text = getattr(node, "text", None)
    if isinstance(text, (bytes, bytearray)):
        return text.decode("utf-8", "replace")
    return source[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _ts_name(node: Any, source: bytes) -> str | None:
    named = node.child_by_field_name("name") if hasattr(node, "child_by_field_name") else None
    if named is None and node.type == "impl_item":
        named = node.child_by_field_name("type")
    if named is None and node.type == "function_definition":  # C/C++: declarator -> ... -> identifier
        decl = node.child_by_field_name("declarator")
        while decl is not None and decl.type not in ("identifier", "field_identifier", "qualified_identifier",
                                                    "destructor_name", "operator_name"):
            decl = decl.child_by_field_name("declarator")
        named = decl
    if named is None:
        for child in node.children:
            if child.type in _TS_IDENTS or child.type in ("name", "dot_index_expression", "method_index_expression"):
                named = child
                break
    return _node_text(named, source) if named is not None else None


def index_tree_sitter(rel: str, source: str, lang: str, parser: Any) -> FileIndex:
    data = source.encode("utf-8")
    tree = parser.parse(data)
    idx = FileIndex(lang, backend="tree-sitter")
    defs = _TS_DEFS.get(lang, {})
    lines = source.splitlines()
    todo: list[Any] = [tree.root_node]
    while todo:
        node = todo.pop()
        kind = defs.get(node.type)
        if kind:
            name = _ts_name(node, data)
            if name and name not in _KEYWORDS:
                line = node.start_point[0] + 1
                sig = lines[line - 1].strip() if line <= len(lines) else name
                idx.symbols.append(Symbol(name, kind, rel, line, node.end_point[0] + 1, sig[:160]))
        elif node.type == "variable_declarator":  # const f = (...) => ... / function () {...}
            value = node.child_by_field_name("value")
            name_node = node.child_by_field_name("name")
            if value is not None and name_node is not None and value.type in _TS_FUNCTION_VALUES:
                line = node.start_point[0] + 1
                sig = lines[line - 1].strip() if line <= len(lines) else ""
                idx.symbols.append(Symbol(_node_text(name_node, data), "function", rel, line,
                                          node.end_point[0] + 1, sig[:160]))
        elif node.type == "token_tree":  # Rust macro arguments are not parsed: scan them as text
            text = _node_text(node, data)
            base = node.start_point[0] + 1
            for m in _CALL.finditer(text):
                if m.group(1) not in _KEYWORDS:
                    idx.calls.append(CallSite(rel, base + text.count("\n", 0, m.start()), "<module>", m.group(1)))
        if node.type in _TS_CALLS:
            fn = node.child_by_field_name("function") or node.child_by_field_name("name") \
                or node.child_by_field_name("macro") or node.child_by_field_name("type")
            if fn is not None:
                callee = re.split(r"::|\.|->|:", _node_text(fn, data))[-1].strip()
                if callee and _IDENT.fullmatch(callee):
                    idx.calls.append(CallSite(rel, node.start_point[0] + 1, "<module>", callee))
        elif node.type in _TS_IDENTS:
            tok = _node_text(node, data)
            if tok not in _KEYWORDS:
                idx.refs[tok] += 1
        todo.extend(reversed(node.children))
    idx.symbols.sort(key=lambda s: s.line)
    for site_i, site in enumerate(idx.calls):
        idx.calls[site_i] = CallSite(site.file, site.line, _enclosing(idx.symbols, site.line), site.callee)
    for s in idx.symbols:
        short = re.split(r"::|\.|:", s.name)[-1]
        if idx.refs.get(short):
            idx.refs[short] -= 1
    idx.imports |= collect_imports(source, lang)
    return idx


def _is_test_path(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return (rel.startswith(("tests/", "test/")) or "/tests/" in rel or name.startswith("test_")
            or name.endswith(("_test.py", ".test.ts", ".test.js", ".spec.ts", ".spec.js")))


# ===================================================================== RepoMap
@dataclass(frozen=True)
class RankedFile:
    file: str
    score: float
    symbols: list[Symbol]


class RepoMap:
    def __init__(self, workspace: Workspace, use_tree_sitter: bool = True):
        self.ws = workspace
        self.use_tree_sitter = use_tree_sitter
        self._cache: dict[str, tuple[float, int, FileIndex]] = {}
        self._parsers: dict[str, Any | None] = {}

    def _parser(self, lang: str) -> Any | None:
        if not self.use_tree_sitter or lang == "python":
            return None
        if lang not in self._parsers:
            self._parsers[lang] = _ts_get_parser(lang)
        return self._parsers[lang]

    def _index_file(self, path: Path, lang: str) -> FileIndex:
        rel = self.ws.rel(path)
        st = path.stat()
        hit = self._cache.get(rel)
        if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2]
        if st.st_size > MAX_FILE_BYTES:
            idx = FileIndex(lang, error=f"{rel}: skipped (larger than {MAX_FILE_BYTES} bytes)", backend="skipped")
        else:
            source = path.read_text(encoding="utf-8", errors="replace")
            idx = None
            if lang == "python":
                idx = index_python(rel, source)
            else:
                parser = self._parser(lang)
                if parser is not None:
                    try:
                        idx = index_tree_sitter(rel, source, lang, parser)
                    except Exception:  # noqa: BLE001 - grammar/ABI trouble: fall back to regex
                        idx = None
                if idx is None:
                    idx = index_regex(rel, source, lang)
        self._cache[rel] = (st.st_mtime_ns, st.st_size, idx)
        return idx

    def refresh(self) -> dict[str, FileIndex]:
        seen: dict[str, FileIndex] = {}
        for path in self.ws.iter_files(tuple(LANGUAGES)):
            lang = LANGUAGES.get(path.suffix.lower())
            if lang:
                seen[self.ws.rel(path)] = self._index_file(path, lang)
        for rel in set(self._cache) - set(seen):
            del self._cache[rel]
        return seen

    # ------------------------------------------------------------- queries
    def find_symbols(self, query: str, exact: bool = False,
                     files: dict[str, FileIndex] | None = None) -> list[Symbol]:
        q = query.lower()
        out = []
        index_map = files if files is not None else self.refresh()
        for idx in index_map.values():
            for sym in idx.symbols:
                short = re.split(r"::|\.|:", sym.name)[-1]
                if (exact and (sym.name == query or short == query)) or (not exact and q in sym.name.lower()):
                    out.append(sym)
        return sorted(out, key=lambda s: (s.file, s.line))

    def find_callers_and_impacts(self, name: str,
                                 files: dict[str, FileIndex] | None = None) -> dict[str, list]:
        """Call sites of ``name`` and files that import it (impact radius of a change)."""
        short = re.split(r"::|\.|:", name)[-1]
        callers: list[CallSite] = []
        importers: list[str] = []
        index_map = files if files is not None else self.refresh()
        for rel, idx in index_map.items():
            callers.extend(c for c in idx.calls if c.callee == short)
            if short in idx.imports:
                importers.append(rel)
        return {"callers": sorted(callers, key=lambda c: (c.file, c.line)), "importers": sorted(importers)}

    def syntax_errors(self) -> list[str]:
        return [idx.error for idx in self.refresh().values() if idx.error and idx.backend != "skipped"]

    # ------------------------------------------------------------- ranking
    def pagerank_scores(
        self,
        files: dict[str, FileIndex],
        personalization: dict[str, float],
        damping: float = 0.85,
        iterations: int = 20,
        idf_dampen_hubs: bool = False,
    ) -> dict[str, float]:
        """Personalized PageRank over the file symbol-reference and import graph."""
        nodes = list(files)
        if not nodes:
            return {}
        defined_in: dict[str, set[str]] = defaultdict(set)
        stem_to_files: dict[str, set[str]] = defaultdict(set)
        for rel, idx in files.items():
            p_obj = Path(rel)
            stem = p_obj.stem
            stem_to_files[stem].add(rel)
            stem_to_files[rel.rsplit(".", 1)[0].replace("/", ".")].add(rel)
            if stem in ("__init__", "index", "mod") and p_obj.parent.name:
                stem_to_files[p_obj.parent.name].add(rel)
                stem_to_files[p_obj.parent.as_posix().replace("/", ".")].add(rel)
            for s in idx.symbols:
                defined_in[re.split(r"::|\.|:", s.name)[-1]].add(rel)

        # Count distinct files referencing each target so seeded walks can IDF-downweight universal hubs (e.g. logger).
        referrers: dict[str, set[str]] = defaultdict(set)
        raw_edges: list[tuple[str, str, float]] = []
        for src, idx in files.items():
            for imp in idx.imports:
                for dst in stem_to_files.get(imp, ()):
                    if dst != src:
                        referrers[dst].add(src)
                        raw_edges.append((src, dst, 2.0))
            for tok, count in idx.refs.items():
                owners = defined_in.get(tok)
                if not owners or src in owners:
                    continue
                w = min(count, 5) * 0.5 / len(owners)
                for dst in owners:
                    referrers[dst].add(src)
                    raw_edges.append((src, dst, w))

        edges: dict[str, dict[str, float]] = {rel: defaultdict(float) for rel in nodes}
        for src, dst, w in raw_edges:
            if idf_dampen_hubs:
                deg = len(referrers[dst])
                w_fwd = w / (1.0 + math.log(1.0 + deg) ** 2)
                w_rev = (w * 0.45) / (1.0 + math.log(1.0 + len(referrers[src])) ** 2)
            else:
                w_fwd = w
                w_rev = w * 0.35
            edges[src][dst] += w_fwd
            edges[dst][src] += w_rev

        # Normalize personalization vector
        total_p = sum(max(0.0, personalization.get(n, 0.0)) for n in nodes)
        if total_p <= 0:
            p = {n: 1.0 / len(nodes) for n in nodes}
        else:
            p = {n: max(0.0, personalization.get(n, 0.0)) / total_p for n in nodes}

        ranks = dict(p)
        for _ in range(iterations):
            nxt = {n: (1.0 - damping) * p[n] for n in nodes}
            dangling = 0.0
            for src in nodes:
                out = edges[src]
                out_sum = sum(out.values())
                if out_sum <= 0:
                    dangling += ranks[src]
                else:
                    share = damping * ranks[src] / out_sum
                    for dst, w in out.items():
                        nxt[dst] += share * w
            if dangling > 0:
                for n in nodes:
                    nxt[n] += damping * dangling * p[n]
            ranks = nxt
        return ranks

    def ego_subgraph(self, seeds: Sequence[str], hops: int = 2, max_files: int = 8) -> list[str]:
        """RepoGraph k-hop dependency & caller ego-graph around seed files."""
        files = self.refresh()
        if not files or not seeds:
            return []
        defined_in: dict[str, set[str]] = defaultdict(set)
        stem_to_files: dict[str, set[str]] = defaultdict(set)
        for rel, idx in files.items():
            p_obj = Path(rel)
            stem = p_obj.stem
            stem_to_files[stem].add(rel)
            stem_to_files[rel.rsplit(".", 1)[0].replace("/", ".")].add(rel)
            if stem in ("__init__", "index", "mod") and p_obj.parent.name:
                stem_to_files[p_obj.parent.name].add(rel)
                stem_to_files[p_obj.parent.as_posix().replace("/", ".")].add(rel)
            for s in idx.symbols:
                defined_in[re.split(r"::|\.|:", s.name)[-1]].add(rel)
        neighbors: dict[str, set[str]] = defaultdict(set)
        in_deg: Counter = Counter()
        for src, idx in files.items():
            targets: set[str] = set()
            for imp in idx.imports:
                targets |= stem_to_files.get(imp, set())
            for tok in idx.refs:
                targets |= defined_in.get(tok, set())
            targets.discard(src)
            for dst in targets:
                neighbors[src].add(dst)
                neighbors[dst].add(src)
                in_deg[dst] += 1
        hub_cutoff = max(4, int(len(files) * 0.4))
        ordered: list[str] = []
        visited: set[str] = set()
        frontier = [s for s in seeds if s in files]
        for s in frontier:
            if s not in visited:
                visited.add(s)
                ordered.append(s)
        for _ in range(max(1, hops)):
            nxt: list[str] = []
            for cur in frontier:
                # Prefer specific domain neighbors over universal hubs (e.g. logger)
                cands = sorted(neighbors.get(cur, ()), key=lambda f: (in_deg[f] >= hub_cutoff, in_deg[f], f))
                for nb in cands:
                    if nb not in visited:
                        visited.add(nb)
                        ordered.append(nb)
                        nxt.append(nb)
                        if len(ordered) >= max_files:
                            return ordered
            frontier = nxt
            if not frontier:
                break
        return ordered[:max_files]

    def rank(self, query: str = "", limit: int | None = None,
             focus_files: Sequence[str] = ()) -> list[RankedFile]:
        files = self.refresh()
        if not files:
            return []
        q_tokens = _subtokens(query)
        q_paths = {p.replace("\\", "/") for p in re.findall(r"[\w./\\-]+\.\w{1,4}", query)}
        focus_set = {f.replace("\\", "/").lstrip("./") for f in focus_files}

        # Build personalization seeds from focus_files, query paths, and BM25-style subtoken symbol/path matches.
        pers: dict[str, float] = {}
        seeded = False
        for rel, idx in files.items():
            stem = Path(rel).stem.lower()
            w = 0.0
            if rel in focus_set or any(rel == f or rel.endswith("/" + f) for f in focus_set):
                w += 12.0
            if rel in q_paths or any(rel == p or rel.endswith("/" + p) for p in q_paths):
                w += 10.0
            path_toks = _subtokens(rel)
            stem_hits = len(path_toks & q_tokens)
            if stem in q_tokens:
                w += 5.0
            elif stem_hits:
                w += 3.5 * stem_hits
            sym_w = 0.0
            for s in idx.symbols:
                short = re.split(r"::|\.|:", s.name)[-1].lower()
                if short in q_tokens:
                    sym_w += 4.0
                else:
                    sym_hits = len(_subtokens(short) & q_tokens)
                    if sym_hits:
                        sym_w += 2.0 * sym_hits
            if sym_w > 0:
                w += sym_w / (1.0 + 0.05 * len(idx.symbols))
            if w > 0:
                seeded = True
            pers[rel] = w

        if seeded:
            pr = self.pagerank_scores(files, pers, damping=0.60, iterations=20, idf_dampen_hubs=True)
        else:
            pr = self.pagerank_scores(files, {rel: 1.0 for rel in files}, damping=0.85, iterations=20)
        max_pr = max(pr.values()) or 1.0

        ranked: list[RankedFile] = []
        for rel, idx in files.items():
            stem = Path(rel).stem.lower()
            # Personalized PageRank carries the graph-propagated structural & seed relevance (0..100).
            score = 100.0 * (pr.get(rel, 0.0) / max_pr)
            if not seeded:
                # Without a query, preserve structural centrality via importer count.
                importers = sum(1 for other, o in files.items() if other != rel and (stem in o.imports or rel in o.imports))
                score += 1.5 * importers
            if _is_test_path(rel):
                score *= 0.5  # tests explain usage but rarely carry the architecture
            ranked.append(RankedFile(rel, round(score, 3), idx.symbols))
        ranked.sort(key=lambda r: (-r.score, r.file))
        return ranked[:limit] if limit else ranked

    def build_ranked_context(self, query: str = "", token_budget: int = 1024,
                             focus_files: Sequence[str] = ()) -> str:
        """Signature outlines of the highest-ranked files that fit ``token_budget``."""
        budget = int(token_budget * CHARS_PER_TOKEN)
        q_tokens = _subtokens(query)
        parts: list[str] = []
        used = 0
        for rf in self.rank(query, focus_files=focus_files):
            if not rf.symbols and rf.score <= 0:
                continue
            syms = list(rf.symbols)
            if len(syms) > 25 and q_tokens:
                matched = [s for s in syms if _subtokens(s.name) & q_tokens]
                rest = [s for s in syms if s not in matched]
                shown = sorted((matched + rest)[:25], key=lambda s: s.line)
            else:
                shown = syms[:25]
            body = "\n".join(f"  {s.line:>4}: {s.signature or s.name}" for s in shown)
            more = f"\n  ... {len(syms) - len(shown)} more" if len(syms) > len(shown) else ""
            block = f"{rf.file}  (rank {rf.score:g})\n{body}{more}" if body else f"{rf.file}  (rank {rf.score:g})"
            if used + len(block) + 1 > budget:
                if not parts:  # always show at least a trimmed top file
                    parts.append(block[: max(0, budget - 20)] + "\n  ...")
                break
            parts.append(block)
            used += len(block) + 1
        return "\n".join(parts)

    def languages(self) -> Counter:
        return Counter(idx.language for idx in self.refresh().values())

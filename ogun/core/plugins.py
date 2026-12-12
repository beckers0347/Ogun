"""Drop-in Python plugins.

Layout::

    plugins/<plugin_name>/plugin.json   manifest (read at startup)
    plugins/<plugin_name>/plugin.py     code (imported only when a tool is first used)

Tools are functions marked with ``@ogun_tool``, either at module level or as
methods of a ``PluginBase`` subclass. A tool that declares a ``ctx`` parameter
receives a ``ToolContext`` whose workspace confines file access to the project.
Every call is validated against the tool's input schema and wrapped so a plugin
error comes back as a ``ToolResult`` instead of crashing the host.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from .workspace import Workspace

MANIFEST = "plugin.json"
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list, tuple), "object": (dict,), "null": (type(None),),
}


class PluginError(RuntimeError):
    pass


# --------------------------------------------------------------------- contract
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None = None


def ogun_tool(name: str | None = None, description: str = "", input_schema: dict[str, Any] | None = None,
              output_schema: dict[str, Any] | None = None) -> Callable[[Callable], Callable]:
    """Mark a function (or PluginBase method) as a tool.

    ``input_schema`` is a JSON Schema object. When omitted it is derived from the
    signature: every parameter except ``self``/``ctx`` becomes a property, and
    parameters without defaults are required.
    """
    def wrap(fn: Callable) -> Callable:
        fn.__ogun_tool__ = ToolSpec(name or fn.__name__, description or (inspect.getdoc(fn) or "").split("\n")[0],
                                    input_schema or _schema_from_signature(fn), output_schema)
        return fn
    return wrap


_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _schema_from_signature(fn: Callable) -> dict[str, Any]:
    props: dict[str, Any] = {}
    required: list[str] = []
    for p in inspect.signature(fn).parameters.values():
        if p.name in ("self", "ctx") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = p.annotation
        if isinstance(ann, str):
            ann = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict}.get(ann)
        props[p.name] = {"type": _PY_TO_JSON[ann]} if ann in _PY_TO_JSON else {}
        if p.default is p.empty:
            required.append(p.name)
    return {"type": "object", "properties": props, "required": required}


@dataclass
class ToolContext:
    workspace: Workspace
    plugin_dir: Path
    settings: dict[str, Any] = field(default_factory=dict)

    def read(self, rel: str) -> str:
        return self.workspace.read(rel)

    def write(self, rel: str, text: str) -> None:
        self.workspace.write(rel, text)


class PluginBase:
    """Optional class contract. Subclass it in plugin.py; one instance is created
    on load. Mark tools with ``@ogun_tool``."""

    name: str = ""

    def setup(self, ctx: ToolContext) -> None:
        """Called once after load."""

    def teardown(self) -> None:
        """Called on registry shutdown."""


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str = ""

    def to_text(self) -> str:
        if not self.ok:
            return f"error: {self.error}"
        return self.output if isinstance(self.output, str) else json.dumps(self.output, default=str)


# ------------------------------------------------------------------- validation
def validate(value: Any, schema: dict[str, Any], path: str = "input") -> list[str]:
    """A small JSON Schema subset: type, properties, required, items, enum,
    additionalProperties=false. Enough to stop malformed model tool calls."""
    if not schema:
        return []
    errors: list[str] = []
    typ = schema.get("type")
    if typ:
        types = typ if isinstance(typ, list) else [typ]
        allowed = tuple(t for name in types for t in _JSON_TYPES.get(name, ()))
        bool_bad = isinstance(value, bool) and "boolean" not in types
        if allowed and (not isinstance(value, allowed) or bool_bad):
            return [f"{path}: expected {'/'.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: required")
        for key, sub in value.items():
            if key in props:
                errors.extend(validate(sub, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: unexpected property")
    if isinstance(value, (list, tuple)) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


# --------------------------------------------------------------------- registry
@dataclass
class PluginManifest:
    name: str
    version: str
    description: str
    path: Path
    entry: str = "plugin.py"
    enabled: bool = True
    settings: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, folder: Path) -> PluginManifest:
        raw = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        name = raw.get("name") or folder.name
        if not _NAME.match(name):
            raise PluginError(f"{folder}: plugin name must match {_NAME.pattern}")
        entry = raw.get("entry", "plugin.py")
        if Path(entry).is_absolute() or ".." in Path(entry).parts:
            raise PluginError(f"{folder}: entry must be a file inside the plugin folder")
        return cls(name, str(raw.get("version", "0.0.0")), raw.get("description", ""), folder, entry,
                   bool(raw.get("enabled", True)), dict(raw.get("settings", {})))


@dataclass
class LoadedTool:
    plugin: str
    spec: ToolSpec
    fn: Callable[..., Any]
    wants_ctx: bool

    @property
    def qualified_name(self) -> str:
        return f"plugin__{self.plugin}__{self.spec.name}"


class PluginRegistry:
    def __init__(self, roots: list[str | Path], workspace: Workspace | None = None):
        self.roots = [Path(r) for r in roots]
        self.workspace = workspace or Workspace(Path.cwd())
        self.manifests: dict[str, PluginManifest] = {}
        self.errors: dict[str, str] = {}
        self._tools: dict[str, dict[str, LoadedTool]] = {}  # plugin -> tool -> LoadedTool
        self._instances: dict[str, PluginBase] = {}
        self.discover()

    def discover(self) -> None:
        """Read manifests only. No plugin code runs here."""
        self.manifests.clear()
        self.errors.clear()
        for root in self.roots:
            if not root.is_dir():
                continue
            for folder in sorted(p for p in root.iterdir() if p.is_dir() and (p / MANIFEST).is_file()):
                try:
                    m = PluginManifest.load(folder)
                except (OSError, ValueError, PluginError) as exc:
                    self.errors[folder.name] = str(exc)
                    continue
                if m.name in self.manifests:
                    self.errors[m.name] = f"duplicate plugin name (also in {self.manifests[m.name].path})"
                    continue
                self.manifests[m.name] = m

    @property
    def names(self) -> list[str]:
        return sorted(n for n, m in self.manifests.items() if m.enabled)

    def loaded(self) -> list[str]:
        return sorted(self._tools)

    def _import(self, m: PluginManifest) -> ModuleType:
        entry = (m.path / m.entry).resolve()
        if m.path.resolve() not in entry.parents or not entry.is_file():
            raise PluginError(f"plugin '{m.name}': entry file not found: {m.entry}")
        mod_name = f"ogun_plugin_{m.name}"
        spec = importlib.util.spec_from_file_location(mod_name, entry)
        if spec is None or spec.loader is None:
            raise PluginError(f"plugin '{m.name}': cannot import {entry}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(mod_name, None)
            raise PluginError(f"plugin '{m.name}' failed to import: {type(exc).__name__}: {exc}") from exc
        return module

    def load(self, plugin: str) -> dict[str, LoadedTool]:
        if plugin in self._tools:
            return self._tools[plugin]
        m = self.manifests.get(plugin)
        if m is None or not m.enabled:
            raise PluginError(f"unknown or disabled plugin '{plugin}'")
        module = self._import(m)
        ctx = self._context(m)
        tools: dict[str, LoadedTool] = {}

        def collect(obj: Any) -> None:
            for _, member in inspect.getmembers(obj, callable):
                spec = getattr(member, "__ogun_tool__", None)
                if isinstance(spec, ToolSpec):
                    if spec.name in tools:
                        raise PluginError(f"plugin '{plugin}': duplicate tool '{spec.name}'")
                    wants = "ctx" in inspect.signature(member).parameters
                    tools[spec.name] = LoadedTool(plugin, spec, member, wants)

        collect(module)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if issubclass(cls, PluginBase) and cls is not PluginBase and cls.__module__ == module.__name__:
                try:
                    inst = cls()
                    inst.setup(ctx)
                except Exception as exc:
                    raise PluginError(f"plugin '{plugin}': {cls.__name__}.setup failed: {exc}") from exc
                self._instances[f"{plugin}.{cls.__name__}"] = inst
                collect(inst)
        self._tools[plugin] = tools
        return tools

    def _context(self, m: PluginManifest) -> ToolContext:
        return ToolContext(self.workspace, m.path, dict(m.settings))

    def tools(self, plugin: str) -> list[ToolSpec]:
        return [t.spec for t in self.load(plugin).values()]

    def call(self, plugin: str, tool: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        args = dict(arguments or {})
        try:
            loaded = self.load(plugin).get(tool)
        except PluginError as exc:
            return ToolResult(False, error=str(exc))
        if loaded is None:
            return ToolResult(False, error=f"plugin '{plugin}' has no tool '{tool}'")
        problems = validate(args, loaded.spec.input_schema)
        if problems:
            return ToolResult(False, error="invalid arguments: " + "; ".join(problems))
        try:
            if loaded.wants_ctx:
                args["ctx"] = self._context(self.manifests[plugin])
            out = loaded.fn(**args)
        except Exception as exc:  # noqa: BLE001 - plugin code is untrusted for stability
            tb = traceback.extract_tb(exc.__traceback__)
            where = f" ({Path(tb[-1].filename).name}:{tb[-1].lineno})" if tb else ""
            return ToolResult(False, error=f"{type(exc).__name__}: {exc}{where}")
        if loaded.spec.output_schema:
            problems = validate(out, loaded.spec.output_schema, "output")
            if problems:
                return ToolResult(False, error="tool returned invalid output: " + "; ".join(problems))
        return ToolResult(True, out)

    def call_qualified(self, qualified: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        try:
            _prefix, plugin, tool = qualified.split("__", 2)
        except ValueError:
            return ToolResult(False, error=f"not a qualified plugin tool name: {qualified}")
        return self.call(plugin, tool, arguments)

    def shutdown_all(self) -> None:
        for inst in self._instances.values():
            try:
                inst.teardown()
            except Exception:  # noqa: BLE001, S110 - teardown errors must not block exit
                pass
        self._instances.clear()
        self._tools.clear()
        for name in list(sys.modules):
            if name.startswith("ogun_plugin_"):
                del sys.modules[name]

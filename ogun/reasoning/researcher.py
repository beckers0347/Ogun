"""Probe the local machine and pick a working implementation path for every subsystem.

Every subsystem gets a concrete choice: an installed library, a standard-library
module, an installed executable, or a zero-dependency fallback that Ogun can
write itself. A missing library is therefore never a reason to say no; at most
it becomes an ``install_hint`` for a better option.

Registries are queried without starting anything: MCP servers are listed from
config, plugins from manifests and skills from headers. ``query_mcp_tools=True``
explicitly opts in to starting MCP servers to list their tools.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ogun.core.mcp import MCPError, MCPRegistry
from ogun.core.plugins import PluginRegistry
from ogun.core.skills import SkillRegistry
from ogun.core.workspace import Workspace

from .schema import LibraryChoice, ProjectSpecification, ResearchBrief, Subsystem


@dataclass(frozen=True)
class Option:
    name: str          # display name
    kind: str          # "package", "stdlib" or "executable"
    probe: str         # distribution name, module name or executable name
    pip: str = ""      # install name when kind == "package"


@dataclass(frozen=True)
class Capability:
    pattern: re.Pattern[str]
    options: tuple[Option, ...]  # in order of preference
    fallback: str                 # zero-dependency path Ogun can always build


def _p(name: str, pip: str | None = None) -> Option:
    return Option(name, "package", name.lower(), pip or name)


def _s(module: str) -> Option:
    return Option(module, "stdlib", module)


def _x(exe: str) -> Option:
    return Option(exe, "executable", exe)


CATALOG: tuple[Capability, ...] = (
    Capability(re.compile(r"\b(3d|mesh|model(l)?ing|geometry|polygon|sculpt)", re.I),
               (_p("trimesh"), _p("numpy-stl"), _p("open3d"), _x("blender"), _p("numpy")),
               "pure-Python mesh (vertex/face lists) with OBJ and glTF 2.0 writers via json/struct"),
    Capability(re.compile(r"\b(rig|rigging|skeleton|bone|skin(ning)?|armature)", re.I),
               (_p("pygltflib"), _p("numpy"), _x("blender")),
               "joint hierarchy with 4x4 matrices and linear-blend skin weights, exported as glTF skins"),
    Capability(re.compile(r"\b(animat\w*|keyframe|motion|tween)", re.I),
               (_p("numpy"), _p("scipy"), _p("pygltflib")),
               "keyframe tracks with linear and quaternion slerp interpolation, glTF animation channels"),
    Capability(re.compile(r"\b(gui|window|desktop|interface|editor|viewport)", re.I),
               (_p("PySide6"), _p("PyQt6"), _s("tkinter")),
               "tkinter (standard library) windows and canvas"),
    Capability(re.compile(r"\b(render\w*|draw\w*|canvas|opengl|graphics)", re.I),
               (_p("moderngl"), _p("PyOpenGL"), _p("pygame"), _p("Pillow")),
               "software rasterizer writing PNG via zlib/struct"),
    Capability(re.compile(r"\b(image|png|jpe?g|texture|sprite|photo)", re.I),
               (_p("Pillow"), _p("opencv-python"), _p("imageio")),
               "PNG read/write with zlib and struct"),
    Capability(re.compile(r"\b(audio|sound|wav|music)", re.I),
               (_p("soundfile"), _p("numpy"), _s("wave")),
               "wave + array modules from the standard library"),
    Capability(re.compile(r"\b(game|physics|sprite)", re.I),
               (_p("pygame"), _p("arcade"), _s("tkinter")),
               "tkinter canvas game loop with fixed-timestep physics"),
    Capability(re.compile(r"\b(web|http|api|server|endpoint|rest)", re.I),
               (_p("fastapi"), _p("flask"), _s("http.server")),
               "http.server + json from the standard library"),
    Capability(re.compile(r"\b(database|sql|store|storage|persist\w*)", re.I),
               (_s("sqlite3"), _s("json")), "sqlite3 (standard library)"),
    Capability(re.compile(r"\b(csv|table|dataframe|spreadsheet|data analysis)", re.I),
               (_p("pandas"), _p("polars"), _s("csv")), "csv + statistics modules"),
    Capability(re.compile(r"\b(plot|chart|graph|visuali[sz]\w*)", re.I),
               (_p("matplotlib"), _p("plotly")), "SVG writer from the standard library"),
    Capability(re.compile(r"\b(machine learning|neural|train\w*|ml model|classif\w*)", re.I),
               (_p("torch"), _p("scikit-learn"), _p("numpy")),
               "small pure-Python models (linear/logistic regression with gradient descent)"),
    Capability(re.compile(r"\b(math|matrix|vector|linear algebra|numeric\w*)", re.I),
               (_p("numpy"), _s("math")), "math + list-based vectors and matrices"),
    Capability(re.compile(r"\b(cli|command.line|terminal|argument)", re.I),
               (_s("argparse"),), "argparse (standard library)"),
    Capability(re.compile(r"\b(test\w*|verif\w*)", re.I),
               (_p("pytest"), _s("unittest")), "unittest (standard library)"),
    Capability(re.compile(r"\b(config\w*|settings|json|yaml|toml)", re.I),
               (_s("json"), _s("tomllib"), _p("PyYAML")), "json / tomllib (standard library)"),
)
# File formats imply a library: "stored in todo.json" means json, whatever is installed.
FORMAT_LIBRARIES: dict[str, str] = {
    "json": "json", "yaml": "PyYAML", "yml": "PyYAML", "toml": "tomllib", "csv": "csv",
    "db": "sqlite3", "sqlite": "sqlite3", "sqlite3": "sqlite3", "wav": "wave",
}
# Other ways people name a catalog option.
ALIASES: dict[str, str] = {"yaml": "PyYAML", "pyyaml": "PyYAML", "sqlite": "sqlite3", "qt": "PySide6",
                           "pyside": "PySide6", "opencv": "opencv-python", "pillow": "Pillow", "pil": "Pillow",
                           "sklearn": "scikit-learn", "pytorch": "torch"}
_FILE_EXT = re.compile(r"\b[\w-]+\.(\w{2,7})\b")


def requested_options(request: str) -> list[str]:
    """Catalog options the user named, directly ("use flask"), by alias ("yaml") or through a
    file format ("stored in todo.json"). These override the researcher's own preference."""
    names = {o.name for c in CATALOG for o in c.options}
    lower = {n.lower(): n for n in names}
    found: list[str] = []
    for word in re.findall(r"[A-Za-z][\w.+-]*", request):
        key = word.lower().rstrip(".")
        name = lower.get(key) or ALIASES.get(key)
        if name and name not in found:
            found.append(name)
    for ext in _FILE_EXT.findall(request):
        name = FORMAT_LIBRARIES.get(ext.lower())
        if name and name not in found:
            found.append(name)
    return found


TOOLS = ("git", "ruff", "ollama", "node", "ffmpeg", "blender", "docker")
_STDLIB = set(getattr(sys, "stdlib_module_names", ()))


def installed_packages() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip()
        if name:
            out[name.lower().replace("_", "-")] = dist.version
    return out


class TechnicalResearcher:
    def __init__(self, workspace: Workspace | None = None, mcp: MCPRegistry | None = None,
                 plugins: PluginRegistry | None = None, skills: SkillRegistry | None = None,
                 package_lister: Callable[[], dict[str, str]] = installed_packages,
                 which: Callable[[str], str | None] = shutil.which, query_mcp_tools: bool = False):
        self.ws = workspace
        self.mcp, self.plugins, self.skills = mcp, plugins, skills
        self._list_packages = package_lister
        self._which = which
        self.query_mcp_tools = query_mcp_tools
        self._packages: dict[str, str] | None = None

    # ------------------------------------------------------------ environment
    @property
    def packages(self) -> dict[str, str]:
        if self._packages is None:
            self._packages = {k.lower().replace("_", "-"): v for k, v in self._list_packages().items()}
        return self._packages

    def available(self, opt: Option) -> bool:
        if opt.kind == "package":
            return opt.probe.replace("_", "-") in self.packages
        if opt.kind == "stdlib":
            top = opt.probe.split(".")[0]
            return top in _STDLIB or not _STDLIB  # trust the catalog on very old Pythons
        return self._which(opt.probe) is not None

    def probe_environment(self) -> dict:
        env = {
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "package_count": len(self.packages),
            "tools": {t: bool(self._which(t)) for t in TOOLS},
        }
        if self.ws is not None:
            counts: Counter[str] = Counter()
            for i, path in enumerate(self.ws.iter_files()):
                if i >= 5000:
                    break
                counts[path.suffix.lower() or path.name] += 1
            env["repo_root"] = str(self.ws.root)
            env["repo_files"] = dict(counts.most_common(10))
            env["has_tests"] = any((self.ws.root / d).is_dir() for d in ("tests", "test"))
            env["top_level"] = sorted(p.name for p in self.ws.root.iterdir()
                                      if p.name not in self.ws.excludes)[:30]
        return env

    # --------------------------------------------------------------- choices
    def choose(self, subsystem: Subsystem, requested: list[str] | tuple[str, ...] = ()) -> LibraryChoice:
        text = f"{subsystem.name.replace('_', ' ')} {subsystem.purpose}"
        matches = [c for c in CATALOG if c.pattern.search(text)]
        if not matches:
            return LibraryChoice(subsystem.name, "Python standard library", "stdlib",
                                 notes="no special libraries needed")
        alternatives = [o.name for c in matches for o in c.options]
        for name in requested:  # the user's own choice beats preference order and what is installed
            opt = next((o for c in matches for o in c.options if o.name == name), None)
            if opt is not None:
                hint = f"pip install {opt.pip}" if opt.kind == "package" and not self.available(opt) else ""
                return LibraryChoice(subsystem.name, opt.name, "requested", alternatives, hint,
                                     "named in the request")
        cap = matches[0]
        for opt in cap.options:
            if self.available(opt):
                better = next((o for o in cap.options if o.kind == "package" and not self.available(o)), None)
                hint = ""
                if better and cap.options.index(better) < cap.options.index(opt):
                    hint = f"pip install {better.pip}"
                kind = {"package": "installed", "stdlib": "stdlib", "executable": "executable"}[opt.kind]
                return LibraryChoice(subsystem.name, opt.name, kind, alternatives, hint)
        first_pkg = next((o for o in cap.options if o.kind == "package"), None)
        return LibraryChoice(subsystem.name, cap.fallback, "fallback", alternatives,
                             f"pip install {first_pkg.pip}" if first_pkg else "",
                             "built with no extra dependencies; works as delivered")

    # ------------------------------------------------------------ extensions
    def _extensions(self, request: str) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
        servers, tools, plugins, skills, notes = [], [], [], [], []
        if self.mcp is not None:
            servers = self.mcp.enabled()
            if self.query_mcp_tools:
                for name in servers:
                    try:
                        tools += [t.qualified_name for t in self.mcp.list_tools(name)]
                    except MCPError as exc:
                        notes.append(f"MCP server '{name}' unavailable: {exc}")
        if self.plugins is not None:
            plugins = [f"{n}: {self.plugins.manifests[n].description}".rstrip(": ") for n in self.plugins.names]
        if self.skills is not None:
            skills = [m.header.name for m in self.skills.match(request, limit=5)]
        return servers, tools, plugins, skills, notes

    # ------------------------------------------------------------------ main
    def research(self, spec: ProjectSpecification | None = None, request: str = "") -> ResearchBrief:
        request = request or (spec.request if spec else "")
        subsystems = list(spec.subsystems) if spec and spec.subsystems else [Subsystem("task", request)]
        requested = requested_options(request)
        choices = [self.choose(s, requested) for s in subsystems]
        servers, tools, plugins, skills, notes = self._extensions(request)
        if requested:
            notes.append("Named in the request (always used): " + ", ".join(requested))
        missing = [c.install_hint for c in choices if c.install_hint]
        if missing:
            notes.append("Optional upgrades (everything works without them): " + ", ".join(sorted(set(missing))))
        return ResearchBrief(self.probe_environment(), choices, servers, tools, plugins, skills, notes)


def default_registries(root: Path, workspace: Workspace) -> tuple[MCPRegistry, PluginRegistry, SkillRegistry]:
    """Registries from Ogun's install root; nothing is started or imported."""
    return (MCPRegistry.from_config(root / "ogun.mcp.json"), PluginRegistry([root / "plugins"], workspace),
            SkillRegistry([root / "skills"]))

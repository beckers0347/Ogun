"""Toolsmith: Ogun writes its own tools, and installs one only with the user's approval.

A tool is a normal plugin (see plugins/README.md): ``plugins/<name>/plugin.json``,
``plugin.py`` with ``@ogun_tool`` functions, and ``test_plugin.py``.

- ``propose_tool(need)`` asks the model for those three files and checks them statically.
  It writes nothing and runs nothing.
- ``install_tool(proposal, user_approved)`` refuses unless ``user_approved is True``. It then
  writes the plugin, runs ruff, a load check and the plugin's own tests, and deletes the
  plugin again if any check fails. Every decision is logged in ``.ogun/toolsmith_log.jsonl``.

The generated code is only ever executed after approval: Ogun's tools run with the user's
permissions, so the user sees the code and the risky calls it makes before anything runs.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ogun.core.edits import Patcher, parse_blocks, unified_diff
from ogun.core.llm_client import ChatModel
from ogun.core.types import Message
from ogun.core.workspace import Workspace

from .schema import extract_json
from .self_evolve import CheckResult, UpgradeRejected, UpgradeResult, UpgradeStale

LOG_PATH = ".ogun/toolsmith_log.jsonl"
PLUGINS_DIR = "plugins"
NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
REQUEST = re.compile(r"<tool_request>\s*(.*?)\s*</tool_request>", re.DOTALL)
REQUIRED = ("plugin.json", "plugin.py", "test_plugin.py")
PACKAGE_ROOT = str(Path(__file__).resolve().parents[2])  # so checks can import ogun from any install

# Shown to the user as risks (not blocked: a tool may legitimately need them).
RISKY_IMPORTS = {"subprocess": "runs programs", "socket": "opens network connections",
                 "urllib": "uses the network", "http": "uses the network", "requests": "uses the network",
                 "httpx": "uses the network", "ctypes": "calls native code", "shutil": "can copy or delete trees",
                 "multiprocessing": "starts processes", "winreg": "edits the Windows registry"}
RISKY_CALLS = {"system": "runs shell commands", "popen": "runs programs", "remove": "deletes files",
               "unlink": "deletes files", "rmtree": "deletes folders", "rmdir": "deletes folders",
               "eval": "evaluates arbitrary code", "exec": "executes arbitrary code",
               "__import__": "imports modules dynamically", "kill": "stops processes"}

SYSTEM = """You write tools for Ogun, a local coding assistant. A tool is a small, self-contained Python \
plugin. Reply with exactly three new files as SEARCH/REPLACE blocks with an empty SEARCH section, and nothing \
else:

plugins/<name>/plugin.json
<<<<<<< SEARCH
=======
{"name": "<name>", "version": "0.1.0", "description": "<one line>", "entry": "plugin.py", "enabled": true}
>>>>>>> REPLACE

plugins/<name>/plugin.py
<<<<<<< SEARCH
=======
from ogun.core.plugins import ToolContext, ogun_tool


@ogun_tool(description="<what it does>")
def <tool_name>(ctx: ToolContext, <typed parameters>) -> dict:
    ...  # real, complete implementation
>>>>>>> REPLACE

plugins/<name>/test_plugin.py
<<<<<<< SEARCH
=======
from pathlib import Path

from ogun.core.plugins import PluginRegistry
from ogun.core.workspace import Workspace

HERE = Path(__file__).resolve().parent


def registry(tmp_path):
    return PluginRegistry([HERE.parent], Workspace(tmp_path))


def test_<tool_name>(tmp_path):
    result = registry(tmp_path).call("<name>", "<tool_name>", {...})
    assert result.ok, result.error
    assert result.output == ...
>>>>>>> REPLACE

Rules:
- Use only the Python standard library unless the request says a package is installed.
- Read and write project files only through ctx.read(path) / ctx.write(path, text); paths are relative to \
the project folder and cannot leave it.
- Parameters need type hints (str, int, float, bool, list, dict). Return JSON-serialisable values.
- Raise ValueError with a clear message for bad input; never print.
- No placeholders, TODOs or stubs. The tests must exercise real behaviour, including one edge case.
- Never delete files, run shell commands or use the network unless the request explicitly needs it."""


# The placeholder name in prompts.TOOL_REQUEST_NOTE; live qwen2.5-coder:14b replies echo it back.
EXAMPLE_NAMES = frozenset({"snake_case", "tool_name", "name"})

@dataclass(frozen=True)
class ToolNeed:
    """A capability Ogun is missing: from the model (<tool_request>) or typed by the user."""

    name: str
    purpose: str
    inputs: dict[str, str] = field(default_factory=dict)
    output: str = ""

    @classmethod
    def from_description(cls, text: str) -> ToolNeed:
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower())
                 if w not in {"a", "an", "the", "to", "of", "for", "and", "that", "tool", "which", "in", "from"}]
        name = "_".join(words[:3]) or "tool"
        if not name[0].isalpha():
            name = "t_" + name
        return cls(name[:40], text.strip())

    @classmethod
    def parse_all(cls, reply: str) -> list[ToolNeed]:
        needs = []
        for raw in REQUEST.findall(reply):
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = extract_json(raw)
            if not isinstance(data, dict) or not str(data.get("purpose", "")).strip():
                continue
            name = re.sub(r"[^a-z0-9_]", "_", str(data.get("name", "")).lower()).strip("_")
            if name in EXAMPLE_NAMES or str(data["purpose"]).strip() in ("...", "…"):
                continue  # the model copied the example from the instructions, not a real need
            need = cls(name, str(data["purpose"]).strip()) if NAME.match(name) else cls.from_description(
                str(data["purpose"]))
            inputs = data.get("inputs") if isinstance(data.get("inputs"), dict) else {}
            needs.append(cls(need.name, need.purpose, {str(k): str(v) for k, v in inputs.items()},
                             str(data.get("output", ""))))
        return needs

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        lines = [f"Name: {self.name}", f"Purpose: {self.purpose}"]
        lines += [f"Input {k}: {v}" for k, v in self.inputs.items()]
        if self.output:
            lines.append(f"Output: {self.output}")
        return "\n".join(lines)


@dataclass
class ToolProposal:
    id: str
    need: ToolNeed
    edit: str
    files: tuple[str, ...] = ()
    problems: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.need.name

    @property
    def target(self) -> str:
        return f"{PLUGINS_DIR}/{self.name}"

    @property
    def rationale(self) -> str:
        return self.need.purpose

    @property
    def expected_benefit(self) -> str:
        names = ", ".join(self.tools) or "its tools"
        return f"Adds {names} to Ogun's tools for every later task."

    @property
    def valid(self) -> bool:
        return bool(self.edit) and not self.problems

    def describe(self) -> str:
        lines = [f"New tool {self.id}: {self.target}", f"Purpose: {self.rationale}",
                 f"Tools: {', '.join(self.tools) or '(none)'}"]
        lines += [f"Risk: {r}" for r in self.risks] or ["Risk: none found (no network, process or delete calls)"]
        lines += [f"Problem: {p}" for p in self.problems]
        return "\n".join(lines)


def scan_risks(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for mod in mods:
                why = RISKY_IMPORTS.get(mod.split(".")[0])
                if why:
                    found.append(f"imports {mod} ({why})")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in RISKY_CALLS:
                found.append(f"line {node.lineno}: calls {name}() ({RISKY_CALLS[name]})")
    return list(dict.fromkeys(found))


def tool_names(source: str) -> list[str]:
    """Names of @ogun_tool functions (the decorator's name= or the function name)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for dec in node.decorator_list:
            call = dec if isinstance(dec, ast.Call) else None
            target = call.func if call else dec
            ident = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            if ident != "ogun_tool":
                continue
            explicit = [k.value.value for k in (call.keywords if call else [])
                        if k.arg == "name" and isinstance(k.value, ast.Constant)]
            names.append(str(explicit[0]) if explicit else node.name)
    return names


class ToolSmith:
    def __init__(self, root: str | Path, llm: ChatModel | None = None, log_path: str = LOG_PATH,
                 temperature: float = 0.2):
        self.root = Path(root).resolve()
        self.ws = Workspace(self.root)
        self.llm = llm
        self.log_path = self.root / log_path
        self.temperature = temperature

    # ------------------------------------------------------------ propose
    def existing_tools(self) -> list[str]:
        plugins = self.root / PLUGINS_DIR
        return sorted(p.parent.name for p in plugins.glob("*/plugin.json")) if plugins.is_dir() else []

    def propose_tool(self, need: ToolNeed) -> ToolProposal:
        """Ask the model to write the tool. Writes nothing, runs nothing."""
        pid = hashlib.sha256(f"{need.name}{need.purpose}{time.time()}".encode()).hexdigest()[:12]
        if self.llm is None:
            return ToolProposal(pid, need, "", problems=["a model is needed to write a tool"])
        existing = ", ".join(self.existing_tools()) or "none"
        user = (f"Write the tool '{need.name}' (use exactly this plugin name and folder plugins/{need.name}/).\n\n"
                f"{need.describe()}\n\nTools Ogun already has: {existing}. Do not duplicate them.")
        reply = self.llm.chat([Message("system", SYSTEM), Message("user", user)], temperature=self.temperature)
        return self.check(ToolProposal(pid, need, reply))

    def check(self, proposal: ToolProposal) -> ToolProposal:
        """Static checks only: paths, required files, manifest, syntax, tools, risky calls."""
        name, problems = proposal.name, proposal.problems
        if not NAME.match(name):
            problems.append(f"'{name}' is not a valid tool name (lowercase letters, digits, _)")
            return proposal
        folder = f"{PLUGINS_DIR}/{name}"
        if (self.root / folder).exists():
            problems.append(f"{folder} already exists; Ogun never overwrites an installed tool")
            return proposal
        blocks = parse_blocks(proposal.edit)
        if not blocks:
            problems.append("the model's reply contained no files")
            return proposal
        for b in blocks:
            rel = b.path.replace("\\", "/").lstrip("./")
            if not rel.startswith(folder + "/") or ".." in rel.split("/"):
                problems.append(f"{b.path} is outside {folder}/")
        if problems:
            return proposal
        pending, originals, error = Patcher(self.ws).preview(blocks)
        if error:
            problems.append(error)
            return proposal
        if any(v is not None for v in originals.values()):
            problems.append("a tool may only create new files")
        files = {Path(p).relative_to(folder).as_posix(): text for p, text in pending.items()}
        proposal.files = tuple(sorted(pending))
        problems += [f"missing {folder}/{f}" for f in REQUIRED if f not in files]
        if "plugin.json" in files:
            try:
                manifest = json.loads(files["plugin.json"])
                if manifest.get("name", name) != name:
                    problems.append(f"plugin.json name '{manifest.get('name')}' must be '{name}'")
            except json.JSONDecodeError as exc:
                problems.append(f"plugin.json is not valid JSON: {exc}")
        for rel, text in files.items():
            if rel.endswith(".py"):
                try:
                    ast.parse(text)
                except SyntaxError as exc:
                    problems.append(f"{folder}/{rel} line {exc.lineno}: {exc.msg}")
                proposal.risks += [f"{rel} {r}" for r in scan_risks(text)]
        proposal.tools = tool_names(files.get("plugin.py", ""))
        if "plugin.py" in files and not proposal.tools:
            problems.append("plugin.py defines no @ogun_tool function")
        if "test_plugin.py" in files and "def test_" not in files["test_plugin.py"]:
            problems.append("test_plugin.py has no tests")
        return proposal

    def preview_diff(self, proposal: ToolProposal) -> str:
        if not proposal.valid:
            return ""
        pending, _, error = Patcher(self.ws).preview(parse_blocks(proposal.edit))
        if error:
            return ""
        return "".join(unified_diff(rel, "", text) for rel, text in sorted(pending.items()))

    # ------------------------------------------------------------ install
    def install_tool(self, proposal: ToolProposal, user_approved: bool,
                     verify_fn: Callable[[ToolProposal], list[CheckResult]] | None = None) -> UpgradeResult:
        """Install only if ``user_approved is True``; verify; remove the tool if any check fails."""
        if user_approved is not True:
            self._log(proposal, "refused", None)
            raise UpgradeRejected("Tool not installed: it needs your explicit approval.")
        if not proposal.valid:
            self._log(proposal, "invalid", None)
            return UpgradeResult(False, False, message="Proposal is not valid: " + "; ".join(proposal.problems))
        recheck = self.check(ToolProposal(proposal.id, proposal.need, proposal.edit))
        if recheck.problems:
            self._log(proposal, "stale", None)
            raise UpgradeStale("Not installed: " + "; ".join(recheck.problems))
        folder = self.root / proposal.target
        result = Patcher(self.ws).apply(parse_blocks(proposal.edit))
        if not result.ok:
            self._log(proposal, "write_failed", None)
            return UpgradeResult(False, False, message=result.error)
        try:
            checks = (verify_fn or self.default_verify)(proposal)
        except Exception as exc:  # noqa: BLE001 - a crashing check must still remove the tool
            checks = [CheckResult("verify", False, f"{type(exc).__name__}: {exc}")]
        failed = [c.name for c in checks if not c.ok]
        if failed:
            shutil.rmtree(folder, ignore_errors=True)
            self._log(proposal, "rolled_back", checks)
            return UpgradeResult(False, True, checks, f"failed {', '.join(failed)}; the tool was removed")
        self._log(proposal, "installed", checks)
        return UpgradeResult(True, False, checks, f"{proposal.target} installed with {len(proposal.tools)} tool(s)")

    def default_verify(self, proposal: ToolProposal) -> list[CheckResult]:
        py, folder = sys.executable, proposal.target
        ruff = shutil.which("ruff")
        boot = f"import sys; sys.path.insert(0, {PACKAGE_ROOT!r}); "
        load = (boot + "import json; from pathlib import Path; from ogun.core.plugins import PluginRegistry; "
                "from ogun.core.workspace import Workspace; "
                f"r = PluginRegistry([Path({PLUGINS_DIR!r})], Workspace('.')); "
                f"t = [s.name for s in r.tools({proposal.name!r})]; print(json.dumps(t)); sys.exit(0 if t else 1)")
        commands = [("ruff", [ruff, "check", folder] if ruff else [py, "-m", "ruff", "check", folder]),
                    ("load", [py, "-c", load]),
                    ("tests", [py, "-c", boot + "import pytest; sys.exit(pytest.main(['-q', '-p', "
                                                "'no:cacheprovider', '--rootdir', '.', " + repr(folder) + "]))"])]
        results = []
        for name, args in commands:
            res = self.ws.run(args, timeout=300)
            results.append(CheckResult(name, res.ok, res.output[-4000:]))
            if not res.ok:
                break
        return results

    def _log(self, proposal: ToolProposal, outcome: str, checks: list[CheckResult] | None) -> None:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "id": proposal.id, "tool": proposal.name,
                  "outcome": outcome, "purpose": proposal.rationale, "files": list(proposal.files),
                  "risks": proposal.risks,
                  "checks": [asdict(c) | {"output": c.output[-500:]} for c in checks or []]}
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass

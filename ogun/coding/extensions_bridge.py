"""Expose MCP tools, plugin tools and skills to the coding model.

Nothing is offered up front. Skills are applied when the user invokes them
(``/skill name``) or their triggers match the task; tools are offered only for
the extensions the planner selected (``plan.required_extensions``) or the user
named. So unused MCP servers never start and unused plugins never import.

The model calls a tool by writing, anywhere in its reply::

    <tool_call>{"name": "plugin__word_count__count_words", "arguments": {"path": "a.txt"}}</tool_call>

Results go back in the tail of a fresh user message, each truncated to
``max_output_chars`` (head and tail kept), so a verbose tool can never overflow
the context window.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ogun.core.mcp import MCPError, MCPRegistry, result_images, result_text
from ogun.core.plugins import PluginError, PluginRegistry
from ogun.core.skills import Skill, SkillError, SkillRegistry
from ogun.core.workspace import Workspace

OGUN_ROOT = Path(__file__).resolve().parents[2]  # holds Ogun's own skills/, plugins/, ogun.mcp.json
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
DEFAULT_MAX_OUTPUT = 4000


def truncate(text: str, limit: int) -> tuple[str, bool]:
    """Keep the head and the tail (errors usually end a log); mark what was cut."""
    if len(text) <= limit:
        return text, False
    marker = "\n[... {n} characters truncated ...]\n"
    keep = max(0, limit - len(marker.format(n=len(text))))
    head = keep * 2 // 3
    tail = keep - head
    cut = len(text) - head - tail
    return text[:head] + marker.format(n=cut) + (text[-tail:] if tail else ""), True


@dataclass(frozen=True)
class ToolSpecView:
    name: str           # qualified: mcp__server__tool or plugin__plugin__tool
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ExtensionRow:
    """One line of the extensions inventory shown by the CLI and the desktop app."""

    kind: str     # "mcp" | "plugin" | "skill"
    name: str
    status: str   # e.g. "running", "starts on first use", "disabled", "loaded", "ready", "error"
    detail: str


@dataclass(frozen=True)
class ToolOutcome:
    name: str
    ok: bool
    text: str
    truncated: bool = False
    images: tuple[str, ...] = ()


def parse_tool_calls(reply: str) -> list[tuple[str, dict[str, Any]]]:
    calls = []
    for m in TOOL_CALL.finditer(reply):
        try:
            data = json.loads(m.group(1))
        except ValueError:
            calls.append(("<invalid>", {"raw": m.group(1)[:200]}))
            continue
        if isinstance(data, dict) and isinstance(data.get("name"), str):
            args = data.get("arguments") or {}
            calls.append((data["name"], args if isinstance(args, dict) else {}))
    return calls


_CONNECT = re.compile(r"\b(?:connect(?:ed)?|attach|hook\s+up|link|talk\s+to|reach|ping|start)\b"
                      r"(?P<what>[^?.!\n]{0,60}?)\bmcp\b", re.IGNORECASE)
_STATUS = re.compile(r"\bmcp\b.*\b(?:connected|status|tools|available|running|servers?)\b", re.IGNORECASE)
_CODE_REQUEST = re.compile(r"\.(?:py|ts|tsx|js|cpp|h|rs|cs|lua)\b|\b(?:function|class|method|implement|write|"
                           r"refactor|bug|fix|tests?|module|endpoint|code|add|create|build)\b", re.IGNORECASE)
_FILLER = re.compile(r"\b(?:to|the|my|with|an?|server|servers|your|our|it|please|now)\b", re.IGNORECASE)
CONFIG_EXAMPLE = (
    '{\n  "mcpServers": {\n    "my-server": {"url": "http://127.0.0.1:PORT/mcp"},\n'
    '    "my-local-tool": {"command": "my-mcp-server", "args": []}\n  }\n}'
)


def mcp_request(task: str) -> str | None:
    """Recognise a request to connect to (or check) an MCP server rather than to change code.

    "Can you connect to Unreal MCP?" -> "unreal"; "which MCP tools are available" -> "" (all
    servers); "add a function that connects to the MCP server" -> None (a coding task)."""
    text = task.strip()
    if not text or len(text.split()) > 14 or _CODE_REQUEST.search(text):
        return None
    m = _CONNECT.search(text)
    if m:
        return " ".join(_FILLER.sub(" ", m.group("what")).split()).lower()
    return "" if _STATUS.search(text) else None


def _name_tokens(name: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+", name.lower())) | {re.sub(r"[^a-z0-9]", "", name.lower())}


class ExtensionBridge:
    def __init__(self, mcp: MCPRegistry | None = None, plugins: PluginRegistry | None = None,
                 skills: SkillRegistry | None = None, max_output_chars: int = DEFAULT_MAX_OUTPUT,
                 max_calls_per_turn: int = 8):
        self.mcp, self.plugins, self.skills = mcp, plugins, skills
        self.max_output_chars = max_output_chars
        self.max_calls_per_turn = max_calls_per_turn
        self.load_errors: dict[str, str] = {}
        self.config_path: Path | None = None

    @classmethod
    def from_root(cls, root: str | Path, workspace: Workspace, **kw: Any) -> ExtensionBridge:
        """Ogun's own extensions (ogun.mcp.json, plugins/, skills/ under ``root``). Starts nothing.
        A broken ogun.mcp.json disables MCP and is reported in ``load_errors``."""
        root = Path(root)
        errors: dict[str, str] = {}
        try:
            mcp = MCPRegistry.from_config(root / "ogun.mcp.json")
        except MCPError as exc:
            mcp, errors["ogun.mcp.json"] = MCPRegistry(), str(exc)
        bridge = cls(mcp, PluginRegistry([root / "plugins"], workspace), SkillRegistry([root / "skills"]), **kw)
        bridge.load_errors = errors
        bridge.config_path = root / "ogun.mcp.json"
        return bridge

    def match_servers(self, query: str) -> list[str]:
        names = self.mcp.names if self.mcp is not None else []
        if not query:
            return names
        keys = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 2]
        return [n for n in names if any(k in _name_tokens(n) or (len(k) >= 3 and k in n.lower()) for k in keys)]

    def connect(self, query: str) -> tuple[bool, str]:
        """Start the matching MCP server(s) and list their tools. Returns (any connected, report)."""
        where = str(self.config_path or "ogun.mcp.json")
        setup = (f"Add the server to {where}, for example:\n{CONFIG_EXAMPLE}\n"
                 "Use \"url\" for a server that is already running (such as an editor plugin) and "
                 "\"command\" for one Ogun should start. Then ask again.")
        lines = [f"ogun.mcp.json could not be read: {err}" for err in self.load_errors.values()]
        names = self.mcp.names if self.mcp is not None else []
        label = f"'{query}' " if query else ""
        if not names:
            return False, "\n".join([*lines, f"No MCP servers are configured, so there is no {label}MCP server "
                                              f"to connect to.", setup])
        matches = self.match_servers(query)
        if not matches:
            return False, "\n".join([*lines, f"No configured MCP server matches '{query}'. "
                                              f"Configured: {', '.join(names)}.", setup])
        connected = False
        for name in matches:
            spec = self.mcp.clients[name].spec
            target = spec.url if spec.transport != "stdio" else " ".join([spec.command or "", *spec.args])
            if spec.disabled:
                lines.append(f"{name}: disabled in {where}.")
                continue
            try:
                tools = self.mcp.list_tools(name)
            except MCPError as exc:
                hint = (" Is the application that hosts it running?" if spec.transport != "stdio"
                        else " Check that the command is installed and on PATH.")
                lines.append(f"{name}: could not connect ({spec.transport} {target}): {exc}.{hint}")
                continue
            connected = True
            shown = ", ".join(t.name for t in tools[:25]) + (f", … (+{len(tools) - 25} more)" if len(tools) > 25 else "")
            lines.append(f"{name}: connected ({spec.transport} {target}); {len(tools)} tool(s): {shown or 'none'}")
        if connected:
            lines.append("Its tools are offered to the model when a task needs them.")
        return connected, "\n".join(lines)

    def inventory(self, kinds: tuple[str, ...] = ("mcp", "plugin", "skill")) -> list[ExtensionRow]:
        """Status of every configured extension. Reads only: starts and imports nothing."""
        rows: list[ExtensionRow] = []
        if "mcp" in kinds:
            rows += [ExtensionRow("mcp", name, "error", err) for name, err in self.load_errors.items()]
            if self.mcp is not None:
                for name in self.mcp.names:
                    client = self.mcp.clients[name]
                    spec = client.spec
                    status = ("disabled" if spec.disabled else "running" if client.started
                              else "starts on first use")
                    where = spec.url if spec.transport != "stdio" else " ".join([spec.command or "", *spec.args])
                    rows.append(ExtensionRow("mcp", name, status, f"{spec.transport}: {where}".strip()))
        if "plugin" in kinds and self.plugins is not None:
            loaded = set(self.plugins.loaded())
            for name in sorted(self.plugins.manifests):
                m = self.plugins.manifests[name]
                status = "disabled" if not m.enabled else "loaded" if name in loaded else "ready"
                rows.append(ExtensionRow("plugin", name, status, f"v{m.version} {m.description}".strip()))
            rows += [ExtensionRow("plugin", n, "error", e) for n, e in sorted(self.plugins.errors.items())]
        if "skill" in kinds and self.skills is not None:
            for name in self.skills.names:
                h = self.skills.headers[name]
                status = "loaded" if self.skills.is_loaded(name) else "indexed"
                triggers = f" (triggers: {', '.join(h.triggers)})" if h.triggers else ""
                rows.append(ExtensionRow("skill", name, status, h.description + triggers))
            rows += [ExtensionRow("skill", n, "error", e) for n, e in sorted(self.skills.errors.items())]
        return rows

    # ------------------------------------------------------------------ skills
    def resolve_skills(self, task: str) -> tuple[list[Skill], str]:
        """Skills for this task and the task text with any ``/skill name`` prefix removed."""
        if self.skills is None:
            return [], task
        try:
            return self.skills.resolve(task, auto_match=True)
        except SkillError:
            return [], task

    @staticmethod
    def skills_block(skills: list[Skill], limit: int = 6000) -> str:
        text = "\n\n".join(s.prompt_block() for s in skills)
        return truncate(text, limit)[0] if text else ""

    # ------------------------------------------------------------------- tools
    def catalog(self) -> str:
        """One line per extension (no code imported, no server started)."""
        lines: list[str] = []
        if self.skills is not None:
            lines += [f"- skill:{h.name}: {h.description}" for h in self.skills.headers.values()]
        if self.plugins is not None:
            lines += [f"- plugin:{n}: {self.plugins.manifests[n].description}" for n in self.plugins.names]
        if self.mcp is not None:
            lines += [f"- mcp:{n}" for n in self.mcp.enabled()]
        return "\n".join(sorted(lines))

    def tools_for(self, selected: list[str]) -> tuple[list[ToolSpecView], list[str]]:
        """Load tool specs only for the selected extensions ('plugin:x', 'mcp:y').
        Returns (tools, problems)."""
        tools: list[ToolSpecView] = []
        problems: list[str] = []
        for ext in dict.fromkeys(selected):
            kind, _, name = ext.partition(":")
            try:
                if kind == "plugin" and self.plugins is not None and name in self.plugins.names:
                    for spec in self.plugins.tools(name):
                        tools.append(ToolSpecView(f"plugin__{name}__{spec.name}", spec.description, spec.input_schema))
                elif kind == "mcp" and self.mcp is not None and name in self.mcp.enabled():
                    for t in self.mcp.list_tools(name):
                        tools.append(ToolSpecView(t.qualified_name, t.description, t.input_schema))
            except (PluginError, MCPError) as exc:
                problems.append(f"{ext}: {exc}")
        return tools, problems

    @staticmethod
    def tools_block(tools: list[ToolSpecView], limit: int = 4000) -> str:
        if not tools:
            return ""
        lines = ["Call a tool by writing <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
                 "You will get the results, then continue with the edits."]
        for t in tools:
            props = t.input_schema.get("properties", {}) if isinstance(t.input_schema, dict) else {}
            args = ", ".join(f"{k}: {v.get('type', 'any') if isinstance(v, dict) else 'any'}" for k, v in props.items())
            lines.append(f"- {t.name}({args}): {t.description}")
        return truncate("\n".join(lines), limit)[0]

    def auto_select_mcp_servers(self, task: str, dcc_targets: tuple[str, ...] = ()) -> list[str]:
        """Auto-discover enabled MCP servers relevant to ``task`` or ``dcc_targets`` without needing `mcp:<name>`."""
        if self.mcp is None:
            return []
        enabled = self.mcp.enabled()
        if not enabled:
            return []
        low = (task or "").lower()
        selected: list[str] = []
        target_tokens = set(dcc_targets)
        for name in enabled:
            tokens = _name_tokens(name)
            if (tokens & target_tokens) or any(len(tok) >= 3 and tok in low for tok in tokens):
                selected.append(f"mcp:{name}")
        return selected

    def invoke(self, name: str, arguments: dict[str, Any] | None = None, allowed: set[str] | None = None) -> ToolOutcome:
        if allowed is not None and name not in allowed:
            return ToolOutcome(name, False, f"tool '{name}' was not offered for this task")
        imgs: tuple[str, ...] = ()
        try:
            if name.startswith("plugin__") and self.plugins is not None:
                res = self.plugins.call_qualified(name, arguments)
                text, ok = res.to_text(), res.ok
            elif name.startswith("mcp__") and self.mcp is not None:
                result = self.mcp.call_qualified(name, arguments)
                text, ok = result_text(result) or json.dumps(result)[:2000], not result.get("isError", False)
                imgs = result_images(result)
            else:
                return ToolOutcome(name, False, f"unknown tool '{name}'")
        except (MCPError, PluginError) as exc:
            text, ok = f"error: {exc}", False
        clipped, cut = truncate(text, self.max_output_chars)
        return ToolOutcome(name, ok, clipped, cut, images=imgs)

    def run_calls(self, reply: str, allowed: set[str] | None = None) -> list[ToolOutcome]:
        outcomes = []
        for name, args in parse_tool_calls(reply)[: self.max_calls_per_turn]:
            if name == "<invalid>":
                outcomes.append(ToolOutcome(name, False, "tool call was not valid JSON"))
                continue
            outcomes.append(self.invoke(name, args, allowed))
        return outcomes

    @staticmethod
    def results_block(outcomes: list[ToolOutcome]) -> str:
        return "\n\n".join(f"### {o.name} ({'ok' if o.ok else 'error'}{', truncated' if o.truncated else ''})\n"
                           f"```\n{o.text}\n```" for o in outcomes)

    def shutdown(self) -> None:
        if self.mcp is not None:
            self.mcp.shutdown_all()
        if self.plugins is not None:
            self.plugins.shutdown_all()

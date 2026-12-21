"""Safe built-in chat tools and core extension bridge for Ogun Chat.

Imports ONLY stdlib and ``ogun.core`` (zero imports from ``ogun.coding``).
"""

from __future__ import annotations

import ast
import datetime
import itertools
import json
import math
import operator
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ogun.core.lessons import Lesson, LessonStore
from ogun.core.mcp import MCPRegistry
from ogun.core.plugins import PluginRegistry
from ogun.core.skills import SkillRegistry
from ogun.core.web_search import format_results, search_web

_TOOL_CALL_RE = re.compile(r"<(?:ogun_tool|tool_call)>\s*(\{.*?\})\s*</(?:ogun_tool|tool_call)>", re.DOTALL)

_SAFE_BINOPS: dict[type[ast.AST], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARY: dict[type[ast.AST], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _savings(monthly: float, percent: float, years: float, start: float = 0) -> float:
    """Balance after paying in ``monthly`` at the end of each month; ``percent`` a year, compounded monthly."""
    rate, months = percent / 1200, round(years * 12)
    grown = (1 + rate) ** months
    return round(start * grown + (monthly * (grown - 1) / rate if rate else monthly * months), 2)


def _savings_table(monthly: float, start: float = 0) -> str:
    rows = [f"| {y} year{'s' if y > 1 else ''} | " + " | ".join(f"{_savings(monthly, p, y, start):,.0f}" for p in (0, 4, 7))
            + " |" for y in (1, 5, 10, 20, 30)]
    return "\n".join(["\n| After | No interest | 4% a year | 7% a year |", "|---|---|---|---|", *rows])


def _loan_payment(amount: float, percent: float, years: float) -> float:
    rate, months = percent / 1200, round(years * 12)
    return round(amount * rate / (1 - (1 + rate) ** -months) if rate else amount / months, 2)


_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "savings": _savings,
    "savings_table": _savings_table,
    "loan_payment": _loan_payment,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "comb": math.comb,
    "perm": math.perm,
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
}
_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _calculate_each(expressions: list[str]) -> str:
    """One line per expression, so one bad entry does not lose the others."""
    lines = []
    for expr in expressions:
        try:
            lines.append(f"{expr} = {safe_calculate(expr)}")
        except Exception as exc:  # noqa: BLE001 - the model reads the reason and can fix that entry
            lines.append(f"{expr}: error: {exc}")
    return "\n".join(lines)


def safe_calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression via AST (no ``eval``)."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 300:
        raise ValueError("Expression must be 1..300 characters.")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown symbol: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large.")
            return _SAFE_BINOPS[type(node.op)](left, right)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(el) for el in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function: {node.func.id}")
            args = [_eval(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


_SAFE_CMPOPS: dict[type[ast.AST], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_SAFE_LOGIC_FUNCS: dict[str, Callable[..., Any]] = {
    "len": len,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "set": set,
    "sorted": sorted,
}

MAX_LOGIC_STATES = 50_000


def _eval_logic_expr(expr: str, env: dict[str, Any]) -> Any:
    """Safely evaluate a boolean/arithmetic constraint over ``env`` via AST (no ``eval``)."""
    clean = (expr or "").strip()
    if not clean or len(clean) > 300:
        raise ValueError("Constraint expression must be 1..300 characters.")
    tree = ast.parse(clean, mode="eval")

    def _ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str, bool, type(None))):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown variable: {node.id}")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not bool(_ev(node.operand))
            if type(node.op) in _SAFE_UNARY:
                return _SAFE_UNARY[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_ev(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_ev(v)) for v in node.values)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left, right = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _SAFE_BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.Compare):
            left = _ev(node.left)
            for op, comp in zip(node.ops, node.comparators, strict=False):
                fn = _SAFE_CMPOPS.get(type(op))
                if fn is None:
                    raise ValueError(f"Unsupported comparison: {type(op).__name__}")
                right = _ev(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [_ev(el) for el in node.elts]
            return set(vals) if isinstance(node, ast.Set) else vals
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_LOGIC_FUNCS.get(node.func.id)
            if fn is None:
                raise ValueError(f"Disallowed function: {node.func.id}")
            return fn(*[_ev(a) for a in node.args])
        raise ValueError(f"Unsupported expression node: {type(node).__name__}")

    return _ev(tree)


def safe_verify_logic(args: dict[str, Any]) -> str:
    """Programmatically solve or check finite-domain logic & constraint puzzles (zero ``eval``).

    Modes:
    - ``solve`` (default): given ``variables`` (``{name: [domain...]}``), optional
      ``all_different: bool``, and ``constraints: [expr, ...]``, returns all satisfying
      assignments (up to 25 shown).
    - ``check``: given ``assignments`` (``{name: value}``) and ``constraints: [expr, ...]``,
      returns per-constraint pass/fail status.
    """
    mode = str(args.get("mode") or ("check" if "assignments" in args and "variables" not in args else "solve")).lower()
    constraints = [str(c) for c in (args.get("constraints") or []) if str(c).strip()]
    if not constraints:
        raise ValueError("Missing non-empty 'constraints' list.")

    if mode == "check":
        assignments = args.get("assignments")
        if not isinstance(assignments, dict) or not assignments:
            raise ValueError("'check' mode requires an 'assignments' dict.")
        results = []
        for c in constraints:
            ok = bool(_eval_logic_expr(c, assignments))
            results.append({"constraint": c, "ok": ok})
        return json.dumps({"all_satisfied": all(r["ok"] for r in results), "results": results})

    variables = args.get("variables")
    if not isinstance(variables, dict) or not variables:
        raise ValueError("'solve' mode requires a 'variables' dict mapping variable names to domain lists.")
    names = list(variables.keys())
    domains: list[list[Any]] = []
    total_states = 1
    for name in names:
        dom = variables[name]
        if not isinstance(dom, list) or not dom:
            raise ValueError(f"Domain for '{name}' must be a non-empty list.")
        domains.append(dom)
        total_states *= len(dom)
        if total_states > MAX_LOGIC_STATES:
            raise ValueError(f"Search space exceeds limit ({MAX_LOGIC_STATES} states).")

    all_different = bool(args.get("all_different", False))
    solutions: list[dict[str, Any]] = []
    for combo in itertools.product(*domains):
        if all_different and len(set(combo)) != len(combo):
            continue
        env = dict(zip(names, combo, strict=False))
        if all(bool(_eval_logic_expr(c, env)) for c in constraints):
            solutions.append(env)
            if len(solutions) >= 25:
                break
    return json.dumps({"solution_count": len(solutions), "solutions": solutions})


def datetime_now(_args: dict[str, Any]) -> str:
    now_local = datetime.datetime.now().astimezone()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    return json.dumps({
        "local_iso": now_local.isoformat(timespec="seconds"),
        "utc_iso": now_utc.isoformat(timespec="seconds"),
        "weekday": now_local.strftime("%A"),
        "date": now_local.strftime("%Y-%m-%d"),
        "time_local": now_local.strftime("%H:%M:%S %Z"),
    })


def read_document(args: dict[str, Any], max_chars: int = 12_000) -> str:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        raise ValueError("Missing required argument 'path'.")
    p = Path(raw_path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        head = text[: max_chars // 2]
        tail = text[-(max_chars // 2):]
        return f"{head}\n\n[... truncated {len(text) - max_chars} chars ...]\n\n{tail}"
    return text


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Extract ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>`` invocations."""
    calls: list[ToolCall] = []
    for raw in _TOOL_CALL_RE.findall(text or ""):
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or "").strip()
        args = obj.get("arguments")
        if name:
            calls.append(ToolCall(name=name, arguments=args if isinstance(args, dict) else {}))
    return calls


class ChatToolbox:
    """Registry of safe built-in chat tools plus optional ``ogun.core`` plugins/MCP/skills."""

    def __init__(
        self,
        ogun_root: str | Path | None = None,
        enable_extensions: bool = False,
        lesson_store: LessonStore | None = None,
        on_lesson: Callable[[Lesson], None] | None = None,
    ):
        self.ogun_root = Path(ogun_root).resolve() if ogun_root else Path(__file__).resolve().parents[2]
        self.enable_extensions = enable_extensions
        self.lesson_store = lesson_store or LessonStore()
        self._on_lesson = on_lesson
        self._mcp: MCPRegistry | None = None
        self._plugins: PluginRegistry | None = None
        self._skills: SkillRegistry | None = None
        if enable_extensions:
            mcp_cfg = self.ogun_root / "ogun.mcp.json"
            if mcp_cfg.exists():
                self._mcp = MCPRegistry.from_file(mcp_cfg)
            plugins_dir = self.ogun_root / "plugins"
            if plugins_dir.exists():
                self._plugins = PluginRegistry(plugins_dir)
            skills_dir = self.ogun_root / "skills"
            if skills_dir.exists():
                self._skills = SkillRegistry(skills_dir)

    def prompt_block(self) -> str:
        """Compact tool instructions injected into the chat system prompt.

        Uses ``<ogun_tool>`` instead of ``<tool_call>`` to avoid colliding with
        Ollama's native Qwen3/Qwen3.5 tool-call parser.
        """
        lines = [
            "Available tools (call ONLY when needed by emitting <ogun_tool>{\"name\": \"...\", \"arguments\": {...}}</ogun_tool>):",
            '- calculator: {"expression": "math expression, e.g. sqrt(144) + 2**10"} — exact arithmetic & math; use {"expressions": ["...", "..."]} for several at once.',
            '- verify_logic: {"mode": "solve", "variables": {"a": ["x","y"]}, "all_different": true, "constraints": ["a != \'x\'"]} — exact finite-domain logic/puzzle solver & constraint checker (use for any logic puzzle or assignment check!).',
            '- datetime_now: {} — exact current local and UTC date/time.',
            '- web_search: {"query": "search terms", "max_results": 5} — search the live web to verify technical procedures, mechanical/engineering specs, documentation, current AI models, news, or unfamiliar domain facts.',
            '- record_correction: {"question": "...", "wrong_answer": "...", "correct_answer": "...", "root_cause": "...", "fix_rule": "..."} — permanently save a verified correction and prevention rule when fixing an incorrect answer.',
            '- read_document: {"path": "path/to/file.txt"} — read a local text/markdown/JSON/CSV file.',
        ]
        if self._plugins is not None:
            for meta in self._plugins.discover():
                lines.append(f"- plugin:{meta.name}: {meta.description}")
        return "\n".join(lines)

    def match_skill_guidance(self, user_message: str) -> str:
        """Load matching ``SKILL.md`` body on demand if ``/skill <name>`` is used."""
        if self._skills is None:
            return ""
        text = (user_message or "").strip()
        if text.startswith("/skill "):
            parts = text.split(None, 2)
            if len(parts) >= 2:
                try:
                    loaded = self._skills.load(parts[1])
                    return f"Active skill ({loaded.meta.name}):\n{loaded.body}"
                except Exception:
                    return ""
        return ""

    def execute(self, call: ToolCall) -> tuple[bool, str]:
        """Run a built-in or core-registered tool. Returns ``(ok, output_text)``."""
        try:
            if call.name == "calculator":
                many = call.arguments.get("expressions")
                if isinstance(many, list) and many:
                    return True, _calculate_each([str(e) for e in many[:60]])
                expr = str(call.arguments.get("expression") or call.arguments.get("expr") or "")
                return True, safe_calculate(expr)
            if call.name == "verify_logic":
                return True, safe_verify_logic(call.arguments)
            if call.name == "datetime_now":
                return True, datetime_now(call.arguments)
            if call.name == "web_search":
                query = str(call.arguments.get("query") or call.arguments.get("q") or "").strip()
                if not query:
                    return False, "Tool error (web_search): missing non-empty 'query'."
                max_results = int(call.arguments.get("max_results") or 5)
                results = search_web(query, max_results=max_results)
                if not results:
                    return True, "No web results found (network unavailable or no matches)."
                return True, format_results(results)
            if call.name == "record_correction":
                question = str(call.arguments.get("question") or "").strip()
                wrong_answer = str(call.arguments.get("wrong_answer") or "").strip()
                correct_answer = str(call.arguments.get("correct_answer") or "").strip()
                root_cause = str(call.arguments.get("root_cause") or "").strip()
                fix_rule = str(call.arguments.get("fix_rule") or "").strip()
                if not (correct_answer or fix_rule):
                    return False, "Tool error (record_correction): provide 'correct_answer' and/or 'fix_rule'."
                lesson = Lesson(
                    question=question,
                    wrong_answer=wrong_answer,
                    correct_answer=correct_answer,
                    root_cause=root_cause or "Previous answer was inaccurate or unverified.",
                    fix_rule=fix_rule or f"Verify before answering: {question[:120]}",
                    source="chat",
                )
                self.lesson_store.record(lesson, record_dpo=True)
                if self._on_lesson is not None:
                    self._on_lesson(lesson)
                return True, f"Saved learned correction and DPO preference pair: {lesson.fix_rule}"
            if call.name == "read_document":
                return True, read_document(call.arguments)
            if call.name.startswith("plugin:") and self._plugins is not None:
                _, rest = call.name.split(":", 1)
                if "." in rest:
                    plugin_name, tool_name = rest.split(".", 1)
                else:
                    plugin_name, tool_name = rest, rest
                res = self._plugins.call(plugin_name, tool_name, call.arguments)
                return True, str(res)
            if call.name.startswith("mcp:") and self._mcp is not None:
                _, rest = call.name.split(":", 1)
                if "." in rest:
                    server, tool_name = rest.split(".", 1)
                    res = self._mcp.call(server, tool_name, call.arguments)
                    return True, str(res)
            return False, f"Unknown tool: {call.name}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Tool error ({call.name}): {exc}"

    def shutdown(self) -> None:
        if self._mcp is not None:
            self._mcp.shutdown_all()

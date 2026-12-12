"""Declarative markdown skills.

Layout::

    skills/<skill_name>/SKILL.md      YAML frontmatter + markdown instructions
    skills/<skill_name>/<any files>   supplementary material, read on demand

At startup only the frontmatter is read (the file is read up to the closing
``---``), so the index holds ``name``, ``description``, ``triggers`` and
``allowed_tools``. The body and supplementary files load only when a skill is
invoked (``/skill <name>``) or matched by a task. Nothing here touches the static
system prompt: ``Skill.prompt_block()`` is meant for the tail of a user message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SKILL_FILE = "SKILL.md"
_WORD = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")
_INVOKE = re.compile(r"^\s*/skill\s+([A-Za-z0-9_.-]+)\s*(.*)$", re.DOTALL)
MAX_SUPPLEMENT_BYTES = 200_000


class SkillError(RuntimeError):
    pass


# ----------------------------------------------------------------- frontmatter
def _scalar(text: str) -> Any:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        return [_scalar(p) for p in _split_inline(text[1:-1]) if p.strip()]
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "~", ""):
        return None
    return text


def _split_inline(text: str) -> list[str]:
    parts, buf, quote = [], "", ""
    for ch in text:
        if quote:
            buf += ch
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote, buf = ch, buf + ch
        elif ch == ",":
            parts.append(buf)
            buf = ""
        else:
            buf += ch
    parts.append(buf)
    return parts


def parse_frontmatter(text: str) -> dict[str, Any]:
    """YAML via PyYAML when installed; otherwise a small parser for the subset
    skills use: ``key: value``, inline ``[a, b]`` lists, ``- item`` lists and
    ``|`` / ``>`` blocks."""
    try:
        import yaml  # optional

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        pass
    except Exception as exc:  # yaml.YAMLError without importing its type eagerly
        raise SkillError(f"invalid frontmatter: {exc}") from exc

    data: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1
            continue
        if ":" not in line or line.startswith((" ", "\t")):
            raise SkillError(f"invalid frontmatter line: {line!r}")
        key, rest = line.split(":", 1)
        key, rest = key.strip(), rest.strip()
        i += 1
        if rest in ("|", ">", "|-", ">-"):
            block = []
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            data[key] = ("\n" if rest.startswith("|") else " ").join(block).strip()
        elif rest == "":
            items = []
            while i < len(lines) and lines[i].lstrip().startswith("- "):
                items.append(_scalar(lines[i].lstrip()[2:]))
                i += 1
            data[key] = items if items else None
        else:
            data[key] = _scalar(rest)
    return data


def _read_header(path: Path) -> tuple[str, int]:
    """Return (frontmatter text, line count of the header) without reading the body."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline()
        if first.strip() != "---":
            raise SkillError(f"{path}: must start with a '---' frontmatter block")
        lines, n = [], 1
        for line in fh:
            n += 1
            if line.strip() == "---":
                return "".join(lines), n
            lines.append(line)
    raise SkillError(f"{path}: frontmatter is not closed with '---'")


def _as_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(v.strip() for v in value.split(",") if v.strip())
    return tuple(str(v).strip() for v in value if str(v).strip())


# ----------------------------------------------------------------------- types
@dataclass(frozen=True)
class SkillHeader:
    name: str
    description: str
    triggers: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    path: Path  # the skill folder
    header_lines: int


@dataclass
class Skill:
    header: SkillHeader
    body: str
    files: list[str] = field(default_factory=list)  # supplementary files, relative to the skill folder

    @property
    def name(self) -> str:
        return self.header.name

    def read_file(self, rel: str) -> str:
        folder = self.header.path.resolve()
        target = (folder / rel).resolve()
        if folder not in target.parents or not target.is_file():
            raise SkillError(f"skill '{self.name}': no file {rel!r}")
        if target.stat().st_size > MAX_SUPPLEMENT_BYTES:
            raise SkillError(f"skill '{self.name}': {rel} is larger than {MAX_SUPPLEMENT_BYTES} bytes")
        return target.read_text(encoding="utf-8", errors="replace")

    def prompt_block(self) -> str:
        """Instructions to append at the END of a user message (keeps the cached prefix intact)."""
        tools = f"\nAllowed tools: {', '.join(self.header.allowed_tools)}" if self.header.allowed_tools else ""
        extra = f"\nSupporting files (ask to read): {', '.join(self.files)}" if self.files else ""
        return f"## Skill: {self.name}\n{self.body.strip()}{tools}{extra}"


@dataclass(frozen=True)
class SkillMatch:
    header: SkillHeader
    score: float


# -------------------------------------------------------------------- registry
class SkillRegistry:
    def __init__(self, roots: list[str | Path]):
        self.roots = [Path(r) for r in roots]
        self.headers: dict[str, SkillHeader] = {}
        self.errors: dict[str, str] = {}
        self._loaded: dict[str, Skill] = {}
        self.discover()

    def discover(self) -> None:
        """Index frontmatter only. Earlier roots win on duplicate names."""
        self.headers.clear()
        self.errors.clear()
        self._loaded.clear()
        for root in self.roots:
            if not root.is_dir():
                continue
            for folder in sorted(p for p in root.iterdir() if (p / SKILL_FILE).is_file()):
                try:
                    raw, n = _read_header(folder / SKILL_FILE)
                    meta = parse_frontmatter(raw)
                except (OSError, SkillError) as exc:
                    self.errors[folder.name] = str(exc)
                    continue
                name = str(meta.get("name") or folder.name).strip()
                desc = str(meta.get("description") or "").strip()
                if not desc:
                    self.errors[name] = f"{folder / SKILL_FILE}: 'description' is required"
                    continue
                if name in self.headers:
                    continue
                self.headers[name] = SkillHeader(name, desc, _as_list(meta.get("triggers")),
                                                 _as_list(meta.get("allowed_tools")), folder, n)

    @property
    def names(self) -> list[str]:
        return sorted(self.headers)

    def is_loaded(self, name: str) -> bool:
        return name in self._loaded

    def catalog(self) -> str:
        """One line per skill: cheap enough to show a model when it must choose."""
        return "\n".join(f"- {h.name}: {h.description}" for h in sorted(self.headers.values(), key=lambda h: h.name))

    def load(self, name: str) -> Skill:
        if name in self._loaded:
            return self._loaded[name]
        header = self.headers.get(name)
        if header is None:
            raise SkillError(f"unknown skill '{name}'. Available: {', '.join(self.names) or 'none'}")
        text = (header.path / SKILL_FILE).read_text(encoding="utf-8")
        body = "\n".join(text.splitlines()[header.header_lines:]).strip()
        files = sorted(p.relative_to(header.path).as_posix() for p in header.path.rglob("*")
                       if p.is_file() and p.name != SKILL_FILE and "__pycache__" not in p.parts)
        skill = Skill(header, body, files)
        self._loaded[name] = skill
        return skill

    def match(self, task: str, limit: int = 3, min_score: float = 1.0) -> list[SkillMatch]:
        """Rank skills by triggers found in the task. Uses headers only."""
        text = task.lower()
        words = set(_WORD.findall(text))
        scored: list[SkillMatch] = []
        for h in self.headers.values():
            score = 0.0
            for trig in h.triggers:
                t = trig.lower().strip()
                if not t:
                    continue
                if " " in t or "-" in t:
                    score += 2.0 if t in text else 0.0       # phrase trigger
                elif t in words:
                    score += 1.0                              # word trigger
            if h.name.lower() in text:
                score += 2.0
            if score >= min_score:
                scored.append(SkillMatch(h, score))
        scored.sort(key=lambda m: (-m.score, m.header.name))
        return scored[:limit]

    def resolve(self, text: str, auto_match: bool = True) -> tuple[list[Skill], str]:
        """Handle ``/skill <name> rest of task``; otherwise optionally auto-match.
        Returns (skills to apply, task text with the command removed)."""
        m = _INVOKE.match(text)
        if m:
            return [self.load(m.group(1))], m.group(2).strip()
        if auto_match:
            return [self.load(x.header.name) for x in self.match(text, limit=1)], text
        return [], text

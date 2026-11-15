"""Images in tool results, for the chat window (2026-11-14 overhaul).

A tool can hand back a picture three ways: a `data:image/...;base64,...` URI, a base64 field in its JSON output
({"image_base64": "..."}), or the path of an image file it wrote. find_images() turns each into a data URI the page
can show directly, so no file-serving route is needed.

Safety: a file is read only when it lies under an allowed folder (Ogun's own folder, the temp folder, the user's
Pictures folder), is a real image (checked by its first bytes, not its name) and is at most 8 MB; base64 is accepted only
when it decodes to a real image. Nothing is ever written.
"""
from __future__ import annotations

import base64
import binascii
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES = 6

_DATA_URI_RE = re.compile(r"data:image/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=\s]{100,}")
_EXT = r"\.(?:png|jpe?g|gif|webp)"
# Paths, most specific first: quoted (may hold spaces; JSON tool output quotes every path), drive-letter absolute
# (shortest match up to the first image extension), and relative paths without spaces.
_PATH_RES = (
    re.compile(r"[\"'`]([^\"'`\n<>|*?]{1,400}?" + _EXT + r")[\"'`]", re.I),
    re.compile(r"[A-Za-z]:[\\/][^\n\"'`<>|*?]*?" + _EXT + r"\b", re.I),
    re.compile(r"(?<![\w\\/.:-])(?:[\w.\-]+[\\/])*[\w.\-]+" + _EXT + r"\b", re.I),
)
_B64_FIELD_RE = re.compile(r'"(?:image|img|png|jpeg|picture|photo)?_?(?:b64|base64|data)"\s*:\s*"([A-Za-z0-9+/=]{200,})"',
                           re.I)
_MAGIC = ((b"\x89PNG\r\n\x1a\n", "png"), (b"\xff\xd8\xff", "jpeg"), (b"GIF87a", "gif"), (b"GIF89a", "gif"))


def _kind(head: bytes) -> Optional[str]:
    for magic, kind in _MAGIC:
        if head.startswith(magic):
            return kind
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def allowed_roots(app_root: Path) -> List[Path]:
    roots = [Path(app_root), Path(tempfile.gettempdir())]
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    roots.append(home / "Pictures")
    out = []
    for r in roots:
        try:
            out.append(r.resolve())
        except OSError:
            pass
    return out


def _inside(path: Path, roots: Iterable[Path]) -> bool:
    for r in roots:
        try:
            path.relative_to(r)
            return True
        except ValueError:
            continue
    return False


def _file_uri(path: Path, roots: List[Path]) -> Optional[str]:
    try:
        p = path.resolve()
        if not _inside(p, roots) or not p.is_file() or p.stat().st_size > MAX_IMAGE_BYTES:
            return None
        data = p.read_bytes()
    except OSError:
        return None
    kind = _kind(data[:16])
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii") if kind else None


def _b64_uri(b64: str) -> Optional[str]:
    try:
        data = base64.b64decode(b64[: (MAX_IMAGE_BYTES * 4) // 3 + 4], validate=False)
    except (binascii.Error, ValueError):
        return None
    kind = _kind(data[:16])
    return f"data:image/{kind};base64," + base64.b64encode(data).decode("ascii") if kind else None


def find_images(text: str, app_root: Path, base_dir: Optional[Path] = None) -> List[str]:
    """Data URIs for the images that `text` (a tool result or a reply) contains or points to."""
    text = str(text or "")
    out: List[str] = []
    for m in _DATA_URI_RE.finditer(text):
        uri = _b64_uri(re.sub(r"\s+", "", m.group(0).split(",", 1)[1]))
        if uri and uri not in out:
            out.append(uri)
    for m in _B64_FIELD_RE.finditer(text):
        uri = _b64_uri(m.group(1))
        if uri and uri not in out:
            out.append(uri)
    roots = allowed_roots(app_root)
    flat = text.replace("\\\\", "\\")
    raws = []
    for rx in _PATH_RES:
        for m in rx.finditer(flat):
            r = (m.group(1) if m.groups() else m.group(0)).strip().strip("'\"`")
            if r not in raws:
                raws.append(r)
    for raw in raws:
        # Folder names may contain spaces, so "saved to workspace/cat.png" matches as a whole: try each tail too.
        tails = [raw] + [raw[i + 1:] for i, ch in enumerate(raw) if ch == " "]
        done = False
        for tail in tails:
            p = Path(tail.strip())
            candidates = [p] if p.is_absolute() else [Path(base_dir or app_root) / p, Path(app_root) / p]
            for c in candidates:
                uri = _file_uri(c, roots)
                if uri:
                    if uri not in out:
                        out.append(uri)
                    done = True
                    break
            if done:
                break
        if len(out) >= MAX_IMAGES:
            break
    return out[:MAX_IMAGES]

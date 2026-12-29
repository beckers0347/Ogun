"""Safe workspace primitives: path-confined file I/O, search, and subprocess execution."""

from __future__ import annotations

import os
import re
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

from .types import CommandResult

DEFAULT_EXCLUDES = frozenset(
    {".git", ".hg", ".svn", "venv", ".venv", "env", "node_modules", "__pycache__",
     "dist", "build", "target", "obj", ".next", ".nuxt", "coverage",
     ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".idea", ".vscode", ".vs",
     # Unreal Engine & Godot generated/cache directories (prevent multi-GB scans)
     "Binaries", "Intermediate", "Saved", "DerivedDataCache", ".godot", ".import", ".mono"}
)

# Binary & 3D/media asset extensions never read as text source files when scanning a workspace.
BINARY_ASSET_SUFFIXES = frozenset({
    ".blend", ".blend1", ".blend2", ".fbx", ".glb", ".gltf", ".obj", ".mtl", ".stl", ".ply", ".dae", ".abc", ".usdc", ".usd",
    ".uasset", ".umap", ".ubulk", ".uexp", ".pak", ".casc",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tga", ".exr", ".hdr", ".dds", ".ico", ".psd",
    ".wav", ".mp3", ".ogg", ".flac", ".mp4", ".mov", ".webm", ".mkv",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".bin",
    ".exe", ".dll", ".so", ".dylib", ".pdb", ".lib", ".a", ".o", ".pyc", ".pyd", ".woff", ".woff2", ".ttf", ".otf",
})


class WorkspaceError(ValueError):
    pass


class Workspace:
    def __init__(self, root: str | os.PathLike[str], excludes: frozenset[str] = DEFAULT_EXCLUDES):
        self.root = Path(root).resolve()
        self.excludes = excludes

    def resolve(self, rel: str | os.PathLike[str]) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise WorkspaceError(f"Path escapes workspace: {rel}")
        return path

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def read(self, rel: str) -> str:
        return self.resolve(rel).read_text(encoding="utf-8", errors="replace")

    def write(self, rel: str, text: str) -> None:
        """Atomic write: temp file in the same directory, then replace."""
        path = self.resolve(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".ogun.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)

    def exists(self, rel: str) -> bool:
        return self.resolve(rel).exists()

    def iter_files(self, suffixes: Sequence[str] | None = None) -> Iterator[Path]:
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = [d for d in dirnames if d not in self.excludes and not d.endswith(".egg-info")]
            for name in filenames:
                if suffixes is None:
                    if Path(name).suffix.lower() in BINARY_ASSET_SUFFIXES:
                        continue
                    yield Path(dirpath) / name
                elif name.endswith(tuple(suffixes)):
                    yield Path(dirpath) / name

    def search(self, pattern: str, suffixes: Sequence[str] | None = None, max_hits: int = 200) -> list[tuple[str, int, str]]:
        rx = re.compile(pattern)
        hits: list[tuple[str, int, str]] = []
        for path in self.iter_files(suffixes):
            try:
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    for i, line in enumerate(fh, 1):
                        if rx.search(line):
                            hits.append((self.rel(path), i, line.rstrip()))
                            if len(hits) >= max_hits:
                                return hits
            except OSError:
                continue
        return hits

    def run(self, args: Sequence[str], timeout: float = 120.0, cwd: str | None = None,
            max_output: int = 20_000) -> CommandResult:
        """Run without a shell. Output is truncated from the front so the tail
        (where tracebacks end) is kept."""
        start = time.perf_counter()
        workdir = self.resolve(cwd) if cwd else self.root
        try:
            # stdin is closed: a program that calls input() fails at once instead of hanging until the timeout.
            # PYTHONDONTWRITEBYTECODE prevents fast Best-of-N trials from importing stale .pyc files
            # written within the same 1-second mtime granularity.
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            proc = subprocess.run(list(args), cwd=workdir, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                  timeout=timeout, encoding="utf-8", errors="replace", env=env)
            return CommandResult(tuple(args), proc.returncode, proc.stdout[-max_output:],
                                 proc.stderr[-max_output:], time.perf_counter() - start)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            return CommandResult(tuple(args), -1, out[-max_output:], f"Timed out after {timeout}s",
                                 time.perf_counter() - start, timed_out=True)
        except FileNotFoundError as exc:
            return CommandResult(tuple(args), 127, "", str(exc), time.perf_counter() - start)

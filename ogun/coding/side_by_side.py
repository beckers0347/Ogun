"""Run the same cases against the original and the changed version of some code.

Copied next to a ``before/`` and an ``after/`` folder together with a ``cases.py`` the model wrote, then run as a
script. The model used to write the process handling too, and a Windows path in its generated code made both versions
fail the same way, which looked like "no differences". Cases therefore only say what to call:

    case("tie", lambda load: load("shop").best([("a", 1), ("b", 1)]))
    cli("add then list", "notes.py", ["add", "milk"], ["list"], files={"notes.json": "[]"})

Prints one line per case: ``CASE name | before: ... | after: ...``. Every function a case calls is then called again
with variations of the same arguments (a second record with the same key, reversed, empty, one off), because people and
models both forget those. Only variations where the two versions disagree are printed. Standard library only.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CASE_TIMEOUT_S = 12.0
MAX_CASES = 24
AUTO = 1000                # index of the first generated variation
AUTO_SECONDS = 6.0         # time for all of them together, per version
AUTO_PER_FUNCTION = 40
AUTO_SHOWN = 8
# Generated arguments never go to code that deletes files, starts programs or uses the network.
_RISKY = re.compile(r"rmtree|unlink|os\.remove|\.rename|subprocess|os\.system|socket|urlopen|requests|smtplib|ctypes")
SHOWN_CHARS = 220
SLOW_ENOUGH_TO_SHOW_S = 0.05

_cases: list[tuple[str, Callable[[Path], str]]] = []
_file_cases: list[tuple[str, str, tuple, dict, str]] = []  # every cli case that was given files
_calls: dict[tuple[str, str, str], tuple[tuple, dict]] = {}  # (module, function, arguments) -> arguments as first given


class _Recorder:
    """A module under test that remembers which of its functions a case called, and with what."""

    def __init__(self, module):
        self.__dict__["_module"] = module

    def __getattr__(self, name: str):
        module = self.__dict__["_module"]
        value = getattr(module, name)
        if not isinstance(value, types.FunctionType) or value.__module__ != module.__name__:
            return value

        def call(*args, **kwargs):
            with contextlib.suppress(Exception):
                shown = repr((args, kwargs))
                if len(shown) < 800:
                    _calls.setdefault((module.__name__, name, shown), copy.deepcopy((args, kwargs)))
            return value(*args, **kwargs)

        return call

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_module"], name, value)


def _load(name: str) -> _Recorder:
    return _Recorder(importlib.import_module(name))


def _other(value):
    """A different value of the same kind."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + 1000  # far enough not to collide with the next record's number
    return value + "_2" if isinstance(value, str) else value


def _variations(value) -> Iterator[tuple[str, object]]:
    if isinstance(value, bool):
        yield "flipped", not value
    elif isinstance(value, (int, float)):
        yield from ((f"{value} -> {v}", v) for v in (value - 1, value + 1, 0) if v != value)
    elif isinstance(value, (list, tuple)) and value:
        kind = type(value) if type(value) in (list, tuple) else list
        items, first = list(value), value[0]
        if isinstance(first, dict):
            for key in list(first)[:5]:
                twin = {k: v if k == key else _other(v) for k, v in first.items()}
                yield f"plus a second record with the same {key!r}", kind([*items, twin])
        elif isinstance(first, tuple) and type(first) is tuple:
            for at in range(min(len(first), 4)):
                twin = tuple(v if i == at else _other(v) for i, v in enumerate(first))
                yield f"plus a second row with the same item {at}", kind([*items, twin])
        yield "first item repeated at the end", kind([*items, first])
        yield "reversed", kind(items[::-1])
        yield "empty", kind([])


def _run_variations(version: Path, out) -> int:
    stop = time.perf_counter() + AUTO_SECONDS
    index, per_function = AUTO, Counter()
    for (module, name, _), (args, kwargs) in list(_calls.items()):
        source = version / (module.replace(".", "/") + ".py")
        if not source.is_file() or _RISKY.search(source.read_text(encoding="utf-8", errors="replace")):
            continue
        for at, arg in enumerate(args):
            for what, varied in _variations(arg):
                if time.perf_counter() > stop or per_function[name] >= AUTO_PER_FUNCTION:
                    break
                per_function[name] += 1
                given = copy.deepcopy([varied if i == at else a for i, a in enumerate(args)])
                was = repr(given)
                try:
                    with contextlib.redirect_stdout(io.StringIO()) as printed:
                        value = getattr(importlib.import_module(module), name)(*given, **copy.deepcopy(kwargs))
                        result = _short(value)
                    result += f" printed: {_short(printed.getvalue().strip())}" if printed.getvalue().strip() else ""
                except (Exception, SystemExit) as exc:
                    result = f"ERROR {type(exc).__name__}"
                if repr(given) != was:
                    result += " (and it changed the caller's data)"
                label = f"{name}({_short(', '.join(map(repr, args)))}) with argument {at + 1} {what}"
                print(json.dumps([index, label, result]), file=out, flush=True)
                index += 1
    return index


def _write_files(folder: str, files: dict[str, str | bytes] | None) -> None:
    for rel, data in (files or {}).items():
        target = Path(folder, rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if isinstance(data, bytes) else str(data).encode("utf-8"))


def case(name: str, fn: Callable | str, *rest: Any, files: dict[str, str | bytes] | None = None, stdin: str = "") -> None:
    """``fn(load)`` returns the value to compare; ``load("module")`` imports it from the version under test.
    It runs in a fresh folder holding ``files``. Models mix the two calls up: a script name here means ``cli``."""
    if isinstance(fn, str):
        return cli(name, fn, *rest, files=files, stdin=stdin)
    files = files or next((r for r in rest if isinstance(r, dict)), None)

    def run(version: Path) -> str:
        sys.path.insert(0, str(version))
        printed = io.StringIO()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            _write_files(tmp, files)
            os.chdir(tmp)
            try:
                with contextlib.redirect_stdout(printed):
                    value = fn(_load)
            finally:
                os.chdir(HERE)
        text = printed.getvalue().strip()
        return _short(value) + (f" printed: {_short(text)}" if text else "")

    _cases.append((str(name), run))


def cli(name: str, script: str, *runs: Any, files: dict[str, str | bytes] | None = None, stdin: str = "") -> None:
    """Run ``script`` once per argument list, one after the other, in a fresh folder holding ``files``."""
    given = dict(files or next((r for r in runs if isinstance(r, dict)), {}))
    runs = tuple(r for r in runs if not isinstance(r, dict))
    if runs and all(isinstance(r, str) for r in runs):  # cli("n", "x.py", "add", "milk") means one run
        runs = (list(runs),)
    runs = tuple([str(r)] if isinstance(r, (str, int)) else list(r) for r in runs) or ([],)
    if given:
        _file_cases.append((str(name), script, runs, given, stdin))

    def run(version: Path) -> str:
        return _run_script(version, script, runs, given, stdin)

    _cases.append((str(name), run))


def _run_script(version: Path, script: str, runs: tuple, files: dict, stdin: str) -> str:
    shown = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _write_files(tmp, files)
        for argv in runs or ([],):
            argv = [argv] if isinstance(argv, str) else argv
            res = subprocess.run([sys.executable, "-X", "utf8", str(version / script), *map(str, argv)], cwd=tmp,
                                 input=stdin, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 timeout=CASE_TIMEOUT_S)
            err = res.stderr.strip()
            if "Traceback" in err:
                err = "CRASH " + err.splitlines()[-1]
            shown.append(f"exit {res.returncode} {_short(res.stdout.strip())}"
                         + (f" stderr: {_short(err)}" if err else ""))
    return " ; ".join(shown)


def _damaged(data: str | bytes) -> Iterator[tuple[str, bytes | None]]:
    """The states real files turn up in."""
    raw = data if isinstance(data, bytes) else str(data).encode("utf-8")
    lines = raw.splitlines(keepends=True)
    yield "saved by Excel as UTF-8 with a BOM", b"\xef\xbb\xbf" + raw
    yield "saved in an old Windows encoding with an accented letter", raw.rstrip(b"\r\n") + b"\xe9\n"
    yield "empty", b""
    if len(lines) > 1:
        yield "with only its first line", lines[0]
        junk = b",".join(b"???" for _ in lines[0].split(b","))
        yield "with one broken row after its good rows", raw.rstrip() + b"\n" + junk + b"\n"
        yield "cut off in the middle of its last line", raw.rstrip()[:-max(1, len(lines[-1].strip()) // 2)]
        yield "with a blank line at the end", raw.rstrip() + b"\n\n"
    yield "missing", None


def _run_damaged_files(version: Path, out, index: int) -> None:
    stop, seen = time.perf_counter() + AUTO_SECONDS, set()
    for name, script, runs, files, stdin in _file_cases:
        source = version / script
        if script in seen or not source.is_file() or _RISKY.search(source.read_text(encoding="utf-8", errors="replace")):
            continue
        seen.add(script)  # one well-formed example per script is enough
        for rel, data in files.items():
            for what, damaged in _damaged(data):
                if time.perf_counter() > stop:
                    return
                changed = {k: v for k, v in files.items() if k != rel} | ({} if damaged is None else {rel: damaged})
                try:
                    result = _run_script(version, script, runs, changed, stdin)
                except subprocess.TimeoutExpired:
                    result = "TIMED OUT"
                print(json.dumps([index, f"{name}, but {rel} is {what}", result]), file=out, flush=True)
                index += 1


def _short(value: object) -> str:
    if isinstance(value, Iterator):
        value = list(value)
    text = value if isinstance(value, str) else re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(value))
    text = text.replace("\r", "").replace("\n", "\\n")
    return text if len(text) <= SHOWN_CHARS else f"{text[:SHOWN_CHARS]}... ({len(text)} characters)"


def _define_cases(source: str) -> None:
    """Run cases.py. If that fails, run its top-level statements one by one: a mistake in one case must not cost the
    other eleven."""
    names = {"case": case, "cli": cli}
    try:
        exec(compile(source, "cases.py", "exec"), names)
        return
    except Exception as exc:
        problem = exc
    _cases.clear()
    _file_cases.clear()
    for chunk in re.split(r"\n(?=[A-Za-z_@#])", source):
        with contextlib.suppress(Exception):
            exec(compile(chunk, "cases.py", "exec"), names)
    if not _cases:
        raise problem


def _child(version: str, start: int) -> None:
    out = sys.stdout
    sys.path.insert(0, str(HERE))
    sys.modules["side_by_side"] = sys.modules[__name__]  # cases.py registers into this running copy
    sys.modules["cases"] = sys.modules[__name__]  # and "from cases import case", which models add anyway, works too
    _define_cases((HERE / "cases.py").read_text(encoding="utf-8"))
    for index, (name, run) in enumerate(_cases[:MAX_CASES]):
        if index < start:
            continue
        for module in [m for m, obj in sys.modules.items() if str(HERE / version) in str(getattr(obj, "__file__", ""))]:
            del sys.modules[module]  # every case starts from a fresh import
        began = time.perf_counter()
        try:
            result = run(HERE / version)
        except subprocess.TimeoutExpired:
            result = f"TIMED OUT after {CASE_TIMEOUT_S:.0f} s"
        except (Exception, SystemExit) as exc:
            result = f"ERROR {type(exc).__name__}: {_short(str(exc))}"
        took = time.perf_counter() - began
        if took >= SLOW_ENOUGH_TO_SHOW_S:
            result += f" [{took:.2f} s]"
        print(json.dumps([index, name, result]), file=out, flush=True)
    os.chdir(HERE)
    sys.path.insert(0, str(HERE / version))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp)
        try:
            index = _run_variations(HERE / version, out)
        finally:
            os.chdir(HERE)
    _run_damaged_files(HERE / version, out, index)


def _results(version: str) -> dict[int, tuple[str, str]]:
    """All case results for one version. A case that hangs is recorded and the rest still run."""
    done: dict[int, tuple[str, str]] = {}
    start = 0
    while start < MAX_CASES:
        proc = subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), version, str(start)],
                                cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        lines: queue.Queue[str | None] = queue.Queue()
        errors: list[str] = []

        def read(stream=proc.stdout, sink=lines) -> None:
            for line in stream:
                sink.put(line)
            sink.put(None)

        def read_errors(stream=proc.stderr, sink=errors) -> None:
            sink.extend(stream)

        threading.Thread(target=read, daemon=True).start()
        watcher = threading.Thread(target=read_errors, daemon=True)
        watcher.start()
        hung = False
        while True:
            try:
                line = lines.get(timeout=CASE_TIMEOUT_S + 3)
            except queue.Empty:
                hung = True
                break
            if line is None:
                break
            with contextlib.suppress(ValueError, TypeError):
                index, name, result = json.loads(line)
                done[index] = (name, result)
                start = index + 1
        proc.kill()
        proc.wait()
        if not hung:
            watcher.join(2)
            if not done and errors:
                print("cases.py did not run: " + errors[-1].strip())
            break
        if start >= AUTO:
            break  # a generated input that never ends; the cases themselves are complete
        done[start] = ("", f"TIMED OUT after {CASE_TIMEOUT_S:.0f} s")
        start += 1
    return done


def main() -> None:
    found: dict[str, dict[int, tuple[str, str]]] = {}
    threads = [threading.Thread(target=lambda v=v: found.__setitem__(v, _results(v))) for v in ("before", "after")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    before, after = found["before"], found["after"]
    for index in sorted(i for i in set(before) | set(after) if i < AUTO):
        old, new = before.get(index, ("", "did not run")), after.get(index, ("", "did not run"))
        print(f"CASE {old[0] or new[0] or index} | before: {old[1]} | after: {new[1]}")
    # Matched by label: a case that hung in one version shifts that version's numbering.
    was, now = ({label: result for i, (label, result) in side.items() if i >= AUTO} for side in (before, after))
    both = [label for label in was if label in now]
    different = [label for label in both if was[label] != now[label] or "CRASH" in now[label]]
    different.sort(key=lambda label: "CRASH" not in now[label])
    if both:
        print(f"CASE generated: {len(both)} inputs | before: - | after: {len(different)} differ or still crash")
    for label in different[:AUTO_SHOWN]:
        print(f"CASE generated: {label} | before: {was[label]} | after: {now[label]}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        _child(sys.argv[1], int(sys.argv[2]))
    else:
        main()

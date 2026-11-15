"""Plugins that need a package the app's Python doesn't have (vendored copy; edit the canonical shared_kit and re-sync).

Live 2026-11-14: "Build me a plugin that generates images from text" ran 53 attempts in 83 minutes without an end.
Every draft imported something the plugin Python lacks (PIL, then requests to a made-up web API; one "test" was just
`pip install Pillow`). The builder treated each ModuleNotFoundError as an ordinary bug, so with no attempt limit it
fixed, restarted from scratch and fixed again forever. The model was never told what it could import either.
Told what it could import, the model then FAKED the result instead ("# Simulate a successful response", returning
https://example.com/image.png), and a fake that handled empty input would have been installed as a working plugin.

  packages_note()        prompt line: what plugins can import here (only when the list is short enough to be useful)
  missing_modules(code)  top-level modules the code imports that this Python can't find (guarded imports excluded)
  fake_result_problems   a tool that only pretends to do the work (simulated responses, example.com results)
  CANNOT_BUILD_NOTE /    an honest way out: the model names what it would need instead of faking it
    cannot_build(reply)
  install_packages()     pip-installs what a draft imports (owner's choice 2026-11-14: builds research and execute
                         instead of saying no); torch comes from the CUDA wheel index when an NVIDIA GPU is present
  DependencyGuard        counts attempts whose packages could NOT be installed (a made-up name, a failed download);
                         after STOP_AFTER the build stops with the pip command. Fakes are rejected, never a stop.
"""
from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from typing import Callable, Iterable, List, Optional, Tuple

# Three attempts: the first two get direct feedback ("X is not installed, use the standard library"); a third draft
# that still needs it means the request can't be done without it.
STOP_AFTER = 3

PIP_NAMES = {
    "PIL": "Pillow", "cv2": "opencv-python", "yaml": "PyYAML", "sklearn": "scikit-learn", "bs4": "beautifulsoup4",
    "skimage": "scikit-image", "dateutil": "python-dateutil", "docx": "python-docx", "pptx": "python-pptx",
    "fitz": "PyMuPDF", "Crypto": "pycryptodome", "win32api": "pywin32", "win32con": "pywin32",
    "win32gui": "pywin32", "dotenv": "python-dotenv", "magic": "python-magic", "serial": "pyserial",
    "usb": "pyusb", "OpenSSL": "pyOpenSSL", "jwt": "PyJWT", "attr": "attrs",
}
_TOOLING = {"pip", "setuptools", "wheel", "_distutils_hack", "pkg_resources", "distutils"}
_NO_MODULE_RE = re.compile(r"No module named '([A-Za-z_][\w.]*)'")
_GUARD_EXC = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}

# Comments that admit the code only pretends (the live drafts: "# Simulate a successful response", "# For
# demonstration, we'll simulate a successful response"). The validators already reject mock/stub/placeholder.
_FAKE_COMMENT_RE = re.compile(
    r"#.*\b(?:simulat\w*|for demonstration|demo purposes|for (?:the )?sake of (?:this )?example|"
    r"would (?:call|use|send|generate) (?:a|an|the) |in (?:a )?(?:real|production) (?:implementation|scenario|app\w*)|"
    r"replace (?:this )?with (?:a |an )?(?:real|actual)|hard-?coded (?:response|result|output))", re.I)
_FAKE_URL_RE = re.compile(r"https?://(?:[\w-]+\.)*example\.(?:com|org|net)\b", re.I)
_CANNOT_RE = re.compile(r"^\s*`*CANNOT_BUILD\s*:\s*(.+?)`*\s*$", re.M)

CANNOT_BUILD_NOTE = (
    "If the request cannot really be done with what plugins can import here, do NOT fake it (no simulated responses, "
    "no example.com results, no hard-coded outputs): reply with exactly one line instead of code: "
    "`CANNOT_BUILD: <pip packages it needs> - <one-line reason>`.")

AUTO_INSTALL_NOTE = (
    "PACKAGES: use the real library the job needs (for example diffusers + torch to generate images, Pillow to edit "
    "them, requests for HTTP): any pip package the tool imports is installed automatically before its test runs. "
    "Never fake a result (no simulated responses, no example.com URLs, no hard-coded outputs).")

# A package name pip may be given: no options, URLs or paths (the names come from model-written code).
_PIP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
# torch from PyPI is CPU-only on Windows; on an NVIDIA machine it comes from PyTorch's CUDA index (cu128: RTX 50xx).
_TORCH_PKGS = {"torch", "torchvision", "torchaudio"}
TORCH_INDEX = os.environ.get("KIT_TORCH_INDEX", "https://download.pytorch.org/whl/cu128")
# Plugins on these libraries load large models: their tests and runs get HEAVY_TIMEOUT_S instead of 30 s.
HEAVY_MODULES = {"torch", "diffusers", "transformers", "tensorflow", "keras", "jax", "onnxruntime", "accelerate",
                 "sentence_transformers", "whisper", "ultralytics", "llama_cpp", "vllm", "TTS", "bark"}
try:
    HEAVY_TIMEOUT_S = float(os.environ.get("KIT_HEAVY_PLUGIN_TIMEOUT", "1800"))
except ValueError:
    HEAVY_TIMEOUT_S = 1800.0


def is_installed(module: str) -> bool:
    """True when this Python can import the top-level module (standard library, site-packages or the app itself)."""
    if module in sys.builtin_module_names or module in getattr(sys, "stdlib_module_names", ()):
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _guarded(handlers) -> bool:
    for h in handlers:
        if h.type is None:
            return True
        names = [h.type] if not isinstance(h.type, ast.Tuple) else list(h.type.elts)
        if any(getattr(n, "id", getattr(n, "attr", "")) in _GUARD_EXC for n in names):
            return True
    return False


def imported_modules(code: str) -> List[str]:
    """Top-level names of the absolute imports in `code`, in order, skipping imports inside try/except ImportError
    (an optional dependency with a fallback is fine)."""
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    out: List[str] = []

    def visit(node, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            g = guarded or _guarded(node.handlers)
            for child in node.body:
                visit(child, g)
            for part in (node.handlers, node.orelse, node.finalbody):
                for child in part:
                    visit(child, guarded)
            return
        if not guarded:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                if top not in out:
                    out.append(top)
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(tree, False)
    return out


def missing_modules(code: str, local: Iterable[str] = ()) -> List[str]:
    """Modules `code` imports that this Python can't find. `local` names modules the app provides at test time."""
    skip = set(local)
    return [m for m in imported_modules(code) if m not in skip and not is_installed(m)]


def missing_from_output(text: str, local: Iterable[str] = ()) -> List[str]:
    """Modules a test run reported missing ("No module named 'x'") that are still not installed."""
    skip = set(local)
    out: List[str] = []
    for name in _NO_MODULE_RE.findall(text or ""):
        top = name.split(".")[0]
        if top not in skip and top not in out and not is_installed(top):
            out.append(top)
    return out


def pip_name(module: str) -> str:
    return PIP_NAMES.get(module, module)


def installed_packages(limit: int = 40) -> Optional[List[str]]:
    """Third-party distributions installed for this Python, or None when there are more than `limit` (a long list
    only bloats the prompt; such an environment is not the one that runs out of packages)."""
    try:
        from importlib.metadata import distributions
        names = sorted({(d.metadata["Name"] or "").strip() for d in distributions()} - {""}, key=str.lower)
    except Exception:
        return None
    names = [n for n in names if n.lower().replace("-", "_") not in _TOOLING]
    return None if len(names) > limit else names


def is_heavy(code: str) -> bool:
    """True when the code imports a library that loads large models (see HEAVY_MODULES)."""
    return any(m in HEAVY_MODULES for m in imported_modules(code))


def install_packages(modules: Iterable[str], python: Optional[str] = None, log: Callable[[str], None] = print,
                     timeout: float = 3600.0) -> Tuple[List[str], List[str]]:
    """pip-install the packages for `modules` into `python` (default: this interpreter). Returns (installed modules,
    failed modules). Names that aren't plain package names are refused, never passed to pip."""
    python = python or sys.executable
    wanted = [m for m in dict.fromkeys(modules) if m]
    if os.environ.get("KIT_PIP_INSTALL", "1").strip().lower() in ("0", "false", "no", "off"):
        log(f"[Packages] Not installing {', '.join(wanted)}: package installs are off (KIT_PIP_INSTALL=0).")
        return [], wanted
    bad = [m for m in wanted if not _PIP_NAME_RE.match(pip_name(m))]
    good = [m for m in wanted if m not in bad]
    if bad:
        log(f"[Packages] Refusing to install {', '.join(repr(b) for b in bad)}: not a package name.")
    gpu = shutil.which("nvidia-smi") is not None
    groups = []
    torch_mods = [m for m in good if pip_name(m).lower() in _TORCH_PKGS]
    if torch_mods:
        groups.append((torch_mods, ["--index-url", TORCH_INDEX] if gpu else []))
    other = [m for m in good if m not in torch_mods]
    if other:
        groups.append((other, []))
    installed: List[str] = []
    failed: List[str] = list(bad)
    for mods, extra in groups:
        pkgs = list(dict.fromkeys(pip_name(m) for m in mods))
        size = " (a large download, this can take a while)" if any(p.lower() in _TORCH_PKGS | {"tensorflow"}
                                                                   for p in pkgs) else ""
        log(f"[Packages] Installing {', '.join(pkgs)}{size}...")
        try:
            r = subprocess.run([python, "-m", "pip", "install", "--disable-pip-version-check", *extra, *pkgs],
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               stdin=subprocess.DEVNULL, timeout=timeout)
            ok, detail = r.returncode == 0, (r.stderr or r.stdout or "").strip().splitlines()[-1:] or [""]
        except Exception as exc:  # noqa: BLE001 - a failed install is reported, not raised
            ok, detail = False, [f"{type(exc).__name__}: {exc}"]
        importlib.invalidate_caches()
        for m in mods:
            (installed if ok else failed).append(m)
        log(f"[Packages] {'Installed' if ok else 'Install failed'}: {', '.join(pkgs)}"
            + ("" if ok else f" ({detail[0][:200]})"))
    return installed, failed


def packages_from_text(text: str) -> List[str]:
    """Package names from a 'CANNOT_BUILD: diffusers, torch - reason' line (the part before the reason)."""
    head = re.split(r"\s*:\s|\s[-\u2013\u2014]\s|\.\s", text or "", maxsplit=1)[0]
    out = []
    for tok in re.split(r"[,\s]+|\band\b", head):
        tok = tok.strip("`'\"()[]").strip()
        if tok and _PIP_NAME_RE.match(tok) and tok.lower() not in ("and", "or", "the", "a", "python", "pip") \
                and tok not in out:
            out.append(tok)
    return out[:8]


def packages_note(limit: int = 40) -> str:
    """One prompt paragraph on what a plugin may import here ('' when the environment has many packages)."""
    pkgs = installed_packages(limit)
    if pkgs is None:
        return ""
    if not pkgs:
        return ("PACKAGES: only the Python standard library is installed for plugins. Do not import any third-party "
                "package (no requests, PIL, numpy, ...): use urllib, json, struct, zlib, etc. instead.")
    return ("PACKAGES: plugins can import only the Python standard library and these installed packages: "
            + ", ".join(pkgs) + ". Importing anything else fails with ModuleNotFoundError.")


_URL_RE = re.compile(r"^https?://\S+$", re.I)


def _function_strings(tree) -> set:
    """String constants used inside function bodies (docstrings excluded)."""
    found = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = fn.body[1:] if (fn.body and isinstance(fn.body[0], ast.Expr)
                                   and isinstance(getattr(fn.body[0], "value", None), ast.Constant)) else fn.body
            for stmt in body:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        found.add(node.value)
    return found


def _expected_values(test_code: str) -> set:
    """String results the test expects: the second item of each (kwargs, expected) case, and the strings inside it."""
    try:
        tree = ast.parse(test_code or "")
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) == 2 and isinstance(node.elts[0], ast.Dict):
            for sub in ast.walk(node.elts[1]):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    out.add(sub.value)
    return out


def fake_result_problems(code: str, test_code: str = "") -> List[str]:
    """Signs that the tool only pretends to do the work: 'simulate'-style comments, example.com URLs used as values
    inside functions (docstrings, descriptions and schema examples don't count), and, with the test, a URL result
    the test expects that the tool simply hard-codes (the test then only confirms the fake: live 2026-11-14)."""
    out: List[str] = []
    for line in (code or "").splitlines():
        m = _FAKE_COMMENT_RE.search(line)
        if m:
            out.append(f"comment '{line.strip()[:90]}'")
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return out
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = fn.body[1:] if (fn.body and isinstance(fn.body[0], ast.Expr)
                               and isinstance(getattr(fn.body[0], "value", None), ast.Constant)) else fn.body
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and _FAKE_URL_RE.search(node.value):
                    item = f"made-up result '{node.value[:80]}' in {fn.name}()"
                    if item not in out:
                        out.append(item)
    if test_code:
        consts = _function_strings(tree)
        for value in sorted(_expected_values(test_code)):
            if _URL_RE.match(value) and value in consts:
                item = f"the test expects '{value[:80]}', which the tool returns as a fixed value"
                if item not in out and not any(value[:80] in o for o in out):
                    out.append(item)
    return out


def fake_feedback(problems: List[str]) -> str:
    return ("FAKE RESULT: the tool only pretends to do the work (" + "; ".join(problems[:3]) + "). A plugin must do "
            "the real work: import the real library the job needs (missing pip packages are installed "
            "automatically) and return real results.")


def cannot_build(reply: str) -> str:
    """The text after 'CANNOT_BUILD:' when the model says the request can't be done here, else ''."""
    m = _CANNOT_RE.search(reply or "")
    return m.group(1).strip() if m else ""


def missing_feedback(modules: List[str]) -> str:
    """Failure text for a draft that imports something not installed (no test run needed to know it fails)."""
    names = ", ".join(f"'{m}'" for m in modules)
    return (f"ModuleNotFoundError: the tool imports {names}, which is not installed in the Python that runs plugins, "
            "so it can never pass. Rewrite the tool without it, using only the Python standard library"
            + (" or the installed packages listed above." if installed_packages() else "."))


class DependencyGuard:
    """Counts attempts that needed a package this Python lacks; stop() says when to give up."""

    def __init__(self, stop_after: int = STOP_AFTER, local: Iterable[str] = ()) -> None:
        self.stop_after = stop_after
        self.local = tuple(local)
        self.attempts = 0
        self.modules: List[str] = []
        self.fakes: List[str] = []

    def _count(self, mods: List[str]) -> List[str]:
        if mods:
            self.attempts += 1
            self.modules += [m for m in mods if m not in self.modules]
        return mods

    def check_code(self, tool_code: str) -> List[str]:
        """Before a test run: the draft's missing imports (counted as one attempt when there are any)."""
        return self._count(missing_modules(tool_code, self.local))

    def check_output(self, output: str) -> List[str]:
        """After a failed test run: modules the run reported missing that are still not installed."""
        return self._count(missing_from_output(output, self.local))

    def check_fake(self, tool_code: str, test_code: str = "") -> List[str]:
        """Before a test run: signs the draft fakes its result. Rejected every time, but not counted toward stop():
        the build goes on (with the fake named in the feedback) until the user stops it."""
        probs = fake_result_problems(tool_code, test_code)
        self.fakes += [p for p in probs if p not in self.fakes]
        return probs

    def ensure(self, modules: List[str], python: Optional[str] = None, log: Callable[[str], None] = print
               ) -> List[str]:
        """Install `modules`; returns the ones still missing (counted toward stop() as one attempt)."""
        if not modules:
            return []
        _done, failed = install_packages(modules, python, log)
        return self._count(failed)

    def stop(self) -> bool:
        return self.attempts >= self.stop_after

    def cannot_build_message(self, reason: str, python: Optional[str] = None) -> str:
        python = python or sys.executable
        return (f"Stopped building this plugin: the model says it can't be done with what this app's plugins can "
                f"use: {reason[:300]}. Nothing was registered. Install what it names into the plugin Python "
                f"(\"{python}\" -m pip install <package>) or narrow the request, then ask again.")

    def stop_message(self, python: Optional[str] = None) -> str:
        python = python or sys.executable
        if not self.modules:
            have = installed_packages()
            what = ("the standard library" + (" and " + ", ".join(have) if have else "")) if have is not None \
                else "the installed packages"
            return (f"Stopped building this plugin: {self.attempts} drafts could only fake the result "
                    f"({'; '.join(self.fakes[:2])}), so it can't really be done with {what}. Nothing was "
                    f"registered. It likely needs a package that isn't installed: install it into the plugin Python "
                    f"(\"{python}\" -m pip install <package>) or narrow the request, then ask again.")
        pips = []
        for m in self.modules:
            if pip_name(m) not in pips:
                pips.append(pip_name(m))
        mods = ", ".join(m if pip_name(m) == m else f"{m} (pip package {pip_name(m)})" for m in self.modules)
        many = len(self.modules) > 1
        return (f"Stopped building this plugin: it needs {mods}, which {'are' if many else 'is'} not installed in the "
                f"Python that runs this app's plugins, and {self.attempts} attempts could not do without "
                f"{'them' if many else 'it'}. Nothing was registered. To allow it, install "
                f"{'the packages' if many else 'the package'} and ask again:\n  \"{python}\" -m pip install "
                f"{' '.join(pips)}")

"""Safe, rollback-protected self-updater for local and live-server Ogun instances.

Stdlib only (zero upward layer imports). Supports:
1. Checking `origin/<branch>` for new commits pushed by the user or Claude Code.
2. Drain-safe fast-forward updates with a mandatory pre-restart verification gate
   (`ogun.core.boundary_check` + smoke pytest). If verification fails, automatically
   rolls back to the saved known-good SHA.
3. One-click rollback to `.ogun_last_good_sha`.
4. Remote HTTP control (`RemoteUpdaterClient`) so the Desktop App can check, update,
   hot-restart, and verify a live remote 24 GB VRAM Ogun server.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

RESTART_EXIT_CODE = 42
LAST_GOOD_FILE = ".ogun_last_good_sha"
DEFAULT_SMOKE_TESTS: tuple[str, ...] = (
    "tests/test_boundary.py",
    "tests/test_orchestrator_and_dcc.py",
)

_UPDATE_LOCK = threading.Lock()


@dataclass(frozen=True)
class UpdateStatus:
    current_sha: str
    branch: str
    remote: str
    commits_behind: int
    pending_commits: tuple[str, ...]
    dirty: bool
    last_good_sha: str | None = None
    target: str = "local"
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pending_commits"] = list(self.pending_commits)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UpdateStatus:
        return cls(
            current_sha=str(data.get("current_sha") or ""),
            branch=str(data.get("branch") or "main"),
            remote=str(data.get("remote") or "origin"),
            commits_behind=int(data.get("commits_behind") or 0),
            pending_commits=tuple(str(x) for x in (data.get("pending_commits") or ())),
            dirty=bool(data.get("dirty", False)),
            last_good_sha=data.get("last_good_sha") or None,
            target=str(data.get("target") or "local"),
            error=str(data.get("error") or ""),
        )


@dataclass(frozen=True)
class UpdateOutcome:
    ok: bool
    updated: bool
    rolled_back: bool
    restart_required: bool
    previous_sha: str
    current_sha: str
    message: str
    checks: tuple[tuple[str, bool, str], ...] = ()
    target: str = "local"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["checks"] = [list(c) for c in self.checks]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UpdateOutcome:
        raw_checks = data.get("checks") or ()
        checks = tuple((str(c[0]), bool(c[1]), str(c[2])) for c in raw_checks if len(c) >= 3)
        return cls(
            ok=bool(data.get("ok", False)),
            updated=bool(data.get("updated", False)),
            rolled_back=bool(data.get("rolled_back", False)),
            restart_required=bool(data.get("restart_required", False)),
            previous_sha=str(data.get("previous_sha") or ""),
            current_sha=str(data.get("current_sha") or ""),
            message=str(data.get("message") or ""),
            checks=checks,
            target=str(data.get("target") or "local"),
        )


class OgunUpdater:
    """Git-backed updater with pre-restart verification and automatic rollback."""

    def __init__(
        self,
        repo_root: str | Path | None = None,
        *,
        remote: str = "origin",
        branch: str = "main",
        smoke_tests: tuple[str, ...] = DEFAULT_SMOKE_TESTS,
        python_exe: str | None = None,
    ):
        self.root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
        self.remote = remote
        self.branch = branch
        self.smoke_tests = smoke_tests
        self.python_exe = python_exe or sys.executable

    def _run(self, args: list[str], timeout: float = 120.0) -> tuple[bool, str]:
        try:
            proc = subprocess.run(
                args,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            out = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return proc.returncode == 0, out
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def _git(self, *args: str, timeout: float = 60.0) -> tuple[bool, str]:
        return self._run(["git", *args], timeout=timeout)

    def _last_good_path(self) -> Path:
        return self.root / LAST_GOOD_FILE

    def read_last_good(self) -> str | None:
        p = self._last_good_path()
        if not p.is_file():
            return None
        val = p.read_text(encoding="utf-8").strip()
        return val or None

    def write_last_good(self, full_sha: str) -> None:
        self._last_good_path().write_text(full_sha.strip() + "\n", encoding="utf-8")

    def current_sha(self, short: bool = True) -> str:
        ok, out = self._git("rev-parse", "--short" if short else "HEAD", *(["HEAD"] if short else []))
        return out.splitlines()[0].strip() if ok and out else "unknown"

    def current_branch(self) -> str:
        ok, out = self._git("rev-parse", "--abbrev-ref", "HEAD")
        return out.splitlines()[0].strip() if ok and out else self.branch

    def is_dirty(self) -> bool:
        ok, out = self._git("status", "--porcelain")
        if not ok:
            return False
        ignored = (LAST_GOOD_FILE, "__pycache__/", "__pycache__", ".pytest_cache/", ".pytest_cache")
        lines = []
        for ln in out.splitlines():
            s = ln.strip()
            if not s:
                continue
            path_part = s[3:].strip() if len(s) > 3 else s
            if any(path_part == ign or path_part.endswith("/" + ign) or ign in path_part.split("/") for ign in ignored):
                continue
            lines.append(s)
        return bool(lines)

    def status(self, *, fetch: bool = True) -> UpdateStatus:
        branch = self.current_branch()
        target_branch = self.branch or branch
        sha = self.current_sha(short=True)
        dirty = self.is_dirty()
        last_good = self.read_last_good()
        last_good_short = last_good[:7] if last_good else None
        err = ""
        if fetch:
            ok, out = self._git("fetch", self.remote, target_branch, timeout=45.0)
            if not ok:
                err = f"git fetch failed: {out[:240]}"
        ref = f"{self.remote}/{target_branch}"
        ok_cnt, cnt_out = self._git("rev-list", "--count", f"HEAD..{ref}")
        behind = int(cnt_out.strip()) if ok_cnt and cnt_out.strip().isdigit() else 0
        pending: tuple[str, ...] = ()
        if behind > 0:
            ok_log, log_out = self._git("log", "--oneline", "-n", "10", f"HEAD..{ref}")
            if ok_log and log_out:
                pending = tuple(ln.strip() for ln in log_out.splitlines() if ln.strip())
        return UpdateStatus(
            current_sha=sha,
            branch=branch,
            remote=self.remote,
            commits_behind=behind,
            pending_commits=pending,
            dirty=dirty,
            last_good_sha=last_good_short,
            target="local",
            error=err,
        )

    def _run_smoke_gate(self) -> list[tuple[str, bool, str]]:
        checks: list[tuple[str, bool, str]] = []
        if (self.root / "ogun" / "core" / "boundary_check.py").is_file():
            ok, out = self._run([self.python_exe, "-B", "-m", "ogun.core.boundary_check"], timeout=45.0)
            checks.append(("boundary_check", ok, out[-400:]))
        existing_tests = [t for t in self.smoke_tests if (self.root / t).is_file()]
        if existing_tests:
            ok, out = self._run(
                [self.python_exe, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *existing_tests],
                timeout=120.0,
            )
            checks.append(("smoke_pytest", ok, out[-600:]))
        return checks

    def apply(self, *, run_smoke_checks: bool = True, sync_deps: bool = False) -> UpdateOutcome:
        """Fetch and fast-forward pull; run safety checks and auto-rollback on any failure."""
        if not _UPDATE_LOCK.acquire(blocking=False):
            sha = self.current_sha(short=True)
            return UpdateOutcome(False, False, False, False, sha, sha, "Another update is already in progress.")
        try:
            prev_full = self.current_sha(short=False)
            prev_short = prev_full[:7]
            if self.is_dirty():
                return UpdateOutcome(
                    False, False, False, False, prev_short, prev_short,
                    "Refused to update: working tree has uncommitted local changes. Commit or stash them first.",
                )
            branch = self.branch or self.current_branch()
            ok_fetch, fetch_out = self._git("fetch", self.remote, branch, timeout=60.0)
            if not ok_fetch:
                return UpdateOutcome(False, False, False, False, prev_short, prev_short, f"git fetch failed: {fetch_out[:300]}")

            ref = f"{self.remote}/{branch}"
            ok_cnt, cnt_out = self._git("rev-list", "--count", f"HEAD..{ref}")
            if ok_cnt and cnt_out.strip() == "0":
                return UpdateOutcome(True, False, False, False, prev_short, prev_short, f"Already up to date at {prev_short}.")

            # Save known-good SHA before touching HEAD
            self.write_last_good(prev_full)

            ok_pull, pull_out = self._git("pull", "--ff-only", self.remote, branch, timeout=90.0)
            if not ok_pull:
                return UpdateOutcome(
                    False, False, False, False, prev_short, prev_short,
                    f"git pull --ff-only failed (diverged branch?): {pull_out[:300]}",
                )

            new_full = self.current_sha(short=False)
            new_short = new_full[:7]
            if new_full == prev_full:
                return UpdateOutcome(True, False, False, False, prev_short, new_short, f"Already up to date at {new_short}.")

            checks: list[tuple[str, bool, str]] = []
            if sync_deps and (self.root / "pyproject.toml").is_file():
                ok_dep, dep_out = self._run([self.python_exe, "-m", "pip", "install", "-q", "-e", "."], timeout=180.0)
                checks.append(("sync_deps", ok_dep, dep_out[-300:]))
            if run_smoke_checks:
                checks.extend(self._run_smoke_gate())

            if any(not ok for _, ok, _ in checks):
                self._git("reset", "--hard", prev_full)
                failed_names = ", ".join(name for name, ok, _ in checks if not ok)
                return UpdateOutcome(
                    False, False, True, False, prev_short, prev_short,
                    f"Update to {new_short} failed verification ({failed_names}); automatically rolled back to {prev_short}.",
                    checks=tuple(checks),
                )

            return UpdateOutcome(
                True, True, False, True, prev_short, new_short,
                f"Updated cleanly {prev_short} -> {new_short} (all checks passed).",
                checks=tuple(checks),
            )
        finally:
            _UPDATE_LOCK.release()

    def rollback(self, target_sha: str | None = None) -> UpdateOutcome:
        """Roll back to `.ogun_last_good_sha` (or an explicit commit SHA)."""
        if not _UPDATE_LOCK.acquire(blocking=False):
            sha = self.current_sha(short=True)
            return UpdateOutcome(False, False, False, False, sha, sha, "Another update is already in progress.")
        try:
            prev_full = self.current_sha(short=False)
            prev_short = prev_full[:7]
            if self.is_dirty():
                return UpdateOutcome(
                    False, False, False, False, prev_short, prev_short,
                    "Refused to roll back: working tree has uncommitted local changes.",
                )
            dest = (target_sha or self.read_last_good() or "").strip()
            if not dest:
                return UpdateOutcome(
                    False, False, False, False, prev_short, prev_short,
                    "No previous known-good commit recorded (.ogun_last_good_sha not found).",
                )
            ok, out = self._git("reset", "--hard", dest)
            if not ok:
                return UpdateOutcome(False, False, False, False, prev_short, prev_short, f"git reset failed: {out[:300]}")
            now_short = self.current_sha(short=True)
            return UpdateOutcome(
                True, False, True, True, prev_short, now_short,
                f"Rolled back {prev_short} -> {now_short}.",
            )
        finally:
            _UPDATE_LOCK.release()


class RemoteUpdaterClient:
    """HTTP client used by the Desktop App (and Claude Code) to control a live remote Ogun server."""

    def __init__(self, server_url: str, token: str | None = None, timeout: float = 180.0):
        self.base = server_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None,
                 timeout: float | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.base + path, data=data, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                return json.loads(body)
            except ValueError as err:
                raise RuntimeError(f"Server returned HTTP {exc.code}: {body[:240]}") from err
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Cannot reach Ogun server at {self.base}: {exc}") from exc

    def health(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._request("GET", "/health", timeout=timeout)

    def hardware(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._request("GET", "/hardware", timeout=timeout)

    def release_vram(self, target: str = "all", *, keep_model: str | None = None,
                     timeout: float = 30.0) -> dict[str, Any]:
        payload: dict[str, Any] = {"target": target}
        if keep_model:
            payload["keep_model"] = keep_model
        return self._request("POST", "/vram/release", payload, timeout=timeout)

    def check(self, fetch: bool = True) -> UpdateStatus:
        q = "1" if fetch else "0"
        data = self._request("GET", f"/update/check?fetch={q}", timeout=60.0)
        data["target"] = self.base
        return UpdateStatus.from_dict(data)

    def apply(self, *, run_smoke_checks: bool = True, wait_restart: bool = True,
              restart_timeout: float = 30.0) -> UpdateOutcome:
        data = self._request("POST", "/update/apply", {"run_smoke_checks": run_smoke_checks})
        data["target"] = self.base
        outcome = UpdateOutcome.from_dict(data)
        if outcome.ok and outcome.restart_required and wait_restart:
            live = self.wait_for_healthy(expected_sha=outcome.current_sha, timeout=restart_timeout)
            if live is not None:
                live_sha = str(live.get("sha") or outcome.current_sha)
                return UpdateOutcome(
                    ok=True,
                    updated=outcome.updated,
                    rolled_back=outcome.rolled_back,
                    restart_required=False,
                    previous_sha=outcome.previous_sha,
                    current_sha=live_sha,
                    message=f"{outcome.message} Server restarted and healthy on {live_sha}.",
                    checks=outcome.checks,
                    target=self.base,
                )
        return outcome

    def rollback(self, target_sha: str | None = None, *, wait_restart: bool = True,
                 restart_timeout: float = 30.0) -> UpdateOutcome:
        payload = {"target_sha": target_sha} if target_sha else {}
        data = self._request("POST", "/update/rollback", payload)
        data["target"] = self.base
        outcome = UpdateOutcome.from_dict(data)
        if outcome.ok and outcome.restart_required and wait_restart:
            live = self.wait_for_healthy(expected_sha=outcome.current_sha, timeout=restart_timeout)
            if live is not None:
                live_sha = str(live.get("sha") or outcome.current_sha)
                return UpdateOutcome(
                    ok=True,
                    updated=False,
                    rolled_back=True,
                    restart_required=False,
                    previous_sha=outcome.previous_sha,
                    current_sha=live_sha,
                    message=f"{outcome.message} Server restarted on {live_sha}.",
                    checks=outcome.checks,
                    target=self.base,
                )
        return outcome

    def wait_for_healthy(self, expected_sha: str | None = None, timeout: float = 30.0) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        time.sleep(0.8)  # give supervisor a moment to begin respawn
        while time.monotonic() < deadline:
            try:
                info = self.health(timeout=3.0)
                if info.get("ok"):
                    if not expected_sha or str(info.get("sha", "")).startswith(expected_sha[:7]):
                        return info
            except RuntimeError:
                pass
            time.sleep(0.75)
        return None

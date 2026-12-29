"""Watchdog supervisor for zero-downtime live Ogun server updates.

Start Ogun on a 24 GB VRAM server with::

    py -m ogun.server.supervisor --host 0.0.0.0 --port 8765

How it works:
1. Launches ``python -m ogun.server.api`` as a supervised child process.
2. When a user (via the Desktop App's Update button) or Claude Code triggers
   ``POST /update/apply``, the child pulls ``origin/main``, runs the verification
   gate, returns HTTP 200, and exits cleanly with ``RESTART_EXIT_CODE`` (42).
3. The supervisor immediately respawns the child on the newly pulled code and
   polls ``GET /health`` for up to ``startup_timeout`` seconds.
4. If the new build crashes on boot or fails to report healthy, the supervisor
   automatically calls ``OgunUpdater.rollback()`` to restore ``.ogun_last_good_sha``
   and respawns the last known-good build.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ogun.core.updater import RESTART_EXIT_CODE, OgunUpdater


def wait_for_health(
    health_url: str,
    *,
    timeout_s: float = 20.0,
    proc: subprocess.Popen[Any] | None = None,
) -> dict[str, Any] | None:
    """Poll ``GET /health`` until it responds ok, timeout expires, or ``proc`` exits."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(health_url, timeout=2.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("ok"):
                        return data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        time.sleep(0.4)
    return None


def _terminate_child(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3.0)


def run_supervised(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    repo_root: str | Path | None = None,
    token: str | None = None,
    remote: str = "origin",
    branch: str = "main",
    startup_timeout: float = 20.0,
    python_exe: str | None = None,
    max_cycles: int | None = None,
) -> int:
    """Run ``ogun.server.api`` in a restart/rollback watchdog loop."""
    exe = python_exe or sys.executable
    repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    updater = OgunUpdater(repo_root=repo, remote=remote, branch=branch)

    env = os.environ.copy()
    if token:
        env["OGUN_SERVER_TOKEN"] = token

    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    health_url = f"http://{probe_host}:{port}/health"

    cmd = [
        exe,
        "-m",
        "ogun.server.api",
        "--host",
        host,
        "--port",
        str(port),
        "--repo",
        str(repo),
        "--remote",
        remote,
        "--branch",
        branch,
    ]

    verify_after_update = False
    cycles = 0
    proc: subprocess.Popen[Any] | None = None

    try:
        while max_cycles is None or cycles < max_cycles:
            cycles += 1
            proc = subprocess.Popen(cmd, cwd=repo, env=env)

            if verify_after_update:
                info = wait_for_health(health_url, timeout_s=startup_timeout, proc=proc)
                if info is None:
                    print(
                        "[ogun-supervisor] updated server failed boot health check; rolling back to last known-good SHA...",
                        flush=True,
                    )
                    _terminate_child(proc)
                    rb = updater.rollback()
                    print(f"[ogun-supervisor] rollback: {rb.message}", flush=True)
                    verify_after_update = False
                    continue
                print(
                    f"[ogun-supervisor] updated server healthy on sha={info.get('sha', '?')}",
                    flush=True,
                )
                verify_after_update = False

            code = proc.wait()
            if code == RESTART_EXIT_CODE:
                print("[ogun-supervisor] restart requested (exit 42); respawning on updated code...", flush=True)
                verify_after_update = True
                continue
            if code == 0:
                return 0

            print(f"[ogun-supervisor] server exited unexpectedly (code={code}); restarting in 2s...", flush=True)
            time.sleep(2.0)
    except KeyboardInterrupt:
        if proc is not None:
            _terminate_child(proc)
        return 0
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ogun live-server watchdog supervisor")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--token", default=None, help="Optional Bearer auth token (or set OGUN_SERVER_TOKEN)")
    parser.add_argument("--repo", default=None, help="Path to Ogun git repository")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument("--branch", default="main", help="Git branch name (default: main)")
    parser.add_argument("--startup-timeout", type=float, default=20.0, help="Seconds to wait for /health after update")
    args = parser.parse_args(argv)
    return run_supervised(
        host=args.host,
        port=args.port,
        repo_root=args.repo,
        token=args.token,
        remote=args.remote,
        branch=args.branch,
        startup_timeout=args.startup_timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())

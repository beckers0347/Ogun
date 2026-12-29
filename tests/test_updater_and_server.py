"""Tests for Ogun live-server updater, control plane API, supervisor health check, and UI controller."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

from ogun.core.updater import (
    RESTART_EXIT_CODE,
    OgunUpdater,
    RemoteUpdaterClient,
    UpdateOutcome,
    UpdateStatus,
)
from ogun.server.api import create_server
from ogun.server.supervisor import wait_for_health
from ogun.ui.controller import Controller, State


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _make_git_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create a bare origin, an author worktree (simulating Claude Code pushing fixes), and a target clone."""
    bare = tmp_path / "origin.git"
    author = tmp_path / "author"
    target = tmp_path / "ogun_server"
    bare.mkdir()
    author.mkdir()

    _git(bare, "init", "--bare", "-b", "main")
    _git(author, "init", "-b", "main")
    _git(author, "config", "user.email", "test@ogun.local")
    _git(author, "config", "user.name", "Ogun Test")
    (author / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (author / "tests").mkdir()
    (author / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _git(author, "add", ".")
    _git(author, "commit", "-m", "initial commit")
    _git(author, "remote", "add", "origin", str(bare))
    _git(author, "push", "-u", "origin", "main")

    _git(tmp_path, "clone", str(bare), str(target))
    _git(target, "config", "user.email", "test@ogun.local")
    _git(target, "config", "user.name", "Ogun Server")
    return bare, author, target


def _push_commit(author: Path, filename: str, content: str, message: str) -> str:
    p = author / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    _git(author, "add", ".")
    _git(author, "commit", "-m", message)
    _git(author, "push", "origin", "main")
    return _git(author, "rev-parse", "--short", "HEAD")


def _drain_until(ctl: Controller, kind: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for msg in ctl.drain():
            if msg.kind == kind:
                return msg.payload
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for UiMessage({kind!r})")


def test_updater_status_apply_and_rollback(tmp_path: Path) -> None:
    _, author, target = _make_git_fixture(tmp_path)
    updater = OgunUpdater(target, smoke_tests=("tests/test_smoke.py",), python_exe=sys.executable)
    v1_sha = updater.current_sha(short=True)

    # Push a valid update from the author clone
    v2_sha = _push_commit(author, "app.py", "VALUE = 2\n", "feat: bump value to 2")

    st = updater.status(fetch=True)
    assert st.current_sha == v1_sha
    assert st.commits_behind == 1
    assert any("bump value to 2" in line for line in st.pending_commits)
    assert not st.dirty

    # Dirty tree must block updates
    (target / "uncommitted.txt").write_text("wip", encoding="utf-8")
    dirty_out = updater.apply()
    assert not dirty_out.ok
    assert "uncommitted" in dirty_out.message.lower()
    (target / "uncommitted.txt").unlink()

    # Clean apply pulls, passes smoke gate, saves last_good_sha, requests restart
    out = updater.apply(run_smoke_checks=True)
    assert out.ok
    assert out.updated
    assert not out.rolled_back
    assert out.restart_required
    assert out.previous_sha == v1_sha
    assert out.current_sha == v2_sha
    assert (target / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert updater.read_last_good() is not None
    assert updater.read_last_good().startswith(v1_sha)

    # Explicit rollback restores v1
    rb = updater.rollback()
    assert rb.ok
    assert rb.rolled_back
    assert rb.restart_required
    assert rb.current_sha == v1_sha
    assert (target / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"


def test_updater_auto_rolls_back_on_failed_smoke_test(tmp_path: Path) -> None:
    _, author, target = _make_git_fixture(tmp_path)
    updater = OgunUpdater(target, smoke_tests=("tests/test_smoke.py",), python_exe=sys.executable)
    v1_sha = updater.current_sha(short=True)

    # Push a broken commit whose smoke test fails
    _push_commit(author, "tests/test_smoke.py", "def test_broken():\n    assert False\n", "bad: break smoke test")

    out = updater.apply(run_smoke_checks=True)
    assert not out.ok
    assert not out.updated
    assert out.rolled_back
    assert not out.restart_required
    assert out.current_sha == v1_sha
    assert updater.current_sha(short=True) == v1_sha
    assert "assert True" in (target / "tests" / "test_smoke.py").read_text(encoding="utf-8")


def test_control_server_auth_busy_apply_and_rollback(tmp_path: Path) -> None:
    _, author, target = _make_git_fixture(tmp_path)
    busy_flag = {"busy": False}

    server = create_server(
        "127.0.0.1",
        0,
        repo_root=target,
        token="secret-token",
        is_busy=lambda: busy_flag["busy"],
        smoke_tests=("tests/test_smoke.py",),
        allow_restart=False,  # inspect exit_code without terminating test server thread
    )
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        # Supervisor health helper succeeds
        health = wait_for_health(f"{base_url}/health", timeout_s=5.0)
        assert health is not None and health["ok"] is True

        v1_sha = health["sha"]
        v2_sha = _push_commit(author, "app.py", "VALUE = 99\n", "feat: live server update")

        unauth_client = RemoteUpdaterClient(base_url, token="wrong-token")
        auth_client = RemoteUpdaterClient(base_url, token="secret-token")

        # Check works & detects 1 commit behind
        st = auth_client.check(fetch=True)
        assert st.commits_behind == 1
        assert st.target == base_url

        # Unauthorized apply is rejected with 401
        denied = unauth_client.apply(wait_restart=False)
        assert not denied.ok
        assert "token" in denied.message.lower()

        # Busy server refuses update with 409 (drain safety)
        busy_flag["busy"] = True
        conflict = auth_client.apply(wait_restart=False)
        assert not conflict.ok
        assert "busy" in conflict.message.lower()
        assert server.exit_code == 0

        # Once idle, authorized apply succeeds and schedules exit code 42
        busy_flag["busy"] = False
        applied = auth_client.apply(run_smoke_checks=True, wait_restart=False)
        assert applied.ok
        assert applied.updated
        assert applied.restart_required
        assert applied.current_sha == v2_sha
        assert server.exit_code == RESTART_EXIT_CODE

        # Rollback works remotely and restores v1
        server.exit_code = 0
        server._restart_scheduled = False  # noqa: SLF001
        rolled = auth_client.rollback(wait_restart=False)
        assert rolled.ok
        assert rolled.rolled_back
        assert rolled.current_sha == v1_sha
        assert server.exit_code == RESTART_EXIT_CODE
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_ui_controller_update_and_drain_guard(tmp_path: Path) -> None:
    _, author, target = _make_git_fixture(tmp_path)
    _push_commit(author, "app.py", "VALUE = 7\n", "feat: ui update test")

    ctl = Controller(
        ext_root=target,
        updater_factory=lambda _u, _t: OgunUpdater(target, smoke_tests=("tests/test_smoke.py",), python_exe=sys.executable),
    )

    assert ctl.check_for_updates(fetch=True)
    status = _drain_until(ctl, "update_status")
    assert isinstance(status, UpdateStatus)
    assert status.commits_behind == 1
    assert not ctl.updating

    # Local update blocked while a task is actively running
    ctl.state = State.RUNNING
    assert not ctl.apply_app_update()
    err = _drain_until(ctl, "update_error")
    assert "running task" in err.lower()
    ctl.state = State.IDLE

    # Local update succeeds when idle
    assert ctl.apply_app_update(run_smoke_checks=True)
    outcome = _drain_until(ctl, "update_result")
    assert isinstance(outcome, UpdateOutcome)
    assert outcome.ok and outcome.updated and outcome.restart_required
    assert not ctl.updating

    # Rollback via controller
    assert ctl.rollback_app_update()
    rb = _drain_until(ctl, "update_result")
    assert isinstance(rb, UpdateOutcome)
    assert rb.ok and rb.rolled_back
    assert not ctl.updating

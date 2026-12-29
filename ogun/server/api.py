"""Lightweight stdlib HTTP control plane for live Ogun servers.

Run directly (or under ``ogun.server.supervisor`` for automatic zero-downtime hot
restarts and rollback on boot failure)::

    py -m ogun.server.api --host 0.0.0.0 --port 8765

Endpoints:
    GET  /health           -> liveness, active git SHA, branch, uptime, busy flag
    GET  /update/check     -> fetch origin/<branch> and report commits behind
    POST /update/apply     -> drain-safe pull + boundary/smoke gate + exit(42) restart
    POST /update/rollback  -> revert to .ogun_last_good_sha + exit(42) restart
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import threading
import time
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ogun.core import hardware
from ogun.core.config import OgunConfig
from ogun.core.litellm_proxy import ComfyUIClient, loaded_ollama_models, unload_ollama_models
from ogun.core.updater import (
    DEFAULT_SMOKE_TESTS,
    RESTART_EXIT_CODE,
    OgunUpdater,
    UpdateOutcome,
)


class OgunControlServer(ThreadingHTTPServer):
    """Threaded HTTP server exposing health and safe self-update endpoints."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        updater: OgunUpdater,
        *,
        token: str | None = None,
        is_busy: Callable[[], bool] | None = None,
        allow_restart: bool = True,
        restart_delay_s: float = 0.35,
        ollama_url: str | None = None,
        comfyui_url: str | None = None,
    ):
        super().__init__(server_address, _ControlHandler)
        self.updater = updater
        self.token = (token or "").strip() or None
        self.is_busy = is_busy or (lambda: False)
        self.allow_restart = allow_restart
        self.restart_delay_s = restart_delay_s
        cfg = OgunConfig.from_env()
        self.ollama_url = (ollama_url or cfg.ollama_url).rstrip("/")
        self.comfyui_url = (comfyui_url or cfg.comfyui_url).rstrip("/")
        self.started_at = time.monotonic()
        self.exit_code = 0
        self._restart_lock = threading.Lock()
        self._restart_scheduled = False

    def authorize(self, auth_header: str | None) -> bool:
        if not self.token:
            return True
        if not auth_header or not auth_header.startswith("Bearer "):
            return False
        provided = auth_header[7:].strip()
        return hmac.compare_digest(provided, self.token)

    def schedule_restart(self, code: int = RESTART_EXIT_CODE) -> bool:
        with self._restart_lock:
            if self._restart_scheduled:
                return False
            self._restart_scheduled = True
            self.exit_code = code

        if not self.allow_restart:
            return True

        def _trigger() -> None:
            time.sleep(self.restart_delay_s)
            self.shutdown()

        threading.Thread(target=_trigger, daemon=True, name="ogun-server-restart").start()
        return True


class _ControlHandler(BaseHTTPRequestHandler):
    server: OgunControlServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Keep stdout clean during tests; emit only when OGUN_SERVER_VERBOSE=1
        if os.environ.get("OGUN_SERVER_VERBOSE"):
            super().log_message(format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 1_048_576))
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except (ValueError, UnicodeDecodeError):
            return {}

    def _require_auth(self) -> bool:
        if self.server.authorize(self.headers.get("Authorization")):
            return True
        self._send_json(
            HTTPStatus.UNAUTHORIZED,
            {"ok": False, "error": "unauthorized", "message": "Invalid or missing Bearer token."},
        )
        return False

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            last_good = self.server.updater.read_last_good()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "sha": self.server.updater.current_sha(short=True),
                    "branch": self.server.updater.current_branch(),
                    "uptime_s": round(time.monotonic() - self.server.started_at, 2),
                    "busy": bool(self.server.is_busy()),
                    "dirty": self.server.updater.is_dirty(),
                    "last_good_sha": last_good[:7] if last_good else None,
                },
            )
            return

        if parsed.path == "/hardware":
            prof = hardware.probe()
            free_vram = hardware.gpu_free_gb()
            comfy = ComfyUIClient(self.server.comfyui_url)
            loaded = loaded_ollama_models(self.server.ollama_url, timeout=2.5)
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "physical_cores": prof.physical_cores,
                    "ram_gb": prof.ram_gb,
                    "vram_gb": prof.vram_gb,
                    "free_vram_gb": round(free_vram, 2) if free_vram is not None else None,
                    "gpu_name": prof.gpu_name,
                    "tier": prof.tier,
                    "ollama_loaded_models": loaded,
                    "comfyui_online": comfy.is_online(),
                },
            )
            return

        if parsed.path == "/update/check":
            qs = parse_qs(parsed.query)
            fetch_val = (qs.get("fetch") or ["1"])[0].strip().lower()
            fetch = fetch_val not in ("0", "false", "no")
            status = self.server.updater.status(fetch=fetch)
            self._send_json(HTTPStatus.OK, status.to_dict())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/vram/release":
            if not self._require_auth():
                return
            body = self._read_json()
            target = str(body.get("target") or "all").strip().lower()
            keep_model = body.get("keep_model")
            unloaded: list[str] = []
            comfy_freed = False
            if target in ("ollama", "all"):
                unloaded = unload_ollama_models(
                    self.server.ollama_url,
                    keep=str(keep_model) if keep_model else None,
                )
            if target in ("comfyui", "all"):
                comfy_freed = ComfyUIClient(self.server.comfyui_url).free_vram()
            free_vram = hardware.gpu_free_gb()
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "target": target,
                    "unloaded_ollama": unloaded,
                    "comfyui_freed": comfy_freed,
                    "free_vram_gb": round(free_vram, 2) if free_vram is not None else None,
                },
            )
            return

        if parsed.path not in ("/update/apply", "/update/rollback"):
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found"})
            return

        if not self._require_auth():
            return

        body = self._read_json()
        force = bool(body.get("force", False))
        if self.server.is_busy() and not force:
            sha = self.server.updater.current_sha(short=True)
            busy_outcome = UpdateOutcome(
                ok=False,
                updated=False,
                rolled_back=False,
                restart_required=False,
                previous_sha=sha,
                current_sha=sha,
                message="Server is currently busy executing a task; retry once idle or pass force=true.",
            )
            self._send_json(HTTPStatus.CONFLICT, busy_outcome.to_dict())
            return

        if parsed.path == "/update/apply":
            run_smoke = bool(body.get("run_smoke_checks", True))
            sync_deps = bool(body.get("sync_deps", False))
            outcome = self.server.updater.apply(run_smoke_checks=run_smoke, sync_deps=sync_deps)
        else:
            target_sha = body.get("target_sha")
            outcome = self.server.updater.rollback(target_sha=str(target_sha) if target_sha else None)

        status_code = HTTPStatus.OK if outcome.ok else HTTPStatus.UNPROCESSABLE_ENTITY
        self._send_json(status_code, outcome.to_dict())
        if outcome.ok and outcome.restart_required:
            self.server.schedule_restart(RESTART_EXIT_CODE)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    repo_root: str | Path | None = None,
    token: str | None = None,
    is_busy: Callable[[], bool] | None = None,
    remote: str = "origin",
    branch: str = "main",
    smoke_tests: tuple[str, ...] = DEFAULT_SMOKE_TESTS,
    allow_restart: bool = True,
    restart_delay_s: float = 0.35,
    ollama_url: str | None = None,
    comfyui_url: str | None = None,
) -> OgunControlServer:
    updater = OgunUpdater(repo_root=repo_root, remote=remote, branch=branch, smoke_tests=smoke_tests)
    return OgunControlServer(
        (host, port),
        updater,
        token=token if token is not None else os.environ.get("OGUN_SERVER_TOKEN"),
        is_busy=is_busy,
        allow_restart=allow_restart,
        restart_delay_s=restart_delay_s,
        ollama_url=ollama_url,
        comfyui_url=comfyui_url,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ogun live-server control plane API")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--token", default=None, help="Optional Bearer auth token (or set OGUN_SERVER_TOKEN)")
    parser.add_argument("--repo", default=None, help="Path to Ogun git repository")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument("--branch", default="main", help="Git branch name (default: main)")
    args = parser.parse_args(argv)

    server = create_server(
        host=args.host,
        port=args.port,
        repo_root=args.repo,
        token=args.token,
        remote=args.remote,
        branch=args.branch,
    )
    sha = server.updater.current_sha(short=True)
    print(f"[ogun-server] listening on http://{args.host}:{server.server_port} (sha={sha})", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        server.exit_code = 0
    finally:
        server.server_close()
    return server.exit_code


if __name__ == "__main__":
    raise SystemExit(main())

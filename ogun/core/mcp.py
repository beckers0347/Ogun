"""Model Context Protocol client with a lazy lifecycle. Stdlib only.

Config (``ogun.mcp.json``), same shape other MCP hosts use::

    {
      "mcpServers": {
        "files":  {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
                   "env": {}, "cwd": null, "timeout": 30},
        "remote": {"url": "http://127.0.0.1:8000/mcp", "transport": "http", "headers": {}},
        "legacy": {"url": "http://127.0.0.1:9000/sse", "transport": "sse"},
        "off":    {"command": "x", "disabled": true}
      }
    }

Transports:
    stdio  newline-delimited JSON-RPC 2.0 over a child process's stdin/stdout
    http   Streamable HTTP: POST each message; the reply is JSON or an SSE stream
    sse    legacy HTTP+SSE: GET an event stream, POST to the endpoint it announces

Reading the config never starts anything. A server is spawned or connected the
first time one of its tools is listed or called. ``shutdown_all()`` stops them.
"""

from __future__ import annotations

import itertools
import json
import os
import queue
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "ogun", "version": "0.1.0"}
CONFIG_NAME = "ogun.mcp.json"
DEFAULT_TIMEOUT = 30.0


class MCPError(RuntimeError):
    pass


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    transport: str = "stdio"  # "stdio" | "http" | "sse"
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = DEFAULT_TIMEOUT
    disabled: bool = False

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> ServerSpec:
        url = raw.get("url")
        transport = raw.get("transport") or raw.get("type") or ("http" if url else "stdio")
        if transport == "streamable-http":
            transport = "http"
        if transport not in ("stdio", "http", "sse"):
            raise MCPError(f"server '{name}': unknown transport '{transport}'")
        if transport == "stdio" and not raw.get("command"):
            raise MCPError(f"server '{name}': stdio servers need a 'command'")
        if transport != "stdio" and not url:
            raise MCPError(f"server '{name}': {transport} servers need a 'url'")
        return cls(name=name, command=raw.get("command"), args=tuple(str(a) for a in raw.get("args", ())),
                   env={str(k): str(v) for k, v in (raw.get("env") or {}).items()}, cwd=raw.get("cwd"),
                   url=url, transport=transport, headers=dict(raw.get("headers") or {}),
                   timeout=float(raw.get("timeout", DEFAULT_TIMEOUT)), disabled=bool(raw.get("disabled", False)))


@dataclass(frozen=True)
class MCPTool:
    server: str
    name: str
    description: str
    input_schema: dict[str, Any]

    @property
    def qualified_name(self) -> str:
        return f"mcp__{self.server}__{self.name}"


# --------------------------------------------------------------------- transports
class _Transport:
    def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        raise NotImplementedError

    def notify(self, payload: dict[str, Any]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class StdioTransport(_Transport):
    def __init__(self, spec: ServerSpec):
        env = os.environ.copy()
        env.update(spec.env)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console flash on Windows
        # Resolve through PATH/PATHEXT so "npx" finds npx.cmd on Windows.
        exe = shutil.which(spec.command, path=env.get("PATH")) or spec.command
        try:
            self.proc = subprocess.Popen(
                [exe, *spec.args], cwd=spec.cwd or None, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", bufsize=1, creationflags=creationflags)
        except OSError as exc:
            raise MCPError(f"server '{spec.name}': cannot start {spec.command!r}: {exc}") from exc
        self.name = spec.name
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.stderr_tail: deque[str] = deque(maxlen=50)
        self._write_lock = threading.Lock()
        threading.Thread(target=self._read_stdout, daemon=True, name=f"mcp-{spec.name}-out").start()
        threading.Thread(target=self._read_stderr, daemon=True, name=f"mcp-{spec.name}-err").start()

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._inbox.put(json.loads(line))
            except json.JSONDecodeError:
                self.stderr_tail.append(f"(non-JSON stdout) {line[:200]}")
        self._inbox.put(None)  # EOF

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_tail.append(line.rstrip())

    def _send(self, payload: dict[str, Any]) -> None:
        if self.proc.poll() is not None:
            raise MCPError(f"server '{self.name}' exited with code {self.proc.returncode}{self._stderr_hint()}")
        assert self.proc.stdin is not None
        with self._write_lock:
            self.proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
            self.proc.stdin.flush()

    def _stderr_hint(self) -> str:
        return ("\n" + "\n".join(list(self.stderr_tail)[-5:])) if self.stderr_tail else ""

    def notify(self, payload: dict[str, Any]) -> None:
        self._send(payload)

    def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self._send(payload)
        return _wait_for(self._inbox, payload["id"], timeout, self.name, self._stderr_hint)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=3)


def _wait_for(inbox: queue.Queue, req_id: int, timeout: float, name: str, hint=lambda: "") -> dict[str, Any]:
    """Wait for the response with ``req_id``; server notifications and requests are skipped."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MCPError(f"server '{name}' did not answer within {timeout:g}s")
        try:
            msg = inbox.get(timeout=min(remaining, 0.25))
        except queue.Empty:
            continue
        if msg is None:
            raise MCPError(f"server '{name}' closed the connection{hint()}")
        if msg.get("id") == req_id and ("result" in msg or "error" in msg):
            return msg


def _sse_events(lines: Iterator[bytes]) -> Iterator[tuple[str, str]]:
    """Parse a text/event-stream into (event, data) pairs."""
    event, data = "message", []
    for raw in lines:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
    if data:
        yield event, "\n".join(data)


class HttpTransport(_Transport):
    """Streamable HTTP transport."""

    def __init__(self, spec: ServerSpec):
        self.spec = spec
        self.session_id: str | None = None

    def _post(self, payload: dict[str, Any], timeout: float):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "MCP-Protocol-Version": PROTOCOL_VERSION, **self.spec.headers}
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.spec.url, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise MCPError(f"server '{self.spec.name}' at {self.spec.url}: {exc}") from exc
        self.session_id = resp.headers.get("Mcp-Session-Id") or self.session_id
        return resp

    def notify(self, payload: dict[str, Any]) -> None:
        self._post(payload, self.spec.timeout).close()

    def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        with self._post(payload, timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "text/event-stream" in ctype:
                for _event, data in _sse_events(resp):
                    try:
                        msg = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if msg.get("id") == payload["id"] and ("result" in msg or "error" in msg):
                        return msg
                raise MCPError(f"server '{self.spec.name}' ended the stream without a reply")
            body = resp.read().decode("utf-8")
        msg = json.loads(body)
        if isinstance(msg, list):  # batched reply
            msg = next((m for m in msg if m.get("id") == payload["id"]), {})
        return msg

    def close(self) -> None:
        if not self.session_id:
            return
        req = urllib.request.Request(self.spec.url, headers={"Mcp-Session-Id": self.session_id}, method="DELETE")
        try:
            urllib.request.urlopen(req, timeout=3).close()
        except (urllib.error.URLError, TimeoutError, OSError):
            pass


class SseTransport(_Transport):
    """Legacy HTTP+SSE transport (protocol 2024-11-05)."""

    def __init__(self, spec: ServerSpec):
        self.spec = spec
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._endpoint: queue.Queue[str] = queue.Queue(maxsize=1)
        req = urllib.request.Request(spec.url, headers={"Accept": "text/event-stream", **spec.headers})
        try:
            self._stream = urllib.request.urlopen(req, timeout=spec.timeout)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise MCPError(f"server '{spec.name}' at {spec.url}: {exc}") from exc
        # The stream may stay quiet for a long time; reply timeouts are enforced in
        # _wait_for, so the socket itself must not time out.
        self._sock = _response_socket(self._stream)
        if self._sock is not None:
            self._sock.settimeout(None)
        threading.Thread(target=self._read, daemon=True, name=f"mcp-{spec.name}-sse").start()
        try:
            endpoint = self._endpoint.get(timeout=spec.timeout)
        except queue.Empty as exc:
            raise MCPError(f"server '{spec.name}' sent no endpoint event") from exc
        self.post_url = urllib.parse.urljoin(spec.url, endpoint)

    def _read(self) -> None:
        try:
            for event, data in _sse_events(self._stream):
                if event == "endpoint":
                    self._endpoint.put(data)
                else:
                    try:
                        self._inbox.put(json.loads(data))
                    except json.JSONDecodeError:
                        continue
        except (OSError, ValueError):
            pass
        self._inbox.put(None)

    def _post(self, payload: dict[str, Any]) -> None:
        req = urllib.request.Request(self.post_url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **self.spec.headers},
                                     method="POST")
        try:
            urllib.request.urlopen(req, timeout=self.spec.timeout).close()
        except (urllib.error.URLError, TimeoutError) as exc:
            raise MCPError(f"server '{self.spec.name}': {exc}") from exc

    def notify(self, payload: dict[str, Any]) -> None:
        self._post(payload)

    def request(self, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        self._post(payload)
        return _wait_for(self._inbox, payload["id"], timeout, self.spec.name)

    def close(self) -> None:
        # Unblock the reader thread first; otherwise close() waits on its read lock.
        # shutdown() wakes a blocked recv on Linux/macOS; on Windows only closing the
        # handle does, so take the handle from the socket object and close it once.
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                fd = sock.detach()
                if fd != -1:
                    socket.socket(fileno=fd).close()
            except OSError:
                pass
        try:
            self._stream.close()
        except OSError:
            pass


def _response_socket(resp) -> socket.socket | None:
    """The socket under an http.client response (urllib exposes no public handle)."""
    raw = getattr(getattr(resp, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    return sock if isinstance(sock, socket.socket) else None


_TRANSPORTS = {"stdio": StdioTransport, "http": HttpTransport, "sse": SseTransport}


# ------------------------------------------------------------------------ client
class MCPClient:
    """One server. Nothing starts until ``list_tools`` or ``call_tool`` is used."""

    def __init__(self, spec: ServerSpec):
        self.spec = spec
        self._transport: _Transport | None = None
        self._ids = itertools.count(1)
        self._lock = threading.RLock()
        self._tools: list[MCPTool] | None = None
        self.server_info: dict[str, Any] = {}

    @property
    def started(self) -> bool:
        return self._transport is not None

    def _rpc(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        assert self._transport is not None
        msg = {"jsonrpc": "2.0", "id": next(self._ids), "method": method}
        if params is not None:
            msg["params"] = params
        reply = self._transport.request(msg, timeout or self.spec.timeout)
        if "error" in reply:
            err = reply["error"] or {}
            raise MCPError(f"server '{self.spec.name}' {method}: {err.get('message', err)} (code {err.get('code')})")
        return reply.get("result", {})

    def _ensure(self) -> None:
        with self._lock:
            if self._transport is not None:
                return
            if self.spec.disabled:
                raise MCPError(f"server '{self.spec.name}' is disabled in {CONFIG_NAME}")
            self._transport = _TRANSPORTS[self.spec.transport](self.spec)
            try:
                result = self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                                  "clientInfo": CLIENT_INFO})
                self.server_info = result.get("serverInfo", {})
                self._transport.notify({"jsonrpc": "2.0", "method": "notifications/initialized"})
            except Exception:
                self.close()
                raise

    def list_tools(self, refresh: bool = False) -> list[MCPTool]:
        with self._lock:
            if self._tools is not None and not refresh:
                return self._tools
            self._ensure()
            tools: list[MCPTool] = []
            cursor = None
            while True:
                result = self._rpc("tools/list", {"cursor": cursor} if cursor else {})
                for t in result.get("tools", []):
                    tools.append(MCPTool(self.spec.name, t["name"], t.get("description", ""),
                                         t.get("inputSchema") or {"type": "object"}))
                cursor = result.get("nextCursor")
                if not cursor:
                    break
            self._tools = tools
            return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
        """Returns the MCP result: {"content": [...], "isError": bool, ...}."""
        with self._lock:
            self._ensure()
            return self._rpc("tools/call", {"name": name, "arguments": arguments or {}}, timeout)

    def close(self) -> None:
        with self._lock:
            if self._transport is not None:
                self._transport.close()
            self._transport = None
            self._tools = None


def result_text(result: dict[str, Any]) -> str:
    """Flatten an MCP tool result's text content blocks."""
    parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
    if not parts and "structuredContent" in result:
        parts.append(json.dumps(result["structuredContent"]))
    return "\n".join(parts)


def result_images(result: dict[str, Any]) -> tuple[str, ...]:
    """Extract base64 image payloads from MCP `image` content blocks."""
    imgs: list[str] = []
    for c in result.get("content", []):
        if c.get("type") == "image" and isinstance(c.get("data"), str) and c["data"].strip():
            imgs.append(c["data"].strip())
    return tuple(imgs)


class MCPRegistry:
    def __init__(self, specs: dict[str, ServerSpec] | None = None):
        self.clients: dict[str, MCPClient] = {n: MCPClient(s) for n, s in (specs or {}).items()}

    @classmethod
    def from_config(cls, path: str | os.PathLike[str] | None = None) -> MCPRegistry:
        """Parse the config only. A missing file gives an empty registry."""
        cfg_path = Path(path) if path else Path.cwd() / CONFIG_NAME
        if not cfg_path.is_file():
            return cls()
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise MCPError(f"{cfg_path}: invalid JSON: {exc}") from exc
        servers = raw.get("mcpServers", raw.get("servers", {}))
        if not isinstance(servers, dict):
            raise MCPError(f"{cfg_path}: 'mcpServers' must be an object")
        return cls({name: ServerSpec.from_dict(name, spec) for name, spec in servers.items()})

    @property
    def names(self) -> list[str]:
        return sorted(self.clients)

    def enabled(self) -> list[str]:
        return [n for n in self.names if not self.clients[n].spec.disabled]

    def client(self, server: str) -> MCPClient:
        if server not in self.clients:
            raise MCPError(f"unknown MCP server '{server}'. Configured: {', '.join(self.names) or 'none'}")
        return self.clients[server]

    def list_tools(self, server: str) -> list[MCPTool]:
        return self.client(server).list_tools()

    def all_tools(self) -> list[MCPTool]:
        """Starts every enabled server. Use only when the full catalog is really needed."""
        return [t for n in self.enabled() for t in self.client(n).list_tools()]

    def call(self, server: str, tool: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.client(server).call_tool(tool, arguments)

    def call_qualified(self, qualified: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Call by ``mcp__<server>__<tool>``."""
        try:
            _prefix, server, tool = qualified.split("__", 2)
        except ValueError as exc:
            raise MCPError(f"not a qualified MCP tool name: {qualified}") from exc
        return self.call(server, tool, arguments)

    def started(self) -> list[str]:
        return [n for n, c in self.clients.items() if c.started]

    def shutdown_all(self) -> None:
        for c in self.clients.values():
            c.close()

    def __enter__(self) -> MCPRegistry:
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown_all()

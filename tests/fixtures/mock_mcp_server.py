"""Minimal stdio MCP server for tests: newline-delimited JSON-RPC 2.0 on stdin/stdout.

Tools: echo, add, fail (isError result), slow (sleeps), crash (exits).
tools/list is paginated (two pages) to exercise cursors. If MOCK_MCP_MARKER is set,
the server writes that file on start so tests can prove when it was spawned.
"""

import json
import os
import sys
import time

if os.environ.get("MOCK_MCP_MARKER"):
    with open(os.environ["MOCK_MCP_MARKER"], "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))

TOOLS = [
    {"name": "echo", "description": "Echo text", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
    {"name": "add", "description": "Add numbers", "inputSchema": {"type": "object"}},
    {"name": "fail", "description": "Always errors", "inputSchema": {"type": "object"}},
    {"name": "slow", "description": "Sleeps", "inputSchema": {"type": "object"}},
    {"name": "crash", "description": "Exits", "inputSchema": {"type": "object"}},
]


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


print("mock server starting", file=sys.stderr, flush=True)
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    method, rid, params = req.get("method"), req.get("id"), req.get("params") or {}
    if rid is None:
        continue  # notification
    # A server-initiated notification before every reply: clients must skip it.
    send({"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": method}})
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": params.get("protocolVersion"),
              "capabilities": {"tools": {}}, "serverInfo": {"name": "mock", "version": "1"}}})
    elif method == "tools/list":
        page = 1 if params.get("cursor") == "p2" else 0
        tools = TOOLS[:3] if page == 0 else TOOLS[3:]
        result = {"tools": tools}
        if page == 0:
            result["nextCursor"] = "p2"
        send({"jsonrpc": "2.0", "id": rid, "result": result})
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        if name == "echo":
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": args.get("text", "")}]}})
        elif name == "add":
            total = sum(args.get("values", []))
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": str(total)}],
                  "structuredContent": {"total": total}}})
        elif name == "fail":
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "boom"}], "isError": True}})
        elif name == "slow":
            time.sleep(float(args.get("seconds", 5)))
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": []}})
        elif name == "crash":
            print("fatal: crash requested", file=sys.stderr, flush=True)
            sys.exit(3)
        else:
            send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"Unknown tool: {name}"}})
    else:
        send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}})

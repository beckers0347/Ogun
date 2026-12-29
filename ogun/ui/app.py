"""Ogun desktop app (tkinter + ttk, no third-party UI dependencies).

The window only renders. All model calls, patching and verification run on a
daemon thread inside ``Controller``; this module polls its queue with
``root.after`` so the window never blocks.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from ogun.coding.events import LoopEvent, Step
from ogun.core.types import CodingOutcome
from ogun.core.updater import UpdateOutcome, UpdateStatus
from ogun.reasoning.toolsmith import ToolNeed

from .controller import (
    ROADMAP_STEPS,
    Controller,
    PendingUpgrade,
    RunRequest,
    State,
    UiMessage,
    UpgradeState,
    format_event,
    tier_badge,
)

POLL_MS = 50
SETTINGS = Path.home() / ".ogun" / "ui_settings.json"

C = {
    "bg": "#0e1013", "panel": "#15181d", "field": "#1b1f26", "border": "#262b34",
    "fg": "#d7dce4", "muted": "#8a93a2", "accent": "#5b8cff", "accent_hi": "#79a2ff",
    "ok": "#3fb950", "fail": "#f2645a", "warn": "#d6a23a", "add": "#2ea043", "del": "#e5534b",
}
MONO = ("Cascadia Mono", 10) if os.name == "nt" else ("Menlo", 11)
UI = ("Segoe UI", 10) if os.name == "nt" else ("Helvetica", 11)
SCOPES = {"Auto": "auto", "Quick edit": "single", "Build in milestones": "milestones"}
_MARKER = re.compile(r"^(<{7} SEARCH|={7}|>{7} REPLACE)\s*$", re.MULTILINE)


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(data: dict) -> None:
    try:
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def apply_theme(root: tk.Tk) -> None:
    root.configure(bg=C["bg"])
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=C["bg"], foreground=C["fg"], fieldbackground=C["field"],
                    bordercolor=C["border"], lightcolor=C["border"], darkcolor=C["border"],
                    troughcolor=C["panel"], font=UI)
    style.configure("TFrame", background=C["bg"])
    style.configure("Panel.TFrame", background=C["panel"])
    style.configure("TLabel", background=C["bg"], foreground=C["fg"])
    style.configure("Muted.TLabel", background=C["bg"], foreground=C["muted"])
    style.configure("Head.TLabel", background=C["panel"], foreground=C["muted"], font=(UI[0], 9, "bold"))
    style.configure("Badge.TLabel", background=C["field"], foreground=C["accent_hi"], padding=(10, 4))
    style.configure("Path.TLabel", background=C["field"], foreground=C["fg"], padding=(8, 4))
    style.configure("TButton", background=C["field"], foreground=C["fg"], padding=(12, 5), borderwidth=1)
    style.map("TButton", background=[("disabled", C["panel"]), ("active", C["border"])],
              foreground=[("disabled", C["muted"])])
    style.configure("Accent.TButton", background=C["accent"], foreground="#ffffff")
    style.map("Accent.TButton", background=[("disabled", C["border"]), ("active", C["accent_hi"])])
    style.configure("TEntry", fieldbackground=C["field"], foreground=C["fg"], insertcolor=C["fg"], padding=4)
    style.configure("TCombobox", fieldbackground=C["field"], background=C["field"], foreground=C["fg"],
                    arrowcolor=C["fg"], padding=3)
    style.map("TCombobox", fieldbackground=[("readonly", C["field"])], foreground=[("readonly", C["fg"])])
    root.option_add("*TCombobox*Listbox.background", C["field"])
    root.option_add("*TCombobox*Listbox.foreground", C["fg"])
    root.option_add("*TCombobox*Listbox.selectBackground", C["accent"])
    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background=C["border"], troughcolor=C["panel"],
                        bordercolor=C["panel"], lightcolor=C["border"], darkcolor=C["border"],
                        arrowcolor=C["muted"], gripcount=0)
        style.map(f"{orient}.TScrollbar", background=[("active", C["muted"]), ("pressed", C["accent"])])
    style.configure("TPanedwindow", background=C["bg"])
    style.configure("Status.TLabel", background=C["panel"], foreground=C["muted"], padding=(10, 3))
    style.configure("TNotebook", background=C["panel"], borderwidth=0, tabmargins=(8, 6, 8, 0))
    style.configure("TNotebook.Tab", background=C["field"], foreground=C["muted"], padding=(12, 5), borderwidth=0)
    style.map("TNotebook.Tab", background=[("selected", C["panel"])], foreground=[("selected", C["accent_hi"])])
    style.configure("Treeview", background=C["panel"], fieldbackground=C["panel"], foreground=C["fg"],
                    bordercolor=C["border"], rowheight=24)
    style.map("Treeview", background=[("selected", C["accent"])], foreground=[("selected", "#ffffff")])
    style.configure("Treeview.Heading", background=C["field"], foreground=C["muted"], relief="flat")


def diff_tag(line: str) -> str:
    return ("hunk" if line.startswith("@@") else "dim" if line.startswith(("---", "+++"))
            else "add" if line.startswith("+") else "del" if line.startswith("-") else "dim")


def text_widget(parent: tk.Widget, **kw) -> tk.Text:
    t = tk.Text(parent, bg=C["panel"], fg=C["fg"], insertbackground=C["fg"], relief="flat", wrap="word",
                selectbackground=C["accent"], highlightthickness=1, highlightbackground=C["border"],
                highlightcolor=C["accent"], padx=10, pady=8, font=MONO, **kw)
    t.tag_configure("user", foreground=C["accent_hi"], font=(UI[0], UI[1], "bold"), spacing1=8, spacing3=4)
    t.tag_configure("model", foreground=C["fg"])
    t.tag_configure("marker", foreground=C["warn"])
    t.tag_configure("warn", foreground=C["warn"])
    t.tag_configure("info", foreground=C["muted"])
    t.tag_configure("step", foreground=C["accent_hi"])
    t.tag_configure("ok", foreground=C["ok"])
    t.tag_configure("fail", foreground=C["fail"])
    t.tag_configure("add", foreground=C["add"])
    t.tag_configure("del", foreground=C["del"])
    t.tag_configure("hunk", foreground=C["accent"])
    t.tag_configure("dim", foreground=C["muted"])
    t.tag_configure("head", foreground=C["muted"], font=(UI[0], 9, "bold"), spacing1=6)
    return t


class OgunApp:
    def __init__(self, root: tk.Tk, controller: Controller | None = None):
        self.root = root
        self.ctl = controller or Controller()
        self.settings = load_settings()
        self.repo = tk.StringVar(value=self.settings.get("repo") or os.getcwd())
        self.test_cmd = tk.StringVar(value=self.settings.get("test_command", ""))
        self.scope = tk.StringVar(value=self.settings.get("scope", "Auto"))
        self.inference_host = tk.StringVar(
            value=self.settings.get("inference_host") or os.environ.get("OGUN_INFERENCE_HOST", "")
        )
        self.server_url = tk.StringVar(value=self.settings.get("server_url") or os.environ.get("OGUN_SERVER_URL", ""))
        self.server_token = tk.StringVar(
            value=self.settings.get("server_token") or os.environ.get("OGUN_SERVER_TOKEN", "")
        )
        self.update_btn_text = tk.StringVar(value="Server & Updates")
        self.upgrade_dialog: UpgradeDialog | None = None
        self.update_dialog: SoftwareUpdateDialog | None = None
        self.badge = tk.StringVar(value="Probing hardware…")
        self.status = tk.StringVar(value="Ready")
        self._streamed = False
        self._started = 0.0

        self._sync_remote_config()

        root.title("Ogun — Coding Bot")
        root.geometry("1280x800")
        root.minsize(900, 560)
        apply_theme(root)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.ctl.load_models()
        self.ctl.load_extensions()
        self.ctl.check_for_updates(self._effective_update_url(),
                                   self.server_token.get().strip() or None, fetch=False)
        root.after(POLL_MS, self._poll)

    # ---------------------------------------------------------------- layout
    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Project", style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Label(top, textvariable=self.repo, style="Path.TLabel").grid(row=0, column=1, sticky="ew")
        ttk.Button(top, text="Browse…", command=self.browse).grid(row=0, column=2, padx=(8, 12))
        ttk.Label(top, textvariable=self.badge, style="Badge.TLabel").grid(row=0, column=3, padx=(4, 0))
        top.columnconfigure(1, weight=1)

        row2 = ttk.Frame(self.root, padding=(12, 4, 12, 8))
        row2.pack(fill="x")
        ttk.Label(row2, text="Verify command", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        ttk.Entry(row2, textvariable=self.test_cmd, width=48).pack(side="left")
        ttk.Label(row2, text="optional; syntax, compile and ruff always run", style="Muted.TLabel").pack(
            side="left", padx=12)
        ttk.Label(row2, text="Scope", style="Muted.TLabel").pack(side="left", padx=(8, 8))
        ttk.Combobox(row2, textvariable=self.scope, values=list(SCOPES), state="readonly", width=20).pack(side="left")
        self.upgrade_btn = ttk.Button(row2, text="Review Reasoning Upgrade", command=self.review_upgrade)
        self.upgrade_btn.pack(side="right")
        self.update_btn = ttk.Button(row2, textvariable=self.update_btn_text, command=self.open_updater)
        self.update_btn.pack(side="right", padx=(0, 8))

        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=12)

        left = ttk.Frame(panes, style="Panel.TFrame")
        ttk.Label(left, text="TRANSCRIPT", style="Head.TLabel").pack(anchor="w", padx=10, pady=(8, 4))
        self.transcript = self._scrolled(left)
        prompt_wrap = ttk.Frame(left, style="Panel.TFrame", padding=(8, 8, 8, 8))
        prompt_wrap.pack(fill="x")
        self.prompt = text_widget(prompt_wrap, height=5)
        self.prompt.configure(font=UI, wrap="word")
        self.prompt.pack(fill="x")
        self.prompt.bind("<Return>", self._on_enter)
        self.prompt.bind("<Shift-Return>", self._on_shift_enter)
        buttons = ttk.Frame(prompt_wrap, style="Panel.TFrame")
        buttons.pack(fill="x", pady=(8, 0))
        ttk.Label(buttons, text="Enter to run  •  Shift+Enter for a new line", style="Head.TLabel").pack(side="left")
        ttk.Button(buttons, text="Clear", command=self.clear).pack(side="right")
        self.stop_btn = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right", padx=6)
        self.run_btn = ttk.Button(buttons, text="Run", style="Accent.TButton", command=self.run)
        self.run_btn.pack(side="right")
        panes.add(left, weight=3)

        right = ttk.Notebook(panes)
        roadmap_tab = ttk.Frame(right, style="Panel.TFrame")
        self.roadmap_text = self._scrolled(roadmap_tab)
        verify_tab = ttk.Frame(right, style="Panel.TFrame")
        self.inspector = self._scrolled(verify_tab)
        self.inspector.configure(wrap="none")
        right.add(roadmap_tab, text="Roadmap & Plan")
        right.add(verify_tab, text="Verification & Critic")
        right.add(self._build_extensions(right), text="Extensions")
        self.tabs = right
        panes.add(right, weight=2)

        ttk.Label(self.root, textvariable=self.status, style="Status.TLabel").pack(fill="x", side="bottom")
        self.prompt.focus_set()

    def _build_extensions(self, parent: tk.Widget) -> ttk.Frame:
        tab = ttk.Frame(parent, style="Panel.TFrame")
        bar = ttk.Frame(tab, style="Panel.TFrame", padding=(8, 8, 8, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="MCP servers, plugins and skills (nothing starts until a task needs it)",
                  style="Head.TLabel").pack(side="left")
        ttk.Button(bar, text="Reload", command=self.reload_extensions).pack(side="right")
        ttk.Button(bar, text="Use skill", command=self.use_skill).pack(side="right", padx=6)
        ttk.Button(bar, text="Build tool…", command=self.build_tool).pack(side="right")
        frame = ttk.Frame(tab, style="Panel.TFrame")
        frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        tree = ttk.Treeview(frame, columns=("kind", "status", "detail"), show="tree headings", selectmode="browse")
        tree.heading("#0", text="Name")
        tree.column("#0", width=150, stretch=False)
        for col, width in (("kind", 60), ("status", 130), ("detail", 360)):
            tree.heading(col, text=col.capitalize())
            tree.column(col, width=width, stretch=col == "detail")
        tree.tag_configure("error", foreground=C["fail"])
        tree.tag_configure("running", foreground=C["ok"])
        tree.bind("<Double-1>", lambda _e: self.use_skill())
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        tree.pack(side="left", fill="both", expand=True)
        self.ext_tree = tree
        return tab

    def _scrolled(self, parent: tk.Widget) -> tk.Text:
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill="both", expand=True, padx=8)
        text = text_widget(frame, state="disabled")
        bar = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return text

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _append(widget: tk.Text, text: str, tag: str = "") -> None:
        at_bottom = widget.yview()[1] > 0.98
        widget.configure(state="normal")
        widget.insert("end", text, tag)
        widget.configure(state="disabled")
        if at_bottom:
            widget.see("end")

    def _mark_blocks(self, start: str) -> None:
        """Colour SEARCH/REPLACE markers in the reply that starts at index ``start``."""
        body = self.transcript.get(start, "end")
        for m in _MARKER.finditer(body):
            self.transcript.tag_add("marker", f"{start}+{m.start()}c", f"{start}+{m.end()}c")

    def _append_diff(self, diff: str, widget: tk.Text | None = None) -> None:
        widget = widget or self.inspector
        for line in diff.splitlines(keepends=True):
            self._append(widget, line, diff_tag(line))
        if diff and not diff.endswith("\n"):
            self._append(widget, "\n")

    def _render_roadmap(self) -> None:
        w = self.roadmap_text
        w.configure(state="normal")
        w.delete("1.0", "end")
        for text, tag in self.ctl.roadmap.lines():
            w.insert("end", text, tag)
        w.configure(state="disabled")

    def _render_extensions(self) -> None:
        tree = self.ext_tree
        tree.delete(*tree.get_children())
        for row in self.ctl.extensions:
            tag = "error" if row.status == "error" else "running" if row.status in ("running", "loaded") else ""
            tree.insert("", "end", text=row.name, values=(row.kind, row.status, row.detail), tags=(tag,))

    def _set_running(self, running: bool) -> None:
        self.run_btn.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")

    # ------------------------------------------------------------- commands
    def browse(self) -> None:
        folder = filedialog.askdirectory(initialdir=self.repo.get() or os.getcwd(), title="Choose a project folder")
        if folder:
            self.repo.set(os.path.normpath(folder))

    def _on_enter(self, _event: tk.Event) -> str:
        self.run()
        return "break"

    def _on_shift_enter(self, _event: tk.Event) -> str:
        self.prompt.insert("insert", "\n")
        return "break"

    def run(self) -> None:
        task = self.prompt.get("1.0", "end").strip()
        if not task or self.ctl.state is not State.IDLE:
            return
        if not Path(self.repo.get()).is_dir():
            messagebox.showerror("Ogun", f"Project folder not found:\n{self.repo.get()}")
            return
        self._sync_remote_config()
        req = RunRequest(task=task, repo=self.repo.get(), model=None,
                         test_command=self.test_cmd.get().strip() or None,
                         scope=SCOPES.get(self.scope.get(), "auto"),
                         inference_host=self.inference_host.get().strip() or None,
                         server_url=self._effective_update_url(),
                         server_token=self.server_token.get().strip() or None)
        if self.ctl.start(req):
            self._streamed = False
            self.prompt.delete("1.0", "end")
            self._append(self.transcript, f"▸ {task}\n", "user")
            self._append(self.inspector, f"— {time.strftime('%H:%M:%S')}  {Path(req.repo).name}\n", "step")
            self._started = time.monotonic()
            self._set_running(True)
            self.status.set(f"Running in {req.repo}")
            self._render_roadmap()
            self.tabs.select(0)
            self._save_ui_settings()

    def stop(self) -> None:
        self.ctl.stop()
        self.status.set("Stopping… (finishing the current step, then rolling back)")

    def clear(self) -> None:
        for w in (self.transcript, self.inspector):
            w.configure(state="normal")
            w.delete("1.0", "end")
            w.configure(state="disabled")

    def close(self) -> None:
        if self.ctl.upgrade_state is UpgradeState.APPLYING:
            self._info("Ogun", "An approved upgrade is being verified. Close Ogun after it finishes, so a "
                               "failed check can still roll the change back.")
            return
        if self.upgrade_dialog is not None:
            self.upgrade_dialog.reject()
        self.status.set("Stopping…")
        self.ctl.shutdown(timeout=15.0)  # let a running task stop and roll back first
        self.root.destroy()

    def reload_extensions(self) -> None:
        self.status.set("Reloading extensions…")
        self.ctl.load_extensions()

    def use_skill(self) -> None:
        """Put ``/skill <name>`` at the start of the prompt for the selected skill."""
        selected = self.ext_tree.selection()
        if not selected:
            self.status.set("Select a skill in the Extensions tab first")
            return
        item = self.ext_tree.item(selected[0])
        if item["values"][0] != "skill":
            self.status.set("Only skills can be invoked from here; tools are offered when the plan needs them")
            return
        current = self.prompt.get("1.0", "end").strip()
        current = re.sub(r"^/skill\s+\S+\s*", "", current)
        self.prompt.delete("1.0", "end")
        self.prompt.insert("1.0", f"/skill {item['text']} {current}")
        self.prompt.focus_set()

    def build_tool(self) -> None:
        """Ask Ogun to write a tool: the one the model last asked for, or one you describe."""
        need = None
        if self.ctl.tool_requests:
            latest = self.ctl.tool_requests[-1]
            if messagebox.askyesno("Build tool", f"The model asked for this tool:\n\n{latest.describe()}\n\n"
                                                 "Write it now? You review the code before anything is installed."):
                need = latest
        if need is None:
            text = simpledialog.askstring("Build tool", "Describe the tool Ogun should build for itself:",
                                          parent=self.root)
            if not text or not text.strip():
                return
            need = ToolNeed.from_description(text)
        if self.ctl.propose_tool(need, None):
            self.upgrade_btn.configure(state="disabled")
            self.status.set(f"Writing tool '{need.name}' (nothing is installed or run until you approve)…")

    def _sync_remote_config(self) -> None:
        self.ctl.set_remote_config(
            inference_host=self.inference_host.get(),
            server_url=self.server_url.get(),
            server_token=self.server_token.get(),
        )

    def _effective_update_url(self) -> str | None:
        explicit = self.server_url.get().strip()
        if explicit:
            return explicit
        return self.ctl.build_config().server_url

    def _save_ui_settings(self) -> None:
        self._sync_remote_config()
        save_settings({
            "repo": self.repo.get(),
            "test_command": self.test_cmd.get(),
            "scope": self.scope.get(),
            "inference_host": self.inference_host.get().strip(),
            "server_url": self.server_url.get().strip(),
            "server_token": self.server_token.get().strip(),
        })

    def reconnect_inference(self) -> None:
        self._save_ui_settings()
        host = self.inference_host.get().strip()
        self.badge.set(f"Connecting to {host}…" if host else "Probing local hardware…")
        self.ctl.load_models()

    def open_updater(self) -> None:
        if self.update_dialog is not None:
            try:
                self.update_dialog.top.lift()
                return
            except tk.TclError:
                self.update_dialog = None
        self.update_dialog = SoftwareUpdateDialog(self)
        self.update_dialog.check_now()

    def relaunch_app(self) -> None:
        self._save_ui_settings()
        subprocess.Popen([sys.executable, "-m", "ogun.ui"])  # noqa: S603
        self.close()

    def review_upgrade(self) -> None:
        if self.ctl.propose_upgrade(None):
            self.upgrade_btn.configure(state="disabled")
            self.status.set("Preparing a reasoning upgrade proposal (reads failure logs, changes nothing)…")

    def _open_upgrade_dialog(self, pending: PendingUpgrade) -> None:
        self.upgrade_dialog = UpgradeDialog(self, pending)

    @staticmethod
    def _info(title: str, text: str) -> None:
        messagebox.showinfo(title, text)

    # ---------------------------------------------------------------- queue
    def _poll(self) -> None:
        try:
            for msg in self.ctl.drain():
                self.handle(msg)
            if self.ctl.state is not State.IDLE:
                self.status.set(f"{self.ctl.state.value.capitalize()} • {time.monotonic() - self._started:.0f}s")
        finally:
            self.root.after(POLL_MS, self._poll)

    def handle(self, msg: UiMessage) -> None:
        if msg.kind == "models":
            info = msg.payload
            remote_host = info.get("remote_host")
            self.badge.set(tier_badge(info["profile"], remote_host=remote_host))
            if info["error"]:
                if remote_host:
                    self.status.set(f"Inference server {remote_host} not reachable: check Tailscale & Ollama (:11434)")
                else:
                    self.status.set("Ollama not reachable: start it with  ollama serve")
        elif msg.kind == "event":
            self._on_event(msg.payload)
        elif msg.kind == "done":
            self._on_done(msg.payload)
        elif msg.kind == "error":
            self._append(self.inspector, f"error         {msg.payload}\n", "fail")
            self._set_running(False)
            self.status.set("Error — see the Verification & Critic tab")
        elif msg.kind == "extensions":
            self._render_extensions()
            errors = sum(1 for r in self.ctl.extensions if r.status == "error")
            self.status.set(f"{len(self.ctl.extensions)} extension(s) found" + (f", {errors} with errors" if errors else ""))
        elif msg.kind == "proposal":
            pending: PendingUpgrade = msg.payload
            self._review_kind = pending.kind
            noun = "Tool" if pending.kind == "tool" else "Upgrade"
            if self.ctl.upgrade_state is UpgradeState.AWAITING:
                self.status.set(f"{noun} proposed: review it and approve or reject")
                self._open_upgrade_dialog(pending)
            else:
                self.upgrade_btn.configure(state="normal")
                reason = "; ".join(pending.proposal.problems) or "no applicable change"
                self.status.set(f"No {noun.lower()} proposed: {reason}")
                self._info("New tool" if pending.kind == "tool" else "Reasoning upgrade",
                           f"Nothing to apply.\n\n{reason}\n\n{pending.note}".strip())
        elif msg.kind == "upgrade_result":
            result = msg.payload
            tool = getattr(self, "_review_kind", "upgrade") == "tool"
            self.upgrade_btn.configure(state="normal")
            done = "Tool installed and tested: " if tool else "Upgrade applied and verified: "
            self.status.set((done if result.applied else ("Tool not installed: " if tool else "Upgrade not applied: "))
                            + result.message)
            if self.upgrade_dialog is not None:
                self.upgrade_dialog.show_result(result)
            if tool and result.applied:
                self.ctl.load_extensions()
        elif msg.kind == "upgrade_rejected":
            self.upgrade_btn.configure(state="normal")
            self.status.set("Rejected; nothing was changed")
        elif msg.kind == "upgrade_error":
            self.upgrade_btn.configure(state="normal")
            self.status.set(str(msg.payload))
            if self.upgrade_dialog is not None:
                self.upgrade_dialog.close()
            self._info("Reasoning upgrade", str(msg.payload))
        elif msg.kind == "update_status":
            st: UpdateStatus = msg.payload
            if st.commits_behind > 0:
                self.update_btn_text.set(f"Update Ogun ({st.commits_behind} new)")
                self.status.set(f"Ogun update available: {st.commits_behind} commit(s) behind {st.remote}/{st.branch}")
            elif st.current_sha:
                self.update_btn_text.set(f"Update Ogun ({st.current_sha})")
            if self.update_dialog is not None:
                self.update_dialog.show_status(st)
        elif msg.kind == "update_result":
            out: UpdateOutcome = msg.payload
            if out.current_sha:
                self.update_btn_text.set(f"Update Ogun ({out.current_sha})")
            self.status.set(out.message)
            if self.update_dialog is not None:
                self.update_dialog.show_outcome(out)
        elif msg.kind == "update_error":
            err = str(msg.payload)
            self.status.set(err)
            if self.update_dialog is not None:
                self.update_dialog.show_error(err)

    def _on_event(self, ev: LoopEvent) -> None:
        if ev.step in ROADMAP_STEPS:
            self._render_roadmap()  # the controller already applied the event in drain()
        if ev.step is Step.PATCHING:
            self._streamed = False
            self._reply_start = self.transcript.index("end-1c")
        if ev.step is Step.TOKEN:
            if not self._streamed:  # first token of a reply that had no PATCHING step (direct answers)
                self._reply_start = self.transcript.index("end-1c")
            self._streamed = True
        if ev.step is Step.RESPONSE:
            if not self._streamed:
                self._append(self.transcript, ev.data.get("text", ""), "model")
            self._append(self.transcript, "\n\n")
            self._mark_blocks(getattr(self, "_reply_start", "1.0"))
            return
        pane, text, tag = format_event(ev)
        self._append(self.transcript if pane == "transcript" else self.inspector, text, tag)
        if ev.step is Step.PATCH:
            for diff in ev.data.get("diffs", {}).values():
                self._append_diff(diff)
        elif ev.step in (Step.LINT, Step.TEST, Step.VERIFY_FAILED) and ev.ok is False:
            out = ev.data.get("output", "")
            if out and ev.step is not Step.VERIFY_FAILED:
                self._append(self.inspector, out[-3000:].rstrip() + "\n", "dim")
        elif ev.step is Step.CRITIQUING and ev.ok is False and ev.data.get("report"):
            self._append(self.inspector, ev.data["report"].rstrip() + "\n", "fail")

    def _on_done(self, out: CodingOutcome) -> None:
        self._set_running(False)
        secs = time.monotonic() - self._started
        if out.attempts == 0 and not out.cancelled and out.final_response:  # answered without a coding run
            if not out.streamed:  # streamed answers are already in the transcript
                self._append(self.transcript, out.final_response.rstrip() + "\n\n", "model")
            self.status.set(out.final_response.splitlines()[-1][:160])
        elif out.cancelled:
            kept = f" • kept: {', '.join(out.files_changed)}" if out.files_changed else ""
            self.status.set(f"Stopped after {secs:.0f}s; unfinished changes rolled back{kept}")
        elif out.success:
            files = ", ".join(out.files_changed) or "no files"
            self.status.set(f"Verified in {out.attempts} attempt(s), {secs:.0f}s • {files}")
        else:
            kept = f" • kept: {', '.join(out.files_changed)}" if out.files_changed else ""
            self.status.set(f"Failed after {out.attempts} attempt(s), {secs:.0f}s; unfinished changes rolled back{kept}")
            reason = next((ln.strip() for ln in out.verify_output.splitlines() if ln.strip()), "verification failed")
            self._append(self.transcript, f"✗ No change was kept: {reason[:300]}\n"
                                          "  (details in the Verification & Critic tab)\n\n", "fail")
        if out.summary:
            self._append(self.transcript, out.summary.rstrip() + "\n\n", "model")
        for note in out.notes:
            self._append(self.transcript, f"⚠ {note}\n", "warn")
        if self.ctl.tool_requests:
            names = ", ".join(n.name for n in self.ctl.tool_requests)
            self.status.set(self.status.get() + f" • model asked for tool(s): {names} (Extensions → Build tool…)")


class UpgradeDialog:
    """Shows one proposal. Applies it only when the user clicks Approve & Apply."""

    def __init__(self, app: OgunApp, pending: PendingUpgrade):
        self.app = app
        p = pending.proposal
        top = tk.Toplevel(app.root)
        tool = pending.kind == "tool"
        top.title("Review new tool" if tool else "Review reasoning upgrade")
        top.geometry("860x620")
        top.configure(bg=C["bg"])
        top.transient(app.root)
        top.protocol("WM_DELETE_WINDOW", self.reject)
        self.top = top
        body = ttk.Frame(top, padding=14)
        body.pack(fill="both", expand=True)
        rows = [("Target", p.target), ("Files", ", ".join(p.files)), ("Why", p.rationale),
                ("Expected benefit", p.expected_benefit)]
        if tool:
            rows.append(("Risks", "\n".join(p.risks) or "none found (no network, process or delete calls)"))
        if pending.note:
            rows.append(("Note", pending.note))
        for r, (label, value) in enumerate(rows):
            ttk.Label(body, text=label, style="Muted.TLabel").grid(row=r, column=0, sticky="nw", padx=(0, 12), pady=2)
            ttk.Label(body, text=value, wraplength=680, justify="left").grid(row=r, column=1, sticky="w", pady=2)
        diff_frame = ttk.Frame(body, style="Panel.TFrame")
        diff_frame.grid(row=len(rows), column=0, columnspan=2, sticky="nsew", pady=(10, 8))
        body.rowconfigure(len(rows), weight=1)
        body.columnconfigure(1, weight=1)
        self.diff = text_widget(diff_frame, state="disabled")
        self.diff.configure(wrap="none")
        bar = ttk.Scrollbar(diff_frame, orient="vertical", command=self.diff.yview)
        self.diff.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.diff.pack(side="left", fill="both", expand=True)
        app._append_diff(pending.diff or p.edit, self.diff)
        self.checks_text = ("ruff, a load check and the tool's own tests" if tool
                            else "pytest, ruff and the boundary check")
        self.message = tk.StringVar(value=f"Nothing has been written or run. Approving {'installs' if tool else 'applies'}"
                                          f" it, then runs {self.checks_text}, and removes it again if any fails.")
        ttk.Label(body, textvariable=self.message, style="Muted.TLabel", wraplength=820).grid(
            row=len(rows) + 1, column=0, columnspan=2, sticky="w")
        buttons = ttk.Frame(body)
        buttons.grid(row=len(rows) + 2, column=0, columnspan=2, sticky="e", pady=(10, 0))
        self.reject_btn = ttk.Button(buttons, text="Reject", command=self.reject)
        self.reject_btn.pack(side="right")
        self.approve_btn = ttk.Button(buttons, text="Approve & Install" if tool else "Approve & Apply",
                                      style="Accent.TButton", command=self.approve)
        self.approve_btn.pack(side="right", padx=8)
        top.grab_set()

    def approve(self) -> None:
        if self.app.ctl.approve_upgrade():
            self.approve_btn.configure(state="disabled")
            self.reject_btn.configure(state="disabled")
            self.message.set(f"Writing, then running {self.checks_text}… (any failure rolls every change back)")

    def reject(self) -> None:
        if self.app.ctl.upgrade_state is UpgradeState.APPLYING:
            return  # verification is running; the result will arrive shortly
        self.app.ctl.reject_upgrade()
        self.close()

    def show_result(self, result) -> None:
        lines = [("Applied and verified. " if result.applied else
                  "Rolled back: nothing was kept. " if result.rolled_back else "Not applied. ") + result.message]
        lines += [f"{'ok  ' if c.ok else 'FAIL'}  {c.name}" for c in result.checks]
        self.message.set("\n".join(lines))
        self.approve_btn.pack_forget()
        self.reject_btn.configure(text="Close", state="normal", command=self.close)

    def close(self) -> None:
        if self.app.upgrade_dialog is self:
            self.app.upgrade_dialog = None
        try:
            self.top.grab_release()
            self.top.destroy()
        except tk.TclError:
            pass


class SoftwareUpdateDialog:
    """Inference server connection + one-click updater & rollback dialog."""

    def __init__(self, app: OgunApp):
        self.app = app
        top = tk.Toplevel(app.root)
        top.title("Ogun Server & Updates (Local / 24 GB Inference Server)")
        top.geometry("780x540")
        top.configure(bg=C["bg"])
        top.transient(app.root)
        top.protocol("WM_DELETE_WINDOW", self.close)
        self.top = top

        body = ttk.Frame(top, padding=14)
        body.pack(fill="both", expand=True)

        ttk.Label(
            body,
            text="Recommended setup: enter your 24 GB server's Tailscale IP in Inference Host (e.g. 100.64.0.5) "
                 "to route Ollama (:11434), ComfyUI (:8188), LiteLLM (:4000), and live updates (:8765) automatically. "
                 "Leave both blank to run & update purely locally.",
            style="Muted.TLabel",
            wraplength=740,
            justify="left",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        ttk.Label(body, text="Inference Host", style="Muted.TLabel").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(body, textvariable=app.inference_host, width=56).grid(row=1, column=1, sticky="ew", pady=3)

        ttk.Label(body, text="Update URL (opt.)", style="Muted.TLabel").grid(
            row=2, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Entry(body, textvariable=app.server_url, width=56).grid(row=2, column=1, sticky="ew", pady=3)

        ttk.Label(body, text="Auth Token", style="Muted.TLabel").grid(row=3, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(body, textvariable=app.server_token, width=56, show="*").grid(row=3, column=1, sticky="ew", pady=3)

        log_frame = ttk.Frame(body, style="Panel.TFrame")
        log_frame.grid(row=4, column=0, columnspan=2, sticky="nsew", pady=(10, 10))
        body.rowconfigure(4, weight=1)
        body.columnconfigure(1, weight=1)

        self.log = text_widget(log_frame, state="disabled")
        bar = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)

        self.summary = tk.StringVar(value="Ready to check GitHub for updates.")
        ttk.Label(body, textvariable=self.summary, style="Muted.TLabel", wraplength=740).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        btns = ttk.Frame(body)
        btns.grid(row=6, column=0, columnspan=2, sticky="ew")
        self.connect_btn = ttk.Button(btns, text="Apply & Reconnect", command=self.apply_host)
        self.connect_btn.pack(side="left")
        self.check_btn = ttk.Button(btns, text="Check GitHub", command=self.check_now)
        self.check_btn.pack(side="left", padx=8)
        self.apply_btn = ttk.Button(btns, text="Update & Verify", style="Accent.TButton", command=self.apply_now)
        self.apply_btn.pack(side="left")
        self.rollback_btn = ttk.Button(btns, text="Rollback", command=self.rollback_now)
        self.rollback_btn.pack(side="left", padx=8)
        self.relaunch_btn = ttk.Button(btns, text="Relaunch App", command=self.app.relaunch_app, state="disabled")
        self.relaunch_btn.pack(side="left")
        self.close_btn = ttk.Button(btns, text="Close", command=self.close)
        self.close_btn.pack(side="right")

    def _set_busy(self, busy: bool) -> None:
        state = "disabled" if busy else "normal"
        for btn in (self.connect_btn, self.check_btn, self.apply_btn, self.rollback_btn):
            btn.configure(state=state)

    def _write_log(self, lines: list[tuple[str, str]]) -> None:
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        for text, tag in lines:
            self.log.insert("end", text, tag)
        self.log.configure(state="disabled")

    def _target(self) -> tuple[str | None, str | None]:
        self.app._save_ui_settings()
        return (self.app._effective_update_url(),
                self.app.server_token.get().strip() or None)

    def apply_host(self) -> None:
        self.app.reconnect_inference()
        host = self.app.inference_host.get().strip()
        self.summary.set(
            f"Switched inference & updates to {host} (probing remote GPU & models…)"
            if host else "Switched back to local inference & local updates."
        )
        self.check_now()

    def check_now(self) -> None:
        url, tok = self._target()
        if self.app.ctl.check_for_updates(url, tok, fetch=True):
            self._set_busy(True)
            self.summary.set(f"Checking {'remote server ' + url if url else 'local repository'} against GitHub…")

    def apply_now(self) -> None:
        url, tok = self._target()
        if self.app.ctl.apply_app_update(url, tok, run_smoke_checks=True):
            self._set_busy(True)
            self.relaunch_btn.configure(state="disabled")
            self.summary.set(
                "Pulling latest commits, running boundary & smoke verification"
                + (" and hot-restarting server…" if url else "… (auto-rolls back on any failure)")
            )

    def rollback_now(self) -> None:
        url, tok = self._target()
        if not messagebox.askyesno(
            "Rollback Ogun",
            f"Roll back {'remote server ' + url if url else 'local Ogun'} to its last known-good commit?",
            parent=self.top,
        ):
            return
        if self.app.ctl.rollback_app_update(url, tok):
            self._set_busy(True)
            self.summary.set("Rolling back to last known-good commit…")

    def show_status(self, st: UpdateStatus) -> None:
        self._set_busy(False)
        lines: list[tuple[str, str]] = [
            (f"Target:          {st.target}\n", "step"),
            (f"Current commit:  {st.current_sha}  (branch: {st.branch})\n", ""),
            (f"Working tree:    {'DIRTY (commit/stash before updating)' if st.dirty else 'clean'}\n",
             "warn" if st.dirty else "ok"),
            (f"Last known-good: {st.last_good_sha or 'none recorded yet'}\n", "dim"),
            (f"Commits behind:  {st.commits_behind} ({st.remote}/{st.branch})\n",
             "step" if st.commits_behind else "ok"),
        ]
        if st.error:
            lines.append((f"\nWarning: {st.error}\n", "fail"))
        if st.pending_commits:
            lines.append(("\nPending commits on GitHub:\n", "head"))
            for c in st.pending_commits:
                lines.append((f"  • {c}\n", ""))
        self._write_log(lines)
        if st.error:
            self.summary.set(st.error)
        elif st.commits_behind > 0:
            self.summary.set(f"{st.commits_behind} new commit(s) ready. Click 'Update & Verify' to apply safely.")
        else:
            self.summary.set(f"Up to date at {st.current_sha}.")

    def show_outcome(self, out: UpdateOutcome) -> None:
        self._set_busy(False)
        tag = "ok" if out.ok else "fail"
        lines: list[tuple[str, str]] = [
            (f"Target:   {out.target}\n", "step"),
            (f"Result:   {out.message}\n", tag),
            (f"Commit:   {out.previous_sha} -> {out.current_sha}\n", ""),
        ]
        if out.checks:
            lines.append(("\nVerification gate:\n", "head"))
            for name, passed, detail in out.checks:
                lines.append((f"  [{'PASS' if passed else 'FAIL'}] {name}\n", "ok" if passed else "fail"))
                if not passed and detail:
                    lines.append((f"    {detail.strip()[:400]}\n", "dim"))
        self._write_log(lines)
        self.summary.set(out.message)
        if out.ok and out.restart_required and out.target == "local":
            self.relaunch_btn.configure(state="normal")

    def show_error(self, message: str) -> None:
        self._set_busy(False)
        self._write_log([(f"Error: {message}\n", "fail")])
        self.summary.set(message)

    def close(self) -> None:
        if self.app.update_dialog is self:
            self.app.update_dialog = None
        try:
            self.top.destroy()
        except tk.TclError:
            pass


def main(argv: list[str] | None = None) -> int:
    try:
        root = tk.Tk()
        OgunApp(root).ctl.warm_up()
        root.mainloop()
        return 0
    except Exception:  # noqa: BLE001 - pythonw has no console, so leave a trace somewhere visible
        log = Path(__file__).resolve().parents[2] / "ogun_ui_error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            messagebox.showerror("Ogun failed to start", f"Details were written to:\n{log}")
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

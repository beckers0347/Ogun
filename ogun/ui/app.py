"""Ogun desktop app (tkinter + ttk, no third-party UI dependencies).

The window only renders. All model calls, patching and verification run on a
daemon thread inside ``Controller``; this module polls its queue with
``root.after`` so the window never blocks.
"""

from __future__ import annotations

import json
import os
import re
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from ogun.coding.events import LoopEvent, Step
from ogun.core.types import CodingOutcome

from .controller import Controller, RunRequest, State, UiMessage, format_event, tier_badge

POLL_MS = 50
SETTINGS = Path.home() / ".ogun" / "ui_settings.json"

C = {
    "bg": "#0e1013", "panel": "#15181d", "field": "#1b1f26", "border": "#262b34",
    "fg": "#d7dce4", "muted": "#8a93a2", "accent": "#5b8cff", "accent_hi": "#79a2ff",
    "ok": "#3fb950", "fail": "#f2645a", "warn": "#d6a23a", "add": "#2ea043", "del": "#e5534b",
}
MONO = ("Cascadia Mono", 10) if os.name == "nt" else ("Menlo", 11)
UI = ("Segoe UI", 10) if os.name == "nt" else ("Helvetica", 11)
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


def text_widget(parent: tk.Widget, **kw) -> tk.Text:
    t = tk.Text(parent, bg=C["panel"], fg=C["fg"], insertbackground=C["fg"], relief="flat", wrap="word",
                selectbackground=C["accent"], highlightthickness=1, highlightbackground=C["border"],
                highlightcolor=C["accent"], padx=10, pady=8, font=MONO, **kw)
    t.tag_configure("user", foreground=C["accent_hi"], font=(UI[0], UI[1], "bold"), spacing1=8, spacing3=4)
    t.tag_configure("model", foreground=C["fg"])
    t.tag_configure("marker", foreground=C["warn"])
    t.tag_configure("info", foreground=C["muted"])
    t.tag_configure("step", foreground=C["accent_hi"])
    t.tag_configure("ok", foreground=C["ok"])
    t.tag_configure("fail", foreground=C["fail"])
    t.tag_configure("add", foreground=C["add"])
    t.tag_configure("del", foreground=C["del"])
    t.tag_configure("hunk", foreground=C["accent"])
    t.tag_configure("dim", foreground=C["muted"])
    return t


class OgunApp:
    def __init__(self, root: tk.Tk, controller: Controller | None = None):
        self.root = root
        self.ctl = controller or Controller()
        self.settings = load_settings()
        self.repo = tk.StringVar(value=self.settings.get("repo") or os.getcwd())
        self.model = tk.StringVar(value=self.settings.get("model", ""))
        self.test_cmd = tk.StringVar(value=self.settings.get("test_command", ""))
        self.badge = tk.StringVar(value="Probing hardware…")
        self.status = tk.StringVar(value="Ready")
        self._streamed = False
        self._started = 0.0

        root.title("Ogun — Coding Bot")
        root.geometry("1280x800")
        root.minsize(900, 560)
        apply_theme(root)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.ctl.load_models()
        root.after(POLL_MS, self._poll)

    # ---------------------------------------------------------------- layout
    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        top.pack(fill="x")
        ttk.Label(top, text="Project", style="Muted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Label(top, textvariable=self.repo, style="Path.TLabel").grid(row=0, column=1, sticky="ew")
        ttk.Button(top, text="Browse…", command=self.browse).grid(row=0, column=2, padx=(8, 16))
        ttk.Label(top, text="Model", style="Muted.TLabel").grid(row=0, column=3, padx=(0, 8))
        self.model_box = ttk.Combobox(top, textvariable=self.model, width=28)
        self.model_box.grid(row=0, column=4)
        ttk.Label(top, textvariable=self.badge, style="Badge.TLabel").grid(row=0, column=5, padx=(12, 0))
        top.columnconfigure(1, weight=1)

        row2 = ttk.Frame(self.root, padding=(12, 4, 12, 8))
        row2.pack(fill="x")
        ttk.Label(row2, text="Verify command", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        ttk.Entry(row2, textvariable=self.test_cmd, width=48).pack(side="left")
        ttk.Label(row2, text="optional, e.g. python -m pytest -q   •   syntax check, compile and ruff always run",
                  style="Muted.TLabel").pack(side="left", padx=12)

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

        right = ttk.Frame(panes, style="Panel.TFrame")
        ttk.Label(right, text="PATCH & VERIFICATION", style="Head.TLabel").pack(anchor="w", padx=10, pady=(8, 4))
        self.inspector = self._scrolled(right)
        self.inspector.configure(wrap="none")
        panes.add(right, weight=2)

        ttk.Label(self.root, textvariable=self.status, style="Status.TLabel").pack(fill="x", side="bottom")
        self.prompt.focus_set()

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

    def _append_diff(self, diff: str) -> None:
        for line in diff.splitlines(keepends=True):
            tag = ("hunk" if line.startswith("@@") else "dim" if line.startswith(("---", "+++"))
                   else "add" if line.startswith("+") else "del" if line.startswith("-") else "dim")
            self._append(self.inspector, line, tag)
        if diff and not diff.endswith("\n"):
            self._append(self.inspector, "\n")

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
        req = RunRequest(task=task, repo=self.repo.get(), model=self.model.get().strip() or None,
                         test_command=self.test_cmd.get().strip() or None)
        if self.ctl.start(req):
            self.prompt.delete("1.0", "end")
            self._append(self.transcript, f"▸ {task}\n", "user")
            self._append(self.inspector, f"— {time.strftime('%H:%M:%S')}  {Path(req.repo).name}\n", "step")
            self._started = time.monotonic()
            self._set_running(True)
            self.status.set(f"Running in {req.repo}")
            save_settings({"repo": req.repo, "model": self.model.get(), "test_command": self.test_cmd.get()})

    def stop(self) -> None:
        self.ctl.stop()
        self.status.set("Stopping… (finishing the current step, then rolling back)")

    def clear(self) -> None:
        for w in (self.transcript, self.inspector):
            w.configure(state="normal")
            w.delete("1.0", "end")
            w.configure(state="disabled")

    def close(self) -> None:
        self.ctl.stop()
        self.root.destroy()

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
            self.badge.set(tier_badge(info["profile"]))
            self.model_box.configure(values=info["installed"])
            if not self.model.get() or (info["installed"] and self.model.get() not in info["installed"]):
                self.model.set(info["preferred"])
            if info["error"]:
                self.status.set("Ollama not reachable: start it with  ollama serve")
        elif msg.kind == "event":
            self._on_event(msg.payload)
        elif msg.kind == "done":
            self._on_done(msg.payload)
        elif msg.kind == "error":
            self._append(self.inspector, f"error         {msg.payload}\n", "fail")
            self._set_running(False)
            self.status.set("Error — see the inspector")

    def _on_event(self, ev: LoopEvent) -> None:
        if ev.step is Step.PATCHING:
            self._streamed = False
            self._reply_start = self.transcript.index("end-1c")
        if ev.step is Step.TOKEN:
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

    def _on_done(self, out: CodingOutcome) -> None:
        self._set_running(False)
        secs = time.monotonic() - self._started
        if out.cancelled:
            kept = f" • kept: {', '.join(out.files_changed)}" if out.files_changed else ""
            self.status.set(f"Stopped after {secs:.0f}s; unfinished changes rolled back{kept}")
        elif out.success:
            files = ", ".join(out.files_changed) or "no files"
            self.status.set(f"Verified in {out.attempts} attempt(s), {secs:.0f}s • {files}")
        else:
            kept = f" • kept: {', '.join(out.files_changed)}" if out.files_changed else ""
            self.status.set(f"Failed after {out.attempts} attempt(s), {secs:.0f}s; unfinished changes rolled back{kept}")


def main(argv: list[str] | None = None) -> int:
    try:
        root = tk.Tk()
        OgunApp(root)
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

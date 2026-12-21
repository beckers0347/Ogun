"""Ogun Chat desktop app (tkinter + ttk, zero third-party UI dependencies).

Standalone chat interface sharing only ``ogun.core`` and ``ogun.chat`` via ``ChatController``.
"""

from __future__ import annotations

import os
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox, ttk

from ogun.chat.events import ChatEvent, ChatStep
from ogun.chat.prompts import DEFAULT_STYLE, STYLE_DIRECTIVES

from .chat_controller import ChatController, ChatSendRequest, ChatState, chat_tier_badge

POLL_MS = 40
C = {
    "bg": "#0e1013", "panel": "#15181d", "field": "#1b1f26", "border": "#262b34",
    "fg": "#d7dce4", "muted": "#8a93a2", "accent": "#5b8cff", "accent_hi": "#79a2ff",
    "ok": "#3fb950", "fail": "#f2645a", "warn": "#d6a23a",
}
UI = ("Segoe UI", 10) if os.name == "nt" else ("Helvetica", 11)
MONO = ("Cascadia Mono", 10) if os.name == "nt" else ("Menlo", 11)


class OgunChatApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.ctl = ChatController()
        self.style_var = tk.StringVar(value=DEFAULT_STYLE)
        self.effort_var = tk.StringVar(value="auto")
        self.show_think = tk.BooleanVar(value=False)
        self.badge = tk.StringVar(value="Probing hardware…")
        self.status = tk.StringVar(value="Ready")
        self._sessions: list[dict] = []

        root.title("Ogun — ChatBot")
        root.geometry("1120x760")
        root.minsize(820, 520)
        self._apply_theme()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.ctl.load_models()
        self.ctl.load_sessions()
        root.after(POLL_MS, self._poll)

    def _apply_theme(self) -> None:
        self.root.configure(bg=C["bg"])
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=C["bg"], foreground=C["fg"], fieldbackground=C["field"],
                        bordercolor=C["border"], font=UI)
        style.configure("Panel.TFrame", background=C["panel"])
        style.configure("Head.TLabel", background=C["panel"], foreground=C["muted"], font=(UI[0], 9, "bold"))
        style.configure("Badge.TLabel", background=C["field"], foreground=C["accent_hi"], padding=(10, 4))
        style.configure("Accent.TButton", background=C["accent"], foreground="#ffffff")
        style.configure("Status.TLabel", background=C["panel"], foreground=C["muted"], padding=(10, 3))

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=(12, 10, 12, 6))
        top.pack(fill="x")
        ttk.Label(top, text="Style").pack(side="left", padx=(0, 6))
        ttk.Combobox(top, textvariable=self.style_var, values=list(STYLE_DIRECTIVES),
                     state="readonly", width=12).pack(side="left", padx=(0, 12))
        ttk.Label(top, text="Effort").pack(side="left", padx=(0, 6))
        ttk.Combobox(top, textvariable=self.effort_var, values=("auto", "quick", "standard", "deep"),
                     state="readonly", width=10).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(top, text="Show thinking", variable=self.show_think).pack(side="left", padx=(0, 12))
        ttk.Label(top, textvariable=self.badge, style="Badge.TLabel").pack(side="right")

        panes = ttk.PanedWindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=12)

        sidebar = ttk.Frame(panes, style="Panel.TFrame", padding=8)
        ttk.Label(sidebar, text="CONVERSATIONS", style="Head.TLabel").pack(anchor="w", pady=(0, 6))
        ttk.Button(sidebar, text="+ New Chat", style="Accent.TButton", command=self.new_chat).pack(fill="x", pady=(0, 8))
        self.session_list = tk.Listbox(
            sidebar, bg=C["field"], fg=C["fg"], selectbackground=C["accent"],
            relief="flat", highlightthickness=1, highlightbackground=C["border"], font=UI,
        )
        self.session_list.pack(fill="both", expand=True)
        self.session_list.bind("<<ListboxSelect>>", self._on_select_session)
        panes.add(sidebar, weight=1)

        main = ttk.Frame(panes, style="Panel.TFrame", padding=8)
        self.transcript = tk.Text(
            main, bg=C["panel"], fg=C["fg"], relief="flat", wrap="word", state="disabled",
            highlightthickness=1, highlightbackground=C["border"], padx=12, pady=10, font=UI,
        )
        self.transcript.tag_configure("user", foreground=C["accent_hi"], font=(UI[0], UI[1], "bold"), spacing1=10)
        self.transcript.tag_configure("assistant", foreground=C["fg"])
        self.transcript.tag_configure("think", foreground=C["muted"], font=MONO)
        self.transcript.tag_configure("meta", foreground=C["warn"], font=MONO)
        self.transcript.pack(fill="both", expand=True)

        input_bar = ttk.Frame(main, style="Panel.TFrame", padding=(0, 8, 0, 0))
        input_bar.pack(fill="x")
        self.prompt = tk.Text(
            input_bar, height=4, bg=C["field"], fg=C["fg"], insertbackground=C["fg"],
            relief="flat", wrap="word", highlightthickness=1, highlightbackground=C["border"],
            padx=8, pady=6, font=UI,
        )
        self.prompt.pack(fill="x")
        self.prompt.bind("<Return>", self._on_enter)
        self.prompt.bind("<Shift-Return>", lambda _e: None)

        btns = ttk.Frame(input_bar, style="Panel.TFrame", padding=(0, 6, 0, 0))
        btns.pack(fill="x")
        ttk.Button(btns, text="👍 Good", command=lambda: self._feedback(True)).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text="👎 Bad", command=lambda: self._feedback(False)).pack(side="left")
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.ctl.stop, state="disabled")
        self.stop_btn.pack(side="right", padx=(6, 0))
        self.send_btn = ttk.Button(btns, text="Send", style="Accent.TButton", command=self.send)
        self.send_btn.pack(side="right")
        panes.add(main, weight=4)

        ttk.Label(self.root, textvariable=self.status, style="Status.TLabel").pack(fill="x", side="bottom")
        self.prompt.focus_set()

    def _append(self, text: str, tag: str = "assistant") -> None:
        self.transcript.configure(state="normal")
        self.transcript.insert("end", text, tag)
        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    def _on_enter(self, _event) -> str:
        self.send()
        return "break"

    def send(self) -> None:
        text = self.prompt.get("1.0", "end").strip()
        if not text:
            return
        req = ChatSendRequest(
            message=text,
            model=None,
            style=self.style_var.get(),
            effort=self.effort_var.get(),
        )
        if self.ctl.send(req):
            self.prompt.delete("1.0", "end")
            self._append(f"\nYou:\n{text}\n\nOgun:\n", "user")
            self.send_btn.configure(state="disabled")
            self.stop_btn.configure(state="normal")
            self.status.set("Thinking…")

    def new_chat(self) -> None:
        self.ctl.new_chat(style=self.style_var.get())
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        self.status.set("Started a new chat")

    def _on_select_session(self, _event) -> None:
        sel = self.session_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx >= len(self._sessions):
            return
        turns = self.ctl.switch_session(self._sessions[idx]["session_id"])
        if turns is None:
            return
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        self.transcript.configure(state="disabled")
        for t in turns:
            if t["role"] == "user":
                self._append(f"\nYou:\n{t['content']}\n", "user")
            else:
                if t.get("thinking") and self.show_think.get():
                    self._append(f"\n[thinking] {t['thinking']}\n", "think")
                self._append(f"\nOgun:\n{t['content']}\n", "assistant")

    def _feedback(self, prefer_latest: bool) -> None:
        if self.ctl.record_feedback(prefer_latest=prefer_latest):
            self.status.set("Preference saved to local DPO dataset")
        else:
            self.status.set("No alternative reply to compare yet (try deep mode or regenerate)")

    def _poll(self) -> None:
        for msg in self.ctl.drain():
            if msg.kind == "models":
                self.badge.set(chat_tier_badge(msg.payload["profile"]))
            elif msg.kind == "sessions":
                self._sessions = msg.payload
                self.session_list.delete(0, "end")
                for s in self._sessions:
                    self.session_list.insert("end", s["title"])
            elif msg.kind == "event":
                ev: ChatEvent = msg.payload
                if ev.step is ChatStep.TOKEN:
                    self._append(ev.data.get("text", ""), "assistant")
                elif ev.step is ChatStep.THINKING and self.show_think.get():
                    self._append(ev.data.get("text", ""), "think")
                elif ev.step is ChatStep.ROUTING and ev.data.get("model"):
                    self.status.set(f"Auto-selected {ev.data['model']} ({ev.data.get('route', 'auto')})…")
                elif ev.step in (ChatStep.TOOL_CALL, ChatStep.REFINING, ChatStep.SUMMARIZING):
                    self.status.set(f"{ev.step.value}: {ev.message}")
            elif msg.kind == "done":
                self._append("\n", "assistant")
                self.send_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                model_note = f" • {self.ctl.last_model}" if self.ctl.last_model else ""
                self.status.set(f"Ready{model_note} (effort={msg.payload.effort_used})")
            elif msg.kind == "error":
                self._append(f"\n[Error] {msg.payload}\n", "meta")
                self.send_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                self.status.set("Error")
        if self.ctl.state is ChatState.IDLE:
            self.send_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
        self.root.after(POLL_MS, self._poll)

    def close(self) -> None:
        self.ctl.shutdown()
        self.root.destroy()


def main(argv: list[str] | None = None) -> int:
    try:
        root = tk.Tk()
        OgunChatApp(root).ctl.warm_up()
        root.mainloop()
        return 0
    except Exception:  # noqa: BLE001
        log = Path(__file__).resolve().parents[2] / "ogun_chat_ui_error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        try:
            messagebox.showerror("Ogun Chat failed to start", f"Details written to:\n{log}")
        except Exception:  # noqa: BLE001
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

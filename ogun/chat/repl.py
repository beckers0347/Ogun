"""Interactive REPL and one-shot runner for Ogun Chat.

Supports slash commands for sessions, styles, effort levels, user memory,
regeneration, Markdown export, and local DPO preference logging.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ogun.core.config import OgunConfig
from ogun.core.llm_client import LLMError, start_hint

from .engine import ChatConfig, ChatEngine
from .events import ChatEvent, ChatStep
from .memory import SessionStore
from .models import create_chat_client, create_critic_client
from .prompts import DEFAULT_STYLE, STYLE_DIRECTIVES

HELP_TEXT = """Ogun Chat commands:
  /new                     start a fresh conversation
  /sessions                list saved conversations
  /load <id>               resume a saved conversation
  /export [path.md]        export current conversation to Markdown
  /style <name>            switch style (balanced, concise, deep, creative, teacher)
  /effort <level>          set effort (auto, quick, standard, deep)
  /think                   toggle showing internal <think> traces
  /remember <fact>         save a persistent user memory across sessions
  /memory                  list saved user memories
  /forget <index>          remove a memory by 1-based index
  /retry                   regenerate the last reply
  /good | /bad             record a local DPO preference pair after /retry or deep mode
  /clear                   clear current session history
  /help                    show this help
  exit | quit              leave Ogun Chat"""


class ChatPrinter:
    def __init__(self, show_thinking: bool = False):
        self.show_thinking = show_thinking
        self._in_think = False
        self._printed_tokens = False

    def reset_turn(self) -> None:
        self._in_think = False
        self._printed_tokens = False

    def __call__(self, ev: ChatEvent) -> None:
        if ev.step is ChatStep.THINKING:
            if not self.show_thinking:
                return
            if not self._in_think:
                sys.stderr.write("\n[thinking] ")
                self._in_think = True
            sys.stderr.write(ev.data.get("text", ""))
            sys.stderr.flush()
            return
        if ev.step is ChatStep.TOKEN:
            if self._in_think:
                sys.stderr.write("\n")
                sys.stderr.flush()
                self._in_think = False
            sys.stdout.write(ev.data.get("text", ""))
            sys.stdout.flush()
            self._printed_tokens = True
            return
        if ev.step is ChatStep.DONE:
            if self._in_think:
                sys.stderr.write("\n")
                sys.stderr.flush()
                self._in_think = False
            if self._printed_tokens:
                sys.stdout.write("\n")
                sys.stdout.flush()
            return
        if ev.step in (ChatStep.TOOL_CALL, ChatStep.TOOL_RESULT, ChatStep.REFINING, ChatStep.SUMMARIZING):
            sys.stderr.write(f"[ogun-chat] {ev.step.value}: {ev.message}\n")
            sys.stderr.flush()


def handle_slash_command(line: str, engine: ChatEngine, printer: ChatPrinter) -> tuple[bool, str]:
    """Process a ``/command``. Returns ``(handled, output_message)``."""
    stripped = line.strip()
    if not stripped.startswith("/"):
        return False, ""
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        return True, HELP_TEXT
    if cmd == "/new":
        sess = engine.new_session()
        return True, f"Started new session {sess.session_id}."
    if cmd == "/clear":
        engine.session.turns.clear()
        engine.session.summary = ""
        engine.store.save(engine.session)
        return True, "Cleared conversation history."
    if cmd == "/sessions":
        rows = engine.store.list_sessions()
        if not rows:
            return True, "No saved sessions yet."
        lines = [f"  {r['session_id']}  ({r['turns']} turns, {r['style']})  {r['title']}" for r in rows]
        return True, "Saved sessions:\n" + "\n".join(lines)
    if cmd == "/load":
        if not arg:
            return True, "Usage: /load <session_id>"
        if engine.load_session(arg):
            return True, f"Loaded session {engine.session.session_id}: {engine.session.title}"
        return True, f"Session not found: {arg}"
    if cmd == "/export":
        target = Path(arg) if arg else Path(f"ogun_chat_{engine.session.session_id}.md")
        target.write_text(engine.session.to_markdown(), encoding="utf-8")
        return True, f"Exported conversation to {target.resolve()}"
    if cmd == "/style":
        if arg not in STYLE_DIRECTIVES:
            return True, f"Available styles: {', '.join(STYLE_DIRECTIVES)}"
        engine.session.style = arg
        engine.cfg.style = arg
        return True, f"Style set to '{arg}'."
    if cmd == "/effort":
        if arg not in ("auto", "quick", "standard", "deep"):
            return True, "Available effort levels: auto, quick, standard, deep"
        engine.cfg.effort = arg
        return True, f"Effort set to '{arg}'."
    if cmd == "/think":
        printer.show_thinking = not printer.show_thinking
        return True, f"Show thinking: {'on' if printer.show_thinking else 'off'}"
    if cmd == "/remember":
        if not arg:
            return True, "Usage: /remember <fact to remember>"
        items = engine.store.add_memory(arg)
        return True, f"Saved memory #{len(items)}: {arg}"
    if cmd == "/memory":
        items = engine.store.list_memories()
        if not items:
            return True, "No saved memories."
        return True, "Memories:\n" + "\n".join(f"  {i}. {m}" for i, m in enumerate(items, 1))
    if cmd == "/forget":
        try:
            idx = int(arg) - 1
        except ValueError:
            return True, "Usage: /forget <1-based index>"
        return True, "Memory removed." if engine.store.remove_memory(idx) else "Invalid memory index."
    if cmd == "/retry":
        printer.reset_turn()
        out = engine.regenerate()
        if not out.reply:
            return True, "Nothing to regenerate yet."
        return True, ""
    if cmd in ("/good", "/bad"):
        ok = engine.record_feedback(prefer_latest=(cmd == "/good"))
        if ok:
            return True, "Saved preference pair to local DPO dataset."
        return True, "No alternative reply available to compare (use /retry or deep mode first)."
    return False, ""


def run_chat_cli(
    prompt: str | None = None,
    *,
    config: OgunConfig | None = None,
    model: str | None = None,
    critic_model: str | None = None,
    style: str = DEFAULT_STYLE,
    effort: str = "auto",
    session_id: str | None = None,
    images: list[str] | None = None,
    show_thinking: bool = False,
    no_tools: bool = False,
    no_critique: bool = False,
    candidates: int = 1,
    storage_dir: str | Path | None = None,
) -> int:
    """Entry point used by ``ogun.cli --mode chat`` and ``python -m ogun.chat``."""
    client, prof = create_chat_client(config=config, model=model, fit_context=True)
    critic = create_critic_client(config=config, critic_model=critic_model, primary_model=client.model)
    store = SessionStore(storage_dir)
    session = store.load(session_id) if session_id else None
    printer = ChatPrinter(show_thinking=show_thinking)
    engine = ChatEngine(
        llm=client,
        config=ChatConfig(
            style=style,
            effort=effort,
            num_ctx=prof.num_ctx,
            deep_candidates=max(1, candidates),
            enable_critique=not no_critique,
            review_efforts=("standard",) if client.reasons() and not no_critique else (),
            enable_tools=not no_tools,
            stream=True,
        ),
        session=session,
        store=store,
        on_event=printer,
        critic_llm=critic,
    )
    print(
        f"[ogun-chat] tier {prof.tier} | model {client.model} | ctx {prof.num_ctx} "
        f"| style {engine.session.style} | effort {engine.cfg.effort}",
        file=sys.stderr,
    )
    if client.ctx_note:
        print(f"[ogun-chat] {client.ctx_note}", file=sys.stderr)

    try:
        if prompt:
            printer.reset_turn()
            try:
                out = engine.send(prompt, images=images)
            except LLMError as exc:
                print(f"[ogun-chat] {exc}{start_hint(exc)}", file=sys.stderr)
                return 2
            if not out.streamed and out.reply:
                print(out.reply)
            return 0

        print("Ogun Chat ready. Type a message, '/help' for commands, or 'exit'.", file=sys.stderr)
        while True:
            try:
                user_in = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print(file=sys.stderr)
                return 0
            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit"):
                return 0
            if user_in.startswith("/"):
                handled, msg = handle_slash_command(user_in, engine, printer)
                if handled:
                    if msg:
                        print(msg)
                    continue
            printer.reset_turn()
            try:
                out = engine.send(user_in, images=images)
            except LLMError as exc:
                print(f"[ogun-chat] {exc}{start_hint(exc)}", file=sys.stderr)
                continue
            if not out.streamed and out.reply:
                print(out.reply)
    finally:
        engine.shutdown()


def build_chat_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ogun-chat", description="Ogun Chat — frontier-grade local chatbot.")
    ap.add_argument("prompt", nargs="?", help="one-shot prompt; omit for interactive chat")
    ap.add_argument("--model", help="exact Ollama/OpenAI model tag")
    ap.add_argument("--critic-model", help="independent cross-model critic tag (or OGUN_CHAT_CRITIC_MODEL)")
    ap.add_argument("--style", choices=tuple(STYLE_DIRECTIVES), default=DEFAULT_STYLE)
    ap.add_argument("--effort", choices=("auto", "quick", "standard", "deep"), default="auto")
    ap.add_argument("--session", help="resume a saved session by ID")
    ap.add_argument("--image", dest="images", action="append", default=[], help="attach an image path")
    ap.add_argument("--show-thinking", action="store_true", help="display internal <think> reasoning")
    ap.add_argument("--no-tools", action="store_true", help="disable built-in chat tools")
    ap.add_argument("--no-critique", action="store_true", help="skip editorial Critique->Revise in deep mode")
    ap.add_argument("--candidates", type=int, default=1, help="Best-of-N candidates in deep mode")
    ap.add_argument("--train-dry-run", action="store_true", help="print the chat training plan and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_chat_parser().parse_args(argv)
    if args.train_dry_run:
        from .training.train_and_export import main as train_main

        return train_main(["--dry-run"])
    return run_chat_cli(
        prompt=args.prompt,
        model=args.model,
        critic_model=args.critic_model,
        style=args.style,
        effort=args.effort,
        session_id=args.session,
        images=args.images,
        show_thinking=args.show_thinking,
        no_tools=args.no_tools,
        no_critique=args.no_critique,
        candidates=args.candidates,
    )

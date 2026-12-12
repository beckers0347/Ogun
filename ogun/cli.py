"""Ogun command line.

    python -m ogun.cli "add a --verbose flag to main.py"      one-shot
    python -m ogun.cli --repo path/to/project                  interactive
    python -m ogun.cli --profile                               show hardware tier
    python -m ogun.cli --train-dry-run                         show the training plan
    python -m ogun.cli --gui                                   desktop app (same as python -m ogun.ui)
    python -m ogun.cli --scope milestones "build a ..."        force a staged multi-milestone build
    python -m ogun.cli --fetch-grammars                        download tree-sitter grammars (optional)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from ogun.core import hardware
from ogun.core.config import OLLAMA_SERVER_ENV, OgunConfig
from ogun.core.llm_client import LLMClient, LLMError
from ogun.core.workspace import Workspace

# Domain registry. A future ``ogun.chat`` package registers itself here as "chat"
# (and gets its own tab in ogun.ui). Nothing else needs to change.
MODES = ("coding",)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ogun", description="Local coding assistant on Qwen coder models.")
    ap.add_argument("task", nargs="?", help="task to run once; omit for interactive mode")
    ap.add_argument("--repo", default=".", help="project root to work in (default: current folder)")
    ap.add_argument("--model", help="exact model tag, overrides hardware tiering")
    ap.add_argument("--files", nargs="*", default=[], help="files to include as context")
    ap.add_argument("--test", dest="test_cmd", help='verification command, e.g. "python -m pytest -q"')
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--keep-failed", action="store_true", help="do not roll back when verification fails")
    ap.add_argument("--scope", choices=("auto", "single", "milestones"), default="auto",
                    help="auto: decide per task; single: one quick edit; milestones: build in stages")
    ap.add_argument("--candidates", type=int, help="Best-of-N candidates per attempt (default: by hardware tier)")
    ap.add_argument("--no-extensions", action="store_true", help="do not offer skills, plugins or MCP tools")
    ap.add_argument("--mode", choices=MODES, default="coding")
    ap.add_argument("--profile", action="store_true", help="print the hardware profile and exit")
    ap.add_argument("--train-dry-run", action="store_true", help="print the training plan and exit")
    ap.add_argument("--gui", action="store_true", help="open the desktop app")
    ap.add_argument("--fetch-grammars", action="store_true",
                    help="download tree-sitter grammars for C++/TS/JS/Rust/C#/Lua (needs tree-sitter-language-pack)")
    return ap


def _print_profile(cfg: OgunConfig) -> None:
    prof = hardware.probe()
    client = LLMClient(cfg, prof)
    try:
        installed = client.installed_models()
    except LLMError:
        installed = []
    info = asdict(prof) | {
        "selected_model": cfg.model_override or LLMClient.pick_model(prof.model_candidates, installed),
        "installed_models": installed,
        "ollama_server_env": OLLAMA_SERVER_ENV,
    }
    print(json.dumps(info, indent=2))


def print_event(ev) -> None:
    """CLI renderer for structured loop events: tokens to stdout, steps to stderr."""
    from ogun.coding.events import Step

    if ev.step is Step.TOKEN:
        sys.stdout.write(ev.data.get("text", ""))
        sys.stdout.flush()
        return
    if ev.step is Step.RESPONSE:
        print()
        return
    if ev.step is Step.MILESTONE_START:
        print(f"\n[ogun] ===== {ev.message} =====", file=sys.stderr)
        return
    mark = {True: "ok ", False: "ERR", None: "..."}[ev.ok]
    attempt = f"#{ev.attempt} " if ev.attempt else ""
    print(f"[ogun] {mark} {attempt}{ev.step.value}: {ev.message}", file=sys.stderr)
    if ev.ok is False and ev.step.value in ("lint", "test") and ev.data.get("output"):
        print(ev.data["output"][-2000:], file=sys.stderr)
    elif ev.ok is False and ev.step is Step.CRITIQUING and ev.data.get("report"):
        print(ev.data["report"], file=sys.stderr)


def _run_coding(args: argparse.Namespace, cfg: OgunConfig) -> int:
    from ogun.coding.extensions_bridge import OGUN_ROOT, ExtensionBridge
    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.reasoning.evaluator import default_n

    prof = hardware.probe()
    client = LLMClient(cfg, prof, model=args.model)
    ws = Workspace(args.repo)
    loop = CodingLoop(
        client, ws,
        LoopConfig(max_attempts=args.attempts, test_command=args.test_cmd,
                   rollback_on_failure=not args.keep_failed, num_ctx=prof.num_ctx,
                   candidates=args.candidates or default_n(prof), mode=args.scope),
        on_event=print_event,
        extensions=None if args.no_extensions else ExtensionBridge.from_root(OGUN_ROOT, ws),
    )
    print(f"[ogun] tier {prof.tier} | model {client.model} | ctx {prof.num_ctx} | threads {prof.num_thread} "
          f"| candidates {loop.cfg.candidates}", file=sys.stderr)

    def once(task: str) -> int:
        try:
            out = loop.run(task, args.files)
        except LLMError as exc:
            print(f"[ogun] {exc}\nStart Ollama with:  ollama serve", file=sys.stderr)
            return 2
        status = "verified" if out.success else "FAILED"
        print(f"\n[ogun] {status} after {out.attempts} attempt(s); files: {', '.join(out.files_changed) or 'none'}",
              file=sys.stderr)
        if not out.success:
            print(out.verify_output, file=sys.stderr)
        return 0 if out.success else 1

    try:
        if args.task:
            return once(args.task)
        print("Ogun interactive. Type a coding task, or 'exit'.", file=sys.stderr)
        while True:
            try:
                task = input("ogun> ").strip()
            except (EOFError, KeyboardInterrupt):
                return 0
            if task in ("exit", "quit"):
                return 0
            if task:
                once(task)
    finally:
        if loop.ext is not None:
            loop.ext.shutdown()  # stop any MCP servers a task started


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = OgunConfig.from_env()
    if args.model:
        cfg.model_override = args.model
    if args.gui:
        from ogun.ui.app import main as gui_main

        return gui_main()
    if args.profile:
        _print_profile(cfg)
        return 0
    if args.fetch_grammars:
        from ogun.coding.repo_map import fetch_grammars

        try:
            print("[ogun] grammars ready: " + ", ".join(fetch_grammars()), file=sys.stderr)
            return 0
        except Exception as exc:  # noqa: BLE001 - report network or install problems plainly
            print(f"[ogun] could not fetch grammars: {exc}", file=sys.stderr)
            return 1
    if args.train_dry_run:
        from ogun.coding.training.train_and_export import main as train_main

        return train_main(["--dry-run"])
    if args.mode == "coding":
        return _run_coding(args, cfg)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

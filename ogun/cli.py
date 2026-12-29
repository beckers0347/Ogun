"""Ogun command line.

    python -m ogun.cli "add a --verbose flag to main.py"      one-shot
    python -m ogun.cli --repo path/to/project                  interactive
    python -m ogun.cli --profile                               show hardware tier
    python -m ogun.cli --train-dry-run                         show the training plan
    python -m ogun.cli --gui                                   desktop app (same as python -m ogun.ui)
    python -m ogun.cli --scope milestones "build a ..."        force a staged multi-milestone build
    python -m ogun.cli --fetch-grammars                        download tree-sitter grammars (optional)
    python -m ogun.cli --list-mcp --list-plugins --list-skills inspect extensions (starts nothing)
    python -m ogun.cli --propose-upgrade                       review one reasoning upgrade, apply on y
    python -m ogun.cli --build-tool "describe the tool"        Ogun writes a tool for itself, installs on y
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from ogun.core import hardware
from ogun.core.config import OLLAMA_SERVER_ENV, OgunConfig
from ogun.core.llm_client import LLMClient, LLMError, start_hint
from ogun.core.workspace import Workspace

# Domain registry: coding and chat are independent siblings sharing only ogun.core.
MODES = ("coding", "chat")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ogun", description="Local coding assistant on Qwen coder models.")
    ap.add_argument("task", nargs="?", help="task to run once; omit for interactive mode")
    ap.add_argument("--repo", default=".", help="project root to work in (default: current folder)")
    ap.add_argument("--model", help="exact model tag, overrides hardware tiering")
    ap.add_argument("--files", nargs="*", default=[], help="files to include as context")
    ap.add_argument("--image", dest="images", action="append", default=[],
                    help="UI mockup or error screenshot path (analyzed via local vision model)")
    ap.add_argument("--test", dest="test_cmd", help='verification command, e.g. "python -m pytest -q"')
    ap.add_argument("--attempts", type=int, default=5)
    ap.add_argument("--keep-failed", action="store_true", help="do not roll back when verification fails")
    ap.add_argument("--scope", choices=("auto", "single", "milestones"), default="auto",
                    help="auto: decide per task; single: one quick edit; milestones: build in stages")
    ap.add_argument("--candidates", type=int, help="Best-of-N candidates per attempt (default: by hardware tier)")
    ap.add_argument("--no-extensions", action="store_true", help="do not offer skills, plugins or MCP tools")
    ap.add_argument("--mode", choices=MODES, default="coding")
    ap.add_argument("--style", default="balanced",
                    help="chat style for --mode chat (balanced, concise, deep, creative, teacher)")
    ap.add_argument("--effort", choices=("auto", "quick", "standard", "deep"), default="auto",
                    help="chat reasoning effort for --mode chat")
    ap.add_argument("--session", help="resume a saved chat session ID (--mode chat)")
    ap.add_argument("--show-thinking", action="store_true", help="display internal <think> traces (--mode chat)")
    ap.add_argument("--critic-model", help="independent cross-model critic tag (--mode chat)")
    ap.add_argument("--profile", action="store_true", help="print the hardware profile and exit")
    ap.add_argument("--train-dry-run", action="store_true", help="print the training plan and exit")
    ap.add_argument("--gui", action="store_true", help="open the desktop app")
    ap.add_argument("--list-mcp", action="store_true", help="list configured MCP servers and exit")
    ap.add_argument("--list-plugins", action="store_true", help="list discovered plugins and exit")
    ap.add_argument("--list-skills", action="store_true", help="list indexed skills and exit")
    ap.add_argument("--propose-upgrade", action="store_true",
                    help="propose one reasoning upgrade, show it, and apply it only if you answer y")
    ap.add_argument("--build-tool", metavar="DESCRIPTION",
                    help="have Ogun write a new tool for itself; installed only if you answer y")
    ap.add_argument("--ogun-root", help="Ogun install folder with skills/, plugins/, ogun.mcp.json and "
                                        "ogun/reasoning (default: this checkout)")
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


def _ogun_root(args: argparse.Namespace):
    from pathlib import Path

    from ogun.coding.extensions_bridge import OGUN_ROOT

    return Path(args.ogun_root).resolve() if args.ogun_root else OGUN_ROOT


def _list_extensions(args: argparse.Namespace, kinds: tuple[str, ...]) -> int:
    """Print MCP servers, plugins and/or skills. Reads config only: nothing starts."""
    from ogun.coding.extensions_bridge import ExtensionBridge

    root = _ogun_root(args)
    rows = ExtensionBridge.from_root(root, Workspace(root)).inventory(kinds)
    titles = {"mcp": "MCP servers", "plugin": "Plugins", "skill": "Skills"}
    files = {"mcp": "ogun.mcp.json", "plugin": "plugins/", "skill": "skills/"}
    for kind in kinds:
        mine = [r for r in rows if r.kind == kind]
        print(f"{titles[kind]} ({len(mine)}) from {root / files[kind]}")
        if not mine:
            print("  (none)")
        width = max((len(r.name) for r in mine), default=0)
        status_w = max((len(r.status) for r in mine), default=0)
        for r in mine:
            print(f"  {r.name:<{width}}  {r.status:<{status_w}}  {r.detail}")
    return 1 if any(r.status == "error" for r in rows) else 0


def _evolution_llm(cfg: OgunConfig, args: argparse.Namespace):
    """The model that drafts upgrade proposals (replaced in tests)."""
    return LLMClient(cfg, hardware.probe(), model=args.model)


def _ask_yes(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:  # no terminal: never treat silence as consent
        return False


def _propose_upgrade(args: argparse.Namespace, cfg: OgunConfig) -> int:
    from ogun.reasoning.self_evolve import SelfEvolutionEngine, UpgradeRejected, UpgradeStale

    root = _ogun_root(args)
    engine = SelfEvolutionEngine(root, llm=_evolution_llm(cfg, args))
    print(f"[ogun] reading failure logs and ogun/reasoning under {root} (nothing will change without your yes)",
          file=sys.stderr)
    try:
        proposal = engine.propose_upgrade()
    except LLMError as exc:
        print(f"[ogun] model unavailable ({exc}); proposing from failure logs only", file=sys.stderr)
        engine.llm = None
        proposal = engine.propose_upgrade()
    if not proposal.valid:
        print(f"No upgrade to propose: {'; '.join(proposal.problems) or 'no applicable change'}")
        return 0
    print(f"Upgrade {proposal.id}\nTarget:           {proposal.target}\nFiles:            {', '.join(proposal.files)}")
    print(f"Why:              {proposal.rationale}\nExpected benefit: {proposal.expected_benefit}\n")
    print(engine.preview_diff(proposal) or proposal.edit)
    if not _ask_yes("Apply this upgrade? It will be verified with pytest, ruff and the boundary check, "
                    "and rolled back if any fails. [y/N] "):
        try:
            engine.apply_upgrade(proposal, user_approved=False)
        except UpgradeRejected:
            pass  # records the refusal in the evolution log
        print("Rejected. Nothing was changed.")
        return 0
    print("[ogun] applying and verifying…", file=sys.stderr)
    try:
        result = engine.apply_upgrade(proposal, user_approved=True)
    except UpgradeStale as exc:
        print(f"Not applied: {exc}")
        return 1
    for check in result.checks:
        print(f"  {'ok  ' if check.ok else 'FAIL'}  {check.name}")
        if not check.ok and check.output:
            print("\n".join("        " + line for line in check.output.strip().splitlines()[-15:]))
    print(("Applied and verified: " if result.applied else
           "Rolled back, nothing kept: " if result.rolled_back else "Not applied: ") + result.message)
    return 0 if result.applied else 1


def _build_tool(args: argparse.Namespace, cfg: OgunConfig) -> int:
    from ogun.reasoning.self_evolve import UpgradeRejected, UpgradeStale
    from ogun.reasoning.toolsmith import ToolNeed, ToolSmith

    root = _ogun_root(args)
    need = ToolNeed.from_description(args.build_tool)
    smith = ToolSmith(root, llm=_evolution_llm(cfg, args))
    print(f"[ogun] writing tool '{need.name}' (nothing is installed or run without your yes)", file=sys.stderr)
    try:
        proposal = smith.propose_tool(need)
    except LLMError as exc:
        print(f"[ogun] writing a tool needs the model: {exc}", file=sys.stderr)
        return 2
    print(proposal.describe() + "\n")
    if not proposal.valid:
        print("Nothing to install.")
        return 1
    print(smith.preview_diff(proposal))
    if not _ask_yes("Install this tool? Ogun will run ruff, a load check and its tests, and remove it if any "
                    "fails. [y/N] "):
        try:
            smith.install_tool(proposal, user_approved=False)
        except UpgradeRejected:
            pass  # records the refusal in the toolsmith log
        print("Rejected. Nothing was installed.")
        return 0
    try:
        result = smith.install_tool(proposal, user_approved=True)
    except UpgradeStale as exc:
        print(str(exc))
        return 1
    for check in result.checks:
        print(f"  {'ok  ' if check.ok else 'FAIL'}  {check.name}")
        if not check.ok and check.output:
            print("\n".join("        " + line for line in check.output.strip().splitlines()[-15:]))
    print(("Installed: " if result.applied else "Removed again, nothing kept: " if result.rolled_back
           else "Not installed: ") + result.message)
    return 0 if result.applied else 1


def _run_coding(args: argparse.Namespace, cfg: OgunConfig) -> int:
    from ogun.coding.extensions_bridge import OGUN_ROOT, ExtensionBridge
    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.core.model_router import select_model_for_task
    from ogun.reasoning.evaluator import default_n

    hw_prof = hardware.probe()
    ws = Workspace(args.repo)
    workspace_hints: list[str] = []
    if (ws.root / "project.godot").exists():
        workspace_hints.append("godot")
    if any(ws.root.glob("*.uproject")):
        workspace_hints.append("unreal")
    if any(ws.root.glob("*.blend")):
        workspace_hints.append("blender")

    selected_model = args.model or cfg.architect_model
    route_note = ""
    if not selected_model and args.task:
        probe_client = LLMClient(cfg, hw_prof)
        list_fn = getattr(probe_client, "installed_models", None)
        try:
            installed = list_fn() if callable(list_fn) else []
        except LLMError:
            installed = []
        sel = select_model_for_task(
            args.task,
            installed,
            hw_prof,
            mode="coding",
            scope=args.scope,
            has_images=bool(getattr(args, "images", None)),
            workspace_hints=workspace_hints,
            override=cfg.model_override,
        )
        selected_model = sel.model
        if sel.vision_model and not cfg.vision_model:
            cfg.vision_model = sel.vision_model
        route_note = f" | route {sel.route} ({sel.reason})" + (f" | vision {sel.vision_model}" if sel.vision_model else "")

    client = LLMClient(cfg, hw_prof, model=selected_model)
    prof = client.fit_context()
    worker = LLMClient(cfg, prof, model=cfg.worker_model) if cfg.worker_model else None
    loop = CodingLoop(
        client, ws,
        LoopConfig(max_attempts=args.attempts, test_command=args.test_cmd, requirement_check=client.reasons(),
                   adversarial_check=client.reasons(), second_look=client.reasons(), repro_first=client.reasons(),
                   closing_message=True,
                   rollback_on_failure=not args.keep_failed, num_ctx=prof.num_ctx,
                   candidates=args.candidates or default_n(prof), mode=args.scope),
        on_event=print_event,
        extensions=None if args.no_extensions else ExtensionBridge.from_root(OGUN_ROOT, ws),
        worker_llm=worker,
    )
    print(f"[ogun] tier {prof.tier} | model {client.model}{route_note} | ctx {prof.num_ctx} | threads {prof.num_thread} "
          f"| candidates {loop.cfg.candidates}", file=sys.stderr)
    if client.ctx_note:
        print(f"[ogun] {client.ctx_note}", file=sys.stderr)

    def once(task: str) -> int:
        if getattr(args, "images", None):
            try:
                spec_text = client.describe_images(args.images, task)
                if spec_text:
                    task = f"{task}\n\n## Visual specification (extracted from image)\n{spec_text}"
            except (LLMError, OSError) as exc:
                print(f"[ogun] image analysis skipped: {exc}", file=sys.stderr)
        try:
            out = loop.run(task, args.files)
        except LLMError as exc:
            print(f"[ogun] {exc}{start_hint(exc)}", file=sys.stderr)
            return 2
        if out.attempts == 0 and not out.cancelled and out.final_response:  # answered without a coding run
            if not out.streamed:  # streamed answers were already printed token by token
                print(out.final_response)
            return 0 if out.success else 1
        for need in loop.report.tool_requests:
            print(f"[ogun] the model asked for a tool Ogun lacks: {need.name} ({need.purpose})\n"
                  f"       build it with:  python -m ogun.cli --build-tool \"{need.purpose}\"", file=sys.stderr)
        if out.summary:
            print(out.summary)
        for note in out.notes:
            print(f"[ogun] note: {note}", file=sys.stderr)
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


def _safe_streams() -> None:
    """Model text can hold any character (≤, ✓, →). Redirected to a file or pipe on Windows,
    stdout is cp1252 and one such character used to crash the whole run."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            if stream.isatty():
                reconfigure(errors="replace")
            else:
                reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _safe_streams()
    args = build_parser().parse_args(argv)
    cfg = OgunConfig.from_env()
    if args.model:
        cfg.model_override = args.model
    if args.gui:
        if args.mode == "chat":
            from ogun.ui.chat_app import main as chat_gui_main

            return chat_gui_main()
        from ogun.ui.app import main as gui_main

        return gui_main()
    if args.profile:
        _print_profile(cfg)
        return 0
    kinds = tuple(k for k, on in (("mcp", args.list_mcp), ("plugin", args.list_plugins),
                                  ("skill", args.list_skills)) if on)
    if kinds:
        return _list_extensions(args, kinds)
    if args.propose_upgrade:
        return _propose_upgrade(args, cfg)
    if args.build_tool:
        return _build_tool(args, cfg)
    if args.fetch_grammars:
        from ogun.coding.repo_map import fetch_grammars

        try:
            print("[ogun] grammars ready: " + ", ".join(fetch_grammars()), file=sys.stderr)
            return 0
        except Exception as exc:  # noqa: BLE001 - report network or install problems plainly
            print(f"[ogun] could not fetch grammars: {exc}", file=sys.stderr)
            return 1
    if args.train_dry_run:
        if args.mode == "chat":
            from ogun.chat.training.train_and_export import main as chat_train_main

            return chat_train_main(["--dry-run"])
        from ogun.coding.training.train_and_export import main as train_main

        return train_main(["--dry-run"])
    if args.mode == "coding":
        return _run_coding(args, cfg)
    if args.mode == "chat":
        from ogun.chat.repl import run_chat_cli

        return run_chat_cli(
            prompt=args.task,
            config=cfg,
            model=args.model,
            critic_model=args.critic_model,
            style=args.style,
            effort=args.effort,
            session_id=args.session,
            images=args.images,
            show_thinking=args.show_thinking,
            no_tools=args.no_extensions,
            candidates=args.candidates or 1,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

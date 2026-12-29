"""Run 5 tiered difficulty & ambiguity coding tasks through Ogun's live CodingLoop.

Tailored to Ogun's target role: hosting as a Claude Code / Antigravity / Codex replacement
for vibe-coding apps, software, tools, and AAA Unreal Engine 5 / Godot 4 game development.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

import coding_bench as cb  # noqa: E402


def _eval_pomodoro(repo: Path) -> tuple[int, int, str]:
    p = repo / "index.html"
    if not p.exists():
        return 0, 6, "index.html missing"
    html = p.read_text(encoding="utf-8", errors="replace")
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.S | re.I)
    js = "\n".join(scripts)
    node = shutil.which("node")
    js_ok = bool(scripts)
    if node and scripts:
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "pomo.js"
            sp.write_text(js, encoding="utf-8")
            r = subprocess.run([node, "--check", str(sp)], capture_output=True, text=True, timeout=15)
            js_ok = r.returncode == 0
    ids = re.findall(r"""getElementById\(\s*["']([\w-]+)["']\s*\)""", js)
    missing = [i for i in set(ids) if not re.search(rf"""\bid\s*=\s*["'`]?{re.escape(i)}\b""", html)]
    checks = [
        ("js_parses", js_ok),
        ("dom_ids_exist", len(missing) == 0),
        ("no_innerhtml_assign", not bool(re.search(r"\.innerHTML\s*[+]?=", js))),
        ("timer_controls_and_modes", bool(re.search(r"setInterval", js)) and bool(re.search(r"break|short|long", html + js, re.I)) and bool(re.search(r"reset", html + js, re.I))),
        ("localstorage_safe", "localStorage" in js and "try" in js),
        ("keyboard_shortcuts", bool(re.search(r"keydown|keyup", js))),
    ]
    passed = sum(1 for _, ok in checks if ok)
    return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)


def _eval_ue5_recoil(repo: Path) -> tuple[int, int, str]:
    h_p = repo / "Source/Combat/WeaponRecoilComponent.h"
    cpp_p = repo / "Source/Combat/WeaponRecoilComponent.cpp"
    if not (h_p.exists() and cpp_p.exists()):
        return 0, 8, "WeaponRecoilComponent .h/.cpp missing"
    h = h_p.read_text(encoding="utf-8", errors="replace")
    cpp = cpp_p.read_text(encoding="utf-8", errors="replace")
    includes = re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', h, re.M)
    checks = [
        ("pragma_once_and_generated_last", "#pragma once" in h and bool(includes) and includes[-1].endswith(".generated.h")),
        ("uclass_and_generated_body", "UCLASS(" in h and "GENERATED_BODY()" in h),
        ("replicated_using_and_doreplifetime", bool(re.search(r"ReplicatedUsing\s*=\s*OnRep_RecoilShotIndex", h)) and "DOREPLIFETIME" in cpp and "Net/UnrealNetwork.h" in cpp),
        ("blueprint_callable_api", all(fn in h for fn in ("FireShot", "ResetRecoil", "GetCurrentSpread")) and "BlueprintCallable" in h),
        ("super_tick_called", "Super::TickComponent" in cpp),
        ("spread_clamped", "FMath::Clamp" in cpp and bool(re.search(r"MinSpread", h + cpp)) and bool(re.search(r"MaxSpread", h + cpp))),
        ("smooth_recovery", bool(re.search(r"FInterpTo|VInterpTo|Spring|Damp|Interp|Lerp", cpp))),
        ("balanced_braces_no_todos", h.count("{") == h.count("}") and cpp.count("{") == cpp.count("}") and "TODO" not in (h + cpp)),
    ]
    passed = sum(1 for _, ok in checks if ok)
    return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)


def _eval_godot4_save_quest(repo: Path) -> tuple[int, int, str]:
    sm_p = repo / "scripts/save_manager.gd"
    qm_p = repo / "scripts/quest_manager.gd"
    if not (sm_p.exists() and qm_p.exists()):
        return 0, 8, "save_manager.gd or quest_manager.gd missing"
    sm = sm_p.read_text(encoding="utf-8", errors="replace")
    qm = qm_p.read_text(encoding="utf-8", errors="replace")
    both = sm + "\n" + qm
    checks = [
        ("godot4_signals_and_emit", "signal " in both and ".emit(" in both),
        ("no_godot3_syntax", not bool(re.search(r"(?:^|\n)\s*(?:export\s*\(|onready\s+var\b)|\byield\s*\(|\bemit_signal\s*\(", both))),
        ("atomic_temp_rename_save", bool(re.search(r"\.tmp|temp", sm, re.I)) and bool(re.search(r"rename_absolute|rename\(", sm))),
        ("corrupt_backup_or_fallback", bool(re.search(r"\.bak|backup|corrupt|JSON\.parse", sm, re.I))),
        ("schema_version_migration", bool(re.search(r"schema_version|version", sm, re.I)) and bool(re.search(r"migrat", sm, re.I))),
        ("quest_states_and_failed", all(w in qm.upper() for w in ("ACTIVE", "COMPLETED", "FAILED"))),
        ("prerequisites_and_branching", bool(re.search(r"prereq|require", qm, re.I)) and bool(re.search(r"branch|outcome|choice", qm, re.I))),
        ("typed_gdscript_and_balanced", "-> " in both and sm.count("(") == sm.count(")") and qm.count("(") == qm.count(")") and "TODO" not in both),
    ]
    passed = sum(1 for _, ok in checks if ok)
    return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)


def build_five_tasks() -> list[cb.CodingTask]:
    return [
        # Tier 1: Easy / Ultra-Vague Vibe-Coded Web Tool
        cb.CodingTask(
            suite="coding_5tasks",
            task_id="task1_easy_vague_pomodoro",
            prompt="make me a pomodoro timer page",
            files={},
            second_look=True,
            evaluator=_eval_pomodoro,
        ),
        # Tier 2: Moderate / Multi-File App Feature (Undo/Redo + JSON Export/Import)
        cb.CodingTask(
            suite="coding_5tasks",
            task_id="task2_mod_canvas_undoredo",
            prompt="add undo/redo history and json export/import to our canvas drawing tool in canvas.py without breaking existing callers; reject corrupt JSON without wiping the current canvas.",
            files={
                "shapes.py": '''"""2D shape dataclasses."""
from dataclasses import dataclass, asdict

@dataclass
class Shape:
    kind: str
    x: float
    y: float
    size: float
    color: str = "#ffffff"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Shape":
        return cls(kind=str(d["kind"]), x=float(d["x"]), y=float(d["y"]), size=float(d["size"]), color=str(d.get("color", "#ffffff")))
''',
                "canvas.py": '''"""Simple in-memory drawing canvas."""
from shapes import Shape

class Canvas:
    def __init__(self):
        self.shapes: list[Shape] = []

    def add_shape(self, shape: Shape) -> None:
        self.shapes.append(shape)

    def remove_last(self) -> Shape | None:
        return self.shapes.pop() if self.shapes else None

    def clear(self) -> None:
        self.shapes.clear()
''',
            },
            evaluator=lambda repo: cb._run_pytest_hidden(repo, '''
import json, pytest
from shapes import Shape
from canvas import Canvas

def test_undo_redo_and_branch_clear():
    c = Canvas()
    c.add_shape(Shape("circle", 1, 2, 10))
    c.add_shape(Shape("rect", 3, 4, 20))
    assert len(c.shapes) == 2
    assert c.undo()
    assert len(c.shapes) == 1 and c.shapes[0].kind == "circle"
    assert c.redo()
    assert len(c.shapes) == 2 and c.shapes[1].kind == "rect"
    # Undo then new mutation clears redo stack
    assert c.undo()
    c.add_shape(Shape("line", 0, 0, 5))
    assert not c.redo()
    assert [s.kind for s in c.shapes] == ["circle", "line"]

def test_empty_undo_redo_safe():
    c = Canvas()
    assert not c.undo()
    assert not c.redo()

def test_json_roundtrip_and_corrupt_rejection():
    c = Canvas()
    c.add_shape(Shape("circle", 5, 6, 12, "#ff0000"))
    raw = c.export_json()
    c2 = Canvas()
    c2.import_json(raw)
    assert len(c2.shapes) == 1 and c2.shapes[0].color == "#ff0000"
    with pytest.raises(ValueError):
        c2.import_json("{not valid json")
    assert len(c2.shapes) == 1
'''),
        ),
        # Tier 3: Hard / Ambiguous Production Server Worker Queue
        cb.CodingTask(
            suite="coding_5tasks",
            task_id="task3_hard_job_queue",
            prompt="our python job queue drops tasks if a worker crashes mid-job and loops forever on poison pills",
            files={
                "queue_store.py": '''"""In-memory job queue store."""
from dataclasses import dataclass, field
import time

@dataclass
class Job:
    job_id: str
    payload: dict
    attempts: int = 0
    status: str = "queued"  # queued | running | done | dead
    last_error: str = ""
    claimed_at: float | None = None

class JobQueue:
    def __init__(self, lease_seconds: float = 30.0, max_attempts: int = 3, clock=time.monotonic):
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.clock = clock
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    def enqueue(self, job_id: str, payload: dict) -> Job:
        job = Job(job_id=job_id, payload=dict(payload))
        self._jobs[job_id] = job
        self._order.append(job_id)
        return job

    def claim(self) -> Job | None:
        for jid in list(self._order):
            j = self._jobs[jid]
            if j.status == "queued":
                j.status = "running"
                j.attempts += 1
                j.claimed_at = self.clock()
                self._order.remove(jid)
                return j
        return None

    def ack(self, job_id: str) -> None:
        self._jobs[job_id].status = "done"

    def fail(self, job_id: str, error: str) -> None:
        j = self._jobs[job_id]
        j.last_error = error
        j.status = "queued"
        self._order.append(job_id)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)
''',
                "worker.py": '''"""Job worker runner."""
from queue_store import JobQueue

def run_once(queue: JobQueue, handler) -> bool:
    job = queue.claim()
    if job is None:
        return False
    try:
        handler(job.payload)
    except Exception as exc:
        queue.fail(job.job_id, str(exc))
        return True
    queue.ack(job.job_id)
    return True
''',
            },
            second_look=True,
            evaluator=lambda repo: cb._run_pytest_hidden(repo, '''
import threading
from queue_store import JobQueue
from worker import run_once

class FakeClock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t

def test_crashed_worker_lease_recovery():
    clk = FakeClock()
    q = JobQueue(lease_seconds=10.0, max_attempts=3, clock=clk)
    q.enqueue("j1", {"x": 1})
    j = q.claim()
    assert j is not None and j.attempts == 1
    # Still within lease: no duplicate claim
    clk.t = 5.0
    assert q.claim() is None
    # Lease expired (worker crashed without ack/fail): automatically reclaimed!
    clk.t = 11.0
    j2 = q.claim()
    assert j2 is not None and j2.job_id == "j1" and j2.attempts == 2
    q.ack("j1")
    assert q.get("j1").status == "done"

def test_poison_pill_moves_to_dead_letter():
    clk = FakeClock()
    q = JobQueue(lease_seconds=10.0, max_attempts=3, clock=clk)
    q.enqueue("bad", {"boom": True})
    def boom(_p): raise RuntimeError("bad data")
    for _ in range(5):
        run_once(q, boom)
    j = q.get("bad")
    assert j.status == "dead" and j.attempts == 3
    assert q.claim() is None

def test_concurrent_claim_no_duplicate():
    q = JobQueue(lease_seconds=60.0, max_attempts=3)
    for i in range(10):
        q.enqueue(f"j{i}", {"i": i})
    claimed = []
    lock = threading.Lock()
    def take():
        while True:
            j = q.claim()
            if j is None:
                break
            with lock:
                claimed.append(j.job_id)
    ts = [threading.Thread(target=take) for _ in range(6)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert len(claimed) == 10 and len(set(claimed)) == 10
'''),
        ),
        # Tier 4: Very Hard / High-Precision Unreal Engine 5 C++ Weapon Recoil Subsystem
        cb.CodingTask(
            suite="coding_5tasks",
            task_id="task4_vhard_ue5_recoil",
            prompt=(
                "Create Unreal Engine 5 C++ files Source/Combat/WeaponRecoilComponent.h and "
                "Source/Combat/WeaponRecoilComponent.cpp implementing a AAA weapon recoil & spread "
                "UActorComponent: deterministic pattern recoil curves (TArray<FVector2D> RecoilPattern), "
                "dynamic movement/firing bloom clamped to [MinSpread, MaxSpread] via FMath::Clamp, "
                "smooth spring/FInterpTo recovery in TickComponent calling Super::TickComponent, "
                "network-replicated int32 RecoilShotIndex using ReplicatedUsing=OnRep_RecoilShotIndex + "
                "UFUNCTION() void OnRep_RecoilShotIndex() + GetLifetimeReplicatedProps with DOREPLIFETIME and "
                "#include \"Net/UnrealNetwork.h\", BlueprintCallable FireShot, ResetRecoil, and GetCurrentSpread, "
                "and keep WeaponRecoilComponent.generated.h as the last #include."
            ),
            files={
                "Source/Combat/Combat.Build.cs": '''using UnrealBuildTool;
public class Combat : ModuleRules {
    public Combat(ReadOnlyTargetRules Target) : base(Target) {
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
    }
}
''',
            },
            evaluator=_eval_ue5_recoil,
        ),
        # Tier 5: Extreme / Ambiguous Godot 4 AAA RPG Crash-Safe Save & Branching Quest System
        cb.CodingTask(
            suite="coding_5tasks",
            task_id="task5_extreme_godot4_save_quest",
            prompt=(
                "Our Godot 4 Action RPG needs a crash-safe save manager in scripts/save_manager.gd and a "
                "branching quest tracker in scripts/quest_manager.gd. Saves must write atomically via a "
                "temp file + DirAccess.rename_absolute with .bak backup recovery on corrupt JSON and "
                "schema_version migration support. QuestManager must enforce quest prerequisites, support "
                "LOCKED/ACTIVE/COMPLETED/FAILED states, record branching choices/outcomes, emit Godot 4 "
                "typed signals via .emit(), and use strict Godot 4 typed GDScript (zero Godot 3 syntax)."
            ),
            files={
                "project.godot": 'config_version=5\n[application]\nconfig/name="MythicRPG"\n',
            },
            evaluator=_eval_godot4_save_quest,
        ),
    ]


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "coding_5tasks_v1.json"
    want = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    results = []
    for task in build_five_tasks():
        if want and task.task_id not in want:
            continue
        res = cb.run_one_task(task, num_ctx=16384, max_attempts=3)
        results.append(res)
        st = "PASS" if res["solved"] else "FAIL"
        print(
            f"{time.strftime('%H:%M:%S')} [{task.task_id:32s}] {st} {res['passed']}/{res['total']} "
            f"({res['secs']}s, att={res['attempts']}, loop_ok={res['loop_ok']})",
            flush=True,
        )
        if not res["solved"]:
            print(f"    detail: {res['eval_detail'][-260:]}", flush=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)


if __name__ == "__main__":
    main()

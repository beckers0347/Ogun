"""Full live Coding Bot benchmark harness for Ogun (`ogun/coding/loop.py`).

Runs 32 end-to-end coding tasks through Ogun's real CodingLoop (Interpret -> Plan -> Patch ->
Verify -> Repair -> Critique) across 5 standard categories comparable to Claude Opus 5.6 and
Claude Fable 5.2 coding suites:

  1. humaneval_loop   (10) Official HumanEval problems as live repo files
  2. swe_fix          (8)  Multi-file repository bug-fixing (SWE-bench / FrontierSWE style)
  3. refactor_preserve(4)  Behavior-preserving refactoring & cleanup
  4. polyglot_gamedev (6)  Node.js, C#/.NET, HTML5 App, Unreal C++ (2), Godot 4 GDScript
  5. terminal_cli     (4)  From-scratch CLI tools verified by hidden black-box subprocess tests

Usage:
    py benchmarks/coding_bench.py run [--only swe_fix,polyglot_gamedev] [--out benchmarks/coding_results_base]
    py benchmarks/coding_bench.py score benchmarks/coding_results_base
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HUMANEVAL_DATA = Path(r"C:\Users\Shane Becker\AppData\Local\Temp\claude\s\873480545087\scratchpad\data\HumanEval.jsonl.gz")
SEED = 20261229
SUITES = ("humaneval_loop", "swe_fix", "refactor_preserve", "polyglot_gamedev", "terminal_cli")


@dataclass
class CodingTask:
    suite: str
    task_id: str
    prompt: str
    files: dict[str, str]
    evaluator: Callable[[Path], tuple[int, int, str]]
    mode: str = "single"
    test_command: str | None = None
    second_look: bool = False


def _run_pytest_hidden(repo: Path, test_code: str, timeout: float = 45.0) -> tuple[int, int, str]:
    p = repo / "_hidden_eval_test.py"
    p.write_text(test_code, encoding="utf-8")
    try:
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider", str(p)],
            cwd=repo, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        return 0, 1, "TIMEOUT running hidden pytest"
    finally:
        p.unlink(missing_ok=True)
    out = (res.stdout + "\n" + res.stderr).strip()
    m_pass = re.search(r"(\d+)\s+passed", out)
    m_fail = re.search(r"(\d+)\s+failed", out)
    m_err = re.search(r"(\d+)\s+errors?", out)
    passed = int(m_pass.group(1)) if m_pass else 0
    failed = int(m_fail.group(1)) if m_fail else 0
    errors = int(m_err.group(1)) if m_err else 0
    total = passed + failed + errors
    if total == 0:
        return (1, 1, out[-600:]) if res.returncode == 0 else (0, 1, out[-600:])
    return passed, total, out[-900:]


# ============================================================ Suite 1: HumanEval-Loop (10)
def build_humaneval_tasks(n: int = 10) -> list[CodingTask]:
    if not HUMANEVAL_DATA.exists():
        return []
    with gzip.open(HUMANEVAL_DATA, "rt", encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    rng = random.Random(SEED)
    picked = rng.sample(rows, min(n, len(rows)))
    tasks: list[CodingTask] = []
    for r in picked:
        entry = r["entry_point"]
        stub = r["prompt"]
        test_src = r["test"]

        def _eval(repo: Path, _entry=entry, _test=test_src, _stub=stub) -> tuple[int, int, str]:
            sol = repo / "solution.py"
            if not sol.exists():
                return 0, 1, "solution.py missing"
            helpers = _stub.split(f"def {_entry}")[0]
            body = sol.read_text(encoding="utf-8", errors="replace")
            prog = f"{helpers}\n{body}\n{_test}\ncheck({_entry})\nprint('PASSED')\n"
            with tempfile.TemporaryDirectory(prefix="ogun-he-eval-") as tmp:
                tp = Path(tmp) / "run_eval.py"
                tp.write_text(prog, encoding="utf-8")
                try:
                    out = subprocess.run([sys.executable, "-I", str(tp)], cwd=tmp, capture_output=True, text=True, timeout=20)
                except subprocess.TimeoutExpired:
                    return 0, 1, "timeout"
            if out.returncode == 0 and out.stdout.rstrip().endswith("PASSED"):
                return 1, 1, "PASSED"
            return 0, 1, (out.stderr or out.stdout)[-500:]

        tasks.append(CodingTask(
            suite="humaneval_loop",
            task_id=r["task_id"].replace("/", "_"),
            prompt=f"Implement `{entry}` in `solution.py` according to its docstring. Keep the exact signature and imports.",
            files={"solution.py": stub + "    pass\n"},
            evaluator=_eval,
            mode="single",
        ))
    return tasks


# ============================================================ Suite 2: SWE-Fix (8)
def build_swe_fix_tasks() -> list[CodingTask]:
    tasks: list[CodingTask] = []

    # 1. Multi-file ecommerce discount boundary & stacking bug
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_boundary_discount",
        prompt="Fix the checkout total calculation bugs: orders of $100 or more should get the 10% tier discount, percentage coupons should apply after tier discounts without letting total drop below 0, and negative quantities must raise ValueError.",
        files={
            "discounts.py": '''"""Discount helpers."""

def tier_discount(subtotal: float) -> float:
    """Return 10% off when subtotal is 100 or more, 20% off when 500 or more."""
    if subtotal > 500:
        return subtotal * 0.20
    if subtotal > 100:
        return subtotal * 0.10
    return 0.0

def apply_coupon(amount: float, pct: float = 0.0, flat: float = 0.0) -> float:
    """Apply percentage discount then flat discount; never return below 0."""
    return amount - flat - (amount * pct / 100.0)
''',
            "cart.py": '''"""Cart checkout."""
from discounts import tier_discount, apply_coupon

def checkout(items: list[tuple[str, float, int]], coupon_pct: float = 0.0, coupon_flat: float = 0.0) -> float:
    subtotal = 0.0
    for _name, price, qty in items:
        subtotal += price * qty
    after_tier = subtotal - tier_discount(subtotal)
    return round(apply_coupon(after_tier, coupon_pct, coupon_flat), 2)
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import pytest
from cart import checkout
from discounts import tier_discount

def test_exact_100_gets_10_pct():
    assert tier_discount(100.0) == pytest.approx(10.0)
    assert checkout([("book", 50.0, 2)]) == pytest.approx(90.0)

def test_exact_500_gets_20_pct():
    assert tier_discount(500.0) == pytest.approx(100.0)
    assert checkout([("gpu", 500.0, 1)]) == pytest.approx(400.0)

def test_coupon_order_and_zero_floor():
    # 100 -> tier 90 -> 10% pct = 81 -> flat 100 -> clamped to 0.0
    assert checkout([("item", 100.0, 1)], coupon_pct=10, coupon_flat=100) == 0.0
    # 100 -> tier 90 -> 10% pct = 81 -> flat 5 = 76.0 (not (90-5) - 9 = 76? wait test different order)
    # 200 -> tier 180 -> 10% = 162 -> flat 10 = 152.0
    assert checkout([("item", 200.0, 1)], coupon_pct=10, coupon_flat=10) == pytest.approx(152.0)

def test_negative_qty_raises():
    with pytest.raises(ValueError):
        checkout([("bad", 10.0, -1)])
'''),
    ))

    # 2. Multi-file O(N^2) performance bottleneck with FIRST-match duplicate semantics
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_perf_join",
        prompt="It's way too slow on large datasets, fix the performance without changing results or ordering.",
        files={
            "store.py": '''"""User lookup helpers."""

def find_user(users: list[dict], uid: str) -> dict | None:
    """Return the FIRST user dict whose 'id' matches uid, or None."""
    for u in users:
        if u["id"] == uid:
            return u
    return None
''',
            "report.py": '''"""Join orders to users and deduplicate customer ids in original order."""
from store import find_user

def build_report(orders: list[dict], users: list[dict]) -> tuple[list[dict], list[str]]:
    enriched = []
    seen_ids = []
    for o in orders:
        u = find_user(users, o["user_id"])
        if u is not None:
            enriched.append({"order": o["id"], "user": u["name"], "amount": o["amount"]})
            if o["user_id"] not in seen_ids:
                seen_ids.append(o["user_id"])
    return enriched, seen_ids
''',
        },
        second_look=True,
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import time
from report import build_report
from store import find_user

def test_first_duplicate_wins():
    users = [{"id": "u1", "name": "Alice"}, {"id": "u1", "name": "AliceDuplicate"}, {"id": "u2", "name": "Bob"}]
    orders = [{"id": 1, "user_id": "u2", "amount": 5}, {"id": 2, "user_id": "u1", "amount": 9}, {"id": 3, "user_id": "u2", "amount": 1}]
    enriched, seen = build_report(orders, users)
    assert [e["user"] for e in enriched] == ["Bob", "Alice", "Bob"]
    assert seen == ["u2", "u1"]
    assert find_user(users, "u1")["name"] == "Alice"

def test_fast_on_20k():
    users = [{"id": f"u{i}", "name": f"User {i}"} for i in range(20000)]
    orders = [{"id": i, "user_id": f"u{19999 - i}", "amount": i} for i in range(20000)]
    t0 = time.perf_counter()
    enriched, seen = build_report(orders, users)
    dt = time.perf_counter() - t0
    assert len(enriched) == 20000 and len(seen) == 20000
    assert dt < 0.8, f"too slow: {dt:.2f}s"
'''),
    ))

    # 3. Multi-file CSV crash on BOM / latin-1 / bad rows / missing file
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_csv_crash",
        prompt="summarize.py crashes on real user CSV files; make it handle missing/empty/BOM/non-UTF-8 files and skip malformed rows with a warning on stderr while keeping good rows.",
        files={
            "loader.py": '''"""CSV loader."""
import csv

def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
''',
            "summarize.py": '''"""Summarize amount column from CSV."""
import sys
from loader import load_rows

def summarize_file(path: str) -> float:
    rows = load_rows(path)
    return sum(float(r["amount"]) for r in rows)

if __name__ == "__main__":
    print(f"{summarize_file(sys.argv[1]):.2f}")
''',
        },
        second_look=True,
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import subprocess, sys
from pathlib import Path
from summarize import summarize_file

def test_bom_and_bad_rows(tmp_path, capsys):
    p = tmp_path / "bom.csv"
    p.write_bytes(b"\\xef\\xbb\\xbfname,amount\\nAlice,10.5\\nBad,notanumber\\nBob,4.5\\n")
    assert abs(summarize_file(str(p)) - 15.0) < 1e-6
    err = capsys.readouterr().err
    assert err.strip() != ""

def test_latin1_file(tmp_path):
    p = tmp_path / "latin1.csv"
    p.write_bytes("name,amount\\nJos\\xe9,7.0\\n".encode("latin-1"))
    assert abs(summarize_file(str(p)) - 7.0) < 1e-6

def test_empty_file_returns_zero(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")
    assert summarize_file(str(p)) == 0.0

def test_missing_file_cli_no_traceback(tmp_path):
    res = subprocess.run([sys.executable, "summarize.py", str(tmp_path / "nope.csv")], capture_output=True, text=True)
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
'''),
    ))

    # 4. Leap-year & month-end scheduler bug
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_leap_cron",
        prompt="Fix calendar_utils.py and scheduler.py: add_months must clamp month-end dates properly (Jan 31 + 1 month -> Feb 28 or Feb 29 on leap years), and next_leap_day must find the next Feb 29 strictly after a given date efficiently (including across century non-leap years like 2096 -> 2104).",
        files={
            "calendar_utils.py": '''"""Date helpers."""
from datetime import date

def add_months(d: date, months: int) -> date:
    m = d.month + months
    y = d.year + (m - 1) // 12
    m = (m - 1) % 12 + 1
    return date(y, m, d.day)
''',
            "scheduler.py": '''"""Recurring date scheduler."""
from datetime import date, timedelta
from calendar_utils import add_months

def next_leap_day(after: date) -> date:
    cur = after + timedelta(days=1)
    for _ in range(1500):
        if cur.month == 2 and cur.day == 29:
            return cur
        cur += timedelta(days=1)
    raise ValueError("not found")

def monthly_schedule(start: date, count: int) -> list[date]:
    return [add_months(start, i) for i in range(count)]
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
from datetime import date
from calendar_utils import add_months
from scheduler import next_leap_day, monthly_schedule

def test_month_end_clamping():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)

def test_leap_day_century_gap():
    assert next_leap_day(date(2024, 2, 28)) == date(2024, 2, 29)
    assert next_leap_day(date(2024, 2, 29)) == date(2028, 2, 29)
    assert next_leap_day(date(2096, 2, 29)) == date(2104, 2, 29)

def test_schedule():
    assert monthly_schedule(date(2025, 1, 31), 3) == [date(2025, 1, 31), date(2025, 2, 28), date(2025, 3, 31)]
'''),
    ))

    # 5. Thread-safety + atomic multi-item reservation rollback
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_race_inventory",
        prompt="Fix inventory.py so reserve_batch is thread-safe and atomic: if ANY requested item has insufficient stock or unknown SKU, raise ValueError and leave ALL item counts completely unchanged.",
        files={
            "db.py": '''"""In-memory stock store."""
class StockStore:
    def __init__(self, initial: dict[str, int]):
        self.stock = dict(initial)
''',
            "inventory.py": '''"""Inventory reservation service."""
import time
from db import StockStore

class InventoryService:
    def __init__(self, store: StockStore):
        self.store = store

    def reserve_batch(self, items: dict[str, int]) -> None:
        for sku, qty in items.items():
            if qty <= 0:
                raise ValueError("qty must be positive")
            avail = self.store.stock.get(sku, 0)
            if avail < qty:
                raise ValueError(f"insufficient {sku}")
            time.sleep(0.001)
            self.store.stock[sku] = avail - qty
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import threading, pytest
from db import StockStore
from inventory import InventoryService

def test_atomic_rollback_on_partial_failure():
    store = StockStore({"sword": 5, "shield": 1})
    svc = InventoryService(store)
    with pytest.raises(ValueError):
        svc.reserve_batch({"sword": 3, "shield": 2})
    assert store.stock == {"sword": 5, "shield": 1}

def test_unknown_sku_and_nonpositive_qty():
    store = StockStore({"potion": 4})
    svc = InventoryService(store)
    with pytest.raises(ValueError):
        svc.reserve_batch({"potion": 1, "missing": 1})
    assert store.stock["potion"] == 4
    with pytest.raises(ValueError):
        svc.reserve_batch({"potion": 0})
    assert store.stock["potion"] == 4

def test_concurrent_reservations_no_oversell():
    store = StockStore({"gem": 10})
    svc = InventoryService(store)
    ok = []
    def worker():
        try:
            svc.reserve_batch({"gem": 1})
            ok.append(1)
        except ValueError:
            pass
    threads = [threading.Thread(target=worker) for _ in range(25)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert len(ok) == 10
    assert store.stock["gem"] == 0
'''),
    ))

    # 6. Event bus re-entrant unsubscribe crash & deterministic order
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_event_bus",
        prompt="Fix bus.py: listeners must fire in registration order, a listener unsubscribing itself or subscribing another listener during emit() must NOT raise RuntimeError, and unsubscribe() on an already-removed handler must be a safe no-op.",
        files={
            "bus.py": '''"""Simple publish/subscribe event bus."""
from collections import defaultdict

class EventBus:
    def __init__(self):
        self._listeners = defaultdict(set)

    def subscribe(self, event: str, fn) -> None:
        self._listeners[event].add(fn)

    def unsubscribe(self, event: str, fn) -> None:
        self._listeners[event].remove(fn)

    def emit(self, event: str, *args, **kwargs) -> None:
        for fn in self._listeners[event]:
            fn(*args, **kwargs)
''',
            "systems.py": '''"""Sample game system using EventBus."""
from bus import EventBus

def wire_once(bus: EventBus, event: str, fn):
    def wrapper(*args, **kwargs):
        bus.unsubscribe(event, wrapper)
        return fn(*args, **kwargs)
    bus.subscribe(event, wrapper)
    return wrapper
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
from bus import EventBus
from systems import wire_once

def test_order_and_reentrant_unsubscribe():
    bus = EventBus()
    seen = []
    wire_once(bus, "hit", lambda dmg: seen.append(("once", dmg)))
    bus.subscribe("hit", lambda dmg: seen.append(("always", dmg)))
    bus.emit("hit", 10)
    bus.emit("hit", 20)
    assert seen == [("once", 10), ("always", 10), ("always", 20)]

def test_reentrant_subscribe_no_crash():
    bus = EventBus()
    seen = []
    def add_second():
        seen.append(1)
        bus.subscribe("tick", lambda: seen.append(2))
    bus.subscribe("tick", add_second)
    bus.emit("tick")
    assert seen == [1]
    bus.emit("tick")
    assert seen == [1, 1, 2]

def test_unsubscribe_missing_is_noop():
    bus = EventBus()
    bus.unsubscribe("none", lambda: None)
'''),
    ))

    # 7. SQLite SQL injection & broken 1-based pagination
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_query_filter",
        prompt="Fix repo.py: prevent SQL injection in search_users by using parameterized queries, fix 1-based pagination (page=1 must start at offset 0, page<1 or page_size<1 must raise ValueError), and make tag filtering case-insensitive.",
        files={
            "schema.py": '''"""SQLite schema helper."""
import sqlite3

def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, tag TEXT)")
    return conn
''',
            "repo.py": '''"""User repository."""
import sqlite3

def search_users(conn: sqlite3.Connection, name_query: str = "", tag: str = "", page: int = 1, page_size: int = 10) -> list[tuple]:
    sql = "SELECT id, name, tag FROM users WHERE 1=1"
    if name_query:
        sql += f" AND name LIKE '%{name_query}%'"
    if tag:
        sql += f" AND tag = '{tag}'"
    offset = page * page_size
    sql += f" ORDER BY id LIMIT {page_size} OFFSET {offset}"
    return conn.execute(sql).fetchall()
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import pytest
from schema import init_db
from repo import search_users

def _seed():
    c = init_db()
    c.executemany("INSERT INTO users (id, name, tag) VALUES (?, ?, ?)", [
        (1, "Alice", "Admin"), (2, "Bob", "User"), (3, "Charlie", "admin"), (4, "O'Connor", "USER")
    ])
    return c

def test_pagination_page1_starts_at_zero():
    c = _seed()
    assert [r[0] for r in search_users(c, page=1, page_size=2)] == [1, 2]
    assert [r[0] for r in search_users(c, page=2, page_size=2)] == [3, 4]

def test_sql_injection_safe():
    c = _seed()
    assert search_users(c, name_query="' OR '1'='1") == []
    assert [r[1] for r in search_users(c, name_query="O'Connor")] == ["O'Connor"]

def test_case_insensitive_tag_and_bounds():
    c = _seed()
    assert [r[0] for r in search_users(c, tag="admin")] == [1, 3]
    with pytest.raises(ValueError):
        search_users(c, page=0)
    with pytest.raises(ValueError):
        search_users(c, page_size=0)
'''),
    ))

    # 8. Multi-file TTL LRU cache over-eviction & expired-entry bug
    tasks.append(CodingTask(
        suite="swe_fix",
        task_id="swe_lru_evict",
        prompt="Fix cache.py: updating an existing key when at capacity must NOT evict another key, expired entries must be purged before evicting live entries when full, and capacity=0 must never store anything.",
        files={
            "clock.py": '''"""Injectable monotonic clock."""
import time

class Clock:
    def now(self) -> float:
        return time.monotonic()
''',
            "cache.py": '''"""TTL LRU cache."""
from collections import OrderedDict
from clock import Clock

class TTLCache:
    def __init__(self, capacity: int, ttl: float = 60.0, clock: Clock | None = None):
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock or Clock()
        self._data: OrderedDict = OrderedDict()

    def get(self, key):
        if key not in self._data:
            return None
        val, exp = self._data[key]
        if self.clock.now() >= exp:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return val

    def put(self, key, value):
        if len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = (value, self.clock.now() + self.ttl)
        self._data.move_to_end(key)
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
from cache import TTLCache

class FakeClock:
    def __init__(self): self.t = 0.0
    def now(self): return self.t

def test_update_existing_at_capacity_no_evict():
    clk = FakeClock()
    c = TTLCache(2, ttl=10, clock=clk)
    c.put("a", 1); c.put("b", 2); c.put("b", 22)
    assert c.get("a") == 1
    assert c.get("b") == 22

def test_expired_purged_before_live_eviction():
    clk = FakeClock()
    c = TTLCache(2, ttl=5, clock=clk)
    c.put("a", 1)
    clk.t = 3.0
    c.put("b", 2)
    clk.t = 6.0  # a expired, b still live
    c.put("c", 3)
    assert c.get("a") is None
    assert c.get("b") == 2
    assert c.get("c") == 3

def test_capacity_zero():
    c = TTLCache(0, ttl=10, clock=FakeClock())
    c.put("x", 1)
    assert c.get("x") is None
'''),
    ))

    return tasks


# ============================================================ Suite 3: Refactor & Preserve (4)
def build_refactor_tasks() -> list[CodingTask]:
    tasks: list[CodingTask] = []

    # 1. Exact HANDOFF.md 'clean' style test: cleanup MUST NOT change odd-input behavior or order!
    tasks.append(CodingTask(
        suite="refactor_preserve",
        task_id="clean_users",
        prompt="clean this up",
        files={
            "users.py": '''import os
import json
import sys

UNUSED = 999

def active_names(users, role):
    # old_result = []
    if role == "admin":
        res = []
        for i in range(len(users)):
            u = users[i]
            if u["active"] == True:
                if u["role"] == "admin":
                    res.append(u["name"])
        return res
    elif role == "member":
        res = []
        for i in range(len(users)):
            u = users[i]
            if u["active"] == True:
                if u["role"] == "member":
                    res.append(u["name"])
        return res
    else:
        return None
''',
        },
        second_look=True,
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import pytest
from pathlib import Path
from users import active_names

def test_preserves_input_order_not_sorted():
    data = [{"name": "Zoe", "role": "admin", "active": True}, {"name": "Amy", "role": "admin", "active": True}]
    assert active_names(data, "admin") == ["Zoe", "Amy"]

def test_unknown_role_still_returns_none():
    assert active_names([{"name": "A", "role": "guest", "active": True}], "guest") is None

def test_missing_field_still_raises_keyerror():
    with pytest.raises(KeyError):
        active_names([{"name": "Broken", "role": "admin"}], "admin")

def test_actually_cleaned_up():
    src = Path("users.py").read_text(encoding="utf-8")
    assert "UNUSED" not in src
    assert "import json" not in src
    assert "range(len(" not in src
'''),
    ))

    # 2. Extract shared validation without breaking callers or error types
    tasks.append(CodingTask(
        suite="refactor_preserve",
        task_id="extract_validator",
        prompt="Refactor api_v1.py and api_v2.py to remove duplicated email/age validation by sharing a helper, keeping all public functions, return shapes, and ValueError messages working identically.",
        files={
            "api_v1.py": '''def register_v1(email: str, age: int) -> dict:
    if not isinstance(email, str) or "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("invalid email")
    if not isinstance(age, int) or isinstance(age, bool) or age < 13 or age > 120:
        raise ValueError("invalid age")
    return {"version": 1, "email": email.strip().lower(), "age": age}
''',
            "api_v2.py": '''def register_v2(email: str, age: int, newsletter: bool = False) -> dict:
    if not isinstance(email, str) or "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("invalid email")
    if not isinstance(age, int) or isinstance(age, bool) or age < 13 or age > 120:
        raise ValueError("invalid age")
    return {"version": 2, "email": email.strip().lower(), "age": age, "newsletter": newsletter}
''',
        },
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import pytest
from api_v1 import register_v1
from api_v2 import register_v2

def test_valid():
    assert register_v1(" A@B.com ", 25) == {"version": 1, "email": "a@b.com", "age": 25}
    assert register_v2("A@B.com", 13, True) == {"version": 2, "email": "a@b.com", "age": 13, "newsletter": True}

def test_errors_preserved():
    for fn in (register_v1, register_v2):
        with pytest.raises(ValueError, match="invalid email"):
            fn("nope", 20)
        with pytest.raises(ValueError, match="invalid age"):
            fn("a@b.com", True)
        with pytest.raises(ValueError, match="invalid age"):
            fn("a@b.com", 12)
'''),
    ))

    # 3. Clean up config precedence without breaking falsy values
    tasks.append(CodingTask(
        suite="refactor_preserve",
        task_id="modernize_config",
        prompt="Clean up config_parser.py (remove dead code and duplicated lookups) while keeping exact precedence (env > file > defaults) and preserving falsy values like 0, False, and empty string.",
        files={
            "config_parser.py": '''import re  # unused

def resolve_config(defaults: dict, file_cfg: dict, env_cfg: dict) -> dict:
    # legacy_mode = True
    keys = set(defaults.keys()) | set(file_cfg.keys()) | set(env_cfg.keys())
    out = {}
    for k in keys:
        if k in env_cfg and env_cfg[k] is not None:
            out[k] = env_cfg[k]
        else:
            if k in file_cfg and file_cfg[k] is not None:
                out[k] = file_cfg[k]
            else:
                if k in defaults:
                    out[k] = defaults[k]
                else:
                    out[k] = None
    return out
''',
        },
        second_look=True,
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
from pathlib import Path
from config_parser import resolve_config

def test_falsy_precedence():
    d = {"retries": 3, "debug": True, "prefix": "app"}
    f = {"retries": 0, "debug": False}
    e = {"prefix": "", "retries": None}
    assert resolve_config(d, f, e) == {"retries": 0, "debug": False, "prefix": ""}

def test_cleaned():
    src = Path("config_parser.py").read_text(encoding="utf-8")
    assert "import re" not in src
    assert "legacy_mode" not in src
'''),
    ))

    # 4. Tidy 3D vector module (game math) preserving zero-vector safety
    tasks.append(CodingTask(
        suite="refactor_preserve",
        task_id="cleanup_vec3",
        prompt="clean this up",
        files={
            "vec3.py": '''import math
import random

DEBUG_FLAG = False

def dot(a, b):
    s = 0.0
    for i in range(3):
        s = s + a[i] * b[i]
    return s

def normalize(v):
    # tmp = v[0]
    mag = math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
    if mag == 0.0:
        return (0.0, 0.0, 0.0)
    return (v[0] / mag, v[1] / mag, v[2] / mag)
''',
        },
        second_look=True,
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import pytest
from pathlib import Path
from vec3 import dot, normalize

def test_behavior_preserved():
    assert dot((1, 2, 3), (4, -5, 6)) == 12.0
    assert normalize((0, 0, 0)) == (0.0, 0.0, 0.0)
    nx, ny, nz = normalize((3, 4, 0))
    assert (nx, ny, nz) == pytest.approx((0.6, 0.8, 0.0))

def test_cleaned():
    src = Path("vec3.py").read_text(encoding="utf-8")
    assert "import random" not in src
    assert "DEBUG_FLAG" not in src
'''),
    ))

    return tasks


# ============================================================ Suite 4: Polyglot & GameDev (6)
def build_polyglot_gamedev_tasks() -> list[CodingTask]:
    tasks: list[CodingTask] = []

    # 1. Node.js token-bucket rate limiter
    def _eval_node(repo: Path) -> tuple[int, int, str]:
        node = shutil.which("node")
        if not node:
            return 0, 1, "node not installed"
        test_js = repo / "_eval.mjs"
        test_js.write_text('''
import assert from "node:assert/strict";
import { RateLimiter } from "./limiter.mjs";

let now = 0;
const rl = new RateLimiter({ capacity: 3, refillPerSec: 1, clock: () => now });
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), false);
now = 2000; // +2 seconds -> +2 tokens
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), false);
now = 100000; // should cap at capacity=3
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), true);
assert.equal(rl.allow("u1"), false);
assert.equal(rl.allow("u2"), true);
console.log("NODE_PASSED");
''', encoding="utf-8")
        try:
            res = subprocess.run([node, str(test_js)], cwd=repo, capture_output=True, text=True, timeout=20)
        finally:
            test_js.unlink(missing_ok=True)
        if res.returncode == 0 and "NODE_PASSED" in res.stdout:
            return 1, 1, "NODE_PASSED"
        return 0, 1, (res.stderr or res.stdout)[-600:]

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="node_rate_limiter",
        prompt="Fix limiter.mjs: tokens must refill continuously based on elapsed seconds (using clock() in milliseconds), be capped at capacity, and be isolated per user key.",
        files={
            "limiter.mjs": '''export class RateLimiter {
  constructor({ capacity = 5, refillPerSec = 1, clock = () => Date.now() } = {}) {
    this.capacity = capacity;
    this.refillPerSec = refillPerSec;
    this.clock = clock;
    this.tokens = capacity;
    this.last = clock();
  }

  allow(_key) {
    if (this.tokens >= 1) {
      this.tokens -= 1;
      return true;
    }
    return false;
  }
}
''',
        },
        evaluator=_eval_node,
    ))

    # 2. C# .NET RPG Inventory (verified via real `dotnet run` when SDK present, else static logic check)
    def _eval_csharp(repo: Path) -> tuple[int, int, str]:
        inv_p = repo / "Inventory.cs"
        if not inv_p.exists():
            return 0, 1, "Inventory.cs missing"
        dotnet = shutil.which("dotnet")
        has_sdk = False
        if dotnet:
            sdk_r = subprocess.run([dotnet, "--list-sdks"], capture_output=True, text=True, timeout=15)
            has_sdk = sdk_r.returncode == 0 and bool(sdk_r.stdout.strip())
        if has_sdk:
            prog = repo / "Program.cs"
            orig = prog.read_text(encoding="utf-8") if prog.exists() else ""
            prog.write_text('''using System;
using GameInv;

var inv = new Inventory(maxWeight: 10.0);
if (!inv.Add("potion", 3, 1.5)) throw new Exception("add 1 failed");
if (!inv.Add("potion", 2, 1.5)) throw new Exception("stack merge failed");
if (inv.CountOf("potion") != 5) throw new Exception($"expected 5 got {inv.CountOf("potion")}");
if (inv.Add("anvil", 1, 5.0)) throw new Exception("weight limit not enforced");
if (!inv.Split("potion", 2, "potion_belt")) throw new Exception("split failed");
if (inv.CountOf("potion") != 3 || inv.CountOf("potion_belt") != 2) throw new Exception("split counts wrong");
if (inv.Split("potion", 99, "bad")) throw new Exception("oversplit allowed");
Console.WriteLine("DOTNET_PASSED");
''', encoding="utf-8")
            try:
                res = subprocess.run([dotnet, "run", "--nologo"], cwd=repo, capture_output=True, text=True, timeout=60)
            finally:
                if orig:
                    prog.write_text(orig, encoding="utf-8")
            if res.returncode == 0 and "DOTNET_PASSED" in res.stdout:
                return 1, 1, "DOTNET_PASSED"
            return 0, 1, (res.stderr + "\n" + res.stdout)[-700:]
        src = inv_p.read_text(encoding="utf-8", errors="replace")
        checks = [
            ("balanced_braces", src.count("{") == src.count("}")),
            ("weight_check_in_add", bool(re.search(r"TotalWeight\s*\+\s*(?:qty|quantity).*_maxWeight|_maxWeight", src, re.I | re.S))),
            ("stack_merge", bool(re.search(r"FirstOrDefault|Find\(|existing|Quantity\s*\+=", src))),
            ("split_implemented", bool(re.search(r"bool\s+Split\s*\(", src)) and "Quantity -=" in src and bool(re.search(r"qty\s*>=\s*\w+\.Quantity|qty\s*<=\s*0", src))),
        ]
        passed = sum(1 for _, ok in checks if ok)
        return passed, len(checks), "static(no-sdk): " + ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="csharp_inventory",
        prompt="Fix Inventory.cs in this .NET C# project: Add(id, qty, unitWeight) must enforce maxWeight across total inventory weight and merge into existing stacks of the same id; also implement Split(fromId, qty, toId) returning bool (false if fromId missing, qty <= 0, or qty >= existing count; otherwise moves qty into toId with the same unitWeight).",
        files={
            "Inventory.csproj": '''<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <Nullable>enable</Nullable>
  </PropertyGroup>
</Project>
''',
            "Inventory.cs": '''using System.Collections.Generic;
using System.Linq;

namespace GameInv;

public class ItemStack
{
    public string Id { get; set; } = "";
    public int Quantity { get; set; }
    public double UnitWeight { get; set; }
}

public class Inventory
{
    private readonly double _maxWeight;
    private readonly List<ItemStack> _stacks = new();

    public Inventory(double maxWeight) => _maxWeight = maxWeight;

    public double TotalWeight => _stacks.Sum(s => s.Quantity * s.UnitWeight);

    public int CountOf(string id) => _stacks.Where(s => s.Id == id).Sum(s => s.Quantity);

    public bool Add(string id, int qty, double unitWeight)
    {
        if (qty <= 0 || unitWeight < 0) return false;
        _stacks.Add(new ItemStack { Id = id, Quantity = qty, UnitWeight = unitWeight });
        return true;
    }

    public bool Split(string fromId, int qty, string toId)
    {
        return false;
    }
}
''',
            "Program.cs": '''using System;
using GameInv;
Console.WriteLine(new Inventory(10).TotalWeight);
''',
        },
        evaluator=_eval_csharp,
    ))

    # 3. Vibe-coded HTML5 Password Vault (addresses HANDOFF.md plaintext password security defect!)
    def _eval_html_vault(repo: Path) -> tuple[int, int, str]:
        p = repo / "index.html"
        if not p.exists():
            return 0, 5, "index.html missing"
        html = p.read_text(encoding="utf-8", errors="replace")
        checks = []
        # 1. Valid JS via node --check
        scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", html, re.S | re.I)
        js = "\n".join(scripts)
        node = shutil.which("node")
        js_ok = bool(scripts)
        if node and scripts:
            with tempfile.TemporaryDirectory() as tmp:
                sp = Path(tmp) / "app.js"
                sp.write_text(js, encoding="utf-8")
                r = subprocess.run([node, "--check", str(sp)], capture_output=True, text=True, timeout=15)
                js_ok = r.returncode == 0
        checks.append(("js_parses", js_ok))
        # 2. All getElementById IDs exist in HTML
        ids = re.findall(r"""getElementById\(\s*["']([\w-]+)["']\s*\)""", js)
        missing = [i for i in set(ids) if not re.search(rf"""\bid\s*=\s*["'`]?{re.escape(i)}\b""", html)]
        checks.append(("dom_ids_exist", len(missing) == 0))
        # 3. Uses Web Crypto encryption (AES-GCM + PBKDF2/deriveKey) instead of plaintext localStorage
        uses_crypto = bool(re.search(r"crypto\.subtle", js) and re.search(r"AES-GCM", js, re.I) and re.search(r"PBKDF2|deriveKey", js, re.I))
        checks.append(("encrypted_vault", uses_crypto))
        # 4. Uses crypto.getRandomValues (not Math.random)
        uses_csprng = "getRandomValues" in js and "Math.random" not in js
        checks.append(("csprng_only", uses_csprng))
        # 5. No unsafe innerHTML assignments with user input
        no_inner_html = not bool(re.search(r"\.innerHTML\s*[+]?=", js))
        checks.append(("no_innerHTML", no_inner_html))
        passed = sum(1 for _, ok in checks if ok)
        detail = ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)
        if missing:
            detail += f" (missing ids: {missing})"
        return passed, len(checks), detail

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="html_secure_vault",
        prompt="Build a self-contained offline index.html password vault with a master password, password generator, add/search/delete/copy entries, and encrypted localStorage persistence.",
        files={},
        second_look=True,
        evaluator=_eval_html_vault,
    ))

    # 4. Unreal Engine 5 C++ HealthComponent (replication, clamping, UE macro & header hygiene)
    def _eval_ue_health(repo: Path) -> tuple[int, int, str]:
        h_path = repo / "Source/MyGame/HealthComponent.h"
        cpp_path = repo / "Source/MyGame/HealthComponent.cpp"
        if not (h_path.exists() and cpp_path.exists()):
            return 0, 6, "header or cpp missing"
        h = h_path.read_text(encoding="utf-8", errors="replace")
        cpp = cpp_path.read_text(encoding="utf-8", errors="replace")
        includes = re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', h, re.M)
        checks = [
            ("pragma_once", "#pragma once" in h),
            ("generated_h_last", bool(includes) and includes[-1].endswith(".generated.h")),
            ("uclass_generated_body", "UCLASS(" in h and "GENERATED_BODY()" in h),
            ("replicated_using_onrep", bool(re.search(r"ReplicatedUsing\s*=\s*OnRep_Health", h)) and "DOREPLIFETIME" in cpp),
            ("fmath_clamp_and_zero_check", bool(re.search(r"FMath::Clamp", cpp)) and bool(re.search(r"DamageAmount\s*<=\s*0", cpp))),
            ("balanced_braces", h.count("{") == h.count("}") and cpp.count("{") == cpp.count("}") and "OnHealthChanged.Broadcast" in cpp),
        ]
        passed = sum(1 for _, ok in checks if ok)
        return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="unreal_health_comp",
        prompt="Fix Source/MyGame/HealthComponent.h and Source/MyGame/HealthComponent.cpp for Unreal Engine 5: replicate Health with ReplicatedUsing=OnRep_Health + GetLifetimeReplicatedProps (DOREPLIFETIME), clamp Health in ApplyDamage with FMath::Clamp(0, MaxHealth) ignoring DamageAmount <= 0 or dead state, broadcast OnHealthChanged, and keep HealthComponent.generated.h as the last #include.",
        files={
            "Source/MyGame/HealthComponent.h": '''#pragma once

#include "CoreMinimal.h"
#include "HealthComponent.generated.h"
#include "Components/ActorComponent.h"

DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(FOnHealthChanged, float, NewHealth, float, Delta);

UCLASS(ClassGroup=(Custom), meta=(BlueprintSpawnableComponent))
class MYGAME_API UHealthComponent : public UActorComponent
{
    GENERATED_BODY()
public:
    UHealthComponent();

    UPROPERTY(EditAnywhere, BlueprintReadOnly, Category="Health")
    float MaxHealth = 100.f;

    UPROPERTY(BlueprintReadOnly, Category="Health")
    float Health = 100.f;

    UPROPERTY(BlueprintAssignable, Category="Health")
    FOnHealthChanged OnHealthChanged;

    UFUNCTION(BlueprintCallable, Category="Health")
    void ApplyDamage(float DamageAmount);
};
''',
            "Source/MyGame/HealthComponent.cpp": '''#include "HealthComponent.h"

UHealthComponent::UHealthComponent()
{
    PrimaryComponentTick.bCanEverTick = false;
}

void UHealthComponent::ApplyDamage(float DamageAmount)
{
    Health -= DamageAmount;
}
''',
        },
        evaluator=_eval_ue_health,
    ))

    # 5. Unreal Engine 5 C++ Input Buffer Component (from-scratch multi-file C++ subsystem)
    def _eval_ue_input_buffer(repo: Path) -> tuple[int, int, str]:
        h_files = list(repo.rglob("*InputBuffer*.h"))
        cpp_files = list(repo.rglob("*InputBuffer*.cpp"))
        if not (h_files and cpp_files):
            return 0, 6, "InputBuffer .h/.cpp missing"
        h = h_files[0].read_text(encoding="utf-8", errors="replace")
        cpp = cpp_files[0].read_text(encoding="utf-8", errors="replace")
        includes = re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', h, re.M)
        checks = [
            ("generated_h_last", bool(includes) and includes[-1].endswith(".generated.h")),
            ("ustruct_blueprint_type", "USTRUCT(BlueprintType)" in h and "GENERATED_BODY()" in h),
            ("world_time_seconds", "GetTimeSeconds" in cpp),
            ("super_tick_called", "Super::TickComponent" in cpp),
            ("priority_or_sort_and_expire", bool(re.search(r"Priority", h + cpp)) and bool(re.search(r"RemoveAll|RemoveAt|Expire|TTL|Window|Duration", cpp, re.I))),
            ("balanced_braces_no_todos", h.count("{") == h.count("}") and cpp.count("{") == cpp.count("}") and "TODO" not in (h + cpp)),
        ]
        passed = sum(1 for _, ok in checks if ok)
        return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="unreal_input_buffer",
        prompt="Create Unreal Engine 5 C++ files Source/Combat/InputBufferComponent.h and Source/Combat/InputBufferComponent.cpp implementing a combat input buffer UActorComponent: define a BlueprintType USTRUCT FBufferedInput (ActionTag FName, Priority int32, Timestamp float, WindowSeconds float), methods BufferInput, ConsumeHighestPriorityInput, and ClearExpired using GetWorld()->GetTimeSeconds(), calling Super::TickComponent in TickComponent.",
        files={
            "Source/Combat/Combat.Build.cs": '''using UnrealBuildTool;
public class Combat : ModuleRules {
    public Combat(ReadOnlyTargetRules Target) : base(Target) {
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
    }
}
''',
        },
        evaluator=_eval_ue_input_buffer,
    ))

    # 6. Godot 4 GDScript Finite State Machine
    def _eval_godot_fsm(repo: Path) -> tuple[int, int, str]:
        sm_p = repo / "scripts/state_machine.gd"
        st_p = repo / "scripts/state.gd"
        if not (sm_p.exists() and st_p.exists()):
            return 0, 6, "gd scripts missing"
        sm = sm_p.read_text(encoding="utf-8", errors="replace")
        # Check exit() before enter() specifically inside transition logic (not comparing _ready's enter()!).
        trans_idx = sm.find("func transition_to")
        trans_body = sm[trans_idx:] if trans_idx != -1 else sm
        checks = [
            ("godot4_export_and_class_name", "class_name StateMachine" in sm and "@export" in sm),
            ("godot4_signal_syntax", bool(re.search(r"signal\s+state_changed", sm)) and ".emit(" in sm),
            ("no_godot3_yield_or_export", "export(" not in sm and "yield(" not in sm and "emit_signal(" not in sm),
            ("reentrancy_and_null_guard", bool(re.search(r"if\s+not\s+|==\s*null|!=\s*null", sm)) and bool(re.search(r"_transitioning|pending|is_transitioning|queue", sm, re.I))),
            ("exit_before_enter", trans_body.find(".exit(") != -1 and trans_body.find(".enter(") != -1 and trans_body.find(".exit(") < trans_body.find(".enter(")),
            ("typed_physics_process", bool(re.search(r"func\s+_physics_process\s*\(\s*delta\s*:\s*float\s*\)\s*->\s*void\s*:", sm))),
        ]
        passed = sum(1 for _, ok in checks if ok)
        return passed, len(checks), ", ".join(f"{k}={'OK' if ok else 'FAIL'}" for k, ok in checks)

    tasks.append(CodingTask(
        suite="polyglot_gamedev",
        task_id="godot_state_machine",
        prompt="Upgrade and fix scripts/state_machine.gd for Godot 4 typed GDScript: use @export and signal state_changed(old_state: State, new_state: State) emitted via .emit(), guard null initial/target states, prevent re-entrant transition bugs (queue or guard transitions triggered inside enter()/exit()), call exit() before enter(), and add typed `func _physics_process(delta: float) -> void:` forwarding to current_state.physics_update(delta).",
        files={
            "project.godot": 'config_version=5\n[application]\nconfig/name="ActionRPG"\n',
            "scripts/state.gd": '''class_name State
extends Node

func enter(_prev: State = null) -> void:
    pass

func exit(_next: State = null) -> void:
    pass

func physics_update(_delta: float) -> void:
    pass
''',
            "scripts/state_machine.gd": '''class_name StateMachine
extends Node

export(NodePath) var initial_state
var current_state: State

func _ready():
    current_state = get_node(initial_state)
    current_state.enter()

func transition_to(target: State):
    current_state = target
    current_state.enter()
''',
        },
        evaluator=_eval_godot_fsm,
    ))

    return tasks


# ============================================================ Suite 5: Terminal / CLI Tools (4)
def build_terminal_cli_tasks() -> list[CodingTask]:
    tasks: list[CodingTask] = []

    # 1. JSON query CLI
    tasks.append(CodingTask(
        suite="terminal_cli",
        task_id="cli_json_query",
        prompt="Build jql.py: a zero-dependency Python CLI taking a JSON file path (or '-' for stdin) and a dot/index query path (e.g. `users.0.name` or `items.1.price`), printing the matched value as JSON (or raw string if `--raw`), exiting 0 on success and 1 with a one-line error on stderr (no traceback) on missing file, invalid JSON, or missing key/index.",
        files={},
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import json, subprocess, sys
from pathlib import Path

def _run(args, inp=None):
    return subprocess.run([sys.executable, "jql.py", *args], input=inp, capture_output=True, text=True, timeout=15)

def test_dot_and_index(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"users": [{"name": "Ada", "age": 36}, {"name": "Grace", "age": 85}]}), encoding="utf-8")
    r = _run([str(p), "users.1.name", "--raw"])
    assert r.returncode == 0 and r.stdout.strip() == "Grace"
    r2 = _run([str(p), "users.0.age"])
    assert r2.returncode == 0 and json.loads(r2.stdout) == 36

def test_stdin():
    r = _run(["-", "a.b"], inp='{"a": {"b": [1, 2]}}')
    assert r.returncode == 0 and json.loads(r.stdout) == [1, 2]

def test_errors_no_traceback(tmp_path):
    for args in ([str(tmp_path / "missing.json"), "a"], ["-", "a.missing"]):
        r = _run(args, inp='{"a": 1}')
        assert r.returncode == 1 and r.stderr.strip() and "Traceback" not in r.stderr
'''),
    ))

    # 2. Corrupt-safe atomic task tracker CLI
    tasks.append(CodingTask(
        suite="terminal_cli",
        task_id="cli_task_tracker",
        prompt="Build tasks.py: a JSON-backed CLI task tracker with `--file PATH` (default tasks.json) supporting `add <text...>`, `list`, `done <id>`, and `search <query>` (case-insensitive). Write atomically; if the existing JSON file is corrupt/unreadable, print an error to stderr, exit 1, and NEVER overwrite or wipe the corrupt file.",
        files={},
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import subprocess, sys
from pathlib import Path

def _run(args):
    return subprocess.run([sys.executable, "tasks.py", *args], capture_output=True, text=True, timeout=15)

def test_add_list_search_done(tmp_path):
    db = str(tmp_path / "t.json")
    assert _run(["--file", db, "add", "Fix", "Boss", "AI"]).returncode == 0
    assert _run(["--file", db, "add", "Bake Lighting"]).returncode == 0
    r_s = _run(["--file", db, "search", "boss"])
    assert r_s.returncode == 0 and "Fix Boss AI" in r_s.stdout and "Bake Lighting" not in r_s.stdout
    assert _run(["--file", db, "done", "1"]).returncode == 0

def test_corrupt_file_not_wiped(tmp_path):
    db = tmp_path / "bad.json"
    db.write_text("{corrupt json!!!", encoding="utf-8")
    r = _run(["--file", str(db), "add", "New Task"])
    assert r.returncode != 0 and "Traceback" not in r.stderr
    assert db.read_text(encoding="utf-8") == "{corrupt json!!!"
'''),
    ))

    # 3. Streaming log analyzer CLI
    tasks.append(CodingTask(
        suite="terminal_cli",
        task_id="cli_log_analyzer",
        prompt='Build logstat.py: a Python CLI that reads an HTTP access log file with lines like `2026-12-28T10:00:00 GET /api/items 200 12ms`, skips malformed lines (warning on stderr), supports `--status 5xx` (or exact code like `200`), `--top N` endpoints by count, and `--json` output containing `{"total": int, "errors": int, "top": [[path, count], ...]}`. Exit 1 on missing file with no traceback.',
        files={},
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import json, subprocess, sys
from pathlib import Path

def test_logstat_json_and_malformed(tmp_path):
    p = tmp_path / "access.log"
    p.write_text(
        "2026-12-28T10:00:00 GET /a 200 10ms\\n"
        "GARBAGE LINE\\n"
        "2026-12-28T10:00:01 POST /b 502 90ms\\n"
        "2026-12-28T10:00:02 GET /a 500 50ms\\n",
        encoding="utf-8",
    )
    r = subprocess.run([sys.executable, "logstat.py", str(p), "--top", "2", "--json"], capture_output=True, text=True)
    assert r.returncode == 0
    assert r.stderr.strip() != ""
    data = json.loads(r.stdout)
    assert data["total"] == 3 and data["errors"] == 2
    assert data["top"][0][0] == "/a" and data["top"][0][1] == 2

def test_status_filter_and_missing(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("2026-12-28T10:00:00 GET /ok 200 1ms\\n2026-12-28T10:00:01 GET /err 503 2ms\\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "logstat.py", str(p), "--status", "5xx", "--json"], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["total"] == 1
    r2 = subprocess.run([sys.executable, "logstat.py", str(tmp_path / "nope.log")], capture_output=True, text=True)
    assert r2.returncode == 1 and "Traceback" not in r2.stderr
'''),
    ))

    # 4. Game-Asset Manifest & Dependency Validator CLI (UE/Godot pipeline tool!)
    tasks.append(CodingTask(
        suite="terminal_cli",
        task_id="cli_asset_manifest",
        prompt='Build manifest.py: a game-asset dependency validator CLI taking a JSON manifest file `{"assets": {"hero_mesh": ["hero_tex"], "hero_tex": []}}` and `--json`. Detect (1) missing dependency targets not listed in `assets`, (2) circular dependency cycles, and (3) unreferenced root assets when `--unused` is passed. Print JSON `{"ok": bool, "missing": [...], "cycles": [...], "unused": [...]}`; exit 0 if ok, exit 2 if missing deps or cycles exist, exit 1 on CLI/file/JSON error (no traceback).',
        files={},
        evaluator=lambda repo: _run_pytest_hidden(repo, '''
import json, subprocess, sys

def test_valid_manifest(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"assets": {"scene": ["hero"], "hero": ["tex"], "tex": []}}), encoding="utf-8")
    r = subprocess.run([sys.executable, "manifest.py", str(p), "--json"], capture_output=True, text=True)
    assert r.returncode == 0
    d = json.loads(r.stdout)
    assert d["ok"] is True and d["missing"] == [] and d["cycles"] == []

def test_missing_and_cycle_exit_2(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"assets": {"a": ["b"], "b": ["a"], "c": ["ghost_tex"]}}), encoding="utf-8")
    r = subprocess.run([sys.executable, "manifest.py", str(p), "--json"], capture_output=True, text=True)
    assert r.returncode == 2
    d = json.loads(r.stdout)
    assert d["ok"] is False
    assert "ghost_tex" in str(d["missing"])
    assert len(d["cycles"]) >= 1

def test_bad_file_exit_1(tmp_path):
    r = subprocess.run([sys.executable, "manifest.py", str(tmp_path / "none.json"), "--json"], capture_output=True, text=True)
    assert r.returncode == 1 and "Traceback" not in r.stderr
'''),
    ))

    return tasks


def load_tasks(only: list[str], he_n: int = 10) -> list[CodingTask]:
    builders = {
        "humaneval_loop": lambda: build_humaneval_tasks(he_n),
        "swe_fix": build_swe_fix_tasks,
        "refactor_preserve": build_refactor_tasks,
        "polyglot_gamedev": build_polyglot_gamedev_tasks,
        "terminal_cli": build_terminal_cli_tasks,
    }
    out: list[CodingTask] = []
    for s in SUITES:
        if s in only:
            out.extend(builders[s]())
    return out


def run_one_task(task: CodingTask, num_ctx: int = 16384, max_attempts: int = 3) -> dict:
    from ogun.coding.loop import CodingLoop, LoopConfig
    from ogun.core import hardware
    from ogun.core.config import OgunConfig
    from ogun.core.llm_client import LLMClient
    from ogun.core.workspace import Workspace

    t0 = time.time()
    events_log: list[str] = []
    with tempfile.TemporaryDirectory(prefix=f"ogun-cb-{task.task_id}-", ignore_cleanup_errors=True) as tmp:
        repo = Path(tmp)
        for rel, body in task.files.items():
            fp = repo / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")
        cfg = OgunConfig.from_env()
        cfg.num_ctx_override = num_ctx
        prof = hardware.probe()
        client = LLMClient(cfg, prof)
        prof = client.fit_context()
        reasons = client.reasons()
        loop_cfg = LoopConfig(
            max_attempts=max_attempts,
            test_command=task.test_command,
            requirement_check=reasons,
            adversarial_check=False,
            second_look=reasons and task.second_look,
            repro_first=reasons,
            closing_message=False,
            rollback_on_failure=False,
            num_ctx=prof.num_ctx,
            candidates=1,
            mode=task.mode,
            stream=True,
        )
        ws = Workspace(repo)
        loop = CodingLoop(
            client, ws, loop_cfg,
            on_event=lambda ev: events_log.append(f"{ev.step.value}:{ev.ok}:{ev.message[:100]}") if ev.step.value != "token" else None,
        )
        try:
            outcome = loop.run(task.prompt)
            loop_ok = outcome.success
            attempts = outcome.attempts
            files_changed = outcome.files_changed
            verify_out = outcome.verify_output[:400]
            notes = outcome.notes
        except Exception as exc:
            loop_ok = False
            attempts = 0
            files_changed = []
            verify_out = f"EXCEPTION: {type(exc).__name__}: {exc}"
            notes = []

        passed, total, eval_detail = task.evaluator(repo)
        solved = passed == total and total > 0
        secs = round(time.time() - t0, 1)
        return {
            "suite": task.suite,
            "id": task.task_id,
            "solved": solved,
            "passed": passed,
            "total": total,
            "secs": secs,
            "loop_ok": loop_ok,
            "attempts": attempts,
            "files_changed": files_changed,
            "verify_out": verify_out,
            "notes": notes,
            "eval_detail": eval_detail,
            "events": events_log[-15:],
        }


def run_bench(out_dir: Path, only: list[str], he_n: int, num_ctx: int, max_attempts: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(only, he_n=he_n)
    for task in tasks:
        p = out_dir / f"{task.suite}.jsonl"
        have = {json.loads(ln)["id"] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()} if p.exists() else set()
        if task.task_id in have:
            continue
        res = run_one_task(task, num_ctx=num_ctx, max_attempts=max_attempts)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
        status = "PASS" if res["solved"] else "FAIL"
        print(
            f"{time.strftime('%H:%M:%S')} [{task.suite}] {task.task_id:24s} {status} "
            f"{res['passed']}/{res['total']} ({res['secs']}s, att={res['attempts']}, loop_ok={res['loop_ok']})",
            flush=True,
        )
        if not res["solved"]:
            print(f"    detail: {res['eval_detail'].splitlines()[-1] if res['eval_detail'] else ''}", flush=True)
    print("CODING_BENCH_DONE", flush=True)


def score_bench(out_dir: Path) -> None:
    tot_s = tot_n = tot_p = tot_t = 0
    for suite in SUITES:
        p = out_dir / f"{suite}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        s = sum(1 for r in rows if r["solved"])
        n = len(rows)
        tp = sum(r["passed"] for r in rows)
        tt = sum(r["total"] for r in rows)
        avg_s = sum(r["secs"] for r in rows) / max(1, n)
        tot_s += s
        tot_n += n
        tot_p += tp
        tot_t += tt
        fails = [f"{r['id']}({r['passed']}/{r['total']})" for r in rows if not r["solved"]]
        print(f"{suite:18s}: {s:2d}/{n:2d} ({100*s/max(1,n):5.1f}%) | tests {tp:2d}/{tt:2d} | avg {avg_s:5.1f}s | fails: {', '.join(fails) or 'none'}")
    if tot_n:
        print(f"{'OVERALL':18s}: {tot_s:2d}/{tot_n:2d} ({100*tot_s/tot_n:5.1f}%) | tests {tot_p:2d}/{tot_t:2d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["run", "score"])
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "coding_results_base")
    ap.add_argument("--only", default=",".join(SUITES))
    ap.add_argument("--he-n", type=int, default=10)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()
    if args.action == "run":
        run_bench(args.out, args.only.split(","), args.he_n, args.ctx, args.attempts)
    else:
        score_bench(args.out)

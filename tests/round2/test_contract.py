"""Stage-aware contract test dispatcher for run_20261220_083258_a20159a6.

During intermediate single-task gates (while downstream tasks in tasks.json
remain 'pending'), runs the frozen baseline suites (contract_t1..t4, t6..t8)
plus suites for all 'done' and 'in_progress' tasks.
During final E2E verification (all tasks done / none pending) or full manual
invocations (no task active/done yet), runs all 9 contract suites (contract_t1..t9).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

CT_DIR = Path(__file__).resolve().parent
RUN_DIR = CT_DIR.parent
TASKS_JSON = RUN_DIR / "tasks.json"
ALL_MODULES: tuple[str, ...] = (
    "contract_t1.py",
    "contract_t2.py",
    "contract_t3.py",
    "contract_t4.py",
    "contract_t5.py",
    "contract_t6.py",
    "contract_t7.py",
    "contract_t8.py",
    "contract_t9.py",
)
BASELINE_MODULES: tuple[str, ...] = (
    "contract_t1.py",
    "contract_t2.py",
    "contract_t3.py",
    "contract_t4.py",
    "contract_t6.py",
    "contract_t7.py",
    "contract_t8.py",
)


def _select_contract_files() -> list[str]:
    if not TASKS_JSON.is_file():
        return list(ALL_MODULES)
    try:
        data = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
        tasks = data.get("tasks") or []
    except Exception:
        return list(ALL_MODULES)
    if not isinstance(tasks, list) or not tasks:
        return list(ALL_MODULES)

    statuses = {
        str(t.get("id", "")).strip().lower(): str(t.get("status", "pending")).strip().lower()
        for t in tasks
        if isinstance(t, dict) and t.get("id")
    }
    pending = [tid for tid, st in statuses.items() if st == "pending"]
    active_or_done = {tid for tid, st in statuses.items() if st in ("done", "in_progress")}

    if not pending or not active_or_done:
        return list(ALL_MODULES)

    selected = [
        mod
        for mod in ALL_MODULES
        if mod in BASELINE_MODULES
        or mod.removeprefix("contract_").removesuffix(".py") in active_or_done
    ]
    return selected or list(ALL_MODULES)


def load_tests(
    loader: unittest.TestLoader,
    standard_tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    for fname in _select_contract_files():
        fresh = unittest.TestLoader()
        sub = fresh.discover(start_dir=str(CT_DIR), pattern=fname, top_level_dir=str(CT_DIR))
        suite.addTests(sub)
    return suite


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = load_tests(loader, unittest.TestSuite(), None)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)

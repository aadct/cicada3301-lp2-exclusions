"""Full E2E contract test dispatcher for Round 3 (test_t1..test_t8)."""

from __future__ import annotations

import unittest
from pathlib import Path

CT_DIR = Path(__file__).resolve().parent
ALL_MODULES: tuple[str, ...] = (
    "test_t1.py",
    "test_t2.py",
    "test_t3.py",
    "test_t4.py",
    "test_t5.py",
    "test_t6.py",
    "test_t7.py",
    "test_t8.py",
)


def load_tests(
    loader: unittest.TestLoader,
    standard_tests: unittest.TestSuite,
    pattern: str | None,
) -> unittest.TestSuite:
    del loader, standard_tests, pattern
    suite = unittest.TestSuite()
    for fname in ALL_MODULES:
        fresh = unittest.TestLoader()
        sub = fresh.discover(start_dir=str(CT_DIR), pattern=fname, top_level_dir=str(CT_DIR))
        suite.addTests(sub)
    return suite


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(load_tests(unittest.TestLoader(), unittest.TestSuite(), None))
    raise SystemExit(0 if res.wasSuccessful() else 1)

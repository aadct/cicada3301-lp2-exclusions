"""Contract tests for T6: Stage AQ (lag-1 streams) & Stage AR (scan-32 square generator)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
RESULTS = ROOT / "results" / "stage_aq_ar_streams.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT6StageAQAR(unittest.TestCase):
    def test_lag1_transform(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_aq_ar_streams

        self.assertEqual(stage_aq_ar_streams.lag1_transform([1, 5, 2], "diff"), [4, 26])
        self.assertEqual(stage_aq_ar_streams.lag1_transform([1, 5, 2], "sum"), [6, 7])

    def test_scan32_square_stream(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_aq_ar_streams

        expected_16 = [3299, 3298, 3296, 3294, 3288, 3278, 3258, 3222, 3152, 3038, 2838, 2472, 1820, 708, 1206, 4516]
        got = stage_aq_ar_streams.scan32_square_stream(16, modulus=None, signed=False, dedup_fib=True)
        self.assertEqual(got, expected_16)

        mod_stream = stage_aq_ar_streams.scan32_square_stream(100, modulus=3301, signed=True)
        self.assertEqual(len(mod_stream), 100)
        self.assertTrue(all(0 <= x < 29 for x in mod_stream))

    def test_persisted_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        f = rep["findings"]
        self.assertGreaterEqual(f["stage_aq"]["stream_count"], 40)
        self.assertTrue(f["stage_ar"]["square_16_verified"])
        self.assertGreaterEqual(f["stage_ar"]["moduli_tested"], 40)
        self.assertGreaterEqual(f["stage_ar"]["high_period_moduli_count"], 25)


if __name__ == "__main__":
    unittest.main()

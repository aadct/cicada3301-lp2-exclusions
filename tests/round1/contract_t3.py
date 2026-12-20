"""Contract tests for T3: Stage AM (affine/multiplicative) & Stage AN (word shapes)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
RESULTS = ROOT / "results" / "stage_am_an_stats.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT3StageAMAN(unittest.TestCase):
    def test_position_contingency_sums_to_12956(self) -> None:
        _ensure_paths()
        from lp2_attack import common, stage_am_an_stats

        ctx = common.load_lp_context()
        tables = stage_am_an_stats.build_position_contingency(ctx["corpus"])
        self.assertIsInstance(tables, dict)
        self.assertGreaterEqual(len(tables), 1)
        pos_mat = tables["word_position"]
        self.assertEqual(len(pos_mat), 29)
        total = sum(sum(row) for row in pos_mat)
        self.assertEqual(total, 12956)

    def test_persisted_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        self.assertTrue(rep["controls"]["positive_passed"])
        self.assertTrue(rep["controls"]["negative_passed"])

        f = rep["findings"]
        self.assertIn("stage_am", f)
        self.assertIn("stage_an", f)
        self.assertIn("chi2_tables", f["stage_am"])
        self.assertIn("min_p", f["stage_am"])
        self.assertIn("max_z", f["stage_am"])

        an = f["stage_an"]
        self.assertAlmostEqual(an["lp2_mean_word_len"], 4.47, delta=0.03)
        self.assertAlmostEqual(an["lp1_mean_word_len"], 4.00, delta=0.03)
        self.assertGreaterEqual(an["koan_control_refrains"], 1)
        self.assertIn("null_m4_simulation", an)
        self.assertIn("refrain_ngrams", an)


if __name__ == "__main__":
    unittest.main()

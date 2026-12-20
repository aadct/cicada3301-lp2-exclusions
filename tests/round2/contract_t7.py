"""Contract tests for T7: Stage BF T7 anomaly and per-session keys."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestT7Sessions(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_bf_t7_sessions as sbf
        return sbf

    def test_01_t7_exact_stats(self):
        sbf = self._mod()
        from lp2_attack.common import load_lp_context

        ctx = load_lp_context()
        st = sbf.compute_t7_stats(ctx["lp2_all_runes"])
        self.assertEqual(st["doublet_count"], 86)
        self.assertEqual(st["t7_gaps"], [400, 712, 537])
        self.assertEqual(st["t7_span"], [2739, 4388])
        self.assertGreaterEqual(st["lag1_autocorr"], 0.37)
        self.assertLessEqual(st["lag1_autocorr"], 0.39)

    def test_02_c5b_changepoint_detector_separation(self):
        sbf = self._mod()
        rng = random.Random(3301)

        # Flat null stream with LP2 doublet rate ~86/12955
        null_doublets = sorted(rng.sample(range(12955), 86))
        null_bf = sbf.marginal_changepoint_log_bf(null_doublets, stream_len=12956, grid_step=50)

        # Planted low-doublet session [2700, 4400] (1 doublet inside, 85 outside)
        outside = [i for i in range(12955) if not (2700 <= i < 4400)]
        pos_doublets = sorted(rng.sample(outside, 85) + [3500])
        pos_bf = sbf.marginal_changepoint_log_bf(pos_doublets, stream_len=12956, grid_step=50)

        self.assertGreater(pos_bf["log_bf"], null_bf["log_bf"])
        self.assertGreater(pos_bf["log_bf"], 0.0)

    def test_03_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_bf_t7_sessions.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_bf_t7_sessions")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 500)
        for key in (
            "t7_exact_stats",
            "c5b_changepoint_detector",
            "c22_boundary_alignment",
            "per_session_key_tests",
        ):
            self.assertIn(key, rep["findings"])
        c5b = rep["findings"]["c5b_changepoint_detector"]
        self.assertLessEqual(c5b["null_fpr"], 0.05)
        self.assertGreaterEqual(c5b["session_power"], 0.80)


if __name__ == "__main__":
    unittest.main()

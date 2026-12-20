"""Contract tests for Stage CA Deep Audit (results/stage_ca_deep_audit.json)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "results" / "stage_ca_deep_audit.json"


class TestStageCADeepAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    def test_top_level_schema(self) -> None:
        self.assertEqual(self.data["stage"], "stage_ca_deep_audit")
        self.assertEqual(self.data["status"], "COMPLETED")
        self.assertEqual(self.data["word_count"], 2896)
        self.assertEqual(self.data["rune_count"], 12956)
        self.assertNotIn("/root/", json.dumps(self.data))

    def test_alphabet_lockin_29_of_29(self) -> None:
        al = self.data["alphabet_lockin"]
        self.assertEqual(al["n_affine_maps"], 812)
        self.assertEqual(al["rank_combined_S"], 1)
        self.assertEqual(al["rank_lag5"], 1)
        self.assertEqual(al["rank_00_dw2_5"], 1)
        self.assertEqual(al["rank_11_eq_dw1_5"], 1)
        self.assertGreater(al["cliff_ratio"], 3.0)
        self.assertEqual(al["single_rune_flip_decrease_count"], 29)

    def test_dw_step_and_perms(self) -> None:
        dw = self.data["dw_step_function"]
        self.assertEqual(dw["n_cells"], 1728)
        self.assertEqual(dw["n_perms"], 10000)
        self.assertLess(dw["perm_p_pos_all"], 0.02)
        self.assertLess(dw["perm_p_neg_all"], 0.01)
        self.assertEqual(dw["segments_00_above_uniform"], "8/8")
        # Drops at dw=1 and >=6, persists past rd=24
        s = dw["dw_vs_rd_2x2"]
        self.assertGreater(s["dw2_5_rd_le24"]["rate"], 0.048)
        self.assertGreater(s["dw2_5_rd_gt24"]["rate"], 0.045)
        self.assertLess(s["dw1_rd_le24"]["rate"], 0.032)

    def test_codd_mod4_zero_truncation_control(self) -> None:
        cm = self.data["codd_mod4_residual"]
        self.assertLess(abs(cm["m0_mean_zd"]), 0.5)
        self.assertGreater(cm["lp2_minL4_excl_pg35"]["z_diff"], 2.8)
        self.assertGreater(cm["lp2_excl_d0_dw1_6"]["z_diff"], 1.8)
        self.assertLess(cm["lp2_excl_d0_dw7_12_ctrl"]["z_diff"], 0.0)

    def test_residuals_and_retractions(self) -> None:
        res = self.data["m4a_residuals"]
        self.assertLess(res["k5_00_d2"]["perm_p"], 0.02)
        self.assertGreater(res["k5_00_d2"]["m4a_z"], 3.0)
        self.assertGreater(res["directional_w10_w25"]["m4a_z"], 2.0)

        rc = self.data["retracted_and_controls"]
        self.assertGreater(rc["sum_mod20_eq4_even_only"]["perm_p"], 0.05)
        self.assertEqual(rc["exact_duplicate_words_L_ge4"], 0)
        self.assertGreater(rc["pg35_scan52_burst_w1940_1948"]["excl_burst"]["00_z"], 4.0)
        self.assertLess(rc["pg35_scan52_burst_w1940_1948"]["excl_burst"]["bg_z"], 1.5)


if __name__ == "__main__":
    unittest.main()

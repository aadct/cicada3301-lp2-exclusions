"""Contract tests for T4: Stage AO (75-scan overlay) & Stage AP-2a (OutGuess reproduction)."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
OVERLAY = ROOT / "results" / "scan_overlay.json"
RESULTS = ROOT / "results" / "stage_ao_ap_artifacts.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT4StageAOAP(unittest.TestCase):
    def test_analyze_scan_image_live(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_ao_ap_artifacts

        scan32 = UPSTREAM / "pages" / "page_32" / "images" / "32.jpg"
        info = stage_ao_ap_artifacts.analyze_scan_image(scan32)
        self.assertEqual(len(info["image_size"]), 2)
        self.assertGreater(info["red_pixel_fraction"], 0.0)
        self.assertGreaterEqual(len(info["red_regions"]), 1)
        self.assertIsInstance(info["jpeg_meta"], dict)
        self.assertGreaterEqual(info["trailing_bytes"], 0)

    def test_scan_overlay_json(self) -> None:
        self.assertTrue(OVERLAY.is_file(), f"Missing {OVERLAY}")
        ov = json.loads(OVERLAY.read_text(encoding="utf-8"))
        expected_keys = {f"{i:02d}" for i in range(75)}
        self.assertEqual(set(ov.keys()), expected_keys)
        for k, entry in ov.items():
            self.assertEqual(len(entry["image_size"]), 2, msg=f"bad image_size on {k}")
            self.assertTrue(0.0 <= entry["red_pixel_fraction"] <= 1.0)
            self.assertIsInstance(entry["red_regions"], list)
            self.assertIsInstance(entry["dot_candidates"], list)
            self.assertIsInstance(entry["jpeg_meta"], dict)
            self.assertIsInstance(entry["trailing_bytes"], int)
        self.assertGreaterEqual(len(ov["32"]["red_regions"]), 1)
        self.assertGreaterEqual(len(ov["40"]["dot_candidates"]), 1)
        self.assertGreaterEqual(len(ov["50"]["dot_candidates"]), 1)

    def test_outguess_binary_and_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        og = ROOT / "tools_bin" / "outguess"
        if og.exists():
            self.assertTrue(os.access(og, os.X_OK), "outguess binary is not executable")

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        f = rep["findings"]
        self.assertEqual(f["overlay_scan_count"], 75)
        og_rep = f["outguess_reproduction"]
        self.assertTrue(og_rep["control_match"])
        self.assertEqual(og_rep["all_scans_checked"], 75)
        self.assertIn(og_rep["h_raw_verdict"], ("CONFIRMED_H_RAW", "NON_DEFAULT_OR_EMBEDDED", "PARTIAL_MATCH"))
        self.assertIn("m5_alignment", f)
        self.assertIn("subsection_ak_test", f)


if __name__ == "__main__":
    unittest.main()

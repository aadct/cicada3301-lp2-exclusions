"""Contract tests for T1: upstream clone & lp2_attack.common."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT1Common(unittest.TestCase):
    def test_upstream_repo_present(self) -> None:
        self.assertTrue((UPSTREAM / "data" / "canonical" / "liber_primus_master.txt").is_file())
        self.assertTrue((UPSTREAM / "data" / "outguess" / "page_17.bin").is_file())
        scans = [UPSTREAM / "pages" / f"page_{i:02d}" / "images" / f"{i:02d}.jpg" for i in range(75)]
        missing = [str(s) for s in scans if not s.is_file()]
        self.assertEqual(missing, [], f"Missing scan JPGs: {missing[:5]}")

    def test_load_lp_context(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertEqual(tuple(common.TESTABLE_SEGMENTS), (7, 8, 9, 11, 12, 13, 14, 15))
        ctx = common.load_lp_context()
        self.assertEqual(len(ctx["lp2_all_runes"]), 12956)
        self.assertEqual(len(ctx["grid_bytes"]), 256)
        self.assertEqual(len(ctx["an_end_hash"]), 64)
        self.assertTrue(ctx["an_end_hash"].hex().startswith("36367763ab73783c"))
        self.assertEqual(len(ctx["q"]), 29)
        self.assertAlmostEqual(sum(ctx["q"]), 1.0, places=9)
        self.assertEqual(tuple(sorted(ctx["lp2_segments"].keys())), (7, 8, 9, 10, 11, 12, 13, 14, 15))
        self.assertTrue(len(ctx["wordlist"]) > 1000)

    def test_validate_and_write_report(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        valid = {
            "stage": "stage_test",
            "status": "COMPLETED",
            "controls": {"valid": True, "positive_passed": True, "negative_passed": True, "details": {}},
            "trials": 10,
            "best_score": 1.23,
            "threshold": 30.0,
            "hits": [],
            "findings": {},
            "elapsed_sec": 0.05,
        }
        common.validate_report_schema(valid)

        bad_missing = dict(valid)
        del bad_missing["hits"]
        with self.assertRaises(ValueError):
            common.validate_report_schema(bad_missing)

        bad_status = dict(valid, status="UNKNOWN")
        with self.assertRaises(ValueError):
            common.validate_report_schema(bad_status)

        bad_ctrl = dict(valid, controls={"valid": "yes"})
        with self.assertRaises(ValueError):
            common.validate_report_schema(bad_ctrl)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = common.write_report("stage_test", valid, results_dir=tmp)
            self.assertTrue(out_path.is_file())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, valid)

    def test_decode_preview_and_english_scorer(self) -> None:
        _ensure_paths()
        from lp2_attack import common
        from tools.lpcore.gematria import runes_to_indices

        ctx = common.load_lp_context()
        plain = runes_to_indices("ᚹᛖᛚᚳᚩᛗᛖᛈᛁᛚᚷᚱᛁᛗ")  # WELCOME PILGRIM
        key = runes_to_indices("ᛞᛁᚢᛁᚾᛁᛏᚣ")          # DIVINITY
        cipher = [(p + key[i % len(key)]) % 29 for i, p in enumerate(plain)]
        decoded = common.decode_preview(cipher, key, mode="sub")
        self.assertIn("WELCOME", decoded)
        self.assertIn("PILGRIM", decoded)

        good = common.score_english_words("WELCOME PILGRIM TO THE GREAT JOURNEY", ctx["wordlist"])
        bad = common.score_english_words("XQZJW KVPBF ZMXQN RTGHY", ctx["wordlist"])
        self.assertGreater(good["match_fraction"], bad["match_fraction"])
        self.assertGreaterEqual(good["matched_words"], 5)


if __name__ == "__main__":
    unittest.main()

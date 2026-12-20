"""Contract tests for T8: Unified run_all aggregator & final_summary.json."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
SUMMARY = ROOT / "results" / "final_summary.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT8RunAll(unittest.TestCase):
    def test_final_summary_json(self) -> None:
        _ensure_paths()
        from lp2_attack import run_all

        self.assertTrue(SUMMARY.is_file(), f"Missing {SUMMARY}")
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        for key in (
            "stages",
            "all_controls_valid",
            "total_trials",
            "verified_hits",
            "anomalies",
            "overall_verdict",
            "executive_summary",
        ):
            self.assertIn(key, summary, msg=f"Missing key {key} in final_summary.json")

        self.assertEqual(set(summary["stages"].keys()), set(run_all.STAGE_IDS))
        self.assertTrue(summary["all_controls_valid"])
        self.assertGreater(summary["total_trials"], 100000)
        self.assertIn(summary["overall_verdict"], ("BREAKTHROUGH", "EXCLUSIONS_ONLY", "ANOMALIES_FOUND"))
        self.assertGreaterEqual(len(summary["executive_summary"]), 100)
        if summary["overall_verdict"] == "BREAKTHROUGH":
            self.assertGreaterEqual(len(summary["verified_hits"]), 1)
            for hit in summary["verified_hits"]:
                self.assertTrue(hit.get("preview"))

    def test_report_only_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "lp2_attack.run_all", "--report-only"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()

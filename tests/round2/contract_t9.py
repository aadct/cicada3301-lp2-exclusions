"""Contract tests for T9: lp2_attack.run_round2 integration and grand ledger."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestT9RunRound2(unittest.TestCase):
    def _mod(self):
        from lp2_attack import run_round2 as rr2
        return rr2

    def test_01_stage_ids_and_hit_verification(self):
        rr2 = self._mod()
        from lp2_attack.common import load_lp_context
        from tools.lpcore.gematria import ALTERNATE_SPELLINGS

        expected_ids = (
            "stage_ba_alt_filters",
            "stage_bb_transposition_registers",
            "stage_bc_nonlinear_prng",
            "stage_bd_blind_rk_depth",
            "stage_be_physical_stego_c4",
            "stage_bf_t7_sessions",
            "stage_bg_classical_tails",
        )
        self.assertEqual(tuple(rr2.ROUND2_STAGE_IDS), expected_ids)

        ctx = load_lp_context()
        lp1_runes = [r for w in ctx["plain_words"] for r in w][:200]
        ok_en = rr2.verify_round2_hit(
            {"decoded_runes": lp1_runes, "register": "EN_RUNEGLISH", "score": 50.0},
            "stage_ba_alt_filters",
            ctx,
        )
        self.assertTrue(ok_en["verified"])

        ok_rev = rr2.verify_round2_hit(
            {"decoded_runes": lp1_runes[::-1], "register": "EN_REVERSED", "score": 50.0},
            "stage_bb_transposition_registers",
            ctx,
        )
        self.assertTrue(ok_rev["verified"])

        deor_txt = (Path(__file__).resolve().parents[2] / "upstream/data/corpora/deor_poem.txt").read_text(encoding="utf-8")
        oe_idx = []
        for ch in deor_txt.upper():
            if ch in ALTERNATE_SPELLINGS:
                oe_idx.extend(ALTERNATE_SPELLINGS[ch])
            if len(oe_idx) >= 200:
                break
        oe200 = oe_idx[:200]
        ok_oe = rr2.verify_round2_hit(
            {"decoded_runes": oe200, "register": "OLD_ENGLISH", "score": 40.0},
            "stage_bb_transposition_registers",
            ctx,
        )
        self.assertTrue(ok_oe["verified"])

        rng = random.Random(3301)
        fp_rand = 0
        fp_shuf_lp1 = 0
        fp_shuf_oe = 0
        fp_hex_en = 0
        fp_hex_og = 0
        for _ in range(30):
            r_runes = [rng.randrange(29) for _ in range(200)]
            if rr2.verify_round2_hit(
                {"decoded_runes": r_runes, "register": "EN_RUNEGLISH"},
                "stage_ba_alt_filters",
                ctx,
            )["verified"]:
                fp_rand += 1
            shuf_lp1 = list(lp1_runes)
            rng.shuffle(shuf_lp1)
            if rr2.verify_round2_hit(
                {"decoded_runes": shuf_lp1, "register": "EN_RUNEGLISH"},
                "stage_bb_transposition_registers",
                ctx,
            )["verified"]:
                fp_shuf_lp1 += 1
            shuf_oe = list(oe200)
            rng.shuffle(shuf_oe)
            if rr2.verify_round2_hit(
                {"decoded_runes": shuf_oe, "register": "OLD_ENGLISH"},
                "stage_bb_transposition_registers",
                ctx,
            )["verified"]:
                fp_shuf_oe += 1
            r_hex = rng.randbytes(160).hex()
            if rr2.verify_round2_hit(
                {"raw_bytes_hex": r_hex, "register": "EN_RUNEGLISH"},
                "stage_be_physical_stego_c4",
                ctx,
            )["verified"]:
                fp_hex_en += 1
            if rr2.verify_round2_hit(
                {"raw_bytes_hex": r_hex, "type": "OUTGUESS_REAL_PAYLOAD"},
                "stage_be_physical_stego_c4",
                ctx,
            )["verified"]:
                fp_hex_og += 1
        self.assertEqual(fp_rand, 0)
        self.assertEqual(fp_shuf_lp1, 0)
        self.assertEqual(fp_shuf_oe, 0)
        self.assertEqual(fp_hex_en, 0)
        self.assertEqual(fp_hex_og, 0)

    def test_02_summary_arithmetic_and_cli_repro(self):
        rr2 = self._mod()
        summary_path = (Path(__file__).resolve().parents[2] / "results/round2_summary.json")
        self.assertTrue(summary_path.is_file())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        json.dumps(summary, allow_nan=False)

        for key in (
            "generated_at_utc",
            "stage_order",
            "stages",
            "all_controls_valid",
            "total_trials",
            "combined_round1_round2_trials",
            "total_elapsed_sec",
            "verified_hits",
            "anomalies",
            "direction_status",
            "notable_findings",
            "overall_verdict",
            "executive_summary",
        ):
            self.assertIn(key, summary)

        self.assertTrue(summary["all_controls_valid"])
        self.assertIn(summary["overall_verdict"], ("HIT_VERIFIED", "ANOMALIES_FOUND", "EXCLUSIONS_ONLY"))
        self.assertEqual(len(summary["direction_status"]), 7)
        for d in ("D1", "D2", "D3", "D4", "D5", "D6", "D7"):
            self.assertIn(d, summary["direction_status"])

        self.assertEqual(summary["stage_order"], list(rr2.ROUND2_STAGE_IDS))
        self.assertEqual(set(summary["stages"].keys()), set(rr2.ROUND2_STAGE_IDS))

        stage_trials = 0
        for sid in rr2.ROUND2_STAGE_IDS:
            rep = json.loads((Path(__file__).resolve().parents[2] / f"results/{sid}.json").read_text(encoding="utf-8"))
            stage_trials += rep["trials"]
        self.assertEqual(summary["total_trials"], stage_trials)
        self.assertEqual(summary["combined_round1_round2_trials"], stage_trials + 1346026)

        with tempfile.TemporaryDirectory() as d:
            tmp_out = Path(d) / "round2_summary_check.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "lp2_attack.run_round2",
                    "--report-only",
                    "--output",
                    str(tmp_out),
                ],
                cwd=str(Path(__file__).resolve().parents[2]),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            repro = json.loads(tmp_out.read_text(encoding="utf-8"))
            s_cmp = {k: v for k, v in summary.items() if k != "generated_at_utc"}
            r_cmp = {k: v for k, v in repro.items() if k != "generated_at_utc"}
            self.assertEqual(s_cmp, r_cmp)

        bad_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "lp2_attack.run_round2",
                "--report-only",
                "--stages",
                "nonexistent_stage",
            ],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad_proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()

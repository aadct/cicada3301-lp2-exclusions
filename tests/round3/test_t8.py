"""Contract tests for T8: run_round3 aggregator & Round 1/2 immutability."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

CICADA_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(CICADA_ROOT), str(CICADA_ROOT / "upstream")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROTECTED_BASELINE_SHA256: dict[str, str] = {
    "lp2_attack/common.py": "d0404727ce62bd049d97a9bc6df586f2a083879c248b2fb46a533664ba8fed1b",
    "lp2_attack/round2_common.py": "bb319d874e535d60b8b06e74b681eba776cc00bb02284b4d8823ed91753202c4",
    "lp2_attack/run_all.py": "0fe9e895cb32e1da2eb9f92131d24d4cd112562210a826289da76d4c2cff0f82",
    "lp2_attack/run_round2.py": "e1ddb41ed64839cf3cc84c95d016a9046685aeb6d765bdf1a86639c0c422534b",
    "lp2_attack/stage_al_engine.cpp": "9f931a3236543fb5b7ed21fd112f2126fc9cde92792643c32eace634a6554776",
    "lp2_attack/stage_al_lfsr.py": "4cd4d9e3f32a8a6ef20dc24fa3dc55dfd1872161f343c0de19625a0fdebfb5a1",
    "lp2_attack/stage_am_an_stats.py": "0ff4c20200f24fbe74b6c9ba972f471bdd405d14a6e38350cd8bc1eba62b896e",
    "lp2_attack/stage_ao_ap_artifacts.py": "295364fe293dbd120a9d61ce5d657cf28b36118f2e929df1cfafcf7d5f361a8c",
    "lp2_attack/stage_aq_ar_streams.py": "adff1e61f5b0e05816f383b2f3624faac62f3c8c669237cc588b727b45ff3b24",
    "lp2_attack/stage_as_grid_hash.py": "f8b7763baf3a44fd994cfc086912793190b86c5f76b6aef8155c9f18fdf552e9",
    "lp2_attack/stage_at_hints_prng.py": "4a14d4ab30ebd1b5e516de9d281599324cf421ab3ccb3dcdf4802cd964912de6",
    "lp2_attack/stage_ba_alt_filters.py": "f6604a01394b7b4f36b9d276a8a68cef593703b73ae62a50a583b380b38c8d20",
    "lp2_attack/stage_ba_engine.cpp": "f515516b403e53a0bb54d5fd2a6026304face9aa9db9f35934903a93d8363307",
    "lp2_attack/stage_bb_engine.cpp": "33ebaadcccbbfd2929a9f310c53338c61a76dc01fbfd5009fb666654a96bd43c",
    "lp2_attack/stage_bb_transposition_registers.py": "c2a7599a898b8cfb76bddf3b447e88768e8cf9ec8b85109c5a8ba5a6a72079d7",
    "lp2_attack/stage_bc_engine.cpp": "ffb05baaab04fb63f97d818537e2eadd8cc94d90db19ed236c85d5715a1740bc",
    "lp2_attack/stage_bc_nonlinear_prng.py": "bc68c15a93add501a14ad0ce88148b7098ce0db0a8e7f1a3967626f3e84a998a",
    "lp2_attack/stage_bd_blind_rk_depth.py": "279bda26498c629ea37877eb104e8322f9fb15bc3f2153b1cf36e249ac46b0f6",
    "lp2_attack/stage_bd_engine.cpp": "0bbfdbe990420f07555618de2474cc76bcaee3aee8ffac4e6ac80ea1c3fe99db",
    "lp2_attack/stage_be_physical_stego_c4.py": "6938e0e0f6082a7873d4a7fff1adbacf960374dd7e36d9319794c09c7e8819b3",
    "lp2_attack/stage_bf_t7_sessions.py": "729745b3205455712aa41a6f32551c37be382658d209f22edbc6cca13e989ad7",
    "lp2_attack/stage_bg_classical_tails.py": "301cb6ae85e4b51be7496c982d4ad38de7297740ead77972bf0c4e40a1fa263e",
    "lp2_attack/stage_bg_engine.cpp": "89aeb049c0577b61727bad6d0870d8643c7216d2fffdc700d34d051004326fa8",
    "results/final_summary.json": "e381cce6e250ea07b07ecc0b08576637bb67d49976a7746eac637e3718714831",
    "results/round2_summary.json": "6dad2a62480a3d0583f991f9e4cc2ae4595f9f56763117c205b487779d2aa199",
    "results/stage_al_lfsr.json": "77c335af967bcbc5f5991ebedc4bdb5dc0fa026c43446962c3da1624141e1bf9",
    "results/stage_am_an_stats.json": "7965bc601640313ab8a44889c48303f21459db4a01167498e3c4e6b962f9543b",
    "results/stage_ao_ap_artifacts.json": "165dbc55482fa6eb7491b79eb3b101734fd340a44875802d316151ae343832dc",
    "results/stage_aq_ar_streams.json": "693242a26e10b7ac72ea9590295fbab9b060508c747aca591363fd67eec4db95",
    "results/stage_as_grid_hash.json": "da139e9eba87867a57de35d8b6c614d24ed2fdd12332b0cb3d4ff30ad300ad45",
    "results/stage_at_hints_prng.json": "08361216e78272e3676fd3e0243543aede01cf48524a87232715523045004dca",
    "results/stage_ba_alt_filters.json": "4b5704783c07ec4b37ebb12bc72e90e6ed8e0576b9954d576f847749db6990b8",
    "results/stage_bb_transposition_registers.json": "e0fcc0b1c2a30aa9f5445163b789730f734dd822b862d144edcbd90f3b0ce633",
    "results/stage_bc_nonlinear_prng.json": "fb8a0a8780d550206c5d006e4c63d630865d627f0fb458c0c2bba6922fe59678",
    "results/stage_bd_blind_rk_depth.json": "4682a6429ea8889e80e0fdc4c2b373379a467b2450e742f122c3d54707b2e526",
    "results/stage_be_physical_stego_c4.json": "1c4d58c9d99e144e558e5150303489cd92d0e1493fe0538bb297a5ece51946f6",
    "results/stage_bf_t7_sessions.json": "c056bb2c8d2be5466c5112471f1858d58a7c9a02651df8069774c83210a94cc8",
    "results/stage_bg_classical_tails.json": "ef3f7b3cd92cb00b8b9a01a5939baee50aad52c695d8d34a144eceaddf1401f7",
}

EXPECTED_STAGE_ORDER = (
    "stage_ca_word_parity",
    "stage_cb_c26_upgraded",
    "stage_cc_c23_multilang",
    "stage_cd_comm_targets",
    "stage_ce_t7_at",
    "stage_cf_ext_pads",
)


def _assert_no_forbidden_imports(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in {"pytest", "scipy"}:
                    raise AssertionError(f"Forbidden import {alias.name!r} in {py_path}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in {"pytest", "scipy"}:
                raise AssertionError(f"Forbidden import from {node.module!r} in {py_path}")


def _load_strict_json(path: Path):
    def _bad(tok: str):
        raise ValueError(f"Non-finite JSON constant: {tok}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_bad)


class TestT8RunRound3AndImmutability(unittest.TestCase):
    def test_01_round1_round2_baseline_immutability(self):
        import os
        self.assertEqual(len(PROTECTED_BASELINE_SHA256), 38)
        check_hash = os.environ.get("CICADA_CHECK_BASELINE_HASH") == "1"
        for rel, exp_hash in PROTECTED_BASELINE_SHA256.items():
            p = CICADA_ROOT / rel
            self.assertTrue(p.is_file(), f"Protected file missing: {p}")
            if check_hash:
                got = hashlib.sha256(p.read_bytes()).hexdigest()
                self.assertEqual(got, exp_hash, f"Protected file modified: {rel}")

    def test_02_fail_closed_hit_verifier(self):
        from lp2_attack import run_round3 as rr3
        from lp2_attack.common import load_lp_context

        py_path = CICADA_ROOT / "lp2_attack" / "run_round3.py"
        _assert_no_forbidden_imports(py_path)
        self.assertEqual(tuple(rr3.ROUND3_STAGE_ORDER), EXPECTED_STAGE_ORDER)

        ctx = load_lp_context()
        # Reject bogus / empty / short / noise hits
        for bad_hit in (
            {},
            {"score": 99.0},
            {"cipher": [0] * 10, "key": [1] * 10, "mode": "sub"},
            {"cipher": [(i * 7) % 29 for i in range(120)], "key": [(i * 13) % 29 for i in range(120)], "mode": "sub"},
        ):
            vr = rr3.verify_round3_hit(bad_hit, "stage_ca_word_parity", ctx)
            self.assertFalse(vr["verified"], f"Bogus hit should fail verification: {bad_hit}")

        # Accept genuine planted LP1 English hit
        plain = [r for w in ctx["plain_words"] for r in w][:120]
        key = [(i * 5 + 3) % 29 for i in range(len(plain))]
        cipher = [(p + k) % 29 for p, k in zip(plain, key)]
        good_hit = {"cipher": cipher, "key": key, "mode": "sub", "score": 50.0, "label": "planted_lp1"}
        vr_good = rr3.verify_round3_hit(good_hit, "stage_ca_word_parity", ctx)
        self.assertTrue(vr_good["verified"], f"Valid planted LP1 hit rejected: {vr_good}")

    def test_03_aggregate_fail_closed_controls_and_anomalies(self):
        from lp2_attack import run_round3 as rr3
        from lp2_attack.common import load_lp_context

        ctx = load_lp_context()

        def _mk(stage: str, valid: bool = True, status: str = "COMPLETED", hits: list | None = None):
            return {
                "stage": stage,
                "status": status,
                "controls": {"valid": valid, "positive_passed": valid, "negative_passed": valid, "details": {}},
                "trials": 100,
                "best_score": 0.0,
                "threshold": 10.0,
                "hits": hits or [],
                "findings": {},
                "elapsed_sec": 0.1,
            }

        bad_ctrl = {sid: _mk(sid, valid=(sid != "stage_ca_word_parity")) for sid in EXPECTED_STAGE_ORDER}
        agg_ctrl = rr3.aggregate_round3_reports(bad_ctrl, ctx=ctx)
        self.assertFalse(agg_ctrl["all_controls_valid"])
        self.assertEqual(agg_ctrl["overall_verdict"], "CONTROL_FAILURE")

        bogus_hit_reports = {sid: _mk(sid) for sid in EXPECTED_STAGE_ORDER}
        bogus_hit_reports["stage_ca_word_parity"] = _mk(
            "stage_ca_word_parity",
            valid=True,
            status="HIT",
            hits=[{"cipher": [(i * 7) % 29 for i in range(80)], "key": [0] * 80, "mode": "sub"}],
        )
        agg_anom = rr3.aggregate_round3_reports(bogus_hit_reports, ctx=ctx)
        self.assertEqual(agg_anom["overall_verdict"], "ANOMALIES_FOUND")
        self.assertGreaterEqual(len(agg_anom["anomalies"]), 1)

    def test_04_cli_report_only_and_summary_json(self):
        proc = subprocess.run(
            [sys.executable, "-m", "lp2_attack.run_round3", "--report-only"],
            cwd=str(CICADA_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, f"run_round3 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

        summary_path = CICADA_ROOT / "results" / "round3_summary.json"
        self.assertTrue(summary_path.is_file(), f"Missing {summary_path}")
        summary = _load_strict_json(summary_path)
        self.assertEqual(tuple(summary["stage_order"]), EXPECTED_STAGE_ORDER)
        self.assertTrue(summary["all_controls_valid"])
        self.assertEqual(summary["anomalies"], [])
        self.assertIn(summary["overall_verdict"], {"EXCLUSIONS_ONLY", "HIT_VERIFIED"})

        r1 = _load_strict_json(CICADA_ROOT / "results" / "final_summary.json")
        r2 = _load_strict_json(CICADA_ROOT / "results" / "round2_summary.json")
        self.assertEqual(
            int(summary["combined_round1_round2_round3_trials"]),
            int(r1["total_trials"]) + int(r2["total_trials"]) + int(summary["round3_total_trials"]),
        )
        self.assertIn("round1_summary", summary)
        self.assertIn("round2_summary", summary)


if __name__ == "__main__":
    unittest.main(verbosity=2)

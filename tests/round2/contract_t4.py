"""Contract tests for T4: Stage BC nonlinear/binary generators and PRNG state recovery."""

from __future__ import annotations

import ctypes
import json
import random
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestT4NonlinearPRNG(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_bc_nonlinear_prng as sbc
        return sbc

    def test_01_shared_lib_loads(self):
        so_path = (Path(__file__).resolve().parents[2] / "lp2_attack/libstage_bc.so")
        self.assertTrue(so_path.is_file())
        lib = ctypes.CDLL(str(so_path))
        self.assertIsNotNone(lib)

    def test_02_exact_prng_vectors_and_edge_cases(self):
        sbc = self._mod()
        self.assertEqual(
            sbc.glibc_random_stream(seed=1, n=5),
            [1804289383, 846930886, 1681692777, 1714636915, 1957747793],
        )
        self.assertEqual(
            sbc.java_random_next_int29(seed=0, n=10),
            [12, 18, 0, 4, 15, 16, 20, 15, 10, 20],
        )
        self.assertEqual(
            sbc.java_random_next_int29(seed=3301, n=10),
            [24, 3, 3, 13, 27, 4, 1, 22, 14, 22],
        )
        s1 = sbc.gf2_lfsr_stream(7, 0b1000011, 1, 25)
        self.assertEqual(len(s1), 25)
        self.assertTrue(all(0 <= x < 29 for x in s1))
        with self.assertRaises(ValueError):
            sbc.gf2_lfsr_stream(7, 0b1000011, 0, 10)
        b1 = sbc.bbs_stream(3301 * 761, 17, 20)
        self.assertEqual(len(b1), 20)
        self.assertTrue(all(0 <= x < 29 for x in b1))

    def test_03_java_lll_and_glibc_distinguisher(self):
        sbc = self._mod()
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context

        target_state = 0x123456789ABC
        outs = sbc.java_random_next_int29(raw_state48=target_state, n=20)
        rec = sbc.recover_java_random_state_lll(outs)
        self.assertTrue(rec["found"])
        self.assertEqual(rec["state48"], target_state)

        ctx = load_lp_context()
        base_plain = [r for w in ctx["plain_words"] for r in w]
        plain = (base_plain * 6)[:13500]
        rng = random.Random(2026)
        state_words = [rng.randrange(1 << 31) for _ in range(31)]
        key_raw = sbc.glibc_random_stream(state_words=state_words, n=14000)
        key = [x % 29 for x in key_raw]
        sim = rc.sim_keyskip(plain, key, seed=91)
        res = sbc.glibc_lag_distinguisher(sim["cipher"][:12956], sign="sub")
        self.assertGreaterEqual(res["z"], 2.0)

    def test_04_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_bc_nonlinear_prng.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_bc_nonlinear_prng")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 100000)
        for key in (
            "gf2_lfsr_sweep",
            "nonlinear_generators",
            "glibc_full_state_c24",
            "java_lll_c24",
            "c12_prng_sweeps",
            "mt19937_lag_audit",
        ):
            self.assertIn(key, rep["findings"])
        self.assertGreaterEqual(rep["findings"]["glibc_full_state_c24"]["power_at_5pct_fpr"], 0.70)


if __name__ == "__main__":
    unittest.main()

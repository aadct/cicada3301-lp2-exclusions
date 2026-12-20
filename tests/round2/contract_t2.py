"""Contract tests for T2: Stage BA alternative anti-doublet filters."""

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


class TestT2AltFilters(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_ba_alt_filters as sba
        return sba

    def test_01_shared_lib_loads(self):
        so_path = (Path(__file__).resolve().parents[2] / "lp2_attack/libstage_ba.so")
        self.assertTrue(so_path.is_file())
        lib = ctypes.CDLL(str(so_path))
        self.assertIsNotNone(lib)

    def test_02_v_delete_and_v_silent_beam_recovery(self):
        sba = self._mod()
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context

        ctx = load_lp_context()
        plain = [r for w in ctx["plain_words"] for r in w][:180]
        lm = rc.build_rune_lm(order=4)
        rng = random.Random(77)
        key = [rng.randrange(29) for _ in range(400)]
        wrong_key = [rng.randrange(29) for _ in range(400)]

        sim_del = rc.sim_v_delete(plain, key, delete_prob=0.187, seed=42)
        dec_ok = sba.decode_v_delete(sim_del["cipher"], key, lm=lm, beam_width=256)
        dec_bad = sba.decode_v_delete(sim_del["cipher"], wrong_key, lm=lm, beam_width=256)
        self.assertGreaterEqual(sba.lcs_ratio(dec_ok["plain_idx"], sim_del["survivor_plain"]), 0.80)
        self.assertGreater(dec_ok["score"], dec_bad["score"])

        plain_ws = []
        for i, r in enumerate(plain):
            plain_ws.append(r)
            if i % 5 == 4:
                plain_ws.append(29)
        key36 = [rng.randrange(36) for _ in range(500)]
        wrong_key36 = [rng.randrange(36) for _ in range(500)]
        sim_sil = rc.sim_v_silent(plain_ws, key36, mod=36, seed=42)
        sil_ok = sba.decode_v_silent(sim_sil["cipher"], key36, lm=lm, beam_width=256)
        sil_bad = sba.decode_v_silent(sim_sil["cipher"], wrong_key36, lm=lm, beam_width=256)
        self.assertGreaterEqual(sba.lcs_ratio(sil_ok["plain_idx"], sim_sil["printed_plain"]), 0.80)
        self.assertGreater(sil_ok["score"], sil_bad["score"])

    def test_03_c17_constructions_and_hygiene(self):
        sba = self._mod()
        rng = random.Random(99)
        plain = [rng.randrange(29) for _ in range(2000)]
        key = [rng.randrange(29) for _ in range(4000)]
        wrong_key = [rng.randrange(29) for _ in range(4000)]

        pairs = [
            (sba.sim_v_product, sba.oracle_decode_v_product),
            (sba.sim_v_prefix, sba.oracle_decode_v_prefix),
            (sba.sim_v_interval, sba.oracle_decode_v_interval),
        ]
        for sim_fn, oracle_fn in pairs:
            res = sim_fn(plain, key, seed=3301)
            c = res["cipher"]
            dbl = sum(1 for i in range(len(c) - 1) if c[i] == c[i + 1])
            self.assertLess(dbl / max(1, len(c) - 1), 0.018)
            rec_ok = oracle_fn(c, key, res["state"])
            rec_bad = oracle_fn(c, wrong_key, res["state"])
            self.assertGreaterEqual(sba.lcs_ratio(rec_ok, res["plain_ref"]), 0.80)
            self.assertLessEqual(sba.lcs_ratio(rec_bad, res["plain_ref"]), 0.25)

    def test_04_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_ba_alt_filters.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_ba_alt_filters")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 1000)
        for key in (
            "v_delete_controls",
            "v_silent_controls",
            "v_twolayer_c13_audit",
            "c17_constructions",
            "lp2_v_delete_sweep",
            "lp2_v_silent_sweep",
            "lp2_v_twolayer_sweep",
        ):
            self.assertIn(key, rep["findings"])


if __name__ == "__main__":
    unittest.main()

"""Contract tests for T3: Stage BB transposition, fake spaces, and 8 registers."""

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


class TestT3TranspositionRegisters(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_bb_transposition_registers as sbb
        return sbb

    def test_01_shared_lib_loads(self):
        so_path = (Path(__file__).resolve().parents[2] / "lp2_attack/libstage_bb.so")
        self.assertTrue(so_path.is_file())
        lib = ctypes.CDLL(str(so_path))
        self.assertIsNotNone(lib)

    def test_02_word_length_mi_and_transposition_roundtrip(self):
        sbb = self._mod()
        from lp2_attack.common import load_lp_context, ALL_LP2_SEGMENTS

        ctx = load_lp_context()
        corpus = ctx["corpus"]
        lp1_wl = [len(w.runes) for w in corpus.rune_words() if w.segment < 7]
        lp2_wl = [len(w.runes) for w in corpus.rune_words() if w.segment in ALL_LP2_SEGMENTS]

        r1 = sbb.word_length_mi(lp1_wl, n_perm=300, seed=3301)
        r2 = sbb.word_length_mi(lp2_wl, n_perm=300, seed=3301)
        self.assertGreater(r1["z"], 2.0)
        self.assertLess(r2["z"], 1.5)

        seq = list(range(100))
        for kind, param in (("columnar", 7), ("rail_fence", 4), ("block_reverse", 6)):
            enc = sbb.apply_transposition(seq, kind, param, inverse=False)
            dec = sbb.apply_transposition(enc, kind, param, inverse=True)
            self.assertEqual(dec, seq)

        # Regression (JUDGE_T3_A1): custom col_order when w >= n must not short-circuit to identity
        custom_enc = sbb.apply_transposition([10, 20, 30], "columnar", (3, [2, 0, 1]), inverse=False)
        self.assertEqual(custom_enc, [30, 10, 20])
        custom_dec = sbb.apply_transposition(custom_enc, "columnar", (3, [2, 0, 1]), inverse=True)
        self.assertEqual(custom_dec, [10, 20, 30])

    def test_03_orderfree_ioc_separation(self):
        sbb = self._mod()
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context

        # Regression (JUDGE_T3_A1): len(cipher) < 2 must raise ValueError cleanly
        with self.assertRaises(ValueError):
            sbb.score_orderfree_ioc([5], [1, 2])

        ctx = load_lp_context()
        plain = [r for w in ctx["plain_words"] for r in w][:400]
        # Transpose + arbitrary monoalphabetic re-lettering
        perm_plain = sbb.apply_transposition(plain, "columnar", 7, inverse=False)
        rng = random.Random(2026)
        sub_alpha = list(range(29))
        rng.shuffle(sub_alpha)
        relettered = [sub_alpha[x] for x in perm_plain]
        key = [rng.randrange(29) for _ in range(800)]
        sim = rc.sim_keyskip(relettered, key, seed=11)

        pos_res = sbb.score_orderfree_ioc(sim["cipher"], key, mode="sub", skip_variant="keyskip1")
        rand_cipher = [rng.randrange(29) for _ in range(len(sim["cipher"]))]
        neg_res = sbb.score_orderfree_ioc(rand_cipher, key, mode="sub", skip_variant="keyskip1")

        self.assertGreater(pos_res["ioc"], 0.050)
        self.assertGreater(pos_res["z"], 5.0)
        self.assertLess(neg_res["z"], 3.0)

    def test_04_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_bb_transposition_registers.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_bb_transposition_registers")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 5000)
        self.assertGreaterEqual(rep["best_score"], 5.30)
        for key in (
            "word_length_forensics",
            "orderfree_ioc_sweep",
            "transposition_sweep",
            "multi_register_panel",
        ):
            self.assertIn(key, rep["findings"])
        self.assertIn("best_paired_key_z", rep["findings"]["transposition_sweep"])


if __name__ == "__main__":
    unittest.main()

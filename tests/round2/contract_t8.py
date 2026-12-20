"""Contract tests for T8: Stage BG classical tails from MASTER_TRACKER.md."""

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


class TestT8ClassicalTails(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_bg_classical_tails as sbg
        return sbg

    def test_01_shared_lib_loads(self):
        so_path = (Path(__file__).resolve().parents[2] / "lp2_attack/libstage_bg.so")
        self.assertTrue(so_path.is_file())
        lib = ctypes.CDLL(str(so_path))
        self.assertIsNotNone(lib)

    def test_02_slipping_tabula_control(self):
        sbg = self._mod()
        from lp2_attack.common import load_lp_context

        ctx = load_lp_context()
        q = ctx["q"]
        plain = [r for w in ctx["plain_words"] for r in w]
        plain = (plain * 5)[:12956]
        rng = random.Random(3301)
        key_bytes = [rng.randrange(256) for _ in range(len(plain) + 600)]

        # 256 random permutations
        tabulas = []
        for _ in range(256):
            perm = list(range(29))
            rng.shuffle(perm)
            tabulas.append(perm)

        # Plant 3% slip cipher
        cipher_pos = []
        kp = 0
        for p in plain:
            if rng.random() < 0.03 and kp + 1 < len(key_bytes):
                kp += 1
            cipher_pos.append(tabulas[key_bytes[kp % len(key_bytes)]][p])
            kp += 1

        res_pos = sbg.score_slipping_tabula(cipher_pos, key_bytes, q, eps=0.03, max_slip=500)
        flat_cipher = [rng.randrange(29) for _ in range(len(cipher_pos))]
        res_neg = sbg.score_slipping_tabula(flat_cipher, key_bytes, q, eps=0.03, max_slip=500)

        self.assertGreaterEqual(res_pos["log_lr"], 30.0)
        self.assertLess(res_neg["log_lr"], 10.0)

    def test_03_homophonic_codebook_control(self):
        sbg = self._mod()
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context

        ctx = load_lp_context()
        plain = [r for w in ctx["plain_words"] for r in w]
        plain = (plain * 5)[:12956]
        rng = random.Random(42)
        # 2-to-1 homophonic mapping into 29-rune alphabet
        homo_cipher = [((2 * p + rng.randrange(2)) % 29) for p in plain]
        res_pos = sbg.test_homophonic_codebook(homo_cipher, n_null=100, seed=3301)

        rand_key = [rng.randrange(29) for _ in range(14000)]
        flat_null = rc.sim_keyskip(plain, rand_key, seed=77)["cipher"]
        res_neg = sbg.test_homophonic_codebook(flat_null, n_null=100, seed=3301)

        self.assertGreaterEqual(res_pos["z"], 5.0)
        self.assertLess(res_neg["z"], 4.0)

    def test_04_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_bg_classical_tails.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_bg_classical_tails")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 210000)
        for key in (
            "stage_w_slipping_tabulas",
            "stage_z_blocks_homophonic",
            "stage_aa_contexts_mixed",
            "stage_ak_line18_periods",
            "stage_v_quagmire_tails",
        ):
            self.assertIn(key, rep["findings"])
        v = rep["findings"]["stage_v_quagmire_tails"]
        self.assertEqual(v["open_hex_count"], 431)
        self.assertEqual(v["open_az_count"], 210568)


if __name__ == "__main__":
    unittest.main()

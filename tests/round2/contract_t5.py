"""Contract tests for T5: Stage BD blind running-key & key reuse in depth."""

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


class TestT5BlindRKDepth(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_bd_blind_rk_depth as sbd
        return sbd

    def test_01_shared_lib_loads(self):
        cpp_path = (Path(__file__).resolve().parents[2] / "lp2_attack/stage_bd_engine.cpp")
        so_path = (Path(__file__).resolve().parents[2] / "lp2_attack/libstage_bd.so")
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        lib = ctypes.CDLL(str(so_path))
        self.assertIsNotNone(lib)
        self.assertTrue(hasattr(lib, "c23_beam_decode"))
        self.assertTrue(hasattr(lib, "c26_depth_scan"))

    def test_02_c23_blind_running_key_controls(self):
        sbd = self._mod()
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context
        from tools.lpcore.gematria import ALTERNATE_SPELLINGS

        ctx = load_lp_context()
        words = ctx["plain_words"]
        plain = []
        word_ends = []
        for wr in words:
            for j, r in enumerate(wr):
                plain.append(r)
                word_ends.append(j == len(wr) - 1)
                if len(plain) >= 120:
                    break
            if len(plain) >= 120:
                break

        em_txt = (Path(__file__).resolve().parents[2] / "upstream/data/corpora/emerson_essays.txt").read_text(encoding="utf-8")
        key = []
        for ch in em_txt[2000:6000].upper():
            if ch in ALTERNATE_SPELLINGS:
                key.extend(ALTERNATE_SPELLINGS[ch])
            if len(key) >= 300:
                break

        lm = rc.build_rune_lm(order=4)
        c_none = [(p + k) % 29 for p, k in zip(plain, key[: len(plain)])]
        res_none = sbd.blind_decode_running_key(c_none, word_ends=word_ends, lm=lm, mode="none")
        acc_none = sum(a == b for a, b in zip(res_none["plain_idx"], plain)) / len(plain)
        self.assertGreaterEqual(acc_none, 0.55)

        sim_ks = rc.sim_keyskip(plain, key, seed=7)
        res_ks = sbd.blind_decode_running_key(
            sim_ks["cipher"], word_ends=word_ends[: len(sim_ks["cipher"])], lm=lm, mode="keyskip"
        )
        acc_ks = sum(a == b for a, b in zip(res_ks["plain_idx"], plain[: len(sim_ks["cipher"])])) / len(
            sim_ks["cipher"]
        )
        self.assertGreaterEqual(acc_ks, 0.45)

        rng = random.Random(3301)
        otp_cipher = [rng.randrange(29) for _ in range(len(plain))]
        res_otp = sbd.blind_decode_running_key(otp_cipher, word_ends=word_ends, lm=lm, mode="keyskip")
        self.assertGreater(res_ks["score"], res_otp["score"])

    def test_03_c26_depth_finder_planted_and_null(self):
        sbd = self._mod()
        from lp2_attack import round2_common as rc
        from tools.lpcore.gematria import ALTERNATE_SPELLINGS

        em_txt = (Path(__file__).resolve().parents[2] / "upstream/data/corpora/emerson_essays.txt").read_text(encoding="utf-8")
        stream = []
        for ch in em_txt.upper():
            if ch in ALTERNATE_SPELLINGS:
                stream.extend(ALTERNATE_SPELLINGS[ch])
            if len(stream) >= 14000:
                break
        plain_book = stream[:13500]
        rng = random.Random(55)
        key_null = [rng.randrange(29) for _ in range(14000)]
        sim_null = rc.sim_keyskip(plain_book, key_null, seed=55)
        claims_null = sbd.find_depth(sim_null["cipher"][:12956], min_len=150, mode="keyskip")
        self.assertEqual(claims_null, [])

        # Plant 600 key positions reused
        key_planted = list(key_null)
        key_planted[5000:5600] = key_planted[1000:1600]
        sim_pos = rc.sim_keyskip(plain_book, key_planted, seed=56)
        claims_pos = sbd.find_depth(sim_pos["cipher"][:12956], min_len=150, mode="keyskip")
        self.assertGreaterEqual(len(claims_pos), 1)
        # Check at least one claim matches planted region within +-20 runes
        k2c = sim_pos.get("key_to_cipher_pos") or {}
        if k2c:
            i_exp = k2c.get(1000, 970)
            j_exp = k2c.get(5000, 4850)
            self.assertTrue(
                any(abs(c["i"] - i_exp) <= 20 and abs(c["j"] - j_exp) <= 20 for c in claims_pos)
            )

    def test_04_c26_opposite_sign_rel1_control(self):
        sbd = self._mod()
        from tools.lpcore.gematria import ALTERNATE_SPELLINGS

        em_txt = (Path(__file__).resolve().parents[2] / "upstream/data/corpora/emerson_essays.txt").read_text(encoding="utf-8")
        stream = []
        for ch in em_txt.upper():
            if ch in ALTERNATE_SPELLINGS:
                stream.extend(ALTERNATE_SPELLINGS[ch])
            if len(stream) >= 6000:
                break
        xp1 = stream[:2000]
        xp2 = stream[3000:5000]
        xrng = random.Random(1301)
        xk1 = [xrng.randrange(29) for _ in range(2000)]
        xk2 = [xrng.randrange(29) for _ in range(2000)]
        xk2[800:1200] = xk1[500:900]
        xc1 = [(p + k) % 29 for p, k in zip(xp1, xk1)]
        xc2 = [(p - k) % 29 for p, k in zip(xp2, xk2)]
        claims = sbd.find_depth(
            xc1,
            cipher2=xc2,
            min_len=150,
            max_claims=5,
            mode="none",
            check_both_relations=True,
        )
        self.assertGreaterEqual(len(claims), 1)
        self.assertTrue(
            any(
                c.get("relation") == 1 and abs(c["i"] - 500) <= 50 and abs(c["j"] - 800) <= 50
                for c in claims
            ),
            msg=f"No matching relation==1 claim found in {claims}",
        )

    def test_05_report_json_contract(self):
        sbd = self._mod()
        from lp2_attack.common import validate_report_schema

        py_path = (Path(__file__).resolve().parents[2] / "lp2_attack/stage_bd_blind_rk_depth.py")
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_bd_blind_rk_depth.json")
        self.assertTrue(py_path.is_file())
        self.assertTrue(rpath.is_file())
        import os
        if os.environ.get("CICADA_CHECK_MTIME") == "1":
            self.assertGreaterEqual(
                rpath.stat().st_mtime,
                py_path.stat().st_mtime - 1.0,
                msg="stage_bd_blind_rk_depth.json is older than stage_bd_blind_rk_depth.py",
            )
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        json.dumps(rep, allow_nan=False)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_bd_blind_rk_depth")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 100)
        for key in (
            "c23_blind_controls",
            "c23_lp2_windows",
            "c26_depth_calibration",
            "c26_lp2_scan",
        ):
            self.assertIn(key, rep["findings"])
        cal = rep["findings"]["c26_depth_calibration"]
        self.assertLessEqual(cal["false_win_rate"], 0.05)
        self.assertLessEqual(cal["dual_false_win_rate"], 0.05)
        self.assertLessEqual(cal["none_false_win_rate"], 0.05)
        self.assertLessEqual(cal["none_dual_false_win_rate"], 0.05)
        self.assertIs(cal["mode_none_rel1_planted_hit_ok"], True)
        self.assertIs(cal["cross_pair_rel1_planted_hit_ok"], True)
        for cal_key, def_key in (
            ("threshold_keyskip", "keyskip"),
            ("threshold_keyskip_dual", "keyskip_dual"),
            ("threshold_none", "none"),
            ("threshold_none_dual", "none_dual"),
        ):
            self.assertLessEqual(
                abs(float(cal[cal_key]) - float(sbd.DEFAULT_THRESHOLDS[def_key])),
                1e-4,
                msg=f"DEFAULT_THRESHOLDS[{def_key!r}]={sbd.DEFAULT_THRESHOLDS[def_key]} != {cal_key}={cal[cal_key]}",
            )


if __name__ == "__main__":
    unittest.main()

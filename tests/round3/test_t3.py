"""Contract tests for T3: stage_cb_c26_upgraded (3-state SW / Pair-HMM)."""

from __future__ import annotations

import ast
import ctypes
import json
import random
import sys
import unittest
from pathlib import Path

CICADA_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(CICADA_ROOT), str(CICADA_ROOT / "upstream")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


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


def _emerson_runes(limit: int = 5000) -> list[int]:
    from tools.lpcore.gematria import ALTERNATE_SPELLINGS

    raw = (CICADA_ROOT / "upstream/data/corpora/emerson_essays.txt").read_text(encoding="utf-8")
    out: list[int] = []
    for ch in raw[2000:].upper():
        if ch in ALTERNATE_SPELLINGS:
            out.extend(ALTERNATE_SPELLINGS[ch])
        if len(out) >= limit:
            break
    return out[:limit]


class TestT3StageCBC26Upgraded(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_cb_c26_upgraded as scb
        return scb

    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_cb_c26_upgraded.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_cb_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_cb.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        self.assertTrue(hasattr(lib, "cb_c26_depth_scan"))

    def test_02_direct_planted_keyskip_vdelete_rel1_rev_and_null(self):
        from lp2_attack import round2_common as rc

        scb = self._mod()
        plain = _emerson_runes(4200)

        # (a) Null reuse-free book
        rng_n = random.Random(101)
        key_null = [rng_n.randrange(29) for _ in range(4600)]
        sim_null = rc.sim_keyskip(plain, key_null, seed=101)
        null_claims = scb.find_depth_upgraded(
            sim_null["cipher"][:3800], mode="keyskip", check_both_relations=True, min_len=150
        )
        self.assertEqual(null_claims, [], f"Expected [] on null book, got {null_claims}")

        # (b) Planted keyskip rel=0 (600-rune reuse)
        key_ks = list(key_null)
        key_ks[2400:3000] = key_ks[600:1200]
        sim_ks = rc.sim_keyskip(plain, key_ks, seed=102)
        k2c = sim_ks["key_to_cipher_pos"]
        k0 = next(k for k in range(600, 620) if k in k2c and (k + 1800) in k2c)
        i_exp, j_exp = k2c[k0], k2c[k0 + 1800]
        claims_ks = scb.find_depth_upgraded(
            sim_ks["cipher"][:3800], mode="keyskip", check_both_relations=False, min_len=150, threshold=0.0, max_claims=5
        )
        self.assertTrue(
            any(abs(c["i"] - i_exp) <= 50 and abs(c["j"] - j_exp) <= 50 for c in claims_ks),
            f"keyskip planted ({i_exp},{j_exp}) not localized in {claims_ks}",
        )

        # (c) Planted v_delete rel=0 (600-rune reuse)
        sim_vd = rc.sim_v_delete(plain, key_ks, seed=103)
        vk2c = {kp: cp for cp, kp in enumerate(sim_vd["key_positions"])}
        vk0 = next(k for k in range(600, 620) if k in vk2c and (k + 1800) in vk2c)
        vi_exp, vj_exp = vk2c[vk0], vk2c[vk0 + 1800]
        claims_vd = scb.find_depth_upgraded(
            sim_vd["cipher"][:3800], mode="v_delete", check_both_relations=False, min_len=150, threshold=0.0, max_claims=5
        )
        self.assertTrue(
            any(abs(c["i"] - vi_exp) <= 50 and abs(c["j"] - vj_exp) <= 50 for c in claims_vd),
            f"v_delete planted ({vi_exp},{vj_exp}) not localized in {claims_vd}",
        )

        # (d) Planted rel=1 (opposite signs: sub vs add)
        c_rel1 = [(p + k) % 29 for p, k in zip(plain[:2000], key_null[:2000])]
        c_rel1[1200:1800] = [(p - k) % 29 for p, k in zip(plain[1200:1800], key_null[300:900])]
        c_rel1[300:900] = [(p + k) % 29 for p, k in zip(plain[300:900], key_null[300:900])]
        claims_r1 = scb.find_depth_upgraded(
            c_rel1, mode="none", check_both_relations=True, min_len=150, threshold=0.0, max_claims=5
        )
        self.assertTrue(
            any(c.get("relation") == 1 and abs(c["i"] - 300) <= 50 and abs(c["j"] - 1200) <= 50 for c in claims_r1),
            f"rel=1 planted (300,1200) not localized in {claims_r1}",
        )

        # (e) Planted reversed reuse
        c_rev = [(p + k) % 29 for p, k in zip(plain[:2000], key_null[:2000])]
        c_rev[300:900] = [(p + k) % 29 for p, k in zip(plain[300:900], key_null[300:900])]
        c_rev[1200:1800] = list(
            reversed([(p + k) % 29 for p, k in zip(plain[1200:1800], key_null[300:900])])
        )
        claims_rev = scb.find_depth_upgraded(
            c_rev, mode="none", check_both_relations=True, check_reversed=True, min_len=150, threshold=0.0, max_claims=5
        )
        self.assertTrue(len(claims_rev) >= 1, "Expected reversed reuse detection")

    def test_03_report_calibration_and_lp2_scan(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_cb_c26_upgraded.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_cb_c26_upgraded")
        self.assertTrue(rep["controls"]["valid"])

        cal = rep["findings"]["calibration"]
        self.assertGreaterEqual(cal["n_null_books"], 20)
        self.assertGreaterEqual(cal["n_pos_keyskip"], 20)
        self.assertGreaterEqual(cal["n_pos_v_delete"], 20)
        self.assertLessEqual(cal["fpr_keyskip"], 0.05)
        self.assertLessEqual(cal["fpr_v_delete"], 0.05)
        self.assertLessEqual(cal["fpr_none"], 0.05)
        self.assertGreater(cal["keyskip_recall"], 0.30)
        self.assertGreater(cal["v_delete_recall"], 0.30)
        self.assertGreaterEqual(cal["none_recall"], 0.90)
        self.assertEqual(cal["round2_baseline_keyskip_recall"], 0.15)
        self.assertEqual(cal["round2_baseline_v_delete_recall"], 0.20)
        self.assertIsInstance(cal["target_recall_080_met"], bool)
        self.assertIsInstance(cal["honest_max_recall_summary"], str)
        self.assertTrue(cal["honest_max_recall_summary"].strip())

        lp2 = rep["findings"]["lp2_scan"]
        for k in ("fwd_keyskip", "fwd_v_delete", "fwd_none", "rev_keyskip", "rev_v_delete", "t7_cross_pairs", "total_claims"):
            self.assertIn(k, lp2, f"Missing lp2_scan.{k}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

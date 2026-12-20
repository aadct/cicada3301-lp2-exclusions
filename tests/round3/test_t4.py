"""Contract tests for T4: stage_cc_c23_multilang."""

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


def _lcs_ratio(a: list[int], b: list[int]) -> float:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    prev = [0] * (m + 1)
    for x in a:
        cur = [0] * (m + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[m] / max(n, m)


class TestT4StageCCC23Multilang(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_cc_c23_multilang as scc
        return scc

    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_cc_c23_multilang.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_cc_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_cc.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        self.assertTrue(hasattr(lib, "cc_c23_multilang_decode"))

    def test_02_six_corpora_present_and_disjoint(self):
        scc = self._mod()
        expected_langs = ("LATIN", "OLD_ENGLISH", "KJV", "GERMAN", "FRENCH", "ABJAD")
        self.assertEqual(tuple(scc.LANGUAGE_NAMES), expected_langs)
        corpora_dir = CICADA_ROOT / "data_round3" / "corpora"
        self.assertTrue(corpora_dir.is_dir(), f"Missing {corpora_dir}")
        info = scc.ensure_multilang_corpora(corpora_dir)
        for lang in expected_langs:
            self.assertIn(lang, info)
            self.assertGreaterEqual(info[lang]["train_runes"], 5000, f"{lang} train too small")
            self.assertGreaterEqual(info[lang]["holdout_runes"], 500, f"{lang} holdout too small")

    def test_03_direct_v_delete_and_v_silent_controls(self):
        from lp2_attack import round2_common as rc

        scc = self._mod()
        corpora = scc.ensure_multilang_corpora()
        rng = random.Random(3301)

        for lang in ("LATIN", "KJV", "ABJAD"):
            holdout = corpora[lang]["holdout_tokens"]
            plain = list(holdout[:80])
            key = list(holdout[150:320])

            # V-DELETE
            sim_vd = rc.sim_v_delete(plain, key, seed=42, mode="sub")
            c_vd = sim_vd["cipher"]
            otp_vd = [rng.randrange(29) for _ in c_vd]
            res_vd = scc.blind_decode_multilang(c_vd, lang, mode="v_delete", sign="sub", beam_width=256)
            res_otp_vd = scc.blind_decode_multilang(otp_vd, lang, mode="v_delete", sign="sub", beam_width=256)
            lcs_vd = _lcs_ratio(res_vd["plain_idx"], sim_vd["survivor_plain"])
            self.assertGreater(res_vd["score"], res_otp_vd["score"], f"{lang} v_delete score <= OTP")
            self.assertGreaterEqual(lcs_vd, 0.30, f"{lang} v_delete LCS={lcs_vd:.3f}")

            # V-SILENT (mod 36) with held-out running key
            sim_vs = rc.sim_v_silent(plain, key, mod=36, seed=43, mode="sub")
            c_vs = sim_vs["cipher"][:80]
            ref_vs = [r for r in sim_vs["printed_plain"][:80] if r < 29]
            otp_vs = [rng.randrange(29) for _ in c_vs]
            res_vs = scc.blind_decode_multilang(c_vs, lang, mode="v_silent", sign="sub", beam_width=256)
            res_otp_vs = scc.blind_decode_multilang(otp_vs, lang, mode="v_silent", sign="sub", beam_width=256)
            lcs_vs = _lcs_ratio(res_vs["plain_idx"], ref_vs)
            self.assertGreater(res_vs["score"], res_otp_vs["score"], f"{lang} v_silent score <= OTP")
            self.assertGreaterEqual(lcs_vs, 0.30, f"{lang} v_silent LCS={lcs_vs:.3f}")

    def test_04_report_strict_json_and_coverage(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_cc_c23_multilang.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_cc_c23_multilang")
        self.assertTrue(rep["controls"]["valid"])

        f = rep["findings"]
        expected_langs = ("LATIN", "OLD_ENGLISH", "KJV", "GERMAN", "FRENCH", "ABJAD")
        for lang in expected_langs:
            self.assertIn(lang, f["corpora_stats"])
            self.assertIn(lang, f["controls_by_language"])
            self.assertIn(lang, f["lp2_scan"])
            for mode in ("v_delete", "v_silent"):
                ctrl = f["controls_by_language"][lang][mode]
                self.assertGreater(ctrl["pos_score"], ctrl["null_score"], f"{lang}/{mode} ctrl failed")
                self.assertIn(mode, f["lp2_scan"][lang])


if __name__ == "__main__":
    unittest.main(verbosity=2)

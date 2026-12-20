"""Contract tests for T5: stage_cd_comm_targets."""

from __future__ import annotations

import ast
import ctypes
import json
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


class TestT5StageCDCommTargets(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_cd_comm_targets as scd
        return scd

    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_cd_comm_targets.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_cd_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_cd.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        self.assertTrue(hasattr(lib, "cd_mt19937_drift_score"))
        self.assertTrue(hasattr(lib, "cd_affine_lag_perms"))

    def test_02_seed_1288211095_coverage(self):
        from lp2_attack import round2_common as rc

        report_path = CICADA_ROOT / "results" / "stage_cd_comm_targets.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        s = rep["findings"]["seed_1288211095"]
        self.assertEqual(s["seed"], 1288211095)
        self.assertEqual(s["lp2_length"], 12956)
        for sign in ("sub", "add"):
            self.assertIn(sign, s["modes"])
            for mode in ("exact", "keyskip1", "keyskip2", "v_delete", "v_silent"):
                self.assertIn(mode, s["modes"][sign], f"Missing {sign}/{mode}")
        for reg in rc.REGISTER_NAMES:
            self.assertIn(reg, s["registers"], f"Missing register {reg}")
        self.assertIn("s2_010_window_check", s)

    def test_03_enlarged_initials_verification(self):
        report_path = CICADA_ROOT / "results" / "stage_cd_comm_targets.json"
        rep = _load_strict_json(report_path)
        ei = rep["findings"]["enlarged_initials"]
        self.assertEqual(
            ei["scan_verified_pages"],
            [0, 3, 3, 6, 8, 15, 23, 27, 33, 33, 39, 40, 54, 56, 57],
        )
        self.assertEqual(ei["lp2_positions_matched"], 13)
        self.assertEqual(ei["runes"], "ᛋᛚᛈᚪᛉᛚᚢᛗᛞᛝᛡᚠᚪᚫᛈ")
        for key in ("as_keys", "as_seeds", "as_session_delimiters"):
            self.assertIn(key, ei)
            self.assertTrue(bool(ei[key]), f"Empty enlarged_initials.{key}")

    def test_04_affine_rule_and_lags_and_controls(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_cd_comm_targets.json"
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_cd_comm_targets")
        self.assertTrue(rep["controls"]["valid"])
        self.assertTrue(rep["controls"].get("positive_passed"))
        self.assertTrue(rep["controls"].get("negative_passed"))

        aff = rep["findings"]["affine_rule_and_lags"]
        self.assertEqual(aff["rule_lag6_global"]["matches"], 482)
        self.assertEqual(aff["rule_lag6_global"]["total"], 12950)
        self.assertGreaterEqual(len(aff["by_page"]), 50)
        self.assertIn("by_section", aff)
        self.assertIn("by_word_parity", aff)
        for lag in ("3", "5", "6"):
            self.assertIn(lag, {str(k) for k in aff["lags_3_5_6"].keys()})


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Contract tests for T6: stage_ce_t7_at."""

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


class TestT6StageCET7AT(unittest.TestCase):
    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_ce_t7_at.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_ce_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_ce.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        self.assertTrue(hasattr(lib, "ce_sim_t7_models"))
        self.assertTrue(hasattr(lib, "ce_score_drift_batch"))

    def test_02_t7_models_and_observed_stats(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_ce_t7_at.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_ce_t7_at")
        self.assertTrue(rep["controls"]["valid"])
        self.assertTrue(rep["controls"].get("positive_passed"))
        self.assertTrue(rep["controls"].get("negative_passed"))

        obs = rep["findings"]["t7_observed"]
        self.assertEqual(obs["doublets"], 86)
        self.assertEqual(list(obs["gaps"]), [400, 712, 537])
        self.assertEqual(list(obs["span"]), [2739, 4388])
        self.assertLess(abs(float(obs["r1"]) - 0.38), 0.01)

        models = rep["findings"]["t7_models"]
        expected_models = (
            "M0_flat_iid",
            "M1_state_reset",
            "M2_two_mode_slip",
            "M3_parity_gated",
            "M4_vdelete_vsilent_f",
        )
        for m in expected_models:
            self.assertIn(m, models, f"Missing T7 model {m}")
            for field in (
                "mean_doublets",
                "mean_r1",
                "p_r1_ge_obs",
                "p_top3_ge_obs",
                "joint_tail_p",
                "log_lik",
                "aic",
                "bic",
            ):
                self.assertIn(field, models[m], f"Missing {m}.{field}")
        self.assertIn(rep["findings"]["best_t7_model"], expected_models)

    def test_03_stage_at_drift_8_sections(self):
        report_path = CICADA_ROOT / "results" / "stage_ce_t7_at.json"
        rep = _load_strict_json(report_path)
        at = rep["findings"]["stage_at_drift"]
        self.assertAlmostEqual(float(at["epsilon"]), 0.03, places=6)
        self.assertEqual(list(at["sections_tested"]), [7, 8, 9, 11, 12, 13, 14, 15])
        modes = list(at["modes_tested"])
        for m in ("keyskip_eps003", "v_delete", "v_silent"):
            self.assertIn(m, modes)
            self.assertGreater(int(at["trials_by_mode"][m]), 0)
        self.assertGreaterEqual(int(at["n_seeds"]), 24)
        self.assertIn("best_by_mode", at)
        self.assertIn("best_by_section", at)
        for sec in (7, 8, 9, 11, 12, 13, 14, 15):
            self.assertIn(str(sec), {str(k) for k in at["best_by_section"].keys()})


if __name__ == "__main__":
    unittest.main(verbosity=2)

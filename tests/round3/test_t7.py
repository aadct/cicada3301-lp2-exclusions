"""Contract tests for T7: stage_cf_ext_pads (DATA/560.13 and uncovered modes)."""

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


class TestT7StageCFExtPads(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_cf_ext_pads as scf
        return scf

    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_cf_ext_pads.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_cf_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_cf.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        for sym in (
            "cf_scan_pad_compositions",
            "cf_scan_pad_f_interrupter",
            "cf_scan_pad_v_delete",
            "cf_scan_pad_c17",
        ):
            self.assertTrue(hasattr(lib, sym), f"Missing C++ export {sym}")

    def test_02_direct_planted_all_6_modes(self):
        from lp2_attack import round2_common as rc
        from lp2_attack.common import load_lp_context
        from lp2_attack.stage_ba_alt_filters import sim_v_interval, sim_v_prefix, sim_v_product

        scf = self._mod()
        ctx = load_lp_context()
        plain = [r for w in ctx["plain_words"] for r in w][:120]

        rng = random.Random(3301)
        pad_size = 50000
        pad = bytearray(rng.randrange(256) for _ in range(pad_size))
        null_pad = bytes(rng.randrange(256) for _ in range(pad_size))
        off = 12345
        key_slice = [b % 29 for b in pad[off : off + 300]]

        # 1. Compositions (Atbash + Beaufort)
        c_comp = [(key_slice[i] - (28 - plain[i])) % 29 for i in range(len(plain))]
        # 2. F-interrupter (plaintext rune 0 left unencrypted, key does not advance)
        c_f = []
        kj = 0
        for p in plain:
            if p == 0:
                c_f.append(0)
            else:
                c_f.append((p + key_slice[kj]) % 29)
                kj += 1
        # 3. V-DELETE
        c_vd = rc.sim_v_delete(plain, key_slice, seed=7, mode="sub")["cipher"]
        # 4-6. C17 constructions
        c_vp = sim_v_product(plain, key_slice, seed=8)["cipher"]
        c_vx = sim_v_prefix(plain, key_slice, seed=9)["cipher"]
        c_vi = sim_v_interval(plain, key_slice, seed=10)["cipher"]

        cases = [
            ("compositions", c_comp),
            ("f_interrupters", c_f),
            ("v_delete", c_vd),
            ("c17_v_product", c_vp),
            ("c17_v_prefix", c_vx),
            ("c17_v_interval", c_vi),
        ]
        for mode_name, cipher in cases:
            res_pos = scf.scan_pad_buffer(cipher, bytes(pad), mode=mode_name, top_k=8)
            res_null = scf.scan_pad_buffer(cipher, null_pad, mode=mode_name, top_k=8)
            self.assertLessEqual(
                abs(int(res_pos["best_offset"]) - off),
                4,
                f"{mode_name} expected offset {off}, got {res_pos['best_offset']}",
            )
            self.assertGreater(
                float(res_pos["best_score"]),
                float(res_null["best_score"]),
                f"{mode_name} planted score <= null score",
            )

    def test_03_report_and_560_13_verification(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_cf_ext_pads.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_cf_ext_pads")
        self.assertIn(rep["status"], {"COMPLETED", "HIT", "SKIPPED"})
        self.assertTrue(rep["controls"]["valid"])
        self.assertTrue(rep["controls"].get("positive_passed"))
        self.assertTrue(rep["controls"].get("negative_passed"))

        pad_info = rep["findings"]["pad_info"]
        mode_results = rep["findings"]["mode_results"]
        expected_modes = (
            "compositions_atbash_beaufort_rev_not",
            "f_interrupters",
            "v_delete",
            "c17_v_product",
            "c17_v_prefix",
            "c17_v_interval",
        )
        for m in expected_modes:
            self.assertIn(m, mode_results, f"Missing mode_results.{m}")

        if pad_info.get("available") is True:
            self.assertEqual(
                pad_info["sha256"],
                "db79072ce580efa54acf5f31f3ef0eb00aef867871a051d04e27ee5e7fbc112f",
            )
            self.assertEqual(int(pad_info["size"]), 118818811)
            self.assertTrue(pad_info["sha256_verified"])
            for m in expected_modes:
                self.assertGreater(int(mode_results[m]["trials"]), 0, f"{m} trials must be > 0")


if __name__ == "__main__":
    unittest.main(verbosity=2)

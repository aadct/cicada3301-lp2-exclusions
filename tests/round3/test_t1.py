"""Contract tests for T1: lp2_attack.stage_c_common shared Round 3 utilities."""

from __future__ import annotations

import ast
import ctypes
import json
import sys
import tempfile
import unittest
from pathlib import Path

CICADA_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(CICADA_ROOT), str(CICADA_ROOT / "upstream")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _assert_no_forbidden_imports(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    forbidden = {"pytest", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden:
                    raise AssertionError(f"Forbidden import {alias.name!r} in {py_path}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in forbidden:
                raise AssertionError(f"Forbidden import from {node.module!r} in {py_path}")


class TestT1StageCCommon(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_c_common as scc
        return scc

    def test_01_no_forbidden_imports(self):
        path = CICADA_ROOT / "lp2_attack" / "stage_c_common.py"
        self.assertTrue(path.is_file(), f"Missing {path}")
        _assert_no_forbidden_imports(path)

    def test_02_constants_and_lp2_words_canonical(self):
        scc = self._mod()
        from lp2_attack.common import load_lp_context

        self.assertEqual(scc.LP2_CANONICAL_RUNE_COUNT, 12956)
        self.assertEqual(scc.LP2_CANONICAL_WORD_COUNT, 2896)
        self.assertEqual(
            list(scc.DUKOTAH_15_DROPCAP_PAGES),
            [0, 3, 3, 6, 8, 15, 23, 27, 33, 33, 39, 40, 54, 56, 57],
        )
        self.assertEqual(scc.DUKOTAH_15_DROPCAP_RUNES, "ᛋᛚᛈᚪᛉᛚᚢᛗᛞᛝᛡᚠᚪᚫᛈ")
        self.assertEqual(len(scc.DUKOTAH_13_LP2_DROPCAPS), 13)
        self.assertEqual(len(scc.DUKOTAH_15_DROPCAP_INDICES), 15)
        self.assertEqual(
            scc.DATA_560_13_SHA256,
            "db79072ce580efa54acf5f31f3ef0eb00aef867871a051d04e27ee5e7fbc112f",
        )
        self.assertEqual(scc.DATA_560_13_SIZE, 118818811)

        ctx = load_lp_context()
        words = scc.get_lp2_words(ctx)
        self.assertEqual(len(words), 2896)
        flat = [r for w in words for r in w["runes"]]
        self.assertEqual(len(flat), 12956)
        self.assertEqual(flat, ctx["lp2_all_runes"])

        required_keys = {
            "word_idx",
            "runes",
            "length",
            "rune_sum",
            "parity",
            "start_pos",
            "end_pos",
            "segment",
            "scan",
            "book_page",
            "paragraph",
            "clause",
            "line",
            "has_red_ink",
            "wraps_line",
        }
        red_true = 0
        pos = 0
        for idx, w in enumerate(words):
            self.assertTrue(required_keys.issubset(w.keys()), f"Missing keys at word {idx}")
            self.assertEqual(w["word_idx"], idx)
            self.assertEqual(w["length"], len(w["runes"]))
            self.assertEqual(w["rune_sum"], sum(w["runes"]))
            self.assertEqual(w["parity"], sum(w["runes"]) % 2)
            self.assertEqual(w["start_pos"], pos)
            self.assertEqual(w["end_pos"], pos + len(w["runes"]))
            self.assertEqual(w["book_page"], w["scan"] - 17)
            self.assertIsInstance(w["has_red_ink"], bool)
            self.assertIsInstance(w["wraps_line"], bool)
            if w["has_red_ink"]:
                red_true += 1
            pos += len(w["runes"])
        self.assertGreater(red_true, 0)

    def test_03_py27_mt19937_exact_vectors(self):
        scc = self._mod()
        expected = {
            0: (
                [3626764237, 1654615998, 3255389356, 3823568514, 1806341205],
                [24, 21, 12, 7, 14, 11, 22, 8, 13, 16],
            ),
            777: (
                [984982403, 1914885928, 1913820983, 4260128254, 1583117428],
                [6, 12, 10, 7, 9, 21, 26, 26, 18, 11],
            ),
            1288211095: (
                [345333752, 3084905893, 970283169, 3905986273, 2314148078],
                [2, 6, 15, 0, 25, 6, 12, 6, 26, 25],
            ),
        }
        for seed, (exp_i32, exp_r29) in expected.items():
            self.assertEqual(scc.py27_mt19937_genrand_int32(seed, 5), exp_i32)
            self.assertEqual(scc.py27_mt19937_stream(seed, 10, reducer="random29"), exp_r29)

        m29 = scc.py27_mt19937_stream(1288211095, 32, reducer="mod29")
        rr29 = scc.py27_mt19937_stream(1288211095, 32, reducer="randrange29")
        r36 = scc.py27_mt19937_stream(1288211095, 32, reducer="random36")
        self.assertTrue(len(m29) == 32 and all(0 <= x < 29 for x in m29))
        self.assertTrue(len(rr29) == 32 and all(0 <= x < 29 for x in rr29))
        self.assertTrue(len(r36) == 32 and all(0 <= x < 36 for x in r36))

    def test_04_strict_json_and_report_writer(self):
        scc = self._mod()
        base_report = {
            "stage": "stage_c_test",
            "status": "COMPLETED",
            "controls": {"valid": True, "positive_passed": True, "negative_passed": True, "details": {}},
            "trials": 10,
            "best_score": 1.25,
            "threshold": 5.0,
            "hits": [],
            "findings": {"ok": True, "nested": [1, 2.5]},
            "elapsed_sec": 0.01,
        }
        with tempfile.TemporaryDirectory() as td:
            out_path = scc.write_round3_report("stage_c_test", base_report, results_dir=td)
            self.assertTrue(out_path.is_file())
            loaded = scc.load_strict_json(out_path)
            self.assertEqual(loaded["stage"], "stage_c_test")

            for bad_val in (float("nan"), float("inf"), float("-inf")):
                bad = dict(base_report)
                bad["findings"] = {"nested": {"bad": bad_val}}
                with self.assertRaises(ValueError):
                    scc.write_round3_report("stage_c_bad", bad, results_dir=td)

            bad_file = Path(td) / "bad.json"
            bad_file.write_text('{"x": NaN}', encoding="utf-8")
            with self.assertRaises(ValueError):
                scc.load_strict_json(bad_file)

    def test_05_compile_round3_lib_werror(self):
        scc = self._mod()
        flags = tuple(scc.STRICT_CXX_FLAGS)
        for req in ("-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fopenmp"):
            self.assertIn(req, flags)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            good_cpp = td_path / "good.cpp"
            good_so = td_path / "libgood.so"
            good_cpp.write_text(
                '#include <omp.h>\n'
                'extern "C" int add_omp(int n) {\n'
                '    int total = 0;\n'
                '    #pragma omp parallel for reduction(+:total)\n'
                '    for (int i = 1; i <= n; ++i) total += i;\n'
                '    return total;\n'
                '}\n',
                encoding="utf-8",
            )
            built = scc.compile_round3_lib(good_cpp, good_so, force=True)
            self.assertTrue(Path(built).is_file())
            lib = ctypes.CDLL(str(built))
            lib.add_omp.argtypes = [ctypes.c_int]
            lib.add_omp.restype = ctypes.c_int
            self.assertEqual(lib.add_omp(10), 55)

            bad_cpp = td_path / "bad_warn.cpp"
            bad_so = td_path / "libbad.so"
            bad_cpp.write_text(
                'extern "C" int warn_fn() { int unused_var = 42; return 1; }\n',
                encoding="utf-8",
            )
            with self.assertRaises(Exception):
                scc.compile_round3_lib(bad_cpp, bad_so, force=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

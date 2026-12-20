"""Contract tests for T2: stage_ca_word_parity."""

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


class TestT2StageCAWordParity(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_ca_word_parity as sca
        return sca

    def test_01_no_forbidden_imports_and_so_loads(self):
        py_path = CICADA_ROOT / "lp2_attack" / "stage_ca_word_parity.py"
        cpp_path = CICADA_ROOT / "lp2_attack" / "stage_ca_engine.cpp"
        so_path = CICADA_ROOT / "lp2_attack" / "libstage_ca.so"
        self.assertTrue(py_path.is_file())
        self.assertTrue(cpp_path.is_file())
        self.assertTrue(so_path.is_file())
        self.assertGreaterEqual(so_path.stat().st_mtime, cpp_path.stat().st_mtime - 1.0)
        _assert_no_forbidden_imports(py_path)
        lib = ctypes.CDLL(str(so_path))
        for sym in ("ca_eval_lag_parity_perms", "ca_eval_first_rune_perms", "ca_attack_even_period5"):
            self.assertTrue(hasattr(lib, sym), f"Missing C++ export {sym}")

    def test_02_exact_hemiize_reproduction(self):
        from lp2_attack.stage_c_common import get_lp2_words

        sca = self._mod()
        words = get_lp2_words()
        eff = sca.measure_word_parity_effects(words)

        lag5 = eff["lag5_parity"]
        self.assertEqual(lag5["even_equal"], 73)
        self.assertEqual(lag5["even_total"], 1054)
        self.assertEqual(lag5["odd_equal"], 31)
        self.assertEqual(lag5["odd_total"], 1051)
        self.assertAlmostEqual(lag5["even_rate"], 73 / 1054, places=5)
        self.assertAlmostEqual(lag5["odd_rate"], 31 / 1051, places=5)

        fr = eff["first_rune_avoidance"]["within_segment"]
        self.assertEqual(fr["rd_le_24"]["matches"], 2)
        self.assertEqual(fr["rd_le_24"]["total"], 541)
        self.assertEqual(fr["dw_le_5"]["matches"], 2)
        self.assertEqual(fr["dw_le_5"]["total"], 522)
        self.assertGreaterEqual(fr["rd_25_to_40"]["matches"], 10)
        self.assertIn("cliff_p_value", fr)
        self.assertIn("full_lp2", eff["first_rune_avoidance"])
        self.assertIn("even_contrast", eff["first_rune_avoidance"])

    def test_03_planted_and_null_direct(self):
        from lp2_attack.common import load_lp_context
        from lp2_attack.stage_c_common import get_lp2_words

        sca = self._mod()
        ctx = load_lp_context()
        base_words = get_lp2_words(ctx)

        # Planted period-5 Vigenere on even-sum words from LP1 plaintext words
        rng = random.Random(2026)
        key5 = [3, 17, 9, 25, 11]
        plain_words = [w for w in ctx["plain_words"] if len(w) >= 2]
        planted_words = []
        pos = 0
        for idx in range(400):
            pw = list(plain_words[idx % len(plain_words)])
            cand = [(r + key5[j % 5]) % 29 for j, r in enumerate(pw)]
            if sum(cand) % 2 == 0:
                c = cand
            else:
                # Odd ciphertext word rejection: enforce odd sum(c) and avoid matching 1st rune of recent same-len odd words within 24 runes
                c = [rng.randrange(29) for _ in pw]
                if sum(c) % 2 == 0:
                    c[-1] = (c[-1] + 1) % 29 if c[-1] < 28 else c[-1] - 1
                for _attempt in range(29):
                    bad = False
                    for prev in reversed(planted_words):
                        if pos - prev["start_pos"] > 24:
                            break
                        if prev["parity"] == 1 and prev["length"] == len(c) and prev["runes"][0] == c[0]:
                            bad = True
                            break
                    if not bad:
                        break
                    c[0] = (c[0] + 1) % 29
                    if sum(c) % 2 == 0:
                        c[-1] = (c[-1] + 1) % 29 if c[-1] < 28 else c[-1] - 1
            planted_words.append(
                {
                    "word_idx": idx,
                    "runes": c,
                    "length": len(c),
                    "rune_sum": sum(c),
                    "parity": sum(c) % 2,
                    "start_pos": pos,
                    "end_pos": pos + len(c),
                    "segment": 7,
                    "scan": 17,
                    "book_page": 0,
                    "paragraph": 0,
                    "clause": 0,
                    "line": 0,
                    "has_red_ink": False,
                    "wraps_line": False,
                }
            )
            pos += len(c)

        eff_pos = sca.measure_word_parity_effects(planted_words)
        self.assertLessEqual(eff_pos["first_rune_avoidance"]["within_segment"]["rd_le_24"]["matches"], 2)

        atk_pos = sca.run_parity_gated_attacks(planted_words, ctx=ctx, quick=True)
        self.assertIn("even_period5", atk_pos)
        self.assertIn("odd_rejection", atk_pos)

        # Synthetic null (random anti-doublet words matching base lengths)
        null_words = []
        pos = 0
        prev_r = -1
        for w in base_words[:400]:
            c = []
            for _ in range(w["length"]):
                r = rng.randrange(29)
                if r == prev_r and rng.random() >= 0.19:
                    r = (r + 1 + rng.randrange(28)) % 29
                c.append(r)
                prev_r = r
            null_words.append(dict(w, runes=c, rune_sum=sum(c), parity=sum(c) % 2, start_pos=pos, end_pos=pos + len(c)))
            pos += len(c)
        atk_null = sca.run_parity_gated_attacks(null_words, ctx=ctx, quick=True)
        self.assertGreater(
            atk_pos["even_period5"]["vigenere"]["best_score"],
            atk_null["even_period5"]["vigenere"]["best_score"],
        )

    def test_04_report_schema_strict_nulls_correlations(self):
        from lp2_attack.common import validate_report_schema

        report_path = CICADA_ROOT / "results" / "stage_ca_word_parity.json"
        self.assertTrue(report_path.is_file(), f"Missing {report_path}")
        rep = _load_strict_json(report_path)
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_ca_word_parity")
        self.assertTrue(rep["controls"]["valid"])
        self.assertTrue(rep["controls"].get("positive_passed"))
        self.assertTrue(rep["controls"].get("negative_passed"))

        f = rep["findings"]
        self.assertEqual(f["word_count"], 2896)
        self.assertEqual(f["rune_count"], 12956)

        nulls = f["strict_nulls"]
        self.assertGreaterEqual(nulls["n_perms"], 10000)
        for k in (
            "space_shift",
            "within_word_shuffle",
            "within_word_shuffle_antidoublet",
            "alphabet_relabel",
            "word_order_shuffle",
            "look_elsewhere_lags_1_8_mod_2_29",
        ):
            self.assertIn(k, nulls, f"Missing strict_nulls.{k}")

        corr = f["correlations"]
        for k in ("by_section", "red_ink", "line_boundaries", "t7_region", "lags_3_5_6"):
            self.assertIn(k, corr, f"Missing correlations.{k}")
        self.assertIn("14", {str(sec) for sec in corr["by_section"].keys()})

        atk = f["attacks"]
        for k in ("vigenere", "affine", "quagmire_sa", "adjacent_shared_key"):
            self.assertIn(k, atk["even_period5"])
        for k in ("model_fit", "inversion_sweep"):
            self.assertIn(k, atk["odd_rejection"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Contract tests for T1: lp2_attack.round2_common shared core."""

from __future__ import annotations

from pathlib import Path
import random
import sys
import unittest

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestT1Round2Common(unittest.TestCase):
    def _mod(self):
        from lp2_attack import round2_common as rc
        return rc

    def test_01_05_magic_square_and_cuneiform(self):
        rc = self._mod()
        sq = rc.extract_05_magic_square()
        self.assertEqual(sq["first_eoi_offset"], 336351)
        self.assertEqual(sq["trailing_bytes"], 336713)
        self.assertEqual(sq["magic_sum"], 1033)
        self.assertTrue(sq["all_rows_equal_1033"])
        self.assertTrue(sq["all_cols_equal_1033"])
        self.assertTrue(sq["reversed_jpeg_exact_match"])
        self.assertEqual(len(sq["rows"]), 5)
        self.assertTrue(all(len(r) == 5 for r in sq["rows"]))
        self.assertEqual(sum(sq["rows"][0]), 1033)
        self.assertIsNotNone(rc.SCAN50_CUNEIFORM)

    def test_02_pgp_and_seed_corpus(self):
        rc = self._mod()
        msgs = rc.extract_local_pgp_messages()
        self.assertGreaterEqual(len(msgs), 14)
        for m in msgs:
            for k in ("id", "source_file", "line_start", "raw_block", "body", "hash_header"):
                self.assertIn(k, m)
        seeds = rc.build_extended_seed_corpus()
        self.assertGreaterEqual(len(seeds), 250)
        self.assertEqual(len(seeds), len(set(seeds)))
        for token in ("3301", "1033", "DIVINITY", "FIRFUMFERENFE", "CIRCUMFERENCE"):
            self.assertIn(token, seeds)

    def test_03_lp2_positions_exact(self):
        rc = self._mod()
        pos = rc.get_lp2_rune_positions()
        self.assertEqual(len(pos["rune"]), 12956)
        self.assertEqual(len(pos["scan"]), 12956)
        self.assertEqual(len(pos["doublet_positions"]), 86)
        self.assertEqual(pos["scan"][2739], 28)
        self.assertEqual(pos["scan"][9877], 58)
        self.assertEqual(pos["rune"][9877], 23)

    def test_04_registers_and_lm_separation(self):
        rc = self._mod()
        from lp2_attack.common import load_lp_context
        from tools.lpcore.gematria import runes_to_indices, ALTERNATE_SPELLINGS

        self.assertEqual(
            tuple(rc.REGISTER_NAMES),
            (
                "EN_RUNEGLISH",
                "EN_MODERN",
                "EN_REVERSED",
                "OLD_ENGLISH",
                "LATIN",
                "GERMAN",
                "FRENCH",
                "ABJAD_CONSONANT",
            ),
        )
        for name in rc.REGISTER_NAMES:
            prof = rc.REGISTER_PROFILES[name]
            self.assertEqual(len(prof), 29)
            self.assertAlmostEqual(sum(prof), 1.0, places=5)

        ctx = load_lp_context()
        lp1_runes = [r for w in ctx["plain_words"] for r in w][:300]
        rng = random.Random(3301)
        rand_runes = [rng.randrange(29) for _ in range(300)]

        self.assertGreater(
            rc.score_register_llr(lp1_runes, "EN_RUNEGLISH"),
            rc.score_register_llr(rand_runes, "EN_RUNEGLISH"),
        )
        self.assertGreater(
            rc.score_register_llr(lp1_runes[::-1], "EN_REVERSED"),
            rc.score_register_llr(rand_runes, "EN_REVERSED"),
        )

        # Deor Old English check
        from pathlib import Path
        deor_txt = (Path(__file__).resolve().parents[2] / "upstream/data/corpora/deor_poem.txt").read_text(encoding="utf-8")
        oe_idx = []
        for ch in deor_txt.upper():
            if ch in ALTERNATE_SPELLINGS:
                oe_idx.extend(ALTERNATE_SPELLINGS[ch])
            if len(oe_idx) >= 300:
                break
        self.assertGreater(
            rc.score_register_llr(oe_idx[:300], "OLD_ENGLISH"),
            rc.score_register_llr(rand_runes, "OLD_ENGLISH"),
        )

        lm = rc.build_rune_lm(order=4)
        self.assertGreater(rc.score_lm_sequence(lm, lp1_runes), rc.score_lm_sequence(lm, rand_runes))

    def test_05_filter_simulators(self):
        rc = self._mod()
        from lp2_attack.common import load_lp_context
        ctx = load_lp_context()
        plain = [r for w in ctx["plain_words"] for r in w][:600]
        rng = random.Random(12345)
        key = [rng.randrange(29) for _ in range(1200)]

        for fn in (rc.sim_keyskip, rc.sim_v_delete, rc.sim_v_twolayer):
            res = fn(plain, key, seed=3301)
            c = res["cipher"]
            self.assertGreater(len(c), 100)
            doublets = sum(1 for i in range(len(c) - 1) if c[i] == c[i + 1])
            self.assertLess(doublets / max(1, len(c) - 1), 0.018)

        plain_ws = []
        for i, r in enumerate(plain):
            plain_ws.append(r)
            if i % 5 == 4:
                plain_ws.append(29)
        key36 = [rng.randrange(36) for _ in range(1200)]
        res_s = rc.sim_v_silent(plain_ws, key36, mod=36, seed=3301)
        cs = res_s["cipher"]
        self.assertTrue(all(0 <= x < 29 for x in cs))
        self.assertGreater(len(cs), 100)


if __name__ == "__main__":
    unittest.main()

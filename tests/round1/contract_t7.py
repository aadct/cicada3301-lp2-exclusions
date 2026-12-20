"""Contract tests for T7: LP1 circumference/divinity hints & Stage AT hash/PRNG chains."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
RESULTS = ROOT / "results" / "stage_at_hints_prng.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT7StageATHints(unittest.TestCase):
    def test_shed_page_border(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_at_hints_prng

        sample = "ᚠᚢᚦᚩ/\nᚱᚳᚷᚹ/\nᚻᚾᛁᛄ/\nᛇᛈᛉᛋ"
        interior = stage_at_hints_prng.shed_page_border(sample)
        self.assertEqual(interior, [5, 6, 9, 10])

    def test_hash_chain_and_prng_streams(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_at_hints_prng

        s_cnt = stage_at_hints_prng.hash_chain_stream(b"DIVINITY", "sha512", 64, mode="counter")
        s_cnt2 = stage_at_hints_prng.hash_chain_stream(b"DIVINITY", "sha512", 64, mode="counter")
        s_itr = stage_at_hints_prng.hash_chain_stream(b"DIVINITY", "sha512", 64, mode="iterated")
        s_kec = stage_at_hints_prng.hash_chain_stream(b"DIVINITY", "keccak_512", 64, mode="counter")

        self.assertEqual(s_cnt, s_cnt2)
        self.assertEqual(len(s_cnt), 64)
        self.assertTrue(all(0 <= x < 29 for x in s_cnt))
        self.assertNotEqual(s_cnt, s_itr)
        self.assertNotEqual(s_cnt, s_kec)

        for algo in ("mt19937", "glibc_lcg", "xorshift64", "rc4"):
            p1 = stage_at_hints_prng.prng_stream(3301, algo, 64)
            p2 = stage_at_hints_prng.prng_stream(3301, algo, 64)
            self.assertEqual(p1, p2)
            self.assertEqual(len(p1), 64)
            self.assertTrue(all(0 <= x < 29 for x in p1))

    def test_persisted_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        f = rep["findings"]
        self.assertGreaterEqual(f["circumference_divinity"]["two_layer_trials"], 50)
        self.assertGreaterEqual(f["stage_at"]["seed_count"], 20)
        self.assertGreaterEqual(f["stage_at"]["hash_chain_trials"], 100)
        self.assertGreaterEqual(f["stage_at"]["prng_trials"], 100)


if __name__ == "__main__":
    unittest.main()

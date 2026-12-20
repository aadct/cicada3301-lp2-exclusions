"""Contract tests for T2: Stage AL C++/OpenMP exact forward LFSR HMM."""

from __future__ import annotations

import json
import math
import random
import sys
import unittest
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
RESULTS = ROOT / "results" / "stage_al_lfsr.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _naive_recurrence_log_lr(cipher: list[int], taps: tuple[int, ...], q: list[float], mode: str) -> float:
    """Independent brute-force enumeration of all 29^m initial key states (eps = 0)."""
    m = len(taps)
    n_states = 29 ** m
    total_lr = 0.0
    for init in product(range(29), repeat=m):
        state = list(init)
        lr = 1.0
        for t, c in enumerate(cipher):
            if t < m:
                k = state[t]
            else:
                k = sum(a * state[-1 - j] for j, a in enumerate(taps)) % 29
                state.append(k)
            p = (c - k) % 29 if mode == "sub" else (k - c) % 29
            lr *= 29.0 * q[p]
        total_lr += lr
    return math.log(total_lr / n_states)


class TestT2StageAL(unittest.TestCase):
    def test_cpp_and_shared_lib_exist(self) -> None:
        self.assertTrue((ROOT / "lp2_attack" / "stage_al_engine.cpp").is_file())
        self.assertTrue((ROOT / "lp2_attack" / "libstage_al.so").is_file())

    def test_exact_match_against_bruteforce_orders_1_to_3(self) -> None:
        _ensure_paths()
        from lp2_attack import common, stage_al_lfsr

        ctx = common.load_lp_context()
        q = ctx["q"]
        rng = random.Random(42)
        cipher = [rng.randrange(29) for _ in range(24)]

        for taps in ((7,), (3, 5), (2, 11, 17)):
            for mode in ("sub", "beaufort"):
                expected = _naive_recurrence_log_lr(cipher, taps, q, mode)
                res = stage_al_lfsr.score_recurrence(cipher, taps, q, mode=mode, eps=0.0, early_stop=False)
                self.assertAlmostEqual(
                    res["log_lr"],
                    expected,
                    delta=1e-4,
                    msg=f"Mismatch for taps={taps}, mode={mode}: got {res['log_lr']} vs {expected}",
                )

    def test_positive_and_negative_controls(self) -> None:
        _ensure_paths()
        from lp2_attack import common, stage_al_lfsr

        ctx = common.load_lp_context()
        q = ctx["q"]
        plain = [r for w in ctx["plain_words"] for r in w][:400]
        taps = (5, 13, 19)

        # Planted order-3 LFSR with 3% feedback re-key and 1% key slip
        rng = random.Random(3301)
        state = [3, 11, 23]
        cipher = []
        for i, p in enumerate(plain):
            if i >= 3:
                nxt = (taps[0] * state[-1] + taps[1] * state[-2] + taps[2] * state[-3]) % 29
                if rng.random() < 0.03:
                    nxt = rng.randrange(29)
                state.append(nxt)
            k = state[-1] if i >= 3 else state[i]
            if rng.random() < 0.01:
                nxt2 = (taps[0] * state[-1] + taps[1] * state[-2] + taps[2] * state[-3]) % 29
                state.append(nxt2)
                k = nxt2
            cipher.append((p + k) % 29)

        pos = stage_al_lfsr.score_recurrence(cipher, taps, q, mode="sub", eps=0.03, early_stop=True)
        self.assertEqual(pos["decision"], "FIRE")
        self.assertGreaterEqual(pos["max_log_lr"], 30.0)

        null_cipher = [rng.randrange(29) for _ in range(600)]
        neg = stage_al_lfsr.score_recurrence(null_cipher, taps, q, mode="sub", eps=0.03, early_stop=True)
        self.assertEqual(neg["decision"], "EXCLUDE")
        self.assertLessEqual(neg["log_lr"], -10.0)

    def test_persisted_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 47000)
        f = rep["findings"]
        self.assertEqual(f["order_1_taps"], 28)
        self.assertEqual(f["order_2_taps"], 812)
        self.assertEqual(f["order_3_taps"], 23548)
        self.assertEqual(set(f["sections_tested"]), {7, 8, 9, 11, 12, 13, 14, 15})
        self.assertEqual(f["modes"], ["sub", "beaufort"])
        self.assertLess(f["exact_check_max_err"], 1e-4)


if __name__ == "__main__":
    unittest.main()

"""Stage AL: Exact C++/OpenMP forward HMM sweep over mod-29 linear recurrences (orders 1-3)."""

from __future__ import annotations

import ctypes
import math
import random
import time
from collections.abc import Sequence
from itertools import product
from pathlib import Path
from typing import Any

from . import common

_LIB_PATH = Path(__file__).resolve().parent / "libstage_al.so"
_MODES = {"sub": 0, "beaufort": 1, "add": 2}
_MODE_NAMES = {0: "sub", 1: "beaufort", 2: "add"}
_DECISION_NAMES = {0: "INCONCLUSIVE", 1: "FIRE", -1: "EXCLUDE"}


class _CandidateResult(ctypes.Structure):
    _fields_ = [
        ("section_idx", ctypes.c_int),
        ("order", ctypes.c_int),
        ("a1", ctypes.c_int),
        ("a2", ctypes.c_int),
        ("a3", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("decision", ctypes.c_int),
        ("runes_used", ctypes.c_int),
        ("reverified", ctypes.c_int),
        ("log_lr", ctypes.c_double),
        ("max_log_lr", ctypes.c_double),
    ]


class _SweepSummary(ctypes.Structure):
    _fields_ = [
        ("total_trials", ctypes.c_int),
        ("fire_count", ctypes.c_int),
        ("exclude_count", ctypes.c_int),
        ("inconclusive_count", ctypes.c_int),
        ("double_rechecked_count", ctypes.c_int),
        ("best_log_lr", ctypes.c_double),
        ("best_max_log_lr", ctypes.c_double),
        ("runes_used_by_order", ctypes.c_longlong * 4),
        ("total_runes_by_order", ctypes.c_longlong * 4),
        ("n_candidates_returned", ctypes.c_int),
    ]


def _load_lib() -> ctypes.CDLL:
    if not _LIB_PATH.is_file():
        raise FileNotFoundError(f"Missing compiled shared library: {_LIB_PATH}")
    lib = ctypes.CDLL(str(_LIB_PATH))

    lib.score_recurrence_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),     # cipher
        ctypes.c_int,                     # len
        ctypes.POINTER(ctypes.c_int),     # taps
        ctypes.c_int,                     # order
        ctypes.POINTER(ctypes.c_double),  # q
        ctypes.c_int,                     # mode
        ctypes.c_double,                  # eps
        ctypes.c_int,                     # early_stop
        ctypes.c_int,                     # use_double
        ctypes.c_double,                  # fire_thresh
        ctypes.c_double,                  # exclude_thresh
        ctypes.POINTER(ctypes.c_double),  # out_log_lr
        ctypes.POINTER(ctypes.c_double),  # out_max_log_lr
        ctypes.POINTER(ctypes.c_int),     # out_decision
        ctypes.POINTER(ctypes.c_int),     # out_runes_used
    ]
    lib.score_recurrence_c.restype = ctypes.c_int

    lib.sweep_recurrences_c.argtypes = [
        ctypes.c_int,                           # n_sections
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),  # sections
        ctypes.POINTER(ctypes.c_int),           # section_lens
        ctypes.POINTER(ctypes.c_int),           # orders
        ctypes.POINTER(ctypes.c_int),           # taps_flat
        ctypes.c_int,                           # n_taps
        ctypes.POINTER(ctypes.c_int),           # modes
        ctypes.c_int,                           # n_modes
        ctypes.POINTER(ctypes.c_double),        # q
        ctypes.c_double,                        # eps
        ctypes.c_double,                        # fire_thresh
        ctypes.c_double,                        # exclude_thresh
        ctypes.c_double,                        # double_recheck_thresh
        ctypes.c_int,                           # early_stop
        ctypes.POINTER(_CandidateResult),       # out_candidates
        ctypes.c_int,                           # max_candidates
        ctypes.POINTER(_SweepSummary),          # out_summary
    ]
    lib.sweep_recurrences_c.restype = ctypes.c_int
    return lib


_LIB = _load_lib()


def score_recurrence(
    cipher: Sequence[int],
    taps: Sequence[int],
    q: Sequence[float],
    mode: str = "sub",
    eps: float = 0.03,
    early_stop: bool = True,
) -> dict[str, Any]:
    """Compute exact forward-HMM log likelihood ratio for a mod-29 linear recurrence."""
    if mode not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {tuple(_MODES)}")
    order = len(taps)
    if order not in (1, 2, 3):
        raise ValueError(f"Unsupported recurrence order {order}; expected 1, 2, or 3")
    if len(q) != 29:
        raise ValueError(f"q must have length 29, got {len(q)}")
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"eps must be in [0, 1), got {eps}")

    taps_norm = [int(a) % 29 for a in taps]
    if taps_norm[-1] == 0:
        raise ValueError(f"Leading tap a_m must be nonzero mod 29, got {taps}")

    n_cipher = len(cipher)
    cipher_arr = (ctypes.c_int * max(1, n_cipher))(*(int(c) % 29 for c in cipher))
    taps_arr = (ctypes.c_int * order)(*taps_norm)
    q_arr = (ctypes.c_double * 29)(*(float(x) for x in q))

    out_log_lr = ctypes.c_double(0.0)
    out_max_log_lr = ctypes.c_double(0.0)
    out_decision = ctypes.c_int(0)
    out_runes_used = ctypes.c_int(0)

    rc = _LIB.score_recurrence_c(
        cipher_arr,
        n_cipher,
        taps_arr,
        order,
        q_arr,
        _MODES[mode],
        float(eps),
        1 if early_stop else 0,
        1,  # double precision for single-call API accuracy
        30.0,
        -10.0,
        ctypes.byref(out_log_lr),
        ctypes.byref(out_max_log_lr),
        ctypes.byref(out_decision),
        ctypes.byref(out_runes_used),
    )
    if rc != 0:
        raise RuntimeError(f"score_recurrence_c failed with code {rc}")

    return {
        "log_lr": float(out_log_lr.value),
        "max_log_lr": float(out_max_log_lr.value),
        "decision": _DECISION_NAMES[int(out_decision.value)],
        "runes_used": int(out_runes_used.value),
    }


def _naive_recurrence_log_lr(
    cipher: Sequence[int],
    taps: tuple[int, ...],
    q: Sequence[float],
    mode: str,
) -> float:
    """Reference 29^m initial-state brute-force enumeration at eps=0."""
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


def _viterbi_decode_key(
    cipher: Sequence[int],
    taps: tuple[int, ...],
    q: Sequence[float],
    mode: str,
    eps: float,
) -> list[int]:
    """Decode MAP key sequence for a fired LFSR candidate using log-space Viterbi."""
    m = len(taps)
    n_states = 29 ** m
    if len(cipher) <= m:
        return [0] * len(cipher)

    log_emit = [
        [math.log(29.0 * q[(c - k) % 29 if mode == "sub" else (k - c) % 29]) for k in range(29)]
        for c in range(29)
    ]
    log_keep = math.log(1.0 - eps + eps / 29.0)
    log_rekey = math.log(eps / 29.0) if eps > 0.0 else -1e30

    dp = [0.0] * n_states
    for s in range(n_states):
        ks = []
        tmp = s
        for _ in range(m):
            ks.append(tmp % 29)
            tmp //= 29
        ks.reverse()
        dp[s] = sum(log_emit[cipher[j]][ks[j]] for j in range(m))

    backptrs: list[list[int]] = []
    mod_pow = 29 ** (m - 1)
    for t in range(m, len(cipher)):
        c_t = cipher[t]
        nxt = [-1e30] * n_states
        bp = [0] * n_states
        best_prev_by_prefix = [(-1e30, 0)] * mod_pow

        for s in range(n_states):
            prefix = s % mod_pow  # (k_{t-m+1}, ..., k_{t-1})
            if dp[s] > best_prev_by_prefix[prefix][0]:
                best_prev_by_prefix[prefix] = (dp[s], s)

        for prefix in range(mod_pow):
            best_val, best_s = best_prev_by_prefix[prefix]
            for z in range(29):
                ns = prefix * 29 + z
                score_rekey = best_val + log_rekey
                if score_rekey > nxt[ns]:
                    nxt[ns] = score_rekey
                    bp[ns] = best_s

        for s in range(n_states):
            tmp = s
            pred = 0
            for j in range(m):
                k_prev = tmp % 29
                tmp //= 29
                pred += taps[j] * k_prev
            pred %= 29
            ns = (s % mod_pow) * 29 + pred
            score_keep = dp[s] + log_keep
            if score_keep > nxt[ns]:
                nxt[ns] = score_keep
                bp[ns] = s

        for ns in range(n_states):
            nxt[ns] += log_emit[c_t][ns % 29]
        dp = nxt
        backptrs.append(bp)

    best_s = max(range(n_states), key=lambda s: dp[s])
    keys = [0] * len(cipher)
    cur = best_s
    for t in range(len(cipher) - 1, m - 1, -1):
        keys[t] = cur % 29
        cur = backptrs[t - m][cur]
    for j in range(m - 1, -1, -1):
        keys[j] = cur % 29
        cur //= 29
    return keys


def _run_controls(ctx: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Run exact brute-force parity check, positive controls, and negative controls."""
    q = ctx["q"]
    plain = [r for w in ctx["plain_words"] for r in w][:400]

    # 1. Exact brute-force check at eps=0.0
    rng_exact = random.Random(42)
    cipher_24 = [rng_exact.randrange(29) for _ in range(24)]
    exact_errors: list[dict[str, Any]] = []
    max_err = 0.0
    for taps in ((7,), (3, 5), (2, 11, 17)):
        for mode in ("sub", "beaufort"):
            expected = _naive_recurrence_log_lr(cipher_24, taps, q, mode)
            got = score_recurrence(cipher_24, taps, q, mode=mode, eps=0.0, early_stop=False)["log_lr"]
            err = abs(got - expected)
            max_err = max(max_err, err)
            exact_errors.append({"taps": list(taps), "mode": mode, "expected": expected, "got": got, "err": err})

    # 2. Planted positive controls (order 1, 2, 3 with 3% feedback re-key + 1% slip)
    pos_results: list[dict[str, Any]] = []
    pos_cases = [
        ((7,), [12], 1001),
        ((3, 5), [4, 19], 2002),
        ((5, 13, 19), [3, 11, 23], 3301),
    ]
    for taps, init_state, seed in pos_cases:
        m = len(taps)
        rng = random.Random(seed)
        state = list(init_state)
        cipher = []
        for i, p in enumerate(plain):
            if i >= m:
                nxt = sum(taps[j] * state[-1 - j] for j in range(m)) % 29
                if rng.random() < 0.03:
                    nxt = rng.randrange(29)
                state.append(nxt)
            k = state[-1] if i >= m else state[i]
            if rng.random() < 0.01:
                nxt2 = sum(taps[j] * state[-1 - j] for j in range(m)) % 29
                state.append(nxt2)
                k = nxt2
            cipher.append((p + k) % 29)
        res = score_recurrence(cipher, taps, q, mode="sub", eps=0.03, early_stop=True)
        passed = res["decision"] == "FIRE" and res["max_log_lr"] >= 30.0
        pos_results.append({"taps": list(taps), "passed": passed, **res})

    # 3. Synthetic null controls (uniform random + anti-doublet flat-key null)
    neg_results: list[dict[str, Any]] = []
    rng_null = random.Random(9001)
    null_uniform = [rng_null.randrange(29) for _ in range(600)]
    res_unif = score_recurrence(null_uniform, (5, 13, 19), q, mode="sub", eps=0.03, early_stop=True)
    neg_results.append(
        {"name": "uniform_null", "passed": res_unif["decision"] == "EXCLUDE" and res_unif["log_lr"] <= -10.0, **res_unif}
    )

    anti_doublet_null = []
    prev_c = rng_null.randrange(29)
    for _ in range(600):
        c = rng_null.randrange(29)
        if c == prev_c and rng_null.random() < 0.81:
            c = (c + 1 + rng_null.randrange(28)) % 29
        anti_doublet_null.append(c)
        prev_c = c
    res_ad = score_recurrence(anti_doublet_null, (5, 13, 19), q, mode="beaufort", eps=0.03, early_stop=True)
    neg_results.append(
        {"name": "anti_doublet_null", "passed": res_ad["decision"] == "EXCLUDE" and res_ad["log_lr"] <= -10.0, **res_ad}
    )

    positive_passed = all(r["passed"] for r in pos_results)
    negative_passed = all(r["passed"] for r in neg_results)
    valid = positive_passed and negative_passed and (max_err < 1e-4)

    controls = {
        "valid": valid,
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "details": {
            "exact_check_max_err": max_err,
            "exact_checks": exact_errors,
            "positive_controls": pos_results,
            "negative_controls": neg_results,
        },
    }
    return controls, max_err


def _generate_tap_vectors(quick: bool) -> tuple[list[tuple[int, ...]], int, int, int]:
    order1 = [(a1,) for a1 in range(1, 29)]
    order2 = [(a1, a2) for a1 in range(29) for a2 in range(1, 29)]
    order3 = [(a1, a2, a3) for a1 in range(29) for a2 in range(29) for a3 in range(1, 29)]
    if quick:
        order3 = order3[::47]  # ~501 representative order-3 vectors for quick mode
    all_taps = order1 + order2 + order3
    return all_taps, len(order1), len(order2), len(order3)


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage AL controls and full C++/OpenMP LFSR HMM sweep across LP2 sections."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()
    controls, max_err = _run_controls(ctx)

    sections_ids = list(common.TESTABLE_SEGMENTS)
    lp2_segments = ctx["lp2_segments"]
    q = ctx["q"]
    wordlist = ctx["wordlist"]

    all_taps, n1, n2, n3 = _generate_tap_vectors(quick=quick)
    n_taps = len(all_taps)
    n_sections = len(sections_ids)
    modes_list = ["sub", "beaufort"]
    mode_ints = [_MODES[m] for m in modes_list]
    n_modes = len(modes_list)

    # Prepare ctypes inputs for batch sweep
    sec_arrays = [(ctypes.c_int * len(lp2_segments[s]))(*lp2_segments[s]) for s in sections_ids]
    sec_ptrs = (ctypes.POINTER(ctypes.c_int) * n_sections)(
        *(ctypes.cast(arr, ctypes.POINTER(ctypes.c_int)) for arr in sec_arrays)
    )
    sec_lens = (ctypes.c_int * n_sections)(*(len(lp2_segments[s]) for s in sections_ids))

    orders_arr = (ctypes.c_int * n_taps)(*(len(t) for t in all_taps))
    taps_flat_list: list[int] = []
    for t in all_taps:
        if len(t) == 1:
            taps_flat_list.extend((t[0], 0, 0))
        elif len(t) == 2:
            taps_flat_list.extend((t[0], t[1], 0))
        else:
            taps_flat_list.extend((t[0], t[1], t[2]))
    taps_flat_arr = (ctypes.c_int * (n_taps * 3))(*taps_flat_list)
    modes_arr = (ctypes.c_int * n_modes)(*mode_ints)
    q_arr = (ctypes.c_double * 29)(*(float(x) for x in q))

    max_candidates = 4096
    out_candidates = (_CandidateResult * max_candidates)()
    out_summary = _SweepSummary()

    rc = _LIB.sweep_recurrences_c(
        n_sections,
        sec_ptrs,
        sec_lens,
        orders_arr,
        taps_flat_arr,
        n_taps,
        modes_arr,
        n_modes,
        q_arr,
        0.03,   # eps
        30.0,   # fire_thresh
        -10.0,  # exclude_thresh
        5.0,    # double_recheck_thresh
        1,      # early_stop
        out_candidates,
        max_candidates,
        ctypes.byref(out_summary),
    )
    if rc != 0:
        raise RuntimeError(f"sweep_recurrences_c failed with code {rc}")

    top_candidates: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    verified_hits: list[dict[str, Any]] = []

    for i in range(out_summary.n_candidates_returned):
        c = out_candidates[i]
        taps_tuple = (c.a1,) if c.order == 1 else ((c.a1, c.a2) if c.order == 2 else (c.a1, c.a2, c.a3))
        sec_id = sections_ids[c.section_idx]
        mode_str = _MODE_NAMES[c.mode]
        cand_dict: dict[str, Any] = {
            "section": sec_id,
            "order": c.order,
            "taps": list(taps_tuple),
            "mode": mode_str,
            "decision": _DECISION_NAMES[c.decision],
            "runes_used": c.runes_used,
            "reverified_double": bool(c.reverified),
            "log_lr": round(float(c.log_lr), 6),
            "max_log_lr": round(float(c.max_log_lr), 6),
        }
        if i < 25 or c.decision == 1:
            top_candidates.append(cand_dict)

        if c.decision == 1:
            cipher_sec = lp2_segments[sec_id]
            key_seq = _viterbi_decode_key(cipher_sec, taps_tuple, q, mode_str, 0.03)
            preview = common.decode_preview(cipher_sec, key_seq, mode=mode_str)
            word_score = common.score_english_words(preview, wordlist)
            cand_dict["preview"] = preview[:200]
            cand_dict["english_score"] = word_score
            hits.append(cand_dict)
            if word_score.get("unspaced_char_fraction", word_score["char_fraction"]) >= 0.45:
                verified_hits.append(cand_dict)

    mean_rune_frac = {}
    for order in (1, 2, 3):
        tot = out_summary.total_runes_by_order[order]
        used = out_summary.runes_used_by_order[order]
        mean_rune_frac[str(order)] = round(used / tot, 6) if tot > 0 else 0.0

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "stage": "stage_al_lfsr",
        "status": "HIT" if verified_hits else "COMPLETED",
        "controls": controls,
        "trials": int(out_summary.total_trials),
        "best_score": round(float(out_summary.best_max_log_lr), 6),
        "threshold": 30.0,
        "hits": verified_hits if verified_hits else hits,
        "findings": {
            "order_1_taps": n1,
            "order_2_taps": n2,
            "order_3_taps": n3,
            "total_tap_vectors": n_taps,
            "sections_tested": sections_ids,
            "modes": modes_list,
            "eps": 0.03,
            "exact_check_max_err": max_err,
            "fire_count": int(out_summary.fire_count),
            "exclude_count": int(out_summary.exclude_count),
            "inconclusive_count": int(out_summary.inconclusive_count),
            "double_rechecked_count": int(out_summary.double_rechecked_count),
            "best_log_lr": round(float(out_summary.best_log_lr), 6),
            "best_max_log_lr": round(float(out_summary.best_max_log_lr), 6),
            "mean_rune_fraction_by_order": mean_rune_frac,
            "top_candidates": top_candidates,
            "verified_hits": verified_hits,
            "quick": quick,
        },
        "elapsed_sec": round(elapsed, 3),
    }
    common.write_report("stage_al_lfsr", report)
    return report


if __name__ == "__main__":
    import json
    rep = run(quick=False)
    print(
        json.dumps(
            {
                "stage": rep["stage"],
                "status": rep["status"],
                "controls_valid": rep["controls"]["valid"],
                "trials": rep["trials"],
                "best_score": rep["best_score"],
                "fire_count": rep["findings"]["fire_count"],
                "exclude_count": rep["findings"]["exclude_count"],
                "inconclusive_count": rep["findings"]["inconclusive_count"],
                "double_rechecked_count": rep["findings"]["double_rechecked_count"],
                "mean_rune_fraction_by_order": rep["findings"]["mean_rune_fraction_by_order"],
                "elapsed_sec": rep["elapsed_sec"],
            },
            indent=2,
        )
    )

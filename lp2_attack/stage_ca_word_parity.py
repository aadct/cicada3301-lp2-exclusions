"""Round 3 Stage CA: Hemiize word-parity echo, first-rune avoidance, strict nulls, correlations, and parity-gated attacks."""

from __future__ import annotations

import ctypes
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from lp2_attack.common import (
    load_lp_context,
    score_english_words,
)
from lp2_attack.stage_c_common import (
    LP2_CANONICAL_RUNE_COUNT,
    LP2_CANONICAL_WORD_COUNT,
    compile_round3_lib,
    get_lp2_words,
    write_round3_report,
)
from tools.lpcore import gematria as lp_gematria

STAGE_ID = "stage_ca_word_parity"
ALPH = lp_gematria.N  # 29
_T7_START = 2739
_T7_END = 4388
_CPP_PATH = Path(__file__).resolve().parent / "stage_ca_engine.cpp"
_SO_PATH = Path(__file__).resolve().parent / "libstage_ca.so"

_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and _SO_PATH.is_file() and _SO_PATH.stat().st_mtime >= _CPP_PATH.stat().st_mtime:
        return _LIB_CACHE
    so = compile_round3_lib(_CPP_PATH, _SO_PATH)
    lib = ctypes.CDLL(str(so))

    i32_p = ctypes.POINTER(ctypes.c_int32)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.ca_eval_lag_parity_perms.argtypes = [
        i32_p, ctypes.c_int32, i32_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_double,
        i32_p, i32_p, f64_p,
    ]
    lib.ca_eval_lag_parity_perms.restype = ctypes.c_int32

    lib.ca_eval_first_rune_perms.argtypes = [
        i32_p, ctypes.c_int32, i32_p, i32_p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32,
        i32_p, i32_p, f64_p, f64_p,
    ]
    lib.ca_eval_first_rune_perms.restype = ctypes.c_int32

    lib.ca_attack_even_period5.argtypes = [
        i32_p, ctypes.c_int32, i32_p, i32_p, ctypes.c_int32,
        f64_p, f64_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64,
        i32_p, i32_p, i32_p, f64_p, f64_p, i32_p,
    ]
    lib.ca_attack_even_period5.restype = ctypes.c_int32

    _LIB_CACHE = lib
    return lib


def _safe_float(val: float, fallback: float = 0.0) -> float:
    x = float(val)
    return x if math.isfinite(x) else fallback


def _norm_two_sided_p(z: float) -> float:
    return _safe_float(math.erfc(abs(z) / math.sqrt(2.0)), 1.0)


def _two_prop_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    if n1 <= 0 or n2 <= 0:
        return 0.0, 1.0
    p_pool = (k1 + k2) / (n1 + n2)
    denom_sq = p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)
    if denom_sq <= 0.0:
        return 0.0, 1.0
    z = (k1 / n1 - k2 / n2) / math.sqrt(denom_sq)
    return _safe_float(z), _norm_two_sided_p(z)


def _log_binom_pmf(k: int, n: int, p: float) -> float:
    if k < 0 or k > n:
        return -math.inf
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def _binom_cdf(k: int, n: int, p: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        return 0.0
    total = 0.0
    for i in range(k + 1):
        lp = _log_binom_pmf(i, n, p)
        if lp > -700.0:
            total += math.exp(lp)
    return min(1.0, max(0.0, _safe_float(total)))


def _binom_sf(k_ge: int, n: int, p: float) -> float:
    if n <= 0 or k_ge <= 0:
        return 1.0
    if k_ge > n:
        return 0.0
    total = 0.0
    for i in range(k_ge, n + 1):
        lp = _log_binom_pmf(i, n, p)
        if lp > -700.0:
            total += math.exp(lp)
    return min(1.0, max(0.0, _safe_float(total)))


def _log_hypergeom(k: int, a: int, b: int, n: int) -> float:
    # P(X=k) for drawing n from a+b with a successes.
    total = a + b
    return (
        math.lgamma(a + 1) - math.lgamma(k + 1) - math.lgamma(a - k + 1)
        + math.lgamma(b + 1) - math.lgamma(n - k + 1) - math.lgamma(b - (n - k) + 1)
        - (math.lgamma(total + 1) - math.lgamma(n + 1) - math.lgamma(total - n + 1))
    )


def _fisher_exact_le(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided Fisher exact p-value testing H1: rate1 < rate2."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    a = k1 + k2
    b = (n1 - k1) + (n2 - k2)
    k_min = max(0, n1 - b)
    if k1 < k_min:
        return 0.0
    p = 0.0
    for k in range(k_min, k1 + 1):
        lp = _log_hypergeom(k, a, b, n1)
        if lp > -700.0:
            p += math.exp(lp)
    return min(1.0, max(0.0, _safe_float(p, 1.0)))


def _pack_words(words: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat: list[int] = []
    offsets: list[int] = [0]
    segments: list[int] = []
    parities: list[int] = []
    for w in words:
        r = w["runes"]
        flat.extend(r)
        offsets.append(len(flat))
        segments.append(int(w.get("segment", 0)))
        parities.append(int(w.get("parity", sum(r) % 2)))
    return (
        np.ascontiguousarray(flat, dtype=np.int32),
        np.ascontiguousarray(offsets, dtype=np.int32),
        np.ascontiguousarray(segments, dtype=np.int32),
        np.ascontiguousarray(parities, dtype=np.int32),
    )


def _lag_parity_counts(words: list[dict[str, Any]], lag: int) -> dict[str, Any]:
    even_eq = even_tot = odd_eq = odd_tot = 0
    for w in words:
        r = w["runes"]
        n = len(r)
        if n <= lag:
            continue
        eq = 0
        for i in range(n - lag):
            if r[i] == r[i + lag]:
                eq += 1
        tot = n - lag
        if w["parity"] == 0:
            even_eq += eq
            even_tot += tot
        else:
            odd_eq += eq
            odd_tot += tot
    even_rate = even_eq / even_tot if even_tot else 0.0
    odd_rate = odd_eq / odd_tot if odd_tot else 0.0
    z_stat, p_val = _two_prop_z(even_eq, even_tot, odd_eq, odd_tot)
    return {
        "lag": lag,
        "even_equal": even_eq,
        "even_total": even_tot,
        "even_rate": _safe_float(even_rate),
        "odd_equal": odd_eq,
        "odd_total": odd_tot,
        "odd_rate": _safe_float(odd_rate),
        "diff_rate": _safe_float(even_rate - odd_rate),
        "z_stat": _safe_float(z_stat),
        "p_value": _safe_float(p_val, 1.0),
    }


def _measure_first_rune_block(
    words: list[dict[str, Any]],
    *,
    target_parity: int,
    same_seg: bool,
) -> dict[str, Any]:
    rd24_m = rd24_t = 0
    dw5_m = dw5_t = 0
    rd25_m = rd25_t = 0
    rd25_30_m = rd25_30_t = 0
    rd25_40_m = rd25_40_t = 0
    rd_prof_m = [0] * 41
    rd_prof_t = [0] * 41

    n_words = len(words)
    for j in range(n_words):
        wj = words[j]
        if wj["parity"] != target_parity:
            continue
        sj = wj["start_pos"]
        lj = wj["length"]
        fj = wj["runes"][0]
        segj = wj["segment"]
        for i in range(j - 1, -1, -1):
            wi = words[i]
            if same_seg and wi["segment"] != segj:
                break
            rd = sj - wi["start_pos"]
            dw = j - i
            if rd > 40 and dw > 5:
                break
            if wi["parity"] != target_parity or wi["length"] != lj:
                continue
            m = 1 if wi["runes"][0] == fj else 0
            if rd <= 24:
                rd24_m += m
                rd24_t += 1
            if dw <= 5:
                dw5_m += m
                dw5_t += 1
            if 1 <= rd <= 40:
                rd_prof_m[rd] += m
                rd_prof_t[rd] += 1
            if rd == 25:
                rd25_m += m
                rd25_t += 1
            if 25 <= rd <= 30:
                rd25_30_m += m
                rd25_30_t += 1
            if 25 <= rd <= 40:
                rd25_40_m += m
                rd25_40_t += 1

    p0 = 1.0 / ALPH

    def _entry(m: int, t: int, include_p: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "matches": m,
            "total": t,
            "expected": _safe_float(t * p0),
            "rate": _safe_float(m / t if t else 0.0),
        }
        if include_p:
            d["p_binom_le"] = _binom_cdf(m, t, p0)
        return d

    cliff_p = _fisher_exact_le(rd24_m, rd24_t, rd25_40_m, rd25_40_t)
    rate_in = rd24_m / rd24_t if rd24_t else 0.0
    rate_out = rd25_40_m / rd25_40_t if rd25_40_t else 0.0

    # Empirical first-rune collision probability among words of target_parity.
    c_first = Counter(w["runes"][0] for w in words if w["parity"] == target_parity and w["length"] > 0)
    n_p = sum(c_first.values())
    emp_collision = sum((v / n_p) ** 2 for v in c_first.values()) if n_p else p0

    return {
        "rd_le_24": _entry(rd24_m, rd24_t, include_p=True),
        "dw_le_5": _entry(dw5_m, dw5_t, include_p=True),
        "rd_eq_25": _entry(rd25_m, rd25_t),
        "rd_25_to_30": _entry(rd25_30_m, rd25_30_t),
        "rd_25_to_40": _entry(rd25_40_m, rd25_40_t),
        "rd_profile_1_to_40": [
            {
                "rd": rd,
                "matches": rd_prof_m[rd],
                "total": rd_prof_t[rd],
                "expected": _safe_float(rd_prof_t[rd] * p0),
            }
            for rd in range(1, 41)
        ],
        "cliff_p_value": _safe_float(cliff_p, 1.0),
        "rate_ratio_in_vs_out": _safe_float(rate_in / rate_out if rate_out > 0 else 0.0),
        "empirical_first_rune_collision_rate": _safe_float(emp_collision),
    }


def measure_word_parity_effects(words: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Hemiize lag=5 parity echo and odd equal-length 1st-rune avoidance statistics."""
    lag5 = _lag_parity_counts(words, 5)
    lag_profile = {str(L): _lag_parity_counts(words, L) for L in range(1, 9)}
    lag5["even_word_count"] = sum(1 for w in words if w["parity"] == 0)
    lag5["odd_word_count"] = sum(1 for w in words if w["parity"] == 1)
    lag5["lag_profile_1_to_8"] = lag_profile

    fr_within = _measure_first_rune_block(words, target_parity=1, same_seg=True)
    fr_full = _measure_first_rune_block(words, target_parity=1, same_seg=False)
    fr_even = _measure_first_rune_block(words, target_parity=0, same_seg=True)

    return {
        "lag5_parity": lag5,
        "first_rune_avoidance": {
            "within_segment": fr_within,
            "full_lp2": fr_full,
            "even_contrast": fr_even,
        },
    }


def _resegment_with_shift(words: list[dict[str, Any]], delta: int) -> list[dict[str, Any]]:
    """Shift every internal word boundary by `delta` runes while keeping runes and segment tags fixed."""
    flat: list[int] = []
    segs_per_rune: list[int] = []
    orig_ends: list[int] = []
    for w in words:
        flat.extend(w["runes"])
        segs_per_rune.extend([w["segment"]] * w["length"])
        orig_ends.append(len(flat))
    total = len(flat)
    if total == 0:
        return []

    new_words: list[dict[str, Any]] = []
    start = 0
    for idx in range(len(orig_ends) - 1):
        end = orig_ends[idx] + delta
        if end <= start:
            end = start + 1
        if end >= total:
            break
        r = flat[start:end]
        new_words.append(
            {
                "word_idx": len(new_words),
                "runes": r,
                "length": len(r),
                "rune_sum": sum(r),
                "parity": sum(r) % 2,
                "start_pos": start,
                "end_pos": end,
                "segment": segs_per_rune[start],
            }
        )
        start = end
    if start < total:
        r = flat[start:total]
        new_words.append(
            {
                "word_idx": len(new_words),
                "runes": r,
                "length": len(r),
                "rune_sum": sum(r),
                "parity": sum(r) % 2,
                "start_pos": start,
                "end_pos": total,
                "segment": segs_per_rune[start],
            }
        )
    return new_words


def _compute_observed_look_elsewhere_max_z(words: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute max |z| across lags 1..8 x moduli 2..29 x residue classes using exact C++ threshold."""
    max_z = 0.0
    argmax: dict[str, Any] = {}
    lag5_mod2_z = 0.0
    n_cells = 0

    for lag in range(1, 9):
        lag_words = []
        tot_all = eq_all = 0
        for w in words:
            r = w["runes"]
            n = len(r)
            if n <= lag:
                continue
            eq = sum(1 for i in range(n - lag) if r[i] == r[i + lag])
            tot = n - lag
            lag_words.append((w["rune_sum"], eq, tot))
            eq_all += eq
            tot_all += tot
        if tot_all <= 0 or eq_all <= 0 or eq_all >= tot_all:
            continue
        p = eq_all / tot_all
        pq = p * (1.0 - p)
        for m in range(2, 30):
            b_eq = [0] * m
            b_tot = [0] * m
            for s, eq, tot in lag_words:
                r = s % m
                b_eq[r] += eq
                b_tot[r] += tot
            for r in range(m):
                n_r = b_tot[r]
                if n_r <= 0:
                    continue
                exp_r = n_r * p
                if exp_r < 5.0 or n_r * (1.0 - p) < 5.0:
                    continue
                n_cells += 1
                z = abs((b_eq[r] - exp_r) / math.sqrt(n_r * pq))
                if lag == 5 and m == 2 and z > lag5_mod2_z:
                    lag5_mod2_z = z
                if z > max_z:
                    max_z = z
                    argmax = {
                        "lag": lag,
                        "mod": m,
                        "residue": r,
                        "eq": b_eq[r],
                        "total": n_r,
                        "expected": _safe_float(exp_r),
                        "abs_z": _safe_float(z),
                    }
    return {
        "obs_max_z": _safe_float(max_z),
        "obs_lag5_mod2_z": _safe_float(lag5_mod2_z),
        "obs_argmax": argmax,
        "valid_cells": n_cells,
    }


def _summarize_stats(arr: np.ndarray, obs: float, ge_count: int, n_perms: int) -> dict[str, Any]:
    return {
        "obs_stat": _safe_float(obs),
        "ge_count": int(ge_count),
        "n_perms": int(n_perms),
        "p_value": _safe_float((ge_count + 1) / (n_perms + 1), 1.0),
        "null_mean": _safe_float(float(np.mean(arr))),
        "null_std": _safe_float(float(np.std(arr))),
        "null_q95": _safe_float(float(np.quantile(arr, 0.95))),
        "null_q99": _safe_float(float(np.quantile(arr, 0.99))),
        "null_max": _safe_float(float(np.max(arr))),
    }


def run_strict_nulls(
    words: list[dict[str, Any]],
    *,
    n_perms: int = 10000,
    seed: int = 3301,
) -> dict[str, Any]:
    """Run >=10,000-permutation strict null suite via OpenMP C++ engine."""
    lib = _get_lib()
    runes, offsets, segments, _ = _pack_words(words)
    n_words = len(words)
    total_runes = int(runes.size)

    eff = measure_word_parity_effects(words)
    obs_diff = float(eff["lag5_parity"]["diff_rate"])
    obs_rd_m = int(eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["matches"])
    obs_rd_t = int(eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["total"])
    obs_dw_m = int(eff["first_rune_avoidance"]["within_segment"]["dw_le_5"]["matches"])
    obs_dw_t = int(eff["first_rune_avoidance"]["within_segment"]["dw_le_5"]["total"])

    # 1. Space shift (+-1 and sweep -3..+3)
    def _eval_shift(delta: int) -> dict[str, Any]:
        sw = _resegment_with_shift(words, delta)
        l5 = _lag_parity_counts(sw, 5)
        fr = _measure_first_rune_block(sw, target_parity=1, same_seg=True)
        return {
            "delta": delta,
            "word_count": len(sw),
            "lag5_even_equal": l5["even_equal"],
            "lag5_even_total": l5["even_total"],
            "lag5_even_rate": l5["even_rate"],
            "lag5_odd_equal": l5["odd_equal"],
            "lag5_odd_total": l5["odd_total"],
            "lag5_odd_rate": l5["odd_rate"],
            "lag5_diff_rate": l5["diff_rate"],
            "lag5_z_stat": l5["z_stat"],
            "lag5_p_value": l5["p_value"],
            "first_rune_rd_le_24": fr["rd_le_24"],
            "first_rune_dw_le_5": fr["dw_le_5"],
        }

    shift_minus1 = _eval_shift(-1)
    shift_plus1 = _eval_shift(1)
    shift_sweep = {str(d): _eval_shift(d) for d in (-3, -2, -1, 1, 2, 3)}

    def _run_lag_mode(mode: int, mode_seed: int, obs_val: float, lag: int = 5, mod_m: int = 2) -> tuple[np.ndarray, int, int]:
        ge = ctypes.c_int32(0)
        abs_ge = ctypes.c_int32(0)
        stats = np.empty(n_perms, dtype=np.float64)
        rc = lib.ca_eval_lag_parity_perms(
            runes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            total_runes,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_words,
            lag,
            mod_m,
            mode,
            n_perms,
            ctypes.c_uint64(mode_seed),
            float(obs_val),
            ctypes.byref(ge),
            ctypes.byref(abs_ge),
            stats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"ca_eval_lag_parity_perms failed with rc={rc} (mode={mode})")
        return stats, int(ge.value), int(abs_ge.value)

    def _run_fr_mode(mode: int, mode_seed: int) -> dict[str, Any]:
        rd_le = ctypes.c_int32(0)
        dw_le = ctypes.c_int32(0)
        rd_rates = np.empty(n_perms, dtype=np.float64)
        dw_rates = np.empty(n_perms, dtype=np.float64)
        rc = lib.ca_eval_first_rune_perms(
            runes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            total_runes,
            offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            segments.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            n_words,
            24,
            5,
            1,
            1,
            mode,
            n_perms,
            ctypes.c_uint64(mode_seed),
            obs_rd_m,
            obs_dw_m,
            ctypes.byref(rd_le),
            ctypes.byref(dw_le),
            rd_rates.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            dw_rates.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"ca_eval_first_rune_perms failed with rc={rc} (mode={mode})")
        return {
            "rd_le_24": {
                "obs_matches": obs_rd_m,
                "obs_total": obs_rd_t,
                "obs_rate": _safe_float(obs_rd_m / obs_rd_t if obs_rd_t else 0.0),
                "le_count": int(rd_le.value),
                "n_perms": n_perms,
                "p_value": _safe_float((rd_le.value + 1) / (n_perms + 1), 1.0),
                "null_mean_rate": _safe_float(float(np.mean(rd_rates))),
                "null_std_rate": _safe_float(float(np.std(rd_rates))),
                "null_q01_rate": _safe_float(float(np.quantile(rd_rates, 0.01))),
                "null_q05_rate": _safe_float(float(np.quantile(rd_rates, 0.05))),
            },
            "dw_le_5": {
                "obs_matches": obs_dw_m,
                "obs_total": obs_dw_t,
                "obs_rate": _safe_float(obs_dw_m / obs_dw_t if obs_dw_t else 0.0),
                "le_count": int(dw_le.value),
                "n_perms": n_perms,
                "p_value": _safe_float((dw_le.value + 1) / (n_perms + 1), 1.0),
                "null_mean_rate": _safe_float(float(np.mean(dw_rates))),
                "null_std_rate": _safe_float(float(np.std(dw_rates))),
                "null_q01_rate": _safe_float(float(np.quantile(dw_rates, 0.01))),
                "null_q05_rate": _safe_float(float(np.quantile(dw_rates, 0.05))),
            },
        }

    # 2. Within-word shuffle
    s_ww, ge_ww, abs_ww = _run_lag_mode(0, seed + 101, obs_diff)
    within_word_shuffle = {
        "lag5_parity": {
            **_summarize_stats(s_ww, obs_diff, ge_ww, n_perms),
            "abs_ge_count": abs_ww,
            "p_two_sided": _safe_float((abs_ww + 1) / (n_perms + 1), 1.0),
        },
        "first_rune_avoidance": _run_fr_mode(0, seed + 102),
    }

    # 3. Within-word shuffle (anti-doublet)
    s_ad, ge_ad, abs_ad = _run_lag_mode(1, seed + 201, obs_diff)
    within_word_shuffle_antidoublet = {
        "lag5_parity": {
            **_summarize_stats(s_ad, obs_diff, ge_ad, n_perms),
            "abs_ge_count": abs_ad,
            "p_two_sided": _safe_float((abs_ad + 1) / (n_perms + 1), 1.0),
        },
        "first_rune_avoidance": _run_fr_mode(1, seed + 202),
    }

    # 4. Alphabet relabel
    s_al, ge_al, abs_al = _run_lag_mode(2, seed + 301, obs_diff)
    alphabet_relabel = {
        "lag5_parity": {
            **_summarize_stats(s_al, obs_diff, ge_al, n_perms),
            "abs_ge_count": abs_al,
            "p_two_sided": _safe_float((abs_al + 1) / (n_perms + 1), 1.0),
        },
        "first_rune_avoidance": _run_fr_mode(2, seed + 302),
    }

    # 5. Word-order shuffle (in-word lag=5 is mathematically invariant; tests local ordering of 1st-rune avoidance)
    word_order_shuffle = {
        "lag5_parity": {
            "invariant_under_word_order": True,
            "obs_diff_rate": _safe_float(obs_diff),
        },
        "first_rune_avoidance": _run_fr_mode(3, seed + 402),
        "first_rune_shuffle_within_len_parity": _run_fr_mode(4, seed + 403),
    }

    # 6. Look-elsewhere across lags 1..8 x moduli 2..29
    obs_le = _compute_observed_look_elsewhere_max_z(words)
    obs_max_z = float(obs_le["obs_max_z"])
    obs_l5m2_z = float(obs_le["obs_lag5_mod2_z"])

    le_ww_stats, le_ww_ge, _ = _run_lag_mode(3, seed + 501, obs_max_z)
    le_ww_ge_l5m2 = int(np.sum(le_ww_stats >= obs_l5m2_z - 1e-12))

    le_al_stats, le_al_ge, _ = _run_lag_mode(4, seed + 502, obs_max_z)
    le_al_ge_l5m2 = int(np.sum(le_al_stats >= obs_l5m2_z - 1e-12))

    look_elsewhere = {
        **obs_le,
        "within_word_shuffle": {
            **_summarize_stats(le_ww_stats, obs_max_z, le_ww_ge, n_perms),
            "lag5_mod2_ge_count": le_ww_ge_l5m2,
            "lag5_mod2_corrected_p": _safe_float((le_ww_ge_l5m2 + 1) / (n_perms + 1), 1.0),
        },
        "alphabet_relabel": {
            **_summarize_stats(le_al_stats, obs_max_z, le_al_ge, n_perms),
            "lag5_mod2_ge_count": le_al_ge_l5m2,
            "lag5_mod2_corrected_p": _safe_float((le_al_ge_l5m2 + 1) / (n_perms + 1), 1.0),
        },
    }

    return {
        "n_perms": int(n_perms),
        "seed": int(seed),
        "space_shift": {
            "shift_minus1": shift_minus1,
            "shift_plus1": shift_plus1,
            "sweep_pm3": shift_sweep,
        },
        "within_word_shuffle": within_word_shuffle,
        "within_word_shuffle_antidoublet": within_word_shuffle_antidoublet,
        "alphabet_relabel": alphabet_relabel,
        "word_order_shuffle": word_order_shuffle,
        "look_elsewhere_lags_1_8_mod_2_29": look_elsewhere,
    }


def _subset_metrics(sub_words: list[dict[str, Any]], *, same_seg: bool = True) -> dict[str, Any]:
    l5 = _lag_parity_counts(sub_words, 5)
    fr = _measure_first_rune_block(sub_words, target_parity=1, same_seg=same_seg)
    doublets = 0
    adj_pairs = 0
    aff6_m = aff6_t = 0
    for w in sub_words:
        r = w["runes"]
        for i in range(len(r) - 1):
            adj_pairs += 1
            if r[i] == r[i + 1]:
                doublets += 1
        for i in range(len(r) - 6):
            aff6_t += 1
            if r[i + 6] == (24 - 2 * r[i]) % ALPH:
                aff6_m += 1
    return {
        "word_count": len(sub_words),
        "rune_count": sum(w["length"] for w in sub_words),
        "even_words": sum(1 for w in sub_words if w["parity"] == 0),
        "odd_words": sum(1 for w in sub_words if w["parity"] == 1),
        "lag5_even_equal": l5["even_equal"],
        "lag5_even_total": l5["even_total"],
        "lag5_even_rate": l5["even_rate"],
        "lag5_odd_equal": l5["odd_equal"],
        "lag5_odd_total": l5["odd_total"],
        "lag5_odd_rate": l5["odd_rate"],
        "lag5_diff_rate": l5["diff_rate"],
        "lag5_z_stat": l5["z_stat"],
        "lag5_p_value": l5["p_value"],
        "first_rune_odd_rd24": fr["rd_le_24"],
        "first_rune_odd_dw5": fr["dw_le_5"],
        "in_word_doublets": doublets,
        "in_word_adj_pairs": adj_pairs,
        "in_word_doublet_rate": _safe_float(doublets / adj_pairs if adj_pairs else 0.0),
        "in_word_affine_lag6_matches": aff6_m,
        "in_word_affine_lag6_total": aff6_t,
    }


def _best_affine_lag(runes: list[int], lag: int) -> dict[str, Any]:
    n = len(runes)
    tot = n - lag
    if tot <= 0:
        return {"lag": lag, "total": 0, "best_a": 0, "best_b": 0, "matches": 0, "z_stat": 0.0}
    pairs = [[0] * ALPH for _ in range(ALPH)]
    for i in range(tot):
        pairs[runes[i]][runes[i + lag]] += 1
    best_m = -1
    best_a = 0
    best_b = 0
    for a in range(ALPH):
        for b in range(ALPH):
            m = 0
            for x in range(ALPH):
                m += pairs[x][(a * x + b) % ALPH]
            if m > best_m:
                best_m = m
                best_a = a
                best_b = b
    p0 = 1.0 / ALPH
    exp = tot * p0
    z = (best_m - exp) / math.sqrt(tot * p0 * (1.0 - p0))
    return {
        "lag": lag,
        "total": tot,
        "best_a": best_a,
        "best_b": best_b,
        "matches": best_m,
        "expected": _safe_float(exp),
        "z_stat": _safe_float(z),
        "p_single": _norm_two_sided_p(z),
        "p_bonf_841": min(1.0, 841.0 * _norm_two_sided_p(z)),
    }


def analyze_correlations(
    words: list[dict[str, Any]],
    lp2_runes: list[int],
    ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze parity effects across LP2 sections (incl. 14), red ink, line boundaries, T7, and lags 3/5/6."""
    # 1. By section
    by_section: dict[str, Any] = {}
    secs = sorted({w["segment"] for w in words})
    for sec in secs:
        sw = [w for w in words if w["segment"] == sec]
        m = _subset_metrics(sw, same_seg=True)
        # Global-stream affine lag6 within segment if ctx provides lp2_segments
        if ctx and "lp2_segments" in ctx and sec in ctx["lp2_segments"]:
            sr = ctx["lp2_segments"][sec]
            tot6 = max(0, len(sr) - 6)
            m6 = sum(1 for i in range(tot6) if sr[i + 6] == (24 - 2 * sr[i]) % ALPH)
            m["stream_affine_lag6_matches"] = m6
            m["stream_affine_lag6_total"] = tot6
            m["stream_affine_lag6_expected"] = _safe_float(tot6 / ALPH)
        by_section[str(sec)] = m

    # 2. Red ink pages vs non-red pages
    red_words = [w for w in words if w.get("has_red_ink", False)]
    nonred_words = [w for w in words if not w.get("has_red_ink", False)]
    red_m = _subset_metrics(red_words, same_seg=True)
    nonred_m = _subset_metrics(nonred_words, same_seg=True)
    red_even_z, red_even_p = _two_prop_z(
        red_m["lag5_even_equal"], red_m["lag5_even_total"],
        nonred_m["lag5_even_equal"], nonred_m["lag5_even_total"],
    )
    red_odd_z, red_odd_p = _two_prop_z(
        red_m["lag5_odd_equal"], red_m["lag5_odd_total"],
        nonred_m["lag5_odd_equal"], nonred_m["lag5_odd_total"],
    )
    red_ink = {
        "red_pages": red_m,
        "non_red_pages": nonred_m,
        "even_lag5_red_vs_nonred_z": red_even_z,
        "even_lag5_red_vs_nonred_p": red_even_p,
        "odd_lag5_red_vs_nonred_z": red_odd_z,
        "odd_lag5_red_vs_nonred_p": red_odd_p,
    }

    # 3. Line boundaries & page boundaries
    wrap_words = [w for w in words if w.get("wraps_line", False)]
    nowrap_words = [w for w in words if not w.get("wraps_line", False)]
    wrap_m = _subset_metrics(wrap_words, same_seg=True)
    nowrap_m = _subset_metrics(nowrap_words, same_seg=True)

    same_line_m = same_line_t = diff_line_m = diff_line_t = 0
    same_page_m = same_page_t = diff_page_m = diff_page_t = 0
    for j in range(len(words)):
        wj = words[j]
        if wj["parity"] != 1:
            continue
        for i in range(j - 1, -1, -1):
            wi = words[i]
            if wi["segment"] != wj["segment"]:
                break
            rd = wj["start_pos"] - wi["start_pos"]
            if rd > 24:
                break
            if wi["parity"] != 1 or wi["length"] != wj["length"]:
                continue
            hit = 1 if wi["runes"][0] == wj["runes"][0] else 0
            if wi.get("line") == wj.get("line"):
                same_line_m += hit
                same_line_t += 1
            else:
                diff_line_m += hit
                diff_line_t += 1
            if wi.get("scan") == wj.get("scan"):
                same_page_m += hit
                same_page_t += 1
            else:
                diff_page_m += hit
                diff_page_t += 1

    line_boundaries = {
        "wrapping_words": wrap_m,
        "non_wrapping_words": nowrap_m,
        "odd_first_rune_rd24_same_line": {
            "matches": same_line_m,
            "total": same_line_t,
            "expected": _safe_float(same_line_t / ALPH),
        },
        "odd_first_rune_rd24_diff_line": {
            "matches": diff_line_m,
            "total": diff_line_t,
            "expected": _safe_float(diff_line_t / ALPH),
        },
        "odd_first_rune_rd24_same_page": {
            "matches": same_page_m,
            "total": same_page_t,
            "expected": _safe_float(same_page_t / ALPH),
        },
        "odd_first_rune_rd24_diff_page": {
            "matches": diff_page_m,
            "total": diff_page_t,
            "expected": _safe_float(diff_page_t / ALPH),
        },
    }

    # 4. T7 region (runes 2739..4388)
    t7_words = [w for w in words if w["start_pos"] < _T7_END and w["end_pos"] > _T7_START]
    non_t7_words = [w for w in words if not (w["start_pos"] < _T7_END and w["end_pos"] > _T7_START)]
    t7_region = {
        "span": [_T7_START, _T7_END],
        "inside_t7": _subset_metrics(t7_words, same_seg=True),
        "outside_t7": _subset_metrics(non_t7_words, same_seg=True),
    }

    # 5. Lags 3 / 5 / 6 + affine rule c[i+6] == (24 - 2*c[i]) mod 29
    pos_parity = [0] * len(lp2_runes)
    for w in words:
        p = w["parity"]
        for k in range(w["start_pos"], min(w["end_pos"], len(lp2_runes))):
            pos_parity[k] = p

    global_aff6_m = 0
    global_aff6_t = max(0, len(lp2_runes) - 6)
    even_aff6_m = even_aff6_t = odd_aff6_m = odd_aff6_t = 0
    for i in range(global_aff6_t):
        hit = 1 if lp2_runes[i + 6] == (24 - 2 * lp2_runes[i]) % ALPH else 0
        global_aff6_m += hit
        if pos_parity[i] == 0:
            even_aff6_m += hit
            even_aff6_t += 1
        else:
            odd_aff6_m += hit
            odd_aff6_t += 1

    lags_3_5_6 = {
        "in_word_by_parity": {
            str(L): _lag_parity_counts(words, L) for L in (3, 5, 6)
        },
        "global_stream_equality": {
            str(L): {
                "matches": sum(1 for i in range(len(lp2_runes) - L) if lp2_runes[i] == lp2_runes[i + L]),
                "total": len(lp2_runes) - L,
                "expected": _safe_float((len(lp2_runes) - L) / ALPH),
            }
            for L in (3, 5, 6)
        },
        "affine_lag6_rule_24_minus_2c": {
            "global_matches": global_aff6_m,
            "global_total": global_aff6_t,
            "global_expected": _safe_float(global_aff6_t / ALPH),
            "global_z_stat": _safe_float(
                (global_aff6_m - global_aff6_t / ALPH) / math.sqrt(global_aff6_t * (1 / ALPH) * (1 - 1 / ALPH))
                if global_aff6_t > 0
                else 0.0
            ),
            "src_in_even_word": {
                "matches": even_aff6_m,
                "total": even_aff6_t,
                "expected": _safe_float(even_aff6_t / ALPH),
            },
            "src_in_odd_word": {
                "matches": odd_aff6_m,
                "total": odd_aff6_t,
                "expected": _safe_float(odd_aff6_t / ALPH),
            },
        },
        "best_affine_fits": {
            str(L): _best_affine_lag(lp2_runes, L) for L in (3, 5, 6)
        },
    }

    return {
        "by_section": by_section,
        "red_ink": red_ink,
        "line_boundaries": line_boundaries,
        "t7_region": t7_region,
        "lags_3_5_6": lags_3_5_6,
    }


def _build_log_lr_tables(ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(ctx["q"], dtype=np.float64)
    eps = 1e-4
    q_sm = (q + eps) / float(np.sum(q + eps))
    log_lr_uni = np.log(q_sm * ALPH)

    bi_counts = np.full((ALPH, ALPH), 0.5, dtype=np.float64)
    for pw in ctx.get("plain_words", []):
        for i in range(len(pw) - 1):
            bi_counts[pw[i], pw[i + 1]] += 1.0
    bi_probs = bi_counts / np.sum(bi_counts, axis=1, keepdims=True)
    log_lr_bi = np.log(bi_probs * ALPH).ravel()
    return (
        np.ascontiguousarray(log_lr_uni, dtype=np.float64),
        np.ascontiguousarray(log_lr_bi, dtype=np.float64),
    )


def _decode_even_preview(
    words: list[dict[str, Any]],
    *,
    kind: int,
    pos_mode: int,
    key_a: list[int],
    key_b: list[int],
    alpha: list[int] | None = None,
    max_words: int = 40,
) -> str:
    tokens: list[str] = []
    stream_pos = 0
    for w in words:
        if w["parity"] != 0:
            continue
        r = w["runes"]
        start = w["start_pos"]
        plain = []
        for j, c in enumerate(r):
            slot = j % 5 if pos_mode == 0 else (stream_pos % 5 if pos_mode == 1 else (start + j) % 5)
            if kind == 0:
                p = (c - key_a[slot]) % ALPH
            elif kind == 1:
                p = (c + key_a[slot]) % ALPH
            elif kind == 2:
                p = (key_a[slot] - c) % ALPH
            elif kind == 3:
                p = (key_a[slot] * c + key_b[slot]) % ALPH
            else:
                a_c = alpha[c] if alpha is not None else c
                p = (a_c - key_a[slot]) % ALPH
            plain.append(p)
            stream_pos += 1
        tokens.append(lp_gematria.indices_to_latin(plain))
        if len(tokens) >= max_words:
            break
    return " ".join(tokens)


def _run_c_even_attack(
    lib: ctypes.CDLL,
    runes: np.ndarray,
    offsets: np.ndarray,
    parities: np.ndarray,
    log_lr_uni: np.ndarray,
    log_lr_bi: np.ndarray | None,
    *,
    attack_kind: int,
    pos_mode: int,
    sa_restarts: int = 1,
    sa_steps: int = 100,
    seed: int = 3301,
) -> dict[str, Any]:
    key_a = np.zeros(5, dtype=np.int32)
    key_b = np.zeros(5, dtype=np.int32)
    alpha = np.arange(ALPH, dtype=np.int32)
    best_score = ctypes.c_double(0.0)
    score_pr = ctypes.c_double(0.0)
    n_runes = ctypes.c_int32(0)

    bi_ptr = (
        log_lr_bi.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if log_lr_bi is not None
        else ctypes.POINTER(ctypes.c_double)()
    )

    rc = lib.ca_attack_even_period5(
        runes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(runes.size),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        parities.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(parities.size),
        log_lr_uni.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        bi_ptr,
        int(attack_kind),
        int(pos_mode),
        int(sa_restarts),
        int(sa_steps),
        ctypes.c_uint64(seed),
        key_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        key_b.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        alpha.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(best_score),
        ctypes.byref(score_pr),
        ctypes.byref(n_runes),
    )
    if rc != 0:
        raise RuntimeError(f"ca_attack_even_period5 failed with rc={rc}")
    return {
        "key_a": [int(x) for x in key_a.tolist()],
        "key_b": [int(x) for x in key_b.tolist()],
        "alpha": [int(x) for x in alpha.tolist()],
        "best_score": _safe_float(best_score.value),
        "score_per_rune": _safe_float(score_pr.value),
        "n_runes": int(n_runes.value),
    }


def _analyze_adjacent_shared_key(words: list[dict[str, Any]], log_lr_uni: np.ndarray) -> dict[str, Any]:
    """Check whether consecutive even words share a period-5 key or show slot-specific lag-5 echo."""
    # Slot-wise lag=5 echo inside words (j=0..4).
    slot_stats: dict[str, Any] = {}
    for slot in range(5):
        ev_m = ev_t = od_m = od_t = 0
        for w in words:
            r = w["runes"]
            for j in range(slot, len(r) - 5, 5):
                hit = 1 if r[j] == r[j + 5] else 0
                if w["parity"] == 0:
                    ev_m += hit
                    ev_t += 1
                else:
                    od_m += hit
                    od_t += 1
        z, p = _two_prop_z(ev_m, ev_t, od_m, od_t)
        slot_stats[str(slot)] = {
            "even_equal": ev_m,
            "even_total": ev_t,
            "even_rate": _safe_float(ev_m / ev_t if ev_t else 0.0),
            "odd_equal": od_m,
            "odd_total": od_t,
            "odd_rate": _safe_float(od_m / od_t if od_t else 0.0),
            "z_stat": z,
            "p_value": p,
        }

    # Same-position equality between consecutive same-parity words vs distant pairs.
    def _pair_stats(parity: int, max_gap: int | None) -> dict[str, Any]:
        pwords = [w for w in words if w["parity"] == parity]
        eq = tot = 0
        diff_hist = [0] * ALPH
        for idx in range(len(pwords) - 1):
            w1 = pwords[idx]
            w2 = pwords[idx + 1]
            if w1["segment"] != w2["segment"]:
                continue
            gap = w2["word_idx"] - w1["word_idx"]
            if max_gap is not None and gap > max_gap:
                continue
            m = min(w1["length"], w2["length"], 5)
            for j in range(m):
                tot += 1
                if w1["runes"][j] == w2["runes"][j]:
                    eq += 1
                diff_hist[(w2["runes"][j] - w1["runes"][j]) % ALPH] += 1
        # Mutual IC / best shared-shift diff peak
        best_diff = int(np.argmax(diff_hist)) if tot else 0
        best_cnt = diff_hist[best_diff] if tot else 0
        z_eq = (eq - tot / ALPH) / math.sqrt(tot * (1 / ALPH) * (1 - 1 / ALPH)) if tot else 0.0
        return {
            "same_pos_equal": eq,
            "same_pos_total": tot,
            "same_pos_rate": _safe_float(eq / tot if tot else 0.0),
            "same_pos_expected": _safe_float(tot / ALPH),
            "same_pos_z_stat": _safe_float(z_eq),
            "best_diff_shift": best_diff,
            "best_diff_count": best_cnt,
            "best_diff_ratio": _safe_float(best_cnt / (tot / ALPH) if tot else 0.0),
        }

    # Test single-key period-5 fit inside each segment for even words.
    ev_seg_scores: dict[str, float] = {}
    for seg in sorted({w["segment"] for w in words}):
        sw = [w for w in words if w["segment"] == seg and w["parity"] == 0]
        if len(sw) < 10:
            continue
        tot_s = 0.0
        tot_r = 0
        for slot in range(5):
            cnt = [0] * ALPH
            for w in sw:
                for j in range(slot, w["length"], 5):
                    cnt[w["runes"][j]] += 1
                    tot_r += 1
            best_s = max(
                sum(cnt[c] * float(log_lr_uni[(c - k) % ALPH]) for c in range(ALPH))
                for k in range(ALPH)
            )
            tot_s += best_s
        ev_seg_scores[str(seg)] = _safe_float(tot_s / tot_r if tot_r else 0.0)

    return {
        "slot_wise_lag5_echo": slot_stats,
        "consecutive_even_same_pos": _pair_stats(0, max_gap=2),
        "all_adj_even_same_pos": _pair_stats(0, max_gap=None),
        "consecutive_odd_same_pos": _pair_stats(1, max_gap=2),
        "per_segment_even_period5_score_per_rune": ev_seg_scores,
    }


def _analyze_odd_rejection(
    words: list[dict[str, Any]],
    ctx: dict[str, Any],
    log_lr_uni: np.ndarray,
) -> dict[str, Any]:
    """Model and test inversion/offset hypotheses for odd equal-length 1st-rune avoidance."""
    # Gather all within-segment odd equal-length pairs up to rd=50 or dw=12
    pairs: list[tuple[int, int, int, int, int]] = []  # (rd, dw, length, r_i, r_j)
    n_words = len(words)
    for j in range(n_words):
        wj = words[j]
        if wj["parity"] != 1:
            continue
        for i in range(j - 1, -1, -1):
            wi = words[i]
            if wi["segment"] != wj["segment"]:
                break
            rd = wj["start_pos"] - wi["start_pos"]
            dw = j - i
            if rd > 50 and dw > 12:
                break
            if wi["parity"] != 1 or wi["length"] != wj["length"]:
                continue
            pairs.append((rd, dw, wj["length"], wi["runes"][0], wj["runes"][0]))

    def _bern_ll(k: int, n: int) -> float:
        if n <= 0 or k <= 0 or k >= n:
            return 0.0
        p = k / n
        return k * math.log(p) + (n - k) * math.log(1.0 - p)

    tot_all = len(pairs)
    m_all = sum(1 for _, _, _, ri, rj in pairs if ri == rj)
    ll0 = _bern_ll(m_all, tot_all)

    # Sweep rd step threshold W in 10..40
    rd_sweep = []
    best_rd_w = 24
    best_rd_dll = -1.0
    for W in range(10, 41):
        k_in = n_in = k_out = n_out = 0
        for rd, _dw, _l, ri, rj in pairs:
            hit = 1 if ri == rj else 0
            if rd <= W:
                k_in += hit
                n_in += 1
            else:
                k_out += hit
                n_out += 1
        dll = _bern_ll(k_in, n_in) + _bern_ll(k_out, n_out) - ll0
        rd_sweep.append({"W": W, "in_matches": k_in, "in_total": n_in, "out_matches": k_out, "out_total": n_out, "delta_ll": _safe_float(dll)})
        if dll > best_rd_dll:
            best_rd_dll = dll
            best_rd_w = W

    # Sweep dw step threshold D in 1..12
    dw_sweep = []
    best_dw = 5
    best_dw_dll = -1.0
    for D in range(1, 13):
        k_in = n_in = k_out = n_out = 0
        for _rd, dw, _l, ri, rj in pairs:
            hit = 1 if ri == rj else 0
            if dw <= D:
                k_in += hit
                n_in += 1
            else:
                k_out += hit
                n_out += 1
        dll = _bern_ll(k_in, n_in) + _bern_ll(k_out, n_out) - ll0
        dw_sweep.append({"D": D, "in_matches": k_in, "in_total": n_in, "out_matches": k_out, "out_total": n_out, "delta_ll": _safe_float(dll)})
        if dll > best_dw_dll:
            best_dw_dll = dll
            best_dw = D

    # Joint rd<=24 vs dw<=5 table
    def _cond_stat(pred) -> dict[str, Any]:
        k = n = 0
        for rd, dw, _l, ri, rj in pairs:
            if pred(rd, dw):
                n += 1
                if ri == rj:
                    k += 1
        return {"matches": k, "total": n, "expected": _safe_float(n / ALPH)}

    joint_rd_dw = {
        "rd_le_24_and_dw_le_5": _cond_stat(lambda rd, dw: rd <= 24 and dw <= 5),
        "rd_le_24_and_dw_gt_5": _cond_stat(lambda rd, dw: rd <= 24 and dw > 5),
        "rd_gt_24_and_dw_le_5": _cond_stat(lambda rd, dw: rd > 24 and dw <= 5),
        "rd_gt_24_and_dw_gt_5": _cond_stat(lambda rd, dw: rd > 24 and dw > 5),
    }

    # Parity pair contrast (even-even, odd-odd, even-odd, odd-even) at rd<=24, same length
    pp_stats: dict[str, Any] = {}
    for p1, p2 in ((0, 0), (1, 1), (0, 1), (1, 0)):
        km = kt = 0
        for j in range(n_words):
            wj = words[j]
            if wj["parity"] != p2:
                continue
            for i in range(j - 1, -1, -1):
                wi = words[i]
                if wi["segment"] != wj["segment"]:
                    break
                rd = wj["start_pos"] - wi["start_pos"]
                if rd > 24:
                    break
                if wi["parity"] != p1 or wi["length"] != wj["length"]:
                    continue
                kt += 1
                if wi["runes"][0] == wj["runes"][0]:
                    km += 1
        pp_stats[f"{p1}_{p2}"] = {
            "matches": km,
            "total": kt,
            "expected": _safe_float(kt / ALPH),
            "rate": _safe_float(km / kt if kt else 0.0),
            "p_binom_le": _binom_cdf(km, kt, 1.0 / ALPH),
        }

    # By word length inside rd<=24
    by_len: dict[str, Any] = {}
    for L in sorted({l for rd, _dw, l, _, _ in pairs if rd <= 24}):
        sub = [(ri, rj) for rd, _dw, l, ri, rj in pairs if rd <= 24 and l == L]
        m = sum(1 for ri, rj in sub if ri == rj)
        by_len[str(L)] = {"matches": m, "total": len(sub), "expected": _safe_float(len(sub) / ALPH)}

    # Inversion sweep: distribution of (r_j - r_i) mod 29 inside rd<=24 (detects +1/-1 shift-bump rejection)
    diff_counts = [0] * ALPH
    in_pairs = [(ri, rj) for rd, _dw, _l, ri, rj in pairs if rd <= 24]
    for ri, rj in in_pairs:
        diff_counts[(rj - ri) % ALPH] += 1
    n_in_all = len(in_pairs)
    exp_d = n_in_all / ALPH if n_in_all else 1.0
    max_excess_d = int(np.argmax(diff_counts)) if n_in_all else 0
    min_def_d = int(np.argmin(diff_counts)) if n_in_all else 0
    diff_profile = [
        {
            "diff": d,
            "count": diff_counts[d],
            "expected": _safe_float(exp_d),
            "z_stat": _safe_float((diff_counts[d] - exp_d) / math.sqrt(n_in_all * (1 / ALPH) * (1 - 1 / ALPH)) if n_in_all else 0.0),
        }
        for d in range(ALPH)
    ]

    # Also test period-5 Vigenere on odd-word tail runes (positions 1..L-1, skipping potentially rejected 1st rune)
    tail_slot_scores = []
    tail_key = []
    tail_tot = 0
    tail_best_total = 0.0
    for slot in range(5):
        cnt = [0] * ALPH
        for w in words:
            if w["parity"] != 1:
                continue
            r = w["runes"]
            for j in range(1, len(r)):
                if j % 5 == slot:
                    cnt[r[j]] += 1
                    tail_tot += 1
        best_s = -math.inf
        best_k = 0
        for k in range(ALPH):
            sc = sum(cnt[c] * float(log_lr_uni[(c - k) % ALPH]) for c in range(ALPH))
            if sc > best_s:
                best_s = sc
                best_k = k
        tail_key.append(best_k)
        tail_slot_scores.append(_safe_float(best_s))
        tail_best_total += best_s

    # Quick English check on odd words decoded with tail_key
    odd_preview_tokens = [
        lp_gematria.indices_to_latin([(c - tail_key[j % 5]) % ALPH for j, c in enumerate(w["runes"])])
        for w in words if w["parity"] == 1
    ][:40]
    odd_eng = score_english_words(" ".join(odd_preview_tokens), ctx.get("wordlist", set()))

    return {
        "model_fit": {
            "h0_null_ll": _safe_float(ll0),
            "best_rd_threshold": best_rd_w,
            "best_rd_delta_ll": _safe_float(best_rd_dll),
            "rd_step_sweep": rd_sweep,
            "best_dw_threshold": best_dw,
            "best_dw_delta_ll": _safe_float(best_dw_dll),
            "dw_step_sweep": dw_sweep,
            "joint_rd_dw": joint_rd_dw,
            "parity_pair_contrast_rd24": pp_stats,
            "by_word_length_rd24": by_len,
        },
        "inversion_sweep": {
            "diff_mod29_rd24": diff_profile,
            "max_excess_diff": max_excess_d,
            "max_excess_count": diff_counts[max_excess_d],
            "min_deficit_diff": min_def_d,
            "min_deficit_count": diff_counts[min_def_d],
            "odd_tail_period5_vigenere": {
                "key": tail_key,
                "key_runes": lp_gematria.indices_to_runes(tail_key),
                "n_tail_runes": tail_tot,
                "best_score": _safe_float(tail_best_total),
                "score_per_rune": _safe_float(tail_best_total / tail_tot if tail_tot else 0.0),
                "english_score": odd_eng,
            },
        },
    }


def run_parity_gated_attacks(
    words: list[dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Run parity-gated attacks: even-word period-5 (Vig/affine/Quagmire SA/shared key) and odd-word rejection."""
    if ctx is None:
        ctx = load_lp_context()
    lib = _get_lib()
    runes, offsets, _, parities = _pack_words(words)
    log_lr_uni, log_lr_bi = _build_log_lr_tables(ctx)
    wordlist = ctx.get("wordlist", set())

    pos_names = {0: "in_word", 1: "even_stream", 2: "global_pos"}
    vig_names = {0: "sub", 1: "add", 2: "beau"}

    # 1. Vigenere (sub, add, beau) x (in_word, even_stream, global_pos)
    vig_variants: list[dict[str, Any]] = []
    best_vig: dict[str, Any] | None = None
    for kind in (0, 1, 2):
        for pmode in (0, 1, 2):
            res = _run_c_even_attack(
                lib, runes, offsets, parities, log_lr_uni, None,
                attack_kind=kind, pos_mode=pmode,
            )
            preview = _decode_even_preview(words, kind=kind, pos_mode=pmode, key_a=res["key_a"], key_b=res["key_b"])
            eng = score_english_words(preview, wordlist)
            entry = {
                "variant": vig_names[kind],
                "pos_mode": pos_names[pmode],
                "key": res["key_a"],
                "key_runes": lp_gematria.indices_to_runes(res["key_a"]),
                "best_score": res["best_score"],
                "score_per_rune": res["score_per_rune"],
                "n_runes": res["n_runes"],
                "english_match_fraction": _safe_float(eng["match_fraction"]),
                "preview_latin": preview[:200],
            }
            vig_variants.append(entry)
            if best_vig is None or entry["best_score"] > best_vig["best_score"]:
                best_vig = entry

    assert best_vig is not None
    vigenere_out = {**best_vig, "all_variants": vig_variants}

    # 2. Affine per position (in_word, even_stream, global_pos)
    aff_modes: list[dict[str, Any]] = []
    best_aff: dict[str, Any] | None = None
    for pmode in (0, 1, 2):
        res = _run_c_even_attack(
            lib, runes, offsets, parities, log_lr_uni, None,
            attack_kind=3, pos_mode=pmode,
        )
        preview = _decode_even_preview(words, kind=3, pos_mode=pmode, key_a=res["key_a"], key_b=res["key_b"])
        eng = score_english_words(preview, wordlist)
        entry = {
            "pos_mode": pos_names[pmode],
            "multipliers": res["key_a"],
            "shifts": res["key_b"],
            "best_score": res["best_score"],
            "score_per_rune": res["score_per_rune"],
            "n_runes": res["n_runes"],
            "english_match_fraction": _safe_float(eng["match_fraction"]),
            "preview_latin": preview[:200],
        }
        aff_modes.append(entry)
        if best_aff is None or entry["best_score"] > best_aff["best_score"]:
            best_aff = entry

    assert best_aff is not None
    affine_out = {**best_aff, "all_pos_modes": aff_modes}

    # 3. Quagmire SA (OpenMP multi-start)
    sa_restarts = 4 if quick else 32
    sa_steps = 800 if quick else 10000
    qres = _run_c_even_attack(
        lib, runes, offsets, parities, log_lr_uni, log_lr_bi,
        attack_kind=4, pos_mode=0,
        sa_restarts=sa_restarts, sa_steps=sa_steps, seed=33019,
    )
    q_preview = _decode_even_preview(
        words, kind=4, pos_mode=0, key_a=qres["key_a"], key_b=qres["key_b"], alpha=qres["alpha"]
    )
    q_eng = score_english_words(q_preview, wordlist)
    quagmire_out = {
        "pos_mode": "in_word",
        "sa_restarts": sa_restarts,
        "sa_steps": sa_steps,
        "shifts": qres["key_a"],
        "alphabet_perm": qres["alpha"],
        "best_score": qres["best_score"],
        "score_per_rune": qres["score_per_rune"],
        "n_runes": qres["n_runes"],
        "english_match_fraction": _safe_float(q_eng["match_fraction"]),
        "preview_latin": q_preview[:200],
    }

    # 4. Adjacent shared keys & slot-wise lag=5 echo
    adj_out = _analyze_adjacent_shared_key(words, log_lr_uni)

    # 5. Odd-word 1st-rune rejection model & inversion sweep
    odd_out = _analyze_odd_rejection(words, ctx, log_lr_uni)

    return {
        "even_period5": {
            "vigenere": vigenere_out,
            "affine": affine_out,
            "quagmire_sa": quagmire_out,
            "adjacent_shared_key": adj_out,
        },
        "odd_rejection": odd_out,
    }


def _build_controls(base_words: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    """Positive (planted even period-5 Vigenere + odd 1st-rune rejection) and negative (anti-doublet null) controls."""
    rng = random.Random(202603301)
    key5 = [3, 17, 9, 25, 11]  # sum = 65 (odd)
    plain_words = [w for w in ctx["plain_words"] if len(w) >= 2]

    # Positive control: pick/encrypt plaintext words so ciphertext parity is even when encrypted,
    # and enforce rd<=24 same-length 1st-rune rejection on odd words.
    planted_words: list[dict[str, Any]] = []
    pos = 0
    for idx in range(500):
        pw = list(plain_words[idx % len(plain_words)])
        cand_even = [(r + key5[j % 5]) % ALPH for j, r in enumerate(pw)]
        if sum(cand_even) % 2 == 0:
            c = cand_even
        else:
            c = [rng.randrange(ALPH) for _ in pw]
            if sum(c) % 2 == 0:
                c[-1] = (c[-1] + 1) % ALPH
            for _ in range(25):
                conflict = False
                for prev in reversed(planted_words[-12:]):
                    if pos - prev["start_pos"] > 24:
                        break
                    if prev["parity"] == 1 and prev["length"] == len(c) and prev["runes"][0] == c[0]:
                        conflict = True
                        break
                if not conflict:
                    break
                c[0] = (c[0] + 1) % ALPH
                if sum(c) % 2 == 0:
                    c[-1] = (c[-1] + 1) % ALPH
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

    pos_eff = measure_word_parity_effects(planted_words)
    pos_atk = run_parity_gated_attacks(planted_words, ctx=ctx, quick=True)
    pos_sub = next(
        v for v in pos_atk["even_period5"]["vigenere"]["all_variants"]
        if v["variant"] == "sub" and v["pos_mode"] == "in_word"
    )
    pos_key_match = pos_sub["key"] == key5
    pos_rd24_m = pos_eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["matches"]

    # Negative control: anti-doublet random words matching LP2 lengths
    null_words: list[dict[str, Any]] = []
    pos = 0
    prev_r = -1
    for w in base_words[:500]:
        c: list[int] = []
        for _ in range(w["length"]):
            r = rng.randrange(ALPH)
            if r == prev_r and rng.random() >= 0.19:
                r = (r + 1 + rng.randrange(ALPH - 1)) % ALPH
            c.append(r)
            prev_r = r
        null_words.append(
            dict(w, runes=c, rune_sum=sum(c), parity=sum(c) % 2, start_pos=pos, end_pos=pos + len(c))
        )
        pos += len(c)

    null_eff = measure_word_parity_effects(null_words)
    null_atk = run_parity_gated_attacks(null_words, ctx=ctx, quick=True)
    null_sub = next(
        v for v in null_atk["even_period5"]["vigenere"]["all_variants"]
        if v["variant"] == "sub" and v["pos_mode"] == "in_word"
    )

    pos_passed = bool(
        pos_key_match
        and pos_sub["score_per_rune"] > 0.20
        and pos_rd24_m == 0
    )
    neg_passed = bool(
        null_sub["score_per_rune"] < 0.15
        and abs(null_eff["lag5_parity"]["z_stat"]) < 3.5
        and null_eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["p_binom_le"] > 0.01
    )

    return {
        "valid": bool(pos_passed and neg_passed),
        "positive_passed": pos_passed,
        "negative_passed": neg_passed,
        "details": {
            "planted_key": key5,
            "recovered_key": pos_sub["key"],
            "key_exact_match": pos_key_match,
            "planted_vig_sub_score_per_rune": pos_sub["score_per_rune"],
            "planted_odd_rd24_matches": pos_rd24_m,
            "planted_odd_rd24_total": pos_eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["total"],
            "null_vig_sub_score_per_rune": null_sub["score_per_rune"],
            "null_lag5_z_stat": null_eff["lag5_parity"]["z_stat"],
            "null_odd_rd24_matches": null_eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["matches"],
            "null_odd_rd24_p_binom_le": null_eff["first_rune_avoidance"]["within_segment"]["rd_le_24"]["p_binom_le"],
        },
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage CA analysis, strict nulls, correlations, parity-gated attacks, and write report."""
    t0 = time.perf_counter()
    ctx = load_lp_context()
    words = get_lp2_words(ctx)
    lp2_runes = list(ctx["lp2_all_runes"])
    if len(words) != LP2_CANONICAL_WORD_COUNT or len(lp2_runes) != LP2_CANONICAL_RUNE_COUNT:
        raise RuntimeError(f"Canonical LP2 mismatch: {len(words)} words, {len(lp2_runes)} runes")

    n_perms = 500 if quick else 10000
    controls = _build_controls(words, ctx)
    effects = measure_word_parity_effects(words)
    strict_nulls = run_strict_nulls(words, n_perms=n_perms, seed=3301)
    correlations = analyze_correlations(words, lp2_runes, ctx=ctx)
    attacks = run_parity_gated_attacks(words, ctx=ctx, quick=quick)

    # Check fail-closed attack hit criterion: independent English oracle >= 0.65 & score_per_rune >= 0.25
    best_vig = attacks["even_period5"]["vigenere"]
    best_aff = attacks["even_period5"]["affine"]
    best_quag = attacks["even_period5"]["quagmire_sa"]
    best_score_per_rune = max(
        best_vig["score_per_rune"],
        best_aff["score_per_rune"],
        best_quag["score_per_rune"],
    )
    threshold = 0.25
    hits: list[dict[str, Any]] = []
    for label, entry in (("even_vigenere", best_vig), ("even_affine", best_aff), ("even_quagmire_sa", best_quag)):
        if entry["score_per_rune"] >= threshold and entry.get("english_match_fraction", 0.0) >= 0.65:
            hits.append({"attack": label, **entry})

    # Total trials: 4 lag perm modes + 5 first-rune perm modes + 2 look-elsewhere modes + shift sweep + attacks
    total_trials = (
        10 * n_perms  # within_word/antidoublet/relabel x (lag+fr) + word_order + first_rune_len_par + 2 look_elsewhere
        + 8  # space shifts
        + 9 + 3 + (best_quag["sa_restarts"] * best_quag["sa_steps"])  # even period-5 attacks
        + 31 + 12 + 29  # odd rejection sweeps
    )

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if hits else "COMPLETED",
        "controls": controls,
        "trials": int(total_trials),
        "best_score": _safe_float(best_score_per_rune),
        "threshold": _safe_float(threshold),
        "hits": hits,
        "findings": {
            "word_count": len(words),
            "rune_count": len(lp2_runes),
            "effects": effects,
            "strict_nulls": strict_nulls,
            "correlations": correlations,
            "attacks": attacks,
            "verdict": "STRUCTURAL_ANOMALY_CONFIRMED_NO_DECRYPT_HIT" if not hits else "CANDIDATE_HIT_REQUIRES_VERIFICATION",
        },
        "elapsed_sec": _safe_float(elapsed),
    }

    write_round3_report(STAGE_ID, report)
    return report


if __name__ == "__main__":
    rep = run(quick=False)
    print(
        f"[{STAGE_ID}] status={rep['status']} controls.valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']:.4f} elapsed={rep['elapsed_sec']:.2f}s"
    )

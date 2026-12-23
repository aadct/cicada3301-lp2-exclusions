"""Stage CA Split-Aware Null Suite — follows PREREG_CA_SPLIT_NULL.md (commit f5d1892).

Note: earlier commit b96742d cited `f5d1b4d` (pre-rebase hash typo); the pushed
preregistration commit is `f5d1892`. Also, "segments 7..15" in this corpus are
Wulfic's 9 logical LP2 sections spanning all 2,896 words / 12,956 runes across
all 55 unsolved book pages (0..49, 51..55), NOT book pages 7..15.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import math
import time
from collections import Counter
import os
from pathlib import Path
from typing import Any

import numpy as np

from .common import load_lp_context
from .stage_c_common import (
    LP2_CANONICAL_RUNE_COUNT,
    LP2_CANONICAL_WORD_COUNT,
    compile_round3_lib,
    get_lp2_words,
)
from .stage_ca_word_parity import _binom_cdf, _fisher_exact_le, _norm_two_sided_p, _two_prop_z

ALPH = 29

BASE_SEED = 20261222
N_PERMS = 20000
Q_SUPPRESS = 0.8075
P0 = 1.0 / ALPH
PREREG_COMMIT = "f5d1892"
SPLIT_NULL_ALPHA = 0.005
LE_ALPHA = 0.01

GEMATRIA_PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109,
]

ROOT = Path(__file__).resolve().parent.parent
CPP_PATH = Path(__file__).resolve().parent / "stage_ca_split_null_engine.cpp"
SO_PATH = Path(__file__).resolve().parent / "libstage_ca_split_null.so"
OUT_PATH = ROOT / "results" / "stage_ca_split_null.json"

_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    so_path = compile_round3_lib(CPP_PATH, SO_PATH)
    lib = ctypes.CDLL(str(so_path))
    i32p = ctypes.POINTER(ctypes.c_int32)
    f64p = ctypes.POINTER(ctypes.c_double)
    lib.ca_split_null_run.argtypes = [
        i32p, ctypes.c_int32, i32p, i32p, i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_double,
        f64p, i32p, i32p, i32p, i32p, f64p, f64p, f64p,
    ]
    lib.ca_split_null_run.restype = ctypes.c_int32
    _LIB_CACHE = lib
    return lib


def _pack(words: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    flat: list[int] = []
    offsets = [0]
    segments: list[int] = []
    start_pos: list[int] = []
    for w in words:
        flat.extend(int(r) for r in w["runes"])
        offsets.append(len(flat))
        segments.append(int(w["segment"]))
        start_pos.append(int(w["start_pos"]))
    return (
        np.asarray(flat, dtype=np.int32),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(segments, dtype=np.int32),
        np.asarray(start_pos, dtype=np.int32),
    )


def _neglog10_p(p: float) -> float:
    return -math.log10(max(p, 1e-300))


def _measure_targets(words: list[dict[str, Any]]) -> dict[str, Any]:
    # T1: lag=5 even-vs-odd
    eq = [0, 0]
    tot = [0, 0]
    for w in words:
        r = w["runes"]
        n = len(r)
        if n <= 5:
            continue
        p = w["parity"]
        e = sum(1 for i in range(n - 5) if r[i] == r[i + 5])
        eq[p] += e
        tot[p] += n - 5
    r0 = eq[0] / tot[0] if tot[0] else 0.0
    r1 = eq[1] / tot[1] if tot[1] else 0.0
    z_lag5, p_lag5 = _two_prop_z(eq[0], tot[0], eq[1], tot[1])

    # T2/T3/T4/T6: first-rune equality for even (0) and odd (1)
    rd_m = [[0] * 41, [0] * 41]
    rd_t = [[0] * 41, [0] * 41]
    dw_m = [[0] * 11, [0] * 11]
    dw_t = [[0] * 11, [0] * 11]

    for j, wj in enumerate(words):
        pj = wj["parity"]
        sj = wj["start_pos"]
        lj = wj["length"]
        fj = wj["runes"][0]
        segj = wj["segment"]
        for i in range(j - 1, -1, -1):
            wi = words[i]
            if wi["segment"] != segj:
                break
            rd = sj - wi["start_pos"]
            dw = j - i
            if rd > 40 and dw > 10:
                break
            if wi["parity"] != pj or wi["length"] != lj:
                continue
            hit = 1 if wi["runes"][0] == fj else 0
            if rd <= 40:
                rd_t[pj][rd] += 1
                rd_m[pj][rd] += hit
            if dw <= 10:
                dw_t[pj][dw] += 1
                dw_m[pj][dw] += hit

    def _cum(arr: list[int], hi: int, lo: int = 1) -> int:
        return sum(arr[lo : hi + 1])

    odd_rd24_m, odd_rd24_t = _cum(rd_m[1], 24), _cum(rd_t[1], 24)
    odd_rd25_40_m, odd_rd25_40_t = _cum(rd_m[1], 40, 25), _cum(rd_t[1], 40, 25)
    odd_dw5_m, odd_dw5_t = _cum(dw_m[1], 5), _cum(dw_t[1], 5)
    even_rd24_m, even_rd24_t = _cum(rd_m[0], 24), _cum(rd_t[0], 24)
    even_rd25_40_m, even_rd25_40_t = _cum(rd_m[0], 40, 25), _cum(rd_t[0], 40, 25)
    even_dw5_m, even_dw5_t = _cum(dw_m[0], 5), _cum(dw_t[0], 5)

    # T6 max -log10(p_binom_le) over parity in {even, odd}, rd_max in 5..40 and dw_max in 2..10
    best_rd = {"neglog10p": 0.0, "parity": None, "rd_max": None, "m": 0, "t": 0}
    for p in (0, 1):
        cm = ct = 0
        for rd in range(1, 41):
            cm += rd_m[p][rd]
            ct += rd_t[p][rd]
            if rd >= 5 and ct > 0:
                nl = _neglog10_p(_binom_cdf(cm, ct, P0))
                if nl > best_rd["neglog10p"]:
                    best_rd = {"neglog10p": nl, "parity": p, "rd_max": rd, "m": cm, "t": ct}

    best_dw = {"neglog10p": 0.0, "parity": None, "dw_max": None, "m": 0, "t": 0}
    for p in (0, 1):
        cm = ct = 0
        for dw in range(1, 11):
            cm += dw_m[p][dw]
            ct += dw_t[p][dw]
            if dw >= 2 and ct > 0:
                nl = _neglog10_p(_binom_cdf(cm, ct, P0))
                if nl > best_dw["neglog10p"]:
                    best_dw = {"neglog10p": nl, "parity": p, "dw_max": dw, "m": cm, "t": ct}

    # T5: two-proportion |z| over lag in 1..8, mod in 2..29, r in 0..mod-1
    best_t5 = {"max_z": 0.0, "lag": None, "mod": None, "r": None, "k1": 0, "n1": 0, "k2": 0, "n2": 0}
    z_lag5_t5 = 0.0
    valid_cells = 0
    for lag in range(1, 9):
        pairs = []
        e_all = t_all = 0
        for w in words:
            r = w["runes"]
            if len(r) <= lag:
                continue
            e = sum(1 for i in range(len(r) - lag) if r[i] == r[i + lag])
            t = len(r) - lag
            s = sum(r)
            pairs.append((s, e, t))
            e_all += e
            t_all += t
        if t_all <= 1 or e_all <= 0 or e_all >= t_all:
            continue
        p_all = e_all / t_all
        pq = p_all * (1.0 - p_all)
        for mod_m in range(2, 30):
            rk = [0] * mod_m
            rn = [0] * mod_m
            for s, e, t in pairs:
                res = s % mod_m
                rk[res] += e
                rn[res] += t
            for res in range(mod_m):
                n1 = rn[res]
                n2 = t_all - n1
                if n1 <= 0 or n2 <= 0:
                    continue
                if min(n1 * p_all, n1 * (1 - p_all), n2 * p_all, n2 * (1 - p_all)) < 5.0:
                    continue
                valid_cells += 1
                k1 = rk[res]
                k2 = e_all - k1
                se = math.sqrt(pq * (1.0 / n1 + 1.0 / n2))
                z = abs((k1 / n1 - k2 / n2) / se)
                if lag == 5 and mod_m == 2 and res == 0:
                    z_lag5_t5 = z
                if z > best_t5["max_z"]:
                    best_t5 = {"max_z": z, "lag": lag, "mod": mod_m, "r": res, "k1": k1, "n1": n1, "k2": k2, "n2": n2}

    odd_rd24_rate = odd_rd24_m / odd_rd24_t if odd_rd24_t else 0.0
    even_rd24_rate = even_rd24_m / even_rd24_t if even_rd24_t else 0.0
    odd_dw5_rate = odd_dw5_m / odd_dw5_t if odd_dw5_t else 0.0
    even_dw5_rate = even_dw5_m / even_dw5_t if even_dw5_t else 0.0

    z_rd24_oe, p_rd24_oe = _two_prop_z(odd_rd24_m, odd_rd24_t, even_rd24_m, even_rd24_t)
    z_dw5_oe, p_dw5_oe = _two_prop_z(odd_dw5_m, odd_dw5_t, even_dw5_m, even_dw5_t)

    return {
        "T1_lag5_diff": {
            "even_eq": eq[0], "even_tot": tot[0], "even_rate": r0,
            "odd_eq": eq[1], "odd_tot": tot[1], "odd_rate": r1,
            "diff_rate": r0 - r1, "z": z_lag5, "p_two_sided": p_lag5,
        },
        "T2_fr_rd24": {
            "matches": odd_rd24_m, "total": odd_rd24_t, "rate": odd_rd24_rate,
            "expected": odd_rd24_t * P0, "p_binom_le": _binom_cdf(odd_rd24_m, odd_rd24_t, P0),
            "neglog10p": _neglog10_p(_binom_cdf(odd_rd24_m, odd_rd24_t, P0)),
            "rd_25_40_matches": odd_rd25_40_m, "rd_25_40_total": odd_rd25_40_t,
            "rd_25_40_rate": odd_rd25_40_m / odd_rd25_40_t if odd_rd25_40_t else 0.0,
        },
        "T3_fr_dw5": {
            "matches": odd_dw5_m, "total": odd_dw5_t, "rate": odd_dw5_rate,
            "expected": odd_dw5_t * P0, "p_binom_le": _binom_cdf(odd_dw5_m, odd_dw5_t, P0),
            "neglog10p": _neglog10_p(_binom_cdf(odd_dw5_m, odd_dw5_t, P0)),
        },
        "T4_fr_even_control": {
            "rd24_matches": even_rd24_m, "rd24_total": even_rd24_t, "rd24_rate": even_rd24_rate,
            "rd24_p_binom_le": _binom_cdf(even_rd24_m, even_rd24_t, P0),
            "rd_25_40_matches": even_rd25_40_m, "rd_25_40_total": even_rd25_40_t,
            "rd_25_40_rate": even_rd25_40_m / even_rd25_40_t if even_rd25_40_t else 0.0,
            "dw5_matches": even_dw5_m, "dw5_total": even_dw5_t, "dw5_rate": even_dw5_rate,
            "dw5_p_binom_le": _binom_cdf(even_dw5_m, even_dw5_t, P0),
            "odd_minus_even_rd24_diff": odd_rd24_rate - even_rd24_rate,
            "odd_minus_even_rd24_z": z_rd24_oe, "odd_minus_even_rd24_p": p_rd24_oe,
            "odd_minus_even_rd24_fisher_le": _fisher_exact_le(odd_rd24_m, odd_rd24_t, even_rd24_m, even_rd24_t),
            "odd_minus_even_dw5_diff": odd_dw5_rate - even_dw5_rate,
            "odd_minus_even_dw5_z": z_dw5_oe, "odd_minus_even_dw5_p": p_dw5_oe,
            "odd_minus_even_dw5_fisher_le": _fisher_exact_le(odd_dw5_m, odd_dw5_t, even_dw5_m, even_dw5_t),
        },
        "T5_lag_mod_max_z": {
            **best_t5, "z_lag5_mod2": z_lag5_t5, "valid_cells": valid_cells,
        },
        "T6_fr_max_deficit": {
            "rd_grid": best_rd,
            "dw_grid": best_dw,
            "odd_rd24_neglog10p": _neglog10_p(_binom_cdf(odd_rd24_m, odd_rd24_t, P0)),
            "odd_dw5_neglog10p": _neglog10_p(_binom_cdf(odd_dw5_m, odd_dw5_t, P0)),
        },
    }


def _run_null_mode(words: list[dict[str, Any]], mode: int, n_perms: int, seed: int) -> dict[str, np.ndarray]:
    lib = _get_lib()
    runes, offsets, segments, start_pos = _pack(words)
    t1 = np.empty(n_perms, dtype=np.float64)
    t2 = np.empty(n_perms, dtype=np.int32)
    t3 = np.empty(n_perms, dtype=np.int32)
    t4_rd = np.empty(n_perms, dtype=np.int32)
    t4_dw = np.empty(n_perms, dtype=np.int32)
    t5 = np.empty(n_perms, dtype=np.float64)
    t6_rd = np.empty(n_perms, dtype=np.float64)
    t6_dw = np.empty(n_perms, dtype=np.float64)
    rc = lib.ca_split_null_run(
        runes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(runes.size),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        segments.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        start_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(words),
        mode,
        n_perms,
        ctypes.c_uint64(seed),
        ctypes.c_double(Q_SUPPRESS),
        t1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t3.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t4_rd.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t4_dw.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t6_rd.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        t6_dw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise RuntimeError(f"ca_split_null_run mode={mode} failed with rc={rc}")
    return {
        "t1": t1, "t2": t2, "t3": t3,
        "t4_rd": t4_rd, "t4_dw": t4_dw,
        "t5": t5, "t6_rd": t6_rd, "t6_dw": t6_dw,
    }


def _summarize_null(name: str, mode: int, seed: int, obs: dict[str, Any], arrs: dict[str, np.ndarray], n_perms: int) -> dict[str, Any]:
    obs_t1 = float(obs["T1_lag5_diff"]["diff_rate"])
    obs_t2 = int(obs["T2_fr_rd24"]["matches"])
    obs_t3 = int(obs["T3_fr_dw5"]["matches"])
    obs_t4_rd = int(obs["T4_fr_even_control"]["rd24_matches"])
    obs_t4_dw = int(obs["T4_fr_even_control"]["dw5_matches"])
    obs_t5_max = float(obs["T5_lag_mod_max_z"]["max_z"])
    obs_t5_l5 = float(obs["T5_lag_mod_max_z"]["z_lag5_mod2"])
    obs_t6_rd_max = float(obs["T6_fr_max_deficit"]["rd_grid"]["neglog10p"])
    obs_t6_dw_max = float(obs["T6_fr_max_deficit"]["dw_grid"]["neglog10p"])
    obs_t6_rd24 = float(obs["T6_fr_max_deficit"]["odd_rd24_neglog10p"])
    obs_t6_dw5 = float(obs["T6_fr_max_deficit"]["odd_dw5_neglog10p"])

    out: dict[str, Any] = {"name": name, "mode": mode, "seed": seed, "n_perms": n_perms}

    if mode != 3:
        ge1 = int(np.sum(arrs["t1"] >= obs_t1 - 1e-12))
        abs_ge1 = int(np.sum(np.abs(arrs["t1"]) >= abs(obs_t1) - 1e-12))
        out["T1_lag5_diff"] = {
            "obs": obs_t1,
            "ge_count": ge1,
            "p_one_sided": (ge1 + 1) / (n_perms + 1),
            "abs_ge_count": abs_ge1,
            "p_two_sided": (abs_ge1 + 1) / (n_perms + 1),
            "null_mean": float(np.mean(arrs["t1"])),
            "null_std": float(np.std(arrs["t1"])),
            "null_q95": float(np.quantile(arrs["t1"], 0.95)),
            "null_q99": float(np.quantile(arrs["t1"], 0.99)),
            "null_max": float(np.max(arrs["t1"])),
        }

    le2 = int(np.sum(arrs["t2"] <= obs_t2))
    out["T2_fr_rd24"] = {
        "obs_matches": obs_t2,
        "le_count": le2,
        "p_one_sided_le": (le2 + 1) / (n_perms + 1),
        "null_mean": float(np.mean(arrs["t2"])),
        "null_std": float(np.std(arrs["t2"])),
        "null_q01": float(np.quantile(arrs["t2"], 0.01)),
        "null_q05": float(np.quantile(arrs["t2"], 0.05)),
        "null_min": int(np.min(arrs["t2"])),
    }

    le3 = int(np.sum(arrs["t3"] <= obs_t3))
    out["T3_fr_dw5"] = {
        "obs_matches": obs_t3,
        "le_count": le3,
        "p_one_sided_le": (le3 + 1) / (n_perms + 1),
        "null_mean": float(np.mean(arrs["t3"])),
        "null_std": float(np.std(arrs["t3"])),
        "null_q01": float(np.quantile(arrs["t3"], 0.01)),
        "null_q05": float(np.quantile(arrs["t3"], 0.05)),
        "null_min": int(np.min(arrs["t3"])),
    }

    ge4_rd = int(np.sum(arrs["t4_rd"] >= obs_t4_rd))
    ge4_dw = int(np.sum(arrs["t4_dw"] >= obs_t4_dw))
    out["T4_fr_even_control"] = {
        "obs_rd24": obs_t4_rd,
        "null_rd24_mean": float(np.mean(arrs["t4_rd"])),
        "rd24_ge_count": ge4_rd,
        "rd24_p_ge": (ge4_rd + 1) / (n_perms + 1),
        "obs_dw5": obs_t4_dw,
        "null_dw5_mean": float(np.mean(arrs["t4_dw"])),
        "dw5_ge_count": ge4_dw,
        "dw5_p_ge": (ge4_dw + 1) / (n_perms + 1),
    }

    if mode in (1, 2, 4, 6):
        ge5_max = int(np.sum(arrs["t5"] >= obs_t5_max - 1e-12))
        ge5_l5 = int(np.sum(arrs["t5"] >= obs_t5_l5 - 1e-12))
        out["T5_lag_mod_max_z"] = {
            "obs_max_z": obs_t5_max,
            "obs_z_lag5_mod2": obs_t5_l5,
            "max_z_ge_count": ge5_max,
            "p_max_z": (ge5_max + 1) / (n_perms + 1),
            "lag5_mod2_ge_count": ge5_l5,
            "p_lag5_mod2_family_corrected": (ge5_l5 + 1) / (n_perms + 1),
            "null_mean": float(np.mean(arrs["t5"])),
            "null_std": float(np.std(arrs["t5"])),
            "null_q95": float(np.quantile(arrs["t5"], 0.95)),
            "null_q99": float(np.quantile(arrs["t5"], 0.99)),
            "null_max": float(np.max(arrs["t5"])),
        }

    if mode in (1, 2, 3, 4, 6):
        ge6_rd_max = int(np.sum(arrs["t6_rd"] >= obs_t6_rd_max - 1e-12))
        ge6_rd24 = int(np.sum(arrs["t6_rd"] >= obs_t6_rd24 - 1e-12))
        ge6_dw_max = int(np.sum(arrs["t6_dw"] >= obs_t6_dw_max - 1e-12))
        ge6_dw5 = int(np.sum(arrs["t6_dw"] >= obs_t6_dw5 - 1e-12))
        out["T6_fr_max_deficit"] = {
            "rd_grid": {
                "obs_max_neglog10p": obs_t6_rd_max,
                "obs_odd_rd24_neglog10p": obs_t6_rd24,
                "max_ge_count": ge6_rd_max,
                "p_max_grid": (ge6_rd_max + 1) / (n_perms + 1),
                "odd_rd24_ge_count": ge6_rd24,
                "p_odd_rd24_family_corrected": (ge6_rd24 + 1) / (n_perms + 1),
                "null_mean": float(np.mean(arrs["t6_rd"])),
                "null_q95": float(np.quantile(arrs["t6_rd"], 0.95)),
                "null_q99": float(np.quantile(arrs["t6_rd"], 0.99)),
                "null_max": float(np.max(arrs["t6_rd"])),
            },
            "dw_grid": {
                "obs_max_neglog10p": obs_t6_dw_max,
                "obs_odd_dw5_neglog10p": obs_t6_dw5,
                "max_ge_count": ge6_dw_max,
                "p_max_grid": (ge6_dw_max + 1) / (n_perms + 1),
                "odd_dw5_ge_count": ge6_dw5,
                "p_odd_dw5_family_corrected": (ge6_dw5 + 1) / (n_perms + 1),
                "null_mean": float(np.mean(arrs["t6_dw"])),
                "null_q95": float(np.quantile(arrs["t6_dw"], 0.95)),
                "null_q99": float(np.quantile(arrs["t6_dw"], 0.99)),
                "null_max": float(np.max(arrs["t6_dw"])),
            },
        }
    return out


def _diagnostics(words: list[dict[str, Any]]) -> dict[str, Any]:
    # D1: Word-length stratification for T1 (lag=5) + Mantel-Haenszel pooled OR
    buckets: dict[str, list[int]] = {}
    for w in words:
        n = len(w["runes"])
        if n <= 5:
            continue
        b = str(n) if n <= 10 else "11+"
        if b not in buckets:
            buckets[b] = [0, 0, 0, 0]  # even_eq, even_tot, odd_eq, odd_tot
        e = sum(1 for i in range(n - 5) if w["runes"][i] == w["runes"][i + 5])
        t = n - 5
        if w["parity"] == 0:
            buckets[b][0] += e
            buckets[b][1] += t
        else:
            buckets[b][2] += e
            buckets[b][3] += t
    mh_num = mh_den = 0.0
    mh_o = mh_e = mh_v = 0.0
    d1: dict[str, Any] = {"buckets": {}}
    for b in sorted(buckets.keys(), key=lambda x: 99 if x == "11+" else int(x)):
        a, n0, c, n1 = buckets[b]
        bd = n0 - a
        dd = n1 - c
        nt = n0 + n1
        if nt > 1:
            mh_num += (a * dd) / nt
            mh_den += (c * bd) / nt
            mh_o += a
            mh_e += n0 * (a + c) / nt
            mh_v += (n0 * n1 * (a + c) * (bd + dd)) / (nt * nt * (nt - 1))
        z, p = _two_prop_z(a, n0, c, n1)
        d1["buckets"][b] = {
            "even_eq": a, "even_tot": n0, "even_rate": a / n0 if n0 else 0.0,
            "odd_eq": c, "odd_tot": n1, "odd_rate": c / n1 if n1 else 0.0,
            "diff": (a / n0 if n0 else 0.0) - (c / n1 if n1 else 0.0),
            "z": z, "p_two_sided": p,
        }
    mh_z = (mh_o - mh_e) / math.sqrt(mh_v) if mh_v > 0 else 0.0
    d1["mantel_haenszel"] = {
        "pooled_or": mh_num / mh_den if mh_den > 0 else 0.0,
        "z": mh_z,
        "p_two_sided": _norm_two_sided_p(mh_z),
    }

    # D2: First-rune marginal bias for odd vs even words
    d2: dict[str, Any] = {}
    for pname, pv in (("even", 0), ("odd", 1)):
        c = Counter(w["runes"][0] for w in words if w["parity"] == pv)
        nt = sum(c.values())
        exp = nt / ALPH
        chi2 = sum(((c.get(r, 0) - exp) ** 2) / exp for r in range(ALPH))
        coll = sum((c.get(r, 0) / nt) ** 2 for r in range(ALPH))
        d2[pname] = {"n_words": nt, "chi2_28": chi2, "collision_rate": coll, "uniform_1_29": P0}

    # D3: Split-half stability
    mid = len(words) // 2
    d3 = {
        "first_half": {
            "word_range": [0, mid - 1],
            **{k: v for k, v in _measure_targets(words[:mid]).items() if k in ("T1_lag5_diff", "T2_fr_rd24", "T3_fr_dw5", "T4_fr_even_control")},
        },
        "second_half": {
            "word_range": [mid, len(words) - 1],
            **{k: v for k, v in _measure_targets(words[mid:]).items() if k in ("T1_lag5_diff", "T2_fr_rd24", "T3_fr_dw5", "T4_fr_even_control")},
        },
    }

    # D5: Indexing sensitivity (1-indexed & prime-sum parity)
    def _reparity(fn) -> dict[str, Any]:
        alt = [{**w, "parity": fn(w["runes"])} for w in words]
        t = _measure_targets(alt)
        return {k: t[k] for k in ("T1_lag5_diff", "T2_fr_rd24", "T3_fr_dw5")}

    d5 = {
        "idx_0_sum_mod2": _reparity(lambda r: sum(r) & 1),
        "idx_1_sum_mod2": _reparity(lambda r: sum(x + 1 for x in r) & 1),
        "prime_sum_mod2": _reparity(lambda r: sum(GEMATRIA_PRIMES[x] for x in r) & 1),
    }

    return {"D1_word_length_stratification": d1, "D2_first_rune_marginals": d2, "D3_split_half": d3, "D5_indexing_sensitivity": d5}


def _gen_filtered_stream(words: list[dict[str, Any]], rng: np.random.Generator, q: float = Q_SUPPRESS) -> list[dict[str, Any]]:
    out = []
    prev_seg = -1
    prev_r = -1
    for w in words:
        seg = w["segment"]
        if seg != prev_seg:
            prev_seg = seg
            prev_r = -1
        runes = []
        for _ in range(w["length"]):
            r = int(rng.integers(0, ALPH))
            while r == prev_r and float(rng.random()) < q:
                r = int(rng.integers(0, ALPH))
            runes.append(r)
            prev_r = r
        out.append({**w, "runes": runes, "parity": sum(runes) & 1})
    return out


def _run_controls(words: list[dict[str, Any]]) -> dict[str, Any]:
    # P1: plant lag=5 copy excess (+0.10) on even words
    rng1 = np.random.default_rng(BASE_SEED + 9001)
    p1_words = _gen_filtered_stream(words, rng1)
    for w in p1_words:
        if w["parity"] == 0 and len(w["runes"]) > 5:
            r = list(w["runes"])
            for i in range(len(r) - 5):
                if float(rng1.random()) < 0.12:
                    old = r[i + 5]
                    r[i + 5] = r[i]
                    if (sum(r) & 1) != 0:
                        r[i + 5] = old
            w["runes"] = r
            w["parity"] = sum(r) & 1
    p1_obs = _measure_targets(p1_words)
    p1_n1 = _summarize_null("P1_N1", 1, BASE_SEED + 9101, p1_obs, _run_null_mode(p1_words, 1, 2000, BASE_SEED + 9101), 2000)
    p1_n4 = _summarize_null("P1_N4", 4, BASE_SEED + 9104, p1_obs, _run_null_mode(p1_words, 4, 2000, BASE_SEED + 9104), 2000)

    # P2: plant odd equal-length rd<=24 1st-rune avoidance
    rng2 = np.random.default_rng(BASE_SEED + 9002)
    p2_words = _gen_filtered_stream(words, rng2)
    for j, wj in enumerate(p2_words):
        if wj["parity"] != 1 or wj["length"] < 2:
            continue
        forbidden = set()
        for i in range(j - 1, -1, -1):
            wi = p2_words[i]
            if wi["segment"] != wj["segment"] or wj["start_pos"] - wi["start_pos"] > 24:
                break
            if wi["parity"] == 1 and wi["length"] == wj["length"]:
                forbidden.add(wi["runes"][0])
        if wj["runes"][0] in forbidden:
            r = list(wj["runes"])
            candidates = [x for x in range(ALPH) if x not in forbidden and (x & 1) == (r[0] & 1)]
            if candidates:
                r[0] = int(rng2.choice(candidates))
                wj["runes"] = r
                wj["parity"] = sum(r) & 1
    p2_obs = _measure_targets(p2_words)
    p2_n3 = _summarize_null("P2_N3", 3, BASE_SEED + 9203, p2_obs, _run_null_mode(p2_words, 3, 2000, BASE_SEED + 9203), 2000)
    p2_n4 = _summarize_null("P2_N4", 4, BASE_SEED + 9204, p2_obs, _run_null_mode(p2_words, 4, 2000, BASE_SEED + 9204), 2000)

    # C0: pure filtered random stream (seed BASE_SEED + 9999)
    rng0 = np.random.default_rng(BASE_SEED + 9999)
    c0_words = _gen_filtered_stream(words, rng0)
    c0_obs = _measure_targets(c0_words)
    c0_n1 = _summarize_null("C0_N1", 1, BASE_SEED + 9301, c0_obs, _run_null_mode(c0_words, 1, 2000, BASE_SEED + 9301), 2000)
    c0_n3 = _summarize_null("C0_N3", 3, BASE_SEED + 9303, c0_obs, _run_null_mode(c0_words, 3, 2000, BASE_SEED + 9303), 2000)
    c0_n4 = _summarize_null("C0_N4", 4, BASE_SEED + 9304, c0_obs, _run_null_mode(c0_words, 4, 2000, BASE_SEED + 9304), 2000)

    p1_pass = (p1_n1["T1_lag5_diff"]["p_one_sided"] < 0.001) and (p1_n4["T1_lag5_diff"]["p_one_sided"] < 0.001)
    p2_pass = (p2_n3["T2_fr_rd24"]["p_one_sided_le"] < 0.001) and (p2_n4["T2_fr_rd24"]["p_one_sided_le"] < 0.001)
    c0_fp = (
        c0_n1["T1_lag5_diff"]["p_one_sided"] < SPLIT_NULL_ALPHA
        and c0_n4["T1_lag5_diff"]["p_one_sided"] < SPLIT_NULL_ALPHA
        and c0_n1["T5_lag_mod_max_z"]["p_lag5_mod2_family_corrected"] < LE_ALPHA
        and c0_n3["T2_fr_rd24"]["p_one_sided_le"] < SPLIT_NULL_ALPHA
        and c0_n4["T2_fr_rd24"]["p_one_sided_le"] < SPLIT_NULL_ALPHA
    )
    return {
        "valid": bool(p1_pass and p2_pass and not c0_fp),
        "P1_lag5_planted": {
            "passed": bool(p1_pass),
            "obs_diff": p1_obs["T1_lag5_diff"]["diff_rate"],
            "obs_z": p1_obs["T1_lag5_diff"]["z"],
            "n1_p": p1_n1["T1_lag5_diff"]["p_one_sided"],
            "n4_p": p1_n4["T1_lag5_diff"]["p_one_sided"],
        },
        "P2_fr_avoidance_planted": {
            "passed": bool(p2_pass),
            "obs_matches": p2_obs["T2_fr_rd24"]["matches"],
            "obs_total": p2_obs["T2_fr_rd24"]["total"],
            "n3_p": p2_n3["T2_fr_rd24"]["p_one_sided_le"],
            "n4_p": p2_n4["T2_fr_rd24"]["p_one_sided_le"],
        },
        "C0_filtered_random_negative": {
            "passed": bool(not c0_fp),
            "obs_t1_z": c0_obs["T1_lag5_diff"]["z"],
            "obs_t2_matches": c0_obs["T2_fr_rd24"]["matches"],
            "n1_t1_p": c0_n1["T1_lag5_diff"]["p_one_sided"],
            "n4_t1_p": c0_n4["T1_lag5_diff"]["p_one_sided"],
            "n3_t2_p": c0_n3["T2_fr_rd24"]["p_one_sided_le"],
            "n4_t2_p": c0_n4["T2_fr_rd24"]["p_one_sided_le"],
        },
    }


def _classify(nulls: dict[str, Any]) -> dict[str, Any]:
    t1_ps = {k: nulls[k]["T1_lag5_diff"]["p_one_sided"] for k in ("N1", "N2", "N4", "N5", "N6")}
    t2_ps = {k: nulls[k]["T2_fr_rd24"]["p_one_sided_le"] for k in ("N1", "N2", "N3", "N4", "N5", "N6")}
    t3_ps = {k: nulls[k]["T3_fr_dw5"]["p_one_sided_le"] for k in ("N1", "N2", "N3", "N4", "N5", "N6")}

    t1_split_ok = all(v < SPLIT_NULL_ALPHA for v in t1_ps.values())
    t2_split_ok = all(v < SPLIT_NULL_ALPHA for v in t2_ps.values())
    t3_split_ok = all(v < SPLIT_NULL_ALPHA for v in t3_ps.values())

    t5_le_ps = {k: nulls[k]["T5_lag_mod_max_z"]["p_lag5_mod2_family_corrected"] for k in ("N1", "N4", "N6")}
    t6_rd_le_ps = {k: nulls[k]["T6_fr_max_deficit"]["rd_grid"]["p_odd_rd24_family_corrected"] for k in ("N1", "N3", "N4")}
    t6_dw_le_ps = {k: nulls[k]["T6_fr_max_deficit"]["dw_grid"]["p_odd_dw5_family_corrected"] for k in ("N1", "N3", "N4")}

    t5_le_ok = all(v < LE_ALPHA for v in t5_le_ps.values())
    t6_rd_le_ok = all(v < LE_ALPHA for v in t6_rd_le_ps.values())
    t6_dw_le_ok = all(v < LE_ALPHA for v in t6_dw_le_ps.values())

    all_split_ok = t1_split_ok and t2_split_ok and t3_split_ok
    all_le_ok = t5_le_ok and t6_rd_le_ok and t6_dw_le_ok

    if all_split_ok and all_le_ok:
        verdict = "ANOMALY_SURVIVES_SPLIT_NULL_AND_LE"
    elif all_split_ok:
        verdict = "ANOMALY_SURVIVES_SPLIT_NULL_ONLY_POST_HOC_LE"
    else:
        verdict = "EXPLAINED_BY_SPLIT_OR_MARGINALS"

    return {
        "verdict": verdict,
        "T1_split_null_all_lt_0005": t1_split_ok,
        "T1_split_null_ps": t1_ps,
        "T2_split_null_all_lt_0005": t2_split_ok,
        "T2_split_null_ps": t2_ps,
        "T3_split_null_all_lt_0005": t3_split_ok,
        "T3_split_null_ps": t3_ps,
        "T5_lag5_mod2_LE_all_lt_001": t5_le_ok,
        "T5_lag5_mod2_LE_ps": t5_le_ps,
        "T6_rd24_LE_all_lt_001": t6_rd_le_ok,
        "T6_rd24_LE_ps": t6_rd_le_ps,
        "T6_dw5_LE_all_lt_001": t6_dw_le_ok,
        "T6_dw5_LE_ps": t6_dw_le_ps,
    }


def run() -> dict[str, Any]:
    t0 = time.perf_counter()
    ctx = load_lp_context()
    words = get_lp2_words(ctx)
    if len(words) != LP2_CANONICAL_WORD_COUNT or len(ctx["lp2_all_runes"]) != LP2_CANONICAL_RUNE_COUNT:
        raise RuntimeError(f"Canonical LP2 mismatch: {len(words)} words, {len(ctx['lp2_all_runes'])} runes")

    controls = _run_controls(words)
    observed = _measure_targets(words)
    diagnostics = _diagnostics(words)

    null_specs = [
        ("N1", "split_fixed_within_word_shuffle", 1, BASE_SEED + 1000),
        ("N2", "split_fixed_within_word_antidoublet", 2, BASE_SEED + 2000),
        ("N3", "split_conditioned_word_slot_shuffle", 3, BASE_SEED + 3000),
        ("N4", "synthetic_filtered_stream_resplit", 4, BASE_SEED + 4000),
        ("N5", "random_binary_word_split_on_lp2", 5, BASE_SEED + 5000),
        ("N6", "stratified_alphabet_relabel_split", 6, BASE_SEED + 6000),
    ]
    nulls: dict[str, Any] = {}
    for code, name, mode, seed in null_specs:
        arrs = _run_null_mode(words, mode, N_PERMS, seed)
        nulls[code] = _summarize_null(name, mode, seed, observed, arrs, N_PERMS)

    classification = _classify(nulls)
    elapsed = time.perf_counter() - t0
    report = {
        "stage": "stage_ca_split_null",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prereg_file": "PREREG_CA_SPLIT_NULL.md",
        "prereg_commit": PREREG_COMMIT,
        "corpus_ref": "Wulfic/Cicada3301-Liber_Primus@521cb08a",
        "word_count": len(words),
        "rune_count": len(ctx["lp2_all_runes"]),
        "n_perms_per_null": N_PERMS,
        "base_seed": BASE_SEED,
        "q_suppress": Q_SUPPRESS,
        "controls": controls,
        "observed": observed,
        "nulls": nulls,
        "diagnostics": diagnostics,
        "classification": classification,
        "elapsed_sec": round(elapsed, 3),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, OUT_PATH)
    return report


if __name__ == "__main__":
    rep = run()
    print(json.dumps({
        "verdict": rep["classification"]["verdict"],
        "controls_valid": rep["controls"]["valid"],
        "elapsed_sec": rep["elapsed_sec"],
        "classification": rep["classification"],
    }, indent=2))

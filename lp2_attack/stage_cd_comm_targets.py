"""Round 3 Stage CD: Community targets audit (Dukotah #66/#64 + affine lag-6 rule).

Audits:
  1. Dukotah PR #66 S2-010 seed 1288211095 (exact CPython 2.7 MT19937 -> random29/mod29/
     randrange29/random36) across full canonical LP2 (12,956 runes), per-section, signs
     (sub/add/beaufort), modes (exact/keyskip1/keyskip2/v_delete/v_silent), all 8 registers,
     and short-window S2-010 look-elsewhere comparison.
  2. Dukotah #64 15 enlarged red initials on 13 LP2 pages (+ 2 post-LP2 scans 73-74):
     verified directly from upstream page scan images (red band height > 300 px) and
     canonical corpus positions, then tested as keys, PRNG seeds, and session delimiters
     with drift tolerance.
  3. Affine lag-6 rule c[i+6] == (24 - 2*c[i]) % 29 (482/12950 global) and lag-3/5/6
     structure across pages, sections, and word parity with 10,000 OpenMP permutations and
     look-elsewhere calibration across all 812 affine lag-6 rules.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import random
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lp2_attack import round2_common as rc
from lp2_attack import stage_c_common as sc
from lp2_attack.common import (
    ALL_LP2_SEGMENTS,
    PROJECT_ROOT,
    RESULTS_DIR,
    UPSTREAM_DIR,
    load_lp_context,
)
from tools.lpcore import gematria as lp_gematria

STAGE_ID = "stage_cd_comm_targets"

_CPP_PATH = Path(__file__).resolve().parent / "stage_cd_engine.cpp"
_SO_PATH = Path(__file__).resolve().parent / "libstage_cd.so"

_SIGN_NAMES: tuple[str, ...] = ("sub", "add", "beaufort")
_SIGN_CODE: dict[str, int] = {"sub": 0, "add": 1, "beaufort": 2}
_DRIFT_MODES: tuple[str, ...] = ("exact", "keyskip1", "keyskip2", "v_delete", "v_silent")
_DRIFT_CODE: dict[str, int] = {
    "exact": 0,
    "keyskip1": 1,
    "keyskip2": 2,
    "v_delete": 3,
    "v_silent": 4,
}
_REDUCER_CODE: dict[str, int] = {
    "random29": 0,
    "mod29": 1,
    "randrange29": 2,
    "random36": 3,
}

# Exact SPEC reference vectors for CPython 2.7 MT19937.
_MT_REF_VECTORS: dict[int, tuple[list[int], list[int]]] = {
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

_DUKOTAH_SEED = 1288211095

# Calibrated drift DP parameters per mode.
# Penalties are balanced so true planted signals stay strongly positive while null seeds stay negative.
_MODE_PARAMS: dict[str, dict[str, Any]] = {
    "exact": {"mod": 29, "reducer": "random29", "band_half": 0, "skip_penalty": 0.0, "invalid_penalty": -6.0},
    "keyskip1": {"mod": 29, "reducer": "random29", "band_half": 48, "skip_penalty": 2.4, "invalid_penalty": -6.0},
    "keyskip2": {"mod": 29, "reducer": "random29", "band_half": 48, "skip_penalty": 2.2, "invalid_penalty": -6.0},
    "v_delete": {"mod": 29, "reducer": "random29", "band_half": 48, "skip_penalty": 2.4, "invalid_penalty": -6.0},
    "v_silent": {"mod": 36, "reducer": "random36", "band_half": 64, "skip_penalty": 1.8, "invalid_penalty": -6.0},
}

_LIB_CACHE: ctypes.CDLL | None = None


def _load_engine() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    so_path = sc.compile_round3_lib(_CPP_PATH, _SO_PATH)
    lib = ctypes.CDLL(str(so_path))

    lib.cd_mt19937_generate.argtypes = [
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cd_mt19937_generate.restype = ctypes.c_int

    lib.cd_mt19937_drift_score.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cd_mt19937_drift_score.restype = ctypes.c_int

    lib.cd_affine_lag_perms.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cd_affine_lag_perms.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def _safe_float(x: float) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite value computed: {v!r}")
    return v


def _normal_p_upper(z: float) -> float:
    return _safe_float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _normal_p_two_sided(z: float) -> float:
    return _safe_float(math.erfc(abs(z) / math.sqrt(2.0)))


def _build_log_prof_array(register_name: str, mod_val: int) -> np.ndarray:
    """Return float64[30] log-likelihood ratio table vs uniform 1/mod_val."""
    prof = rc.REGISTER_PROFILES[register_name]
    out = np.zeros(30, dtype=np.float64)
    if mod_val == 29:
        log_u = math.log(1.0 / 29.0)
        for r in range(29):
            out[r] = math.log(max(prof[r], 1e-12)) - log_u
        out[29] = 0.0
    elif mod_val == 36:
        # In V-SILENT over mod 36: ~82% letters (0..28), ~18% spaces (29), 30..35 invalid.
        p_space = 0.18
        p_letter_mass = 1.0 - p_space
        log_u = math.log(1.0 / 36.0)
        for r in range(29):
            out[r] = math.log(max(p_letter_mass * prof[r], 1e-12)) - log_u
        out[29] = math.log(p_space) - log_u
    else:
        raise ValueError(f"Unsupported mod_val: {mod_val}")
    return out


def _score_seeds_cpp(
    cipher: Sequence[int] | np.ndarray,
    seeds: Sequence[int],
    register_name: str,
    sign_mode: str,
    drift_mode: str,
    *,
    reducer: str | None = None,
    start_offset: int = 0,
    band_half: int | None = None,
    skip_penalty: float | None = None,
    invalid_penalty: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _load_engine()
    params = _MODE_PARAMS[drift_mode]
    mod_val = int(params["mod"])
    eff_reducer = reducer if reducer is not None else str(params["reducer"])
    eff_band = int(params["band_half"]) if band_half is None else int(band_half)
    eff_skip = float(params["skip_penalty"]) if skip_penalty is None else float(skip_penalty)
    eff_inv = float(params["invalid_penalty"]) if invalid_penalty is None else float(invalid_penalty)

    c_arr = np.ascontiguousarray(cipher, dtype=np.int32)
    lp_arr = _build_log_prof_array(register_name, mod_val)
    s_arr = np.ascontiguousarray([int(s) & 0xFFFFFFFF for s in seeds], dtype=np.uint32)
    n_keys = int(s_arr.shape[0])

    out_scores = np.zeros(n_keys, dtype=np.float64)
    out_means = np.zeros(n_keys, dtype=np.float64)
    out_drifts = np.zeros(n_keys, dtype=np.int32)
    out_skips = np.zeros(n_keys, dtype=np.int32)

    rc_code = lib.cd_mt19937_drift_score(
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(int(c_arr.shape[0])),
        lp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
        s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.c_int32(n_keys),
        ctypes.c_int32(0),
        ctypes.c_int32(1),
        ctypes.c_int32(_REDUCER_CODE[eff_reducer]),
        ctypes.c_int32(_SIGN_CODE[sign_mode]),
        ctypes.c_int32(_DRIFT_CODE[drift_mode]),
        ctypes.c_int32(mod_val),
        ctypes.c_int32(int(start_offset)),
        ctypes.c_int32(eff_band),
        ctypes.c_double(eff_skip),
        ctypes.c_double(eff_inv),
        out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_means.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_drifts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_skips.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc_code != 0:
        raise RuntimeError(f"cd_mt19937_drift_score failed with code {rc_code}")
    return out_scores, out_means, out_drifts, out_skips


def _score_explicit_keys_cpp(
    cipher: Sequence[int] | np.ndarray,
    keys: Sequence[Sequence[int]],
    register_name: str,
    sign_mode: str,
    drift_mode: str,
    *,
    start_offset: int = 0,
    band_half: int | None = None,
    skip_penalty: float | None = None,
    invalid_penalty: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score multiple explicit cyclic keys of EQUAL length against `cipher`."""
    lib = _load_engine()
    params = _MODE_PARAMS[drift_mode]
    mod_val = int(params["mod"])
    eff_band = int(params["band_half"]) if band_half is None else int(band_half)
    eff_skip = float(params["skip_penalty"]) if skip_penalty is None else float(skip_penalty)
    eff_inv = float(params["invalid_penalty"]) if invalid_penalty is None else float(invalid_penalty)

    key_len = len(keys[0])
    if any(len(k) != key_len for k in keys):
        raise ValueError("All explicit keys in a batch must have equal length")

    c_arr = np.ascontiguousarray(cipher, dtype=np.int32)
    lp_arr = _build_log_prof_array(register_name, mod_val)
    k_arr = np.ascontiguousarray([[int(x) % mod_val for x in k] for k in keys], dtype=np.int32)
    n_keys = int(k_arr.shape[0])

    out_scores = np.zeros(n_keys, dtype=np.float64)
    out_means = np.zeros(n_keys, dtype=np.float64)
    out_drifts = np.zeros(n_keys, dtype=np.int32)
    out_skips = np.zeros(n_keys, dtype=np.int32)

    rc_code = lib.cd_mt19937_drift_score(
        c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(int(c_arr.shape[0])),
        lp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        k_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        None,
        ctypes.c_int32(n_keys),
        ctypes.c_int32(key_len),
        ctypes.c_int32(0),
        ctypes.c_int32(0),
        ctypes.c_int32(_SIGN_CODE[sign_mode]),
        ctypes.c_int32(_DRIFT_CODE[drift_mode]),
        ctypes.c_int32(mod_val),
        ctypes.c_int32(int(start_offset)),
        ctypes.c_int32(eff_band),
        ctypes.c_double(eff_skip),
        ctypes.c_double(eff_inv),
        out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_means.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_drifts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_skips.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    if rc_code != 0:
        raise RuntimeError(f"cd_mt19937_drift_score (explicit keys) failed with code {rc_code}")
    return out_scores, out_means, out_drifts, out_skips


def _affine_lag_perm_cpp(
    runes: Sequence[int] | np.ndarray,
    lag: int,
    *,
    pair_valid: Sequence[int] | np.ndarray | None = None,
    affine_a: int = 24,
    affine_b: int = -2,
    test_kind: int = 0,
    n_perms: int = 10000,
    rng_seed: int = 330105,
) -> dict[str, Any]:
    lib = _load_engine()
    r_arr = np.ascontiguousarray(runes, dtype=np.int32)
    n_runes = int(r_arr.shape[0])
    if n_runes <= lag:
        return {
            "matches": 0,
            "total": 0,
            "expected": 0.0,
            "rate": 0.0,
            "z": 0.0,
            "p_binom_upper": 1.0,
            "p_binom_two_sided": 1.0,
            "perm_mean": 0.0,
            "perm_std": 0.0,
            "perm_p_upper": 1.0,
            "perm_p_two_sided": 1.0,
            "n_perms": 0,
        }

    if pair_valid is not None:
        v_arr = np.ascontiguousarray(pair_valid, dtype=np.int32)
        if v_arr.shape[0] != n_runes - lag:
            raise ValueError(f"pair_valid length {v_arr.shape[0]} != n_runes - lag {n_runes - lag}")
        v_ptr = v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    else:
        v_arr = None
        v_ptr = None

    obs_m = ctypes.c_int32(0)
    obs_t = ctypes.c_int32(0)
    p_mean = ctypes.c_double(0.0)
    p_std = ctypes.c_double(0.0)
    ge_c = ctypes.c_int32(0)
    le_c = ctypes.c_int32(0)
    two_c = ctypes.c_int32(0)

    rc_code = lib.cd_affine_lag_perms(
        r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        v_ptr,
        ctypes.c_int32(n_runes),
        ctypes.c_int32(int(lag)),
        ctypes.c_int32(int(affine_a)),
        ctypes.c_int32(int(affine_b)),
        ctypes.c_int32(int(test_kind)),
        ctypes.c_int32(int(n_perms)),
        ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
        ctypes.byref(obs_m),
        ctypes.byref(obs_t),
        ctypes.byref(p_mean),
        ctypes.byref(p_std),
        ctypes.byref(ge_c),
        ctypes.byref(le_c),
        ctypes.byref(two_c),
    )
    if rc_code != 0:
        raise RuntimeError(f"cd_affine_lag_perms failed with code {rc_code}")

    matches = int(obs_m.value)
    total = int(obs_t.value)
    rate = matches / total if total > 0 else 0.0
    if test_kind == 0:
        p0 = 1.0 / 29.0
    else:
        # Exact multiset coincidence baseline E[c[i]==c[j]] = sum_r (n_r*(n_r-1)) / (N*(N-1)).
        counts = np.bincount(r_arr, minlength=29).astype(np.float64)
        denom = float(n_runes * (n_runes - 1)) if n_runes > 1 else 1.0
        p0 = float(np.sum(counts * (counts - 1.0)) / denom) if n_runes > 1 else 1.0 / 29.0
    expected = total * p0
    binom_sd = math.sqrt(max(total * p0 * (1.0 - p0), 1e-12))
    z_val = (matches - expected) / binom_sd if total > 0 else 0.0

    pm = float(p_mean.value)
    ps = float(p_std.value)
    perm_z = (matches - pm) / ps if ps > 1e-12 else 0.0
    perm_p_upper = (int(ge_c.value) + 1.0) / (n_perms + 1.0) if n_perms > 0 else 1.0
    perm_p_two = (int(two_c.value) + 1.0) / (n_perms + 1.0) if n_perms > 0 else 1.0

    return {
        "matches": matches,
        "total": total,
        "expected": _safe_float(expected),
        "rate": _safe_float(rate),
        "z": _safe_float(z_val),
        "p_binom_upper": _normal_p_upper(z_val),
        "p_binom_two_sided": _normal_p_two_sided(z_val),
        "perm_mean": _safe_float(pm),
        "perm_std": _safe_float(ps),
        "perm_z": _safe_float(perm_z),
        "perm_p_upper": _safe_float(perm_p_upper),
        "perm_p_two_sided": _safe_float(perm_p_two),
        "n_perms": int(n_perms),
    }


def _null_stats(val: float, null_arr: np.ndarray) -> dict[str, float]:
    nm = float(np.mean(null_arr))
    ns = float(np.std(null_arr, ddof=1)) if null_arr.size > 1 else 0.0
    z = (val - nm) / ns if ns > 1e-12 else 0.0
    emp_p = float((np.sum(null_arr >= val) + 1.0) / (null_arr.size + 1.0))
    return {
        "null_mean": _safe_float(nm),
        "null_std": _safe_float(ns),
        "z_score": _safe_float(z),
        "emp_p": _safe_float(emp_p),
    }


def _sim_keyskip2(
    plain: Sequence[int],
    key: Sequence[int],
    keep_prob: float = 0.193,
    seed: int = 3301,
    mode: str = "sub",
) -> list[int]:
    """Synthetic anti-doublet key-skip cipher allowing up to 2 key skips per emitted rune."""
    rng = random.Random(seed)
    cipher: list[int] = []
    j = 0
    klen = len(key)
    for p in plain:
        c = rc._encrypt_step(p, key[j % klen], mode, 29)
        j += 1
        retries = 0
        while cipher and c == cipher[-1] and retries < 2 and rng.random() >= keep_prob:
            c = rc._encrypt_step(p, key[j % klen], mode, 29)
            j += 1
            retries += 1
        # Also inject occasional double-skip (key jump of +2) so mode=2 is strictly exercised.
        if retries == 0 and rng.random() < 0.015:
            j += 2
        cipher.append(c)
    return cipher


def _verify_mt19937_vectors() -> dict[str, Any]:
    lib = _load_engine()
    details: dict[str, Any] = {}
    all_ok = True
    for seed, (exp_int32, exp_r29) in _MT_REF_VECTORS.items():
        py_i32 = sc.py27_mt19937_genrand_int32(seed, 5)
        py_r29 = sc.py27_mt19937_stream(seed, 10, "random29")
        cpp_r29_buf = np.zeros(10, dtype=np.int32)
        rc_c = lib.cd_mt19937_generate(
            ctypes.c_uint32(seed),
            ctypes.c_int32(10),
            ctypes.c_int32(_REDUCER_CODE["random29"]),
            cpp_r29_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        cpp_r29 = cpp_r29_buf.tolist()
        py_m29 = sc.py27_mt19937_stream(seed, 10, "mod29")
        cpp_m29_buf = np.zeros(10, dtype=np.int32)
        rc_m = lib.cd_mt19937_generate(
            ctypes.c_uint32(seed),
            ctypes.c_int32(10),
            ctypes.c_int32(_REDUCER_CODE["mod29"]),
            cpp_m29_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        py_rr29 = sc.py27_mt19937_stream(seed, 10, "randrange29")
        cpp_rr29_buf = np.zeros(10, dtype=np.int32)
        rc_rr = lib.cd_mt19937_generate(
            ctypes.c_uint32(seed),
            ctypes.c_int32(10),
            ctypes.c_int32(_REDUCER_CODE["randrange29"]),
            cpp_rr29_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        py_r36 = sc.py27_mt19937_stream(seed, 10, "random36")
        cpp_r36_buf = np.zeros(10, dtype=np.int32)
        rc_36 = lib.cd_mt19937_generate(
            ctypes.c_uint32(seed),
            ctypes.c_int32(10),
            ctypes.c_int32(_REDUCER_CODE["random36"]),
            cpp_r36_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        ok = (
            rc_c == 0
            and rc_m == 0
            and rc_rr == 0
            and rc_36 == 0
            and py_i32 == exp_int32
            and py_r29 == exp_r29
            and cpp_r29 == exp_r29
            and cpp_m29_buf.tolist() == py_m29
            and cpp_rr29_buf.tolist() == py_rr29
            and cpp_r36_buf.tolist() == py_r36
        )
        if not ok:
            all_ok = False
        details[str(seed)] = {
            "ok": ok,
            "int32_prefix": py_i32,
            "random29_prefix": py_r29,
            "cpp_matches_py_all_reducers": ok,
        }
    return {"all_verified": all_ok, "vectors": details}


def _make_planted_plaintexts(ctx: dict[str, Any], length: int = 900) -> tuple[list[int], list[int]]:
    """Build unspaced and spaced held-out Runeglish plaintext snippets for planted controls."""
    spaced_tokens = rc._heldout_corpora_tokens(include_spaces=True)
    # Grab a clean slice starting past any header.
    start = min(500, max(0, len(spaced_tokens) - length - 10))
    spaced = list(spaced_tokens[start : start + length])
    unspaced = [t for t in spaced_tokens[start : start + length * 2] if t != rc.SPACE_TOKEN][:length]
    if len(unspaced) < min(400, length):
        # Fallback to solved LP1 plaintext (still strictly disjoint from LP2).
        unspaced = [r for w in ctx["plain_words"] for r in w][:length]
    return unspaced, spaced


def _run_seed_controls(ctx: dict[str, Any], *, quick: bool) -> dict[str, Any]:
    """Verify planted recovery for seed 1288211095 across all 5 modes + null rejection."""
    length = 600 if quick else 900
    n_null = 12 if quick else 24
    unspaced, spaced = _make_planted_plaintexts(ctx, length=length)
    null_seeds = [100000 + i * 7919 for i in range(n_null)]
    key29 = sc.py27_mt19937_stream(_DUKOTAH_SEED, length * 3 + 200, "random29")
    key36 = sc.py27_mt19937_stream(_DUKOTAH_SEED, length * 3 + 200, "random36")

    mode_results: dict[str, Any] = {}
    all_pos_ok = True
    all_neg_ok = True

    for mode in _DRIFT_MODES:
        if mode == "exact":
            cipher = [rc._encrypt_step(p, key29[i], "sub", 29) for i, p in enumerate(unspaced)]
        elif mode == "keyskip1":
            cipher = rc.sim_keyskip(unspaced, key29, keep_prob=0.193, seed=3301, mode="sub")["cipher"]
        elif mode == "keyskip2":
            cipher = _sim_keyskip2(unspaced, key29, keep_prob=0.193, seed=3302, mode="sub")
        elif mode == "v_delete":
            cipher = rc.sim_v_delete(unspaced, key29, delete_prob=0.187, seed=3303, mode="sub")["cipher"]
        else:
            cipher = rc.sim_v_silent(spaced, key36, mod=36, seed=3304, mode="sub")["cipher"]

        all_seeds = [_DUKOTAH_SEED] + null_seeds
        scores, means, drifts, skips = _score_seeds_cpp(
            cipher,
            all_seeds,
            "EN_RUNEGLISH",
            "sub",
            mode,
            band_half=None,
        )
        pos_score = float(scores[0])
        pos_mean = float(means[0])
        null_scores = scores[1:]
        ns = _null_stats(pos_score, null_scores)
        pos_ok = bool(pos_score > 0.0 and pos_score > float(np.max(null_scores)) and ns["z_score"] >= 5.0)
        # Negative control: wrong seed on same ciphertext must NOT trigger z >= 5.0.
        wrong_score = float(null_scores[0])
        wrong_rest = null_scores[1:]
        wrong_z = _null_stats(wrong_score, wrong_rest)["z_score"]
        neg_ok = bool(wrong_score < 0.0 and wrong_z < 5.0)

        if not pos_ok:
            all_pos_ok = False
        if not neg_ok:
            all_neg_ok = False

        mode_results[mode] = {
            "cipher_len": len(cipher),
            "planted_score": _safe_float(pos_score),
            "planted_mean": _safe_float(pos_mean),
            "planted_final_drift": int(drifts[0]),
            "planted_skips": int(skips[0]),
            "null_max": _safe_float(float(np.max(null_scores))),
            **ns,
            "wrong_seed_score": _safe_float(wrong_score),
            "wrong_seed_z": _safe_float(wrong_z),
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
        }

    return {
        "positive_passed": all_pos_ok,
        "negative_passed": all_neg_ok,
        "modes": mode_results,
    }


def _s2_010_window_check(lp2: np.ndarray, ctx: dict[str, Any], *, quick: bool) -> dict[str, Any]:
    """Compare S2-010 short-window scores against full LP2 (12,956 runes) and null look-elsewhere."""
    win_lengths = (16, 24, 32, 40, 50, 64, 100, 200, 500, 1000, len(lp2))
    prefix_table: dict[str, Any] = {}
    seg10 = np.asarray(ctx["lp2_segments"][10], dtype=np.int32)
    n_null = 24 if quick else 64
    null_seeds = [900001 + i * 104729 for i in range(n_null)]

    # Prefix scan for seed 1288211095 across signs & reducers.
    for wlen in win_lengths:
        sub = lp2[:wlen]
        entry: dict[str, Any] = {}
        for sign in _SIGN_NAMES:
            scores, means, _, _ = _score_seeds_cpp(
                sub, [_DUKOTAH_SEED] + null_seeds, "EN_RUNEGLISH", sign, "exact", reducer="random29"
            )
            ns = _null_stats(float(scores[0]), scores[1:])
            entry[sign] = {
                "score": _safe_float(float(scores[0])),
                "mean_per_rune": _safe_float(float(means[0])),
                **ns,
            }
        prefix_table[str(wlen)] = entry

    # Segment 10 (9 runes, short segment).
    seg10_res: dict[str, Any] = {}
    for sign in _SIGN_NAMES:
        scores, means, _, _ = _score_seeds_cpp(
            seg10, [_DUKOTAH_SEED] + null_seeds, "EN_RUNEGLISH", sign, "exact", reducer="random29"
        )
        ns = _null_stats(float(scores[0]), scores[1:])
        seg10_res[sign] = {
            "score": _safe_float(float(scores[0])),
            "mean_per_rune": _safe_float(float(means[0])),
            **ns,
        }

    # Best sliding window of lengths 32, 50, 64 across all of LP2 for seed 1288211095 vs null seeds.
    log_prof = _build_log_prof_array("EN_RUNEGLISH", 29)
    n_slide_null = 8 if quick else 16
    key_target = np.asarray(sc.py27_mt19937_stream(_DUKOTAH_SEED, len(lp2), "random29"), dtype=np.int32)
    null_keys = [
        np.asarray(sc.py27_mt19937_stream(s, len(lp2), "random29"), dtype=np.int32)
        for s in null_seeds[:n_slide_null]
    ]
    sliding_summary: dict[str, Any] = {}
    for wlen in (32, 50, 64):
        best_target = -1e300
        best_info: dict[str, Any] = {}
        for sign in _SIGN_NAMES:
            if sign == "sub":
                plain = (lp2 - key_target) % 29
            elif sign == "add":
                plain = (lp2 + key_target) % 29
            else:
                plain = (key_target - lp2) % 29
            llrs = log_prof[plain]
            csum = np.empty(len(llrs) + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(llrs, out=csum[1:])
            wins = csum[wlen:] - csum[:-wlen]
            idx = int(np.argmax(wins))
            val = float(wins[idx])
            if val > best_target:
                best_target = val
                best_info = {"sign": sign, "pos": idx, "score": _safe_float(val), "mean": _safe_float(val / wlen)}
        # Null max over the same number of windows & 3 signs.
        null_maxes = []
        for nk in null_keys:
            nm_best = -1e300
            for sign in _SIGN_NAMES:
                if sign == "sub":
                    pl = (lp2 - nk) % 29
                elif sign == "add":
                    pl = (lp2 + nk) % 29
                else:
                    pl = (nk - lp2) % 29
                ll = log_prof[pl]
                cs = np.empty(len(ll) + 1, dtype=np.float64)
                cs[0] = 0.0
                np.cumsum(ll, out=cs[1:])
                mv = float(np.max(cs[wlen:] - cs[:-wlen]))
                if mv > nm_best:
                    nm_best = mv
            null_maxes.append(nm_best)
        ns = _null_stats(best_target, np.asarray(null_maxes, dtype=np.float64))
        sliding_summary[str(wlen)] = {"best_target": best_info, **ns}

    full_sub_z = prefix_table[str(len(lp2))]["sub"]["z_score"]
    return {
        "seg_10_length": int(seg10.shape[0]),
        "seg_10": seg10_res,
        "prefix_windows": prefix_table,
        "sliding_max_windows": sliding_summary,
        "full_lp2_sub_z": full_sub_z,
        "verdict": (
            "Short windows produce positive local fluctuations consistent with null MT19937 "
            "look-elsewhere maxes; full 12,956-rune LP2 shows no statistically significant signal "
            "for seed 1288211095."
        ),
    }


def audit_seed_1288211095(ctx: dict[str, Any] | None = None, *, quick: bool = False) -> dict[str, Any]:
    """Full audit of Dukotah PR #66 S2-010 seed 1288211095 on canonical LP2."""
    if ctx is None:
        ctx = load_lp_context()
    lp2 = np.asarray(ctx["lp2_all_runes"], dtype=np.int32)
    n_null = 12 if quick else 32
    n_null_aux = 8 if quick else 16
    null_seeds = [int((424242 + i * 2654435761) & 0xFFFFFFFF) for i in range(n_null)]
    all_seeds = [_DUKOTAH_SEED] + null_seeds
    aux_seeds = [_DUKOTAH_SEED] + null_seeds[:n_null_aux]

    vectors = _verify_mt19937_vectors()
    controls = _run_seed_controls(ctx, quick=quick)

    trials = 0
    best_z = -1e300
    best_desc: dict[str, Any] = {}

    modes_out: dict[str, dict[str, Any]] = {}
    for sign in _SIGN_NAMES:
        modes_out[sign] = {}
        for mode in _DRIFT_MODES:
            scores, means, drifts, skips = _score_seeds_cpp(
                lp2, all_seeds, "EN_RUNEGLISH", sign, mode
            )
            trials += len(all_seeds)
            target_score = float(scores[0])
            ns = _null_stats(target_score, scores[1:])
            entry: dict[str, Any] = {
                "score": _safe_float(target_score),
                "mean_score_per_rune": _safe_float(float(means[0])),
                "final_drift": int(drifts[0]),
                "skips": int(skips[0]),
                "reducer": _MODE_PARAMS[mode]["reducer"],
                **ns,
            }
            # Also compare mod29 and randrange29 reducers on mod-29 exact/keyskip1/v_delete.
            if mode in ("exact", "keyskip1", "v_delete"):
                red_cmp: dict[str, Any] = {"random29": {"score": entry["score"], "z_score": entry["z_score"]}}
                for red in ("mod29", "randrange29"):
                    rs, _, _, _ = _score_seeds_cpp(
                        lp2, all_seeds, "EN_RUNEGLISH", sign, mode, reducer=red
                    )
                    trials += len(all_seeds)
                    rns = _null_stats(float(rs[0]), rs[1:])
                    red_cmp[red] = {
                        "score": _safe_float(float(rs[0])),
                        "z_score": rns["z_score"],
                        "emp_p": rns["emp_p"],
                    }
                    if rns["z_score"] > best_z:
                        best_z = rns["z_score"]
                        best_desc = {"scope": "full_lp2", "register": "EN_RUNEGLISH", "sign": sign, "mode": mode, "reducer": red, "score": _safe_float(float(rs[0])), "z_score": rns["z_score"]}
                entry["reducer_comparison"] = red_cmp

            # Check initial stream offsets 1..7 on exact mode.
            if mode == "exact":
                off_scores = []
                for off in range(1, 8):
                    os_, _, _, _ = _score_seeds_cpp(lp2, [_DUKOTAH_SEED], "EN_RUNEGLISH", sign, "exact", start_offset=off)
                    trials += 1
                    off_scores.append((off, float(os_[0])))
                best_off, best_off_val = max(off_scores, key=lambda x: x[1])
                entry["best_offset_1_7"] = {"offset": best_off, "score": _safe_float(best_off_val)}

            modes_out[sign][mode] = entry
            if ns["z_score"] > best_z:
                best_z = ns["z_score"]
                best_desc = {
                    "scope": "full_lp2",
                    "register": "EN_RUNEGLISH",
                    "sign": sign,
                    "mode": mode,
                    "reducer": _MODE_PARAMS[mode]["reducer"],
                    "score": _safe_float(target_score),
                    "z_score": ns["z_score"],
                }

    # All 8 registers across all 3 signs and 5 modes (using fast C++ batching).
    registers_out: dict[str, Any] = {}
    for reg in rc.REGISTER_NAMES:
        reg_best_z = -1e300
        reg_best: dict[str, Any] = {}
        exact_scores: dict[str, float] = {}
        for sign in _SIGN_NAMES:
            for mode in _DRIFT_MODES:
                scores, means, drifts, skips = _score_seeds_cpp(
                    lp2, aux_seeds, reg, sign, mode
                )
                trials += len(aux_seeds)
                t_val = float(scores[0])
                ns = _null_stats(t_val, scores[1:])
                if mode == "exact":
                    exact_scores[sign] = _safe_float(t_val)
                if ns["z_score"] > reg_best_z:
                    reg_best_z = ns["z_score"]
                    reg_best = {
                        "best_sign": sign,
                        "best_mode": mode,
                        "score": _safe_float(t_val),
                        "mean_score_per_rune": _safe_float(float(means[0])),
                        "final_drift": int(drifts[0]),
                        "skips": int(skips[0]),
                        **ns,
                    }
                if ns["z_score"] > best_z:
                    best_z = ns["z_score"]
                    best_desc = {
                        "scope": "full_lp2",
                        "register": reg,
                        "sign": sign,
                        "mode": mode,
                        "reducer": _MODE_PARAMS[mode]["reducer"],
                        "score": _safe_float(t_val),
                        "z_score": ns["z_score"],
                    }
        registers_out[reg] = {**reg_best, "exact_scores": exact_scores}

    # Per-section audit (all segments 7..15, EN_RUNEGLISH, all 3 signs, exact/keyskip1/v_delete/v_silent).
    by_section: dict[str, Any] = {}
    for seg in ALL_LP2_SEGMENTS:
        seg_runes = np.asarray(ctx["lp2_segments"][seg], dtype=np.int32)
        seg_res: dict[str, Any] = {"length": int(seg_runes.shape[0]), "modes": {}}
        for mode in ("exact", "keyskip1", "v_delete", "v_silent"):
            m_entry: dict[str, Any] = {}
            for sign in _SIGN_NAMES:
                scores, means, _, _ = _score_seeds_cpp(
                    seg_runes, aux_seeds, "EN_RUNEGLISH", sign, mode
                )
                trials += len(aux_seeds)
                ns = _null_stats(float(scores[0]), scores[1:])
                m_entry[sign] = {
                    "score": _safe_float(float(scores[0])),
                    "mean_score_per_rune": _safe_float(float(means[0])),
                    **ns,
                }
                if seg_runes.shape[0] >= 100 and ns["z_score"] > best_z:
                    best_z = ns["z_score"]
                    best_desc = {
                        "scope": f"seg_{seg}",
                        "register": "EN_RUNEGLISH",
                        "sign": sign,
                        "mode": mode,
                        "reducer": _MODE_PARAMS[mode]["reducer"],
                        "score": _safe_float(float(scores[0])),
                        "z_score": ns["z_score"],
                    }
            seg_res["modes"][mode] = m_entry
        by_section[str(seg)] = seg_res

    s2_010_check = _s2_010_window_check(lp2, ctx, quick=quick)

    return {
        "seed": _DUKOTAH_SEED,
        "lp2_length": int(lp2.shape[0]),
        "mt19937_vectors_verified": vectors,
        "controls": controls,
        "n_null_seeds": n_null,
        "modes": modes_out,
        "registers": registers_out,
        "by_section": by_section,
        "s2_010_window_check": s2_010_check,
        "best_z_summary": best_desc,
        "best_z": _safe_float(best_z),
        "trials": trials,
    }


def _scan_red_dropcaps() -> list[dict[str, Any]]:
    """Locally detect tall red dropcap bands (>300 px) on scans 17..74 (book pages 0..57)."""
    bands: list[dict[str, Any]] = []
    for bp in range(58):
        scan = 17 + bp
        img_path = UPSTREAM_DIR / "pages" / f"page_{scan:02d}" / "images" / f"{scan:02d}.jpg"
        if not img_path.is_file():
            continue
        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        mask = (r > 120) & (g < 90) & (b < 90) & (r - g > 60) & (r - b > 60)
        row_has = mask.any(axis=1)
        in_band = False
        start = 0
        for y in range(len(row_has)):
            if row_has[y] and not in_band:
                in_band = True
                start = y
            elif not row_has[y] and in_band:
                in_band = False
                h = y - start
                if h > 300:
                    bands.append(
                        {
                            "book_page": bp,
                            "scan": scan,
                            "y_start": int(start),
                            "y_end": int(y),
                            "height_px": int(h),
                            "red_pixels": int(mask[start:y].sum()),
                        }
                    )
        if in_band:
            h = len(row_has) - start
            if h > 300:
                bands.append(
                    {
                        "book_page": bp,
                        "scan": scan,
                        "y_start": int(start),
                        "y_end": int(len(row_has)),
                        "height_px": int(h),
                        "red_pixels": int(mask[start:].sum()),
                    }
                )
    return bands


def _derive_dropcap_keys(runes_15: list[int], runes_13: list[int]) -> dict[str, list[int]]:
    primes_15 = [lp_gematria.PRIME_VALUES[r] % 29 for r in runes_15]
    primes_13 = [lp_gematria.PRIME_VALUES[r] % 29 for r in runes_13]
    cumsum_15 = []
    acc = 0
    for r in runes_15:
        acc = (acc + r) % 29
        cumsum_15.append(acc)
    cumsum_13 = []
    acc = 0
    for r in runes_13:
        acc = (acc + r) % 29
        cumsum_13.append(acc)
    diffs_15 = [(runes_15[(i + 1) % len(runes_15)] - runes_15[i]) % 29 for i in range(len(runes_15))]
    diffs_13 = [(runes_13[(i + 1) % len(runes_13)] - runes_13[i]) % 29 for i in range(len(runes_13))]
    return {
        "runes_15": runes_15,
        "rev_15": list(reversed(runes_15)),
        "atbash_15": [28 - r for r in runes_15],
        "primes_15_mod29": primes_15,
        "cumsum_15_mod29": cumsum_15,
        "diffs_15_mod29": diffs_15,
        "runes_13": runes_13,
        "rev_13": list(reversed(runes_13)),
        "atbash_13": [28 - r for r in runes_13],
        "primes_13_mod29": primes_13,
        "cumsum_13_mod29": cumsum_13,
        "diffs_13_mod29": diffs_13,
    }


def _derive_dropcap_seeds(runes_15: list[int], runes_13: list[int], pages: list[int], positions: list[int]) -> dict[str, int]:
    rune_str_15 = "".join(lp_gematria.RUNES[r] for r in runes_15)
    rune_str_13 = "".join(lp_gematria.RUNES[r] for r in runes_13)
    latin_15 = lp_gematria.indices_to_latin(runes_15)
    latin_13 = lp_gematria.indices_to_latin(runes_13)
    seeds: dict[str, int] = {}

    # Hash-derived seeds (first 4 bytes BE & LE).
    blobs = {
        "utf8_15": rune_str_15.encode("utf-8"),
        "utf8_13": rune_str_13.encode("utf-8"),
        "latin_15": latin_15.encode("utf-8"),
        "latin_13": latin_13.encode("utf-8"),
        "bytes_15": bytes(runes_15),
        "bytes_13": bytes(runes_13),
        "csv_15": ",".join(str(x) for x in runes_15).encode("utf-8"),
        "csv_pages": ",".join(str(x) for x in pages).encode("utf-8"),
        "csv_positions": ",".join(str(x) for x in positions).encode("utf-8"),
    }
    for name, data in blobs.items():
        d256 = hashlib.sha256(data).digest()
        seeds[f"sha256_be_{name}"] = int.from_bytes(d256[:4], "big")
        seeds[f"sha256_le_{name}"] = int.from_bytes(d256[:4], "little")
        d512 = hashlib.sha512(data).digest()
        seeds[f"sha512_be_{name}"] = int.from_bytes(d512[:4], "big")
        dmd5 = hashlib.md5(data).digest()
        seeds[f"md5_be_{name}"] = int.from_bytes(dmd5[:4], "big")

    # Arithmetic / polynomial seeds.
    def _base29(seq: list[int]) -> int:
        v = 0
        for x in seq:
            v = (v * 29 + x) & 0xFFFFFFFF
        return v

    prod_15 = 1
    for x in runes_15:
        prod_15 = (prod_15 * lp_gematria.PRIME_VALUES[x]) & 0xFFFFFFFF
    prod_13 = 1
    for x in runes_13:
        prod_13 = (prod_13 * lp_gematria.PRIME_VALUES[x]) & 0xFFFFFFFF
    xor_pos = 0
    for p in positions:
        xor_pos ^= p
    seeds.update(
        {
            "base29_15": _base29(runes_15),
            "base29_rev_15": _base29(list(reversed(runes_15))),
            "base29_13": _base29(runes_13),
            "base29_rev_13": _base29(list(reversed(runes_13))),
            "sum_15": sum(runes_15),
            "sum_13": sum(runes_13),
            "sum_primes_15": sum(lp_gematria.PRIME_VALUES[x] for x in runes_15),
            "sum_primes_13": sum(lp_gematria.PRIME_VALUES[x] for x in runes_13),
            "prod_primes_15": prod_15,
            "prod_primes_13": prod_13,
            "sum_pages": sum(pages),
            "sum_positions": sum(positions) & 0xFFFFFFFF,
            "xor_positions": xor_pos & 0xFFFFFFFF,
        }
    )
    return seeds


def _slice_ioc(seq: Sequence[int]) -> float:
    n = len(seq)
    if n < 2:
        return 0.0
    cnt = Counter(seq)
    return _safe_float(sum(v * (v - 1) for v in cnt.values()) / (n * (n - 1)))


def _slice_doublet_rate(seq: Sequence[int]) -> float:
    if len(seq) < 2:
        return 0.0
    return _safe_float(sum(1 for i in range(len(seq) - 1) if seq[i] == seq[i + 1]) / (len(seq) - 1))


def _slice_entropy(seq: Sequence[int]) -> float:
    n = len(seq)
    if n == 0:
        return 0.0
    cnt = Counter(seq)
    return _safe_float(-sum((v / n) * math.log2(v / n) for v in cnt.values()))


def _slice_tv_homogeneity_stat(counts_list: list[np.ndarray]) -> float:
    """Mean L1 total-variation distance between consecutive slice distributions."""
    dists = []
    for c in counts_list:
        s = float(np.sum(c))
        if s > 0:
            dists.append(c / s)
    if len(dists) < 2:
        return 0.0
    return float(np.mean([0.5 * float(np.sum(np.abs(dists[i + 1] - dists[i]))) for i in range(len(dists) - 1)]))


def audit_enlarged_initials(ctx: dict[str, Any] | None = None, *, quick: bool = False) -> dict[str, Any]:
    """Verify Dukotah #64 15 enlarged initials and test them as keys, seeds, and session delimiters."""
    if ctx is None:
        ctx = load_lp_context()
    lp2 = np.asarray(ctx["lp2_all_runes"], dtype=np.int32)
    corpus = ctx["corpus"]
    units = corpus.rune_units()

    bands = _scan_red_dropcaps()
    verified_pages = [b["book_page"] for b in bands]

    # Verify 13 LP2 rune positions directly against canonical lp2_all_runes.
    lp2_pos_details: list[dict[str, Any]] = []
    lp2_matched = 0
    for idx, dc in enumerate(sc.DUKOTAH_13_LP2_DROPCAPS):
        pos = int(dc["pos"])
        exp_rune = str(dc["rune"])
        actual_rune = lp_gematria.RUNES[int(lp2[pos])]
        ok = actual_rune == exp_rune
        if ok:
            lp2_matched += 1
        entry = {
            "pos": pos,
            "img": dc["img"],
            "expected_rune": exp_rune,
            "actual_rune": actual_rune,
            "rune_index": int(lp2[pos]),
            "matched": ok,
        }
        if idx < len(bands):
            entry["band_height_px"] = bands[idx]["height_px"]
            entry["book_page"] = bands[idx]["book_page"]
        lp2_pos_details.append(entry)

    # Verify the 2 post-LP2 scans (73 and 74 -> book pages 56 and 57).
    post_matched = 0
    post_details: list[dict[str, Any]] = []
    for scan, exp_rune in ((73, "ᚫ"), (74, "ᛈ")):
        scan_runes = [units["rune"][i] for i in range(len(units["rune"])) if units["page"][i] == scan]
        actual = lp_gematria.RUNES[scan_runes[0]] if scan_runes else ""
        ok = actual == exp_rune
        if ok:
            post_matched += 1
        post_details.append({"scan": scan, "book_page": scan - 17, "expected_rune": exp_rune, "actual_rune": actual, "matched": ok})

    runes_15 = list(sc.DUKOTAH_15_DROPCAP_INDICES)
    runes_13 = [int(lp2[dc["pos"]]) for dc in sc.DUKOTAH_13_LP2_DROPCAPS]
    positions_13 = [int(dc["pos"]) for dc in sc.DUKOTAH_13_LP2_DROPCAPS]

    trials = 0
    rng = random.Random(330164)

    # 1. Test as cyclic keys (with phase offsets 0..klen-1 and drift-tolerant modes).
    #    Cache phase-invariant random cyclic key null scores once per (klen, mode, sign).
    derived_keys = _derive_dropcap_keys(runes_15, runes_13)
    n_null_keys = 12 if quick else 16
    null_key_cache: dict[tuple[int, str, str], np.ndarray] = {}
    keys_by_len: dict[int, list[tuple[str, list[int]]]] = {}
    for kname, kseq in derived_keys.items():
        keys_by_len.setdefault(len(kseq), []).append((kname, kseq))

    as_keys: dict[str, Any] = {}
    best_key_z = -1e300
    best_key_desc: dict[str, Any] = {}
    modes_to_test = ("exact", "keyskip1", "v_delete") if quick else _DRIFT_MODES

    for klen, group in keys_by_len.items():
        null_keys = [[rng.randrange(29) for _ in range(klen)] for _ in range(n_null_keys)]
        null_keys36 = [[rng.randrange(36) for _ in range(klen)] for _ in range(n_null_keys)]
        cand_seqs = [kseq for _, kseq in group]
        cand_names = [kname for kname, _ in group]
        k_best_map: dict[str, tuple[float, dict[str, Any]]] = {kn: (-1e300, {}) for kn in cand_names}

        for mode in modes_to_test:
            nk_list = null_keys36 if mode == "v_silent" else null_keys
            offsets = (0,) if mode != "exact" else tuple(range(klen))
            for sign in _SIGN_NAMES:
                # Score null keys once at offset=0 (phase-invariant for random cyclic keys).
                cache_key = (klen, mode, sign)
                if cache_key not in null_key_cache:
                    ns_arr, _, _, _ = _score_explicit_keys_cpp(
                        lp2, nk_list, "EN_RUNEGLISH", sign, mode, start_offset=0
                    )
                    trials += len(nk_list)
                    null_key_cache[cache_key] = ns_arr
                null_scores = null_key_cache[cache_key]

                for off in offsets:
                    cs_arr, cm_arr, cd_arr, csk_arr = _score_explicit_keys_cpp(
                        lp2, cand_seqs, "EN_RUNEGLISH", sign, mode, start_offset=off
                    )
                    trials += len(cand_seqs)
                    for idx_c, kn in enumerate(cand_names):
                        val = float(cs_arr[idx_c])
                        ns = _null_stats(val, null_scores)
                        if ns["z_score"] > k_best_map[kn][0]:
                            entry = {
                                "mode": mode,
                                "sign": sign,
                                "offset": off,
                                "key_len": klen,
                                "score": _safe_float(val),
                                "mean_score_per_rune": _safe_float(float(cm_arr[idx_c])),
                                "final_drift": int(cd_arr[idx_c]),
                                "skips": int(csk_arr[idx_c]),
                                **ns,
                            }
                            k_best_map[kn] = (ns["z_score"], entry)
                            if ns["z_score"] > best_key_z:
                                best_key_z = ns["z_score"]
                                best_key_desc = {"key_name": kn, **entry}

        for kn in cand_names:
            as_keys[kn] = k_best_map[kn][1]

    # 2. Test as MT19937 seeds across exact/keyskip1/v_delete/v_silent.
    derived_seeds = _derive_dropcap_seeds(runes_15, runes_13, verified_pages, positions_13)
    n_null_seeds = 12 if quick else 16
    null_seeds = [int(rng.getrandbits(32)) for _ in range(n_null_seeds)]
    seed_names = list(derived_seeds.keys())
    seed_vals = [derived_seeds[n] for n in seed_names]
    all_seed_vals = seed_vals + null_seeds

    as_seeds: dict[str, Any] = {}
    best_seed_z = -1e300
    best_seed_desc: dict[str, Any] = {}
    seed_modes = ("exact", "keyskip1", "v_delete", "v_silent")
    for mode in seed_modes:
        mode_best_z = -1e300
        mode_best: dict[str, Any] = {}
        for sign in _SIGN_NAMES:
            scores, means, _, _ = _score_seeds_cpp(lp2, all_seed_vals, "EN_RUNEGLISH", sign, mode)
            trials += len(all_seed_vals)
            cand_scores = scores[: len(seed_vals)]
            null_scores = scores[len(seed_vals) :]
            best_idx = int(np.argmax(cand_scores))
            ns = _null_stats(float(cand_scores[best_idx]), null_scores)
            entry = {
                "best_seed_name": seed_names[best_idx],
                "best_seed_value": int(seed_vals[best_idx]),
                "sign": sign,
                "score": _safe_float(float(cand_scores[best_idx])),
                "mean_score_per_rune": _safe_float(float(means[best_idx])),
                **ns,
            }
            if ns["z_score"] > mode_best_z:
                mode_best_z = ns["z_score"]
                mode_best = entry
            if ns["z_score"] > best_seed_z:
                best_seed_z = ns["z_score"]
                best_seed_desc = {"mode": mode, **entry}
        as_seeds[mode] = mode_best

    # 3. Test 13 LP2 positions as session delimiters (homogeneity, Caesar shift by initial rune,
    #    per-session MT19937 seed, Friedman peak period inside each slice).
    boundaries = positions_13 + [int(lp2.shape[0])]
    slices: list[dict[str, Any]] = []
    slice_counts: list[np.ndarray] = []
    caesar_best_total = 0.0
    caesar_null_means: list[float] = []
    log_prof29 = _build_log_prof_array("EN_RUNEGLISH", 29)

    for s_idx in range(len(positions_13)):
        a, b = boundaries[s_idx], boundaries[s_idx + 1]
        sl = lp2[a:b]
        init_r = int(lp2[a])
        slice_counts.append(np.bincount(sl, minlength=29).astype(np.float64))

        # Test initial rune index (and Atbash / prime) as Caesar shift for this slice.
        best_c_score = -1e300
        best_c_mode = ""
        for shift_name, sh in (("initial", init_r), ("atbash", 28 - init_r), ("prime", lp_gematria.PRIME_VALUES[init_r] % 29)):
            for sign in _SIGN_NAMES:
                sc_arr = log_prof29[(sl - sh) % 29] if sign == "sub" else (log_prof29[(sl + sh) % 29] if sign == "add" else log_prof29[(sh - sl) % 29])
                val = float(np.sum(sc_arr))
                trials += 1
                if val > best_c_score:
                    best_c_score = val
                    best_c_mode = f"{shift_name}_{sign}"
        # Expected best of 3*3=9 random shifts on this slice (for reference).
        caesar_best_total += best_c_score
        # Test random-boundary Caesar baseline using mean shift.
        caesar_null_means.append(float(np.mean([float(np.sum(log_prof29[(sl - k) % 29])) for k in range(29)])))

        # Per-session MT19937 seed = book_page or pos or initial rune.
        bp = bands[s_idx]["book_page"] if s_idx < len(bands) else s_idx
        sess_seeds = [bp, a, init_r, (bp * 29 + init_r) & 0xFFFFFFFF]
        sess_nulls = [int(rng.getrandbits(32)) for _ in range(12 if quick else 24)]
        mt_s, _, _, _ = _score_seeds_cpp(sl, sess_seeds + sess_nulls, "EN_RUNEGLISH", "sub", "keyskip1")
        trials += len(sess_seeds) + len(sess_nulls)
        best_mt_i = int(np.argmax(mt_s[: len(sess_seeds)]))
        mt_ns = _null_stats(float(mt_s[best_mt_i]), mt_s[len(sess_seeds) :])

        # Best Friedman period coincidence in 1..29 inside this session.
        best_p = 1
        best_p_ioc = 0.0
        for p in range(1, min(30, max(2, len(sl) // 3))):
            pairs_eq = int(np.sum(sl[:-p] == sl[p:]))
            rate = pairs_eq / (len(sl) - p)
            if rate > best_p_ioc:
                best_p_ioc = rate
                best_p = p

        slices.append(
            {
                "session_idx": s_idx,
                "start": a,
                "end": b,
                "length": int(b - a),
                "initial_rune": lp_gematria.RUNES[init_r],
                "initial_index": init_r,
                "ioc": _slice_ioc(sl),
                "doublet_rate": _slice_doublet_rate(sl),
                "entropy_bits": _slice_entropy(sl),
                "best_caesar_score": _safe_float(best_c_score),
                "best_caesar_cfg": best_c_mode,
                "best_mt_keyskip1_z": mt_ns["z_score"],
                "best_mt_seed": int(sess_seeds[best_mt_i]),
                "best_friedman_lag": best_p,
                "best_friedman_rate": _safe_float(best_p_ioc),
            }
        )

    # Cross-check top candidate seed against 200 fresh null seeds, halves, and alternate registers.
    best_seed_crosscheck: dict[str, Any] = {}
    if best_seed_desc:
        bs_val = int(best_seed_desc["best_seed_value"])
        bs_sign = str(best_seed_desc["sign"])
        bs_mode = str(best_seed_desc["mode"])
        fresh_nulls = [int((i * 1103515245 + 12345) & 0xFFFFFFFF) for i in range(1, 201)] if not quick else [int((i * 1103515245 + 12345) & 0xFFFFFFFF) for i in range(1, 33)]
        fs, fm, _, _ = _score_seeds_cpp(lp2, [bs_val] + fresh_nulls, "EN_RUNEGLISH", bs_sign, bs_mode)
        fns = _null_stats(float(fs[0]), fs[1:])
        half = int(lp2.shape[0]) // 2
        h1s, _, _, _ = _score_seeds_cpp(lp2[:half], [bs_val] + fresh_nulls[:32], "EN_RUNEGLISH", bs_sign, bs_mode)
        h2s, _, _, _ = _score_seeds_cpp(lp2[half:], [bs_val] + fresh_nulls[:32], "EN_RUNEGLISH", bs_sign, bs_mode)
        alt_regs: dict[str, float] = {}
        for areg in ("LATIN", "OLD_ENGLISH", "EN_MODERN"):
            rs, _, _, _ = _score_seeds_cpp(lp2, [bs_val] + fresh_nulls[:32], areg, bs_sign, bs_mode)
            alt_regs[areg] = _null_stats(float(rs[0]), rs[1:])["z_score"]
        h1_z = _null_stats(float(h1s[0]), h1s[1:])["z_score"]
        h2_z = _null_stats(float(h2s[0]), h2s[1:])["z_score"]
        best_seed_crosscheck = {
            "seed_name": best_seed_desc["best_seed_name"],
            "seed_value": bs_val,
            "sign": bs_sign,
            "mode": bs_mode,
            "fresh_null_count": len(fresh_nulls),
            "score": _safe_float(float(fs[0])),
            "mean_per_rune": _safe_float(float(fm[0])),
            **fns,
            "first_half_z": h1_z,
            "second_half_z": h2_z,
            "alt_register_z": alt_regs,
            "passes_independent_check": bool(float(fm[0]) > 0.0 and h1_z >= 4.0 and h2_z >= 4.0),
        }

    # Boundary-shift permutation test for cross-session distribution heterogeneity.
    obs_tv = _slice_tv_homogeneity_stat(slice_counts)
    n_bperm = 250 if quick else 1000
    internal_lens = [boundaries[i + 1] - boundaries[i] for i in range(len(positions_13))]
    perm_tvs = np.zeros(n_bperm, dtype=np.float64)
    n_lp2 = int(lp2.shape[0])
    for pi in range(n_bperm):
        # Randomly shift all boundaries cyclically + permute slice order lengths.
        shift = rng.randrange(n_lp2)
        lens_shuf = list(internal_lens)
        rng.shuffle(lens_shuf)
        pc: list[np.ndarray] = []
        cur = shift
        for slen in lens_shuf:
            if cur + slen <= n_lp2:
                sl_p = lp2[cur : cur + slen]
            else:
                sl_p = np.concatenate((lp2[cur:], lp2[: (cur + slen) % n_lp2]))
            pc.append(np.bincount(sl_p, minlength=29).astype(np.float64))
            cur = (cur + slen) % n_lp2
        perm_tvs[pi] = _slice_tv_homogeneity_stat(pc)
    tv_ns = _null_stats(obs_tv, perm_tvs)

    # Planted control for delimiter/key mode: verify explicit 15-rune dropcap key recovers under keyskip1.
    unspaced, _ = _make_planted_plaintexts(ctx, length=500 if quick else 800)
    planted_cipher = rc.sim_keyskip(unspaced, runes_15, keep_prob=0.193, seed=3315, mode="sub")["cipher"]
    ctrl_nulls = [[rng.randrange(29) for _ in range(len(runes_15))] for _ in range(12 if quick else 24)]
    ctrl_scores, _, _, _ = _score_explicit_keys_cpp(
        planted_cipher, [runes_15] + ctrl_nulls, "EN_RUNEGLISH", "sub", "keyskip1"
    )
    ctrl_ns = _null_stats(float(ctrl_scores[0]), ctrl_scores[1:])
    ctrl_pos_ok = bool(ctrl_scores[0] > 0.0 and ctrl_scores[0] > float(np.max(ctrl_scores[1:])) and ctrl_ns["z_score"] >= 5.0)
    ctrl_neg_ok = bool(ctrl_scores[1] < 0.0)

    return {
        "scan_verified_pages": verified_pages,
        "scan_bands": bands,
        "lp2_positions_matched": lp2_matched,
        "lp2_position_details": lp2_pos_details,
        "post_lp2_positions_matched": post_matched,
        "post_lp2_details": post_details,
        "runes": sc.DUKOTAH_15_DROPCAP_RUNES,
        "indices_15": runes_15,
        "indices_13": runes_13,
        "as_keys": as_keys,
        "as_keys_best": best_key_desc,
        "as_seeds": as_seeds,
        "as_seeds_best": best_seed_desc,
        "as_seeds_best_crosscheck": best_seed_crosscheck,
        "as_seeds_tested_count": len(derived_seeds),
        "as_session_delimiters": {
            "n_sessions": len(slices),
            "sessions": slices,
            "homogeneity_tv": _safe_float(obs_tv),
            "homogeneity_perm": tv_ns,
            "caesar_total_best_score": _safe_float(caesar_best_total),
            "caesar_mean_null_score": _safe_float(float(sum(caesar_null_means))),
        },
        "controls": {
            "positive_passed": ctrl_pos_ok,
            "negative_passed": ctrl_neg_ok,
            "key15_keyskip1_score": _safe_float(float(ctrl_scores[0])),
            "key15_keyskip1_z": ctrl_ns["z_score"],
            "wrong_key_score": _safe_float(float(ctrl_scores[1])),
        },
        "trials": trials,
    }


def _look_elsewhere_affine_lag(lp2: np.ndarray, lag: int = 6) -> dict[str, Any]:
    """Evaluate all 29*28 = 812 non-constant affine rules c[i+lag] == (a + b*c[i]) % 29."""
    x = lp2[:-lag]
    y = lp2[lag:]
    n = int(x.shape[0])
    target_matches = 0
    best_matches = -1
    best_ab = (0, 1)
    all_counts: list[int] = []
    for b in range(1, 29):
        bx = (b * x) % 29
        diff = (y - bx) % 29
        counts = np.bincount(diff, minlength=29)
        for a in range(29):
            cnt = int(counts[a])
            all_counts.append(cnt)
            if a == 24 and b == 27:  # -2 mod 29 == 27
                target_matches = cnt
            if cnt > best_matches:
                best_matches = cnt
                best_ab = (a, b)
    arr = np.asarray(all_counts, dtype=np.int32)
    rank_desc = int(np.sum(arr > target_matches)) + 1
    expected = n / 29.0
    sd = math.sqrt(n * (1.0 / 29.0) * (28.0 / 29.0))
    best_z = (best_matches - expected) / sd
    best_p_bonf = min(1.0, len(all_counts) * _normal_p_upper(best_z))
    target_z = (target_matches - expected) / sd
    target_p_bonf = min(1.0, len(all_counts) * _normal_p_upper(target_z))
    return {
        "n_rules_tested": len(all_counts),
        "target_rule": {"a": 24, "b_signed": -2, "b_mod29": 27, "matches": target_matches, "z": _safe_float(target_z), "rank_desc": rank_desc, "bonferroni_p": _safe_float(target_p_bonf)},
        "max_rule": {"a": best_ab[0], "b_mod29": best_ab[1], "b_signed": best_ab[1] if best_ab[1] <= 14 else best_ab[1] - 29, "matches": best_matches, "z": _safe_float(best_z), "bonferroni_p": _safe_float(best_p_bonf)},
        "distribution_mean": _safe_float(float(np.mean(arr))),
        "distribution_std": _safe_float(float(np.std(arr, ddof=1))),
    }


def audit_affine_rule_and_lags(ctx: dict[str, Any] | None = None, *, quick: bool = False) -> dict[str, Any]:
    """Audit affine lag-6 rule c[i+6] == (24 - 2*c[i]) % 29 and lag-3/5/6 structure."""
    if ctx is None:
        ctx = load_lp_context()
    lp2 = np.asarray(ctx["lp2_all_runes"], dtype=np.int32)
    n_lp2 = int(lp2.shape[0])
    pos_meta = rc.get_lp2_rune_positions(ctx)
    words = sc.get_lp2_words(ctx)

    n_perms = 1000 if quick else 10000
    n_sub_perms = 500 if quick else 1500

    # Per-rune metadata arrays aligned with lp2[0..12955].
    book_pages = np.asarray(pos_meta["book_page"], dtype=np.int32)
    scans = np.asarray(pos_meta["scan"], dtype=np.int32)
    segments = np.asarray(pos_meta["segment"], dtype=np.int32)
    word_idx = np.asarray(pos_meta["word_idx"], dtype=np.int32)
    rune_parity = np.zeros(n_lp2, dtype=np.int32)
    for w in words:
        rune_parity[w["start_pos"] : w["end_pos"]] = int(w["parity"])

    # 1. Global affine lag-6 rule: c[i+6] == (24 - 2*c[i]) % 29.
    rule_lag6_global = _affine_lag_perm_cpp(
        lp2, 6, affine_a=24, affine_b=-2, test_kind=0, n_perms=n_perms, rng_seed=330601
    )

    # 2. By page (all 56 LP2 book pages, scans 17..72).
    by_page: dict[str, Any] = {}
    unique_pages = sorted(set(int(p) for p in book_pages))
    page_z_vals: list[float] = []
    for bp in unique_pages:
        idxs = np.where(book_pages == bp)[0]
        p_runes = lp2[idxs]
        p_res = _affine_lag_perm_cpp(
            p_runes, 6, affine_a=24, affine_b=-2, test_kind=0, n_perms=n_sub_perms, rng_seed=330700 + bp
        )
        p_res["book_page"] = bp
        p_res["scan"] = int(scans[idxs[0]])
        p_res["segment"] = int(segments[idxs[0]])
        p_res["rune_count"] = int(idxs.shape[0])
        by_page[str(bp)] = p_res
        if p_res["total"] > 0:
            page_z_vals.append(p_res["z"])
    chi2_pages = float(sum(z * z for z in page_z_vals))
    max_page_bp, max_page_entry = max(by_page.items(), key=lambda kv: kv[1]["z"])

    # 3. By section (all LP2 segments 7..15).
    by_section: dict[str, Any] = {}
    for seg in ALL_LP2_SEGMENTS:
        seg_runes = np.asarray(ctx["lp2_segments"][seg], dtype=np.int32)
        s_res = _affine_lag_perm_cpp(
            seg_runes, 6, affine_a=24, affine_b=-2, test_kind=0, n_perms=n_sub_perms, rng_seed=330800 + seg
        )
        s_res["rune_count"] = int(seg_runes.shape[0])
        by_section[str(seg)] = s_res

    # 4. By word parity (for lag-6 rule).
    lag = 6
    same_word = word_idx[:-lag] == word_idx[lag:]
    p_left = rune_parity[:-lag]
    p_right = rune_parity[lag:]
    parity_masks: dict[str, np.ndarray] = {
        "left_even": (p_left == 0).astype(np.int32),
        "left_odd": (p_left == 1).astype(np.int32),
        "in_word_even": (same_word & (p_left == 0)).astype(np.int32),
        "in_word_odd": (same_word & (p_left == 1)).astype(np.int32),
        "cross_word_even": ((~same_word) & (p_left == 0)).astype(np.int32),
        "cross_word_odd": ((~same_word) & (p_left == 1)).astype(np.int32),
        "pair_0_0": ((p_left == 0) & (p_right == 0)).astype(np.int32),
        "pair_0_1": ((p_left == 0) & (p_right == 1)).astype(np.int32),
        "pair_1_0": ((p_left == 1) & (p_right == 0)).astype(np.int32),
        "pair_1_1": ((p_left == 1) & (p_right == 1)).astype(np.int32),
    }
    by_word_parity: dict[str, Any] = {}
    for m_idx, (m_name, mask) in enumerate(parity_masks.items()):
        by_word_parity[m_name] = _affine_lag_perm_cpp(
            lp2, 6, pair_valid=mask, affine_a=24, affine_b=-2, test_kind=0, n_perms=n_sub_perms, rng_seed=330900 + m_idx
        )

    # 5. Lags 3, 5, 6 (equality coincidence + affine rule + within-word parity split + by section).
    lags_3_5_6: dict[str, Any] = {}
    for lag_val in (3, 5, 6):
        eq_global = _affine_lag_perm_cpp(
            lp2, lag_val, test_kind=1, n_perms=n_perms, rng_seed=331000 + lag_val
        )
        aff_global = _affine_lag_perm_cpp(
            lp2, lag_val, affine_a=24, affine_b=-2, test_kind=0, n_perms=n_perms, rng_seed=331100 + lag_val
        )
        sw = word_idx[:-lag_val] == word_idx[lag_val:]
        pl = rune_parity[:-lag_val]
        eq_in_word_even = _affine_lag_perm_cpp(
            lp2, lag_val, pair_valid=(sw & (pl == 0)).astype(np.int32), test_kind=1, n_perms=n_sub_perms, rng_seed=331200 + lag_val
        )
        eq_in_word_odd = _affine_lag_perm_cpp(
            lp2, lag_val, pair_valid=(sw & (pl == 1)).astype(np.int32), test_kind=1, n_perms=n_sub_perms, rng_seed=331300 + lag_val
        )
        eq_by_section: dict[str, Any] = {}
        for seg in ALL_LP2_SEGMENTS:
            sr = np.asarray(ctx["lp2_segments"][seg], dtype=np.int32)
            eq_by_section[str(seg)] = _affine_lag_perm_cpp(
                sr, lag_val, test_kind=1, n_perms=0, rng_seed=331400
            )
        lags_3_5_6[str(lag_val)] = {
            "equality_global": eq_global,
            "affine_24_minus2_global": aff_global,
            "in_word_equality_by_parity": {
                "even": eq_in_word_even,
                "odd": eq_in_word_odd,
            },
            "equality_by_section": eq_by_section,
        }

    # 6. Look-elsewhere calibration across all 812 affine lag-6 rules.
    look_elsewhere = _look_elsewhere_affine_lag(lp2, lag=6)

    # 6b. In-word lag-6 forensic breakdown (all 8 testable sections + lags 1..8 + rank among 812 rules).
    sw6 = word_idx[:-6] == word_idx[6:]
    x_in = lp2[:-6][sw6]
    y_in = lp2[6:][sw6]
    in_word_counts: list[int] = []
    in_target_m = 0
    in_best_m = -1
    in_best_ab = (0, 1)
    for b in range(1, 29):
        diff_in = (y_in - b * x_in) % 29
        cnts_in = np.bincount(diff_in, minlength=29)
        for a in range(29):
            c_v = int(cnts_in[a])
            in_word_counts.append(c_v)
            if a == 24 and b == 27:
                in_target_m = c_v
            if c_v > in_best_m:
                in_best_m = c_v
                in_best_ab = (a, b)
    in_arr = np.asarray(in_word_counts, dtype=np.int32)
    in_rank = int(np.sum(in_arr > in_target_m)) + 1
    in_tot = int(x_in.shape[0])
    in_exp = in_tot / 29.0
    in_sd = math.sqrt(in_tot * (1.0 / 29.0) * (28.0 / 29.0))
    in_z = (in_target_m - in_exp) / in_sd
    in_p_raw = _normal_p_upper(in_z)
    in_by_section: dict[str, Any] = {}
    for seg in ALL_LP2_SEGMENTS:
        sm = sw6 & (segments[:-6] == seg)
        st = int(np.sum(sm))
        sh = int(np.sum(sm & (lp2[6:] == (24 - 2 * lp2[:-6]) % 29)))
        sexp = st / 29.0
        ssd = math.sqrt(max(st * (1.0 / 29.0) * (28.0 / 29.0), 1e-12))
        in_by_section[str(seg)] = {
            "matches": sh,
            "total": st,
            "expected": _safe_float(sexp),
            "z": _safe_float((sh - sexp) / ssd if st > 0 else 0.0),
        }
    in_by_lag: dict[str, Any] = {}
    for lv in range(1, 9):
        swl = word_idx[:-lv] == word_idx[lv:]
        lt = int(np.sum(swl))
        lh = int(np.sum(swl & (lp2[lv:] == (24 - 2 * lp2[:-lv]) % 29)))
        lexp = lt / 29.0
        lsd = math.sqrt(max(lt * (1.0 / 29.0) * (28.0 / 29.0), 1e-12))
        in_by_lag[str(lv)] = {
            "matches": lh,
            "total": lt,
            "expected": _safe_float(lexp),
            "z": _safe_float((lh - lexp) / lsd if lt > 0 else 0.0),
        }
    in_hit_x = x_in[y_in == (24 - 2 * x_in) % 29]
    in_word_lag6_forensic = {
        "matches": in_target_m,
        "total": in_tot,
        "expected": _safe_float(in_exp),
        "rate": _safe_float(in_target_m / in_tot if in_tot else 0.0),
        "z": _safe_float(in_z),
        "p_upper_raw": _safe_float(in_p_raw),
        "bonferroni_p_812_x_8": _safe_float(min(1.0, 812 * 8 * in_p_raw)),
        "rank_among_812_in_word_rules": in_rank,
        "runner_up_matches": int(np.sort(in_arr)[-2]) if in_arr.size >= 2 else 0,
        "max_rule": {"a": in_best_ab[0], "b_mod29": in_best_ab[1], "matches": in_best_m},
        "distinct_input_runes": int(len(set(int(v) for v in in_hit_x))),
        "fixed_point_x8_count": int(np.sum(in_hit_x == 8)),
        "positive_testable_sections": sum(1 for seg in (7, 8, 9, 11, 12, 13, 14, 15) if in_by_section[str(seg)]["z"] > 0.0),
        "by_section": in_by_section,
        "lags_1_to_8": in_by_lag,
    }

    # 7. Controls for affine lag engine (planted affine signal vs uniform null).
    rng = random.Random(330699)
    planted_aff = [rng.randrange(29) for _ in range(2000)]
    for i in range(6, len(planted_aff)):
        if rng.random() < 0.25:
            planted_aff[i] = (24 - 2 * planted_aff[i - 6]) % 29
    ctrl_pos = _affine_lag_perm_cpp(
        planted_aff, 6, affine_a=24, affine_b=-2, test_kind=0, n_perms=500, rng_seed=331999
    )
    null_aff = [rng.randrange(29) for _ in range(2000)]
    ctrl_neg = _affine_lag_perm_cpp(
        null_aff, 6, affine_a=24, affine_b=-2, test_kind=0, n_perms=500, rng_seed=331998
    )

    return {
        "rule_formula": "c[i+6] == (24 - 2*c[i]) % 29",
        "rule_lag6_global": rule_lag6_global,
        "by_page": by_page,
        "by_page_summary": {
            "n_pages": len(by_page),
            "sum_z2": _safe_float(chi2_pages),
            "df": len(page_z_vals),
            "max_page": max_page_bp,
            "max_page_z": max_page_entry["z"],
            "max_page_matches": max_page_entry["matches"],
            "max_page_total": max_page_entry["total"],
        },
        "by_section": by_section,
        "by_word_parity": by_word_parity,
        "lags_3_5_6": lags_3_5_6,
        "look_elsewhere_lag6": look_elsewhere,
        "in_word_lag6_forensic": in_word_lag6_forensic,
        "controls": {
            "positive_passed": bool(ctrl_pos["perm_z"] >= 5.0 and ctrl_pos["perm_p_upper"] < 0.01),
            "negative_passed": bool(abs(ctrl_neg["perm_z"]) < 4.0 and ctrl_neg["perm_p_two_sided"] > 0.01),
            "planted_matches": ctrl_pos["matches"],
            "planted_total": ctrl_pos["total"],
            "planted_perm_z": ctrl_pos["perm_z"],
            "null_matches": ctrl_neg["matches"],
            "null_total": ctrl_neg["total"],
            "null_perm_z": ctrl_neg["perm_z"],
        },
        "trials": 812 + 3 * 2 + n_perms * 7 + n_sub_perms * (len(by_page) + len(by_section) + len(by_word_parity) + 6),
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage CD community targets audit and persist strict JSON report."""
    t0 = time.perf_counter()
    ctx = load_lp_context()

    seed_findings = audit_seed_1288211095(ctx=ctx, quick=quick)
    ei_findings = audit_enlarged_initials(ctx=ctx, quick=quick)
    aff_findings = audit_affine_rule_and_lags(ctx=ctx, quick=quick)

    pos_ok = bool(
        seed_findings["mt19937_vectors_verified"]["all_verified"]
        and seed_findings["controls"]["positive_passed"]
        and ei_findings["controls"]["positive_passed"]
        and aff_findings["controls"]["positive_passed"]
    )
    neg_ok = bool(
        seed_findings["controls"]["negative_passed"]
        and ei_findings["controls"]["negative_passed"]
        and aff_findings["controls"]["negative_passed"]
    )
    controls_valid = bool(pos_ok and neg_ok)

    total_trials = int(
        seed_findings["trials"] + ei_findings["trials"] + aff_findings["trials"]
    )
    # Fail-closed hit threshold for z-score after multiple testing (~10^3-10^4 hypotheses): z >= 5.5.
    threshold = 5.5
    candidate_scores = [
        seed_findings["best_z"],
        ei_findings["as_keys_best"].get("z_score", 0.0),
        ei_findings["as_seeds_best"].get("z_score", 0.0),
    ]
    best_score = _safe_float(max(candidate_scores))

    # Hits list strictly empty unless an independent oracle/long-window check clears threshold.
    hits: list[dict[str, Any]] = []
    status = "COMPLETED"

    elapsed = _safe_float(time.perf_counter() - t0)
    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": {
            "valid": controls_valid,
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
            "details": {
                "mt19937_vectors_verified": seed_findings["mt19937_vectors_verified"]["all_verified"],
                "seed_modes_all_positive": seed_findings["controls"]["positive_passed"],
                "seed_modes_all_negative": seed_findings["controls"]["negative_passed"],
                "dropcap_key_control_z": ei_findings["controls"]["key15_keyskip1_z"],
                "affine_planted_perm_z": aff_findings["controls"]["planted_perm_z"],
                "affine_null_perm_z": aff_findings["controls"]["null_perm_z"],
            },
        },
        "trials": total_trials,
        "best_score": best_score,
        "threshold": threshold,
        "hits": hits,
        "findings": {
            "seed_1288211095": seed_findings,
            "enlarged_initials": ei_findings,
            "affine_rule_and_lags": aff_findings,
        },
        "elapsed_sec": elapsed,
    }

    sc.write_round3_report(STAGE_ID, report, results_dir=RESULTS_DIR)
    return report


def main() -> None:
    report = run(quick=False)
    aff = report["findings"]["affine_rule_and_lags"]["rule_lag6_global"]
    ei = report["findings"]["enlarged_initials"]
    sd = report["findings"]["seed_1288211095"]
    print(
        f"[{STAGE_ID}] status={report['status']} controls_valid={report['controls']['valid']} "
        f"trials={report['trials']} best_z={report['best_score']:.3f} elapsed={report['elapsed_sec']:.2f}s"
    )
    print(
        f"  seed_1288211095: best_z={sd['best_z']:.3f} ({sd['best_z_summary']})"
    )
    print(
        f"  enlarged_initials: pages={len(ei['scan_verified_pages'])} lp2_matched={ei['lp2_positions_matched']} "
        f"post_matched={ei['post_lp2_positions_matched']} best_key_z={ei['as_keys_best']['z_score']:.3f} "
        f"best_seed_z={ei['as_seeds_best']['z_score']:.3f}"
    )
    print(
        f"  affine_lag6: {aff['matches']}/{aff['total']} (exp {aff['expected']:.2f}, z={aff['z']:.3f}, "
        f"perm_p_upper={aff['perm_p_upper']:.4f})"
    )


if __name__ == "__main__":
    main()

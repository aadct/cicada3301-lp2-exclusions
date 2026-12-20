"""Round 3 Stage CE: T7 doublet generator modeling and drift-tolerant Stage AT re-run."""

from __future__ import annotations

import argparse
import ctypes
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lp2_attack import common, round2_common, stage_at_hints_prng
from lp2_attack.stage_c_common import (
    DUKOTAH_15_DROPCAP_INDICES,
    DUKOTAH_15_DROPCAP_RUNES,
    TESTABLE_SEGMENTS,
    assert_strict_finite,
    compile_round3_lib,
    get_lp2_words,
    write_round3_report,
)

STAGE_ID = "stage_ce_t7_at"
RUNE_MOD = 29
MOD36 = 36
SPACE_TOK = 29
_REJ_LIMIT_29 = 232  # 8 * 29 <= 256
_REJ_LIMIT_36 = 252  # 7 * 36 <= 256

T7_MODEL_NAMES: tuple[str, ...] = (
    "M0_flat_iid",
    "M1_state_reset",
    "M2_two_mode_slip",
    "M3_parity_gated",
    "M4_vdelete_vsilent_f",
)
AT_DRIFT_MODES: tuple[str, ...] = ("keyskip_eps003", "v_delete", "v_silent")
CIPHER_MODE_NAMES: tuple[str, ...] = ("sub", "beaufort", "add")

_CPP_PATH = Path(__file__).resolve().with_name("stage_ce_engine.cpp")
_SO_PATH = Path(__file__).resolve().with_name("libstage_ce.so")
_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    """Compile (if needed) and load `libstage_ce.so` with typed ctypes signatures."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and _SO_PATH.is_file():
        return _LIB_CACHE
    compile_round3_lib(_CPP_PATH, _SO_PATH)
    lib = ctypes.CDLL(str(_SO_PATH))

    lib.ce_sim_t7_models.argtypes = [
        ctypes.c_int,  # model_id
        ctypes.c_int,  # stream_len
        ctypes.c_int,  # n_mc
        ctypes.c_uint64,  # seed
        ctypes.POINTER(ctypes.c_double),  # params
        ctypes.c_int,  # n_params
        ctypes.POINTER(ctypes.c_int),  # word_lengths
        ctypes.POINTER(ctypes.c_int),  # word_parities
        ctypes.c_int,  # n_words
        ctypes.POINTER(ctypes.c_int),  # out_doublets
        ctypes.POINTER(ctypes.c_double),  # out_r1
        ctypes.POINTER(ctypes.c_int),  # out_top3_min
        ctypes.POINTER(ctypes.c_int),  # out_top3_sum
        ctypes.POINTER(ctypes.c_double),  # out_cv_gap
    ]
    lib.ce_sim_t7_models.restype = None

    lib.ce_score_drift_batch.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # keys
        ctypes.c_int,  # n_keys
        ctypes.c_int,  # key_len
        ctypes.POINTER(ctypes.c_int),  # ciphers
        ctypes.POINTER(ctypes.c_int),  # cipher_lens
        ctypes.c_int,  # n_ciphers
        ctypes.c_int,  # max_cipher_len
        ctypes.POINTER(ctypes.c_int),  # cipher_modes
        ctypes.c_int,  # n_cmodes
        ctypes.POINTER(ctypes.c_double),  # q_probs
        ctypes.c_double,  # p_space
        ctypes.c_int,  # mode_kind
        ctypes.c_double,  # epsilon
        ctypes.c_int,  # max_drift
        ctypes.POINTER(ctypes.c_double),  # out_scores
        ctypes.POINTER(ctypes.c_int),  # out_end_drifts
    ]
    lib.ce_score_drift_batch.restype = None

    lib.ce_backtrack_drift.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # key
        ctypes.c_int,  # key_len
        ctypes.POINTER(ctypes.c_int),  # cipher
        ctypes.c_int,  # L
        ctypes.c_int,  # cipher_mode
        ctypes.POINTER(ctypes.c_double),  # q_probs
        ctypes.c_double,  # p_space
        ctypes.c_int,  # mode_kind
        ctypes.c_double,  # epsilon
        ctypes.c_int,  # max_drift
        ctypes.POINTER(ctypes.c_int),  # out_key_idx
        ctypes.POINTER(ctypes.c_double),  # out_score
        ctypes.POINTER(ctypes.c_int),  # out_end_drift
    ]
    lib.ce_backtrack_drift.restype = None

    _LIB_CACHE = lib
    return lib


# ---------------------------------------------------------------------------
# T7 observed statistics & Monte Carlo modeling
# ---------------------------------------------------------------------------


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    denom = math.sqrt(dx * dy)
    return (num / denom) if denom > 0.0 else 0.0


def _compute_t7_observed(lp2_runes: Sequence[int]) -> dict[str, Any]:
    """Compute canonical LP2 doublet and T7 cluster statistics directly from runes."""
    n = len(lp2_runes)
    dpos = [i for i in range(n - 1) if lp2_runes[i] == lp2_runes[i + 1]]
    gaps = [dpos[i + 1] - dpos[i] for i in range(len(dpos) - 1)]
    r1 = _pearson_corr([float(g) for g in gaps[:-1]], [float(g) for g in gaps[1:]])
    mean_g = sum(gaps) / len(gaps)
    denom_c = sum((g - mean_g) ** 2 for g in gaps)
    r1_centered = (
        sum((gaps[i] - mean_g) * (gaps[i + 1] - mean_g) for i in range(len(gaps) - 1)) / denom_c
        if denom_c > 0.0
        else 0.0
    )
    var_g = denom_c / max(1, len(gaps) - 1)
    std_g = math.sqrt(var_g)

    best_i = 0
    best_sum = sum(gaps[:3])
    cur = best_sum
    for i in range(1, len(gaps) - 2):
        cur += gaps[i + 2] - gaps[i - 1]
        if cur > best_sum:
            best_sum = cur
            best_i = i
    win_gaps = [int(x) for x in gaps[best_i : best_i + 3]]
    span = [int(dpos[best_i]), int(dpos[best_i + 3])]
    adj = n - 1
    return {
        "stream_len": int(n),
        "adjacent_pairs": int(adj),
        "doublets": int(len(dpos)),
        "doublet_rate": float(len(dpos) / adj),
        "implied_keep_prob": float((len(dpos) / adj) * RUNE_MOD),
        "gaps": win_gaps,
        "span": span,
        "top3_min": int(min(win_gaps)),
        "top3_sum": int(sum(win_gaps)),
        "max_gap": int(max(gaps)),
        "mean_gap": float(mean_g),
        "std_gap": float(std_g),
        "cv_gap": float(std_g / mean_g) if mean_g > 0.0 else 0.0,
        "r1": float(r1),
        "r1_centered": float(r1_centered),
        "n_gaps": int(len(gaps)),
        "f_rune_freq": float(sum(1 for r in lp2_runes if r == 0) / n),
    }


def _measure_lp2_parity_doublet_rates(
    lp2_runes: Sequence[int],
    words: Sequence[dict[str, Any]],
) -> dict[str, float]:
    """Measure observed anti-doublet leak rates split by even word, odd word, and word boundary."""
    pos_kind = [2] * len(lp2_runes)  # 0=inside even, 1=inside odd, 2=word boundary
    for w in words:
        s = int(w["start_pos"])
        e = int(w["end_pos"])
        par = int(w["parity"]) & 1
        for p in range(s + 1, e):
            pos_kind[p] = par

    counts = [0, 0, 0]
    totals = [0, 0, 0]
    for i in range(1, len(lp2_runes)):
        k = pos_kind[i]
        totals[k] += 1
        if lp2_runes[i] == lp2_runes[i - 1]:
            counts[k] += 1

    return {
        "even_doublets": float(counts[0]),
        "even_pairs": float(totals[0]),
        "keep_even": float((counts[0] / totals[0]) * RUNE_MOD) if totals[0] else 0.1925,
        "odd_doublets": float(counts[1]),
        "odd_pairs": float(totals[1]),
        "keep_odd": float((counts[1] / totals[1]) * RUNE_MOD) if totals[1] else 0.1925,
        "boundary_doublets": float(counts[2]),
        "boundary_pairs": float(totals[2]),
        "keep_boundary": float((counts[2] / totals[2]) * RUNE_MOD) if totals[2] else 0.1925,
    }


def _run_t7_mc(
    model_id: int,
    stream_len: int,
    n_mc: int,
    seed: int,
    params: Sequence[float],
    word_lengths_arr: np.ndarray | None = None,
    word_parities_arr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Call C++/OpenMP `ce_sim_t7_models` and return raw numpy arrays."""
    lib = _get_lib()
    p_arr = np.asarray(params, dtype=np.float64)
    p_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if p_arr.size else None

    if word_lengths_arr is not None and word_parities_arr is not None and word_lengths_arr.size > 0:
        wl_ptr = word_lengths_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        wp_ptr = word_parities_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        n_words = int(word_lengths_arr.size)
    else:
        wl_ptr = ctypes.POINTER(ctypes.c_int)()
        wp_ptr = ctypes.POINTER(ctypes.c_int)()
        n_words = 0

    out_doublets = np.empty(n_mc, dtype=np.int32)
    out_r1 = np.empty(n_mc, dtype=np.float64)
    out_top3_min = np.empty(n_mc, dtype=np.int32)
    out_top3_sum = np.empty(n_mc, dtype=np.int32)
    out_cv_gap = np.empty(n_mc, dtype=np.float64)

    lib.ce_sim_t7_models(
        int(model_id),
        int(stream_len),
        int(n_mc),
        ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF),
        p_ptr,
        int(p_arr.size),
        wl_ptr,
        wp_ptr,
        n_words,
        out_doublets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_r1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_top3_min.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_top3_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_cv_gap.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return {
        "doublets": out_doublets,
        "r1": out_r1,
        "top3_min": out_top3_min,
        "top3_sum": out_top3_sum,
        "cv_gap": out_cv_gap,
    }


def _gaussian_synthetic_loglik(
    sim: dict[str, np.ndarray],
    obs: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Compute regularized 4D multivariate Gaussian synthetic log-likelihood on summary vector.

    Summary vector: [doublets, r1, log1p(top3_min), log1p(top3_sum)].
    """
    d_arr = sim["doublets"].astype(np.float64)
    r_arr = sim["r1"].astype(np.float64)
    t3m_arr = np.log1p(np.maximum(0.0, sim["top3_min"].astype(np.float64)))
    t3s_arr = np.log1p(np.maximum(0.0, sim["top3_sum"].astype(np.float64)))
    mat = np.column_stack([d_arr, r_arr, t3m_arr, t3s_arr])
    y_obs = np.array(
        [
            float(obs["doublets"]),
            float(obs["r1"]),
            math.log1p(float(obs["top3_min"])),
            math.log1p(float(obs["top3_sum"])),
        ],
        dtype=np.float64,
    )
    dim = mat.shape[1]
    mu = np.mean(mat, axis=0)
    cov = np.cov(mat, rowvar=False)
    # Small ridge regularization scaled by diagonal variance prevents singular matrices.
    diag = np.maximum(np.diag(cov), np.array([1.0, 1e-4, 1e-4, 1e-4], dtype=np.float64))
    cov_reg = cov + np.diag(0.02 * diag + 1e-6)
    sign, logdet = np.linalg.slogdet(cov_reg)
    if sign <= 0.0 or not math.isfinite(logdet):
        raise RuntimeError("Synthetic likelihood covariance matrix is not positive definite")
    diff = y_obs - mu
    quad = float(diff @ np.linalg.solve(cov_reg, diff))
    log_lik = -0.5 * (dim * math.log(2.0 * math.pi) + float(logdet) + quad)
    diag_out = {
        "mahalanobis_sq": float(quad),
        "logdet_cov": float(logdet),
        "z_doublets": float(diff[0] / math.sqrt(diag[0])),
        "z_r1": float(diff[1] / math.sqrt(diag[1])),
        "z_log_top3_min": float(diff[2] / math.sqrt(diag[2])),
        "z_log_top3_sum": float(diff[3] / math.sqrt(diag[3])),
    }
    return float(log_lik), diag_out


def _summarize_model_mc(
    sim: dict[str, np.ndarray],
    obs: dict[str, Any],
    *,
    k_params: int,
    params: Sequence[float],
    description: str,
    n_obs_bic: int,
    param_names: Sequence[str] | None = None,
    fixed_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    d = sim["doublets"].astype(np.float64)
    r1 = sim["r1"].astype(np.float64)
    t3m = sim["top3_min"].astype(np.float64)
    t3s = sim["top3_sum"].astype(np.float64)
    cv = sim["cv_gap"].astype(np.float64)
    n_mc = int(d.size)

    obs_r1 = float(obs["r1"])
    obs_t3m = float(obs["top3_min"])
    obs_t3s = float(obs["top3_sum"])
    obs_d = float(obs["doublets"])

    r1_ge = int(np.sum(r1 >= obs_r1))
    t3_ge = int(np.sum(t3m >= obs_t3m))
    t3s_ge = int(np.sum(t3s >= obs_t3s))
    joint_ge = int(np.sum((r1 >= obs_r1) & (t3m >= obs_t3m)))
    near_d = int(np.sum(np.abs(d - obs_d) <= 10.0))

    # Phipson-Smyth unbiased Monte Carlo p-value: (count + 1) / (n_mc + 1).
    p_r1 = (r1_ge + 1.0) / (n_mc + 1.0)
    p_t3 = (t3_ge + 1.0) / (n_mc + 1.0)
    p_t3s = (t3s_ge + 1.0) / (n_mc + 1.0)
    p_joint = (joint_ge + 1.0) / (n_mc + 1.0)

    log_lik, ll_diag = _gaussian_synthetic_loglik(sim, obs)
    aic = 2.0 * k_params - 2.0 * log_lik
    bic = k_params * math.log(max(2, n_obs_bic)) - 2.0 * log_lik

    out = {
        "description": description,
        "k_params": int(k_params),
        "params": [float(x) for x in params],
        "n_mc": n_mc,
        "mean_doublets": float(np.mean(d)),
        "sd_doublets": float(np.std(d, ddof=1)) if n_mc > 1 else 0.0,
        "mean_r1": float(np.mean(r1)),
        "sd_r1": float(np.std(r1, ddof=1)) if n_mc > 1 else 0.0,
        "q95_r1": float(np.quantile(r1, 0.95)),
        "mean_top3_min": float(np.mean(t3m)),
        "mean_top3_sum": float(np.mean(t3s)),
        "mean_cv_gap": float(np.mean(cv)),
        "p_r1_ge_obs": float(p_r1),
        "p_top3_ge_obs": float(p_t3),
        "p_top3_sum_ge_obs": float(p_t3s),
        "joint_tail_p": float(p_joint),
        "joint_tail_count": int(joint_ge),
        "r1_tail_count": int(r1_ge),
        "top3_tail_count": int(t3_ge),
        "frac_doublets_within_10": float(near_d / n_mc),
        "log_lik": float(log_lik),
        "aic": float(aic),
        "bic": float(bic),
        "bic_n_obs": int(n_obs_bic),
        "synthetic_ll_diag": ll_diag,
    }
    if param_names is not None:
        out["param_names"] = list(param_names)
    if fixed_params is not None:
        out["fixed_params"] = {k: float(v) for k, v in fixed_params.items()}
    return out


def _solve_partner_keep(target_mean: float, keep_strict: float, pi_strict: float) -> float | None:
    """Solve pi_strict * keep_strict + (1 - pi_strict) * keep_norm = target_mean."""
    if pi_strict <= 0.0 or pi_strict >= 1.0:
        return None
    kn = (target_mean - pi_strict * keep_strict) / (1.0 - pi_strict)
    if kn < 0.0 or kn > 1.0:
        return None
    return kn


def _calibrate_two_state_model(
    model_id: int,
    stream_len: int,
    obs: dict[str, Any],
    *,
    grid: Sequence[tuple[float, float, float, float]],
    n_cal: int,
    seed: int,
) -> tuple[float, float, float, float]:
    best_ll = -1e30
    best_params = grid[0]
    for idx, params in enumerate(grid):
        sim = _run_t7_mc(model_id, stream_len, n_cal, seed + 1009 * (idx + 1), params)
        ll, _ = _gaussian_synthetic_loglik(sim, obs)
        if ll > best_ll:
            best_ll = ll
            best_params = params
    return best_params


def model_t7_generators(
    ctx: dict[str, Any] | None = None,
    *,
    n_mc: int = 2000,
    seed: int = 3301,
) -> dict[str, Any]:
    """Model the LP2 T7 doublet anomaly across 5 generative mechanisms using C++/OpenMP MC."""
    if ctx is None:
        ctx = common.load_lp_context()
    if n_mc < 100:
        raise ValueError(f"n_mc must be >= 100, got {n_mc}")

    lp2_runes = ctx["lp2_all_runes"]
    words = get_lp2_words(ctx)
    obs = _compute_t7_observed(lp2_runes)
    stream_len = obs["stream_len"]
    keep_obs = obs["implied_keep_prob"]
    n_obs_bic = obs["n_gaps"]
    parity_rates = _measure_lp2_parity_doublet_rates(lp2_runes, words)

    wl_arr = np.array([int(w["length"]) for w in words], dtype=np.int32)
    wp_arr = np.array([int(w["parity"]) for w in words], dtype=np.int32)

    n_cal = max(250, min(500, n_mc // 4))

    # M0: Flat i.i.d. anti-doublet filter (1 parameter: keep_prob).
    m0_params = (keep_obs,)

    # M1: Exponential-relaxation state-reset renewal process (calibrated on independent seed).
    # params: [keep_strict, keep_norm, p_reset, tau].
    # Stationary weight: E[exp(-age/tau)] = p_reset / (1 - (1 - p_reset) * exp(-1/tau)).
    m1_grid: list[tuple[float, float, float, float]] = []
    for p_reset in (0.00020, 0.00040, 0.00075):
        for tau in (500.0, 1200.0, 2400.0):
            w_eff = p_reset / (1.0 - (1.0 - p_reset) * math.exp(-1.0 / tau))
            for keep_strict in (0.00, 0.02, 0.05):
                kn = _solve_partner_keep(keep_obs, keep_strict, w_eff)
                if kn is not None:
                    m1_grid.append((keep_strict, kn, p_reset, tau))
    m1_params = _calibrate_two_state_model(1, stream_len, obs, grid=m1_grid, n_cal=n_cal, seed=seed + 101)

    # M2: Two-mode Markov slip (MMPP) with slow switching across longer/shorter dwell lengths.
    m2_grid: list[tuple[float, float, float, float]] = []
    for p_01 in (0.00018, 0.00032, 0.00055):
        for p_10 in (0.00022, 0.00040, 0.00070):
            pi_1 = p_01 / (p_01 + p_10)
            for keep_b in (0.00, 0.01, 0.03):
                ka = _solve_partner_keep(keep_obs, keep_b, pi_1)
                if ka is not None:
                    m2_grid.append((ka, keep_b, p_01, p_10))
    m2_params = _calibrate_two_state_model(2, stream_len, obs, grid=m2_grid, n_cal=n_cal, seed=seed + 202)

    # M3: Parity-gated word generator using actual canonical LP2 word lengths & parities.
    m3_params = (
        parity_rates["keep_even"],
        parity_rates["keep_odd"],
        parity_rates["keep_boundary"],
        0.06926,  # Hemiize lag-5 even-word echo rate
        0.90,  # Hemiize odd equal-length 1st-rune avoidance strength within rd<=24
    )

    # M4: Composite V-DELETE + V-SILENT (mod 36) + F-interrupter cooldown.
    # Because F-resets fire on raw steps while cooldown decrements on emitted runes
    # (survival rate 1 - p_silent), the exact emitted-rune reset probability uses
    # exponent f_cool_len / (1 - p_silent) so stationary doublets match ~86.
    p_silent = 7.0 / 36.0
    p_f = obs["f_rune_freq"]
    m4_grid: list[tuple[float, float, float, float, float]] = []
    for f_cool_len in (6.0, 12.0, 20.0):
        pi_cool = 1.0 - math.pow(1.0 - p_f, f_cool_len / (1.0 - p_silent))
        for f_cool_keep in (0.02, 0.08):
            kd = _solve_partner_keep(keep_obs, f_cool_keep, pi_cool)
            if kd is not None:
                m4_grid.append((kd, p_silent, p_f, f_cool_keep, f_cool_len))
    best_m4_ll = -1e30
    m4_params = m4_grid[0]
    for idx, params in enumerate(m4_grid):
        sim = _run_t7_mc(4, stream_len, n_cal, seed + 404 + 1009 * (idx + 1), params)
        ll, _ = _gaussian_synthetic_loglik(sim, obs)
        if ll > best_m4_ll:
            best_m4_ll = ll
            m4_params = params

    specs = [
        (
            0,
            "M0_flat_iid",
            m0_params,
            1,
            "Stationary i.i.d. anti-doublet filter matched to LP2 doublet rate (86/12955).",
            None,
            None,
            ("keep_prob",),
            {},
        ),
        (
            1,
            "M1_state_reset",
            m1_params,
            4,
            "Exponential-relaxation state-reset renewal process: keep(t) = keep_norm - (keep_norm - keep_strict)*exp(-t/tau) after resets at rate p_reset.",
            None,
            None,
            ("keep_strict", "keep_norm", "p_reset", "tau"),
            {},
        ),
        (
            2,
            "M2_two_mode_slip",
            m2_params,
            4,
            "Two-mode Markov-modulated slip process (MMPP, geometric dwell times between keep_A and keep_B).",
            None,
            None,
            ("keep_a", "keep_b", "p_01", "p_10"),
            {},
        ),
        (
            3,
            "M3_parity_gated",
            m3_params,
            4,
            "LP2 word-parity-gated model (even/odd/boundary rates, excess lag-5 even echo, fixed odd 1st-rune avoidance).",
            wl_arr,
            wp_arr,
            ("keep_even", "keep_odd", "keep_boundary", "p_echo_even", "p_avoid_odd"),
            {"p_avoid_odd": 0.90},
        ),
        (
            4,
            "M4_vdelete_vsilent_f",
            m4_params,
            4,
            "Composite V-DELETE + mod-36 V-SILENT (fixed p_silent=7/36) + F-interrupter cooldown window.",
            None,
            None,
            ("keep_del", "p_silent", "p_f", "f_cool_keep", "f_cool_len"),
            {"p_silent": 7.0 / 36.0},
        ),
    ]

    t7_models: dict[str, dict[str, Any]] = {}
    for model_id, name, params, k_params, desc, wla, wpa, pnames, fparams in specs:
        # Use fresh independent seed offset for unbiased evaluation (no calibration reuse).
        sim = _run_t7_mc(model_id, stream_len, n_mc, seed + 50000 + model_id * 7919, params, wla, wpa)
        t7_models[name] = _summarize_model_mc(
            sim,
            obs,
            k_params=k_params,
            params=params,
            description=desc,
            n_obs_bic=n_obs_bic,
            param_names=pnames,
            fixed_params=fparams,
        )

    best_by_bic = min(T7_MODEL_NAMES, key=lambda m: t7_models[m]["bic"])
    best_by_aic = min(T7_MODEL_NAMES, key=lambda m: t7_models[m]["aic"])
    best_by_joint = max(T7_MODEL_NAMES, key=lambda m: t7_models[m]["joint_tail_p"])

    # Delta BIC vs M0_flat_iid for transparent hypothesis comparison.
    bic_m0 = t7_models["M0_flat_iid"]["bic"]
    for name in T7_MODEL_NAMES:
        t7_models[name]["delta_bic_vs_m0"] = float(t7_models[name]["bic"] - bic_m0)

    return {
        "t7_observed": obs,
        "lp2_parity_doublet_rates": parity_rates,
        "t7_models": t7_models,
        "best_t7_model": best_by_bic,
        "best_t7_model_by_aic": best_by_aic,
        "best_t7_model_by_joint_tail_p": best_by_joint,
        "likelihood_method": "regularized_4d_gaussian_synthetic_likelihood_on_[doublets,r1,log1p(top3_min),log1p(top3_sum)]",
        "n_mc_eval_per_model": int(n_mc),
        "n_mc_cal_per_candidate": int(n_cal),
        "calibration_grid_sizes": {
            "M1_state_reset": len(m1_grid),
            "M2_two_mode_slip": len(m2_grid),
            "M4_vdelete_vsilent_f": len(m4_grid),
        },
        "total_mc_runs": int(5 * n_mc + (len(m1_grid) + len(m2_grid) + len(m4_grid)) * n_cal),
    }


# ---------------------------------------------------------------------------
# Stage AT drift-tolerant keystream generators & batch scorer
# ---------------------------------------------------------------------------


def _append_bytes_mod(out: list[int], buf: bytes, length: int, mapping: str, mod: int) -> None:
    if mapping == "mod":
        for b in buf:
            out.append(b % mod)
            if len(out) >= length:
                return
    elif mapping == "rejection":
        limit = _REJ_LIMIT_29 if mod == RUNE_MOD else _REJ_LIMIT_36
        for b in buf:
            if b < limit:
                out.append(b % mod)
                if len(out) >= length:
                    return
    else:
        raise ValueError(f"Unsupported mapping {mapping!r}")


def _hash_chain_stream_mod(
    seed: bytes,
    algo: str,
    length: int,
    mode: str,
    mapping: str,
    mod: int,
) -> list[int]:
    if mod == RUNE_MOD:
        return stage_at_hints_prng.hash_chain_stream(seed, algo, length, mode=mode, mapping=mapping)
    out: list[int] = []
    if mode == "counter":
        ctr = 0
        while len(out) < length:
            block = stage_at_hints_prng._digest(algo, seed + ctr.to_bytes(4, "big"))
            _append_bytes_mod(out, block, length, mapping, mod)
            ctr += 1
    else:
        state = stage_at_hints_prng._digest(algo, seed)
        while len(out) < length:
            _append_bytes_mod(out, state, length, mapping, mod)
            if len(out) < length:
                state = stage_at_hints_prng._digest(algo, state)
    return out[:length]


def _prng_stream_mod(
    seed_bytes: bytes,
    seed_int: int,
    algo: str,
    length: int,
    mapping: str,
    mod: int,
) -> list[int]:
    if mod == RUNE_MOD:
        seed_val: int | bytes = seed_bytes if algo == "rc4" else seed_int
        return stage_at_hints_prng.prng_stream(seed_val, algo, length, mapping=mapping)

    name = algo.lower()
    rej_limit = _REJ_LIMIT_36
    out: list[int] = []
    if name == "rc4":
        if mapping == "mod":
            raw = stage_at_hints_prng.rc4_crypt(seed_bytes, bytes(length), drop=0)
            return [b % mod for b in raw]
        raw = stage_at_hints_prng.rc4_crypt(seed_bytes, bytes(max(length * 2, 64)), drop=0)
        _append_bytes_mod(out, raw, length, "rejection", mod)
        extra_drop = len(raw)
        while len(out) < length:
            chunk = stage_at_hints_prng.rc4_crypt(seed_bytes, bytes(max(length, 64)), drop=extra_drop)
            _append_bytes_mod(out, chunk, length, "rejection", mod)
            extra_drop += len(chunk)
        return out[:length]

    if name == "mt19937":
        rng = random.Random(seed_int)
        if mapping == "mod":
            return [rng.randrange(mod) for _ in range(length)]
        while len(out) < length:
            b = rng.getrandbits(8)
            if b < rej_limit:
                out.append(b % mod)
        return out

    mask32 = 0xFFFFFFFF
    mask64 = 0xFFFFFFFFFFFFFFFF
    if name == "glibc_lcg":
        state = seed_int & 0x7FFFFFFF
        while len(out) < length:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            val = (state >> 16) & 0x7FFF
            if mapping == "mod" or (val & 0xFF) < rej_limit:
                out.append((val if mapping == "mod" else (val & 0xFF)) % mod)
        return out

    if name == "nr_lcg":
        state = seed_int & mask32
        while len(out) < length:
            state = (1664525 * state + 1013904223) & mask32
            val = (state >> 16) & 0xFFFF
            if mapping == "mod" or (val & 0xFF) < rej_limit:
                out.append((val if mapping == "mod" else (val & 0xFF)) % mod)
        return out

    if name == "java_lcg":
        mask48 = (1 << 48) - 1
        state = (seed_int ^ 0x5DEECE66D) & mask48
        while len(out) < length:
            state = (state * 0x5DEECE66D + 0xB) & mask48
            val = (state >> 16) & mask32
            if mapping == "mod" or (val & 0xFF) < rej_limit:
                out.append((val if mapping == "mod" else (val & 0xFF)) % mod)
        return out

    if name == "xorshift32":
        state = seed_int & mask32
        if state == 0:
            state = 0x6D2B79F5
        while len(out) < length:
            state ^= (state << 13) & mask32
            state ^= state >> 17
            state ^= (state << 5) & mask32
            if mapping == "mod" or (state & 0xFF) < rej_limit:
                out.append((state if mapping == "mod" else (state & 0xFF)) % mod)
        return out

    if name == "xorshift64":
        state = seed_int & mask64
        if state == 0:
            state = 0x9E3779B97F4A7C15
        while len(out) < length:
            state ^= (state << 13) & mask64
            state ^= state >> 7
            state ^= (state << 17) & mask64
            if mapping == "mod" or (state & 0xFF) < rej_limit:
                out.append((state if mapping == "mod" else (state & 0xFF)) % mod)
        return out

    if name == "modexp":
        m_val = stage_at_hints_prng._MODEXP_M
        e_val = stage_at_hints_prng._MODEXP_E
        x = (seed_int % (m_val - 3)) + 2
        while math.gcd(x, m_val) != 1:
            x = (x + 1) % m_val
            if x < 2:
                x = 2
        while len(out) < length:
            x = pow(x, e_val, m_val)
            if mapping == "mod" or (x & 0xFF) < rej_limit:
                out.append((x if mapping == "mod" else (x & 0xFF)) % mod)
        return out

    raise ValueError(f"Unsupported PRNG algorithm {algo!r}")


def _build_seeds(ctx: dict[str, Any]) -> list[tuple[str, bytes, int]]:
    """Return 26 Cicada seeds (24 canonical Stage AT + Dukotah #66 + Dukotah #64 dropcaps)."""
    seeds = list(stage_at_hints_prng._build_cicada_seeds(ctx))
    seeds.append(("dukotah_s2010_1288211095", b"1288211095", 1288211095))
    dropcap_bytes = DUKOTAH_15_DROPCAP_RUNES.encode("utf-8")
    dropcap_int = int.from_bytes(bytes(DUKOTAH_15_DROPCAP_INDICES[:8]), "big")
    seeds.append(("dukotah_15_dropcaps", dropcap_bytes, dropcap_int))
    return seeds


def _score_drift_batch(
    keys_2d: np.ndarray,
    ciphers_2d: np.ndarray,
    cipher_lens: np.ndarray,
    cipher_modes: Sequence[int],
    q_probs: np.ndarray,
    *,
    mode_kind: int,
    epsilon: float,
    max_drift: int,
    p_space: float = 0.183,
) -> tuple[np.ndarray, np.ndarray]:
    """Run C++/OpenMP `ce_score_drift_batch` and return (scores, end_drifts) shaped (n_k, n_c, n_m)."""
    lib = _get_lib()
    keys_c = np.ascontiguousarray(keys_2d, dtype=np.int32)
    ciph_c = np.ascontiguousarray(ciphers_2d, dtype=np.int32)
    lens_c = np.ascontiguousarray(cipher_lens, dtype=np.int32)
    modes_c = np.ascontiguousarray(cipher_modes, dtype=np.int32)
    q_c = np.ascontiguousarray(q_probs, dtype=np.float64)

    n_k, key_len = keys_c.shape
    n_c, max_clen = ciph_c.shape
    n_m = int(modes_c.size)

    out_scores = np.empty((n_k, n_c, n_m), dtype=np.float64)
    out_drifts = np.empty((n_k, n_c, n_m), dtype=np.int32)

    lib.ce_score_drift_batch(
        keys_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_k),
        int(key_len),
        ciph_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lens_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(n_c),
        int(max_clen),
        modes_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        n_m,
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(p_space),
        int(mode_kind),
        float(epsilon),
        int(max_drift),
        out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_drifts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_scores, out_drifts


def _pack_ciphers(seqs: Sequence[Sequence[int]], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(seqs)
    mat = np.zeros((n, max_len), dtype=np.int32)
    lens = np.zeros(n, dtype=np.int32)
    for i, seq in enumerate(seqs):
        take = min(len(seq), max_len)
        mat[i, :take] = np.asarray(seq[:take], dtype=np.int32)
        lens[i] = take
    return mat, lens


def _calibrate_null_thresholds(
    q_arr: np.ndarray,
    *,
    epsilon: float,
    probe_len_29: int,
    probe_len_36: int,
    max_drift_29: int,
    max_drift_36: int,
    key_len_29: int,
    key_len_36: int,
    n_null: int = 120,
    seed: int = 7777,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Calibrate empirical null score distributions and strict detection thresholds per drift mode."""
    rng = np.random.default_rng(seed)
    c_null_29 = rng.integers(0, RUNE_MOD, size=(1, probe_len_29), dtype=np.int32)
    l_null_29 = np.array([probe_len_29], dtype=np.int32)
    c_null_36 = rng.integers(0, RUNE_MOD, size=(1, probe_len_36), dtype=np.int32)
    l_null_36 = np.array([probe_len_36], dtype=np.int32)

    k_null_29 = rng.integers(0, RUNE_MOD, size=(n_null, key_len_29), dtype=np.int32)
    k_null_36 = rng.integers(0, MOD36, size=(n_null, key_len_36), dtype=np.int32)

    thresholds: dict[str, float] = {}
    null_stats: dict[str, dict[str, float]] = {}
    configs = (
        ("keyskip_eps003", 0, k_null_29, c_null_29, l_null_29, max_drift_29),
        ("v_delete", 1, k_null_29, c_null_29, l_null_29, max_drift_29),
        ("v_silent", 2, k_null_36, c_null_36, l_null_36, max_drift_36),
    )
    for mname, mkind, k_arr, c_arr, l_arr, md in configs:
        scores, _ = _score_drift_batch(
            k_arr,
            c_arr,
            l_arr,
            (0, 1, 2),
            q_arr,
            mode_kind=mkind,
            epsilon=epsilon,
            max_drift=md,
        )
        flat = scores.reshape(-1)
        mu = float(np.mean(flat))
        sd = float(np.std(flat, ddof=1)) if flat.size > 1 else 1.0
        mx = float(np.max(flat))
        # Strict threshold: above both null max + 12 and mu + 6*sd (for ~0 FPR).
        thr = max(mu + 6.0 * sd, mx + 12.0, 25.0)
        thresholds[mname] = float(thr)
        null_stats[mname] = {
            "n_null_trials": float(flat.size),
            "mean": mu,
            "sd": sd,
            "max": mx,
            "min": float(np.min(flat)),
            "threshold": float(thr),
        }
    return thresholds, null_stats


def _build_keystream_bank(
    seeds: Sequence[tuple[str, bytes, int]],
    *,
    length: int,
    mod: int,
    mappings: Sequence[str],
) -> tuple[np.ndarray, list[dict[str, str]]]:
    """Generate all hash-chain and PRNG keystreams into a contiguous int32 matrix."""
    rows: list[list[int]] = []
    meta: list[dict[str, str]] = []
    for sname, sbytes, _sint in seeds:
        for algo in stage_at_hints_prng.HASH_ALGOS:
            for hmode in stage_at_hints_prng.HASH_MODES:
                for mapping in mappings:
                    rows.append(_hash_chain_stream_mod(sbytes, algo, length, hmode, mapping, mod))
                    meta.append(
                        {
                            "family": "hash",
                            "seed": sname,
                            "algo": algo,
                            "hash_mode": hmode,
                            "mapping": mapping,
                        }
                    )
    for sname, sbytes, sint in seeds:
        for algo in stage_at_hints_prng.PRNG_ALGOS:
            for mapping in mappings:
                rows.append(_prng_stream_mod(sbytes, sint, algo, length, mapping, mod))
                meta.append(
                    {
                        "family": "prng",
                        "seed": sname,
                        "algo": algo,
                        "hash_mode": "n/a",
                        "mapping": mapping,
                    }
                )
    return np.asarray(rows, dtype=np.int32), meta


def _regenerate_full_key(meta: dict[str, str], seed_map: dict[str, tuple[bytes, int]], length: int, mod: int) -> list[int]:
    sbytes, sint = seed_map[meta["seed"]]
    if meta["family"] == "hash":
        return _hash_chain_stream_mod(sbytes, meta["algo"], length, meta["hash_mode"], meta["mapping"], mod)
    return _prng_stream_mod(sbytes, sint, meta["algo"], length, meta["mapping"], mod)


def _backtrack_drift(
    key_1d: Sequence[int],
    cipher_1d: Sequence[int],
    cipher_mode: int,
    q_probs: np.ndarray,
    *,
    mode_kind: int,
    epsilon: float,
    max_drift: int,
    p_space: float = 0.183,
) -> tuple[np.ndarray, float, int]:
    """Run exact C++ Viterbi backtracking matching `ce_score_drift_batch`."""
    lib = _get_lib()
    key_c = np.ascontiguousarray(key_1d, dtype=np.int32)
    ciph_c = np.ascontiguousarray(cipher_1d, dtype=np.int32)
    q_c = np.ascontiguousarray(q_probs, dtype=np.float64)
    L = int(ciph_c.size)
    out_idx = np.empty(L, dtype=np.int32)
    out_score = ctypes.c_double(0.0)
    out_drift = ctypes.c_int(0)
    lib.ce_backtrack_drift(
        key_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        int(key_c.size),
        ciph_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        L,
        int(cipher_mode),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(p_space),
        int(mode_kind),
        float(epsilon),
        int(max_drift),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(out_score),
        ctypes.byref(out_drift),
    )
    return out_idx, float(out_score.value), int(out_drift.value)


def _render_decoded_preview(decoded_syms: Sequence[int], *, allow_space: bool) -> tuple[str, int]:
    """Render rune indices (and optional SPACE_TOK=29) into Runeglish text via common.decode_preview."""
    parts: list[str] = []
    run: list[int] = []
    invalid_cnt = 0
    for p in decoded_syms:
        if 0 <= p < RUNE_MOD:
            run.append(int(p))
        elif allow_space and p == SPACE_TOK:
            if run:
                parts.append(common.decode_preview(run, [0], "sub"))
                run = []
            parts.append(" ")
        else:
            if run:
                parts.append(common.decode_preview(run, [0], "sub"))
                run = []
            parts.append("?")
            invalid_cnt += 1
    if run:
        parts.append(common.decode_preview(run, [0], "sub"))
    return "".join(parts), invalid_cnt


def _verify_drift_candidate(
    full_seg: Sequence[int],
    full_key: Sequence[int],
    cipher_mode_idx: int,
    q_arr: np.ndarray,
    *,
    mode_kind: int,
    epsilon: float,
    threshold: float,
    meta: dict[str, str],
    mode_name: str,
    section: int,
    wordlist: set[str],
) -> dict[str, Any] | None:
    """Fail-closed full-section Viterbi-aligned verification of a drift candidate."""
    L = len(full_seg)
    if L == 0:
        return None
    max_drift = max(48, int(math.ceil(L * (0.06 if mode_kind < 2 else 0.65))) + 24)
    needed_key = L + max_drift + 16
    if len(full_key) < needed_key:
        return None
    key_slice = full_key[:needed_key]
    key_indices, full_score, end_drift = _backtrack_drift(
        key_slice,
        full_seg,
        cipher_mode_idx,
        q_arr,
        mode_kind=mode_kind,
        epsilon=epsilon,
        max_drift=max_drift,
    )
    # Scale threshold conservatively for full section length.
    scale_req = max(threshold * 1.5, 45.0)
    if not math.isfinite(full_score) or full_score < scale_req:
        return None

    # Decode along the optimal Viterbi-aligned keystream indices (full_key[i + d_i]).
    mod = RUNE_MOD if mode_kind < 2 else MOD36
    cm = cipher_mode_idx % 3
    decoded_syms: list[int] = []
    for i, c in enumerate(full_seg):
        j = int(key_indices[i])
        if j < 0 or j >= len(key_slice):
            return None
        k = int(key_slice[j])
        p = (c - k) % mod if cm == 0 else ((k - c) % mod if cm == 1 else (c + k) % mod)
        decoded_syms.append(int(p))

    preview, invalid_cnt = _render_decoded_preview(decoded_syms[:240], allow_space=(mode_kind == 2))
    if mode_kind == 2 and invalid_cnt > max(1, int(0.05 * min(240, L))):
        return None

    eng = common.score_english_words(preview, wordlist)
    if "unspaced_char_fraction" in eng:
        eng_cov = float(eng["unspaced_char_fraction"])
    else:
        eng_cov = float(eng.get("char_fraction", 0.0))
    if eng_cov < 0.35:
        return None

    return {
        "mode": mode_name,
        "section": int(section),
        "cipher_mode": CIPHER_MODE_NAMES[cm],
        "full_score": float(full_score),
        "end_drift": int(end_drift),
        "aligned_key_start": int(key_indices[0]),
        "aligned_key_end": int(key_indices[-1]),
        "invalid_emissions_in_preview": int(invalid_cnt),
        "english_coverage": float(eng_cov),
        "preview": preview[:160],
        "english_stats": eng,
        "candidate": meta,
    }


def run_stage_at_drift(
    ctx: dict[str, Any] | None = None,
    *,
    epsilon: float = 0.03,
    quick: bool = False,
) -> dict[str, Any]:
    """Re-run Stage AT (26 Cicada seeds x hash chains x PRNGs) with drift tolerance across all 8 sections."""
    if ctx is None:
        ctx = common.load_lp_context()

    q_arr = np.asarray(ctx["q"], dtype=np.float64)
    wordlist = ctx["wordlist"]
    sections = list(TESTABLE_SEGMENTS)  # [7, 8, 9, 11, 12, 13, 14, 15]
    seeds = _build_seeds(ctx)
    seed_map = {s[0]: (s[1], s[2]) for s in seeds}
    mappings = ("mod",) if quick else ("mod", "rejection")
    cipher_modes = (0, 1, 2)  # sub, beaufort, add

    probe_len_29 = 300 if quick else 400
    probe_len_36 = 240 if quick else 300
    max_drift_29 = int(math.ceil(probe_len_29 * max(epsilon * 2.5, 0.10))) + 12
    max_drift_36 = int(math.ceil(probe_len_36 * 0.50)) + 20
    key_len_29 = probe_len_29 + max_drift_29 + 16
    key_len_36 = probe_len_36 + max_drift_36 + 24

    thresholds, null_stats = _calibrate_null_thresholds(
        q_arr,
        epsilon=epsilon,
        probe_len_29=probe_len_29,
        probe_len_36=probe_len_36,
        max_drift_29=max_drift_29,
        max_drift_36=max_drift_36,
        key_len_29=key_len_29,
        key_len_36=key_len_36,
        n_null=60 if quick else 160,
    )

    seg_seqs = [ctx["lp2_segments"][s] for s in sections]
    ciph_29, lens_29 = _pack_ciphers(seg_seqs, probe_len_29)
    ciph_36, lens_36 = _pack_ciphers(seg_seqs, probe_len_36)

    keys_29, meta_29 = _build_keystream_bank(seeds, length=key_len_29, mod=RUNE_MOD, mappings=mappings)
    keys_36, meta_36 = _build_keystream_bank(seeds, length=key_len_36, mod=MOD36, mappings=mappings)

    trials_by_mode: dict[str, int] = {}
    best_by_mode: dict[str, dict[str, Any]] = {}
    best_by_section: dict[str, dict[str, Any]] = {
        str(s): {"score": -1e30, "mode": "", "cipher_mode": "", "candidate": {}, "end_drift": 0}
        for s in sections
    }
    hits: list[dict[str, Any]] = []
    full_verifications = 0

    mode_specs = (
        ("keyskip_eps003", 0, keys_29, meta_29, ciph_29, lens_29, max_drift_29, RUNE_MOD),
        ("v_delete", 1, keys_29, meta_29, ciph_29, lens_29, max_drift_29, RUNE_MOD),
        ("v_silent", 2, keys_36, meta_36, ciph_36, lens_36, max_drift_36, MOD36),
    )

    for mname, mkind, k_arr, k_meta, c_arr, l_arr, md, mod in mode_specs:
        scores, drifts = _score_drift_batch(
            k_arr,
            c_arr,
            l_arr,
            cipher_modes,
            q_arr,
            mode_kind=mkind,
            epsilon=epsilon,
            max_drift=md,
        )
        n_k, n_c, n_m = scores.shape
        trials_by_mode[mname] = int(n_k * n_c * n_m)

        flat_idx = int(np.argmax(scores))
        ki, ci, mi = np.unravel_index(flat_idx, scores.shape)
        best_sc = float(scores[ki, ci, mi])
        best_by_mode[mname] = {
            "score": best_sc,
            "threshold": float(thresholds[mname]),
            "section": int(sections[ci]),
            "cipher_mode": CIPHER_MODE_NAMES[mi],
            "end_drift": int(drifts[ki, ci, mi]),
            "candidate": k_meta[ki],
        }

        for s_idx, sec in enumerate(sections):
            sec_slice = scores[:, s_idx, :]
            s_flat = int(np.argmax(sec_slice))
            ski, smi = np.unravel_index(s_flat, sec_slice.shape)
            s_sc = float(sec_slice[ski, smi])
            sec_key = str(sec)
            if s_sc > float(best_by_section[sec_key]["score"]):
                best_by_section[sec_key] = {
                    "score": s_sc,
                    "mode": mname,
                    "threshold": float(thresholds[mname]),
                    "cipher_mode": CIPHER_MODE_NAMES[smi],
                    "end_drift": int(drifts[ski, s_idx, smi]),
                    "candidate": k_meta[ski],
                }

        # Fail-closed full-section verification for any probe crossing threshold.
        thr = thresholds[mname]
        above = np.argwhere(scores >= thr)
        for row in above[:64]:
            r_ki, r_ci, r_mi = int(row[0]), int(row[1]), int(row[2])
            sec = sections[r_ci]
            full_seg = ctx["lp2_segments"][sec]
            full_len = len(full_seg) + max(48, int(math.ceil(len(full_seg) * (0.06 if mkind < 2 else 0.65))) + 24) + 16
            full_key = _regenerate_full_key(k_meta[r_ki], seed_map, full_len, mod)
            full_verifications += 1
            verified = _verify_drift_candidate(
                full_seg,
                full_key,
                r_mi,
                q_arr,
                mode_kind=mkind,
                epsilon=epsilon,
                threshold=thr,
                meta=k_meta[r_ki],
                mode_name=mname,
                section=sec,
                wordlist=wordlist,
            )
            if verified is not None:
                hits.append(verified)

    return {
        "epsilon": float(epsilon),
        "sections_tested": sections,
        "modes_tested": list(AT_DRIFT_MODES),
        "n_seeds": len(seeds),
        "seed_names": [s[0] for s in seeds],
        "hash_algos": list(stage_at_hints_prng.HASH_ALGOS),
        "hash_modes": list(stage_at_hints_prng.HASH_MODES),
        "prng_algos": list(stage_at_hints_prng.PRNG_ALGOS),
        "mappings": list(mappings),
        "cipher_modes": list(CIPHER_MODE_NAMES),
        "probe_lens": {
            "keyskip_eps003": probe_len_29,
            "v_delete": probe_len_29,
            "v_silent": probe_len_36,
        },
        "max_drifts": {
            "keyskip_eps003": max_drift_29,
            "v_delete": max_drift_29,
            "v_silent": max_drift_36,
        },
        "n_keystreams_mod29": int(keys_29.shape[0]),
        "n_keystreams_mod36": int(keys_36.shape[0]),
        "trials_by_mode": trials_by_mode,
        "total_trials": int(sum(trials_by_mode.values())),
        "thresholds_by_mode": thresholds,
        "null_calibration": null_stats,
        "best_by_mode": best_by_mode,
        "best_by_section": best_by_section,
        "full_verifications_run": int(full_verifications),
        "hits": hits,
    }


# ---------------------------------------------------------------------------
# Positive (planted) & Negative (null) controls
# ---------------------------------------------------------------------------


def _run_controls(
    ctx: dict[str, Any],
    thresholds: dict[str, float],
    *,
    epsilon: float = 0.03,
) -> dict[str, Any]:
    """Run planted positive and random negative controls for both T7 simulator and Stage AT drift scorer."""
    q_arr = np.asarray(ctx["q"], dtype=np.float64)
    plain_words = ctx["plain_words"]
    plain_flat = [r for w in plain_words for r in w]
    plain_with_spaces: list[int] = []
    for wi, w in enumerate(plain_words):
        if wi > 0:
            plain_with_spaces.append(SPACE_TOK)
        plain_with_spaces.extend(w)

    # 1. Positive planted controls for all 3 drift modes.
    # (a) keyskip_eps003 with SHA-256 hash chain keystream
    k_ks = stage_at_hints_prng.hash_chain_stream(b"PLANTED_KS_3301", "sha256", 520, mode="counter", mapping="mod")
    sim_ks = round2_common.sim_keyskip(plain_flat[:400], k_ks, keep_prob=0.193, seed=3301, mode="sub")
    ks_pos_sc, ks_pos_dr = _score_drift_batch(
        np.asarray([k_ks[:460]], dtype=np.int32),
        np.asarray([sim_ks["cipher"][:400]], dtype=np.int32),
        np.asarray([400], dtype=np.int32),
        (0,),
        q_arr,
        mode_kind=0,
        epsilon=epsilon,
        max_drift=52,
    )
    ks_pos_score = float(ks_pos_sc[0, 0, 0])
    ks_pos_drift = int(ks_pos_dr[0, 0, 0])

    # (b) v_delete with NR-LCG PRNG keystream
    k_vd = stage_at_hints_prng.prng_stream(1234567, "nr_lcg", 520, mapping="mod")
    sim_vd = round2_common.sim_v_delete(plain_flat[:420], k_vd, delete_prob=0.187, seed=4242, mode="beaufort")
    vd_c = sim_vd["cipher"][:400]
    vd_pos_sc, vd_pos_dr = _score_drift_batch(
        np.asarray([k_vd[:460]], dtype=np.int32),
        np.asarray([vd_c], dtype=np.int32),
        np.asarray([len(vd_c)], dtype=np.int32),
        (1,),
        q_arr,
        mode_kind=1,
        epsilon=epsilon,
        max_drift=52,
    )
    vd_pos_score = float(vd_pos_sc[0, 0, 0])
    vd_pos_drift = int(vd_pos_dr[0, 0, 0])

    # (c) v_silent (mod 36) with MT19937 keystream
    k_vs = _prng_stream_mod(b"3301", 998877, "mt19937", 540, "mod", MOD36)
    sim_vs = round2_common.sim_v_silent(plain_with_spaces[:460], k_vs, mod=MOD36, seed=5555, mode="sub")
    vs_c = sim_vs["cipher"][:300]
    vs_pos_sc, vs_pos_dr = _score_drift_batch(
        np.asarray([k_vs[:470]], dtype=np.int32),
        np.asarray([vs_c], dtype=np.int32),
        np.asarray([len(vs_c)], dtype=np.int32),
        (0,),
        q_arr,
        mode_kind=2,
        epsilon=epsilon,
        max_drift=170,
    )
    vs_pos_score = float(vs_pos_sc[0, 0, 0])
    vs_pos_drift = int(vs_pos_dr[0, 0, 0])

    # (d) T7 simulator positive controls:
    #   - extreme M2_two_mode_slip (geometric dwell MMPP) -> r1 > 0.15
    #   - extreme M1_state_reset (exponential relaxation renewal) -> r1 > 0.10
    sim_m2_hi = _run_t7_mc(2, 12956, 300, 9001, (0.55, 0.01, 0.00045, 0.00045))
    m2_hi_mean_r1 = float(np.mean(sim_m2_hi["r1"]))
    sim_m1_hi = _run_t7_mc(1, 12956, 300, 9003, (0.00, 0.55, 0.00025, 2000.0))
    m1_hi_mean_r1 = float(np.mean(sim_m1_hi["r1"]))

    # 2. Negative null controls on held-out random keystreams (no overlap with calibration seed).
    rng = np.random.default_rng(20261220)
    null_k29 = rng.integers(0, RUNE_MOD, size=(32, 480), dtype=np.int32)
    null_k36 = rng.integers(0, MOD36, size=(32, 540), dtype=np.int32)
    ks_neg_sc, _ = _score_drift_batch(
        null_k29,
        np.asarray([sim_ks["cipher"][:400]], dtype=np.int32),
        np.asarray([400], dtype=np.int32),
        (0, 1, 2),
        q_arr,
        mode_kind=0,
        epsilon=epsilon,
        max_drift=52,
    )
    vd_neg_sc, _ = _score_drift_batch(
        null_k29,
        np.asarray([vd_c], dtype=np.int32),
        np.asarray([len(vd_c)], dtype=np.int32),
        (0, 1, 2),
        q_arr,
        mode_kind=1,
        epsilon=epsilon,
        max_drift=52,
    )
    vs_neg_sc, _ = _score_drift_batch(
        null_k36,
        np.asarray([vs_c], dtype=np.int32),
        np.asarray([len(vs_c)], dtype=np.int32),
        (0, 1, 2),
        q_arr,
        mode_kind=2,
        epsilon=epsilon,
        max_drift=170,
    )
    ks_neg_max = float(np.max(ks_neg_sc))
    vd_neg_max = float(np.max(vd_neg_sc))
    vs_neg_max = float(np.max(vs_neg_sc))

    # 3. End-to-end hit verification path controls (_verify_drift_candidate):
    #    positive planted hits MUST pass Viterbi backtracking + preview + wordlist check;
    #    negative random keystreams MUST be rejected (return None).
    wordlist = ctx["wordlist"]
    ver_ks_pos = _verify_drift_candidate(
        sim_ks["cipher"][:400],
        k_ks,
        0,
        q_arr,
        mode_kind=0,
        epsilon=epsilon,
        threshold=thresholds["keyskip_eps003"],
        meta={"control": "planted_keyskip"},
        mode_name="keyskip_eps003",
        section=-1,
        wordlist=wordlist,
    )
    ver_vd_pos = _verify_drift_candidate(
        vd_c,
        k_vd,
        1,
        q_arr,
        mode_kind=1,
        epsilon=epsilon,
        threshold=thresholds["v_delete"],
        meta={"control": "planted_v_delete"},
        mode_name="v_delete",
        section=-1,
        wordlist=wordlist,
    )
    ver_vs_pos = _verify_drift_candidate(
        vs_c,
        k_vs,
        0,
        q_arr,
        mode_kind=2,
        epsilon=epsilon,
        threshold=thresholds["v_silent"],
        meta={"control": "planted_v_silent"},
        mode_name="v_silent",
        section=-1,
        wordlist=wordlist,
    )
    ver_ks_neg = _verify_drift_candidate(
        sim_ks["cipher"][:400],
        null_k29[0].tolist(),
        0,
        q_arr,
        mode_kind=0,
        epsilon=epsilon,
        threshold=thresholds["keyskip_eps003"],
        meta={"control": "null_keyskip"},
        mode_name="keyskip_eps003",
        section=-1,
        wordlist=wordlist,
    )
    ver_vd_neg = _verify_drift_candidate(
        vd_c,
        null_k29[0].tolist(),
        1,
        q_arr,
        mode_kind=1,
        epsilon=epsilon,
        threshold=thresholds["v_delete"],
        meta={"control": "null_v_delete"},
        mode_name="v_delete",
        section=-1,
        wordlist=wordlist,
    )
    ver_vs_neg = _verify_drift_candidate(
        vs_c,
        null_k36[0].tolist(),
        0,
        q_arr,
        mode_kind=2,
        epsilon=epsilon,
        threshold=thresholds["v_silent"],
        meta={"control": "null_v_silent"},
        mode_name="v_silent",
        section=-1,
        wordlist=wordlist,
    )

    # T7 null control: M0_flat_iid must yield mean r1 near 0 and mean doublets near 86.
    sim_m0_null = _run_t7_mc(0, 12956, 400, 9002, (86.0 / 12955.0 * 29.0,))
    m0_mean_r1 = float(np.mean(sim_m0_null["r1"]))
    m0_mean_d = float(np.mean(sim_m0_null["doublets"]))

    pos_checks = {
        "keyskip_eps003_above_thr": bool(ks_pos_score > thresholds["keyskip_eps003"]),
        "v_delete_above_thr": bool(vd_pos_score > thresholds["v_delete"]),
        "v_silent_above_thr": bool(vs_pos_score > thresholds["v_silent"]),
        "verify_keyskip_eps003_passed": bool(ver_ks_pos is not None and ver_ks_pos["english_coverage"] >= 0.35),
        "verify_v_delete_passed": bool(ver_vd_pos is not None and ver_vd_pos["english_coverage"] >= 0.35),
        "verify_v_silent_passed": bool(ver_vs_pos is not None and ver_vs_pos["english_coverage"] >= 0.35),
        "t7_extreme_m1_r1_gt_010": bool(m1_hi_mean_r1 > 0.10),
        "t7_extreme_m2_r1_gt_015": bool(m2_hi_mean_r1 > 0.15),
    }
    neg_checks = {
        "keyskip_eps003_null_below_thr": bool(ks_neg_max < thresholds["keyskip_eps003"]),
        "v_delete_null_below_thr": bool(vd_neg_max < thresholds["v_delete"]),
        "v_silent_null_below_thr": bool(vs_neg_max < thresholds["v_silent"]),
        "verify_keyskip_eps003_null_rejected": bool(ver_ks_neg is None),
        "verify_v_delete_null_rejected": bool(ver_vd_neg is None),
        "verify_v_silent_null_rejected": bool(ver_vs_neg is None),
        "t7_m0_r1_near_zero": bool(abs(m0_mean_r1) < 0.05),
        "t7_m0_doublets_near_86": bool(76.0 <= m0_mean_d <= 96.0),
    }
    positive_passed = all(pos_checks.values())
    negative_passed = all(neg_checks.values())
    return {
        "valid": bool(positive_passed and negative_passed),
        "positive_passed": bool(positive_passed),
        "negative_passed": bool(negative_passed),
        "details": {
            "positive_checks": pos_checks,
            "negative_checks": neg_checks,
            "planted_keyskip": {
                "score": ks_pos_score,
                "threshold": float(thresholds["keyskip_eps003"]),
                "recovered_drift": ks_pos_drift,
                "true_skips_in_400": int(sim_ks["skips"]),
                "null_max": ks_neg_max,
                "verify_coverage": float(ver_ks_pos["english_coverage"]) if ver_ks_pos is not None else 0.0,
                "verify_preview": str(ver_ks_pos["preview"][:80]) if ver_ks_pos is not None else "",
            },
            "planted_v_delete": {
                "score": vd_pos_score,
                "threshold": float(thresholds["v_delete"]),
                "recovered_drift": vd_pos_drift,
                "true_deletions_in_prefix": int(sum(1 for x in sim_vd["deleted_positions"] if x < 400 + vd_pos_drift)),
                "null_max": vd_neg_max,
                "verify_coverage": float(ver_vd_pos["english_coverage"]) if ver_vd_pos is not None else 0.0,
                "verify_preview": str(ver_vd_pos["preview"][:80]) if ver_vd_pos is not None else "",
            },
            "planted_v_silent": {
                "score": vs_pos_score,
                "threshold": float(thresholds["v_silent"]),
                "recovered_drift": vs_pos_drift,
                "true_silent_approx": int(sim_vs["key_positions"][len(vs_c) - 1] - (len(vs_c) - 1)) if len(vs_c) > 0 else 0,
                "null_max": vs_neg_max,
                "verify_coverage": float(ver_vs_pos["english_coverage"]) if ver_vs_pos is not None else 0.0,
                "verify_preview": str(ver_vs_pos["preview"][:80]) if ver_vs_pos is not None else "",
            },
            "t7_extreme_m1_mean_r1": m1_hi_mean_r1,
            "t7_extreme_m2_mean_r1": m2_hi_mean_r1,
            "t7_m0_mean_r1": m0_mean_r1,
            "t7_m0_mean_doublets": m0_mean_d,
        },
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage CE (T7 generator modeling + Stage AT drift re-run) and save strict JSON report."""
    t0 = time.monotonic()
    ctx = common.load_lp_context()

    n_mc = 500 if quick else 4000
    t7_res = model_t7_generators(ctx, n_mc=n_mc, seed=3301)
    at_res = run_stage_at_drift(ctx, epsilon=0.03, quick=quick)
    controls = _run_controls(ctx, at_res["thresholds_by_mode"], epsilon=0.03)

    best_score = max(float(v["score"]) for v in at_res["best_by_mode"].values())
    max_threshold = max(float(v) for v in at_res["thresholds_by_mode"].values())
    hits = list(at_res["hits"])
    status = "HIT" if (hits and controls["valid"]) else ("COMPLETED" if controls["valid"] else "FAILED")
    total_trials = int(t7_res["total_mc_runs"] + at_res["total_trials"])
    elapsed = time.monotonic() - t0

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": controls,
        "trials": total_trials,
        "best_score": float(best_score),
        "threshold": float(max_threshold),
        "hits": hits,
        "findings": {
            "t7_observed": t7_res["t7_observed"],
            "lp2_parity_doublet_rates": t7_res["lp2_parity_doublet_rates"],
            "t7_models": t7_res["t7_models"],
            "best_t7_model": t7_res["best_t7_model"],
            "best_t7_model_by_aic": t7_res["best_t7_model_by_aic"],
            "best_t7_model_by_joint_tail_p": t7_res["best_t7_model_by_joint_tail_p"],
            "t7_likelihood_method": t7_res["likelihood_method"],
            "t7_total_mc_runs": int(t7_res["total_mc_runs"]),
            "stage_at_drift": at_res,
        },
        "elapsed_sec": float(elapsed),
    }

    assert_strict_finite(report)
    write_round3_report(STAGE_ID, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round 3 Stage CE: T7 generator models & Stage AT drift")
    parser.add_argument("--quick", action="store_true", help="Run reduced quick smoke pass")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{STAGE_ID}] status={rep['status']} controls_valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_t7={rep['findings']['best_t7_model']} "
        f"hits={len(rep['hits'])} elapsed={rep['elapsed_sec']:.2f}s"
    )
    return 0 if rep["controls"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

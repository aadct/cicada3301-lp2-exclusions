"""Stage BF (Direction 6): T7 doublet-gap anomaly, C5b Beta-Binomial changepoint detector,
out-of-position post-selection tests, C22 boundary alignment across 8 structural unit types
with Holm-Bonferroni correction, and per-session key tests on S1/S2/S3 & MAP splits.
"""

from __future__ import annotations

import argparse
import hashlib
from itertools import islice
import math
import random
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = PROJECT_ROOT / "upstream"
for _p in (str(PROJECT_ROOT), str(UPSTREAM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lp2_attack.common import (  # noqa: E402
    ALL_LP2_SEGMENTS,
    decode_preview,
    load_lp_context,
    score_english_words,
    validate_report_schema,
    write_report,
)
from lp2_attack.round2_common import (  # noqa: E402
    N_RUNES,
    REGISTER_NAMES,
    build_extended_seed_corpus,
    extract_05_magic_square,
    get_lp2_rune_positions,
    score_register_llr,
    text_to_runeglish_tokens,
)
from tools.lpcore import keys as lp_keys  # noqa: E402

STAGE_ID = "stage_bf_t7_sessions"
DEFAULT_SEED = 3301
DEFAULT_CP_ALPHA = 0.5
DEFAULT_CP_MIN_LEN = 200
DEFAULT_CP_GRID_STEP = 50
C22_BOUNDARY_TYPES: tuple[str, ...] = (
    "segment",
    "paragraph",
    "clause",
    "line",
    "page",
    "spread",
    "number_block",
    "word",
)
KEY_MODES: tuple[str, ...] = ("sub", "add", "beaufort")
KEY_LLR_THRESHOLD = 30.0
KEY_ENGLISH_MIN_FRAC = 0.45
CROSS_REUSE_Z_THRESHOLD = 6.0
_HEX_SEED_RE = re.compile(r"^[0-9A-F]{16,}$")
MAGIC_4X4_SCAN32: tuple[int, ...] = (
    3258, 3222, 3152, 3038,
    3278, 3299, 3298, 2838,
    3288, 3294, 3296, 2472,
    4516, 1206, 708, 1820,
)


# ---------------------------------------------------------------------------
# Pure-Python math helpers (no scipy)
# ---------------------------------------------------------------------------

def _normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _normal_two_sided_p(z: float) -> float:
    return min(1.0, max(0.0, math.erfc(abs(z) / math.sqrt(2.0))))


def _gamma_inc_reg_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) via series / Lentz continued fraction."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    log_gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        total = 1.0 / a
        delta = total
        for _ in range(400):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) <= abs(total) * 1e-14:
                break
        p_reg = total * math.exp(-x + a * math.log(x) - log_gln)
        return max(0.0, min(1.0, 1.0 - p_reg))
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    q_reg = math.exp(-x + a * math.log(x) - log_gln) * h
    return max(0.0, min(1.0, q_reg))


def _chi2_sf(stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    if stat <= 0.0:
        return 1.0
    return _gamma_inc_reg_upper(0.5 * df, 0.5 * stat)


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(p_values[idx])
        if val > running_max:
            running_max = val
        adjusted[idx] = min(1.0, running_max)
    return adjusted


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
    if denom <= 0.0:
        return 0.0
    return num / denom


def _lag_autocorr_centered(xs: Sequence[float], lag: int = 1) -> float:
    n = len(xs)
    if n <= lag or lag < 1:
        return 0.0
    m = sum(xs) / n
    denom = sum((v - m) ** 2 for v in xs)
    if denom <= 0.0:
        return 0.0
    num = sum((xs[i] - m) * (xs[i + lag] - m) for i in range(n - lag))
    return num / denom


def _max_gap_window(dpos: Sequence[int], gaps: Sequence[int], k: int) -> dict[str, Any]:
    if len(gaps) < k or k <= 0:
        return {"k": k, "sum": 0, "min_gap": 0, "gaps": [], "span": [], "start_idx": -1}
    best_i = 0
    best_sum = sum(gaps[:k])
    cur = best_sum
    for i in range(1, len(gaps) - k + 1):
        cur += gaps[i + k - 1] - gaps[i - 1]
        if cur > best_sum:
            best_sum = cur
            best_i = i
    win = list(gaps[best_i : best_i + k])
    return {
        "k": k,
        "sum": int(best_sum),
        "min_gap": int(min(win)),
        "gaps": win,
        "span": [int(dpos[best_i]), int(dpos[best_i + k])],
        "start_idx": int(best_i),
    }


def _anti_doublet_flat_stream(
    length: int,
    rng: np.random.Generator,
    keep_prob: float = 0.193,
) -> np.ndarray:
    """Generate a uniform mod-29 stream with soft anti-doublet suppression matching LP2."""
    out = np.empty(length, dtype=np.int64)
    if length <= 0:
        return out
    prev = int(rng.integers(N_RUNES))
    out[0] = prev
    for i in range(1, length):
        cand = int(rng.integers(N_RUNES))
        if cand == prev and float(rng.random()) >= keep_prob:
            cand = (prev + 1 + int(rng.integers(N_RUNES - 1))) % N_RUNES
        out[i] = cand
        prev = cand
    return out


# ---------------------------------------------------------------------------
# 1. Exact T7 doublet & gap statistics
# ---------------------------------------------------------------------------

def _doublet_stats_from_positions(
    dpos: Sequence[int],
    stream_len: int,
    n_mc: int = 1000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute exact doublet gap statistics and Monte Carlo p-values from doublet indices."""
    adj_pairs = max(0, stream_len - 1)
    k = len(dpos)
    rate = (k / adj_pairs) if adj_pairs else 0.0
    if k < 4:
        return {
            "stream_len": int(stream_len),
            "adjacent_pairs": int(adj_pairs),
            "doublet_count": int(k),
            "doublet_rate": float(rate),
            "doublet_positions": [int(x) for x in dpos],
            "gaps": [],
            "t7_gaps": [],
            "t7_span": [],
            "lag1_autocorr": 0.0,
            "lag1_acf_centered": 0.0,
            "lag_autocorr_1_to_5": {},
        }

    gaps = [int(dpos[i + 1] - dpos[i]) for i in range(k - 1)]
    mean_gap = sum(gaps) / len(gaps)
    var_gap = sum((g - mean_gap) ** 2 for g in gaps) / max(1, len(gaps) - 1)
    std_gap = math.sqrt(var_gap)
    cv_gap = std_gap / mean_gap if mean_gap > 0.0 else 0.0
    r1_pearson = _pearson_corr([float(g) for g in gaps[:-1]], [float(g) for g in gaps[1:]])
    r1_centered = _lag_autocorr_centered([float(g) for g in gaps], lag=1)
    lag_acfs = {
        f"lag_{lag}": _pearson_corr([float(g) for g in gaps[:-lag]], [float(g) for g in gaps[lag:]])
        for lag in range(1, 6)
        if len(gaps) > lag + 1
    }

    win3 = _max_gap_window(dpos, gaps, 3)
    win2 = _max_gap_window(dpos, gaps, 2)
    win4 = _max_gap_window(dpos, gaps, 4)
    win5 = _max_gap_window(dpos, gaps, 5)
    t7_gaps = win3["gaps"]
    t7_span = win3["span"]
    t7_min_gap = win3["min_gap"]
    t7_sum = win3["sum"]
    max_gap = max(gaps)

    # Top 10 single gaps with endpoints
    top_gaps = sorted(
        (
            {"gap": int(gaps[i]), "start": int(dpos[i]), "end": int(dpos[i + 1])}
            for i in range(len(gaps))
        ),
        key=lambda item: item["gap"],
        reverse=True,
    )[:10]

    # Dispersion index across 20 equal bins
    n_bins = 20
    bin_counts = [0] * n_bins
    if adj_pairs > 0:
        for p in dpos:
            b = min(n_bins - 1, int(p * n_bins // adj_pairs))
            bin_counts[b] += 1
    bc_mean = sum(bin_counts) / n_bins
    bc_var = sum((c - bc_mean) ** 2 for c in bin_counts) / max(1, n_bins - 1)
    dispersion_20 = bc_var / bc_mean if bc_mean > 0.0 else 0.0

    # Uniform-position KS statistic on [0, adj_pairs - 1]
    if adj_pairs > 0:
        ks_pos = 0.0
        for idx, p in enumerate(dpos):
            u = (p + 0.5) / adj_pairs
            ks_pos = max(ks_pos, abs((idx + 1) / k - u), abs(idx / k - u))
    else:
        ks_pos = 0.0

    # Above-mean gap runs (clustering indicator)
    above = [1 if g > mean_gap else 0 for g in gaps]
    runs_obs = 1 + sum(1 for i in range(1, len(above)) if above[i] != above[i - 1])

    # Non-parametric Monte Carlo calibration:
    # (a) Gap permutation null (preserves exact marginal gap lengths)
    # (b) Flat uniform placement null (samples k distinct positions from adj_pairs)
    rng = random.Random(seed)
    perm_r1 = 0
    perm_sum3 = 0
    perm_min3 = 0
    perm_runs_le = 0
    flat_max = 0
    flat_sum3 = 0
    flat_min3 = 0
    flat_r1 = 0
    flat_ks = 0
    g_work = list(gaps)
    if n_mc > 0 and adj_pairs >= k:
        for _ in range(n_mc):
            rng.shuffle(g_work)
            r1_p = _pearson_corr([float(x) for x in g_work[:-1]], [float(x) for x in g_work[1:]])
            if r1_p >= r1_pearson:
                perm_r1 += 1
            best_s3 = -1
            best_m3 = -1
            for i in range(len(g_work) - 2):
                s3 = g_work[i] + g_work[i + 1] + g_work[i + 2]
                if s3 > best_s3:
                    best_s3 = s3
                m3 = min(g_work[i], g_work[i + 1], g_work[i + 2])
                if m3 > best_m3:
                    best_m3 = m3
            if best_s3 >= t7_sum:
                perm_sum3 += 1
            if best_m3 >= t7_min_gap:
                perm_min3 += 1
            ab_p = [1 if x > mean_gap else 0 for x in g_work]
            r_p = 1 + sum(1 for i in range(1, len(ab_p)) if ab_p[i] != ab_p[i - 1])
            if r_p <= runs_obs:
                perm_runs_le += 1

            fp = sorted(rng.sample(range(adj_pairs), k))
            fg = [fp[i + 1] - fp[i] for i in range(k - 1)]
            if max(fg) >= max_gap:
                flat_max += 1
            fs3 = max(fg[i] + fg[i + 1] + fg[i + 2] for i in range(len(fg) - 2))
            if fs3 >= t7_sum:
                flat_sum3 += 1
            fm3 = max(min(fg[i], fg[i + 1], fg[i + 2]) for i in range(len(fg) - 2))
            if fm3 >= t7_min_gap:
                flat_min3 += 1
            fr1 = _pearson_corr([float(x) for x in fg[:-1]], [float(x) for x in fg[1:]])
            if fr1 >= r1_pearson:
                flat_r1 += 1
            ks_f = 0.0
            for idx, p in enumerate(fp):
                u = (p + 0.5) / adj_pairs
                d1 = abs((idx + 1) / k - u)
                d2 = abs(idx / k - u)
                if d1 > ks_f:
                    ks_f = d1
                if d2 > ks_f:
                    ks_f = d2
            if ks_f >= ks_pos:
                flat_ks += 1

    mc_den = n_mc + 1
    return {
        "stream_len": int(stream_len),
        "adjacent_pairs": int(adj_pairs),
        "doublet_count": int(k),
        "doublet_rate": float(rate),
        "doublet_positions": [int(x) for x in dpos],
        "gaps": gaps,
        "mean_gap": float(mean_gap),
        "std_gap": float(std_gap),
        "cv_gap": float(cv_gap),
        "max_gap": int(max_gap),
        "top_gaps": top_gaps,
        "t7_gaps": t7_gaps,
        "t7_span": t7_span,
        "t7_sum": int(t7_sum),
        "t7_min_gap": int(t7_min_gap),
        "max_gap_windows": {"k2": win2, "k3": win3, "k4": win4, "k5": win5},
        "lag1_autocorr": float(r1_pearson),
        "lag1_acf_centered": float(r1_centered),
        "lag_autocorr_1_to_5": lag_acfs,
        "dispersion_20bins": float(dispersion_20),
        "bin_counts_20": bin_counts,
        "ks_uniform_positions": float(ks_pos),
        "runs_above_mean": int(runs_obs),
        "mc_trials": int(n_mc),
        "p_values": {
            "perm_lag1_autocorr": (perm_r1 + 1) / mc_den if n_mc else 1.0,
            "perm_max_3gap_sum": (perm_sum3 + 1) / mc_den if n_mc else 1.0,
            "perm_max_3gap_min": (perm_min3 + 1) / mc_den if n_mc else 1.0,
            "perm_runs_low": (perm_runs_le + 1) / mc_den if n_mc else 1.0,
            "flat_max_gap": (flat_max + 1) / mc_den if n_mc else 1.0,
            "flat_max_3gap_sum": (flat_sum3 + 1) / mc_den if n_mc else 1.0,
            "flat_max_3gap_min": (flat_min3 + 1) / mc_den if n_mc else 1.0,
            "flat_lag1_autocorr": (flat_r1 + 1) / mc_den if n_mc else 1.0,
            "flat_ks_uniform": (flat_ks + 1) / mc_den if n_mc else 1.0,
        },
    }


def compute_t7_stats(runes: Sequence[int], n_mc: int = 1000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Compute exact doublet positions, T7 gap run, lag-1 autocorrelation, and MC p-values."""
    n = len(runes)
    dpos = [i for i in range(n - 1) if runes[i] == runes[i + 1]]
    return _doublet_stats_from_positions(dpos, stream_len=n, n_mc=n_mc, seed=seed)


# ---------------------------------------------------------------------------
# 2. C5b Beta-Binomial marginal-likelihood 2-changepoint detector
# ---------------------------------------------------------------------------

class _BetaBinomChangepointEngine:
    """Precomputed vectorized evaluator for exact 2-changepoint Beta-Binomial log Bayes factor."""

    def __init__(
        self,
        stream_len: int,
        k_total: int,
        grid_step: int = DEFAULT_CP_GRID_STEP,
        min_len: int = DEFAULT_CP_MIN_LEN,
        alpha: float = DEFAULT_CP_ALPHA,
        beta: float | None = None,
    ) -> None:
        self.m = max(1, int(stream_len) - 1)
        self.grid_step = max(1, int(grid_step))
        self.min_len = max(1, min(int(min_len), self.m // 2))
        self.alpha = float(alpha)
        if beta is None:
            rate = max(1, k_total) / max(1, self.m)
            rate = min(max(rate, 1e-4), 1.0 - 1e-4)
            self.beta = max(0.5, self.alpha * (1.0 - rate) / rate)
        else:
            self.beta = float(beta)

        grid = np.arange(0, self.m + 1, self.grid_step, dtype=np.int64)
        if grid.size == 0 or grid[-1] != self.m:
            grid = np.append(grid, self.m)
        self.grid = grid
        g_len = int(grid.size)
        ia, ib = np.triu_indices(g_len, k=1)
        n1 = grid[ib] - grid[ia]
        n0 = self.m - n1
        mask = (n1 >= self.min_len) & (n0 >= self.min_len)
        if not np.any(mask):
            mask = (n1 >= 1) & (n0 >= 1)
        self.ia = ia[mask]
        self.ib = ib[mask]
        self.n1 = n1[mask]
        self.n0 = n0[mask]
        self.n_pairs = int(self.n1.size)
        self.log_n_pairs = math.log(max(1, self.n_pairs))

        self.lb0 = math.lgamma(self.alpha) + math.lgamma(self.beta) - math.lgamma(self.alpha + self.beta)
        self.lg_b = np.array([math.lgamma(self.beta + i) for i in range(self.m + 1)], dtype=np.float64)
        self.lg_ab = np.array([math.lgamma(self.alpha + self.beta + i) for i in range(self.m + 1)], dtype=np.float64)
        self.lg_ab_n1 = self.lg_ab[self.n1]
        self.lg_ab_n0 = self.lg_ab[self.n0]
        self._lg_a_cache: dict[int, np.ndarray] = {}

    def _lg_a(self, k_max: int) -> np.ndarray:
        arr = self._lg_a_cache.get(k_max)
        if arr is None:
            arr = np.array([math.lgamma(self.alpha + k) for k in range(k_max + 1)], dtype=np.float64)
            self._lg_a_cache[k_max] = arr
        return arr

    def evaluate(self, doublet_positions: Sequence[int]) -> dict[str, Any]:
        if len(doublet_positions) == 0:
            arr = np.empty(0, dtype=np.int64)
        else:
            arr = np.unique(
                np.asarray([int(p) for p in doublet_positions if 0 <= int(p) < self.m], dtype=np.int64)
            )
        k_tot = int(arr.size)
        if self.n_pairs == 0:
            return {
                "log_bf": 0.0,
                "max_log_bf": 0.0,
                "log_h0": 0.0,
                "log_h1": 0.0,
                "map_interval": [0, self.m],
                "map_doublets": k_tot,
                "map_len": self.m,
                "map_rate_inside": k_tot / max(1, self.m),
                "map_rate_outside": 0.0,
                "alpha": self.alpha,
                "beta": self.beta,
                "stream_len": self.m + 1,
                "grid_step": self.grid_step,
                "min_len": self.min_len,
                "n_intervals": 0,
            }

        lg_a = self._lg_a(k_tot)
        pref = np.searchsorted(arr, self.grid, side="left")
        k1 = pref[self.ib] - pref[self.ia]
        k0 = k_tot - k1

        lp = (
            (lg_a[k1] + self.lg_b[self.n1 - k1] - self.lg_ab_n1 - self.lb0)
            + (lg_a[k0] + self.lg_b[self.n0 - k0] - self.lg_ab_n0 - self.lb0)
        )
        log_h0 = float(lg_a[k_tot] + self.lg_b[self.m - k_tot] - self.lg_ab[self.m] - self.lb0)
        m_val = float(np.max(lp))
        log_h1 = m_val + math.log(float(np.sum(np.exp(lp - m_val)))) - self.log_n_pairs
        best_i = int(np.argmax(lp))
        a_map = int(self.grid[self.ia[best_i]])
        b_map = int(self.grid[self.ib[best_i]])
        n1_map = int(self.n1[best_i])
        n0_map = int(self.n0[best_i])
        k1_map = int(k1[best_i])
        k0_map = int(k0[best_i])
        return {
            "log_bf": float(log_h1 - log_h0),
            "max_log_bf": float(m_val - log_h0),
            "log_h0": float(log_h0),
            "log_h1": float(log_h1),
            "map_interval": [a_map, b_map],
            "map_doublets": k1_map,
            "map_len": n1_map,
            "map_expected_doublets": float(k_tot * n1_map / max(1, self.m)),
            "map_rate_inside": float(k1_map / max(1, n1_map)),
            "map_rate_outside": float(k0_map / max(1, n0_map)),
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "stream_len": int(self.m + 1),
            "grid_step": int(self.grid_step),
            "min_len": int(self.min_len),
            "n_intervals": int(self.n_pairs),
            "doublet_count": int(k_tot),
        }


def marginal_changepoint_log_bf(
    doublet_positions: Sequence[int],
    stream_len: int = 12956,
    grid_step: int = DEFAULT_CP_GRID_STEP,
    *,
    min_len: int = DEFAULT_CP_MIN_LEN,
    alpha: float = DEFAULT_CP_ALPHA,
    beta: float | None = None,
) -> dict[str, Any]:
    """Compute exact Beta-Binomial marginal-likelihood log Bayes factor for a 2-changepoint session."""
    if stream_len < 4:
        raise ValueError("stream_len must be >= 4")
    if grid_step < 1:
        raise ValueError("grid_step must be >= 1")
    valid = np.unique(
        np.asarray([int(p) for p in doublet_positions if 0 <= int(p) < stream_len - 1], dtype=np.int64)
    )
    eng = _BetaBinomChangepointEngine(
        stream_len=stream_len,
        k_total=int(valid.size),
        grid_step=grid_step,
        min_len=min_len,
        alpha=alpha,
        beta=beta,
    )
    return eng.evaluate(valid)


def _calibrate_c5b_and_out_of_position(
    runes: Sequence[int],
    t7_stats: dict[str, Any],
    *,
    n_null_cal: int = 250,
    n_null_eval: int = 250,
    n_pos_eval: int = 250,
    grid_step: int = DEFAULT_CP_GRID_STEP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Calibrate C5b detector on independent nulls & planted sessions, plus out-of-position LP2 tests."""
    n = len(runes)
    m = n - 1
    dpos = t7_stats["doublet_positions"]
    k = len(dpos)
    t7_a, t7_b = t7_stats["t7_span"]

    eng = _BetaBinomChangepointEngine(
        stream_len=n,
        k_total=k,
        grid_step=grid_step,
        min_len=DEFAULT_CP_MIN_LEN,
        alpha=DEFAULT_CP_ALPHA,
        beta=None,
    )
    lp2_res = eng.evaluate(dpos)

    # Prior sensitivity table on real LP2
    prior_sensitivity: dict[str, dict[str, Any]] = {}
    for label, a_p, b_p in (
        ("empirical_bayes_0.5", 0.5, None),
        ("jeffreys_0.5_0.5", 0.5, 0.5),
        ("laplace_1.0_1.0", 1.0, 1.0),
        ("informative_1.0_150", 1.0, 150.0),
    ):
        pe = _BetaBinomChangepointEngine(
            stream_len=n, k_total=k, grid_step=grid_step, min_len=DEFAULT_CP_MIN_LEN, alpha=a_p, beta=b_p
        )
        res_p = pe.evaluate(dpos)
        prior_sensitivity[label] = {
            "alpha": res_p["alpha"],
            "beta": res_p["beta"],
            "log_bf": res_p["log_bf"],
            "max_log_bf": res_p["max_log_bf"],
            "map_interval": res_p["map_interval"],
            "map_doublets": res_p["map_doublets"],
        }

    # Separate calibration null set -> threshold targeting ~3% FPR (strictly <= 5% on held-out nulls)
    rng = random.Random(seed)
    null_cal = [eng.evaluate(sorted(rng.sample(range(m), k)))["log_bf"] for _ in range(n_null_cal)]
    null_cal_sorted = sorted(null_cal)
    q_idx = min(len(null_cal_sorted) - 1, max(0, int(math.ceil(0.97 * len(null_cal_sorted))) - 1))
    threshold_bf = float(null_cal_sorted[q_idx])

    # Independent held-out evaluation nulls
    null_eval = [eng.evaluate(sorted(rng.sample(range(m), k)))["log_bf"] for _ in range(n_null_eval)]
    null_fpr = sum(1 for x in null_eval if x > threshold_bf) / max(1, len(null_eval))

    # Planted low-doublet sessions (T7-like: length 1650, 0-1 doublet inside, random offset)
    pos_low: list[float] = []
    pos_low_0: list[float] = []
    pos_high: list[float] = []
    sess_len = 1650
    for i in range(n_pos_eval):
        st = rng.randrange(0, m - sess_len)
        en = st + sess_len
        outside = [p for p in range(m) if not (st <= p < en)]
        k_in = 0 if (i % 2 == 0) else 1
        d_low = sorted(rng.sample(outside, k - k_in) + (rng.sample(range(st, en), k_in) if k_in else []))
        pos_low.append(eng.evaluate(d_low)["log_bf"])
        if k_in == 0:
            pos_low_0.append(pos_low[-1])

    # Planted high-doublet sessions (28 doublets in 1650 runes, ~2.5x background rate)
    n_high = max(100, n_pos_eval // 2)
    for _ in range(n_high):
        st = rng.randrange(0, m - sess_len)
        en = st + sess_len
        outside = [p for p in range(m) if not (st <= p < en)]
        d_high = sorted(rng.sample(outside, max(0, k - 28)) + rng.sample(range(st, en), 28))
        pos_high.append(eng.evaluate(d_high)["log_bf"])

    session_power = sum(1 for x in pos_low if x > threshold_bf) / max(1, len(pos_low))
    high_power = sum(1 for x in pos_high if x > threshold_bf) / max(1, len(pos_high))
    lp2_null_p = (sum(1 for x in null_eval if x >= lp2_res["log_bf"]) + 1) / (len(null_eval) + 1)
    # Conservative 5% empirical upper bound on FPR
    null_cal_fpr = sum(1 for x in null_cal if x > threshold_bf) / max(1, len(null_cal))

    # ------------------------------------------------------------------
    # Out-of-position (post-selection-safe) tests: T7 span vs rest of LP2
    # ------------------------------------------------------------------
    arr = np.asarray(runes, dtype=np.int64)
    in_mask = np.zeros(n, dtype=bool)
    in_mask[t7_a : t7_b + 1] = True
    inside = arr[in_mask]
    outside = arr[~in_mask]

    oop_tests: dict[str, Any] = {}
    oop_pvals: list[float] = []
    oop_names: list[str] = []

    # (1) Unigram homogeneity (2x29 chi2, df=28)
    c_in = np.bincount(inside, minlength=N_RUNES).astype(np.float64)
    c_out = np.bincount(outside, minlength=N_RUNES).astype(np.float64)
    tot = c_in + c_out
    n_in = float(inside.size)
    n_out = float(outside.size)
    e_in = tot * (n_in / n)
    e_out = tot * (n_out / n)
    chi2_uni = float(
        np.sum(np.where(e_in > 0, (c_in - e_in) ** 2 / e_in, 0.0))
        + np.sum(np.where(e_out > 0, (c_out - e_out) ** 2 / e_out, 0.0))
    )
    p_uni = _chi2_sf(chi2_uni, N_RUNES - 1)
    oop_tests["unigram_in_vs_out"] = {"chi2": chi2_uni, "df": N_RUNES - 1, "p_raw": p_uni}
    oop_names.append("unigram_in_vs_out")
    oop_pvals.append(p_uni)

    # (2) Non-zero first-difference Δc != 0 distribution (2x28 chi2, df=27) — excludes doublets!
    d_in = (inside[1:] - inside[:-1]) % N_RUNES
    d_in = d_in[d_in != 0] - 1
    d_out1 = (arr[1:t7_a] - arr[: max(0, t7_a - 1)]) % N_RUNES if t7_a > 1 else np.empty(0, dtype=np.int64)
    d_out2 = (arr[t7_b + 2 :] - arr[t7_b + 1 : -1]) % N_RUNES if t7_b + 2 < n else np.empty(0, dtype=np.int64)
    d_out = np.concatenate([d_out1, d_out2])
    d_out = d_out[d_out != 0] - 1
    dc_in = np.bincount(d_in, minlength=N_RUNES - 1).astype(np.float64)
    dc_out = np.bincount(d_out, minlength=N_RUNES - 1).astype(np.float64)
    dtot = dc_in + dc_out
    dn_in = float(d_in.size)
    dn_out = float(d_out.size)
    de_in = dtot * (dn_in / max(1.0, dn_in + dn_out))
    de_out = dtot * (dn_out / max(1.0, dn_in + dn_out))
    chi2_diff = float(
        np.sum(np.where(de_in > 0, (dc_in - de_in) ** 2 / de_in, 0.0))
        + np.sum(np.where(de_out > 0, (dc_out - de_out) ** 2 / de_out, 0.0))
    )
    p_diff = _chi2_sf(chi2_diff, N_RUNES - 2)
    oop_tests["nonzero_delta_in_vs_out"] = {"chi2": chi2_diff, "df": N_RUNES - 2, "p_raw": p_diff}
    oop_names.append("nonzero_delta_in_vs_out")
    oop_pvals.append(p_diff)

    # (3) Lag-2..10 repeat rate in T7 vs outside (two-proportion z-test)
    rep_in = sum(int(np.sum(inside[lag:] == inside[:-lag])) for lag in range(2, 11))
    tot_in = sum(int(inside.size - lag) for lag in range(2, 11))
    rep_out = sum(int(np.sum(outside[lag:] == outside[:-lag])) for lag in range(2, 11))
    tot_out = sum(int(outside.size - lag) for lag in range(2, 11))
    r_in = rep_in / max(1, tot_in)
    r_out = rep_out / max(1, tot_out)
    r_pool = (rep_in + rep_out) / max(1, tot_in + tot_out)
    se_r = math.sqrt(max(1e-12, r_pool * (1.0 - r_pool) * (1.0 / tot_in + 1.0 / tot_out)))
    z_lag = (r_in - r_out) / se_r
    p_lag = _normal_two_sided_p(z_lag)
    oop_tests["lag2_10_repeat_in_vs_out"] = {
        "rate_in": r_in,
        "rate_out": r_out,
        "z": z_lag,
        "p_raw": p_lag,
    }
    oop_names.append("lag2_10_repeat_in_vs_out")
    oop_pvals.append(p_lag)

    # (4) Index of coincidence (IoC) inside vs outside (permutation test)
    def _ioc(seq: np.ndarray) -> float:
        cnt = np.bincount(seq, minlength=N_RUNES)
        ln = int(seq.size)
        return float(np.sum(cnt * (cnt - 1)) / max(1, ln * (ln - 1)))

    ioc_in = _ioc(inside)
    ioc_out = _ioc(outside)
    diff_ioc_obs = abs(ioc_in - ioc_out)
    rng_np = np.random.default_rng(seed + 17)
    n_perm_oop = 400
    perm_ge_ioc = 0
    perm_ge_mean = 0
    mean_diff_obs = abs(float(np.mean(inside) - np.mean(outside)))
    for _ in range(n_perm_oop):
        perm = rng_np.permutation(arr)
        pi = perm[: int(n_in)]
        po = perm[int(n_in) :]
        if abs(_ioc(pi) - _ioc(po)) >= diff_ioc_obs:
            perm_ge_ioc += 1
        if abs(float(np.mean(pi) - np.mean(po))) >= mean_diff_obs:
            perm_ge_mean += 1
    p_ioc = (perm_ge_ioc + 1) / (n_perm_oop + 1)
    p_mean = (perm_ge_mean + 1) / (n_perm_oop + 1)
    oop_tests["ioc_in_vs_out"] = {"ioc_in": ioc_in, "ioc_out": ioc_out, "p_raw": p_ioc}
    oop_names.append("ioc_in_vs_out")
    oop_pvals.append(p_ioc)
    oop_tests["rune_mean_in_vs_out"] = {
        "mean_in": float(np.mean(inside)),
        "mean_out": float(np.mean(outside)),
        "p_raw": p_mean,
    }
    oop_names.append("rune_mean_in_vs_out")
    oop_pvals.append(p_mean)

    # (5) Out-of-window doublet gap autocorrelation (removing T7 span [2739, 4388] entirely)
    rem_dpos = [p if p < t7_a else p - (t7_b - t7_a + 1) for p in dpos if not (t7_a <= p <= t7_b)]
    rem_len = n - (t7_b - t7_a + 1)
    rem_stats = _doublet_stats_from_positions(rem_dpos, stream_len=rem_len, n_mc=400, seed=seed + 31)
    gaps_left = [dpos[i + 1] - dpos[i] for i in range(len(dpos) - 1) if dpos[i + 1] < t7_a]
    gaps_right = [dpos[i + 1] - dpos[i] for i in range(len(dpos) - 1) if dpos[i] > t7_b]
    px = [float(x) for x in (gaps_left[:-1] + gaps_right[:-1])]
    py = [float(x) for x in (gaps_left[1:] + gaps_right[1:])]
    r1_no_splice = _pearson_corr(px, py)
    r1_left = _pearson_corr([float(x) for x in gaps_left[:-1]], [float(x) for x in gaps_left[1:]])
    r1_right = _pearson_corr([float(x) for x in gaps_right[:-1]], [float(x) for x in gaps_right[1:]])
    oop_tests["residual_gaps_excluding_t7"] = {
        "remaining_doublets": len(rem_dpos),
        "remaining_len": rem_len,
        "lag1_autocorr": rem_stats["lag1_autocorr"],
        "lag1_autocorr_no_splice": float(r1_no_splice),
        "left_only_lag1_autocorr": float(r1_left),
        "right_only_lag1_autocorr": float(r1_right),
        "p_raw": rem_stats["p_values"]["perm_lag1_autocorr"],
        "dispersion_20bins": rem_stats["dispersion_20bins"],
    }
    oop_names.append("residual_gaps_excluding_t7")
    oop_pvals.append(rem_stats["p_values"]["perm_lag1_autocorr"])

    # (6) 3-session unigram homogeneity S1 vs S2 vs S3 (3x29 chi2, df=56)
    s1, s2, s3 = arr[:t7_a], arr[t7_a : t7_b + 1], arr[t7_b + 1 :]
    cs = np.stack([np.bincount(s, minlength=N_RUNES) for s in (s1, s2, s3)]).astype(np.float64)
    col_sums = cs.sum(axis=0, keepdims=True)
    row_sums = cs.sum(axis=1, keepdims=True)
    exp3 = row_sums @ col_sums / float(n)
    chi2_3 = float(np.sum(np.where(exp3 > 0, (cs - exp3) ** 2 / exp3, 0.0)))
    p_3 = _chi2_sf(chi2_3, 2 * (N_RUNES - 1))
    oop_tests["unigram_s1_s2_s3"] = {"chi2": chi2_3, "df": 2 * (N_RUNES - 1), "p_raw": p_3}
    oop_names.append("unigram_s1_s2_s3")
    oop_pvals.append(p_3)

    # Apply Holm-Bonferroni correction across out-of-position tests
    oop_holm = _holm_adjust(oop_pvals)
    for name, ph in zip(oop_names, oop_holm):
        oop_tests[name]["p_holm"] = ph

    # 3-session summary
    def _sess_summary(seg: np.ndarray, a_idx: int, b_idx: int) -> dict[str, Any]:
        nd = int(np.sum(seg[:-1] == seg[1:])) if seg.size > 1 else 0
        return {
            "span": [int(a_idx), int(b_idx)],
            "length": int(seg.size),
            "doublets": nd,
            "doublet_rate": float(nd / max(1, seg.size - 1)),
            "ioc": _ioc(seg),
        }

    return {
        "lp2_result": lp2_res,
        "lp2_null_p": float(lp2_null_p),
        "threshold_log_bf": float(threshold_bf),
        "prior_sensitivity": prior_sensitivity,
        "n_null_cal": int(n_null_cal),
        "n_null_eval": int(n_null_eval),
        "n_pos_eval": int(n_pos_eval),
        "n_pos_high_eval": int(n_high),
        "null_cal_fpr": float(null_cal_fpr),
        "null_fpr": float(null_fpr),
        "null_eval_mean": float(sum(null_eval) / max(1, len(null_eval))),
        "null_eval_max": float(max(null_eval)) if null_eval else 0.0,
        "pos_low_mean": float(sum(pos_low) / max(1, len(pos_low))),
        "pos_low_min": float(min(pos_low)) if pos_low else 0.0,
        "session_power": float(session_power),
        "high_rate_power": float(high_power),
        "t7_s1_s2_s3_summary": {
            "S1": _sess_summary(s1, 0, t7_a),
            "S2": _sess_summary(s2, t7_a, t7_b + 1),
            "S3": _sess_summary(s3, t7_b + 1, n),
        },
        "out_of_position_tests": oop_tests,
    }


# ---------------------------------------------------------------------------
# 3. C22 boundary alignment across 8 structural boundary types + Holm
# ---------------------------------------------------------------------------

def _derive_unit_ids(positions: dict[str, Any], ctx: dict[str, Any] | None = None) -> dict[str, list[int]]:
    """Build all 8 contiguous LP2 unit-ID sequences of length len(positions['rune'])."""
    n = len(positions["rune"])
    book_pages = positions["book_page"]
    spread_ids = [int(bp) // 2 for bp in book_pages]

    # Derive number_block IDs from inline kind="number" tokens in corpus.words
    if ctx is None:
        ctx = load_lp_context()
    corpus = ctx["corpus"]
    lp2_set = set(ALL_LP2_SEGMENTS)
    num_block_ids: list[int] = []
    blk = 0
    saw_number = False
    for w in corpus.words:
        if not (17 <= w.scan <= 72):
            continue
        if w.kind == "number":
            saw_number = True
        elif w.kind == "rune" and w.segment in lp2_set:
            if saw_number and num_block_ids:
                blk += 1
            saw_number = False
            num_block_ids.extend([blk] * len(w.runes))
    if len(num_block_ids) != n:
        # Fallback if custom/truncated positions dict is passed
        num_block_ids = [0] * n

    return {
        "segment": [int(x) for x in positions["segment"]],
        "paragraph": [int(x) for x in positions["paragraph"]],
        "clause": [int(x) for x in positions["clause"]],
        "line": [int(x) for x in positions["line"]],
        "page": [int(x) for x in positions["scan"]],
        "spread": spread_ids,
        "number_block": num_block_ids,
        "word": [int(x) for x in positions["word_idx"]],
    }


def _in_unit_positions(unit_ids: Sequence[int]) -> tuple[np.ndarray, list[int]]:
    pos: list[int] = []
    lengths: list[int] = []
    for i, x in enumerate(unit_ids):
        if i == 0 or x != unit_ids[i - 1]:
            lengths.append(0)
        pos.append(lengths[-1])
        lengths[-1] += 1
    return np.asarray(pos, dtype=np.int64), lengths


def _c22_agreements(cipher: np.ndarray, in_unit_pos: np.ndarray) -> int:
    counts = np.bincount(in_unit_pos * N_RUNES + cipher)
    return int((counts * (counts - 1) // 2).sum())


def _c22_analytic_mean_sd(lengths: Sequence[int]) -> tuple[float, float]:
    max_len = max(lengths, default=0)
    if max_len <= 0:
        return 0.0, 1.0
    m = np.zeros(max_len, dtype=np.int64)
    for ln in lengths:
        m[:ln] += 1
    mu = float(sum(math.comb(int(k), 2) for k in m) / N_RUNES)
    # Pairwise coincidence indicators across distinct triples are uncorrelated under uniform mod 29
    var = mu * (1.0 - 1.0 / N_RUNES)
    return mu, math.sqrt(max(var, 1.0))


def test_c22_alignments(
    positions: dict[str, Any],
    ctx: dict[str, Any] | None = None,
    *,
    n_null: int = 200,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run C22 key-restart & T7/doublet boundary alignment tests across 8 unit types with Holm correction."""
    if ctx is None:
        ctx = load_lp_context()
    runes = np.asarray(positions["rune"], dtype=np.int64)
    n = int(runes.size)
    dpos = list(positions.get("doublet_positions") or [i for i in range(n - 1) if runes[i] == runes[i + 1]])
    t7_stats = _doublet_stats_from_positions(dpos, stream_len=n, n_mc=0)
    t7_span = t7_stats["t7_span"] if len(t7_stats["t7_span"]) == 2 else [0, 0]

    unit_map = _derive_unit_ids(positions, ctx)
    rng = np.random.default_rng(seed)

    # Pre-generate flat nulls with soft anti-doublet suppression for empirical validity check
    null_streams = [_anti_doublet_flat_stream(n, rng) for _ in range(max(0, n_null))]

    # LP1 plaintext source for planted restart positive controls
    plain_runes = [r for w in ctx["plain_words"] for r in w]
    lp1_pool = np.asarray(plain_runes if plain_runes else list(range(N_RUNES)), dtype=np.int64)

    rows: dict[str, dict[str, Any]] = {}
    k_pvals: list[float] = []
    align_pvals: list[float] = []
    names: list[str] = list(C22_BOUNDARY_TYPES)

    # Global doublet rate for crossing-boundary comparison
    p_glob = len(dpos) / max(1, n - 1)

    for bname in names:
        ids = unit_map[bname]
        in_pos, lengths = _in_unit_positions(ids)
        k_obs = _c22_agreements(runes, in_pos)
        mu_ana, sd_ana = _c22_analytic_mean_sd(lengths)
        z_ana = (k_obs - mu_ana) / sd_ana
        p_raw_k = _normal_two_sided_p(z_ana)

        if null_streams:
            null_ks = np.array([_c22_agreements(ns, in_pos) for ns in null_streams], dtype=np.float64)
            mu_null = float(np.mean(null_ks))
            sd_null = max(1.0, float(np.std(null_ks, ddof=1))) if null_ks.size > 1 else sd_ana
            se_null = sd_null / math.sqrt(null_ks.size)
            null_max = int(np.max(null_ks))
            within_3se = abs(mu_null - mu_ana) <= 3.0 * max(se_null, sd_ana / math.sqrt(null_ks.size))
            p_emp_k = float((np.sum(np.abs(null_ks - mu_null) >= abs(k_obs - mu_null)) + 1) / (null_ks.size + 1))
        else:
            mu_null, sd_null, se_null, null_max, within_3se, p_emp_k = mu_ana, sd_ana, 0.0, k_obs, True, p_raw_k

        # Planted restart positive control: c = sigma_t(p) with LP1 plaintext
        max_t = int(in_pos.max()) + 1 if in_pos.size else 1
        alph = np.argsort(rng.random((max_t, N_RUNES)), axis=1)
        idx_p = rng.integers(0, int(lp1_pool.size), size=n)
        planted = alph[in_pos, lp1_pool[idx_p]]
        k_pos = _c22_agreements(planted, in_pos)
        z_pos = (k_pos - mu_ana) / sd_ana

        # Boundary positions (starts of each unit after index 0)
        b_starts = np.array([i for i in range(1, n) if ids[i] != ids[i - 1]], dtype=np.int64)
        n_bounds = int(b_starts.size)

        # Crossing vs within-unit doublet rate
        cross_set = set(int(x - 1) for x in b_starts)
        d_cross = sum(1 for p in dpos if p in cross_set)
        d_within = len(dpos) - d_cross
        n_within = max(1, (n - 1) - n_bounds)
        if n_bounds > 0 and n_within > 0:
            se_cross = math.sqrt(max(1e-12, p_glob * (1.0 - p_glob) * (1.0 / n_bounds + 1.0 / n_within)))
            z_cross = ((d_cross / n_bounds) - (d_within / n_within)) / se_cross
            p_cross = _normal_two_sided_p(z_cross)
        else:
            z_cross = 0.0
            p_cross = 1.0

        # Distance from T7 endpoints [2739, 4388] to nearest boundary of this type
        if n_bounds > 0:
            def _nearest_dist(pos_idx: int) -> int:
                j = int(np.searchsorted(b_starts, pos_idx))
                cand = []
                if j < n_bounds:
                    cand.append(abs(int(b_starts[j]) - pos_idx))
                if j > 0:
                    cand.append(abs(pos_idx - int(b_starts[j - 1])))
                return min(cand)

            d_t7_start = _nearest_dist(int(t7_span[0]))
            d_t7_end = _nearest_dist(int(t7_span[1]))
            # Analytical uniform expectation for min distance to random boundary point ~ E[gap]/4
            # Use permutation of boundary-free positions via uniform random draws
            rand_pts = rng.integers(0, n, size=1000)
            ins = np.searchsorted(b_starts, rand_pts)
            d_r = np.full(1000, n, dtype=np.int64)
            m_r = ins < n_bounds
            d_r[m_r] = np.minimum(d_r[m_r], np.abs(b_starts[ins[m_r]] - rand_pts[m_r]))
            m_l = ins > 0
            d_r[m_l] = np.minimum(d_r[m_l], np.abs(rand_pts[m_l] - b_starts[ins[m_l] - 1]))
            p_t7_start = float((np.sum(d_r <= d_t7_start) + 1) / (d_r.size + 1))
            p_t7_end = float((np.sum(d_r <= d_t7_end) + 1) / (d_r.size + 1))
            p_t7_align = min(1.0, 2.0 * min(p_t7_start, p_t7_end))
        else:
            d_t7_start = -1
            d_t7_end = -1
            p_t7_start = 1.0
            p_t7_end = 1.0
            p_t7_align = 1.0

        rows[bname] = {
            "n_units": len(lengths),
            "n_boundaries": n_bounds,
            "k_obs": int(k_obs),
            "k_analytic_mean": float(mu_ana),
            "k_analytic_sd": float(sd_ana),
            "k_z": float(z_ana),
            "p_raw": float(p_raw_k),
            "k_null_mean": float(mu_null),
            "k_null_sd": float(sd_null),
            "k_null_max": int(null_max),
            "p_emp": float(p_emp_k),
            "null_within_3se": bool(within_3se),
            "planted_restart_k": int(k_pos),
            "planted_restart_z": float(z_pos),
            "doublets_crossing": int(d_cross),
            "doublets_within": int(d_within),
            "crossing_rate": float(d_cross / max(1, n_bounds)),
            "within_rate": float(d_within / n_within),
            "crossing_z": float(z_cross),
            "p_crossing_raw": float(p_cross),
            "t7_start_dist": int(d_t7_start),
            "t7_end_dist": int(d_t7_end),
            "p_t7_align_raw": float(p_t7_align),
        }
        k_pvals.append(p_raw_k)
        align_pvals.append(p_t7_align)

    k_holm = _holm_adjust(k_pvals)
    align_holm = _holm_adjust(align_pvals)
    cross_holm = _holm_adjust([rows[nm]["p_crossing_raw"] for nm in names])
    for i, nm in enumerate(names):
        rows[nm]["p_holm"] = float(k_holm[i])
        rows[nm]["p_t7_align_holm"] = float(align_holm[i])
        rows[nm]["p_crossing_holm"] = float(cross_holm[i])

    # Diagnostic for C22's known line z ~= 2.989: localize by early/mid/late thirds
    line_ids = unit_map["line"]
    line_in_pos, _ = _in_unit_positions(line_ids)
    line_thirds: dict[str, dict[str, float]] = {}
    third_size = n // 3
    for label, a_i, b_i in (
        ("early", 0, third_size),
        ("middle", third_size, 2 * third_size),
        ("late", 2 * third_size, n),
    ):
        sub_r = runes[a_i:b_i]
        sub_l = line_ids[a_i:b_i]
        sub_p, sub_lens = _in_unit_positions(sub_l)
        ks = _c22_agreements(sub_r, sub_p)
        ms, sds = _c22_analytic_mean_sd(sub_lens)
        line_thirds[label] = {
            "span": [int(a_i), int(b_i)],
            "k_obs": int(ks),
            "k_mean": float(ms),
            "z": float((ks - ms) / sds),
        }
    # Check adjacent-line vs non-adjacent-line excess contribution? Check T7 span specifically:
    t7_line_ids = line_ids[t7_span[0] : t7_span[1] + 1]
    t7_lp, t7_llens = _in_unit_positions(t7_line_ids)
    t7_lk = _c22_agreements(runes[t7_span[0] : t7_span[1] + 1], t7_lp)
    t7_lm, t7_lsd = _c22_analytic_mean_sd(t7_llens)

    controls_pos_ok = all(rows[nm]["planted_restart_z"] >= 6.0 for nm in names)
    controls_neg_ok = all(rows[nm]["null_within_3se"] for nm in names)
    max_abs_z = max(abs(rows[nm]["k_z"]) for nm in names)
    min_p_holm = min(rows[nm]["p_holm"] for nm in names)
    min_t7_align_holm = min(rows[nm]["p_t7_align_holm"] for nm in names)

    return {
        "n_boundary_types": len(names),
        "boundary_types": names,
        "n_null_draws": int(n_null),
        "t7_span": [int(t7_span[0]), int(t7_span[1])],
        "results": rows,
        "line_z_diagnostic": {
            "overall_line_z": rows["line"]["k_z"],
            "overall_line_p_raw": rows["line"]["p_raw"],
            "overall_line_p_holm": rows["line"]["p_holm"],
            "pct_of_planted_restart": (
                100.0 * (rows["line"]["k_obs"] - rows["line"]["k_analytic_mean"])
                / max(1.0, rows["line"]["planted_restart_k"] - rows["line"]["k_analytic_mean"])
            ),
            "by_third": line_thirds,
            "t7_span_line_z": float((t7_lk - t7_lm) / t7_lsd),
        },
        "summary": {
            "max_abs_k_z": float(max_abs_z),
            "min_k_p_holm": float(min_p_holm),
            "min_t7_align_p_holm": float(min_t7_align_holm),
            "min_crossing_p_holm": float(min(rows[nm]["p_crossing_holm"] for nm in names)),
            "any_restart_pass_z6": bool(any(rows[nm]["k_z"] >= 6.0 for nm in names)),
            "controls_positive_ok": bool(controls_pos_ok),
            "controls_negative_ok": bool(controls_neg_ok),
        },
    }


# ---------------------------------------------------------------------------
# 4. Per-session key tests (S1/S2/S3 & MAP splits)
# ---------------------------------------------------------------------------

def _build_session_key_library(
    ctx: dict[str, Any],
    max_len: int,
    max_seeds: int = 120,
) -> list[tuple[str, np.ndarray]]:
    """Build deterministic numeric, magic-square, seed, and hash-derived keys mod 29."""
    keys: list[tuple[str, np.ndarray]] = []
    p_vals = list(islice(lp_keys.primes(), max(max_len + 10, 5000)))

    # Numeric sequences & LP-native constants
    keys.append(("primes_mod29", np.array([p % N_RUNES for p in p_vals[:max_len]], dtype=np.int64)))
    keys.append(("phi_primes_mod29", np.array([(p - 1) % N_RUNES for p in p_vals[:max_len]], dtype=np.int64)))
    keys.append(("integers_mod29", np.array([i % N_RUNES for i in range(max_len)], dtype=np.int64)))

    fib = [0, 1]
    while len(fib) < max_len:
        fib.append((fib[-1] + fib[-2]) % N_RUNES)
    keys.append(("fibonacci_mod29", np.array(fib[:max_len], dtype=np.int64)))

    lucas = [2, 1]
    while len(lucas) < max_len:
        lucas.append((lucas[-1] + lucas[-2]) % N_RUNES)
    keys.append(("lucas_mod29", np.array(lucas[:max_len], dtype=np.int64)))

    for cname in ("pi", "e", "phi", "sqrt2"):
        digs = lp_keys.constant_digits(cname, max_len, base=29)
        keys.append((f"const_{cname}_b29", np.array(list(digs[:max_len]), dtype=np.int64)))
        digs10 = lp_keys.constant_digits(cname, max_len, base=10)
        keys.append((f"const_{cname}_b10", np.array(list(digs10[:max_len]), dtype=np.int64)))

    # Magic squares (05.jpg 5x5 summing to 1033, scan 32 4x4)
    ms5 = extract_05_magic_square()
    mat = ms5["rows"]
    flat5 = [int(v) % N_RUNES for row in mat for v in row]
    if len(flat5) != 25:
        raise ValueError(f"Expected 25 entries in 05.jpg magic square, got {len(flat5)}")
    keys.append(("magic5x5_05_row", np.array(flat5, dtype=np.int64)))
    keys.append(("magic5x5_05_rev", np.array(flat5[::-1], dtype=np.int64)))
    keys.append(("magic4x4_32_row", np.array([v % N_RUNES for v in MAGIC_4X4_SCAN32], dtype=np.int64)))

    # Grid bytes from canonical LP2 base-60 grid
    gb = ctx.get("grid_bytes", b"")
    if gb:
        keys.append(("grid_bytes_mod29", np.array([b % N_RUNES for b in gb[:max_len]], dtype=np.int64)))

    # Repeating rune keys from extended seed corpus (exclude pure-hex hashes from Runeglish parsing)
    seeds = build_extended_seed_corpus(ctx)
    seen_rk: set[tuple[int, ...]] = set()
    used_seeds: list[str] = []
    hex_candidates: list[str] = []
    seen_hex: set[str] = set()
    for s in seeds:
        s_clean = s.strip().upper()
        if not s_clean:
            continue
        if _HEX_SEED_RE.match(s_clean):
            if len(s_clean) % 2 == 0 and s_clean not in seen_hex:
                seen_hex.add(s_clean)
                hex_candidates.append(s_clean)
            continue
        if not any("A" <= ch <= "Z" for ch in s_clean):
            continue
        rk = tuple(text_to_runeglish_tokens(s_clean, include_spaces=False))
        if len(rk) < 3 or rk in seen_rk:
            continue
        seen_rk.add(rk)
        keys.append((f"seed:{s_clean[:24]}", np.array(rk, dtype=np.int64)))
        used_seeds.append(s_clean)
        if len(used_seeds) >= max_seeds:
            break

    # Test selected pure-hex strings separately as raw byte streams (mod 29),
    # prioritizing non-60 lengths (e.g. 128-hex SHA-512 hash, 16-hex PGP key IDs).
    hex_priority = [h for h in hex_candidates if len(h) != 60] + [h for h in hex_candidates if len(h) == 60]
    for h_str in hex_priority[:32]:
        raw_b = bytes.fromhex(h_str)
        keys.append((f"hexbytes:{h_str[:16]}", np.array([b % N_RUNES for b in raw_b], dtype=np.int64)))

    # Always include canonical core seeds explicitly if not already present
    for core_s in ("DIVINITY", "CIRCUMFERENCES", "CICADA", "INSTAR", "PARABLE", "WISDOM", "PRIMES"):
        rk = tuple(text_to_runeglish_tokens(core_s, include_spaces=False))
        if rk not in seen_rk:
            seen_rk.add(rk)
            keys.append((f"seed:{core_s}", np.array(rk, dtype=np.int64)))

    # SHA-256 / SHA-512 hash-chain expansions for headline seeds
    for hs in ("3301", "1033", "CICADA", "DIVINITY", "PARABLE", "EMERSON", "DEOR"):
        for algo in ("sha256", "sha512"):
            h_fn = hashlib.sha256 if algo == "sha256" else hashlib.sha512
            buf = bytearray()
            ctr = 0
            while len(buf) < max_len:
                buf.extend(h_fn(f"{hs}:{ctr}".encode("utf-8")).digest())
                ctr += 1
            keys.append((f"{algo}:{hs}", np.array([b % N_RUNES for b in buf[:max_len]], dtype=np.int64)))

    return keys


def _decrypt_arr(cipher: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    k_rep = key[np.arange(cipher.size) % key.size]
    if mode == "sub":
        return (cipher - k_rep) % N_RUNES
    if mode == "add":
        return (cipher + k_rep) % N_RUNES
    return (k_rep - cipher) % N_RUNES


def _score_session_llr_table(q: Sequence[float]) -> np.ndarray:
    return np.array([math.log(max(float(qi), 1e-12) * N_RUNES) for qi in q], dtype=np.float64)


def _session_period_scan(seq: np.ndarray, log_q: np.ndarray, max_period: int = 40) -> dict[str, Any]:
    n = int(seq.size)
    best_ioc = 0.0
    best_ioc_p = 0
    best_llr = -1e100
    best_llr_p = 0
    best_llr_mode = "sub"
    trials = 0
    for p in range(1, min(max_period, max(1, n // 4)) + 1):
        # Label-free column IoC
        ioc_sum = 0.0
        for r in range(p):
            col = seq[r::p]
            m = int(col.size)
            if m > 1:
                cnt = np.bincount(col, minlength=N_RUNES)
                ioc_sum += float(np.sum(cnt * (cnt - 1)) / (m * (m - 1)))
        mean_ioc = ioc_sum / p
        trials += 1
        if mean_ioc > best_ioc:
            best_ioc = mean_ioc
            best_ioc_p = p

        # Best shift per column under sub (Vigenere)
        tot_sub = 0.0
        tot_beau = 0.0
        for r in range(p):
            col = seq[r::p]
            cnt = np.bincount(col, minlength=N_RUNES).astype(np.float64)
            # shifts: p = (c - k) % 29 => score(k) = sum_c cnt[c] * log_q[(c - k)%29]
            best_k_sub = -1e100
            best_k_beau = -1e100
            for k in range(N_RUNES):
                # fast roll
                sc_sub = float(np.dot(cnt, np.roll(log_q, k)))
                if sc_sub > best_k_sub:
                    best_k_sub = sc_sub
                idx_b = (k - np.arange(N_RUNES)) % N_RUNES
                sc_b = float(np.dot(cnt, log_q[idx_b]))
                if sc_b > best_k_beau:
                    best_k_beau = sc_b
            tot_sub += best_k_sub
            tot_beau += best_k_beau
            trials += 2
        if tot_sub > best_llr:
            best_llr = tot_sub
            best_llr_p = p
            best_llr_mode = "sub"
        if tot_beau > best_llr:
            best_llr = tot_beau
            best_llr_p = p
            best_llr_mode = "beaufort"

    # Expected column IoC under uniform random ~ 1/29 = 0.03448
    return {
        "max_period": int(min(max_period, max(1, n // 4))),
        "best_ioc": float(best_ioc),
        "best_ioc_period": int(best_ioc_p),
        "best_llr_raw": float(best_llr),
        "best_llr_period": int(best_llr_p),
        "best_llr_mode": best_llr_mode,
        "trials": int(trials),
    }


def _cross_session_reuse(
    sessions: Sequence[tuple[str, np.ndarray]],
    log_q_diff: np.ndarray,
) -> dict[str, Any]:
    """Check pairwise cross-session difference IoC (key reuse in depth) across both shift signs."""
    pair_results: list[dict[str, Any]] = []
    trials = 0
    mu_diff = float(np.mean(log_q_diff))
    var_diff = float(np.var(log_q_diff))
    for i in range(len(sessions)):
        for j in range(i + 1, len(sessions)):
            n1_name, s1 = sessions[i]
            n2_name, s2 = sessions[j]
            L = min(int(s1.size), int(s2.size))
            if L < 50:
                continue
            # Scan signed relative shift (both a[off:] vs b[:] and b[off:] vs a[:]) for fwd and rev
            best_z = -1e100
            best_z_off = 0
            best_z_dir = "fwd"
            best_z_ov = 0
            best_z_llr = -1e100
            best_z_shifted = "none"
            best_off = 0
            best_dir = "fwd"
            best_ov = 0
            best_llr = -1e100
            best_shifted = "none"
            max_shift = min(max(1, abs(int(s1.size) - int(s2.size)) + 200), 600)

            for direction, a, b in (("fwd", s1, s2), ("rev", s1, s2[::-1])):
                candidates: list[tuple[int, str, np.ndarray, np.ndarray, int]] = []
                ov0 = min(int(a.size), int(b.size))
                if ov0 >= 100:
                    candidates.append((0, "none", a[:ov0], b[:ov0], ov0))
                lim_a = min(max_shift, int(a.size) - 100)
                for off in range(1, max(1, lim_a)):
                    ov = min(int(b.size), int(a.size) - off)
                    if ov < 100:
                        break
                    candidates.append((off, n1_name, a[off : off + ov], b[:ov], ov))
                lim_b = min(max_shift, int(b.size) - 100)
                for off in range(1, max(1, lim_b)):
                    ov = min(int(a.size), int(b.size) - off)
                    if ov < 100:
                        break
                    candidates.append((-off, n2_name, b[off : off + ov], a[:ov], ov))

                for signed_off, shifted_lbl, lhs, rhs, ov in candidates:
                    diff = (lhs - rhs) % N_RUNES
                    sc = float(np.sum(log_q_diff[diff]))
                    sd = math.sqrt(max(1e-9, ov * var_diff))
                    z_sc = (sc - ov * mu_diff) / sd
                    trials += 1
                    if sc > best_llr:
                        best_llr = sc
                        best_off = signed_off
                        best_dir = direction
                        best_ov = ov
                        best_shifted = shifted_lbl
                    if z_sc > best_z:
                        best_z = z_sc
                        best_z_off = signed_off
                        best_z_dir = direction
                        best_z_ov = ov
                        best_z_llr = sc
                        best_z_shifted = shifted_lbl

            pair_results.append({
                "pair": f"{n1_name}_vs_{n2_name}",
                "best_llr": float(best_llr),
                "best_llr_overlap": int(best_ov),
                "best_offset": int(best_off),
                "shifted_session": best_shifted,
                "direction": best_dir,
                "best_z": float(best_z),
                "best_z_llr": float(best_z_llr),
                "best_z_overlap": int(best_z_ov),
                "best_z_offset": int(best_z_off),
                "best_z_shifted_session": best_z_shifted,
                "best_z_direction": best_z_dir,
            })
    return {"pairs": pair_results, "trials": int(trials)}


def test_per_session_keys(
    runes: Sequence[int],
    boundaries: Sequence[int],
    ctx: dict[str, Any] | None = None,
    *,
    max_seeds: int = 120,
    max_period: int = 32,
) -> dict[str, Any]:
    """Test named keys, numeric streams, hash chains, periodic keys, and cross-session reuse per session."""
    if ctx is None:
        ctx = load_lp_context()
    arr = np.asarray(runes, dtype=np.int64)
    n = int(arr.size)
    # Normalize boundary indices to sorted unique interior points
    cuts = sorted({int(b) for b in boundaries if 0 < int(b) < n})
    spans = []
    prev = 0
    for idx, c in enumerate(cuts):
        spans.append((f"S{idx + 1}", prev, c))
        prev = c
    spans.append((f"S{len(cuts) + 1}", prev, n))

    q = ctx["q"]
    wordlist = ctx["wordlist"]
    log_q = _score_session_llr_table(q)
    # Distribution of p_j - p_i mod 29 for key-reuse diff LLR
    p_diff = np.zeros(N_RUNES, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    for d in range(N_RUNES):
        p_diff[d] = float(np.sum(q_arr * np.roll(q_arr, -d)))
    log_q_diff = np.log(np.maximum(p_diff, 1e-12) * N_RUNES)

    max_sess_len = max((b - a for _, a, b in spans), default=1)
    key_lib = _build_session_key_library(ctx, max_len=max_sess_len, max_seeds=max_seeds)

    total_trials = 0
    best_overall_score = -1e100
    best_overall_hit: dict[str, Any] | None = None
    session_reports: list[dict[str, Any]] = []
    session_arrays: list[tuple[str, np.ndarray]] = []
    candidate_hits: list[dict[str, Any]] = []

    for s_name, a_idx, b_idx in spans:
        seg = arr[a_idx:b_idx]
        session_arrays.append((s_name, seg))
        s_len = int(seg.size)
        if s_len == 0:
            continue
        cnt = np.bincount(seg, minlength=N_RUNES).astype(np.float64)
        exp = s_len / N_RUNES
        chi2_u = float(np.sum((cnt - exp) ** 2 / max(exp, 1e-9)))
        p_u = _chi2_sf(chi2_u, N_RUNES - 1)
        ioc = float(np.sum(cnt * (cnt - 1)) / max(1, s_len * (s_len - 1)))
        nd = int(np.sum(seg[:-1] == seg[1:])) if s_len > 1 else 0

        top_keys: list[dict[str, Any]] = []
        best_s_llr = -1e100
        for k_name, k_arr in key_lib:
            if k_arr.size == 0:
                continue
            for mode in KEY_MODES:
                plain = _decrypt_arr(seg, k_arr, mode)
                llr = float(np.sum(log_q[plain]))
                total_trials += 1
                if llr > best_s_llr:
                    best_s_llr = llr
                if len(top_keys) < 5 or llr > top_keys[-1]["llr"]:
                    top_keys.append({"key": k_name, "mode": mode, "llr": llr})
                    top_keys.sort(key=lambda x: x["llr"], reverse=True)
                    if len(top_keys) > 5:
                        top_keys.pop()
                if llr >= KEY_LLR_THRESHOLD:
                    # Secondary multi-register + wordlist check
                    preview = decode_preview(seg.tolist(), k_arr.tolist(), mode=mode)
                    eng = score_english_words(preview, wordlist)
                    if eng.get("unspaced_char_fraction", eng["char_fraction"]) >= KEY_ENGLISH_MIN_FRAC:
                        candidate_hits.append({
                            "session": s_name,
                            "span": [a_idx, b_idx],
                            "key": k_name,
                            "mode": mode,
                            "llr": float(llr),
                            "english_char_fraction": float(eng.get("unspaced_char_fraction", eng["char_fraction"])),
                            "preview": preview[:120],
                        })

        # Multi-register check on the best key per session (top 3)
        for tk in top_keys[:3]:
            k_match = next(ka for kn, ka in key_lib if kn == tk["key"])
            plain_list = _decrypt_arr(seg, k_match, tk["mode"]).tolist()
            reg_scores = {rn: float(score_register_llr(plain_list, rn)) for rn in REGISTER_NAMES}
            best_reg = max(reg_scores.items(), key=lambda kv: kv[1])
            tk["best_register"] = best_reg[0]
            tk["best_register_llr"] = float(best_reg[1])

        if best_s_llr > best_overall_score:
            best_overall_score = best_s_llr
            best_overall_hit = {"session": s_name, **top_keys[0]} if top_keys else None

        # Short periodic key scan inside this session
        per_res = _session_period_scan(seg, log_q, max_period=max_period)
        total_trials += per_res["trials"]

        session_reports.append({
            "session": s_name,
            "span": [int(a_idx), int(b_idx)],
            "length": s_len,
            "doublets": nd,
            "doublet_rate": float(nd / max(1, s_len - 1)),
            "unigram_chi2": float(chi2_u),
            "unigram_p": float(p_u),
            "ioc": float(ioc),
            "best_key_llr": float(best_s_llr),
            "top_keys": top_keys,
            "period_scan": per_res,
        })

    # Cross-session key reuse check
    reuse_res = _cross_session_reuse(session_arrays, log_q_diff)
    total_trials += reuse_res["trials"]
    for pr in reuse_res["pairs"]:
        if pr["best_z"] >= CROSS_REUSE_Z_THRESHOLD and pr["best_z_llr"] > 0.0:
            candidate_hits.append({
                "type": "cross_session_reuse",
                "pair": pr["pair"],
                "best_z": float(pr["best_z"]),
                "best_z_llr": float(pr["best_z_llr"]),
                "offset": int(pr["best_z_offset"]),
                "shifted_session": pr["best_z_shifted_session"],
                "direction": pr["best_z_direction"],
                "overlap": int(pr["best_z_overlap"]),
            })

    return {
        "boundaries": cuts,
        "n_sessions": len(session_reports),
        "n_keys_tested": len(key_lib),
        "trials": int(total_trials),
        "best_score": float(best_overall_score if best_overall_score > -1e99 else 0.0),
        "best_candidate": best_overall_hit,
        "threshold": float(KEY_LLR_THRESHOLD),
        "sessions": session_reports,
        "cross_session_reuse": reuse_res,
        "hits": candidate_hits,
    }


def _run_per_session_controls(ctx: dict[str, Any], seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Verify per-session key tester catches planted keys & bidirectional reuse and stays clean on nulls."""
    plain_words = ctx["plain_words"]
    lp1 = [r for w in plain_words for r in w]
    seg_len = min(500, len(lp1))
    div_key = text_to_runeglish_tokens("DIVINITY", include_spaces=False)
    p_vals = list(islice(lp_keys.primes(), seg_len))
    prime_key = [p % N_RUNES for p in p_vals]
    # Encrypt with mode="sub" convention: c = (p + k) % 29
    c_div = [(lp1[i] + div_key[i % len(div_key)]) % N_RUNES for i in range(seg_len)]
    c_pri = [(lp1[i] + prime_key[i % len(prime_key)]) % N_RUNES for i in range(seg_len)]
    rng = random.Random(seed + 101)
    c_null = [rng.randrange(N_RUNES) for _ in range(seg_len)]
    synth = c_null + c_div + c_pri
    res = test_per_session_keys(synth, [seg_len, 2 * seg_len], ctx=ctx, max_seeds=40, max_period=12)
    s1, s2, s3 = res["sessions"]
    pos_div_ok = (
        s2["top_keys"][0]["key"] == "seed:DIVINITY"
        and s2["top_keys"][0]["mode"] == "sub"
        and s2["best_key_llr"] >= KEY_LLR_THRESHOLD
    )
    pos_pri_ok = (
        s3["top_keys"][0]["key"] == "primes_mod29"
        and s3["top_keys"][0]["mode"] == "sub"
        and s3["best_key_llr"] >= KEY_LLR_THRESHOLD
    )
    neg_null_ok = s1["best_key_llr"] < KEY_LLR_THRESHOLD

    # Bidirectional cross-session reuse control (unequal lengths: longer=1000, shorter=850)
    reuse_len = 1000
    if len(lp1) >= 2 * reuse_len:
        reuse_p1 = lp1[:reuse_len]
        reuse_p2 = lp1[reuse_len : 2 * reuse_len]
    else:
        reuse_p1 = [lp1[i % len(lp1)] for i in range(reuse_len)]
        reuse_p2 = [lp1[(i + reuse_len) % len(lp1)] for i in range(reuse_len)]
    otk = [rng.randrange(N_RUNES) for _ in range(reuse_len)]
    c_r1 = np.array([(reuse_p1[i] + otk[i]) % N_RUNES for i in range(reuse_len)], dtype=np.int64)
    c_r2 = np.array([(reuse_p2[i] + otk[i]) % N_RUNES for i in range(reuse_len)], dtype=np.int64)
    c_r_null = np.array([rng.randrange(N_RUNES) for _ in range(reuse_len)], dtype=np.int64)
    q_arr = np.asarray(ctx["q"], dtype=np.float64)
    p_diff = np.array([float(np.sum(q_arr * np.roll(q_arr, -d))) for d in range(N_RUNES)], dtype=np.float64)
    log_q_diff = np.log(np.maximum(p_diff, 1e-12) * N_RUNES)
    # Case A: first session shifted +50 vs second (s1[50:] aligns with s2[:])
    res_pos_shift = _cross_session_reuse([("L", c_r1), ("S", c_r2[50:900])], log_q_diff)["pairs"][0]
    # Case B: second session shifted +50 vs first (s2[50:] aligns with s1[:])
    res_neg_shift = _cross_session_reuse([("S", c_r1[50:900]), ("L", c_r2[:950])], log_q_diff)["pairs"][0]
    res_null_reuse = _cross_session_reuse([("A", c_r1), ("B", c_r_null)], log_q_diff)["pairs"][0]
    reuse_pos_ok = (
        res_pos_shift["best_z"] >= CROSS_REUSE_Z_THRESHOLD
        and res_pos_shift["best_z_llr"] > 0.0
        and res_pos_shift["best_z_offset"] == 50
        and res_pos_shift["best_z_direction"] == "fwd"
    )
    reuse_neg_ok = (
        res_neg_shift["best_z"] >= CROSS_REUSE_Z_THRESHOLD
        and res_neg_shift["best_z_llr"] > 0.0
        and res_neg_shift["best_z_offset"] == -50
        and res_neg_shift["best_z_direction"] == "fwd"
    )
    reuse_neg_ctrl_ok = not (
        res_null_reuse["best_z"] >= CROSS_REUSE_Z_THRESHOLD
        and res_null_reuse["best_z_llr"] > 0.0
    )

    return {
        "positive_passed": bool(pos_div_ok and pos_pri_ok and reuse_pos_ok and reuse_neg_ok),
        "negative_passed": bool(neg_null_ok and reuse_neg_ctrl_ok),
        "divinity_top": s2["top_keys"][0],
        "primes_top": s3["top_keys"][0],
        "null_best_llr": float(s1["best_key_llr"]),
        "reuse_pos_shift_ctrl": res_pos_shift,
        "reuse_neg_shift_ctrl": res_neg_shift,
        "reuse_null_ctrl": res_null_reuse,
    }


# ---------------------------------------------------------------------------
# Stage runner & CLI
# ---------------------------------------------------------------------------

def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage BF analysis, validate schema, and write JSON report."""
    t0 = time.perf_counter()
    ctx = load_lp_context()
    positions = get_lp2_rune_positions(ctx)
    runes = ctx["lp2_all_runes"]

    n_mc_t7 = 300 if quick else 1000
    n_cp_null = 200 if quick else 300
    n_cp_pos = 200 if quick else 300
    n_c22_null = 60 if quick else 200
    max_seeds = 60 if quick else 400
    max_period = 20 if quick else 36

    t7_stats = compute_t7_stats(runes, n_mc=n_mc_t7, seed=DEFAULT_SEED)
    c5b = _calibrate_c5b_and_out_of_position(
        runes,
        t7_stats,
        n_null_cal=n_cp_null,
        n_null_eval=n_cp_null,
        n_pos_eval=n_cp_pos,
        grid_step=DEFAULT_CP_GRID_STEP,
        seed=DEFAULT_SEED,
    )
    c22 = test_c22_alignments(positions, ctx=ctx, n_null=n_c22_null, seed=DEFAULT_SEED)

    # Per-session key tests on BOTH exact T7 split [2739, 4388] and C5b MAP split
    t7_bounds = t7_stats["t7_span"]
    map_bounds = c5b["lp2_result"]["map_interval"]
    pk_t7 = test_per_session_keys(runes, t7_bounds, ctx=ctx, max_seeds=max_seeds, max_period=max_period)
    pk_map = test_per_session_keys(runes, map_bounds, ctx=ctx, max_seeds=max_seeds, max_period=max_period)
    pk_ctrl = _run_per_session_controls(ctx, seed=DEFAULT_SEED)

    per_session_report = {
        "t7_split": pk_t7,
        "map_split": pk_map,
        "controls": pk_ctrl,
        "best_score": float(max(pk_t7["best_score"], pk_map["best_score"])),
        "trials": int(pk_t7["trials"] + pk_map["trials"]),
    }

    # Combine hits (strict thresholds only; no false promotions)
    hits: list[dict[str, Any]] = []
    for src_label, pk in (("t7_split", pk_t7), ("map_split", pk_map)):
        for h in pk["hits"]:
            hits.append({"source": f"per_session_{src_label}", **h})

    # Also check strict C5b hit threshold (marginal log_bf > max(null_max + 2.0, 5.0))
    cp_hit_thr = max(float(c5b["null_eval_max"]) + 2.0, 5.0)
    if float(c5b["lp2_result"]["log_bf"]) >= cp_hit_thr:
        hits.append({
            "source": "c5b_changepoint",
            "log_bf": float(c5b["lp2_result"]["log_bf"]),
            "map_interval": c5b["lp2_result"]["map_interval"],
            "threshold": cp_hit_thr,
        })

    c5b_pos_ok = c5b["session_power"] >= 0.80 and c5b["high_rate_power"] >= 0.90
    c5b_neg_ok = c5b["null_fpr"] <= 0.05
    c22_pos_ok = c22["summary"]["controls_positive_ok"]
    c22_neg_ok = c22["summary"]["controls_negative_ok"]
    pk_pos_ok = pk_ctrl["positive_passed"]
    pk_neg_ok = pk_ctrl["negative_passed"]

    controls_valid = bool(c5b_pos_ok and c5b_neg_ok and c22_pos_ok and c22_neg_ok and pk_pos_ok and pk_neg_ok)
    total_trials = int(
        t7_stats["mc_trials"]
        + c5b["n_null_cal"]
        + c5b["n_null_eval"]
        + c5b["n_pos_eval"]
        + c5b["n_pos_high_eval"]
        + c22["n_null_draws"] * c22["n_boundary_types"]
        + per_session_report["trials"]
    )
    elapsed = float(time.perf_counter() - t0)

    # Omit raw 86-element lists? Keep doublet_positions & gaps since they are small (86 ints) and useful.
    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if hits else "COMPLETED",
        "controls": {
            "valid": controls_valid,
            "positive_passed": bool(c5b_pos_ok and c22_pos_ok and pk_pos_ok),
            "negative_passed": bool(c5b_neg_ok and c22_neg_ok and pk_neg_ok),
            "details": {
                "c5b_null_fpr": float(c5b["null_fpr"]),
                "c5b_null_cal_fpr": float(c5b["null_cal_fpr"]),
                "c5b_session_power": float(c5b["session_power"]),
                "c5b_high_rate_power": float(c5b["high_rate_power"]),
                "c5b_threshold_log_bf": float(c5b["threshold_log_bf"]),
                "c22_positive_ok": bool(c22_pos_ok),
                "c22_negative_ok": bool(c22_neg_ok),
                "per_session_positive_ok": bool(pk_pos_ok),
                "per_session_negative_ok": bool(pk_neg_ok),
                "per_session_divinity_top": pk_ctrl["divinity_top"],
                "per_session_primes_top": pk_ctrl["primes_top"],
                "per_session_null_best_llr": pk_ctrl["null_best_llr"],
            },
        },
        "trials": total_trials,
        "best_score": float(per_session_report["best_score"]),
        "threshold": float(KEY_LLR_THRESHOLD),
        "hits": hits,
        "findings": {
            "t7_exact_stats": t7_stats,
            "c5b_changepoint_detector": c5b,
            "c22_boundary_alignment": c22,
            "per_session_key_tests": per_session_report,
        },
        "elapsed_sec": elapsed,
    }
    validate_report_schema(report)
    write_report(STAGE_ID, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run with reduced Monte Carlo / seed counts.")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{rep['stage']}] status={rep['status']} controls.valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']:.2f} elapsed={rep['elapsed_sec']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage CA Deep Audit — reproducible red-team follow-up on LP2 word-parity structure.

Read-only analysis over the pinned LP2 corpus (2,896 words, 12,956 runes):
  1. Exact 0..28 alphabet lock-in: all 812 affine parity maps f(r)=(a*r+b) mod 29
     plus all 29 single-rune parity flips on the combined 3-effect statistic S.
  2. Word-distance step function (dw_all) with 10,000-permutation look-elsewhere
     across 1,728 cells (36 contiguous windows x 4 parity pairs x 3 len filters x 4 pos pairs).
  3. Residual cnt_odd(w) mod 4 sharing (even-even pairs) after removing binomial
     truncation by conditioning on a[q]%2 == b[q]%2 and checking M0 (100 trials),
     plus excluding |dcodd| == 0 and testing dw=7..12 control.
  4. M4a minimal generator residuals (30 trials): directional w1[0]==w2[5] and
     k=5 even-even shift (w[i][0]-w[i-5][0]) mod 29 == +2 (with 10,000-perm
     look-elsewhere across 1,160 cells + 4,872 affine recurrence scan).
  5. Retracted / excluded leads: sum(r)%20==4 (10,000-perm even-only look-elsewhere),
     page 35 / scan 52 burst w[1940..1948] sensitivity & MC rarity (1,000 books),
     r=16 rune-presence variance, Hill/running-sum/off-diag bigram chi2, Caesar
     isomorphism, exact word duplicates (L>=4), and Q1..Q4 stationarity.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .common import PROJECT_ROOT, load_lp_context
from .stage_ca_word_parity import get_lp2_words

P0 = 1.0 / 29.0
PG35_LO, PG35_HI = 1940, 1948


def _z_unif(h: int | float, t: int | float, p0: float = P0) -> float:
    if t <= 0:
        return 0.0
    return float((h - t * p0) / math.sqrt(t * p0 * (1.0 - p0)))


def _z_2x2(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    if n <= 0 or (a + b) <= 0 or (c + d) <= 0:
        return 0.0
    p = (a + c) / n
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float((a / (a + b) - c / (c + d)) / math.sqrt(p * (1.0 - p) * (1.0 / (a + b) + 1.0 / (c + d))))


def _ioc_chi2(vals: np.ndarray, alpha: int = 29) -> tuple[float, float]:
    n = len(vals)
    if n < 2:
        return 0.0, 0.0
    cnt = np.bincount(vals, minlength=alpha)[:alpha]
    ioc = float((cnt * (cnt - 1)).sum()) / (n * (n - 1))
    exp = n / alpha
    chi2 = float(((cnt - exp) ** 2 / exp).sum())
    return ioc, chi2


def run_audit(
    n_perm_dw: int = 10000,
    n_perm_mod: int = 10000,
    n_perm_k5: int = 10000,
    n_m0_trials: int = 100,
    n_m4_trials: int = 30,
    n_burst_mc: int = 1000,
    seed: int = 20261220,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)

    ctx = load_lp_context()
    words = get_lp2_words(ctx)
    n_words = len(words)

    segs = np.array([w["segment"] for w in words], dtype=np.int32)
    lens = np.array([w["length"] for w in words], dtype=np.int32)
    rsum = np.array([w["rune_sum"] for w in words], dtype=np.int32)
    par = np.array([w["parity"] for w in words], dtype=np.int32)
    r0 = np.array([w["runes"][0] for w in words], dtype=np.int32)
    r1 = np.array([w["runes"][1] if w["length"] >= 2 else -1 for w in words], dtype=np.int32)
    rlst = np.array([w["runes"][-1] for w in words], dtype=np.int32)
    codd = np.array([sum(1 for r in w["runes"] if r & 1) for w in words], dtype=np.int32)
    c4 = codd % 4
    pos = np.array([w["start_pos"] for w in words], dtype=np.int32)
    flat = np.array([r for w in words for r in w["runes"]], dtype=np.int32)

    seg_ids = sorted(set(segs.tolist()))
    seg_slices = [(int(np.where(segs == s)[0][0]), int(np.where(segs == s)[0][-1]) + 1) for s in seg_ids]

    l6_idx = np.where(lens >= 6)[0]
    l6_hit = np.array(
        [sum(1 for q in range(len(words[i]["runes"]) - 5) if words[i]["runes"][q] == words[i]["runes"][q + 5]) for i in l6_idx],
        dtype=np.float64,
    )
    l6_tot = np.array([len(words[i]["runes"]) - 5 for i in l6_idx], dtype=np.float64)

    # Precomputed index lists for combined 3-effect statistic S
    ii_00, jj_00, hit_00 = [], [], []
    for dw in (2, 3, 4, 5):
        for i in range(dw, n_words):
            if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i - dw] >= 2:
                ii_00.append(i - dw)
                jj_00.append(i)
                hit_00.append(int(r0[i - dw] == r0[i]))
    ii_00_a, jj_00_a, hit_00_a = np.array(ii_00), np.array(jj_00), np.array(hit_00, dtype=np.float64)

    ii_11, jj_11, hit_11 = [], [], []
    for dw in (1, 2, 3, 4, 5):
        for i in range(dw, n_words):
            if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i] == lens[i - dw]:
                ii_11.append(i - dw)
                jj_11.append(i)
                hit_11.append(int(r0[i - dw] == r0[i]))
    ii_11_a, jj_11_a, hit_11_a = np.array(ii_11), np.array(jj_11), np.array(hit_11, dtype=np.float64)

    # 1. All 812 affine parity maps + 29 single-rune flips
    lut = np.empty((812, 29), dtype=np.int8)
    ab_list: list[tuple[int, int]] = []
    idx = 0
    for a in range(1, 29):
        for b in range(29):
            lut[idx] = ((a * np.arange(29) + b) % 29) & 1
            ab_list.append((a, b))
            idx += 1
    w_par = np.zeros((812, n_words), dtype=np.int8)
    for i, w in enumerate(words):
        rs = np.array(w["runes"], dtype=np.int32)
        w_par[:, i] = lut[:, rs].sum(axis=1) & 1

    p6_all = w_par[:, l6_idx]
    t0_a = ((1 - p6_all) * l6_tot).sum(axis=1)
    h0_a = ((1 - p6_all) * l6_hit).sum(axis=1)
    t1_a = (p6_all * l6_tot).sum(axis=1)
    h1_a = (p6_all * l6_hit).sum(axis=1)
    pp_a = (h0_a + h1_a) / (t0_a + t1_a)
    z_l5 = (h0_a / t0_a - h1_a / t1_a) / np.sqrt(pp_a * (1.0 - pp_a) * (1.0 / t0_a + 1.0 / t1_a))

    m00 = (w_par[:, ii_00_a] == 0) & (w_par[:, jj_00_a] == 0)
    t00 = m00.sum(axis=1)
    h00 = (m00 * hit_00_a).sum(axis=1)
    z_00 = (h00 - t00 * P0) / np.sqrt(t00 * P0 * (1.0 - P0))

    m11 = (w_par[:, ii_11_a] == 1) & (w_par[:, jj_11_a] == 1)
    t11 = m11.sum(axis=1)
    h11 = (m11 * hit_11_a).sum(axis=1)
    z_11 = (h11 - t11 * P0) / np.sqrt(t11 * P0 * (1.0 - P0))

    comb_s = z_l5**2 + z_00**2 + np.where(z_11 < 0, z_11**2, 0.0)
    id_idx = ab_list.index((1, 0))
    order_s = np.argsort(comb_s)[::-1]
    runner_up = next(int(k) for k in order_s if ab_list[int(k)] not in ((1, 0), (28, 28)))

    occ = np.zeros((29, n_words), dtype=np.int8)
    for i, w in enumerate(words):
        for r in w["runes"]:
            occ[r, i] ^= 1

    def score_par(pv: np.ndarray) -> float:
        p6 = pv[l6_idx]
        t_0 = float(((1 - p6) * l6_tot).sum())
        h_0 = float(((1 - p6) * l6_hit).sum())
        t_1 = float((p6 * l6_tot).sum())
        h_1 = float((p6 * l6_hit).sum())
        pp = (h_0 + h_1) / (t_0 + t_1)
        zl = (h_0 / t_0 - h_1 / t_1) / math.sqrt(pp * (1.0 - pp) * (1.0 / t_0 + 1.0 / t_1))
        m_0 = (pv[ii_00_a] == 0) & (pv[jj_00_a] == 0)
        t_00 = float(m_0.sum())
        h_00 = float((m_0 * hit_00_a).sum())
        z0 = (h_00 - t_00 * P0) / math.sqrt(t_00 * P0 * (1.0 - P0))
        m_1 = (pv[ii_11_a] == 1) & (pv[jj_11_a] == 1)
        t_11 = float(m_1.sum())
        h_11 = float((m_1 * hit_11_a).sum())
        z1 = (h_11 - t_11 * P0) / math.sqrt(t_11 * P0 * (1.0 - P0))
        return zl**2 + z0**2 + (z1**2 if z1 < 0 else 0.0)

    base_s = score_par(par)
    flip_s = np.array([score_par(par ^ occ[r]) for r in range(29)], dtype=np.float64)

    alphabet_lockin = {
        "n_affine_maps": 812,
        "identity_ab": [1, 0],
        "identity_S": float(comb_s[id_idx]),
        "identity_z_lag5": float(z_l5[id_idx]),
        "identity_z_00_dw2_5": float(z_00[id_idx]),
        "identity_z_11_eq_dw1_5": float(z_11[id_idx]),
        "rank_lag5": int(1 + (np.abs(z_l5) > abs(z_l5[id_idx])).sum()),
        "rank_00_dw2_5": int(1 + (np.abs(z_00) > abs(z_00[id_idx])).sum()),
        "rank_11_eq_dw1_5": int(1 + (np.abs(z_11) > abs(z_11[id_idx])).sum()),
        "rank_combined_S": int(1 + (comb_s > comb_s[id_idx]).sum()),
        "runner_up_ab": list(ab_list[runner_up]),
        "runner_up_S": float(comb_s[runner_up]),
        "cliff_ratio": float(comb_s[id_idx] / comb_s[runner_up]),
        "single_rune_flip_base_S": float(base_s),
        "single_rune_flip_decrease_count": int((flip_s < base_s).sum()),
        "single_rune_flip_min_S": float(flip_s.min()),
        "single_rune_flip_min_rune": int(np.argmin(flip_s)),
        "single_rune_flip_median_S": float(np.median(flip_s)),
        "single_rune_flip_max_S": float(flip_s.max()),
        "single_rune_flip_max_rune": int(np.argmax(flip_s)),
        "single_rune_flip_S": [round(float(x), 4) for x in flip_s],
    }

    # 2. 1,728-cell dw x parity x len x pos look-elsewhere (10,000 segment-parity perms)
    pos_fns = [("0-0", r0, r0), ("1-1", r1, r1), ("L-L", rlst, rlst), ("0-L", r0, rlst)]
    windows = [(d, d) for d in range(1, 9)] + [(a, b) for a in range(1, 9) for b in range(a + 1, 9)]
    W = np.zeros((len(windows), 8), dtype=np.float64)
    for wi, (a, b) in enumerate(windows):
        W[wi, a - 1 : b] = 1.0

    ii_l, jj_l, eq_l, hp_l, dw_l = [], [], [], [], []
    for dw in range(1, 9):
        ia = np.arange(0, n_words - dw, dtype=np.int32)
        ja = ia + dw
        mk = (segs[ia] == segs[ja]) & (lens[ia] >= 2) & (lens[ja] >= 2)
        ii_m, jj_m = ia[mk], ja[mk]
        ii_l.append(ii_m)
        jj_l.append(jj_m)
        eq_l.append((lens[ii_m] == lens[jj_m]).astype(np.int8))
        hp_l.append(np.stack([(a[ii_m] == b[jj_m]).astype(np.int8) for _, a, b in pos_fns], axis=0))
        dw_l.append(np.full(len(ii_m), dw, dtype=np.int8))
    all_ii = np.concatenate(ii_l)
    all_jj = np.concatenate(jj_l)
    all_eq = np.concatenate(eq_l)
    all_hp = np.concatenate(hp_l, axis=1)
    all_dw = np.concatenate(dw_l)
    base_cat = (all_dw.astype(np.int32) - 1) * 8 + all_eq.astype(np.int32) * 4

    hp_idx = [np.where(all_hp[pi] == 1)[0] for pi in range(4)]
    hp_cat_base = [base_cat[ix] for ix in hp_idx]
    hp_ii = [all_ii[ix] for ix in hp_idx]
    hp_jj = [all_jj[ix] for ix in hp_idx]
    inv_sd = 1.0 / math.sqrt(P0 * (1.0 - P0))

    def eval_1728(pv: np.ndarray) -> tuple[float, float, float]:
        pc = pv[all_ii] * 2 + pv[all_jj]
        cat = base_cat + pc
        tot = np.bincount(cat, minlength=64).reshape(8, 2, 4).astype(np.float64)
        tot_lm = np.stack([tot.sum(axis=1), tot[:, 0, :], tot[:, 1, :]], axis=0)
        tot_w = np.einsum("wd,ldp->wlp", W, tot_lm)
        valid = tot_w >= 50
        den = np.sqrt(np.where(valid, tot_w, 1.0)) / inv_sd
        exp_w = tot_w * P0
        mx_all = -1e9
        mn_all = 1e9
        mx_00 = -1e9
        for pi in range(4):
            ppc = pv[hp_ii[pi]] * 2 + pv[hp_jj[pi]]
            h = np.bincount(hp_cat_base[pi] + ppc, minlength=64).reshape(8, 2, 4)
            h_lm = np.stack([h.sum(axis=1), h[:, 0, :], h[:, 1, :]], axis=0)
            h_w = np.einsum("wd,ldp->wlp", W, h_lm)
            z = np.where(valid, (h_w - exp_w) / den, 0.0)
            mx = float(z.max())
            mn = float(z.min())
            if pi == 0:
                mx_00 = mx
            if mx > mx_all:
                mx_all = mx
            if mn < mn_all:
                mn_all = mn
        return mx_all, mn_all, mx_00

    obs_pos_z, obs_neg_z, _ = eval_1728(par)
    ge_pos_all = ge_neg_all = ge_pos_00 = 0
    pv = par.copy()
    for _ in range(n_perm_dw):
        for lo, hi in seg_slices:
            rng.shuffle(pv[lo:hi])
        mx_a, mn_a, mx_0 = eval_1728(pv)
        if mx_a >= obs_pos_z:
            ge_pos_all += 1
        if mn_a <= obs_neg_z:
            ge_neg_all += 1
        if mx_0 >= obs_pos_z:
            ge_pos_00 += 1

    # 2x2 separation dw vs rd for 0->0 (L>=2)
    sep_2x2: dict[str, dict[str, Any]] = {}
    for lbl, cond in [
        ("dw2_5_rd_le24", lambda dw, rd: 2 <= dw <= 5 and rd <= 24),
        ("dw2_5_rd_gt24", lambda dw, rd: 2 <= dw <= 5 and rd > 24),
        ("dw1_rd_le24", lambda dw, rd: dw == 1 and rd <= 24),
        ("dw_ge6_rd_le24", lambda dw, rd: dw >= 6 and rd <= 24),
        ("dw_ge6_rd_25_40", lambda dw, rd: dw >= 6 and 25 <= rd <= 40),
    ]:
        h = t = 0
        for i in range(n_words):
            if lens[i] < 2 or par[i] != 0:
                continue
            for j in range(i + 1, min(i + 15, n_words)):
                if segs[j] != segs[i] or lens[j] < 2 or par[j] != 0:
                    continue
                if cond(j - i, int(pos[j] - pos[i])):
                    t += 1
                    h += int(r0[i] == r0[j])
        sep_2x2[lbl] = {"hits": h, "trials": t, "rate": h / t if t else 0.0, "z": _z_unif(h, t)}

    # Segment replication of 0->0 dw=2..5
    seg_00: dict[str, dict[str, Any]] = {}
    seg_pos_cnt = 0
    for s in seg_ids:
        h = t = 0
        for dw in (2, 3, 4, 5):
            for i in range(dw, n_words):
                if segs[i] == s and segs[i - dw] == s and lens[i] >= 2 and lens[i - dw] >= 2 and par[i] == 0 and par[i - dw] == 0:
                    t += 1
                    h += int(r0[i] == r0[i - dw])
        if t:
            rt = h / t
            if rt > P0:
                seg_pos_cnt += 1
            seg_00[str(s)] = {"hits": h, "trials": t, "rate": rt, "z": _z_unif(h, t)}

    # 1->1 eq_len by dw=1..8
    odd_eq_by_dw: dict[str, dict[str, Any]] = {}
    for dw in range(1, 9):
        h = t = 0
        for i in range(dw, n_words):
            if segs[i] == segs[i - dw] and par[i] == 1 and par[i - dw] == 1 and lens[i] >= 2 and lens[i] == lens[i - dw]:
                t += 1
                h += int(r0[i] == r0[i - dw])
        odd_eq_by_dw[str(dw)] = {"hits": h, "trials": t, "rate": h / t if t else 0.0}

    # Drop w[0]/w[-1] all-or-nothing check on lag=5
    partial_lag5: dict[str, dict[str, Any]] = {}
    for nm, fn in [
        ("full_sum", lambda r: sum(r) & 1),
        ("drop_last", lambda r: sum(r[:-1]) & 1),
        ("drop_first", lambda r: sum(r[1:]) & 1),
        ("first_5", lambda r: sum(r[:5]) & 1),
        ("last_5", lambda r: sum(r[-5:]) & 1),
    ]:
        g0h = g0t = g1h = g1t = 0
        for i in l6_idx:
            rw = words[i]["runes"]
            g = fn(rw)
            hh = int(l6_hit[np.searchsorted(l6_idx, i)])
            tt = len(rw) - 5
            if g == 0:
                g0h += hh
                g0t += tt
            else:
                g1h += hh
                g1t += tt
        partial_lag5[nm] = {"g0": [g0h, g0t], "g1": [g1h, g1t], "z_diff": _z_2x2(g0h, g0t - g0h, g1h, g1t - g1h)}

    dw_findings = {
        "n_cells": 1728,
        "n_perms": n_perm_dw,
        "obs_max_pos_z": float(obs_pos_z),
        "obs_min_neg_z": float(obs_neg_z),
        "perm_ge_pos_all": int(ge_pos_all),
        "perm_p_pos_all": float((ge_pos_all + 1) / (n_perm_dw + 1)),
        "perm_ge_pos_00_432cells": int(ge_pos_00),
        "perm_p_pos_00_432cells": float((ge_pos_00 + 1) / (n_perm_dw + 1)),
        "perm_le_neg_all": int(ge_neg_all),
        "perm_p_neg_all": float((ge_neg_all + 1) / (n_perm_dw + 1)),
        "even_even_dw2_5_all": {"hits": int(h00[id_idx]), "trials": int(t00[id_idx]), "rate": float(h00[id_idx] / t00[id_idx]), "z": float(z_00[id_idx])},
        "odd_odd_eq_dw1_5": {"hits": int(h11[id_idx]), "trials": int(t11[id_idx]), "rate": float(h11[id_idx] / t11[id_idx]), "z": float(z_11[id_idx])},
        "dw_vs_rd_2x2": sep_2x2,
        "segments_00_dw2_5": seg_00,
        "segments_00_above_uniform": f"{seg_pos_cnt}/{len(seg_00)}",
        "odd_eq_by_dw": odd_eq_by_dw,
        "partial_sum_lag5": partial_lag5,
    }

    # 3. Residual cnt_odd(w) mod 4 (zero-truncation test: a[q]%2 == b[q]%2, excl pg35)
    def codd_stats(min_l: int, excl_pg35: bool = True, dws: tuple[int, ...] = (1, 2, 3, 4, 5, 6), excl_d0: bool = False) -> dict[str, Any]:
        hs = ts = hd = td = 0
        for dw in dws:
            for i in range(dw, n_words):
                if excl_pg35 and (PG35_LO <= i <= PG35_HI or PG35_LO <= i - dw <= PG35_HI):
                    continue
                if segs[i] != segs[i - dw] or par[i] != 0 or par[i - dw] != 0 or lens[i] < min_l or lens[i - dw] < min_l:
                    continue
                d = abs(int(codd[i]) - int(codd[i - dw]))
                if excl_d0 and d == 0:
                    continue
                a, b = words[i - dw]["runes"], words[i]["runes"]
                same = (d % 4) == 0
                for q in range(min(len(a), len(b))):
                    if (a[q] & 1) != (b[q] & 1):
                        continue
                    if same:
                        ts += 1
                        hs += int(a[q] == b[q])
                    else:
                        td += 1
                        hd += int(a[q] == b[q])
        return {
            "same_c4": [hs, ts],
            "same_rate": hs / ts if ts else 0.0,
            "diff_c4": [hd, td],
            "diff_rate": hd / td if td else 0.0,
            "z_diff": _z_2x2(hs, ts - hs, hd, td - hd),
        }

    # M0 zero-truncation check (minL>=4, a%2==b%2)
    z_m0 = []
    for _ in range(n_m0_trials):
        sw = [rng.integers(0, 29, size=int(L)) for L in lens]
        sp = np.array([int(w.sum()) & 1 for w in sw])
        sc4 = np.array([int((w & 1).sum()) % 4 for w in sw])
        hs = ts = hd = td = 0
        for dw in (1, 2, 3, 4, 5, 6):
            for i in range(dw, n_words):
                if segs[i] != segs[i - dw] or sp[i] != 0 or sp[i - dw] != 0 or lens[i] < 4 or lens[i - dw] < 4:
                    continue
                a, b = sw[i - dw], sw[i]
                same = sc4[i] == sc4[i - dw]
                for q in range(min(len(a), len(b))):
                    if (a[q] & 1) != (b[q] & 1):
                        continue
                    if same:
                        ts += 1
                        hs += int(a[q] == b[q])
                    else:
                        td += 1
                        hd += int(a[q] == b[q])
        z_m0.append(_z_2x2(hs, ts - hs, hd, td - hd))
    z_m0_a = np.array(z_m0)

    by_dcodd: dict[str, dict[str, Any]] = {}
    for dv in (0, 2, 4, 6, 8):
        h = t = 0
        for dw in (1, 2, 3, 4, 5, 6):
            for i in range(dw, n_words):
                if PG35_LO <= i <= PG35_HI or PG35_LO <= i - dw <= PG35_HI:
                    continue
                if segs[i] != segs[i - dw] or par[i] != 0 or par[i - dw] != 0 or lens[i] < 2 or lens[i - dw] < 2:
                    continue
                if abs(int(codd[i]) - int(codd[i - dw])) != dv:
                    continue
                a, b = words[i - dw]["runes"], words[i]["runes"]
                for q in range(min(len(a), len(b))):
                    if (a[q] & 1) != (b[q] & 1):
                        continue
                    t += 1
                    h += int(a[q] == b[q])
        by_dcodd[str(dv)] = {"hits": h, "trials": t, "rate": h / t if t else 0.0}

    codd_findings = {
        "m0_minL4_parity_cond_trials": n_m0_trials,
        "m0_mean_zd": float(z_m0_a.mean()),
        "m0_std_zd": float(z_m0_a.std()),
        "m0_max_zd": float(z_m0_a.max()),
        "lp2_minL2_excl_pg35": codd_stats(2, True),
        "lp2_minL4_excl_pg35": codd_stats(4, True),
        "lp2_minL5_excl_pg35": codd_stats(5, True),
        "lp2_excl_d0_dw1_6": codd_stats(2, True, (1, 2, 3, 4, 5, 6), excl_d0=True),
        "lp2_excl_d0_dw7_12_ctrl": codd_stats(2, True, (7, 8, 9, 10, 11, 12), excl_d0=True),
        "by_abs_dcodd_L2_excl_pg35": by_dcodd,
    }

    # 4. k=5 0->0 d=+2 (10,000-perm across 1,160 cells + 4,872 affine scan) + w1[0]==w2[5] + M4a residuals
    pairs_kd = []
    for k in range(1, 11):
        ia = np.arange(k, n_words)
        ja = ia - k
        mk = (segs[ia] == segs[ja]) & (lens[ia] >= 2) & (lens[ja] >= 2)
        ia, ja = ia[mk], ja[mk]
        pairs_kd.append((ia, ja, (r0[ia] - r0[ja]) % 29))
    kd_ii = np.concatenate([q[0] for q in pairs_kd])
    kd_jj = np.concatenate([q[1] for q in pairs_kd])
    kd_base = np.concatenate([np.full(len(pairs_kd[k][0]), k * 4 * 29, dtype=np.int32) + pairs_kd[k][2] for k in range(10)])
    kd_tb = np.concatenate([np.full(len(pairs_kd[k][0]), k * 4, dtype=np.int32) for k in range(10)])

    def max_z_kd(pv_in: np.ndarray) -> tuple[float, int, float, float]:
        pc = pv_in[kd_jj] * 2 + pv_in[kd_ii]
        h = np.bincount(kd_base + pc * 29, minlength=1160).astype(np.float64)
        tot = np.bincount(kd_tb + pc, minlength=40).astype(np.float64)
        te = np.repeat(tot, 29)
        z = (h - te * P0) / np.sqrt(te * P0 * (1.0 - P0))
        am = int(np.argmax(z))
        return float(z[am]), am, float(h[am]), float(te[am])

    obs_kd_z, obs_kd_idx, obs_kd_h, obs_kd_t = max_z_kd(par)
    ge_kd = 0
    pv = par.copy()
    for _ in range(n_perm_k5):
        for lo, hi in seg_slices:
            rng.shuffle(pv[lo:hi])
        pc = pv[kd_jj] * 2 + pv[kd_ii]
        h = np.bincount(kd_base + pc * 29, minlength=1160).astype(np.float64)
        tot = np.bincount(kd_tb + pc, minlength=40).astype(np.float64)
        te = np.repeat(tot, 29)
        z = (h - te * P0) / np.sqrt(te * P0 * (1.0 - P0))
        if float(z.max()) >= obs_kd_z:
            ge_kd += 1

    # k=5 0->0 d=+2 by |dcodd| (all & a0%2==b0%2)
    k5_by_dcodd: dict[str, Any] = {}
    for dv in (0, 2, 4, 6):
        h_a = t_a = h_p = t_p = 0
        for i in range(5, n_words):
            if segs[i] != segs[i - 5] or par[i] != 0 or par[i - 5] != 0 or lens[i] < 2 or lens[i - 5] < 2:
                continue
            if abs(int(codd[i]) - int(codd[i - 5])) != dv:
                continue
            hit = int((r0[i] - r0[i - 5]) % 29 == 2)
            t_a += 1
            h_a += hit
            if (r0[i] & 1) == (r0[i - 5] & 1):
                t_p += 1
                h_p += hit
        k5_by_dcodd[str(dv)] = {"all": [h_a, t_a], "parity_cond": [h_p, t_p]}

    # Directional w1[0]==w2[5] vs w1[5]==w2[0]
    w05_h = w05_t = w05_ind_h = w05_ind_t = w50_h = w50_t = 0
    for dw in (2, 3, 4, 5):
        for i in range(dw, n_words):
            if segs[i] != segs[i - dw] or par[i] != 0 or par[i - dw] != 0:
                continue
            a, b = words[i - dw]["runes"], words[i]["runes"]
            if len(a) >= 2 and len(b) >= 6:
                w05_t += 1
                w05_h += int(a[0] == b[5])
                if b[0] != b[5] and b[0] != a[0]:
                    w05_ind_t += 1
                    w05_ind_h += int(a[0] == b[5])
            if len(a) >= 6 and len(b) >= 2:
                w50_t += 1
                w50_h += int(a[5] == b[0])

    # M4a minimal simulator (30 runs)
    sim_rows = []
    for _ in range(n_m4_trials):
        sim_w: list[list[int]] = []
        sim_p: list[int] = []
        prev_r = -1
        prev_s = -1
        for i in range(n_words):
            L = int(lens[i])
            s = int(segs[i])
            if s != prev_s:
                prev_r = -1
                prev_s = s
            mode = int(rng.integers(0, 2))
            for _att in range(64):
                w = [0] * L
                copied_0 = False
                src_w: list[int] = []
                if mode == 0 and L >= 2 and rng.random() < 0.072:
                    cands = [j for j in range(max(0, i - 5), max(0, i - 1)) if segs[j] == s and lens[j] >= 2 and sim_p[j] == 0]
                    if cands:
                        src = cands[int(rng.integers(0, len(cands)))]
                        src_w = sim_w[src]
                        w[0] = src_w[0]
                        copied_0 = True
                forbid0 = set()
                if mode == 1 and L >= 2:
                    for j in range(max(0, i - 5), i):
                        if segs[j] == s and lens[j] == L and sim_p[j] == 1 and rng.random() < 0.90:
                            forbid0.add(sim_w[j][0])
                pr = prev_r
                for q in range(L):
                    if q == 0 and copied_0 and (w[0] != pr or rng.random() < 0.19):
                        r = w[0]
                    elif q == 1 and copied_0 and len(src_w) >= 2 and rng.random() < 0.03 and src_w[1] != pr:
                        r = src_w[1]
                    elif mode == 0 and q >= 5 and ((q > 5 and w[q - 1] == w[q - 6] and rng.random() < 0.10) or rng.random() < 0.0365):
                        r = w[q - 5]
                        if r == pr and rng.random() < 0.81:
                            r = int(rng.integers(0, 29))
                    else:
                        while True:
                            r = int(rng.integers(0, 29))
                            if q == 0 and r in forbid0:
                                continue
                            if r == pr and rng.random() < 0.81:
                                continue
                            break
                    w[q] = r
                    pr = r
                if (sum(w) & 1) == mode:
                    break
            sim_w.append(w)
            sim_p.append(sum(w) & 1)
            prev_r = w[-1]
        w05h = w05t = k52h = k52t = 0
        for dw in (2, 3, 4, 5):
            for i in range(dw, n_words):
                if segs[i] != segs[i - dw] or sim_p[i] != 0 or sim_p[i - dw] != 0:
                    continue
                a, b = sim_w[i - dw], sim_w[i]
                if len(a) >= 2 and len(b) >= 6:
                    w05t += 1
                    w05h += int(a[0] == b[5])
                if dw == 5 and len(a) >= 2 and len(b) >= 2:
                    k52t += 1
                    k52h += int((b[0] - a[0]) % 29 == 2)
        sim_rows.append((w05h / w05t, k52h / k52t))
    sim_arr = np.array(sim_rows)

    residuals = {
        "k5_00_d2": {
            "n_cells": 1160,
            "n_perms": n_perm_k5,
            "obs_max_z": obs_kd_z,
            "obs_k": int(obs_kd_idx // (4 * 29) + 1),
            "obs_par": ["00", "01", "10", "11"][(obs_kd_idx // 29) % 4],
            "obs_d": int(obs_kd_idx % 29),
            "hits": int(obs_kd_h),
            "trials": int(obs_kd_t),
            "rate": float(obs_kd_h / obs_kd_t),
            "perm_ge": int(ge_kd),
            "perm_p": float((ge_kd + 1) / (n_perm_k5 + 1)),
            "by_abs_dcodd": k5_by_dcodd,
            "m4a_sim_mean": float(sim_arr[:, 1].mean()),
            "m4a_sim_std": float(sim_arr[:, 1].std()),
            "m4a_z": float((obs_kd_h / obs_kd_t - sim_arr[:, 1].mean()) / sim_arr[:, 1].std()),
        },
        "directional_w10_w25": {
            "w1_0_eq_w2_5": {"hits": w05_h, "trials": w05_t, "rate": w05_h / w05_t, "z": _z_unif(w05_h, w05_t)},
            "w1_0_eq_w2_5_independent": {"hits": w05_ind_h, "trials": w05_ind_t, "rate": w05_ind_h / w05_ind_t, "z": _z_unif(w05_ind_h, w05_ind_t)},
            "reverse_w1_5_eq_w2_0": {"hits": w50_h, "trials": w50_t, "rate": w50_h / w50_t, "z": _z_unif(w50_h, w50_t)},
            "m4a_sim_mean": float(sim_arr[:, 0].mean()),
            "m4a_sim_std": float(sim_arr[:, 0].std()),
            "m4a_z": float((w05_h / w05_t - sim_arr[:, 0].mean()) / sim_arr[:, 0].std()),
        },
    }

    # 5. Retracted / excluded leads & pg=35 sensitivity
    # sum(r)%20==4 look-elsewhere across even-only 119 cells (m=4..30 even)
    ev_m = par[l6_idx] == 0
    ev_sums = rsum[l6_idx][ev_m]
    ev_hits = l6_hit[ev_m]
    ev_tots = l6_tot[ev_m]
    ev_lens = lens[l6_idx][ev_m]
    ev_base = float(ev_hits.sum() / ev_tots.sum())
    mods_ev = list(range(4, 31, 2))
    ev_sizes = [m // 2 for m in mods_ev]
    offsets_ev = np.cumsum([0] + ev_sizes[:-1])
    flat_ev = np.stack([(ev_sums % m) // 2 for m in mods_ev], axis=0) + offsets_ev[:, None]
    n_ev_bins = sum(ev_sizes)
    M_ev = np.zeros((n_ev_bins, len(ev_hits)), dtype=np.float64)
    for mi in range(len(mods_ev)):
        M_ev[flat_ev[mi], np.arange(len(ev_hits))] = 1.0
    tots_ev = M_ev @ ev_tots
    valid_ev = tots_ev >= 30
    exp_ev = tots_ev * ev_base
    den_ev = np.sqrt(np.where(valid_ev, tots_ev * ev_base * (1.0 - ev_base), 1.0))
    z_ev_obs = np.where(valid_ev, (M_ev @ ev_hits - exp_ev) / den_ev, -1e9)
    obs_mod_ev_z = float(z_ev_obs.max())
    ev_buckets = [np.where(ev_lens == L)[0] for L in sorted(set(ev_lens.tolist()))]
    ge_ev_m = 0
    batch = min(1000, n_perm_mod)
    for b0 in range(0, n_perm_mod, batch):
        bs = min(batch, n_perm_mod - b0)
        He = np.empty((len(ev_hits), bs), dtype=np.float64)
        for j in range(bs):
            for bk in ev_buckets:
                vals = ev_hits[bk].copy()
                rng.shuffle(vals)
                He[bk, j] = vals
        Ze = (M_ev @ He - exp_ev[:, None]) / den_ev[:, None]
        Ze[~valid_ev, :] = -1e9
        ge_ev_m += int((Ze.max(axis=0) >= obs_mod_ev_z).sum())

    # pg=35 sensitivity (w[1940..1948]) + 1,000-book MC
    def excl_stats(lo: int, hi: int) -> dict[str, Any]:
        h0 = t0_ = bgh = bgt = 0
        for dw in (2, 3, 4, 5):
            for i in range(dw, n_words):
                if (lo <= i <= hi) or (lo <= i - dw <= hi):
                    continue
                if segs[i] != segs[i - dw] or par[i] != 0 or par[i - dw] != 0:
                    continue
                a, b = words[i - dw]["runes"], words[i]["runes"]
                if len(a) >= 2 and len(b) >= 2:
                    t0_ += 1
                    h0 += int(a[0] == b[0])
                for q in range(min(len(a), len(b)) - 1):
                    if a[q] == b[q]:
                        bgt += 1
                        bgh += int(a[q + 1] == b[q + 1])
        return {
            "00_dw2_5": [h0, t0_],
            "00_rate": h0 / t0_,
            "00_z": _z_unif(h0, t0_),
            "bg_cont": [bgh, bgt],
            "bg_rate": bgh / bgt,
            "bg_z": _z_unif(bgh, bgt),
        }

    ge4_p2 = 0
    for _ in range(n_burst_mc):
        r0s = rng.integers(0, 29, size=n_words)
        r1s = rng.integers(0, 29, size=n_words)
        codes = np.where(lens >= 2, r0s * 29 + r1s, -1)
        best = 0
        for st in range(0, n_words - 10, 5):
            sl = codes[st : st + 10]
            sl = sl[sl >= 0]
            if len(sl) < 2:
                continue
            _, cnts = np.unique(sl, return_counts=True)
            prs = int((cnts * (cnts - 1) // 2).sum())
            if prs > best:
                best = prs
        if best >= 4:
            ge4_p2 += 1

    # Q1..Q4 stationarity
    q_size = n_words // 4
    quarters: dict[str, Any] = {}
    for qi in range(4):
        lo = qi * q_size
        hi = (qi + 1) * q_size if qi < 3 else n_words
        l5eh = sum(sum(1 for q in range(lens[i] - 5) if words[i]["runes"][q] == words[i]["runes"][q + 5]) for i in range(lo, hi) if lens[i] >= 6 and par[i] == 0)
        l5et = sum(int(lens[i] - 5) for i in range(lo, hi) if lens[i] >= 6 and par[i] == 0)
        l5oh = sum(sum(1 for q in range(lens[i] - 5) if words[i]["runes"][q] == words[i]["runes"][q + 5]) for i in range(lo, hi) if lens[i] >= 6 and par[i] == 1)
        l5ot = sum(int(lens[i] - 5) for i in range(lo, hi) if lens[i] >= 6 and par[i] == 1)
        a0h = sum(int(r0[i] == r0[i - dw]) for dw in (2, 3, 4, 5) for i in range(max(lo, dw), hi) if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i - dw] >= 2 and par[i] == 0 and par[i - dw] == 0)
        a0t = sum(1 for dw in (2, 3, 4, 5) for i in range(max(lo, dw), hi) if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i - dw] >= 2 and par[i] == 0 and par[i - dw] == 0)
        e1h = sum(int(r0[i] == r0[i - dw]) for dw in (1, 2, 3, 4, 5) for i in range(max(lo, dw), hi) if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i] == lens[i - dw] and par[i] == 1 and par[i - dw] == 1)
        e1t = sum(1 for dw in (1, 2, 3, 4, 5) for i in range(max(lo, dw), hi) if segs[i] == segs[i - dw] and lens[i] >= 2 and lens[i] == lens[i - dw] and par[i] == 1 and par[i - dw] == 1)
        d2h = sum(int((r0[i] - r0[i - 5]) % 29 == 2) for i in range(max(lo, 5), hi) if segs[i] == segs[i - 5] and lens[i] >= 2 and lens[i - 5] >= 2 and par[i] == 0 and par[i - 5] == 0)
        d2t = sum(1 for i in range(max(lo, 5), hi) if segs[i] == segs[i - 5] and lens[i] >= 2 and lens[i - 5] >= 2 and par[i] == 0 and par[i - 5] == 0)
        quarters[f"Q{qi + 1}"] = {
            "range": [lo, hi],
            "lag5_even": [l5eh, l5et],
            "lag5_odd": [l5oh, l5ot],
            "00_dw2_5": [a0h, a0t],
            "11_eq_dw1_5": [e1h, e1t],
            "k5_d2": [d2h, d2t],
        }

    # Global flat running sum, word sum, off-diag bigram chi2, dup L>=4
    run_ioc, run_c2 = _ioc_chi2(np.cumsum(flat) % 29)
    ws_ioc, ws_c2 = _ioc_chi2(rsum % 29)
    bg_mat = np.zeros((29, 29), dtype=np.float64)
    for i in range(len(flat) - 1):
        bg_mat[flat[i], flat[i + 1]] += 1
    off_tot = float(bg_mat.sum() - np.diag(bg_mat).sum())
    exp_off = off_tot / (29 * 28)
    c2_off = float(sum((bg_mat[a, b] - exp_off) ** 2 / exp_off for a in range(29) for b in range(29) if a != b))
    c4_dup = Counter(tuple(words[i]["runes"]) for i in range(n_words) if lens[i] >= 4)
    n_dup_l4 = sum(1 for v in c4_dup.values() if v > 1)

    # r-presence homogeneity for lag=5 even
    obs_h_r, obs_t_r = [], []
    for r in range(29):
        hh = tt = 0
        for i in l6_idx:
            if par[i] == 0 and r in words[i]["runes"]:
                rw = words[i]["runes"]
                for q in range(len(rw) - 5):
                    tt += 1
                    hh += int(rw[q] == rw[q + 5])
        obs_h_r.append(hh)
        obs_t_r.append(tt)
    p_bar = sum(obs_h_r) / sum(obs_t_r)
    chi2_rune_lag5 = float(sum((hh - tt * p_bar) ** 2 / (tt * p_bar * (1.0 - p_bar)) for hh, tt in zip(obs_h_r, obs_t_r)))

    retracted_and_controls = {
        "sum_mod20_eq4_even_only": {
            "n_cells": int(n_ev_bins),
            "n_perms": n_perm_mod,
            "obs_max_z": obs_mod_ev_z,
            "perm_ge": int(ge_ev_m),
            "perm_p": float((ge_ev_m + 1) / (n_perm_mod + 1)),
            "verdict": "RETRACTED_LOOK_ELSEWHERE_NOISE",
        },
        "pg35_scan52_burst_w1940_1948": {
            "scan": 52,
            "book_page": 35,
            "clause": 238,
            "visually_verified_on_scan52": True,
            "mc_1000_ge4_prefix2_in_10words": int(ge4_p2),
            "mc_trials": n_burst_mc,
            "with_burst": excl_stats(-1, -1),
            "excl_burst": excl_stats(PG35_LO, PG35_HI),
            "bg_00_verdict": "DRIVEN_BY_PG35_BURST",
        },
        "rune_presence_lag5_even_chi2_df28": chi2_rune_lag5,
        "flat_running_sum_mod29": {"ioc": run_ioc, "chi2": run_c2},
        "word_sum_mod29": {"ioc": ws_ioc, "chi2": ws_c2},
        "global_bigram_offdiag_chi2_df811": c2_off,
        "exact_duplicate_words_L_ge4": n_dup_l4,
        "stationarity_Q1_Q4": quarters,
    }

    return {
        "stage": "stage_ca_deep_audit",
        "status": "COMPLETED",
        "verdict": "STRUCTURAL_SYSTEM_REFINED_NO_DECRYPT_HIT",
        "seed": seed,
        "word_count": n_words,
        "rune_count": int(len(flat)),
        "alphabet_lockin": alphabet_lockin,
        "dw_step_function": dw_findings,
        "codd_mod4_residual": codd_findings,
        "m4a_residuals": residuals,
        "retracted_and_controls": retracted_and_controls,
        "elapsed_sec": round(time.monotonic() - t0, 3),
    }


def main() -> None:
    out_path = PROJECT_ROOT / "results" / "stage_ca_deep_audit.json"
    report = run_audit()
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {report['elapsed_sec']:.2f}s | verdict={report['verdict']}")


if __name__ == "__main__":
    main()

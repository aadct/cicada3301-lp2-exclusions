#!/usr/bin/env python3
"""Portable reproduction of col 0 (A_line_init) glyph-width inspection paradox vs crypto reset."""
import argparse
import json
import math
import pathlib
import re
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _lp2_glyph_widths import (
    chi2_sf, expected_col0_width, extract_clean_lp2_lines, fit_advance_widths,
    fit_text_only_widths, greedy_wrap_indices, measure_boundary_width, simulate_doublet_stream,
)
from _lp2_layout_loader import ALPH, PAGES_DIR, RMAP, RUNES, load_lp2_layout

_DIGRAPH_MAP = {
    "TH": 2, "EO": 12, "NG": 21, "OE": 22, "AE": 25, "IA": 27, "IO": 27, "EA": 28,
}
_CHAR_MAP = {
    "F": 0, "U": 1, "V": 1, "O": 3, "R": 4, "C": 5, "K": 5, "Q": 5, "G": 6,
    "W": 7, "H": 8, "N": 9, "I": 10, "J": 11, "P": 13, "X": 14, "S": 15,
    "Z": 15, "T": 16, "B": 17, "E": 18, "M": 19, "L": 20, "D": 23, "A": 24,
    "Y": 26,
}

def english_to_runes(text: str) -> np.ndarray:
    up = re.sub(r"[^A-Z]+", "", text.upper())
    out: List[int] = []
    i = 0
    n = len(up)
    while i < n:
        if i + 2 < n and up[i:i + 3] == "ING":
            out.append(21); i += 3; continue
        if i + 1 < n and up[i:i + 2] in _DIGRAPH_MAP:
            out.append(_DIGRAPH_MAP[up[i:i + 2]]); i += 2; continue
        r = _CHAR_MAP.get(up[i])
        if r is not None:
            out.append(r)
        i += 1
    return np.array(out, dtype=np.uint8)


def binom_2sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value."""
    log_p = math.log(max(p, 1e-300))
    log_q = math.log(max(1.0 - p, 1e-300))
    lg_n = math.lgamma(n + 1)
    def pmf(x: int) -> float:
        return math.exp(lg_n - math.lgamma(x + 1) - math.lgamma(n - x + 1) + x * log_p + (n - x) * log_q)
    pk = pmf(k)
    return float(min(1.0, sum(pmf(x) for x in range(n + 1) if pmf(x) <= pk * (1.0 + 1e-12))))


def load_lp1_end() -> Tuple[np.ndarray, np.ndarray]:
    """Load col 0 and all runes for LP1 (01..16) + pages 73..74."""
    c0s, rs_all = [], []
    for sp in list(range(1, 17)) + [73, 74]:
        txt = (PAGES_DIR / f"page_{sp:02d}" / "runes.txt").read_text(encoding="utf-8")
        for ln in txt.splitlines():
            rl = [RMAP[c] for c in ln if c in RMAP]
            if rl:
                c0s.append(rl[0])
                rs_all.extend(rl)
    return np.array(c0s, dtype=np.int16), np.array(rs_all, dtype=np.int16)


def load_gp_unigrams() -> np.ndarray:
    """Authentic solved LP1 plaintext rune unigram distribution (smoothed)."""
    counts = np.full(ALPH, 0.5, dtype=np.float64)
    for sp in range(1, 17):
        readme = (PAGES_DIR / f"page_{sp:02d}" / "README.md").read_text(encoding="utf-8")
        if "SOLVED" not in readme:
            continue
        m = re.search(r"## Plaintext.*?\n\n(.+?)\n\n", readme, re.S)
        if not m:
            continue
        arr = english_to_runes(m.group(1))
        for r in arr:
            if 0 <= int(r) < ALPH:
                counts[int(r)] += 1.0
    return counts / np.sum(counts)


def chi2_gof(counts: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sum((counts - expected) ** 2 / np.maximum(expected, 1e-12)))


def g_stat(counts: np.ndarray, expected: np.ndarray) -> float:
    nz = counts > 0
    return float(2.0 * np.sum(counts[nz] * np.log(counts[nz] / np.maximum(expected[nz], 1e-12))))


def affine_gp_scan(
    cnt: np.ndarray, p_null: np.ndarray, p_gp: np.ndarray, w_adv: np.ndarray = None
) -> Tuple[float, float, float, int, int, int]:
    """Scan 29x28 affine maps of GP unigrams vs p_null via Neyman-Pearson Z_NP and LLR."""
    n = float(np.sum(cnt))
    idx = np.arange(ALPH)
    log_p0 = np.log(np.maximum(p_null, 1e-300))
    best_z, best_llr, best_a, best_b = -math.inf, -math.inf, 1, 0
    n_tests = 0
    for a in range(1, ALPH):
        ar = (a * idx) % ALPH
        for b in range(ALPH):
            q = p_gp[(ar + b) % ALPH]
            if w_adv is not None:
                q = q * w_adv
                q = q / np.sum(q)
            lr = np.log(np.maximum(q, 1e-300)) - log_p0
            mu = float(np.sum(p_null * lr))
            var = float(np.sum(p_null * (lr - mu) ** 2))
            ll_diff = float(np.sum(cnt * lr))
            llr = 2.0 * ll_diff
            z_np = (ll_diff - n * mu) / math.sqrt(max(n * var, 1e-18)) if var > 1e-12 else 0.0
            if z_np > best_z:
                best_z, best_llr, best_a, best_b = z_np, llr, a, b
            n_tests += 1
    p_val = float(max(0.0, min(1.0, 0.5 * math.erfc(best_z / math.sqrt(2.0)))))
    return float(best_llr), float(best_z), p_val, best_a, best_b, n_tests


def check_actual_lp2_breaks(lines: List[Dict], runes: List[Dict], w_adv: np.ndarray, w_dot: float, w_max: float) -> Dict:
    """Non-cumulative per-line greedy-wrap boundary check across all non-&/$ LP2 line pairs."""
    w_thresh_sim = w_max + 3.5
    line_widths = []
    for ln in lines:
        w_r = sum(float(w_adv[runes[ri]["r"]]) for ri in ln["rune_idxs"])
        n_dots = sum(1 for ri in ln["rune_idxs"][1:] if runes[ri]["is_word_start"])
        if ln["end_type"] in ("-/", "./"):
            n_dots += 1
        line_widths.append(w_r + n_dots * w_dot)
    n_pairs = 0
    fit_opt = 0
    fit_sim = 0
    ovf_opt = 0
    ovf_sim = 0
    short_lines = []
    for i in range(len(lines) - 1):
        sep0 = runes[lines[i + 1]["rune_idxs"][0]]["sep_prev"]
        if "$" in sep0 or "&" in sep0:
            continue
        w_cur = line_widths[i]
        r0_next = runes[lines[i + 1]["rune_idxs"][0]]["r"]
        w_next = w_cur + float(w_adv[r0_next])
        n_pairs += 1
        if w_cur <= w_max:
            fit_opt += 1
        if w_cur <= w_thresh_sim:
            fit_sim += 1
        if w_next > w_max:
            ovf_opt += 1
        if w_next > w_thresh_sim:
            ovf_sim += 1
        if w_next <= w_max - 4.0:
            short_lines.append((lines[i]["bp"] + 17, lines[i]["row_page"], lines[i]["end_type"], round(w_cur, 1), round(w_next, 1)))
    return {
        "n_pairs": n_pairs,
        "w_max_opt": round(w_max, 2),
        "w_thresh_sim": round(w_thresh_sim, 2),
        "fit_opt": fit_opt,
        "fit_sim": fit_sim,
        "overfull_sim": n_pairs - fit_sim,
        "overflow_opt": ovf_opt,
        "overflow_sim": ovf_sim,
        "fit_rate_sim": round(fit_sim / max(1, n_pairs), 4),
        "overflow_rate_sim": round(ovf_sim / max(1, n_pairs), 4),
        "n_short_lines": len(short_lines),
        "short_examples": [
            {"sp": sp, "rp": rp, "end": et, "w_cur": wc, "w_next": wn}
            for sp, rp, et, wc, wn in short_lines[:6]
        ],
    }


def partial_corr(r_xy: float, r_xz: float, r_yz: float) -> float:
    denom = math.sqrt(max(1e-12, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    return float((r_xy - r_xz * r_yz) / denom)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261226)
    n_prior = 16128534794
    trials = 0

    data = load_lp2_layout()
    lines, runes, words = data["lines"], data["runes"], data["words"]
    n_lines, n_runes = len(lines), len(runes)
    all_r = np.array([x["r"] for x in runes], dtype=np.int16)
    cnt_all = np.bincount(all_r, minlength=ALPH).astype(np.float64)
    p_all = cnt_all / np.sum(cnt_all)

    # Doublet ratio check (raw repro)
    dbl_in = sum(1 for w in words for a, b in zip(w["runes"], w["runes"][1:]) if a == b)
    pairs_in = sum(max(0, w["len"] - 1) for w in words)
    dbl_x = sum(1 for a, b in zip(words, words[1:]) if a["runes"][-1] == b["runes"][0])
    dbl_ratio = ((dbl_in + dbl_x) / (pairs_in + len(words) - 1)) / float(np.sum(p_all ** 2))

    c0 = np.array([runes[ln["rune_idxs"][0]]["r"] for ln in lines], dtype=np.int16)
    c1 = np.array([runes[ln["rune_idxs"][1]]["r"] for ln in lines], dtype=np.int16)
    cm2 = np.array([runes[ln["rune_idxs"][-2]]["r"] for ln in lines], dtype=np.int16)
    cm1 = np.array([runes[ln["rune_idxs"][-1]]["r"] for ln in lines], dtype=np.int16)
    cnt0 = np.bincount(c0, minlength=ALPH).astype(np.float64)
    cnt1 = np.bincount(c1, minlength=ALPH).astype(np.float64)
    cntm2 = np.bincount(cm2, minlength=ALPH).astype(np.float64)
    cntm1 = np.bincount(cm1, minlength=ALPH).astype(np.float64)

    # Mechanism (A): glyph widths from raw scans & text-only OLS
    ext = extract_clean_lp2_lines()
    w_ink = ext["w_ink"]
    fit_nc0 = fit_advance_widths(ext["clean_lines"], excl_col0=True, n_folds=5)
    fit_all = fit_advance_widths(ext["clean_lines"], excl_col0=False, n_folds=5)
    w_adv = fit_nc0["w_adv"]
    w_dot = fit_nc0["w_dot"]
    w_txt = fit_text_only_widths(lines, runes)
    bnd = measure_boundary_width(ext["clean_lines"], w_adv)
    w_max = bnd["w_max_opt"]
    lp2_break_acc = check_actual_lp2_breaks(lines, runes, w_adv, w_dot, w_max)

    # Half-split width stability
    h1_cl = [ln for ln in ext["clean_lines"] if ln["bp"] < 28]
    h2_cl = [ln for ln in ext["clean_lines"] if ln["bp"] >= 28]
    w_h1 = fit_advance_widths(h1_cl, excl_col0=True)["w_adv"]
    w_h2 = fit_advance_widths(h2_cl, excl_col0=True)["w_adv"]

    # Analytical inspection paradox
    p_w = expected_col0_width(p_all, w_adv)
    E_eq = np.full(ALPH, n_lines / float(ALPH))
    E_marg = n_lines * p_all
    E_w = n_lines * p_w
    chi2_eq = chi2_gof(cnt0, E_eq)
    chi2_marg = chi2_gof(cnt0, E_marg)
    chi2_w = chi2_gof(cnt0, E_w)
    idx = np.arange(ALPH, dtype=np.float64)
    oe_m = cnt0 / E_marg
    r_oe_idx = float(np.corrcoef(oe_m, idx)[0, 1])
    r_oe_w = float(np.corrcoef(oe_m, w_adv)[0, 1])
    r_oe_ink = float(np.corrcoef(oe_m, w_ink)[0, 1])
    r_oe_txt = float(np.corrcoef(oe_m, w_txt)[0, 1])
    r_w_idx = float(np.corrcoef(w_adv, idx)[0, 1])
    pr_idx_given_w = partial_corr(r_oe_idx, r_oe_w, r_w_idx)
    pr_w_given_idx = partial_corr(r_oe_w, r_oe_idx, r_w_idx)
    mean_obs = float(np.mean(c0))
    mean_w = float(np.sum(idx * p_w))
    se_w = math.sqrt(float(np.sum(((idx - mean_w) ** 2) * p_w)) / n_lines)
    z_mean_resid = (mean_obs - mean_w) / se_w
    trials += 10  # chi2_eq/marg/w + corrs + mean_resid

    # OOS check on LP1+End (n=157)
    c0_lp1, all_lp1 = load_lp1_end()
    n_lp1 = len(c0_lp1)
    p_lp1 = np.bincount(all_lp1, minlength=ALPH).astype(np.float64) / len(all_lp1)
    cnt_lp1 = np.bincount(c0_lp1, minlength=ALPH).astype(np.float64)
    Em_lp1 = n_lp1 * p_lp1
    Ew_lp1 = n_lp1 * expected_col0_width(p_lp1, w_adv)
    chi2_m_lp1 = chi2_gof(cnt_lp1, Em_lp1)
    chi2_w_lp1 = chi2_gof(cnt_lp1, Ew_lp1)
    r_lp1_w = float(np.corrcoef(cnt_lp1 / np.maximum(Em_lp1, 1e-12), w_adv)[0, 1])
    r_lp1_lp2 = float(np.corrcoef(cnt_lp1 / np.maximum(Em_lp1, 1e-12), oe_m)[0, 1])
    trials += 4

    # Full greedy-wrap simulation on M=1000 doublet-preserving nulls
    M = 1000
    p_dot = len(words) / float(n_runes)
    sim_cnt0 = np.zeros((M, ALPH), dtype=np.float64)
    sim_chi2_eq = np.zeros(M)
    sim_chi2_m = np.zeros(M)
    sim_chi2_w = np.zeros(M)
    sim_mean0 = np.zeros(M)
    sim_r_idx = np.zeros(M)
    sim_chi2_c1 = np.zeros(M)
    sim_chi2_cm1 = np.zeros(M)
    sim_chi2_cm2 = np.zeros(M)
    sim_mean1 = np.zeros(M)
    sim_ea1 = np.zeros(M)
    sim_lp12_corr = np.zeros(M)
    sim_nlines = np.zeros(M)
    # Match LP2 mean line width closely with w_max_sim = w_max + 3.5 (accounts for missing trailing gap)
    w_max_sim = w_max + 3.5
    for m in range(M):
        st = simulate_doublet_stream(n_runes, p_all, dbl_ratio, rng)
        spans = greedy_wrap_indices(st, w_adv, w_dot, w_max_sim, p_dot, rng=rng)
        spans = [sp for sp in spans if sp[1] - sp[0] >= 3]
        sim_nlines[m] = len(spans)
        s0 = st[[sp[0] for sp in spans]]
        s1 = st[[sp[0] + 1 for sp in spans]]
        sm2 = st[[sp[1] - 2 for sp in spans]]
        sm1 = st[[sp[1] - 1 for sp in spans]]
        ns = float(len(spans))
        c_s0 = np.bincount(s0, minlength=ALPH).astype(np.float64)
        c_s1 = np.bincount(s1, minlength=ALPH).astype(np.float64)
        c_sm2 = np.bincount(sm2, minlength=ALPH).astype(np.float64)
        c_sm1 = np.bincount(sm1, minlength=ALPH).astype(np.float64)
        sim_cnt0[m] = c_s0
        sim_chi2_eq[m] = chi2_gof(c_s0, np.full(ALPH, ns / ALPH))
        sim_chi2_m[m] = chi2_gof(c_s0, ns * p_all)
        sim_chi2_w[m] = chi2_gof(c_s0, ns * p_w)
        sim_mean0[m] = float(np.mean(s0))
        sim_r_idx[m] = float(np.corrcoef(c_s0 / (ns * p_all), idx)[0, 1])
        sim_chi2_c1[m] = chi2_gof(c_s1, ns * p_all)
        sim_chi2_cm2[m] = chi2_gof(c_sm2, ns * p_all)
        sim_chi2_cm1[m] = chi2_gof(c_sm1, ns * p_all)
        sim_mean1[m] = float(np.mean(s1))
        sim_ea1[m] = c_s1[28]
        # independent LP1-sized draw (n_runes_lp1 = 2977)
        st_lp1 = simulate_doublet_stream(len(all_lp1), p_lp1, dbl_ratio, rng)
        sp_lp1 = [sp for sp in greedy_wrap_indices(st_lp1, w_adv, w_dot, w_max_sim, p_dot, rng=rng) if sp[1] - sp[0] >= 3]
        c_l1 = np.bincount(st_lp1[[sp[0] for sp in sp_lp1]], minlength=ALPH).astype(np.float64)
        sim_lp12_corr[m] = float(np.corrcoef(c_l1 / np.maximum(len(sp_lp1) * p_lp1, 1e-12), c_s0 / (ns * p_all))[0, 1])

    p_sim = sim_cnt0.sum(axis=0) / sim_cnt0.sum()
    E_sim = n_lines * p_sim
    chi2_sim = chi2_gof(cnt0, E_sim)
    sim_chi2_sim = np.array([chi2_gof(sim_cnt0[m], sim_nlines[m] * p_sim) for m in range(M)])
    p_mc_sim = float((1 + np.sum(sim_chi2_sim >= chi2_sim)) / (M + 1))
    p_mc_c1 = float((1 + np.sum(sim_chi2_c1 >= chi2_gof(cnt1, E_marg))) / (M + 1))
    p_mc_cm2 = float((1 + np.sum(sim_chi2_cm2 >= chi2_gof(cntm2, E_marg))) / (M + 1))
    p_mc_cm1 = float((1 + np.sum(sim_chi2_cm1 >= chi2_gof(cntm1, E_marg))) / (M + 1))
    p_mc_mean_gt = float((1 + np.sum(sim_mean0 >= mean_obs)) / (M + 1))
    p_mc_ridx_gt = float((1 + np.sum(sim_r_idx >= r_oe_idx)) / (M + 1))
    trials += 7

    # Mechanism (B): Stratified non-wrapped vs wrapped residual tests
    strata: Dict[str, List[int]] = {
        "L00_all": [], "L00_hard": [], "L00_cont": [], "row_block_0": [],
        "sep_dol_amp": [], "midword_slash": [], "after_hyphen": [], "after_dot": [],
        "word_start_c0": [], "mid_word_c0": [], "bp_0_27": [], "bp_28_55": [],
        "row_0_5": [], "row_6_plus": [],
    }
    for i, ln in enumerate(lines):
        sep0 = runes[ln["rune_idxs"][0]]["sep_prev"]
        prev_et = lines[i - 1]["end_type"] if i > 0 else "BOOK"
        if ln["row_page"] == 0:
            strata["L00_all"].append(i)
            if i == 0 or prev_et == "./" or ("$" in sep0 or "&" in sep0):
                strata["L00_hard"].append(i)
            else:
                strata["L00_cont"].append(i)
        else:
            if prev_et == "R/":
                strata["midword_slash"].append(i)
            elif prev_et == "-/":
                strata["after_hyphen"].append(i)
            elif prev_et == "./":
                strata["after_dot"].append(i)
        if ln["row_block"] == 0:
            strata["row_block_0"].append(i)
        if "$" in sep0 or "&" in sep0:
            strata["sep_dol_amp"].append(i)
        if runes[ln["rune_idxs"][0]]["is_word_start"]:
            strata["word_start_c0"].append(i)
        else:
            strata["mid_word_c0"].append(i)
        strata["bp_0_27" if ln["bp"] < 28 else "bp_28_55"].append(i)
        strata["row_0_5" if ln["row_page"] < 6 else "row_6_plus"].append(i)

    strata_res = {}
    min_strata_p = 1.0
    for name, idxs in strata.items():
        arr = c0[idxs]
        ns = len(arr)
        cs = np.bincount(arr, minlength=ALPH).astype(np.float64)
        es = ns * p_sim
        em = ns * p_all
        c2_m = chi2_gof(cs, em)
        c2_s = chi2_gof(cs, es)
        ps = chi2_sf(c2_s, 28.0)
        mean_s = float(np.mean(arr))
        exp_m = float(np.sum(idx * p_sim))
        se_s = math.sqrt(float(np.sum(((idx - exp_m) ** 2) * p_sim)) / max(1, ns))
        z_s = (mean_s - exp_m) / max(se_s, 1e-12)
        strata_res[name] = {
            "n": ns, "mean": round(mean_s, 3), "z_mean_vs_sim": round(z_s, 3),
            "chi2_marg": round(c2_m, 2), "chi2_sim": round(c2_s, 2), "p_chi2_sim": ps,
            "EA": int(cs[28]), "E_sim_EA": round(float(es[28]), 2),
        }
        min_strata_p = min(min_strata_p, ps)
        trials += 2

    # 2-sample EA homogeneity (bp 0..27 vs 28..55)
    ea_h1 = strata_res["bp_0_27"]["EA"]
    n_h1 = strata_res["bp_0_27"]["n"]
    ea_h2 = strata_res["bp_28_55"]["EA"]
    n_h2 = strata_res["bp_28_55"]["n"]
    p_ea_pool = (ea_h1 + ea_h2) / float(n_h1 + n_h2)
    z_ea_halves = ((ea_h2 / n_h2) - (ea_h1 / n_h1)) / math.sqrt(p_ea_pool * (1 - p_ea_pool) * (1 / n_h1 + 1 / n_h2))
    p_ea_halves = chi2_sf(z_ea_halves ** 2, 1.0)
    trials += 1

    # Per-rune residual scan vs E_sim (29 exact two-sided binomial tests)
    rune_res = []
    min_rune_p = 1.0
    for r in range(ALPH):
        pv = binom_2sided(int(cnt0[r]), n_lines, float(p_sim[r]))
        min_rune_p = min(min_rune_p, pv)
        rune_res.append((r, RUNES[r], int(cnt0[r]), round(float(E_sim[r]), 2), pv))
    trials += ALPH
    rune_res_sorted = sorted(rune_res, key=lambda x: x[4])

    # 29x28 affine GP unigram scans on col 0 and L00
    p_gp = load_gp_unigrams()
    gp_llr, gp_z, gp_p, gp_a, gp_b, nt1 = affine_gp_scan(cnt0, p_sim, p_gp, w_adv=None)
    gpw_llr, gpw_z, gpw_p, gpw_a, gpw_b, nt2 = affine_gp_scan(cnt0, p_sim, p_gp, w_adv=w_adv)
    cnt_l00 = np.bincount(c0[strata["L00_all"]], minlength=ALPH).astype(np.float64)
    l00_llr, l00_z, l00_p, l00_a, l00_b, nt3 = affine_gp_scan(cnt_l00, p_all, p_gp, w_adv=None)
    cnt_hard = np.bincount(c0[strata["L00_hard"]], minlength=ALPH).astype(np.float64)
    hard_llr, hard_z, hard_p, hard_a, hard_b, nt4 = affine_gp_scan(cnt_hard, p_all, p_gp, w_adv=None)
    trials += nt1 + nt2 + nt3 + nt4

    # Vertical lag-1 col 0 independence (G-test on 29x29? sparse -> doublet + lag-1 mean corr + mod-29 diff)
    same_page_pairs = [(int(c0[i]), int(c0[i + 1])) for i in range(n_lines - 1) if lines[i]["bp"] == lines[i + 1]["bp"]]
    v_a = np.array([x[0] for x in same_page_pairs], dtype=np.int16)
    v_b = np.array([x[1] for x in same_page_pairs], dtype=np.int16)
    v_dbl = int(np.sum(v_a == v_b))
    v_p_dbl = float(np.sum(p_sim ** 2))
    v_dbl_p = binom_2sided(v_dbl, len(same_page_pairs), v_p_dbl)
    v_diff = np.bincount((v_b - v_a) % ALPH, minlength=ALPH).astype(np.float64)
    v_diff_p = np.array([np.sum(p_sim * np.roll(p_sim, d)) for d in range(ALPH)])
    v_diff_chi2 = chi2_gof(v_diff, len(same_page_pairs) * v_diff_p)
    v_diff_pval = chi2_sf(v_diff_chi2, 28.0)
    trials += 2

    # Planted positive controls (10 trials each)
    # Control A: pure Mechanism-A null (no crypto) -> FP count at global Bonferroni (chi2 + GP scan)
    fp_ctrl_a = 0
    fp_ctrl_a_gp = 0
    n_global = n_prior + trials
    p_bonf = 0.05 / float(n_global)
    for _ in range(10):
        st = simulate_doublet_stream(n_runes, p_all, dbl_ratio, rng)
        sp = [x for x in greedy_wrap_indices(st, w_adv, w_dot, w_max_sim, p_dot, rng=rng) if x[1] - x[0] >= 3]
        cc = np.bincount(st[[x[0] for x in sp]], minlength=ALPH).astype(np.float64)
        c2 = chi2_gof(cc, len(sp) * p_sim)
        if chi2_sf(c2, 28.0) < p_bonf:
            fp_ctrl_a += 1
        _, _, pv_gp, _, _, _ = affine_gp_scan(cc, p_sim, p_gp, w_adv=None)
        if pv_gp < p_bonf:
            fp_ctrl_a_gp += 1

    # Control B: GP-affine injection on col 0 (n=594, random (a,b))
    pwr_ctrl_b = 0
    for _ in range(10):
        a0 = int(rng.integers(1, ALPH))
        b0 = int(rng.integers(0, ALPH))
        inv = np.empty(ALPH, dtype=np.int16)
        for r in range(ALPH):
            inv[(a0 * r + b0) % ALPH] = r
        p_inj = p_gp[inv]
        cc = rng.multinomial(n_lines, p_inj).astype(np.float64)
        _, _, pv, _, _, _ = affine_gp_scan(cc, p_sim, p_gp, w_adv=None)
        if pv < p_bonf:
            pwr_ctrl_b += 1

    # Control C: L00 reset injection (n=55, pure affine GP shift)
    pwr_ctrl_c = 0
    for _ in range(10):
        a0 = int(rng.integers(1, ALPH))
        b0 = int(rng.integers(0, ALPH))
        inv = np.empty(ALPH, dtype=np.int16)
        for r in range(ALPH):
            inv[(a0 * r + b0) % ALPH] = r
        p_inj = p_gp[inv]
        cc = rng.multinomial(len(strata["L00_all"]), p_inj).astype(np.float64)
        _, _, pv, _, _, _ = affine_gp_scan(cc, p_all, p_gp, w_adv=None)
        if pv * nt3 < 0.05:
            pwr_ctrl_c += 1

    # Pre-registered Mechanism (B) FWER (residual tests after accounting for A)
    prereg_pvals = [
        chi2_sf(chi2_sim, 28.0),
        p_mc_sim,
        strata_res["L00_all"]["p_chi2_sim"],
        strata_res["L00_hard"]["p_chi2_sim"],
        strata_res["midword_slash"]["p_chi2_sim"],
        strata_res["after_hyphen"]["p_chi2_sim"],
        strata_res["after_dot"]["p_chi2_sim"],
        p_ea_halves,
        min(1.0, min_rune_p * ALPH),
        min(1.0, gp_p * nt1),
        min(1.0, gpw_p * nt2),
        min(1.0, l00_p * nt3),
        min(1.0, hard_p * nt4),
        v_dbl_p,
        v_diff_pval,
        p_mc_c1,
    ]
    prereg_fwer = float(min(1.0, len(prereg_pvals) * min(prereg_pvals)))
    min_raw_p = float(min([
        chi2_sf(chi2_sim, 28.0), gp_p, gpw_p, l00_p, hard_p,
        strata_res["L00_all"]["p_chi2_sim"], strata_res["L00_hard"]["p_chi2_sim"],
        p_ea_halves, min_rune_p, v_dbl_p, v_diff_pval, p_mc_c1,
    ]))
    passes_global_bonf = bool(min_raw_p < p_bonf)
    elapsed = time.time() - t0

    result = {
        "hypothesis": "H1",
        "elapsed_sec": round(elapsed, 2),
        "n_prior_trials": n_prior,
        "trials_added": trials,
        "n_global": n_global,
        "p_bonf": p_bonf,
        "raw_repro": {
            "lp2_lines": n_lines, "lp2_runes": n_runes, "lp2_words": len(words),
            "dbl_ratio": round(dbl_ratio, 4),
            "chi2_eq": round(chi2_eq, 2), "p_eq": chi2_sf(chi2_eq, 28.0),
            "chi2_marg": round(chi2_marg, 2), "p_marg": chi2_sf(chi2_marg, 28.0),
            "mean_c0": round(mean_obs, 3), "r_oe_idx": round(r_oe_idx, 4),
            "EA": int(cnt0[28]), "R": int(cnt0[4]), "I": int(cnt0[10]), "P": int(cnt0[13]),
        },
        "mechanism_a_widths": {
            "matched_pages": ext["n_matched_pages"],
            "clean_lines": fit_nc0["n_lines"],
            "oof_r2_nc0": round(fit_nc0["oof_r2"], 6),
            "oof_rmse_nc0_px": round(fit_nc0["oof_rmse"], 3),
            "resid_sd_nc0_px": round(fit_nc0["resid_std"], 3),
            "r_w_all_vs_nc0": round(float(np.corrcoef(fit_all["w_adv"], w_adv)[0, 1]), 6),
            "r_w_h1_vs_h2": round(float(np.corrcoef(w_h1, w_h2)[0, 1]), 6),
            "r_w_adv_vs_ink": round(float(np.corrcoef(w_adv, w_ink)[0, 1]), 6),
            "r_w_adv_vs_txt": round(float(np.corrcoef(w_adv, w_txt)[0, 1]), 6),
            "w_dot_px": round(w_dot, 3),
            "w_I_px": round(float(w_adv[10]), 2), "w_EA_px": round(float(w_adv[28]), 2),
            "w_ratio_EA_I": round(float(w_adv[28] / w_adv[10]), 3),
            "boundary": bnd,
            "actual_lp2_break_pred": lp2_break_acc,
            "chi2_width": round(chi2_w, 2), "p_width": chi2_sf(chi2_w, 28.0),
            "mean_width": round(mean_w, 3), "se_width": round(se_w, 3), "z_mean_resid": round(z_mean_resid, 3),
            "r_oe_w_adv": round(r_oe_w, 4), "r_oe_w_ink": round(r_oe_ink, 4), "r_oe_w_txt": round(r_oe_txt, 4),
            "r_w_idx": round(r_w_idx, 4),
            "partial_r_idx_given_w": round(pr_idx_given_w, 4),
            "partial_r_w_given_idx": round(pr_w_given_idx, 4),
            "lp1_oos": {
                "n_lines": n_lp1, "chi2_marg": round(chi2_m_lp1, 2), "p_marg": chi2_sf(chi2_m_lp1, 28.0),
                "chi2_width": round(chi2_w_lp1, 2), "p_width": chi2_sf(chi2_w_lp1, 28.0),
                "r_oe_w_adv": round(r_lp1_w, 4), "r_lp1_lp2": round(r_lp1_lp2, 4),
            },
            "greedy_wrap_mc": {
                "M": M, "w_max_sim": round(w_max_sim, 2),
                "sim_nlines_mean": round(float(np.mean(sim_nlines)), 1),
                "sim_chi2_eq_med": round(float(np.median(sim_chi2_eq)), 2),
                "sim_chi2_marg_med": round(float(np.median(sim_chi2_m)), 2),
                "sim_mean0_med": round(float(np.median(sim_mean0)), 3),
                "sim_r_idx_med": round(float(np.median(sim_r_idx)), 4),
                "sim_lp12_corr_med": round(float(np.median(sim_lp12_corr)), 4),
                "chi2_sim_obs": round(chi2_sim, 2), "p_chi2_sim": chi2_sf(chi2_sim, 28.0), "p_mc_sim": round(p_mc_sim, 4),
                "p_mc_mean_ge_obs": round(p_mc_mean_gt, 4),
                "p_mc_ridx_ge_obs": round(p_mc_ridx_gt, 4),
                "col1_obs_chi2": round(chi2_gof(cnt1, E_marg), 2), "col1_sim_med": round(float(np.median(sim_chi2_c1)), 2), "p_mc_col1": round(p_mc_c1, 4),
                "col_m2_obs_chi2": round(chi2_gof(cntm2, E_marg), 2), "col_m2_sim_med": round(float(np.median(sim_chi2_cm2)), 2), "p_mc_cm2": round(p_mc_cm2, 4),
                "col_m1_obs_chi2": round(chi2_gof(cntm1, E_marg), 2), "col_m1_sim_med": round(float(np.median(sim_chi2_cm1)), 2), "p_mc_cm1": round(p_mc_cm1, 4),
            },
        },
        "mechanism_b_crypto": {
            "strata": strata_res,
            "ea_halves_z": round(z_ea_halves, 3), "ea_halves_p": p_ea_halves,
            "top_rune_outliers": [
                {"idx": r, "rune": ch, "obs": o, "E_sim": e, "p_2s": pv}
                for r, ch, o, e, pv in rune_res_sorted[:4]
            ],
            "affine_gp_col0_vs_sim": {"llr": round(gp_llr, 2), "z_np": round(gp_z, 3), "p": gp_p, "a": gp_a, "b": gp_b, "n_tests": nt1},
            "affine_gp_width_col0_vs_sim": {"llr": round(gpw_llr, 2), "z_np": round(gpw_z, 3), "p": gpw_p, "a": gpw_a, "b": gpw_b, "n_tests": nt2},
            "affine_gp_L00": {"llr": round(l00_llr, 2), "z_np": round(l00_z, 3), "p": l00_p, "a": l00_a, "b": l00_b, "n_tests": nt3},
            "affine_gp_L00_hard": {"llr": round(hard_llr, 2), "z_np": round(hard_z, 3), "p": hard_p, "a": hard_a, "b": hard_b, "n_tests": nt4},
            "vertical_pairs": {
                "n_pairs": len(same_page_pairs), "dbl_obs": v_dbl, "dbl_exp": round(len(same_page_pairs) * v_p_dbl, 2),
                "dbl_p": v_dbl_p, "mod29_diff_chi2": round(v_diff_chi2, 2), "mod29_diff_p": v_diff_pval,
            },
        },
        "controls": {
            "ctrl_a_pure_width_fp": f"{fp_ctrl_a}/10",
            "ctrl_a_gp_scan_fp": f"{fp_ctrl_a_gp}/10",
            "ctrl_b_gp_affine_col0_power": f"{pwr_ctrl_b}/10",
            "ctrl_c_gp_affine_l00_power": f"{pwr_ctrl_c}/10",
        },
        "prereg_fwer": prereg_fwer,
        "min_raw_p": min_raw_p,
        "passes_global_bonf": passes_global_bonf,
        "self_verdict": "PROCEED" if passes_global_bonf and prereg_fwer < 0.05 else "DEAD",
        "w_adv_nc0": [round(float(x), 4) for x in w_adv],
        "p_sim": [round(float(x), 6) for x in p_sim],
    }

    out_path = REPO_ROOT / "results" / "v2" / "col0_glyph_widths.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    assert not re.search(r"\b(nan|inf|-inf)\b", txt, re.I)
    out_path.write_text(txt, encoding="utf-8")

    # Compact <=30-line summary
    ma = result["mechanism_a_widths"]
    mc = ma["greedy_wrap_mc"]
    mb = result["mechanism_b_crypto"]
    print(f"H1 DONE in {elapsed:.2f}s | trials_added={trials} | n_global={n_global} | p_bonf={p_bonf:.2e}")
    print(f"RAW col0 (n={n_lines}): chi2_eq={chi2_eq:.2f} (p={chi2_sf(chi2_eq,28):.2e}) | chi2_marg={chi2_marg:.2f} | mean={mean_obs:.3f} | r_idx={r_oe_idx:+.4f} | EA={int(cnt0[28])} I={int(cnt0[10])} R={int(cnt0[4])} P={int(cnt0[13])}")
    print(f"WIDTHS (pages={ma['matched_pages']}, lines={ma['clean_lines']}): oof_R2={ma['oof_r2_nc0']:.6f}, sd={ma['resid_sd_nc0_px']:.2f}px, w(I)={ma['w_I_px']} vs w(EA)={ma['w_EA_px']} ({ma['w_ratio_EA_I']}x), r(h1,h2)={ma['r_w_h1_vs_h2']:.6f}")
    print(f"BOUNDARY: w_max={bnd['w_max_opt']:.2f}px, sep_acc={bnd['sep_acc']:.4f} ({bnd['fit_ok']}/{bnd['n_mid_pairs']+bnd['n_dot_pairs']} fit, {bnd['overflow_ok']}/{bnd['n_mid_pairs']+bnd['n_dot_pairs']} ovf) | all_LP2_per_line (n={lp2_break_acc['n_pairs']}, <=1197.5): fit={lp2_break_acc['fit_sim']}/{lp2_break_acc['n_pairs']} ({lp2_break_acc['fit_rate_sim']:.4f}) ovf={lp2_break_acc['overflow_sim']}/{lp2_break_acc['n_pairs']} ({lp2_break_acc['overflow_rate_sim']:.4f}) short={lp2_break_acc['n_short_lines']}")
    print(f"MECH-A FIT: chi2_width(28)={chi2_w:.2f} (p={chi2_sf(chi2_w,28):.4f}) | mean_obs={mean_obs:.3f} vs mean_w={mean_w:.3f} (z={z_mean_resid:+.2f})")
    print(f"CORRS: r(O/E,w_adv)={r_oe_w:+.4f} | r(O/E,w_ink)={r_oe_ink:+.4f} | r(O/E,w_txt)={r_oe_txt:+.4f} | r(idx|w)={pr_idx_given_w:+.4f} | r(w|idx)={pr_w_given_idx:+.4f}")
    print(f"LP1 OOS (n={n_lp1}): chi2_marg={chi2_m_lp1:.2f} -> chi2_width={chi2_w_lp1:.2f} (p={chi2_sf(chi2_w_lp1,28):.4f}) | r(LP1,w)={r_lp1_w:+.4f} | r(LP1,LP2)={r_lp1_lp2:+.4f}")
    print(f"MC WRAP (M={M}, nL={mc['sim_nlines_mean']}): sim_chi2_eq={mc['sim_chi2_eq_med']} marg={mc['sim_chi2_marg_med']} mean={mc['sim_mean0_med']} r_idx={mc['sim_r_idx_med']} r_lp12={mc['sim_lp12_corr_med']}")
    print(f"RESID vs E_sim: chi2_sim={chi2_sim:.2f} (p={chi2_sf(chi2_sim,28):.4f}, p_mc={p_mc_sim:.4f}) | p_mc(mean)={p_mc_mean_gt:.4f} p_mc(r_idx)={p_mc_ridx_gt:.4f}")
    print(f"OTHER COLS: col1 chi2={mc['col1_obs_chi2']} (sim_med={mc['col1_sim_med']}, p_mc={p_mc_c1:.4f}) | col-2={mc['col_m2_obs_chi2']} (p_mc={p_mc_cm2:.4f}) | EOL={mc['col_m1_obs_chi2']} (p_mc={p_mc_cm1:.4f})")
    for k in ["L00_all", "L00_hard", "L00_cont", "row_block_0", "sep_dol_amp", "midword_slash", "after_hyphen", "after_dot"]:
        s = mb["strata"][k]
        print(f"  STRAT {k:14s}: n={s['n']:3d} mean={s['mean']:6.3f} z_sim={s['z_mean_vs_sim']:+.2f} chi2_sim={s['chi2_sim']:5.2f} (p={s['p_chi2_sim']:.3f}) EA={s['EA']}/{s['E_sim_EA']}")
    print(f"EA halves bp0-27 vs 28-55: {ea_h1}/{n_h1} vs {ea_h2}/{n_h2} (z={z_ea_halves:+.2f}, p={p_ea_halves:.4f})")
    print(f"TOP RUNE OUTLIERS: {[(x[1], x[2], x[3], round(x[4],4)) for x in rune_res_sorted[:4]]}")
    print(f"AFFINE GP (Z_NP): col0 llr={gp_llr:.2f} z={gp_z:+.2f} (p={gp_p:.3g}) | w*GP llr={gpw_llr:.2f} z={gpw_z:+.2f} (p={gpw_p:.3g}) | L00 llr={l00_llr:.2f} z={l00_z:+.2f} (p={l00_p:.3g}) | hard llr={hard_llr:.2f} z={hard_z:+.2f} (p={hard_p:.3g})")
    print(f"VERT PAIRS (n={len(same_page_pairs)}): dbl={v_dbl}/{mb['vertical_pairs']['dbl_exp']} (p={v_dbl_p:.3f}) | diff_chi2={v_diff_chi2:.2f} (p={v_diff_pval:.3f})")
    print(f"CONTROLS: A_fp={fp_ctrl_a}/10 A_gp_fp={fp_ctrl_a_gp}/10 | B_col0_gp={pwr_ctrl_b}/10 | C_l00_gp={pwr_ctrl_c}/10")
    print(f"VERDICT={result['self_verdict']} | prereg_fwer={prereg_fwer:.4f} | min_raw_p={min_raw_p:.4g} | bonf={passes_global_bonf}")


if __name__ == "__main__":
    main()

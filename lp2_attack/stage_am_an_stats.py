"""Stage AM (affine/multiplicative contingency) and Stage AN (word/clause shapes & refrains)."""

from __future__ import annotations

import argparse
import math
import re
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lp2_attack import common
from tools.lpcore import corpus as lp_corpus
from tools.lpcore import gematria as lp_gematria
from tools.lpcore import solved as lp_solved
from tools.lpcore import stats as lp_stats

STAGE_ID = "stage_am_an_stats"
SEED = 3301
N_RUNES = lp_gematria.N  # 29
KEEP_DOUBLET = 0.19
M4_RHO = 0.096
Z_THRESHOLD = 5.0

WORD_POS_LABELS: tuple[str, ...] = ("initial", "medial", "final", "sole")
WORD_LEN_LABELS: tuple[str, ...] = ("1", "2", "3", "4", "5", "6", "7", "8", "9+")
CLAUSE_POS_LABELS: tuple[str, ...] = (
    "first_rune",
    "first_word_rest",
    "interior",
    "last_word",
)
HIST_WORD_LEN_BINS: tuple[str, ...] = tuple(str(i) for i in range(1, 11)) + ("11+",)
HIST_CLAUSE_LEN_BINS: tuple[str, ...] = ("1-3", "4-7", "8-12", "13-20", "21-35", "36+")
REFRAIN_NS: tuple[int, ...] = (5, 6, 7, 8)


def _chi2_sf(x: float, df: int) -> float:
    """Exact upper tail P(chi2_df >= x) via regularized incomplete gamma Q(df/2, x/2)."""
    if df <= 0:
        raise ValueError("df must be positive")
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    xv = 0.5 * x
    gln = math.lgamma(a)
    log_pref = -xv + a * math.log(xv) - gln
    if xv < a + 1.0:
        if log_pref < -745.0:
            return 1.0
        ap = a
        summ = 1.0 / a
        delta = summ
        for _ in range(400):
            ap += 1.0
            delta *= xv / ap
            summ += delta
            if abs(delta) <= abs(summ) * 1e-14:
                break
        return max(0.0, min(1.0, 1.0 - summ * math.exp(log_pref)))

    if log_pref < -745.0:
        return 0.0
    b = xv + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 400):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def _wilson_hilferty_z(chi2: float, df: int) -> float:
    """Normal-equivalent z-score of chi2_df using Wilson-Hilferty cube-root transform."""
    if df <= 0 or chi2 <= 0.0:
        return 0.0
    v = 2.0 / (9.0 * df)
    return ((chi2 / df) ** (1.0 / 3.0) - (1.0 - v)) / math.sqrt(v)


def _lp2_words(corpus: lp_corpus.Corpus) -> list[lp_corpus.Word]:
    """Strictly filter LP2 words to segments 7..15 (excludes solved epilogue segments 16-17)."""
    return [w for w in corpus.rune_words() if w.segment in common.ALL_LP2_SEGMENTS]


def _build_contingency_from_pairs(
    word_clause_pairs: Sequence[tuple[Sequence[int], int]],
) -> dict[str, list[list[int]]]:
    """Build 29-row contingency tables from (rune_tuple, clause_id) pairs."""
    mat_wp = [[0] * len(WORD_POS_LABELS) for _ in range(N_RUNES)]
    mat_wl = [[0] * len(WORD_LEN_LABELS) for _ in range(N_RUNES)]
    mat_cp = [[0] * len(CLAUSE_POS_LABELS) for _ in range(N_RUNES)]

    clauses: dict[int, list[Sequence[int]]] = {}
    for runes, clause_id in word_clause_pairs:
        wlen = len(runes)
        if wlen == 0:
            continue
        wl_col = min(wlen, len(WORD_LEN_LABELS)) - 1
        for idx, r in enumerate(runes):
            rune = int(r) % N_RUNES
            if wlen == 1:
                wp_col = 3
            elif idx == 0:
                wp_col = 0
            elif idx == wlen - 1:
                wp_col = 2
            else:
                wp_col = 1
            mat_wp[rune][wp_col] += 1
            mat_wl[rune][wl_col] += 1
        clauses.setdefault(clause_id, []).append(runes)

    for ws in clauses.values():
        n_w = len(ws)
        for wi, runes in enumerate(ws):
            for ri, r in enumerate(runes):
                rune = int(r) % N_RUNES
                if wi == 0:
                    cp_col = 0 if ri == 0 else 1
                elif wi == n_w - 1:
                    cp_col = 3
                else:
                    cp_col = 2
                mat_cp[rune][cp_col] += 1

    return {
        "word_position": mat_wp,
        "word_length": mat_wl,
        "clause_position": mat_cp,
    }


def build_position_contingency(corpus: lp_corpus.Corpus) -> dict[str, list[list[int]]]:
    """Build 29-row LP2 contingency tables (word_position, word_length, clause_position).

    Strictly filters LP2 words with ``w.segment in common.ALL_LP2_SEGMENTS`` (12,956 runes).
    """
    pairs = [(w.runes, w.clause) for w in _lp2_words(corpus)]
    return _build_contingency_from_pairs(pairs)


def _evaluate_contingency_table(
    matrix: Sequence[Sequence[int]],
    col_labels: Sequence[str],
) -> dict[str, Any]:
    """Compute Pearson chi2, exact p-value, Haberman standardized residuals, and per-row chi2."""
    arr = np.asarray(matrix, dtype=np.float64)
    row_mask = arr.sum(axis=1) > 0
    col_mask = arr.sum(axis=0) > 0
    sub = arr[np.ix_(row_mask, col_mask)]
    active_rows, active_cols = sub.shape
    total = float(sub.sum())
    if active_rows < 2 or active_cols < 2 or total <= 0.0:
        return {
            "shape": [int(arr.shape[0]), int(arr.shape[1])],
            "total_runes": int(total),
            "chi2": 0.0,
            "df": 0,
            "p": 1.0,
            "z": 0.0,
            "max_abs_cell_z": 0.0,
            "row_max_chi2": 0.0,
            "row_min_p": 1.0,
            "top_cell": None,
        }

    row_tot = sub.sum(axis=1, keepdims=True)
    col_tot = sub.sum(axis=0, keepdims=True)
    exp = (row_tot @ col_tot) / total
    chi2 = float(np.sum((sub - exp) ** 2 / exp))
    df = (active_rows - 1) * (active_cols - 1)
    p = _chi2_sf(chi2, df)
    wh_z = _wilson_hilferty_z(chi2, df)

    denom_var = exp * (1.0 - row_tot / total) * (1.0 - col_tot / total)
    adj_z = (sub - exp) / np.sqrt(np.maximum(denom_var, 1e-12))
    abs_z = np.abs(adj_z)
    flat_idx = int(np.argmax(abs_z))
    r_sub, c_sub = divmod(flat_idx, active_cols)
    orig_rows = np.flatnonzero(row_mask)
    orig_cols = np.flatnonzero(col_mask)
    top_r = int(orig_rows[r_sub])
    top_c = int(orig_cols[c_sub])
    max_abs_cell_z = float(abs_z[r_sub, c_sub])

    # Per-row chi2 against marginal column proportions (df = active_cols - 1)
    col_props = col_tot / total
    row_chi2_vals = np.sum((sub - row_tot * col_props) ** 2 / np.maximum(row_tot * col_props, 1e-12), axis=1)
    row_df = active_cols - 1
    row_max_chi2 = float(np.max(row_chi2_vals))
    row_min_p = _chi2_sf(row_max_chi2, row_df)
    best_row_rune = int(orig_rows[int(np.argmax(row_chi2_vals))])

    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "total_runes": int(total),
        "chi2": round(chi2, 4),
        "df": int(df),
        "p": p,
        "z": round(wh_z, 4),
        "max_abs_cell_z": round(max_abs_cell_z, 4),
        "row_max_chi2": round(row_max_chi2, 4),
        "row_df": int(row_df),
        "row_min_p": row_min_p,
        "best_row_rune": best_row_rune,
        "best_row_latin": lp_gematria.LATIN[best_row_rune],
        "top_cell": {
            "rune": top_r,
            "latin": lp_gematria.LATIN[top_r],
            "class": col_labels[top_c],
            "observed": int(arr[top_r, top_c]),
            "expected": round(float(exp[r_sub, c_sub]), 2),
            "adj_z": round(float(adj_z[r_sub, c_sub]), 4),
        },
    }


def _anti_doublet_inplace(stream: np.ndarray, rng: np.random.Generator, keep: float = KEEP_DOUBLET) -> np.ndarray:
    """Apply Stage Z's left-to-right anti-doublet re-draw rule (keep probability 0.19)."""
    c = stream.copy()
    n = len(c)
    i = 1
    while i < n:
        if c[i] == c[i - 1] and rng.random() >= keep:
            c[i] = int(rng.integers(0, N_RUNES))
            if i + 1 < n and c[i + 1] == c[i]:
                i += 1
                continue
        i += 1
    return c


def _affine_profile_scan(
    lp2_wp: Sequence[Sequence[int]],
    lp1_wp: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Compare each cipher rune y's word-position profile against LP1 plaintext x profiles."""
    c_arr = np.asarray(lp2_wp, dtype=np.float64)
    p_arr = np.asarray(lp1_wp, dtype=np.float64)
    c_marg = c_arr.sum(axis=0) / max(float(c_arr.sum()), 1.0)

    best_z = -1.0
    best_pair: dict[str, Any] | None = None
    pairs_tested = 0

    for x in range(N_RUNES):
        px_tot = float(p_arr[x].sum())
        if px_tot < 20.0:
            continue
        # Expected directional contrast of x relative to LP1 marginal
        p_marg = p_arr.sum(axis=0) / max(float(p_arr.sum()), 1.0)
        x_prof = p_arr[x] / px_tot
        x_diff = x_prof - p_marg
        x_norm = float(np.linalg.norm(x_diff))
        if x_norm < 1e-9:
            continue
        unit_dir = x_diff / x_norm
        for y in range(N_RUNES):
            pairs_tested += 1
            ry_tot = float(c_arr[y].sum())
            if ry_tot <= 0.0:
                continue
            y_prof = c_arr[y] / ry_tot
            # Directional projection z-score under multinomial null c_marg
            cov = (np.diag(c_marg) - np.outer(c_marg, c_marg)) / ry_tot
            sd = math.sqrt(max(float(unit_dir @ cov @ unit_dir), 1e-12))
            z_dir = float(unit_dir @ (y_prof - c_marg)) / sd
            cos_sim = float(np.dot(x_prof, y_prof) / (np.linalg.norm(x_prof) * np.linalg.norm(y_prof)))
            if z_dir > best_z:
                best_z = z_dir
                best_pair = {
                    "cipher_rune": y,
                    "cipher_latin": lp_gematria.LATIN[y],
                    "plain_rune": x,
                    "plain_latin": lp_gematria.LATIN[x],
                    "directional_z": round(z_dir, 4),
                    "cosine_similarity": round(cos_sim, 4),
                }

    return {"pairs_tested": pairs_tested, "best_pair": best_pair}


def _run_stage_am(
    corpus: lp_corpus.Corpus,
    lp1_words: Sequence[tuple[int, ...]],
    rng: np.random.Generator,
    quick: bool,
) -> dict[str, Any]:
    """Run Stage AM contingency tests, affine profile scan, and positive/negative controls."""
    tables = build_position_contingency(corpus)
    lp2_words = _lp2_words(corpus)

    col_map = {
        "word_position": WORD_POS_LABELS,
        "word_length": WORD_LEN_LABELS,
        "clause_position": CLAUSE_POS_LABELS,
    }
    chi2_tables = {
        name: _evaluate_contingency_table(tables[name], col_map[name])
        for name in ("word_position", "word_length", "clause_position")
    }

    # LP1 word_position profile for affine-pair scan
    lp1_pairs = [(w, i) for i, w in enumerate(lp1_words)]
    lp1_wp = _build_contingency_from_pairs(lp1_pairs)["word_position"]
    affine_scan = _affine_profile_scan(tables["word_position"], lp1_wp)

    min_p = min(t["p"] for t in chi2_tables.values())
    max_table_z = max(
        max(t["z"], t["max_abs_cell_z"])
        for t in chi2_tables.values()
    )
    pair_z = affine_scan["best_pair"]["directional_z"] if affine_scan["best_pair"] else 0.0
    max_z = max(max_table_z, pair_z)

    # Controls using exact LP2 word/clause structure
    word_lens = [len(w.runes) for w in lp2_words]
    clause_ids = [w.clause for w in lp2_words]
    by_len: dict[int, list[tuple[int, ...]]] = {}
    for w in lp1_words:
        by_len.setdefault(len(w), []).append(w)

    def _sample_lp2_shaped_plain() -> np.ndarray:
        chunks: list[int] = []
        for wlen in word_lens:
            cands = by_len.get(wlen)
            if cands:
                chunks.extend(cands[int(rng.integers(0, len(cands)))])
            else:
                chunks.extend(rng.integers(0, N_RUNES, size=wlen).tolist())
        return np.asarray(chunks, dtype=np.int64)

    def _score_stream_am(stream: np.ndarray) -> tuple[float, float]:
        sim_pairs: list[tuple[list[int], int]] = []
        pos = 0
        for wlen, cid in zip(word_lens, clause_ids):
            sim_pairs.append((stream[pos:pos + wlen].tolist(), cid))
            pos += wlen
        sim_tables = _build_contingency_from_pairs(sim_pairs)
        best_mz = 0.0
        best_p = 1.0
        for name in ("word_position", "word_length", "clause_position"):
            res = _evaluate_contingency_table(sim_tables[name], col_map[name])
            best_mz = max(best_mz, res["z"], res["max_abs_cell_z"])
            best_p = min(best_p, res["p"])
        return best_mz, best_p

    # Positive control: c_i = a_i * (p_i - x) + y mod 29, a_i in {1..28}, anti-doublet keep=0.19
    high_pos_x = [2, 18, 4, 21, 7, 23]  # TH, S, R, NG, O/W, D
    n_pos = 10 if quick else 20
    pos_scores: list[float] = []
    pos_fires = 0
    for i in range(n_pos):
        p_arr = _sample_lp2_shaped_plain()
        x = high_pos_x[i % len(high_pos_x)]
        y = int(rng.integers(0, N_RUNES))
        a = rng.integers(1, N_RUNES, size=len(p_arr))
        c_arr = _anti_doublet_inplace((a * (p_arr - x) + y) % N_RUNES, rng)
        mz, _ = _score_stream_am(c_arr)
        pos_scores.append(round(mz, 3))
        if mz >= Z_THRESHOLD:
            pos_fires += 1

    # Negative control: additive flat-key Vigenere + anti-doublet keep=0.19
    n_neg = 25 if quick else 100
    neg_scores: list[float] = []
    neg_fires = 0
    for _ in range(n_neg):
        p_arr = _sample_lp2_shaped_plain()
        k_arr = rng.integers(0, N_RUNES, size=len(p_arr))
        c_arr = _anti_doublet_inplace((p_arr + k_arr) % N_RUNES, rng)
        mz, _ = _score_stream_am(c_arr)
        neg_scores.append(round(mz, 3))
        if mz >= Z_THRESHOLD:
            neg_fires += 1

    positive_passed = pos_fires == n_pos
    negative_passed = neg_fires <= max(1, int(0.02 * n_neg))

    return {
        "stage_am": {
            "chi2_tables": chi2_tables,
            "min_p": min_p,
            "max_z": round(max_z, 4),
            "affine_pair_scan": affine_scan,
            "controls": {
                "n_pos": n_pos,
                "pos_fires": pos_fires,
                "pos_min_z": min(pos_scores),
                "pos_mean_z": round(float(np.mean(pos_scores)), 3),
                "n_neg": n_neg,
                "neg_fires": neg_fires,
                "neg_max_z": max(neg_scores),
                "neg_mean_z": round(float(np.mean(neg_scores)), 3),
            },
        },
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "trials": 3 + 3 * N_RUNES + 29 * (4 + 9 + 4) + affine_scan["pairs_tested"] + n_pos + n_neg,
    }


def _strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1:
        nl = text.find("\n", start)
        start_pos = nl + 1 if nl != -1 else start
        return text[start_pos : (end if end != -1 else len(text))]
    return text


def _corpus_word_and_clause_lengths(
    path: Path,
    *,
    old_english: bool = False,
    strip_gutenberg: bool = False,
) -> tuple[list[int], list[int]]:
    """Convert an external text corpus into rune word lengths and clause word counts."""
    raw = path.read_text(encoding="utf-8")
    if strip_gutenberg:
        raw = _strip_gutenberg(raw)
    if old_english:
        raw = (
            raw.replace("þ", "th")
            .replace("Þ", "TH")
            .replace("ð", "th")
            .replace("Ð", "TH")
            .replace("æ", "ae")
            .replace("Æ", "AE")
        )
    cache: dict[str, int | None] = {}
    word_lens: list[int] = []
    clause_lens: list[int] = []

    for clause_text in re.split(r"[.!?;:]+", raw):
        c_words = 0
        for tok in re.findall(r"[A-Za-z]+", clause_text.upper()):
            if tok not in cache:
                sp = lp_gematria.spellings_of(tok, max_results=1)
                cache[tok] = len(sp[0]) if sp else None
            wlen = cache[tok]
            if wlen is not None and wlen > 0:
                word_lens.append(wlen)
                c_words += 1
        if c_words > 0:
            clause_lens.append(c_words)

    return word_lens, clause_lens


def _word_length_histogram(lengths: Sequence[int]) -> dict[str, int]:
    counts = {k: 0 for k in HIST_WORD_LEN_BINS}
    for wlen in lengths:
        key = str(wlen) if wlen <= 10 else "11+"
        counts[key] += 1
    return counts


def _clause_length_histogram(clause_word_counts: Sequence[int]) -> dict[str, int]:
    counts = {k: 0 for k in HIST_CLAUSE_LEN_BINS}
    for n_w in clause_word_counts:
        if n_w <= 3:
            counts["1-3"] += 1
        elif n_w <= 7:
            counts["4-7"] += 1
        elif n_w <= 12:
            counts["8-12"] += 1
        elif n_w <= 20:
            counts["13-20"] += 1
        elif n_w <= 35:
            counts["21-35"] += 1
        else:
            counts["36+"] += 1
    return counts


def _compare_histograms(
    obs_hist: dict[str, int],
    ref_hist: dict[str, int],
    bins: Sequence[str],
) -> dict[str, Any]:
    """Compare observed integer histogram vs reference distribution via GOF chi2, JSD, and KS."""
    obs = np.array([obs_hist[b] for b in bins], dtype=np.float64)
    ref = np.array([ref_hist[b] for b in bins], dtype=np.float64)
    n_obs = float(obs.sum())
    n_ref = float(ref.sum())
    if n_obs <= 0.0 or n_ref <= 0.0:
        return {"chi2": 0.0, "df": 0, "p": 1.0, "js_divergence": 0.0, "ks_stat": 0.0}

    p_obs = obs / n_obs
    p_ref = ref / n_ref
    # Two-sample chi2 homogeneity test
    pooled = (obs + ref) / (n_obs + n_ref)
    mask = pooled > 0
    exp_obs = n_obs * pooled[mask]
    exp_ref = n_ref * pooled[mask]
    chi2 = float(np.sum((obs[mask] - exp_obs) ** 2 / exp_obs) + np.sum((ref[mask] - exp_ref) ** 2 / exp_ref))
    df = max(1, int(np.sum(mask)) - 1)
    p_val = _chi2_sf(chi2, df)

    # Jensen-Shannon divergence (base-e nats)
    m = 0.5 * (p_obs + p_ref)
    jsd = 0.0
    for pv, mv in ((p_obs, m), (p_ref, m)):
        nz = (pv > 0) & (mv > 0)
        jsd += 0.5 * float(np.sum(pv[nz] * np.log(pv[nz] / mv[nz])))

    ks = float(np.max(np.abs(np.cumsum(p_obs) - np.cumsum(p_ref))))
    return {
        "chi2_homogeneity": round(chi2, 4),
        "df": df,
        "p": p_val,
        "js_divergence": round(jsd, 6),
        "ks_stat": round(ks, 4),
    }


def _simulate_m4_null_insertion(
    corpus: lp_corpus.Corpus,
    lp1_lens: Sequence[int],
    emerson_lens: Sequence[int],
    rng: np.random.Generator,
    n_mc: int,
) -> dict[str, Any]:
    """Monte Carlo simulation of M4 (perfect anti-doublet stream + rho=9.6% null insertion)."""
    lp2_streams = [corpus.segment_runes(s) for s in common.ALL_LP2_SEGMENTS]
    obs_lag_rates: dict[str, float] = {}
    for lag in range(1, 11):
        rep, tot = lp_stats.lag_repeats(lp2_streams, lag)
        obs_lag_rates[f"lag_{lag}"] = round(rep / tot, 6)

    n_total = sum(len(s) for s in lp2_streams)  # 12,956
    n_base = int(round(n_total * (1.0 - M4_RHO)))  # 11,712
    n_nulls = n_total - n_base  # 1,244

    # Vectorized generation of anti-doublet base stream: start + diffs in 1..28 mod 29
    lag1_rates = np.empty(n_mc, dtype=np.float64)
    lag2_rates = np.empty(n_mc, dtype=np.float64)
    for trial in range(n_mc):
        steps = rng.integers(1, N_RUNES, size=n_base, dtype=np.int64)
        steps[0] = rng.integers(0, N_RUNES, dtype=np.int64)
        base = np.cumsum(steps) % N_RUNES

        # Insert n_nulls uniform random runes at random positions in [0, n_base]
        ins_pos = np.sort(rng.integers(0, n_base + 1, size=n_nulls, dtype=np.int64))
        ins_val = rng.integers(0, N_RUNES, size=n_nulls, dtype=np.int64)
        out = np.empty(n_total, dtype=np.int64)
        # Position of original base[j] after insertions before it is j + number of ins_pos <= j
        # Position of k-th inserted null is ins_pos[k] + k
        null_idx = ins_pos + np.arange(n_nulls, dtype=np.int64)
        is_null = np.zeros(n_total, dtype=bool)
        is_null[null_idx] = True
        out[is_null] = ins_val
        out[~is_null] = base

        lag1_rates[trial] = float(np.mean(out[1:] == out[:-1]))
        lag2_rates[trial] = float(np.mean(out[2:] == out[:-2]))

    obs_l1 = obs_lag_rates["lag_1"]
    obs_l2 = obs_lag_rates["lag_2"]
    l1_mean = float(np.mean(lag1_rates))
    l1_sd = float(np.std(lag1_rates))
    l2_mean = float(np.mean(lag2_rates))
    l2_sd = float(np.std(lag2_rates))

    # Word-length stretching under rho = 9.6% null insertion (geometric or binomial nulls per word)
    p_ins = M4_RHO / (1.0 - M4_RHO)

    def _stretch_lens(src_lens: Sequence[int]) -> dict[str, Any]:
        arr = np.asarray(src_lens, dtype=np.int64)
        # Each real rune has mean p_ins/(1-?) -> exact null count ~ Binomial(n_runes, M4_RHO) distributed across words
        extra = rng.binomial(arr, p_ins)
        stretched = (arr + extra).tolist()
        return {
            "mean_word_len": round(float(np.mean(stretched)), 4),
            "single_rune_share": round(stretched.count(1) / len(stretched), 5),
            "histogram": _word_length_histogram(stretched),
        }

    return {
        "rho": M4_RHO,
        "mc_trials": n_mc,
        "n_total_runes": n_total,
        "n_base_runes": n_base,
        "n_null_runes": n_nulls,
        "observed_lp2_lag_rates": obs_lag_rates,
        "simulated_lag1_mean": round(l1_mean, 6),
        "simulated_lag1_sd": round(l1_sd, 6),
        "observed_lag1_z_vs_m4": round((obs_l1 - l1_mean) / max(l1_sd, 1e-9), 3),
        "simulated_lag2_mean": round(l2_mean, 6),
        "simulated_lag2_sd": round(l2_sd, 6),
        "observed_lag2_z_vs_m4": round((obs_l2 - l2_mean) / max(l2_sd, 1e-9), 3),
        "lp1_stretched": _stretch_lens(lp1_lens),
        "emerson_stretched": _stretch_lens(emerson_lens),
    }


def _detect_wordlen_refrains(
    word_lens: Sequence[int],
    rng: np.random.Generator,
    n_perm: int,
    ns: Sequence[int] = REFRAIN_NS,
) -> dict[str, Any]:
    """Detect repeated word-length n-grams exceeding permutation null maxima."""
    arr = np.asarray(word_lens, dtype=np.int64)
    n_words = len(arr)
    per_n: dict[str, Any] = {}
    refrain_hits: list[dict[str, Any]] = []

    for n in ns:
        if n_words < n:
            per_n[str(n)] = {"obs_max_count": 0, "null_max_mean": 0.0, "null_max_cap": 0, "p": 1.0, "z": 0.0, "refrains": 0}
            continue
        grams = Counter(tuple(word_lens[i:i + n]) for i in range(n_words - n + 1))
        top_gram, obs_max = grams.most_common(1)[0]

        null_max = np.empty(n_perm, dtype=np.int64)
        for t in range(n_perm):
            perm = rng.permutation(arr).tolist()
            p_grams = Counter(tuple(perm[i:i + n]) for i in range(n_words - n + 1))
            null_max[t] = max(p_grams.values())

        null_mean = float(np.mean(null_max))
        null_sd = float(np.std(null_max))
        null_cap = int(np.max(null_max))
        p_emp = float(np.mean(null_max >= obs_max))
        z_emp = (obs_max - null_mean) / max(null_sd, 0.5)

        sig_grams = [
            {"pattern": list(g), "count": cnt}
            for g, cnt in grams.most_common(10)
            if cnt > null_cap and cnt >= 3
        ]
        for sg in sig_grams:
            refrain_hits.append({"n": n, **sg, "null_max_cap": null_cap})

        per_n[str(n)] = {
            "obs_max_count": int(obs_max),
            "top_pattern": list(top_gram),
            "null_max_mean": round(null_mean, 3),
            "null_max_sd": round(null_sd, 3),
            "null_max_cap": null_cap,
            "p_emp": round(p_emp, 4),
            "z": round(z_emp, 3),
            "refrains": len(sig_grams),
        }

    return {
        "n_words": n_words,
        "n_perm": n_perm,
        "per_n": per_n,
        "refrain_count": len(refrain_hits),
        "top_refrains": refrain_hits[:10],
    }


def _run_stage_an(
    corpus: lp_corpus.Corpus,
    lp1_words: Sequence[tuple[int, ...]],
    translation: dict[str, list[list[str]]],
    rng: np.random.Generator,
    quick: bool,
) -> dict[str, Any]:
    """Run Stage AN word/clause length histograms, M4 Monte Carlo, and refrain detector."""
    lp2_words = _lp2_words(corpus)
    lp2_lens = [len(w.runes) for w in lp2_words]
    lp1_lens = [len(w) for w in lp1_words]

    # LP2 clause lengths (number of words per clause)
    lp2_clauses_map: dict[int, int] = {}
    for w in lp2_words:
        lp2_clauses_map[w.clause] = lp2_clauses_map.get(w.clause, 0) + 1
    lp2_clause_lens = list(lp2_clauses_map.values())

    # LP1 clause lengths from solved sections (excluding trailing magic square words)
    lp1_clauses_map: dict[int, int] = {}
    for sec in lp_solved.SOLVED_SECTIONS:
        eng = lp_solved.expected_english(sec, translation)
        for w in corpus.rune_words(sec.segment)[: len(eng)]:
            lp1_clauses_map[w.clause] = lp1_clauses_map.get(w.clause, 0) + 1
    lp1_clause_lens = list(lp1_clauses_map.values())

    corpora_dir = common.UPSTREAM_DIR / "data" / "corpora"
    emerson_lens, emerson_cl = _corpus_word_and_clause_lengths(
        corpora_dir / "emerson_essays.txt", strip_gutenberg=True
    )
    liber_al_lens, liber_al_cl = _corpus_word_and_clause_lengths(
        corpora_dir / "liber_al_vel_legis.txt"
    )
    deor_lens, deor_cl = _corpus_word_and_clause_lengths(
        corpora_dir / "deor_poem.txt", old_english=True
    )

    word_hists = {
        "lp2": _word_length_histogram(lp2_lens),
        "lp1": _word_length_histogram(lp1_lens),
        "emerson": _word_length_histogram(emerson_lens),
        "liber_al": _word_length_histogram(liber_al_lens),
        "deor": _word_length_histogram(deor_lens),
    }
    clause_hists = {
        "lp2": _clause_length_histogram(lp2_clause_lens),
        "lp1": _clause_length_histogram(lp1_clause_lens),
        "emerson": _clause_length_histogram(emerson_cl),
        "liber_al": _clause_length_histogram(liber_al_cl),
        "deor": _clause_length_histogram(deor_cl),
    }

    def _summary_stats(w_lens: Sequence[int], c_lens: Sequence[int]) -> dict[str, Any]:
        return {
            "word_count": len(w_lens),
            "rune_count": int(sum(w_lens)),
            "mean_word_len": round(sum(w_lens) / len(w_lens), 4),
            "single_rune_share": round(list(w_lens).count(1) / len(w_lens), 5),
            "clause_count": len(c_lens),
            "mean_clause_words": round(sum(c_lens) / len(c_lens), 3) if c_lens else 0.0,
        }

    corpus_stats = {
        "lp2": _summary_stats(lp2_lens, lp2_clause_lens),
        "lp1": _summary_stats(lp1_lens, lp1_clause_lens),
        "emerson": _summary_stats(emerson_lens, emerson_cl),
        "liber_al": _summary_stats(liber_al_lens, liber_al_cl),
        "deor": _summary_stats(deor_lens, deor_cl),
    }

    comparisons = {
        name: {
            "word_len": _compare_histograms(word_hists["lp2"], word_hists[name], HIST_WORD_LEN_BINS),
            "clause_len": _compare_histograms(clause_hists["lp2"], clause_hists[name], HIST_CLAUSE_LEN_BINS),
        }
        for name in ("lp1", "emerson", "liber_al", "deor")
    }

    # Per-segment stats for LP1 and LP2
    per_segment: dict[str, dict[str, Any]] = {}
    for seg in common.ALL_LP2_SEGMENTS:
        sl = [len(w.runes) for w in corpus.rune_words(seg)]
        per_segment[f"lp2_seg_{seg}"] = {
            "words": len(sl),
            "runes": int(sum(sl)),
            "mean_word_len": round(sum(sl) / len(sl), 4),
            "single_rune_share": round(sl.count(1) / len(sl), 5),
        }
    for sec in lp_solved.SOLVED_SECTIONS:
        eng = lp_solved.expected_english(sec, translation)
        sl = [len(w.runes) for w in corpus.rune_words(sec.segment)[: len(eng)]]
        per_segment[f"lp1_seg_{sec.segment}"] = {
            "words": len(sl),
            "runes": int(sum(sl)),
            "mean_word_len": round(sum(sl) / len(sl), 4),
            "single_rune_share": round(sl.count(1) / len(sl), 5),
        }

    # M4 rho=9.6% null-insertion Monte Carlo
    n_mc = 300 if quick else 2000
    null_m4_sim = _simulate_m4_null_insertion(corpus, lp1_lens, emerson_lens, rng, n_mc)
    comparisons["lp1_m4_stretched"] = {
        "word_len": _compare_histograms(
            word_hists["lp2"], null_m4_sim["lp1_stretched"]["histogram"], HIST_WORD_LEN_BINS
        )
    }
    comparisons["emerson_m4_stretched"] = {
        "word_len": _compare_histograms(
            word_hists["lp2"], null_m4_sim["emerson_stretched"]["histogram"], HIST_WORD_LEN_BINS
        )
    }

    # Word-length n-gram refrain detector + LP1 Koan positive control (segment 3)
    n_perm = 100 if quick else 500
    koan_lens = [len(w.runes) for w in corpus.rune_words(3)]
    koan_res = _detect_wordlen_refrains(koan_lens, rng, n_perm)
    koan_control_refrains = int(koan_res["refrain_count"])

    # Shuffled-LP2 negative control for refrain detector
    shuffled_lp2 = rng.permutation(np.asarray(lp2_lens, dtype=np.int64)).tolist()
    neg_refrain_res = _detect_wordlen_refrains(shuffled_lp2, rng, n_perm)

    lp2_refrain_full = _detect_wordlen_refrains(lp2_lens, rng, n_perm)
    lp2_refrain_segments = {}
    for seg in common.TESTABLE_SEGMENTS:
        sl = [len(w.runes) for w in corpus.rune_words(seg)]
        lp2_refrain_segments[str(seg)] = _detect_wordlen_refrains(sl, rng, n_perm)

    max_refrain_z = max(
        [v["z"] for v in lp2_refrain_full["per_n"].values()]
        + [v["z"] for seg_r in lp2_refrain_segments.values() for v in seg_r["per_n"].values()]
    )

    positive_passed = koan_control_refrains >= 1
    negative_passed = neg_refrain_res["refrain_count"] == 0

    return {
        "stage_an": {
            "lp2_mean_word_len": corpus_stats["lp2"]["mean_word_len"],
            "lp1_mean_word_len": corpus_stats["lp1"]["mean_word_len"],
            "lp2_word_count": corpus_stats["lp2"]["word_count"],
            "lp2_rune_count": corpus_stats["lp2"]["rune_count"],
            "lp1_word_count": corpus_stats["lp1"]["word_count"],
            "lp1_rune_count": corpus_stats["lp1"]["rune_count"],
            "single_rune_word_share": {k: v["single_rune_share"] for k, v in corpus_stats.items()},
            "corpus_stats": corpus_stats,
            "word_length_histograms": word_hists,
            "clause_length_histograms": clause_hists,
            "per_segment_word_stats": per_segment,
            "comparisons": comparisons,
            "null_m4_simulation": null_m4_sim,
            "koan_control_refrains": koan_control_refrains,
            "koan_control_details": koan_res,
            "refrain_ngrams": {
                "lp2_full": lp2_refrain_full,
                "lp2_by_segment": lp2_refrain_segments,
                "shuffled_negative_control": neg_refrain_res,
                "max_z": round(float(max_refrain_z), 4),
            },
        },
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "trials": n_mc + (3 + len(common.TESTABLE_SEGMENTS)) * n_perm + len(comparisons) * 2,
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage AM and Stage AN statistical analyses and persist JSON report."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    ctx = common.load_lp_context()
    corpus: lp_corpus.Corpus = ctx["corpus"]
    lp1_words: list[tuple[int, ...]] = ctx["plain_words"]

    am_res = _run_stage_am(corpus, lp1_words, rng, quick=quick)
    an_res = _run_stage_an(corpus, lp1_words, ctx["translation"], rng, quick=quick)

    pos_ok = bool(am_res["positive_passed"] and an_res["positive_passed"])
    neg_ok = bool(am_res["negative_passed"] and an_res["negative_passed"])
    controls_valid = pos_ok and neg_ok

    am_z = float(am_res["stage_am"]["max_z"])
    an_z = float(an_res["stage_an"]["refrain_ngrams"]["max_z"])
    best_score = round(max(am_z, an_z), 4)
    total_trials = int(am_res["trials"] + an_res["trials"])

    hits: list[dict[str, Any]] = []
    # Report status: only genuine verified hits >= threshold promote to HIT
    status = "COMPLETED" if controls_valid else "FAILED"
    elapsed = round(time.perf_counter() - t0, 4)

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": {
            "valid": controls_valid,
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
            "details": {
                "stage_am": am_res["stage_am"]["controls"],
                "stage_an": {
                    "koan_control_refrains": an_res["stage_an"]["koan_control_refrains"],
                    "shuffled_negative_refrains": an_res["stage_an"]["refrain_ngrams"][
                        "shuffled_negative_control"
                    ]["refrain_count"],
                },
            },
        },
        "trials": total_trials,
        "best_score": best_score,
        "threshold": Z_THRESHOLD,
        "hits": hits,
        "findings": {
            "stage_am": am_res["stage_am"],
            "stage_an": an_res["stage_an"],
        },
        "elapsed_sec": elapsed,
    }
    common.write_report(STAGE_ID, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage AM and Stage AN statistical tests.")
    parser.add_argument("--quick", action="store_true", help="Reduced Monte Carlo / permutation counts.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = run(quick=args.quick)
    am = rep["findings"]["stage_am"]
    an = rep["findings"]["stage_an"]
    print(
        f"[{STAGE_ID}] status={rep['status']} valid={rep['controls']['valid']} "
        f"AM_max_z={am['max_z']} AM_min_p={am['min_p']:.4f} "
        f"LP2_mean_wl={an['lp2_mean_word_len']} LP1_mean_wl={an['lp1_mean_word_len']} "
        f"koan_refrains={an['koan_control_refrains']} LP2_refrains={an['refrain_ngrams']['lp2_full']['refrain_count']} "
        f"elapsed={rep['elapsed_sec']}s"
    )
    return 0 if rep["controls"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

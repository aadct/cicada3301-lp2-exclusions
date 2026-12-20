"""Stage BG: Classical Family Tails from MASTER_TRACKER.md (T8).

Covers all five open classical tails:
  1. Stage W — slipping random tabulas (5 raw-byte keys, eps in {0.01, 0.03, 0.05})
  2. Stage Z — n=5 open offsets, n=6..8 block tails, & homophonic codebook MI/spectral detector
  3. Stage AA — w=3..5 keyless sliding-context tails & mixed (p, c)-contexts
  4. Stage AK — dedicated line x 18 adjudication (N_POS >= 100, N_NULL >= 2000) & L=41..120
  5. Stage V — 431 open hex + 210,568 open uniform A-Z Quagmire triples in C++/OpenMP
               with joint unigram + off-diagonal lag-1 + lag-2 transition LLR

No pytest, no scipy. Does NOT modify round2_common.py, stage_ba_*, or Round 1 files.
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_ROOT = PROJECT_ROOT / "upstream"
for _p in (str(PROJECT_ROOT), str(UPSTREAM_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lp2_attack.common import (
    ALL_LP2_SEGMENTS,
    load_lp_context,
    validate_report_schema,
    write_report,
)
from lp2_attack import round2_common as rc

N_RUNES = 29
STAGE_ID = "stage_bg_classical_tails"
REPORT_PATH = PROJECT_ROOT / "results" / f"{STAGE_ID}.json"
CPP_PATH = PROJECT_ROOT / "lp2_attack" / "stage_bg_engine.cpp"
SO_PATH = PROJECT_ROOT / "lp2_attack" / "libstage_bg.so"
KEEP_DEFAULT = 0.19
SEED_DEFAULT = 3301
STAGE_W_CLASSINGS = ("hint raw", "hint-reversed raw", "page_17.bin raw", "page_21.bin raw", "page_43.bin raw")
STAGE_AK_UNITS = ("section", "paragraph", "clause", "line", "page", "stretch")

_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    rc.compile_shared_lib(CPP_PATH, SO_PATH, extra_flags=("-Wall", "-Wextra", "-Werror"))
    lib = ctypes.CDLL(str(SO_PATH))

    i32_p = ctypes.POINTER(ctypes.c_int32)
    f64_p = ctypes.POINTER(ctypes.c_double)

    lib.score_slipping_tabula_c.argtypes = [
        i32_p, ctypes.c_int, i32_p, ctypes.c_int, f64_p,
        ctypes.c_double, ctypes.c_int,
        f64_p, i32_p, f64_p, f64_p, f64_p, f64_p, f64_p,
    ]
    lib.score_slipping_tabula_c.restype = ctypes.c_int

    lib.stage_ak_coinc_sweep_c.argtypes = [
        i32_p, ctypes.c_int, i32_p, ctypes.c_int,
        i32_p, i32_p, ctypes.c_int, i32_p, ctypes.c_int,
        f64_p, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
        f64_p, f64_p, f64_p, f64_p,
    ]
    lib.stage_ak_coinc_sweep_c.restype = ctypes.c_int

    lib.stage_ak_line18_adj_c.argtypes = [
        i32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, ctypes.c_int, f64_p, i32_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        f64_p, f64_p,
    ]
    lib.stage_ak_line18_adj_c.restype = ctypes.c_int

    lib.stage_v_eval_single_c.argtypes = [
        i32_p, i32_p, i32_p,
        f64_p, f64_p, f64_p, f64_p,
        f64_p, f64_p, f64_p,
        f64_p, f64_p, f64_p, f64_p, i32_p, i32_p,
    ]
    lib.stage_v_eval_single_c.restype = ctypes.c_int

    lib.stage_v_quagmire_sweep_c.argtypes = [
        i32_p, ctypes.c_int,
        f64_p, f64_p, f64_p, f64_p,
        f64_p, f64_p, f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int,
        i32_p, i32_p, i32_p, i32_p,
        f64_p, f64_p, f64_p, f64_p, f64_p,
        i32_p, i32_p, i32_p, i32_p, i32_p,
        f64_p, f64_p, f64_p, f64_p,
    ]
    lib.stage_v_quagmire_sweep_c.restype = ctypes.c_int

    _LIB_CACHE = lib
    return lib


def _c_i32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _c_f64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _get_lp2_sections(ctx: dict[str, Any]) -> tuple[list[list[int]], list[int]]:
    corpus = ctx["corpus"]
    secs = [list(corpus.segment_runes(s)) for s in ALL_LP2_SEGMENTS]
    sizes = [len(s) for s in secs]
    if sum(sizes) != len(ctx["lp2_all_runes"]):
        raise ValueError(f"LP2 section sum {sum(sizes)} != {len(ctx['lp2_all_runes'])}")
    return secs, sizes


def _get_plain_pools(ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return LP1 and full Emerson (no Gutenberg header/footer) plaintext rune pools."""
    lp1 = [r for w in ctx["plain_words"] for r in w]
    emerson_path = UPSTREAM_ROOT / "data" / "corpora" / "emerson_essays.txt"
    if emerson_path.is_file():
        text = emerson_path.read_text(encoding="utf-8", errors="ignore")
        start_idx = text.find("*** START OF")
        if start_idx != -1:
            nl = text.find("\n", start_idx)
            if nl != -1:
                text = text[nl + 1:]
        end_idx = text.find("*** END OF")
        if end_idx != -1:
            text = text[:end_idx]
        em = rc.text_to_runeglish_tokens(text, include_spaces=False)
    else:
        em = list(lp1)
    if len(em) < 13000:
        em = (em * (13000 // max(1, len(em)) + 2))[:20000]
    # Build non-repeating word-shuffled LP1 pool matching upstream control_text
    rng_pool = random.Random(SEED_DEFAULT + 17)
    plain_words = [list(w) for w in ctx["plain_words"]]
    lp1_long: list[int] = []
    while len(lp1_long) < 20000:
        shuffled_words = list(plain_words)
        rng_pool.shuffle(shuffled_words)
        for w in shuffled_words:
            lp1_long.extend(w)
    return {
        "L": np.asarray(lp1_long, dtype=np.int32),
        "E": np.asarray(em, dtype=np.int32),
        "L_raw": np.asarray(lp1, dtype=np.int32),
    }


def _anti_doublet_np(stream: np.ndarray, rng: np.random.Generator, keep: float = KEEP_DEFAULT) -> np.ndarray:
    """Sequential anti-doublet rule matching upstream run_stage_z.anti_doublet."""
    out = stream.astype(np.int64, copy=True)
    n = len(out)
    for i in range(1, n):
        if out[i] == out[i - 1] and rng.random() >= keep:
            out[i] = int(rng.integers(N_RUNES))
    return out


def _anti_doublet_sections(
    flat: np.ndarray, sizes: list[int], rng: np.random.Generator, keep: float = KEEP_DEFAULT
) -> list[np.ndarray]:
    out = []
    pos = 0
    for sz in sizes:
        out.append(_anti_doublet_np(flat[pos:pos + sz], rng, keep=keep))
        pos += sz
    return out


def _build_layout_units(ctx: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Build exact Stage AK layout unit arrays matching upstream run_stage_ak.build_layout."""
    pos_data = rc.get_lp2_rune_positions(ctx)
    runes = np.asarray(pos_data["rune"], dtype=np.int32)
    seg = np.asarray(pos_data["segment"], dtype=np.int32)
    n = len(runes)

    # Exact segment sizes & within-segment positions
    seg_sizes: list[int] = []
    seg_pos = np.zeros(n, dtype=np.int32)
    for s in ALL_LP2_SEGMENTS:
        idx = np.flatnonzero(seg == s)
        seg_sizes.append(int(len(idx)))
        seg_pos[idx] = np.arange(len(idx), dtype=np.int32)

    def factorize_cols(*cols: np.ndarray) -> np.ndarray:
        _, ids = np.unique(np.stack(cols, axis=1), axis=0, return_inverse=True)
        return ids.ravel().astype(np.int32)

    doublet_second = np.r_[False, (runes[1:] == runes[:-1]) & (seg_pos[1:] > 0)]
    stretch = (np.cumsum(doublet_second | (seg_pos == 0)) - 1).astype(np.int32)

    units_dict = {
        "section": factorize_cols(seg),
        "paragraph": factorize_cols(seg, np.asarray(pos_data["paragraph"], dtype=np.int32)),
        "clause": factorize_cols(seg, np.asarray(pos_data["clause"], dtype=np.int32)),
        "line": factorize_cols(seg, np.asarray(pos_data["line"], dtype=np.int32)),
        "page": factorize_cols(seg, np.asarray(pos_data["book_page"], dtype=np.int32)),
        "stretch": stretch,
    }
    unit_matrix = np.stack([units_dict[u] for u in STAGE_AK_UNITS], axis=0).astype(np.int32)
    unit_max_ids = np.asarray([int(units_dict[u].max()) + 1 for u in STAGE_AK_UNITS], dtype=np.int32)
    return runes, unit_matrix, unit_max_ids, seg_pos, seg_sizes


# ============================================================================
# Public Export 1: score_slipping_tabula (Stage W)
# ============================================================================
def score_slipping_tabula(
    cipher: list[int] | np.ndarray,
    key_bytes: list[int] | np.ndarray,
    q: list[float] | np.ndarray,
    eps: float = 0.03,
    max_slip: int = 24,
) -> dict[str, Any]:
    """Score a cipher against a byte-indexed random tabula with possible monotonic slip.

    Uses the exact symmetric Dirichlet-multinomial (DM) emission model from upstream
    Stage S/W (alpha = (1 - I_q) / (29 * I_q - 1)) inside libstage_bg.so, averaging
    likelihood ratios over constant shifts [0..max_slip] and (when eps > 0) a conservative
    2-parameter (initial shift, drift rate) bank so E[LR] = 1 under flat uniform nulls.
    """
    c_arr = np.ascontiguousarray(cipher, dtype=np.int32)
    k_arr = np.ascontiguousarray(key_bytes, dtype=np.int32)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    if c_arr.size == 0 or k_arr.size == 0:
        raise ValueError("cipher and key_bytes must be non-empty")
    if q_arr.size != N_RUNES:
        raise ValueError(f"q must have length {N_RUNES}, got {q_arr.size}")

    lib = _get_lib()
    out_log_lr = ctypes.c_double(0.0)
    out_best_slip = ctypes.c_int32(0)
    out_zero_lr = ctypes.c_double(0.0)
    out_best_const_lr = ctypes.c_double(0.0)
    out_obs_coinc = ctypes.c_double(0.0)
    out_exp_coinc = ctypes.c_double(0.0)
    out_best_drift = ctypes.c_double(0.0)

    rc_code = lib.score_slipping_tabula_c(
        _c_i32(c_arr), int(c_arr.size),
        _c_i32(k_arr), int(k_arr.size),
        _c_f64(q_arr), float(eps), int(max_slip),
        ctypes.byref(out_log_lr),
        ctypes.byref(out_best_slip),
        ctypes.byref(out_zero_lr),
        ctypes.byref(out_best_const_lr),
        ctypes.byref(out_obs_coinc),
        ctypes.byref(out_exp_coinc),
        ctypes.byref(out_best_drift),
    )
    if rc_code != 0:
        raise ValueError(f"score_slipping_tabula_c failed with code {rc_code}")

    return {
        "log_lr": float(out_log_lr.value),
        "best_slip": int(out_best_slip.value),
        "best_drift": float(out_best_drift.value),
        "zero_slip_log_lr": float(out_zero_lr.value),
        "best_const_log_lr": float(out_best_const_lr.value),
        "observed_coincidences": float(out_obs_coinc.value),
        "expected_coincidences": float(out_exp_coinc.value),
        "eps": float(eps),
        "max_slip": int(max_slip),
        "n": int(c_arr.size),
        "key_len": int(k_arr.size),
    }


def _slipping_tabula_info_bound(n: int, k_alph: int, q: np.ndarray, eps: float) -> dict[str, Any]:
    """Exact oracle KL divergence vs Bernoulli(eps) slip-path entropy (Shannon bound)."""
    i_q = float(np.sum(q ** 2))
    p0 = 1.0 / N_RUNES
    pairs = n * (n - 1) / (2.0 * max(1, k_alph))
    kl_pair = i_q * math.log(i_q / p0) + (1.0 - i_q) * math.log((1.0 - i_q) / (1.0 - p0))
    e_kl_oracle = pairs * kl_pair
    if eps <= 0.0 or eps >= 1.0:
        h_slip = 0.0
    else:
        h_slip = n * (-eps * math.log(eps) - (1.0 - eps) * math.log(1.0 - eps))
    return {
        "n": int(n),
        "k_alph": int(k_alph),
        "eps": float(eps),
        "expected_same_key_pairs": round(pairs, 2),
        "expected_oracle_kl_nats": round(e_kl_oracle, 2),
        "slip_path_entropy_nats": round(h_slip, 2),
        "kl_to_entropy_ratio": round(e_kl_oracle / h_slip, 3) if h_slip > 0 else None,
        "identifiable_regime": bool(eps == 0.0 or e_kl_oracle >= h_slip),
    }


def _run_stage_w_slipping(ctx: dict[str, Any], quick: bool = False) -> dict[str, Any]:
    """Stage W: all 5 raw-byte keys under slipping random tabulas (eps in {0.01, 0.03, 0.05})."""
    from tools.run_stage_s import PLAIN as STAGE_S_PLAIN, family as stage_s_family

    lp2 = np.asarray(ctx["lp2_all_runes"], dtype=np.int32)
    q = np.asarray(ctx["q"], dtype=np.float64)
    full_fam = stage_s_family(STAGE_S_PLAIN)
    eps_grid = (0.01, 0.03, 0.05)

    # Planted controls:
    #  (a) In-step 256-row random tabula at LP2 length (n=12956) and 29-row at n=1500
    #  (b) True Bernoulli random-walk slipping tabulas in identifiable regimes:
    #      - n=12956, |K|=256, eps=0.01 (KL/H=4.09)
    #      - n=12956, |K|=256, eps=0.03 (KL/H=1.70)
    #      - n=1500,  |K|=29,  eps=0.03 (KL/H=1.74)
    #  (c) Flat uniform nulls matched to each regime
    rng = random.Random(SEED_DEFAULT + 101)
    plain_full = ([r for w in ctx["plain_words"] for r in w] * 5)[: len(lp2)]
    kb_256 = [rng.randrange(256) for _ in range(len(lp2) + 1200)]
    tab_256 = []
    for _ in range(256):
        perm = list(range(N_RUNES))
        rng.shuffle(perm)
        tab_256.append(perm)
    c_instep_lp2 = [tab_256[kb_256[i]][p] for i, p in enumerate(plain_full)]
    res_instep_lp2 = score_slipping_tabula(c_instep_lp2, kb_256[: len(lp2)], q, eps=0.0, max_slip=24)

    def _gen_slip_cipher(plain_seq: list[int], kb_seq: list[int], tabs: list[list[int]], eps_val: float) -> list[int]:
        out: list[int] = []
        kp = 0
        for p in plain_seq:
            if eps_val > 0.0 and rng.random() < eps_val and kp + 1 < len(kb_seq):
                kp += 1
            out.append(tabs[kb_seq[kp]][p])
            kp += 1
        return out

    ms_01 = max(24, int(round(len(lp2) * 0.01 * 1.25)) + 32)
    ms_03 = max(24, int(round(len(lp2) * 0.03 * 1.25)) + 32)
    c_slip_256_01 = _gen_slip_cipher(plain_full, kb_256, tab_256, 0.01)
    res_slip_256_01 = score_slipping_tabula(c_slip_256_01, kb_256[: len(lp2)], q, eps=0.01, max_slip=ms_01)
    c_slip_256_03 = _gen_slip_cipher(plain_full, kb_256, tab_256, 0.03)
    res_slip_256_03 = score_slipping_tabula(c_slip_256_03, kb_256[: len(lp2)], q, eps=0.03, max_slip=ms_03)

    flat_lp2 = [rng.randrange(N_RUNES) for _ in range(len(lp2))]
    res_flat_lp2 = score_slipping_tabula(flat_lp2, kb_256[: len(lp2)], q, eps=0.03, max_slip=ms_03)

    # 29-row random tabula (identifiable even at n=1500 with eps=0.03)
    plain_1500 = plain_full[:1500]
    kb_29 = [rng.randrange(29) for _ in range(2000)]
    tab_29 = []
    for _ in range(29):
        perm = list(range(N_RUNES))
        rng.shuffle(perm)
        tab_29.append(perm)
    c_slip_29_instep = [tab_29[kb_29[i]][p] for i, p in enumerate(plain_1500)]
    res_29_instep = score_slipping_tabula(c_slip_29_instep, kb_29[:1500], q, eps=0.0, max_slip=24)
    c_slip_29_03 = _gen_slip_cipher(plain_1500, kb_29, tab_29, 0.03)
    res_29_slip03 = score_slipping_tabula(c_slip_29_03, kb_29[:1500], q, eps=0.03, max_slip=80)
    c_flat_1500 = [rng.randrange(N_RUNES) for _ in range(1500)]
    res_flat_1500 = score_slipping_tabula(c_flat_1500, kb_29[:1500], q, eps=0.03, max_slip=80)

    # Check exact LP2 scores for all 5 Stage W keys across eps in {0.0, 0.01, 0.03, 0.05}
    # Use unclipped max_slip scaled to expected cumulative slip for eps > 0.
    trials = 0
    results: list[dict[str, Any]] = []
    best_lp2_lr = -1e30
    best_entry: dict[str, Any] | None = None
    keys_to_scan = STAGE_W_CLASSINGS[:2] if quick else STAGE_W_CLASSINGS
    for name in keys_to_scan:
        key_bytes, _, _ = full_fam[name]
        k_arr = np.asarray(key_bytes, dtype=np.int32)
        for eps in (0.0, *eps_grid):
            ms = 24 if eps == 0.0 else max(24, int(round(len(lp2) * eps * 1.25)) + 32)
            res = score_slipping_tabula(lp2, k_arr, q, eps=eps, max_slip=ms)
            trials += 1
            entry = {
                "key": name,
                "eps": eps,
                "max_slip": ms,
                "log_lr": round(res["log_lr"], 4),
                "zero_slip_log_lr": round(res["zero_slip_log_lr"], 4),
                "best_const_log_lr": round(res["best_const_log_lr"], 4),
                "best_slip": res["best_slip"],
                "best_drift": res["best_drift"],
                "observed_coinc": res["observed_coincidences"],
                "expected_coinc": round(res["expected_coincidences"], 2),
                "verdict": "HIT" if res["log_lr"] >= 30.0 else "EXCLUDED",
            }
            results.append(entry)
            if res["log_lr"] > best_lp2_lr:
                best_lp2_lr = res["log_lr"]
                best_entry = entry

    # Exact information-theoretic bounds
    info_bounds = [
        _slipping_tabula_info_bound(1500, 256, q, 0.03),
        _slipping_tabula_info_bound(1500, 256, q, 0.0),
        _slipping_tabula_info_bound(1500, 29, q, 0.03),
        _slipping_tabula_info_bound(len(lp2), 256, q, 0.01),
        _slipping_tabula_info_bound(len(lp2), 256, q, 0.03),
        _slipping_tabula_info_bound(len(lp2), 256, q, 0.05),
    ]

    pos_ok = bool(
        res_instep_lp2["log_lr"] >= 30.0
        and res_slip_256_01["log_lr"] >= 30.0
        and res_slip_256_03["log_lr"] >= 30.0
        and res_29_instep["log_lr"] >= 30.0
        and res_29_slip03["log_lr"] >= 30.0
    )
    neg_ok = bool(res_flat_lp2["log_lr"] < 10.0 and res_flat_1500["log_lr"] < 10.0)

    return {
        "controls_passed": bool(pos_ok and neg_ok),
        "positive_controls": {
            "instep_256_lp2_len_log_lr": round(res_instep_lp2["log_lr"], 4),
            "slip_256_lp2_eps01_log_lr": round(res_slip_256_01["log_lr"], 4),
            "slip_256_lp2_eps03_log_lr": round(res_slip_256_03["log_lr"], 4),
            "instep_29_n1500_log_lr": round(res_29_instep["log_lr"], 4),
            "slip_29_n1500_eps03_log_lr": round(res_29_slip03["log_lr"], 4),
        },
        "negative_controls": {
            "flat_256_lp2_len_log_lr": round(res_flat_lp2["log_lr"], 4),
            "flat_29_n1500_log_lr": round(res_flat_1500["log_lr"], 4),
        },
        "info_theoretic_bounds": info_bounds,
        "eps_grid": list(eps_grid),
        "keys_scanned": list(keys_to_scan),
        "trials": trials,
        "best_log_lr": round(best_lp2_lr, 4),
        "best_entry": best_entry,
        "threshold": 30.0,
        "results": results,
    }


# ============================================================================
# Public Export 2: test_homophonic_codebook (Stage Z)
# ============================================================================
def _homophonic_raw_stats(arr: np.ndarray) -> dict[str, float]:
    """Compute anti-doublet-immune spectral/MI statistics for homophonic detection."""
    n = int(arr.size)
    # 1. Off-diagonal lag-1 mutual information (immune to diagonal doublet deficit)
    m1 = np.bincount(arr[:-1] * N_RUNES + arr[1:], minlength=N_RUNES * N_RUNES).reshape(N_RUNES, N_RUNES).astype(np.float64)
    np.fill_diagonal(m1, 0.0)
    tot1 = float(m1.sum())
    if tot1 > 0:
        p1 = m1 / tot1
        r1 = p1.sum(axis=1, keepdims=True)
        c1 = p1.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            mi1 = float(np.where((m1 > 0) & (r1 * c1 > 0), p1 * np.log(p1 / (r1 * c1)), 0.0).sum())
        e1 = (r1 @ c1) * tot1
        zmat = np.where(e1 > 1.0, (m1 - e1) / np.sqrt(np.maximum(e1, 1.0)), 0.0)
        np.fill_diagonal(zmat, 0.0)
        sv1 = float(np.linalg.svd(zmat, compute_uv=False)[0])
    else:
        mi1, sv1 = 0.0, 0.0

    # 2. Lag-2 mutual information (unaffected by lag-1 anti-doublet rule)
    if n > 2:
        m2 = np.bincount(arr[:-2] * N_RUNES + arr[2:], minlength=N_RUNES * N_RUNES).reshape(N_RUNES, N_RUNES).astype(np.float64)
        tot2 = float(m2.sum())
        p2 = m2 / max(tot2, 1.0)
        r2 = p2.sum(axis=1, keepdims=True)
        c2 = p2.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            mi2 = float(np.where((m2 > 0) & (r2 * c2 > 0), p2 * np.log(p2 / (r2 * c2)), 0.0).sum())
        e2 = (r2 @ c2) * tot2
        zmat2 = np.where(e2 > 1.0, (m2 - e2) / np.sqrt(np.maximum(e2, 1.0)), 0.0)
        sv2 = float(np.linalg.svd(zmat2, compute_uv=False)[0])
    else:
        mi2, sv2 = 0.0, 0.0

    # 3. Unigram chi2 (diagnostic only; homophonic codes may flatten unigram)
    cnt = np.bincount(arr, minlength=N_RUNES).astype(np.float64)
    exp = n / float(N_RUNES)
    uni_chi2 = float(((cnt - exp) ** 2 / max(exp, 1e-12)).sum())
    doublets = int(np.count_nonzero(arr[1:] == arr[:-1]))
    return {
        "mi1_off": mi1,
        "mi2": mi2,
        "sv1_off": sv1,
        "sv2": sv2,
        "unigram_chi2": uni_chi2,
        "doublets": doublets,
    }


def test_homophonic_codebook(
    runes: list[int] | np.ndarray,
    n_null: int = 200,
    seed: int = SEED_DEFAULT,
) -> dict[str, Any]:
    """Spectral & mutual-information detector for homophonic substitution codebooks.

    Calibrates against an exact unigram- and doublet-matched anti-doublet null so LP2's
    measured doublet deficit (86 / 12,955) produces z ≈ 0 instead of false positives.
    Combines lag-2 MI (unaffected by lag-1 anti-doublet), off-diagonal lag-1 MI, and
    the leading singular value of the standardized lag-2 transition matrix.
    """
    arr = np.ascontiguousarray(runes, dtype=np.int64)
    n = int(arr.size)
    if n < 10:
        raise ValueError("runes must have length >= 10")
    if n_null < 10:
        raise ValueError("n_null must be >= 10")

    obs = _homophonic_raw_stats(arr)
    # Match empirical unigram and doublet rate in the null
    cnt = np.bincount(arr, minlength=N_RUNES).astype(np.float64)
    freq = cnt / float(n)
    ioc = float(np.sum(freq ** 2))
    obs_dbl_rate = obs["doublets"] / float(max(1, n - 1))
    keep_est = float(np.clip(obs_dbl_rate / max(ioc, 1e-9), 0.0, 1.0))

    rng = np.random.default_rng(seed)
    null_mi1 = np.empty(n_null, dtype=np.float64)
    null_mi2 = np.empty(n_null, dtype=np.float64)
    null_sv1 = np.empty(n_null, dtype=np.float64)
    null_sv2 = np.empty(n_null, dtype=np.float64)

    for i in range(n_null):
        raw = rng.choice(N_RUNES, size=n, p=freq)
        if keep_est < 0.999:
            raw = _anti_doublet_np(raw, rng, keep=keep_est)
        st = _homophonic_raw_stats(raw)
        null_mi1[i] = st["mi1_off"]
        null_mi2[i] = st["mi2"]
        null_sv1[i] = st["sv1_off"]
        null_sv2[i] = st["sv2"]

    def _z(val: float, sample: np.ndarray) -> tuple[float, float, float]:
        mu = float(sample.mean())
        sd = float(sample.std(ddof=1)) if sample.size > 1 else 1.0
        return (val - mu) / max(sd, 1e-9), mu, sd

    z_mi1, mu_mi1, sd_mi1 = _z(obs["mi1_off"], null_mi1)
    z_mi2, mu_mi2, sd_mi2 = _z(obs["mi2"], null_mi2)
    z_sv1, mu_sv1, sd_sv1 = _z(obs["sv1_off"], null_sv1)
    z_sv2, mu_sv2, sd_sv2 = _z(obs["sv2"], null_sv2)

    # Composite Stouffer z across off-diagonal lag-1 MI and lag-2 MI
    z_combined = (z_mi1 + z_mi2) / math.sqrt(2.0)
    z_primary = max(z_combined, z_mi2, z_sv1)

    return {
        "n": n,
        "n_null": int(n_null),
        "keep_est": round(keep_est, 4),
        "z": round(float(z_primary), 4),
        "z_combined_mi": round(float(z_combined), 4),
        "z_mi1_off": round(float(z_mi1), 4),
        "z_mi2": round(float(z_mi2), 4),
        "z_sv1_off": round(float(z_sv1), 4),
        "z_sv2": round(float(z_sv2), 4),
        "obs": {k: round(float(v), 6) if isinstance(v, float) else int(v) for k, v in obs.items()},
        "null": {
            "mi1_off_mean": round(mu_mi1, 6), "mi1_off_sd": round(sd_mi1, 6),
            "mi2_mean": round(mu_mi2, 6), "mi2_sd": round(sd_mi2, 6),
            "sv1_off_mean": round(mu_sv1, 4), "sv1_off_sd": round(sd_sv1, 4),
            "sv2_mean": round(mu_sv2, 4), "sv2_sd": round(sd_sv2, 4),
        },
        "fires": bool(z_primary >= 5.0),
    }


# ============================================================================
# Public Export 3: test_stage_z_tails (n=5 open offsets, n=6..8, homophonic)
# ============================================================================
def _block_pairs(stream: np.ndarray, n_block: int, offset: int) -> int:
    t = (int(stream.size) - offset) // n_block
    if t <= 1:
        return 0
    blk = stream[offset:offset + n_block * t].reshape(t, n_block).astype(np.int64)
    weights = N_RUNES ** np.arange(n_block - 1, -1, -1, dtype=np.int64)
    codes = blk @ weights
    _, counts = np.unique(codes, return_counts=True)
    return int(np.sum(counts * (counts - 1) // 2))


def _p_equal_block(n_block: int, keep: float = KEEP_DEFAULT) -> float:
    """Exact probability that two independent anti-doublet blocks of length n_block agree."""
    p_dbl = (keep + (1.0 - keep) / N_RUNES) / N_RUNES
    return ((p_dbl * p_dbl + (1.0 - p_dbl) ** 2 / (N_RUNES - 1)) ** (n_block - 1)) / N_RUNES


def _encipher_block_bijection_1d(
    stream: np.ndarray,
    n_block: int,
    a_true: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a fresh random injective n_block-block bijection at alignment offset a_true."""
    m = int(stream.size)
    out = rng.integers(0, N_RUNES, size=m, dtype=np.int64)
    t = (m - a_true) // n_block
    if t <= 0:
        return out
    body = stream[a_true:a_true + n_block * t].reshape(t, n_block).astype(np.int64)
    weights = N_RUNES ** np.arange(n_block - 1, -1, -1, dtype=np.int64)
    codes = body @ weights
    uniq_codes, inv = np.unique(codes, return_inverse=True)
    k = int(uniq_codes.size)
    space = int(N_RUNES ** n_block)
    if k > space:
        raise ValueError(f"{k} distinct blocks exceed 29^{n_block}={space}")
    used: set[int] = set()
    mapped = np.empty(k, dtype=np.int64)
    i = 0
    while i < k:
        batch = k if i == 0 else max(1, (k - i) * 2)
        for v_np in rng.integers(0, space, size=batch, dtype=np.int64):
            v = int(v_np)
            if v not in used:
                used.add(v)
                mapped[i] = v
                i += 1
                if i == k:
                    break
    digits = np.empty((k, n_block), dtype=np.int64)
    tmp = mapped.copy()
    for col in range(n_block - 1, -1, -1):
        digits[:, col] = tmp % N_RUNES
        tmp //= N_RUNES
    out[a_true:a_true + n_block * t] = digits[inv].reshape(-1)
    return out


def test_stage_z_tails(ctx: dict[str, Any] | None = None, quick: bool = False) -> dict[str, Any]:
    """Stage Z tails: n=5 open offsets, n=6..8 pooled & per-offset, homophonic detector."""
    if ctx is None:
        ctx = load_lp_context()
    secs, sizes = _get_lp2_sections(ctx)
    sec_arrs = [np.asarray(s, dtype=np.int64) for s in secs]
    lp2_cont = np.asarray(ctx["lp2_all_runes"], dtype=np.int64)
    freq = np.bincount(lp2_cont, minlength=N_RUNES).astype(np.float64) / float(len(lp2_cont))
    pools = _get_plain_pools(ctx)

    n_null = 200 if quick else 1000
    n_pos = 20 if quick else 60
    rng = np.random.default_rng(SEED_DEFAULT + 202)

    # Exact K_LP2 for n=5 (focus on open offsets 0,1,3,4 + pooled) and n=6,7,8 (all offsets + pooled)
    n5_open_offsets = (0, 1, 3, 4)
    n5_all: dict[str, Any] = {}
    n5_pooled_sec_obs = 0
    for a in range(5):
        k_sec = sum(_block_pairs(s, 5, a) for s in sec_arrs)
        k_cont = _block_pairs(lp2_cont, 5, a)
        n5_pooled_sec_obs += k_sec
        n5_all[f"offset_{a}"] = {
            "K_sec": k_sec,
            "K_cont": k_cont,
            "was_open_sec": a in n5_open_offsets,
        }

    # Null calibration for n=5 pooled sec & n=6..8 pooled sec/cont
    null_n5_pooled_sec = np.zeros(n_null, dtype=np.int64)
    null_pooled_sec = {nb: np.zeros(n_null, dtype=np.int64) for nb in (6, 7, 8)}
    null_pooled_cont = {nb: np.zeros(n_null, dtype=np.int64) for nb in (6, 7, 8)}
    for d in range(n_null):
        raw = rng.choice(N_RUNES, size=len(lp2_cont), p=freq)
        s_list = _anti_doublet_sections(raw, sizes, rng, keep=KEEP_DEFAULT)
        c_arr = np.concatenate(s_list)
        null_n5_pooled_sec[d] = sum(_block_pairs(s, 5, a) for a in range(5) for s in s_list)
        for nb in (6, 7, 8):
            null_pooled_sec[nb][d] = sum(_block_pairs(s, nb, a) for a in range(nb) for s in s_list)
            null_pooled_cont[nb][d] = sum(_block_pairs(c_arr, nb, a) for a in range(nb))

    # Positive controls for pooled n=5..8: genuine random injective n-block bijection
    # at a single chosen alignment offset a_true (per section for sec, contiguous stream
    # for cont), followed by anti-doublet (keep=0.19), matching upstream run_stage_z.encipher.
    pos_pooled_sec: dict[int, dict[str, list[int]]] = {nb: {"E": [], "L": []} for nb in (5, 6, 7, 8)}
    pos_pooled_cont: dict[int, dict[str, list[int]]] = {nb: {"E": [], "L": []} for nb in (6, 7, 8)}
    cuts = np.cumsum(sizes)[:-1]
    for src_name in ("E", "L"):
        pool = pools[src_name].astype(np.int64)
        max_st = max(1, len(pool) - len(lp2_cont))
        for _ in range(n_pos):
            st = int(rng.integers(max_st))
            seg_plain = pool[st:st + len(lp2_cont)]
            plain_secs = np.split(seg_plain, cuts)
            for nb in (5, 6, 7, 8):
                a_true_s = int(rng.integers(nb))
                enc_secs = [
                    _anti_doublet_np(_encipher_block_bijection_1d(ps, nb, a_true_s, rng), rng, keep=KEEP_DEFAULT)
                    for ps in plain_secs
                ]
                pos_pooled_sec[nb][src_name].append(
                    sum(_block_pairs(s, nb, a) for a in range(nb) for s in enc_secs)
                )
                if nb >= 6:
                    a_true_c = int(rng.integers(nb))
                    enc_cont_raw = _encipher_block_bijection_1d(seg_plain, nb, a_true_c, rng)
                    enc_cont_secs = _anti_doublet_sections(enc_cont_raw, sizes, rng, keep=KEEP_DEFAULT)
                    enc_cont = np.concatenate(enc_cont_secs)
                    pos_pooled_cont[nb][src_name].append(
                        sum(_block_pairs(enc_cont, nb, a) for a in range(nb))
                    )

    n5_mu = float(null_n5_pooled_sec.mean())
    n5_sd = float(null_n5_pooled_sec.std(ddof=1))
    n5_max = int(null_n5_pooled_sec.max())
    n5_pooled_report = {
        "K_LP2_pooled_sec": n5_pooled_sec_obs,
        "null_mean": round(n5_mu, 4),
        "null_sd": round(n5_sd, 4),
        "null_max": n5_max,
        "z": round((n5_pooled_sec_obs - n5_mu) / max(n5_sd, 1.0), 4),
        "pos_E_mean": round(float(np.mean(pos_pooled_sec[5]["E"])), 2),
        "pos_E_min": int(np.min(pos_pooled_sec[5]["E"])),
        "pos_L_mean": round(float(np.mean(pos_pooled_sec[5]["L"])), 2),
        "pos_L_min": int(np.min(pos_pooled_sec[5]["L"])),
        "verdict": (
            "PASS" if n5_pooled_sec_obs > n5_max and (n5_pooled_sec_obs - n5_mu) / max(n5_sd, 1.0) >= 6.0
            else ("EXCLUDED" if min(pos_pooled_sec[5]["E"]) > n5_max and min(pos_pooled_sec[5]["L"]) > n5_max and n5_pooled_sec_obs < min(np.mean(pos_pooled_sec[5]["E"]), np.mean(pos_pooled_sec[5]["L"])) * 0.2 else "UNTESTABLE")
        ),
    }

    n68_report: dict[str, Any] = {}
    for nb in (6, 7, 8):
        k_sec_offsets = [sum(_block_pairs(s, nb, a) for s in sec_arrs) for a in range(nb)]
        k_cont_offsets = [_block_pairs(lp2_cont, nb, a) for a in range(nb)]
        k_sec_pool = int(sum(k_sec_offsets))
        k_cont_pool = int(sum(k_cont_offsets))
        mu_s, sd_s, mx_s = float(null_pooled_sec[nb].mean()), float(null_pooled_sec[nb].std(ddof=1)), int(null_pooled_sec[nb].max())
        mu_c, sd_c, mx_c = float(null_pooled_cont[nb].mean()), float(null_pooled_cont[nb].std(ddof=1)), int(null_pooled_cont[nb].max())
        z_s = (k_sec_pool - mu_s) / max(sd_s, 1.0)
        z_c = (k_cont_pool - mu_c) / max(sd_c, 1.0)
        p_eq = _p_equal_block(nb, KEEP_DEFAULT)
        ps_e_min, ps_l_min = int(np.min(pos_pooled_sec[nb]["E"])), int(np.min(pos_pooled_sec[nb]["L"]))
        pc_e_min, pc_l_min = int(np.min(pos_pooled_cont[nb]["E"])), int(np.min(pos_pooled_cont[nb]["L"]))
        n68_report[f"n_{nb}"] = {
            "K_sec_offsets": k_sec_offsets,
            "K_cont_offsets": k_cont_offsets,
            "K_sec_pooled": k_sec_pool,
            "K_cont_pooled": k_cont_pool,
            "null_sec_pooled": {"mean": round(mu_s, 4), "sd": round(sd_s, 4), "max": mx_s},
            "null_cont_pooled": {"mean": round(mu_c, 4), "sd": round(sd_c, 4), "max": mx_c},
            "pos_sec_E_mean": round(float(np.mean(pos_pooled_sec[nb]["E"])), 2),
            "pos_sec_E_min": ps_e_min,
            "pos_sec_L_mean": round(float(np.mean(pos_pooled_sec[nb]["L"])), 2),
            "pos_sec_L_min": ps_l_min,
            "pos_cont_E_mean": round(float(np.mean(pos_pooled_cont[nb]["E"])), 2),
            "pos_cont_E_min": pc_e_min,
            "pos_cont_L_mean": round(float(np.mean(pos_pooled_cont[nb]["L"])), 2),
            "pos_cont_L_min": pc_l_min,
            "analytic_p_equal": p_eq,
            "verdict_sec": (
                "PASS" if k_sec_pool > mx_s and z_s >= 6.0
                else ("EXCLUDED" if k_sec_pool <= mx_s and ps_e_min > mx_s and ps_l_min > mx_s else "UNTESTABLE")
            ),
            "verdict_cont": (
                "PASS" if k_cont_pool > mx_c and z_c >= 6.0
                else ("EXCLUDED" if k_cont_pool <= mx_c and pc_e_min > mx_c and pc_l_min > mx_c else "UNTESTABLE")
            ),
        }

    # Homophonic codebook detector on LP2 + controls
    homo_n_null = 100 if quick else 200
    homo_lp2 = test_homophonic_codebook(lp2_cont, n_null=homo_n_null, seed=SEED_DEFAULT)

    # Planted homophonic controls
    r_ctrl = random.Random(42)
    plain_ctrl = ([r for w in ctx["plain_words"] for r in w] * 5)[: len(lp2_cont)]
    homo_2to1 = [((2 * p + r_ctrl.randrange(2)) % N_RUNES) for p in plain_ctrl]
    perm_h = list(range(N_RUNES))
    r_ctrl.shuffle(perm_h)
    homo_rand = [perm_h[(2 * p + r_ctrl.randrange(2)) % N_RUNES] for p in plain_ctrl]
    rand_key = [r_ctrl.randrange(N_RUNES) for _ in range(len(lp2_cont) + 1000)]
    flat_ctrl = rc.sim_keyskip(plain_ctrl, rand_key, seed=77)["cipher"]

    homo_pos_2to1 = test_homophonic_codebook(homo_2to1, n_null=homo_n_null, seed=SEED_DEFAULT)
    homo_pos_rand = test_homophonic_codebook(homo_rand, n_null=homo_n_null, seed=SEED_DEFAULT)
    homo_neg_flat = test_homophonic_codebook(flat_ctrl, n_null=homo_n_null, seed=SEED_DEFAULT)

    # Per-segment homophonic check on testable segments
    homo_segments: dict[str, Any] = {}
    for s in ALL_LP2_SEGMENTS:
        seg_runes = list(ctx["corpus"].segment_runes(s))
        if len(seg_runes) >= 100:
            hs = test_homophonic_codebook(seg_runes, n_null=50 if quick else 100, seed=SEED_DEFAULT + s)
            homo_segments[f"seg_{s}"] = {"n": len(seg_runes), "z": hs["z"], "fires": hs["fires"]}

    controls_ok = bool(
        homo_pos_2to1["z"] >= 5.0
        and homo_pos_rand["z"] >= 5.0
        and homo_neg_flat["z"] < 4.0
    )

    return {
        "controls_passed": controls_ok,
        "trials": n_null + 2 * n_pos + homo_n_null * 4,
        "n5_offsets": n5_all,
        "n5_pooled_sec": n5_pooled_report,
        "n6_to_n8_tails": n68_report,
        "homophonic_lp2": homo_lp2,
        "homophonic_segments": homo_segments,
        "homophonic_controls": {
            "pos_2to1_z": homo_pos_2to1["z"],
            "pos_rand_2to1_z": homo_pos_rand["z"],
            "neg_flat_z": homo_neg_flat["z"],
        },
        "best_z": max(homo_lp2["z"], n5_pooled_report["z"]),
    }


# ============================================================================
# Public Export 4: test_stage_aa_tails (w=3..5 & mixed (p, c)-contexts)
# ============================================================================
def _separated_ngram_pairs(stream: np.ndarray, n_gram: int) -> int:
    if int(stream.size) < n_gram:
        return 0
    w = np.lib.stride_tricks.sliding_window_view(stream.astype(np.int64), n_gram)
    codes = w @ (N_RUNES ** np.arange(n_gram - 1, -1, -1, dtype=np.int64))
    _, cnt = np.unique(codes, return_counts=True)
    total = int(np.sum(cnt * (cnt - 1) // 2))
    for d in range(1, n_gram):
        total -= int(np.count_nonzero(codes[d:] == codes[:-d]))
    return total


def _encipher_mixed_pc(
    plain: np.ndarray,
    p_lags: tuple[int, ...],
    c_lags: tuple[int, ...],
    rng: np.random.Generator,
    keep: float = KEEP_DEFAULT,
) -> np.ndarray:
    """Encipher c_i = sigma_ctx(p_i) with mixed (p_{i-a}, c_{i-b}) context + anti-doublet."""
    n = int(plain.size)
    out = np.empty(n, dtype=np.int64)
    tables: dict[tuple[int, ...], np.ndarray] = {}
    max_lag = max((*p_lags, *c_lags, 0))
    pad = N_RUNES
    for i in range(n):
        ctx_key = tuple(int(plain[i - a]) if i >= a else pad for a in p_lags) + tuple(
            int(out[i - b]) if i >= b else pad for b in c_lags
        )
        perm = tables.get(ctx_key)
        if perm is None:
            perm = rng.permutation(N_RUNES)
            tables[ctx_key] = perm
        c = int(perm[int(plain[i])])
        if i > 0 and c == int(out[i - 1]) and rng.random() >= keep:
            c = int(rng.integers(N_RUNES))
        out[i] = c
    _ = max_lag
    return out


def _context_lag_coinc(stream: np.ndarray, lags: tuple[int, ...]) -> int:
    """Stage AK-style coincidence K over cipher context tuple (c_{i-l1}, c_{i-l2}, ...)."""
    n = int(stream.size)
    top = max(lags)
    if n <= top:
        return 0
    codes = np.zeros(n - top, dtype=np.int64)
    for lag in lags:
        codes = codes * N_RUNES + stream[top - lag:n - lag]
    key = codes * N_RUNES + stream[top:n]
    _, cnt = np.unique(key, return_counts=True)
    return int(np.sum(cnt * (cnt - 1) // 2))


def test_stage_aa_tails(ctx: dict[str, Any] | None = None, quick: bool = False) -> dict[str, Any]:
    """Stage AA tails: w=3..5 keyless sliding-context ciphers & mixed (p, c)-contexts."""
    if ctx is None:
        ctx = load_lp_context()
    secs, sizes = _get_lp2_sections(ctx)
    sec_arrs = [np.asarray(s, dtype=np.int64) for s in secs]
    lp2_cont = np.asarray(ctx["lp2_all_runes"], dtype=np.int64)
    freq = np.bincount(lp2_cont, minlength=N_RUNES).astype(np.float64) / float(len(lp2_cont))
    pools = _get_plain_pools(ctx)

    n_null = 80 if quick else 300
    n_pos = 10 if quick else 30
    rng = np.random.default_rng(SEED_DEFAULT + 303)

    # 1. w=3..5 sliding-context separated n-gram pairs (n=3..5) on LP2 + null + controls
    ngrams = (3, 4, 5)
    lp2_k_sec = {ng: sum(_separated_ngram_pairs(s, ng) for s in sec_arrs) for ng in ngrams}
    lp2_k_cont = {ng: _separated_ngram_pairs(lp2_cont, ng) for ng in ngrams}

    # Mixed (p, c)-context ciphertext-slice statistics
    mixed_specs = (
        ("p1_c1", (1,), (1,)),
        ("p1_c2", (1,), (2,)),
        ("p2_c1", (2,), (1,)),
        ("p1_p2_c1", (1, 2), (1,)),
        ("p1_c1_c2", (1,), (1, 2)),
    )
    probe_lags = ((1,), (2,), (1, 2))
    lp2_probe_k = {str(lg): _context_lag_coinc(lp2_cont, lg) for lg in probe_lags}

    # Null calibration
    null_k_sec = {ng: np.zeros(n_null, dtype=np.int64) for ng in ngrams}
    null_k_cont = {ng: np.zeros(n_null, dtype=np.int64) for ng in ngrams}
    null_probe = {str(lg): np.zeros(n_null, dtype=np.int64) for lg in probe_lags}
    for d in range(n_null):
        raw = rng.choice(N_RUNES, size=len(lp2_cont), p=freq)
        s_list = _anti_doublet_sections(raw, sizes, rng, keep=KEEP_DEFAULT)
        c_arr = np.concatenate(s_list)
        for ng in ngrams:
            null_k_sec[ng][d] = sum(_separated_ngram_pairs(s, ng) for s in s_list)
            null_k_cont[ng][d] = _separated_ngram_pairs(c_arr, ng)
        for lg in probe_lags:
            null_probe[str(lg)][d] = _context_lag_coinc(c_arr, lg)

    # Planted w=3..5 controls (pure plaintext context p_{i-w..i-1})
    w_report: dict[str, Any] = {}
    w_sep_flags: dict[str, bool] = {}
    for w in (3, 4, 5):
        pos_k3_cont: dict[str, list[int]] = {"E": [], "L": []}
        pos_k4_cont: dict[str, list[int]] = {"E": [], "L": []}
        pos_k5_cont: dict[str, list[int]] = {"E": [], "L": []}
        for src in ("E", "L"):
            pool = pools[src].astype(np.int64)
            max_st = max(1, len(pool) - len(lp2_cont))
            for _ in range(n_pos):
                st = int(rng.integers(max_st))
                p = pool[st:st + len(lp2_cont)]
                c = _encipher_mixed_pc(p, tuple(range(1, w + 1)), (), rng, keep=KEEP_DEFAULT)
                pos_k3_cont[src].append(_separated_ngram_pairs(c, 3))
                pos_k4_cont[src].append(_separated_ngram_pairs(c, 4))
                pos_k5_cont[src].append(_separated_ngram_pairs(c, 5))
        n3_mu, n3_sd, n3_mx = float(null_k_cont[3].mean()), float(null_k_cont[3].std(ddof=1)), int(null_k_cont[3].max())
        n4_mu, n4_sd, n4_mx = float(null_k_cont[4].mean()), float(null_k_cont[4].std(ddof=1)), int(null_k_cont[4].max())
        n5_mu, n5_sd, n5_mx = float(null_k_cont[5].mean()), float(null_k_cont[5].std(ddof=1)), int(null_k_cont[5].max())
        sep_3 = min(pos_k3_cont["E"]) > n3_mx and min(pos_k3_cont["L"]) > n3_mx
        sep_4 = min(pos_k4_cont["E"]) > n4_mx and min(pos_k4_cont["L"]) > n4_mx
        sep_5 = min(pos_k5_cont["E"]) > n5_mx and min(pos_k5_cont["L"]) > n5_mx
        w_sep_flags[f"w_{w}"] = bool(sep_3 or sep_4 or sep_5)
        w_report[f"w_{w}"] = {
            "K3_cont": {"lp2": lp2_k_cont[3], "null_mean": round(n3_mu, 2), "null_sd": round(n3_sd, 2), "null_max": n3_mx,
                        "pos_E_mean": round(float(np.mean(pos_k3_cont["E"])), 2), "pos_L_mean": round(float(np.mean(pos_k3_cont["L"])), 2)},
            "K4_cont": {"lp2": lp2_k_cont[4], "null_mean": round(n4_mu, 2), "null_sd": round(n4_sd, 2), "null_max": n4_mx,
                        "pos_E_mean": round(float(np.mean(pos_k4_cont["E"])), 2), "pos_L_mean": round(float(np.mean(pos_k4_cont["L"])), 2)},
            "K5_cont": {"lp2": lp2_k_cont[5], "null_mean": round(n5_mu, 2), "null_sd": round(n5_sd, 2), "null_max": n5_mx,
                        "pos_E_mean": round(float(np.mean(pos_k5_cont["E"])), 2), "pos_L_mean": round(float(np.mean(pos_k5_cont["L"])), 2)},
            "controls_separate": w_sep_flags[f"w_{w}"],
            "verdict": (
                "EXCLUDED" if (
                    (lp2_k_cont[3] <= n3_mx and sep_3)
                    or (lp2_k_cont[4] <= n4_mx and sep_4)
                    or (lp2_k_cont[5] <= n5_mx and sep_5)
                ) else "UNTESTABLE"
            ),
        }

    # Mixed (p, c)-context planted controls + LP2 adjudication via best probe statistic
    mixed_report: dict[str, Any] = {}
    max_lp2_z = -1e9
    for name, p_lags, c_lags in mixed_specs:
        # Use LP1-based quick planted control to measure signal of each probe statistic
        pos_probe = {str(lg): [] for lg in probe_lags}
        pos_k3 = []
        pool = pools["L"].astype(np.int64)
        max_st = max(1, len(pool) - len(lp2_cont))
        n_mp = max(5, n_pos // 2)
        for _ in range(n_mp):
            st = int(rng.integers(max_st))
            p = pool[st:st + len(lp2_cont)]
            c = _encipher_mixed_pc(p, p_lags, c_lags, rng, keep=KEEP_DEFAULT)
            pos_k3.append(_separated_ngram_pairs(c, 3))
            for lg in probe_lags:
                pos_probe[str(lg)].append(_context_lag_coinc(c, lg))

        # Best discriminating probe by mean z
        best_probe_key = None
        best_pos_z = -1e9
        for lg in probe_lags:
            key = str(lg)
            mu = float(null_probe[key].mean())
            sd = float(null_probe[key].std(ddof=1))
            pz = (float(np.mean(pos_probe[key])) - mu) / max(sd, 1.0)
            if pz > best_pos_z:
                best_pos_z = pz
                best_probe_key = key

        mu_p = float(null_probe[best_probe_key].mean())
        sd_p = float(null_probe[best_probe_key].std(ddof=1))
        mx_p = int(null_probe[best_probe_key].max())
        lp2_val = lp2_probe_k[best_probe_key]
        lp2_z = (lp2_val - mu_p) / max(sd_p, 1.0)
        if lp2_z > max_lp2_z:
            max_lp2_z = lp2_z

        mixed_report[name] = {
            "p_lags": list(p_lags),
            "c_lags": list(c_lags),
            "best_probe_c_lags": best_probe_key,
            "lp2_probe_k": lp2_val,
            "null_mean": round(mu_p, 2),
            "null_sd": round(sd_p, 2),
            "null_max": mx_p,
            "lp2_z": round(lp2_z, 4),
            "pos_probe_mean": round(float(np.mean(pos_probe[best_probe_key])), 2),
            "pos_probe_mean_z": round(best_pos_z, 2),
            "pos_k3_mean": round(float(np.mean(pos_k3)), 2),
            "verdict": (
                "PASS" if lp2_val > mx_p and lp2_z >= 6.0
                else ("EXCLUDED" if best_pos_z >= 6.0 and lp2_z < best_pos_z - 4.0 else "UNTESTABLE")
            ),
        }

    # Check LP2 z on K3..K5 sec & cont
    stat_summary = {}
    for ng in ngrams:
        mu_s, sd_s, mx_s = float(null_k_sec[ng].mean()), float(null_k_sec[ng].std(ddof=1)), int(null_k_sec[ng].max())
        mu_c, sd_c, mx_c = float(null_k_cont[ng].mean()), float(null_k_cont[ng].std(ddof=1)), int(null_k_cont[ng].max())
        zs = (lp2_k_sec[ng] - mu_s) / max(sd_s, 1.0)
        zc = (lp2_k_cont[ng] - mu_c) / max(sd_c, 1.0)
        max_lp2_z = max(max_lp2_z, zs, zc)
        stat_summary[f"K_{ng}"] = {
            "sec": {"K_LP2": lp2_k_sec[ng], "null_mean": round(mu_s, 3), "null_sd": round(sd_s, 3), "null_max": mx_s, "z": round(zs, 4)},
            "cont": {"K_LP2": lp2_k_cont[ng], "null_mean": round(mu_c, 3), "null_sd": round(sd_c, 3), "null_max": mx_c, "z": round(zc, 4)},
        }

    w_controls_ok = all(w_sep_flags.values())
    mixed_controls_ok = all(m["pos_probe_mean_z"] >= 6.0 for m in mixed_report.values())
    controls_ok = bool(w_controls_ok and mixed_controls_ok)

    return {
        "controls_passed": controls_ok,
        "w_controls_passed": w_controls_ok,
        "mixed_controls_passed": mixed_controls_ok,
        "trials": n_null + n_pos * (2 * 3 + len(mixed_specs)),
        "lp2_k_stats": stat_summary,
        "widths_w3_to_w5": w_report,
        "mixed_pc_contexts": mixed_report,
        "max_lp2_z": round(float(max_lp2_z), 4),
    }


# ============================================================================
# Public Export 5: test_stage_ak_tails (line x 18 adjudication + L=41..120)
# ============================================================================
def test_stage_ak_tails(ctx: dict[str, Any] | None = None, quick: bool = False) -> dict[str, Any]:
    """Stage AK tails: dedicated line x 18 adjudication (N_POS>=100, N_NULL>=2000) & L=41..120."""
    if ctx is None:
        ctx = load_lp_context()
    lib = _get_lib()
    runes, unit_matrix, unit_max_ids, _seg_pos, seg_sizes = _build_layout_units(ctx)
    n = int(runes.size)
    seg_sizes_arr = np.asarray(seg_sizes, dtype=np.int32)
    freq = np.bincount(runes, minlength=N_RUNES).astype(np.float64) / float(n)
    pools = _get_plain_pools(ctx)

    # 1. Dedicated line x 18 adjudication (N_NULL >= 2000, N_POS >= 100 per SPEC)
    n_null_l18 = 2000 if quick else 3000
    n_pos_l18 = 100 if quick else 200
    line_idx = STAGE_AK_UNITS.index("line")
    line_ids = np.ascontiguousarray(unit_matrix[line_idx], dtype=np.int32)
    n_lines = int(unit_max_ids[line_idx])

    # Compute exact LP2 K for line x 18
    cls = line_ids.astype(np.int64) * 18 + (np.arange(n, dtype=np.int64) % 18)
    counts = np.bincount(cls * N_RUNES + runes.astype(np.int64))
    k_lp2_l18 = int((counts * (counts - 1) // 2).sum())

    # Run separate Emerson (E) and LP1 (L) positive adjudications in C++/OpenMP
    null_k = np.empty(n_null_l18, dtype=np.float64)
    pos_k_e = np.empty(n_pos_l18, dtype=np.float64)
    pos_k_l = np.empty(n_pos_l18, dtype=np.float64)

    rc1 = lib.stage_ak_line18_adj_c(
        _c_i32(line_ids), n, n_lines, 18,
        _c_i32(seg_sizes_arr), len(seg_sizes),
        _c_f64(freq), _c_i32(pools["E"]), int(pools["E"].size),
        KEEP_DEFAULT, n_null_l18, n_pos_l18, ctypes.c_uint64(SEED_DEFAULT + 404),
        _c_f64(null_k), _c_f64(pos_k_e),
    )
    rc2 = lib.stage_ak_line18_adj_c(
        _c_i32(line_ids), n, n_lines, 18,
        _c_i32(seg_sizes_arr), len(seg_sizes),
        _c_f64(freq), _c_i32(pools["L"]), int(pools["L"].size),
        KEEP_DEFAULT, 0, n_pos_l18, ctypes.c_uint64(SEED_DEFAULT + 405),
        _c_f64(np.empty(1, dtype=np.float64)), _c_f64(pos_k_l),
    )
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"stage_ak_line18_adj_c failed: {rc1}, {rc2}")

    mu0 = float(null_k.mean())
    sd0 = float(null_k.std(ddof=1))
    mx0 = float(null_k.max())
    z_l18 = (k_lp2_l18 - mu0) / max(sd0, 1e-9)
    p_null_ge = float(np.mean(null_k >= k_lp2_l18))

    def _pos_stats(pk: np.ndarray) -> dict[str, Any]:
        pm = float(pk.mean())
        ps = float(pk.std(ddof=1))
        fires = int(np.sum(((pk - mu0) / max(sd0, 1e-9) >= 5.0) & (pk > mx0)))
        margin_sd = (k_lp2_l18 - pm) / max(ps, 1e-9)
        return {
            "n_pos": int(pk.size),
            "pos_mean": round(pm, 3),
            "pos_sd": round(ps, 3),
            "pos_min": int(pk.min()),
            "pos_max": int(pk.max()),
            "pos_fires": fires,
            "lp2_margin_sd": round(margin_sd, 3),
            "excluded_at_5sd": bool(k_lp2_l18 <= pm - 5.0 * ps),
            "p_pos_le_lp2": round(float(np.mean(pk <= k_lp2_l18)), 6),
        }

    ps_e = _pos_stats(pos_k_e)
    ps_l = _pos_stats(pos_k_l)
    # Combined adjudication
    line18_status = (
        "FIRES" if (z_l18 >= 5.0 and k_lp2_l18 > mx0)
        else ("EXCLUDED" if ps_e["excluded_at_5sd"] and ps_l["excluded_at_5sd"] else "NOT_EXCLUDED_BORDERLINE")
    )

    # 2. Periods L = 41..120 across all 6 unit types (480 labels) in C++/OpenMP
    periods = np.arange(41, 121, dtype=np.int32)
    n_units = len(STAGE_AK_UNITS)
    n_periods = int(periods.size)
    n_null_p = 2000 if quick else 2500

    k_obs = np.empty(n_units * n_periods, dtype=np.float64)
    p_mu = np.empty(n_units * n_periods, dtype=np.float64)
    p_sd = np.empty(n_units * n_periods, dtype=np.float64)
    p_mx = np.empty(n_units * n_periods, dtype=np.float64)

    rc3 = lib.stage_ak_coinc_sweep_c(
        _c_i32(runes), n,
        _c_i32(seg_sizes_arr), len(seg_sizes),
        _c_i32(np.ascontiguousarray(unit_matrix)),
        _c_i32(unit_max_ids), n_units,
        _c_i32(periods), n_periods,
        _c_f64(freq), KEEP_DEFAULT, n_null_p, ctypes.c_uint64(SEED_DEFAULT + 406),
        _c_f64(k_obs), _c_f64(p_mu), _c_f64(p_sd), _c_f64(p_mx),
    )
    if rc3 != 0:
        raise RuntimeError(f"stage_ak_coinc_sweep_c failed: {rc3}")

    # Analyze all 480 labels
    fires_list: list[dict[str, Any]] = []
    top_labels: list[dict[str, Any]] = []
    by_unit: dict[str, Any] = {}
    max_z = -1e9
    n_with_pairs = 0

    for ui, uname in enumerate(STAGE_AK_UNITS):
        u_max_z = -1e9
        u_pairs = 0
        u_fires = 0
        for pi, L in enumerate(periods.tolist()):
            idx = ui * n_periods + pi
            ko = float(k_obs[idx])
            m0 = float(p_mu[idx])
            s0 = float(p_sd[idx])
            mx = float(p_mx[idx])
            if s0 > 0.0:
                n_with_pairs += 1
                u_pairs += 1
                z = (ko - m0) / s0
                fire = bool(z >= 5.0 and ko > mx)
                if fire:
                    u_fires += 1
                    fires_list.append({"unit": uname, "period": L, "K": int(ko), "null_mean": round(m0, 2), "null_sd": round(s0, 3), "null_max": int(mx), "z": round(z, 3)})
                if z > u_max_z:
                    u_max_z = z
                if z > max_z:
                    max_z = z
                top_labels.append({"unit": uname, "period": L, "K": int(ko), "null_mean": round(m0, 2), "null_sd": round(s0, 3), "null_max": int(mx), "z": round(z, 3)})
        by_unit[uname] = {
            "periods_with_pairs": u_pairs,
            "fires": u_fires,
            "max_z": round(u_max_z, 3) if u_pairs > 0 else None,
        }

    top_labels.sort(key=lambda x: x["z"], reverse=True)

    return {
        "controls_passed": bool(ps_e["pos_fires"] >= int(0.8 * n_pos_l18) and ps_l["pos_fires"] >= int(0.8 * n_pos_l18)),
        "trials": n_null_l18 + 2 * n_pos_l18 + n_null_p * n_units * n_periods,
        "line_x_18": {
            "K_LP2": k_lp2_l18,
            "n_null": n_null_l18,
            "null_mean": round(mu0, 3),
            "null_sd": round(sd0, 3),
            "null_max": int(mx0),
            "z": round(z_l18, 4),
            "p_null_ge_lp2": round(p_null_ge, 6),
            "pos_emerson": ps_e,
            "pos_lp1": ps_l,
            "status": line18_status,
        },
        "periods_41_to_120": {
            "n_labels_total": n_units * n_periods,
            "n_labels_with_pairs": n_with_pairs,
            "n_null_per_label": n_null_p,
            "fires_count": len(fires_list),
            "fires": fires_list,
            "max_z": round(float(max_z), 4) if n_with_pairs > 0 else 0.0,
            "by_unit": by_unit,
            "top_10": top_labels[:10],
        },
    }


# ============================================================================
# Public Export 6: test_stage_v_tails (431 open hex + 210,568 open A-Z)
# ============================================================================
def _bigram_joint(seq_list: list[np.ndarray], lag: int) -> np.ndarray:
    """Empirical 29x29 joint distribution at given lag within segments."""
    mat = np.zeros((N_RUNES, N_RUNES), dtype=np.float64)
    for s in seq_list:
        if int(s.size) > lag:
            idx = s[:-lag].astype(np.int64) * N_RUNES + s[lag:].astype(np.int64)
            mat += np.bincount(idx, minlength=N_RUNES * N_RUNES).reshape(N_RUNES, N_RUNES)
    total = float(mat.sum())
    if total > 0:
        mat /= total
    return mat


def _observed_counts_lag(seq_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    o0 = np.zeros(N_RUNES, dtype=np.float64)
    o1 = np.zeros((N_RUNES, N_RUNES), dtype=np.float64)
    o2 = np.zeros((N_RUNES, N_RUNES), dtype=np.float64)
    for s in seq_list:
        sa = s.astype(np.int64)
        o0 += np.bincount(sa, minlength=N_RUNES)
        if sa.size > 1:
            o1 += np.bincount(sa[:-1] * N_RUNES + sa[1:], minlength=N_RUNES * N_RUNES).reshape(N_RUNES, N_RUNES)
        if sa.size > 2:
            o2 += np.bincount(sa[:-2] * N_RUNES + sa[2:], minlength=N_RUNES * N_RUNES).reshape(N_RUNES, N_RUNES)
    np.fill_diagonal(o1, 0.0)
    return o0, o1, o2


def _stage_v_run_family(
    lib: ctypes.CDLL,
    alphabets: np.ndarray,
    names: list[str],
    q: np.ndarray,
    b: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    o0: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    uni_exclude: float = -10.0,
    joint_lead: float = 10.0,
    top_k: int = 10,
) -> dict[str, Any]:
    n_alph = int(alphabets.shape[0])
    out_total = ctypes.c_int32(0)
    out_open = ctypes.c_int32(0)
    out_excl = ctypes.c_int32(0)
    out_leads = ctypes.c_int32(0)
    out_max_uni = ctypes.c_double(0.0)
    out_max_joint = ctypes.c_double(0.0)
    out_id_uni = ctypes.c_double(0.0)
    out_id_joint = ctypes.c_double(0.0)
    out_sum_joint = ctypes.c_double(0.0)

    t_i1 = np.zeros(top_k, dtype=np.int32)
    t_i2 = np.zeros(top_k, dtype=np.int32)
    t_i3 = np.zeros(top_k, dtype=np.int32)
    t_m = np.zeros(top_k, dtype=np.int32)
    t_a = np.zeros(top_k, dtype=np.int32)
    t_u = np.zeros(top_k, dtype=np.float64)
    t_l1 = np.zeros(top_k, dtype=np.float64)
    t_l2 = np.zeros(top_k, dtype=np.float64)
    t_j = np.zeros(top_k, dtype=np.float64)

    n_ret = lib.stage_v_quagmire_sweep_c(
        _c_i32(alphabets), n_alph,
        _c_f64(q), _c_f64(b), _c_f64(b1), _c_f64(b2),
        _c_f64(o0), _c_f64(o1), _c_f64(o2),
        float(uni_exclude), float(joint_lead), int(top_k),
        ctypes.byref(out_total), ctypes.byref(out_open), ctypes.byref(out_excl), ctypes.byref(out_leads),
        ctypes.byref(out_max_uni), ctypes.byref(out_max_joint),
        ctypes.byref(out_id_uni), ctypes.byref(out_id_joint), ctypes.byref(out_sum_joint),
        _c_i32(t_i1), _c_i32(t_i2), _c_i32(t_i3), _c_i32(t_m), _c_i32(t_a),
        _c_f64(t_u), _c_f64(t_l1), _c_f64(t_l2), _c_f64(t_j),
    )
    if n_ret < 0:
        raise RuntimeError(f"stage_v_quagmire_sweep_c failed: {n_ret}")

    mode_names = ("sub", "add", "beaufort")
    top_triples = []
    for i in range(n_ret):
        top_triples.append({
            "pi1": names[int(t_i1[i])],
            "pi2": names[int(t_i2[i])],
            "pi3": names[int(t_i3[i])],
            "mode": mode_names[int(t_m[i])],
            "offset": int(t_a[i]),
            "uni_llr": round(float(t_u[i]), 4),
            "lag1_llr": round(float(t_l1[i]), 4),
            "lag2_llr": round(float(t_l2[i]), 4),
            "joint_llr": round(float(t_j[i]), 4),
        })

    # Always compute exact identity (id, id, id) joint LLR even if unigram-excluded
    id_uni_v, id_joint_v = ctypes.c_double(0.0), ctypes.c_double(0.0)
    id_l1_v, id_l2_v = ctypes.c_double(0.0), ctypes.c_double(0.0)
    id_m_v, id_a_v = ctypes.c_int32(0), ctypes.c_int32(0)
    id_perm = np.ascontiguousarray(alphabets[0], dtype=np.int32)
    lib.stage_v_eval_single_c(
        _c_i32(id_perm), _c_i32(id_perm), _c_i32(id_perm),
        _c_f64(q), _c_f64(b), _c_f64(b1), _c_f64(b2),
        _c_f64(o0), _c_f64(o1), _c_f64(o2),
        ctypes.byref(id_uni_v), ctypes.byref(id_joint_v),
        ctypes.byref(id_l1_v), ctypes.byref(id_l2_v),
        ctypes.byref(id_m_v), ctypes.byref(id_a_v),
    )

    open_cnt = int(out_open.value)
    return {
        "total_triples": int(out_total.value),
        "uni_excluded_count": int(out_excl.value),
        "open_count": open_cnt,
        "joint_leads_count": int(out_leads.value),
        "identity_uni_llr": round(float(out_id_uni.value), 4),
        "identity_joint_llr": round(float(id_joint_v.value), 4),
        "identity_lag1_llr": round(float(id_l1_v.value), 4),
        "identity_lag2_llr": round(float(id_l2_v.value), 4),
        "max_uni_llr": round(float(out_max_uni.value), 4),
        "max_joint_llr": round(float(out_max_joint.value), 4),
        "mean_open_joint_llr": round(float(out_sum_joint.value) / max(1, open_cnt), 4),
        "top_triples": top_triples,
    }


def test_stage_v_tails(ctx: dict[str, Any] | None = None, quick: bool = False) -> dict[str, Any]:
    """Stage V tails: exact 431 open hex + 210,568 open uniform A-Z Quagmire triples in C++/OpenMP."""
    _ = quick
    if ctx is None:
        ctx = load_lp_context()
    from tools.run_stage_v import alphabets as sv_alphabets, Q as SV_Q
    from tools.run_stage_u import families as su_families
    from tools.lpcore import quagmire as sv_quagmire

    lib = _get_lib()
    names, alph_raw = sv_alphabets()
    alph = np.ascontiguousarray(alph_raw, dtype=np.int32)
    q = np.ascontiguousarray(SV_Q, dtype=np.float64)
    fams = su_families()
    b_hex = np.ascontiguousarray(fams["hex digits"], dtype=np.float64)
    b_az = np.ascontiguousarray(fams["letters A-Z"], dtype=np.float64)

    # Plaintext lag-1 & lag-2 joint distributions from solved LP1 words
    lp1_words = [np.asarray(w, dtype=np.int64) for w in ctx["plain_words"]]
    lp1_stream = [np.concatenate(lp1_words)]
    b1 = np.ascontiguousarray(_bigram_joint(lp1_stream, lag=1), dtype=np.float64)
    b2 = np.ascontiguousarray(_bigram_joint(lp1_stream, lag=2), dtype=np.float64)

    # LP2 observed counts (exact 12,956 runes; O1/O2 within-segment matching Stage V)
    secs, _sizes = _get_lp2_sections(ctx)
    sec_arrs = [np.asarray(s, dtype=np.int64) for s in secs]
    o0, o1, o2 = _observed_counts_lag(sec_arrs)

    t0 = time.perf_counter()
    hex_res = _stage_v_run_family(lib, alph, names, q, b_hex, b1, b2, o0, o1, o2, uni_exclude=-10.0, joint_lead=10.0, top_k=10)
    az_res = _stage_v_run_family(lib, alph, names, q, b_az, b1, b2, o0, o1, o2, uni_exclude=-10.0, joint_lead=10.0, top_k=10)
    elapsed = time.perf_counter() - t0

    # Planted positive & flat negative controls on both families
    rng = random.Random(SEED_DEFAULT + 505)
    nrng = np.random.default_rng(SEED_DEFAULT + 505)
    plain_full = ([r for w in ctx["plain_words"] for r in w] * 5)[: len(ctx["lp2_all_runes"])]

    def _eval_ctrl(b_dist: np.ndarray, is_pos: bool, i1: int = 1, i2: int = 2, i3: int = 3) -> dict[str, float]:
        if is_pos:
            pi1 = list(alph[i1])
            pi2 = list(alph[i2])
            pi3 = list(alph[i3])
            kappa = [int(pi3[v]) for v in nrng.choice(N_RUNES, size=len(plain_full), p=b_dist)]
            c = sv_quagmire.encrypt(plain_full, kappa, pi1, pi2, keep=KEEP_DEFAULT, seed=rng.randrange(2**31))
        else:
            c = [rng.randrange(N_RUNES) for _ in range(len(plain_full))]
            pi1, pi2, pi3 = list(alph[i1]), list(alph[i2]), list(alph[i3])
        ca = [np.asarray(c, dtype=np.int64)]
        co0, co1, co2 = _observed_counts_lag(ca)
        bu, bj, bl1, bl2 = ctypes.c_double(0), ctypes.c_double(0), ctypes.c_double(0), ctypes.c_double(0)
        bm, ba = ctypes.c_int32(0), ctypes.c_int32(0)
        lib.stage_v_eval_single_c(
            _c_i32(np.asarray(pi1, dtype=np.int32)),
            _c_i32(np.asarray(pi2, dtype=np.int32)),
            _c_i32(np.asarray(pi3, dtype=np.int32)),
            _c_f64(q), _c_f64(b_dist), _c_f64(b1), _c_f64(b2),
            _c_f64(co0), _c_f64(co1), _c_f64(co2),
            ctypes.byref(bu), ctypes.byref(bj), ctypes.byref(bl1), ctypes.byref(bl2),
            ctypes.byref(bm), ctypes.byref(ba),
        )
        return {"uni_llr": round(float(bu.value), 3), "joint_llr": round(float(bj.value), 3), "lag1_llr": round(float(bl1.value), 3), "lag2_llr": round(float(bl2.value), 3)}

    hex_pos_ctrl = _eval_ctrl(b_hex, True)
    hex_neg_ctrl = _eval_ctrl(b_hex, False)
    az_pos_ctrl = _eval_ctrl(b_az, True)
    az_neg_ctrl = _eval_ctrl(b_az, False)

    counts_exact = bool(hex_res["open_count"] == 431 and az_res["open_count"] == 210568)
    ctrls_ok = bool(
        hex_pos_ctrl["joint_llr"] > 10.0
        and hex_neg_ctrl["joint_llr"] < 5.0
        and az_pos_ctrl["joint_llr"] > 5.0
        and az_neg_ctrl["joint_llr"] < 5.0
        and counts_exact
    )

    return {
        "controls_passed": ctrls_ok,
        "counts_exact_match": counts_exact,
        "open_hex_count": hex_res["open_count"],
        "open_az_count": az_res["open_count"],
        "trials": hex_res["open_count"] + az_res["open_count"],
        "elapsed_sec": round(elapsed, 3),
        "hex_digits": hex_res,
        "letters_az": az_res,
        "controls": {
            "hex_positive": hex_pos_ctrl,
            "hex_negative": hex_neg_ctrl,
            "az_positive": az_pos_ctrl,
            "az_negative": az_neg_ctrl,
        },
        "max_joint_llr": max(hex_res["max_joint_llr"], az_res["max_joint_llr"]),
    }


# ============================================================================
# Main Runner: run(quick=False)
# ============================================================================
def run(quick: bool = False) -> dict[str, Any]:
    """Run all 5 Stage BG classical tails and write results/stage_bg_classical_tails.json."""
    t0 = time.perf_counter()
    ctx = load_lp_context()

    w_res = _run_stage_w_slipping(ctx, quick=quick)
    z_res = test_stage_z_tails(ctx=ctx, quick=quick)
    aa_res = test_stage_aa_tails(ctx=ctx, quick=quick)
    ak_res = test_stage_ak_tails(ctx=ctx, quick=quick)
    v_res = test_stage_v_tails(ctx=ctx, quick=quick)

    all_pos = bool(
        w_res["controls_passed"]
        and z_res["controls_passed"]
        and aa_res["controls_passed"]
        and ak_res["controls_passed"]
        and v_res["controls_passed"]
    )
    all_neg = bool(
        w_res["negative_controls"]["flat_256_lp2_len_log_lr"] < 10.0
        and w_res["negative_controls"]["flat_29_n1500_log_lr"] < 10.0
        and z_res["homophonic_controls"]["neg_flat_z"] < 4.0
        and v_res["controls"]["hex_negative"]["joint_llr"] < 5.0
        and v_res["controls"]["az_negative"]["joint_llr"] < 5.0
    )

    # Check for genuine hits
    hits: list[dict[str, Any]] = []
    for entry in w_res["results"]:
        if entry["log_lr"] >= 30.0:
            hits.append({"family": "stage_w_slipping", "score": entry["log_lr"], "detail": entry})
    if z_res["n5_pooled_sec"]["verdict"] == "PASS":
        hits.append({"family": "stage_z_n5_pooled_sec", "score": z_res["n5_pooled_sec"]["z"], "detail": z_res["n5_pooled_sec"]})
    for nb_key, nb_entry in z_res["n6_to_n8_tails"].items():
        if nb_entry.get("verdict_sec") == "PASS":
            hits.append({"family": f"stage_z_{nb_key}_sec", "score": nb_entry["K_sec_pooled"], "detail": nb_entry})
        if nb_entry.get("verdict_cont") == "PASS":
            hits.append({"family": f"stage_z_{nb_key}_cont", "score": nb_entry["K_cont_pooled"], "detail": nb_entry})
    if z_res["homophonic_lp2"]["fires"]:
        hits.append({"family": "stage_z_homophonic", "score": z_res["homophonic_lp2"]["z"], "detail": z_res["homophonic_lp2"]})
    for m_name, m_entry in aa_res["mixed_pc_contexts"].items():
        if m_entry["verdict"] == "PASS":
            hits.append({"family": f"stage_aa_mixed_{m_name}", "score": m_entry["lp2_z"], "detail": m_entry})
    for k_name, k_entry in aa_res["lp2_k_stats"].items():
        for mode in ("sec", "cont"):
            st = k_entry[mode]
            if st["z"] >= 6.0 and st["K_LP2"] > st["null_max"]:
                hits.append({"family": f"stage_aa_{k_name}_{mode}", "score": st["z"], "detail": st})
    for f in ak_res["periods_41_to_120"]["fires"]:
        hits.append({"family": "stage_ak_period", "score": f["z"], "detail": f})
    if ak_res["line_x_18"]["status"] == "FIRES":
        hits.append({"family": "stage_ak_line18", "score": ak_res["line_x_18"]["z"], "detail": ak_res["line_x_18"]})
    if v_res["hex_digits"]["joint_leads_count"] > 0:
        hits.append({"family": "stage_v_hex", "score": v_res["hex_digits"]["max_joint_llr"], "detail": v_res["hex_digits"]["top_triples"][0]})
    if v_res["letters_az"]["joint_leads_count"] > 0:
        hits.append({"family": "stage_v_az", "score": v_res["letters_az"]["max_joint_llr"], "detail": v_res["letters_az"]["top_triples"][0]})

    total_trials = int(
        w_res["trials"]
        + z_res["trials"]
        + aa_res["trials"]
        + ak_res["trials"]
        + v_res["trials"]
    )
    best_score = float(max(
        w_res["best_log_lr"],
        z_res["best_z"],
        aa_res["max_lp2_z"],
        ak_res["line_x_18"]["z"],
        ak_res["periods_41_to_120"]["max_z"],
        v_res["max_joint_llr"],
    ))
    elapsed = time.perf_counter() - t0

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if hits else "COMPLETED",
        "controls": {
            "valid": bool(all_pos and all_neg),
            "positive_passed": all_pos,
            "negative_passed": all_neg,
            "details": {
                "stage_w_controls": w_res["controls_passed"],
                "stage_z_homophonic_controls": z_res["controls_passed"],
                "stage_aa_controls": aa_res["controls_passed"],
                "stage_ak_line18_controls": ak_res["controls_passed"],
                "stage_v_controls": v_res["controls_passed"],
                "stage_v_counts_exact": v_res["counts_exact_match"],
            },
        },
        "trials": total_trials,
        "best_score": round(best_score, 4),
        "threshold": 10.0,
        "hits": hits,
        "findings": {
            "stage_w_slipping_tabulas": w_res,
            "stage_z_blocks_homophonic": z_res,
            "stage_aa_contexts_mixed": aa_res,
            "stage_ak_line18_periods": ak_res,
            "stage_v_quagmire_tails": v_res,
        },
        "elapsed_sec": round(elapsed, 3),
    }
    validate_report_schema(report)
    if not quick:
        write_report(STAGE_ID, report)
    return report


if __name__ == "__main__":
    import json
    is_quick = "--quick" in sys.argv
    rep = run(quick=is_quick)
    print(json.dumps({
        "stage": rep["stage"],
        "status": rep["status"],
        "controls": rep["controls"],
        "trials": rep["trials"],
        "best_score": rep["best_score"],
        "hits_count": len(rep["hits"]),
        "elapsed_sec": rep["elapsed_sec"],
        "open_hex_count": rep["findings"]["stage_v_quagmire_tails"]["open_hex_count"],
        "open_az_count": rep["findings"]["stage_v_quagmire_tails"]["open_az_count"],
        "line_x_18_status": rep["findings"]["stage_ak_line18_periods"]["line_x_18"]["status"],
        "homophonic_lp2_z": rep["findings"]["stage_z_blocks_homophonic"]["homophonic_lp2"]["z"],
    }, indent=2))

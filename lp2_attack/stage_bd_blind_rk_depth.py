"""Stage BD — Direction 4: Blind running-key decoding (C23) and key reuse in depth (C26).

Uses the compiled C++/OpenMP shared library `libstage_bd.so` built from `stage_bd_engine.cpp`:
  - `c23_beam_decode`: Pair-LM beam decoder with Runeglish word trie & sparse 5-gram key LM
    for modes `none`, `keyskip`, and `v_delete` (`mode="sub"` means `c = (p + k) % 29`).
  - `c26_depth_scan`: 3-stage drift-tolerant depth finder:
      Stage 1: Exact per-rune banded Forward HMM (`exp(ll_cond)`) over offsets `[-14, +14]`.
      Stage 2a: Zero-pruning exact Pair-Bigram Forward HMM Bayes Factor ranking.
      Stage 2b: Exact Pair-Bigram Forward-Backward alignment -> non-overfitting Pair-LM5 scorer
                with joint fixed-window localization (no free skip overfitting).
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "upstream")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lp2_attack import round2_common as rc  # noqa: E402
from lp2_attack.common import (  # noqa: E402
    ALL_LP2_SEGMENTS,
    PROJECT_ROOT,
    RESULTS_DIR,
    TESTABLE_SEGMENTS,
    UPSTREAM_DIR,
    load_lp_context,
    score_english_words,
    validate_report_schema,
    write_report,
)
from tools.lpcore.gematria import ALTERNATE_SPELLINGS, indices_to_latin  # noqa: E402

STAGE_ID = "stage_bd_blind_rk_depth"
CPP_PATH = Path(__file__).resolve().parent / "stage_bd_engine.cpp"
SO_PATH = Path(__file__).resolve().parent / "libstage_bd.so"

_MODE_MAP = {"none": 0, "keyskip": 1, "v_delete": 2}
_SIGN_MAP = {"sub": 0, "add": 1, "beaufort": 2}
_N = 29

# Default calibrated thresholds (re-verified dynamically in run() on 20 reuse-free books per regime)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "none": 13.79,
    "none_dual": 14.2015,
    "keyskip": 10.4149,
    "keyskip_dual": 10.4149,
    "v_delete": 10.4149,
}

_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if not SO_PATH.is_file() or SO_PATH.stat().st_mtime < CPP_PATH.stat().st_mtime:
        rc.compile_shared_lib(CPP_PATH, SO_PATH, extra_flags=("-O3", "-std=c++17", "-fopenmp"))
    lib = ctypes.CDLL(str(SO_PATH))
    lib.c23_beam_decode.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.c23_beam_decode.restype = ctypes.c_int

    lib.c26_depth_scan.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c26_depth_scan.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def _build_flat_lm4_from_table(
    table: dict[str, Any],
    weights: Sequence[float] = (0.05, 0.15, 0.30, 0.50),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten a read-only `round2_common.build_rune_lm` sub-table into contiguous float32 1..4-gram arrays."""
    v = int(table["vocab_size"])
    counts = table["counts"]
    pt = table["prefix_totals"]
    p1 = np.asarray(table["unigram_probs"], dtype=np.float64)
    lp1 = np.log(np.maximum(p1, 1e-12)).astype(np.float32)

    w_raw = tuple(float(w) for w in weights)
    if len(w_raw) < 4:
        pad = [0.05, 0.15, 0.30, 0.50]
        for i, val in enumerate(w_raw):
            pad[i] = val
        w0, w1, w2, w3 = (x / sum(pad) for x in pad)
    else:
        ws = sum(w_raw[:4])
        w0, w1, w2, w3 = (x / ws for x in w_raw[:4])

    smooth = (0.0, 0.10, 0.05, 0.02)

    # 2-gram (normalized over w0+w1)
    p2 = np.broadcast_to(p1, (v, v)).copy()
    w01 = max(1e-9, w0 + w1)
    for (c0,), denom in pt[2].items():
        if denom > 0:
            row = np.full(v, smooth[1], dtype=np.float64)
            for s in range(v):
                cnt = counts[2].get((c0, s), 0)
                if cnt:
                    row[s] += cnt
            p2[c0] = (w0 / w01) * p1 + (w1 / w01) * (row / (denom + smooth[1] * v))
    lp2 = np.log(np.maximum(p2, 1e-12)).astype(np.float32)

    # 3-gram (base3 holds unnormalized w0+w1+w2 mass)
    w012 = max(1e-9, w0 + w1 + w2)
    base3 = np.broadcast_to(w012 * p1, (v, v, v)).copy()
    for c1 in range(v):
        d2 = pt[2].get((c1,), 0)
        if d2 > 0:
            row2 = np.array([counts[2].get((c1, s), 0) + smooth[1] for s in range(v)], dtype=np.float64) / (
                d2 + smooth[1] * v
            )
            base3[:, c1, :] += w1 * (row2 - p1)
    for (c0, c1), denom in pt[3].items():
        if denom > 0:
            row3 = np.array([counts[3].get((c0, c1, s), 0) + smooth[2] for s in range(v)], dtype=np.float64) / (
                denom + smooth[2] * v
            )
            base3[c0, c1, :] += w2 * (row3 - p1)
    lp3 = np.log(np.maximum(base3 / w012, 1e-12)).astype(np.float32)

    # 4-gram
    p4 = np.broadcast_to(base3[None, :, :, :] + w3 * p1[None, None, None, :], (v, v, v, v)).copy()
    for (c0, c1, c2), denom in pt[4].items():
        if denom > 0:
            row4 = np.full(v, smooth[3], dtype=np.float64)
            for s in range(v):
                cnt = counts[4].get((c0, c1, c2, s), 0)
                if cnt:
                    row4[s] += cnt
            p4[c0, c1, c2] += w3 * (row4 / (denom + smooth[3] * v) - p1)
    lp4 = np.log(np.maximum(p4, 1e-12)).astype(np.float32)

    return (
        np.ascontiguousarray(lp1, dtype=np.float32),
        np.ascontiguousarray(lp2, dtype=np.float32),
        np.ascontiguousarray(lp3, dtype=np.float32),
        np.ascontiguousarray(lp4, dtype=np.float32),
    )


def _build_lm5_from_tokens(un_tokens: Sequence[int], un_lp4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build sparse 5-gram unspaced LM interpolated with 4-gram backoff."""
    p4_arr = np.exp(un_lp4.astype(np.float64))
    counts5: Counter[tuple[int, ...]] = Counter()
    pref4: Counter[tuple[int, ...]] = Counter()
    n = len(un_tokens)
    for i in range(4, n):
        g = (un_tokens[i - 4], un_tokens[i - 3], un_tokens[i - 2], un_tokens[i - 1], un_tokens[i])
        counts5[g] += 1
        pref4[g[:4]] += 1

    active = [p for p, denom in pref4.items() if denom >= 2]
    p4_to_row = np.full(_N**4, -1, dtype=np.int32)
    row_lp5 = np.empty((len(active), _N), dtype=np.float32)
    alpha = 0.02
    w5 = 0.45
    for ri, p in enumerate(active):
        idx4 = ((p[0] * _N + p[1]) * _N + p[2]) * _N + p[3]
        p4_to_row[idx4] = ri
        denom = pref4[p]
        base = p4_arr[p[1], p[2], p[3]]
        cvec = np.array([counts5.get(p + (s,), 0) + alpha for s in range(_N)], dtype=np.float64) / (
            denom + alpha * _N
        )
        row_lp5[ri] = np.log(np.maximum((1.0 - w5) * base + w5 * cvec, 1e-12)).astype(np.float32)
    return (
        np.ascontiguousarray(p4_to_row, dtype=np.int32),
        np.ascontiguousarray(row_lp5, dtype=np.float32),
    )


def _build_word_trie(
    spaced_tokens: Sequence[int],
    wordlist_path: Path | None = None,
    max_wordlist: int = 40000,
    bonus_scale: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact Runeglish word trie strictly from held-out corpora and wordlist (NO LP1 plaintext)."""
    wc: Counter[tuple[int, ...]] = Counter()
    cur: list[int] = []
    for tok in spaced_tokens:
        if tok == rc.SPACE_TOKEN:
            if cur:
                wc[tuple(cur)] += 1
                cur = []
        elif 0 <= tok < _N:
            cur.append(tok)
    if cur:
        wc[tuple(cur)] += 1

    children: list[list[int]] = [[-1] * _N]
    is_word: list[int] = [0]
    bonus: list[float] = [0.0]

    def _insert(runes: Sequence[int], b: float) -> None:
        node = 0
        for r in runes:
            nxt = children[node][r]
            if nxt == -1:
                nxt = len(children)
                children[node][r] = nxt
                children.append([-1] * _N)
                is_word.append(0)
                bonus.append(0.0)
            node = nxt
        is_word[node] = 1
        if b > bonus[node]:
            bonus[node] = b

    for word, cnt in wc.items():
        if cnt >= 2 and 1 <= len(word) <= 14:
            _insert(word, bonus_scale + 0.35 * math.log1p(cnt))

    if wordlist_path is not None and wordlist_path.is_file():
        for idx, line in enumerate(wordlist_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if idx >= max_wordlist:
                break
            w = line.strip().upper()
            if not w or not w.isalpha() or len(w) > 14:
                continue
            runes = rc.text_to_runeglish_tokens(w, include_spaces=False)
            if 1 <= len(runes) <= 14:
                _insert(runes, bonus_scale * 0.6)

    return (
        np.ascontiguousarray(children, dtype=np.int32).reshape(-1),
        np.ascontiguousarray(is_word, dtype=np.int8),
        np.ascontiguousarray(bonus, dtype=np.float32),
    )


def _build_exact_diff_tables(un_tokens: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Build exact analytical unigram & 1st-order Markov LLR tables for d_t = (p1_t - p2_t) mod 29."""
    arr = np.asarray(un_tokens, dtype=np.int32)
    u = np.bincount(arr, minlength=_N).astype(np.float64)
    u /= max(1.0, u.sum())

    p_d0 = np.array([sum(u[i] * u[(i - d) % _N] for i in range(_N)) for d in range(_N)], dtype=np.float64)
    ll_uni = np.log(np.maximum(p_d0 * _N, 1e-12)).astype(np.float32)

    bg = np.full((_N, _N), 0.5, dtype=np.float64)
    np.add.at(bg, (arr[:-1], arr[1:]), 1.0)
    bg /= bg.sum(axis=1, keepdims=True)

    p_pair = np.zeros((_N, _N), dtype=np.float64)
    for p1 in range(_N):
        for p2 in range(_N):
            d0 = (p1 - p2) % _N
            m = np.outer(bg[p1], bg[p2]) * (u[p1] * u[p2])
            for d1 in range(_N):
                p_pair[d0, d1] += float(np.trace(np.roll(m, d1, axis=1)))
    p_pair /= max(1e-12, p_pair.sum())
    cond = p_pair / np.maximum(1e-12, p_pair.sum(axis=1, keepdims=True))
    ll_cond = np.log(np.maximum(cond * _N, 1e-12)).astype(np.float32)
    return (
        np.ascontiguousarray(ll_uni, dtype=np.float32),
        np.ascontiguousarray(ll_cond, dtype=np.float32),
    )


@lru_cache(maxsize=1)
def _get_default_resources() -> dict[str, Any]:
    """Build and cache held-out Runeglish 4-gram/5-gram LM tables, word trie, and Markov diff tables."""
    lm = rc.build_rune_lm(order=4)
    weights = tuple(lm["weights"])
    sp_lp1, sp_lp2, sp_lp3, sp_lp4 = _build_flat_lm4_from_table(lm["spaced"], weights=weights)
    un_lp1, un_lp2, un_lp3, un_lp4 = _build_flat_lm4_from_table(lm["unspaced"], weights=weights)

    spaced_toks = rc._heldout_corpora_tokens(include_spaces=True)
    un_toks = [t for t in spaced_toks if t != rc.SPACE_TOKEN]
    p4_to_row, row_lp5 = _build_lm5_from_tokens(un_toks, un_lp4)
    wordlist_path = UPSTREAM_DIR / "data" / "corpora" / "wordlist.txt"
    tr_next, tr_isw, tr_bon = _build_word_trie(spaced_toks, wordlist_path=wordlist_path)
    ll_uni, ll_cond = _build_exact_diff_tables(un_toks)
    return {
        "lm_id": id(lm),
        "sp_lp1": sp_lp1,
        "sp_lp2": sp_lp2,
        "sp_lp3": sp_lp3,
        "sp_lp4": sp_lp4,
        "un_lp1": un_lp1,
        "un_lp2": un_lp2,
        "un_lp3": un_lp3,
        "un_lp4": un_lp4,
        "p4_to_row": p4_to_row,
        "row_lp5": row_lp5,
        "tr_next": tr_next,
        "tr_isw": tr_isw,
        "tr_bon": tr_bon,
        "ll_uni": ll_uni,
        "ll_cond": ll_cond,
    }


def _build_disjoint_resources(exclude_corpus: str = "emerson_essays.txt") -> dict[str, Any]:
    """Build strictly disjoint LM4/LM5/trie excluding `exclude_corpus` for honest out-of-sample audit."""
    corpora_dir = UPSTREAM_DIR / "data" / "corpora"
    spaced: list[int] = []
    for fname in ("emerson_essays.txt", "self_reliance.txt", "liber_al_vel_legis.txt"):
        if fname == exclude_corpus:
            continue
        raw = (corpora_dir / fname).read_text(encoding="utf-8", errors="ignore")
        if spaced and spaced[-1] != rc.SPACE_TOKEN:
            spaced.append(rc.SPACE_TOKEN)
        spaced.extend(rc.text_to_runeglish_tokens(raw, include_spaces=True))
    un_toks = [t for t in spaced if t != rc.SPACE_TOKEN]
    weights = (0.05, 0.15, 0.30, 0.50)
    sp_tbl = rc._build_ngram_tables(spaced, order=4, vocab_size=rc.LM_VOCAB_SIZE)
    un_tbl = rc._build_ngram_tables(un_toks, order=4, vocab_size=_N)
    sp_lp1, sp_lp2, sp_lp3, sp_lp4 = _build_flat_lm4_from_table(sp_tbl, weights=weights)
    un_lp1, un_lp2, un_lp3, un_lp4 = _build_flat_lm4_from_table(un_tbl, weights=weights)
    p4_to_row, row_lp5 = _build_lm5_from_tokens(un_toks, un_lp4)
    tr_next, tr_isw, tr_bon = _build_word_trie(spaced, wordlist_path=None)
    return {
        "sp_lp1": sp_lp1,
        "sp_lp2": sp_lp2,
        "sp_lp3": sp_lp3,
        "sp_lp4": sp_lp4,
        "un_lp1": un_lp1,
        "un_lp2": un_lp2,
        "un_lp3": un_lp3,
        "un_lp4": un_lp4,
        "p4_to_row": p4_to_row,
        "row_lp5": row_lp5,
        "tr_next": tr_next,
        "tr_isw": tr_isw,
        "tr_bon": tr_bon,
    }


def _ptr_f32(arr: np.ndarray | None) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if arr is not None else None


def _ptr_i32(arr: np.ndarray | None) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr is not None else None


def _ptr_i8(arr: np.ndarray | None) -> Any:
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if arr is not None else None


def _blind_decode_with_resources(
    cipher: Sequence[int],
    word_ends: Sequence[bool | int] | None,
    res: dict[str, Any],
    mode: str,
    beam_width: int,
    sign: str,
    keep_prob: float,
    use_trie: bool = True,
    use_lm5: bool = True,
) -> dict[str, Any]:
    if mode not in _MODE_MAP:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(_MODE_MAP)}")
    if sign not in _SIGN_MAP:
        raise ValueError(f"Unknown sign {sign!r}; expected one of {sorted(_SIGN_MAP)}")
    c_list = [int(x) for x in cipher]
    if not c_list:
        raise ValueError("cipher must not be empty")
    if any(x < 0 or x >= _N for x in c_list):
        raise ValueError("cipher runes must be in 0..28")
    L = len(c_list)
    if word_ends is not None:
        we_list = [1 if bool(w) else 0 for w in word_ends]
        if len(we_list) < L:
            raise ValueError(f"word_ends length {len(we_list)} < cipher length {L}")
        we_arr = (ctypes.c_int * L)(*we_list[:L])
    else:
        we_arr = None

    lib = _get_lib()
    c_arr = (ctypes.c_int * L)(*c_list)
    out_p = (ctypes.c_int * L)()
    out_k = (ctypes.c_int * L)()
    out_sk = (ctypes.c_int * L)()
    out_sc = (ctypes.c_double * 3)()

    t0 = time.perf_counter()
    rc_code = lib.c23_beam_decode(
        c_arr,
        L,
        we_arr,
        _MODE_MAP[mode],
        _SIGN_MAP[sign],
        max(1, int(beam_width)),
        float(keep_prob),
        _ptr_f32(res["sp_lp1"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp2"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp3"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp4"]) if we_arr is not None else None,
        _ptr_f32(res["un_lp1"]),
        _ptr_f32(res["un_lp2"]),
        _ptr_f32(res["un_lp3"]),
        _ptr_f32(res["un_lp4"]),
        _ptr_i32(res["p4_to_row"]) if use_lm5 else None,
        _ptr_f32(res["row_lp5"]) if use_lm5 else None,
        _ptr_i32(res["tr_next"]) if (use_trie and we_arr is not None) else None,
        _ptr_i8(res["tr_isw"]) if (use_trie and we_arr is not None) else None,
        _ptr_f32(res["tr_bon"]) if (use_trie and we_arr is not None) else None,
        out_p,
        out_k,
        out_sk,
        out_sc,
    )
    dt = time.perf_counter() - t0
    if rc_code != 0:
        raise RuntimeError(f"c23_beam_decode failed with status {rc_code}")

    plain_idx = list(out_p)
    key_idx = list(out_k)
    skips = list(out_sk)
    if word_ends is not None:
        parts: list[str] = []
        for i, r in enumerate(plain_idx):
            parts.append(indices_to_latin([r]))
            if word_ends[i]:
                parts.append(" ")
        plain_text = "".join(parts).strip()
    else:
        plain_text = indices_to_latin(plain_idx)

    return {
        "plain_idx": plain_idx,
        "key_idx": key_idx,
        "skips": skips,
        "score": float(out_sc[0]),
        "plain_score": float(out_sc[1]),
        "key_score": float(out_sc[2]),
        "n_skips": sum(1 for s in skips if s >= 0),
        "mode": mode,
        "sign": sign,
        "plain_text": plain_text,
        "key_text": indices_to_latin(key_idx),
        "elapsed_sec": round(dt, 4),
    }


def blind_decode_running_key(
    cipher: Sequence[int],
    word_ends: Sequence[bool | int] | None = None,
    lm: dict[str, Any] | None = None,
    mode: str = "keyskip",
    beam_width: int = 512,
    sign: str = "sub",
) -> dict[str, Any]:
    """Blindly decode a running-key ciphertext using C++/OpenMP Pair-LM beam search.

    Sign convention:
      - `sign="sub"`: `c = (p + k) % 29` (decrypt `k = (c - p) % 29`).
      - `sign="add"`: `c = (p - k) % 29` (decrypt `k = (p - c) % 29`).
      - `sign="beaufort"`: `c = (k - p) % 29` (decrypt `k = (c + p) % 29`).
    """
    default_res = _get_default_resources()
    use_default_aux = True
    if lm is not None and id(lm) != default_res["lm_id"]:
        weights = tuple(lm["weights"])
        sp_lp1, sp_lp2, sp_lp3, sp_lp4 = _build_flat_lm4_from_table(lm["spaced"], weights=weights)
        un_lp1, un_lp2, un_lp3, un_lp4 = _build_flat_lm4_from_table(lm["unspaced"], weights=weights)
        res = {
            **default_res,
            "sp_lp1": sp_lp1,
            "sp_lp2": sp_lp2,
            "sp_lp3": sp_lp3,
            "sp_lp4": sp_lp4,
            "un_lp1": un_lp1,
            "un_lp2": un_lp2,
            "un_lp3": un_lp3,
            "un_lp4": un_lp4,
        }
        use_default_aux = False
    else:
        res = default_res
    kp = 0.187 if mode == "v_delete" else 0.193
    return _blind_decode_with_resources(
        cipher,
        word_ends,
        res,
        mode=mode,
        beam_width=beam_width,
        sign=sign,
        keep_prob=kp,
        use_trie=use_default_aux,
        use_lm5=use_default_aux,
    )


def _raw_depth_scan(
    cipher1: Sequence[int],
    cipher2: Sequence[int] | None,
    min_len: int,
    max_claims: int,
    mode: str,
    check_both_relations: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    """Run `c26_depth_scan` and return raw unfiltered candidate dicts plus elapsed seconds."""
    if mode not in _MODE_MAP:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(_MODE_MAP)}")
    c1 = [int(x) for x in cipher1]
    if any(x < 0 or x >= _N for x in c1):
        raise ValueError("cipher runes must be in 0..28")
    self_scan = 1 if cipher2 is None else 0
    c2 = c1 if self_scan else [int(x) for x in cipher2]  # type: ignore[union-attr]
    if not self_scan and any(x < 0 or x >= _N for x in c2):
        raise ValueError("cipher2 runes must be in 0..28")
    min_l = max(60, int(min_len))
    if len(c1) < min_l or len(c2) < min_l:
        return [], 0.0
    max_out = max(1, int(max_claims))

    res = _get_default_resources()
    lib = _get_lib()
    a1 = (ctypes.c_int * len(c1))(*c1)
    a2 = a1 if self_scan else (ctypes.c_int * len(c2))(*c2)
    oi = (ctypes.c_int * max_out)()
    oj = (ctypes.c_int * max_out)()
    ol = (ctypes.c_int * max_out)()
    os1 = (ctypes.c_double * max_out)()
    os2 = (ctypes.c_double * max_out)()
    orel = (ctypes.c_int * max_out)()

    t0 = time.perf_counter()
    n_written = lib.c26_depth_scan(
        a1,
        len(c1),
        a2,
        len(c2),
        self_scan,
        min_l,
        _MODE_MAP[mode],
        1 if check_both_relations else 0,
        _ptr_f32(res["ll_cond"]),
        _ptr_f32(res["ll_uni"]),
        _ptr_f32(res["un_lp1"]),
        _ptr_f32(res["un_lp2"]),
        _ptr_f32(res["un_lp3"]),
        _ptr_f32(res["un_lp4"]),
        _ptr_i32(res["p4_to_row"]),
        _ptr_f32(res["row_lp5"]),
        max_out,
        oi,
        oj,
        ol,
        os1,
        os2,
        orel,
    )
    dt = time.perf_counter() - t0
    if n_written < 0:
        raise RuntimeError(f"c26_depth_scan failed with status {n_written}")
    out: list[dict[str, Any]] = []
    for k in range(n_written):
        s2 = float(os2[k])
        out.append(
            {
                "i": int(oi[k]),
                "j": int(oj[k]),
                "length": int(ol[k]),
                "s1_score": round(float(os1[k]), 4),
                "s2_score": round(s2, 4),
                "score": round(s2, 4),
                "relation": int(orel[k]),
                "mode": mode,
            }
        )
    out.sort(key=lambda d: d["s2_score"], reverse=True)
    return out, dt


def find_depth(
    cipher: Sequence[int],
    word_ends: Sequence[bool | int] | None = None,
    min_len: int = 150,
    max_claims: int = 10,
    mode: str = "keyskip",
    threshold: float | None = None,
    cipher2: Sequence[int] | None = None,
    check_both_relations: bool = False,
) -> list[dict[str, Any]]:
    """Locate key-reuse stretches (depth) inside `cipher` (or between `cipher` and `cipher2`).

    Returns claims with `s2_score >= threshold` (calibrated default ensures `false_win_rate <= 0.05`
    on reuse-free 12,956-rune books).
    """
    _ = word_ends  # reserved for future word-boundary-aware scoring
    if threshold is None:
        if check_both_relations and mode == "keyskip":
            thr = DEFAULT_THRESHOLDS["keyskip_dual"]
        elif check_both_relations and mode == "none":
            thr = DEFAULT_THRESHOLDS["none_dual"]
        else:
            thr = DEFAULT_THRESHOLDS.get(mode, 9.80)
    else:
        thr = float(threshold)
    raw, _ = _raw_depth_scan(
        cipher,
        cipher2=cipher2,
        min_len=min_len,
        max_claims=max_claims,
        mode=mode,
        check_both_relations=check_both_relations,
    )
    return [c for c in raw if c["s2_score"] >= thr][:max_claims]


def _extract_emerson_runes(start: int, max_runes: int, end: int | None = None) -> list[int]:
    em_txt = (UPSTREAM_DIR / "data" / "corpora" / "emerson_essays.txt").read_text(encoding="utf-8")
    slice_txt = em_txt[start:end].upper() if end is not None else em_txt[start:].upper()
    out: list[int] = []
    for ch in slice_txt:
        if ch in ALTERNATE_SPELLINGS:
            out.extend(ALTERNATE_SPELLINGS[ch])
        if len(out) >= max_runes:
            break
    return out[:max_runes]


def _lp1_windows(ctx: dict[str, Any], n_windows: int = 3, win_len: int = 120) -> list[tuple[list[int], list[bool]]]:
    windows: list[tuple[list[int], list[bool]]] = []
    flat_p: list[int] = []
    flat_we: list[bool] = []
    for wr in ctx["plain_words"]:
        for j, r in enumerate(wr):
            flat_p.append(r)
            flat_we.append(j == len(wr) - 1)
    step = max(1, (len(flat_p) - win_len) // max(1, n_windows))
    for w_idx in range(n_windows):
        s = w_idx * step
        if s + win_len <= len(flat_p):
            windows.append((flat_p[s : s + win_len], flat_we[s : s + win_len]))
    return windows


def _lcs_ratio(a: Sequence[int], b: Sequence[int]) -> float:
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for x in a:
        cur = [0] * (n + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return prev[n] / max(m, n)


def _find_cpos(k2c: dict[int, int], k: int) -> int:
    for dk in range(12):
        if k + dk in k2c:
            return k2c[k + dk]
    return int(k * 0.97)


def _run_c23_controls(ctx: dict[str, Any], quick: bool = False) -> tuple[dict[str, Any], int]:
    """Run C23 planted positive, strictly disjoint out-of-corpus, and OTP null controls."""
    n_win = 1 if quick else 3
    lp1_wins = _lp1_windows(ctx, n_windows=n_win, win_len=120)
    em_keys = [
        _extract_emerson_runes(2000 + i * 2500, 300, 6000 + i * 2500)
        for i in range(n_win)
    ]

    tier_a_accs: list[float] = []
    tier_a_scores: list[float] = []
    tier_b_accs: list[float] = []
    tier_b_scores: list[float] = []
    tier_c_lcs: list[float] = []
    tier_c_scores: list[float] = []
    otp_scores: list[float] = []
    otp_null_scores_none: list[float] = []
    otp_null_scores_vdel: list[float] = []
    trials = 0

    for idx, ((plain, we), key) in enumerate(zip(lp1_wins, em_keys)):
        # Mode none (Tier A)
        c_none = [(p + k) % _N for p, k in zip(plain, key[: len(plain)])]
        res_a = blind_decode_running_key(c_none, word_ends=we, mode="none", beam_width=512, sign="sub")
        acc_a = sum(a == b for a, b in zip(res_a["plain_idx"], plain)) / len(plain)
        tier_a_accs.append(round(acc_a, 4))
        tier_a_scores.append(round(res_a["score"], 3))
        trials += 1

        # Mode keyskip (Tier B)
        sim_ks = rc.sim_keyskip(plain, key, seed=7 + idx)
        ck = sim_ks["cipher"]
        res_b = blind_decode_running_key(ck, word_ends=we[: len(ck)], mode="keyskip", beam_width=512, sign="sub")
        acc_b = sum(a == b for a, b in zip(res_b["plain_idx"], plain[: len(ck)])) / len(ck)
        tier_b_accs.append(round(acc_b, 4))
        tier_b_scores.append(round(res_b["score"], 3))
        trials += 1

        # Mode v_delete (Tier C)
        sim_vd = rc.sim_v_delete(plain, key, seed=17 + idx)
        cv = sim_vd["cipher"]
        # Align word ends to surviving plain indices
        we_vd = [we[i] for i in sim_vd["kept_plain_indices"]]
        res_c = blind_decode_running_key(cv, word_ends=we_vd, mode="v_delete", beam_width=384, sign="sub")
        lcs_c = _lcs_ratio(res_c["plain_idx"], sim_vd["survivor_plain"])
        tier_c_lcs.append(round(lcs_c, 4))
        tier_c_scores.append(round(res_c["score"], 3))
        trials += 1

    # OTP null controls (5 in full, 2 in quick)
    n_otp = 2 if quick else 6
    p0, we0 = lp1_wins[0]
    for s in range(n_otp):
        rng = random.Random(3301 + s)
        otp = [rng.randrange(_N) for _ in range(len(p0))]
        r_ks = blind_decode_running_key(otp, word_ends=we0, mode="keyskip", beam_width=512, sign="sub")
        otp_scores.append(round(r_ks["score"], 3))
        r_n = blind_decode_running_key(otp, word_ends=we0, mode="none", beam_width=512, sign="sub")
        otp_null_scores_none.append(round(r_n["score"], 3))
        r_v = blind_decode_running_key(otp, word_ends=we0, mode="v_delete", beam_width=384, sign="sub")
        otp_null_scores_vdel.append(round(r_v["score"], 3))
        trials += 3

    # Strictly disjoint out-of-corpus audit (LM trained WITHOUT emerson_essays.txt)
    disjoint_res = _build_disjoint_resources(exclude_corpus="emerson_essays.txt")
    c_dis = [(p + k) % _N for p, k in zip(lp1_wins[0][0], em_keys[0][: len(lp1_wins[0][0])])]
    d_none = _blind_decode_with_resources(
        c_dis, lp1_wins[0][1], disjoint_res, mode="none", beam_width=512, sign="sub", keep_prob=0.193
    )
    disjoint_acc_none = sum(a == b for a, b in zip(d_none["plain_idx"], lp1_wins[0][0])) / len(lp1_wins[0][0])
    sim_dis = rc.sim_keyskip(lp1_wins[0][0], em_keys[0], seed=7)
    d_ks = _blind_decode_with_resources(
        sim_dis["cipher"],
        lp1_wins[0][1][: len(sim_dis["cipher"])],
        disjoint_res,
        mode="keyskip",
        beam_width=512,
        sign="sub",
        keep_prob=0.193,
    )
    disjoint_acc_ks = sum(a == b for a, b in zip(d_ks["plain_idx"], lp1_wins[0][0][: len(sim_dis["cipher"])])) / len(
        sim_dis["cipher"]
    )
    trials += 2

    # Sign convention sanity check (add & beaufort)
    c_add = [(p - k) % _N for p, k in zip(p0, em_keys[0][: len(p0)])]
    r_add = blind_decode_running_key(c_add, word_ends=we0, mode="none", beam_width=512, sign="add")
    acc_add = sum(a == b for a, b in zip(r_add["plain_idx"], p0)) / len(p0)
    c_bft = [(k - p) % _N for p, k in zip(p0, em_keys[0][: len(p0)])]
    r_bft = blind_decode_running_key(c_bft, word_ends=we0, mode="none", beam_width=512, sign="beaufort")
    acc_bft = sum(a == b for a, b in zip(r_bft["plain_idx"], p0)) / len(p0)
    trials += 2

    # Calibrated separation threshold (midpoint between max OTP null and min positive)
    min_pos_ks = min(tier_b_scores)
    max_otp_ks = max(otp_scores)
    ks_thr = (min_pos_ks + max_otp_ks) * 0.5
    otp_fp = sum(1 for sc in otp_scores if sc >= ks_thr)

    details = {
        "tier_a_acc": round(float(np.mean(tier_a_accs)), 4),
        "tier_a_accs": tier_a_accs,
        "tier_a_scores": tier_a_scores,
        "tier_b_acc": round(float(np.mean(tier_b_accs)), 4),
        "tier_b_accs": tier_b_accs,
        "tier_b_scores": tier_b_scores,
        "tier_c_v_delete_lcs": round(float(np.mean(tier_c_lcs)), 4),
        "tier_c_lcs_list": tier_c_lcs,
        "tier_c_scores": tier_c_scores,
        "otp_null_scores_keyskip": otp_scores,
        "otp_null_scores_none": otp_null_scores_none,
        "otp_null_scores_v_delete": otp_null_scores_vdel,
        "keyskip_score_threshold": round(ks_thr, 3),
        "otp_null_fp": otp_fp,
        "sign_check_add_acc": round(acc_add, 4),
        "sign_check_beaufort_acc": round(acc_bft, 4),
        "disjoint_out_of_corpus": {
            "excluded_corpus": "emerson_essays.txt",
            "acc_none": round(disjoint_acc_none, 4),
            "acc_keyskip": round(disjoint_acc_ks, 4),
            "note": "LM4/LM5/trie trained strictly on self_reliance.txt + liber_al_vel_legis.txt (no Emerson, no wordlist, no LP1).",
        },
        "passed": bool(
            float(np.mean(tier_a_accs)) >= 0.55
            and float(np.mean(tier_b_accs)) >= 0.45
            and otp_fp == 0
            and max(otp_scores) < min(tier_b_scores)
        ),
    }
    return details, trials


def _run_c23_lp2_windows(ctx: dict[str, Any], quick: bool = False) -> tuple[dict[str, Any], int]:
    """Run C23 blind running-key beam decoder on windows across all 8 testable LP2 sections."""
    pos = rc.get_lp2_rune_positions(ctx)
    win_len = 120
    per_segment: list[dict[str, Any]] = []
    trials = 0
    best_score = -1e9
    best_entry: dict[str, Any] | None = None

    for seg in TESTABLE_SEGMENTS:
        idxs = [i for i, s in enumerate(pos["segment"]) if s == seg]
        if len(idxs) < 40:
            continue
        start = idxs[0]
        end = min(idxs[-1] + 1, start + win_len)
        c_win = [int(pos["rune"][i]) for i in range(start, end)]
        we_win = [bool(pos["is_word_end"][i]) for i in range(start, end)]

        r_ks = blind_decode_running_key(c_win, word_ends=we_win, mode="keyskip", beam_width=512, sign="sub")
        r_vd = blind_decode_running_key(c_win, word_ends=we_win, mode="v_delete", beam_width=384, sign="sub")
        r_no = blind_decode_running_key(c_win, word_ends=we_win, mode="none", beam_width=512, sign="sub")
        trials += 3

        # Anti-doublet-matched random OTP null control of the same length & word ends
        rng = random.Random(4400 + seg)
        null_c: list[int] = []
        for k in range(len(c_win)):
            cand = rng.randrange(_N)
            while null_c and cand == null_c[-1] and rng.random() >= 0.193:
                cand = rng.randrange(_N)
            null_c.append(cand)
        r_null = blind_decode_running_key(null_c, word_ends=we_win, mode="keyskip", beam_width=512, sign="sub")
        trials += 1

        en_p = score_english_words(r_ks["plain_text"], ctx["wordlist"])
        en_k = score_english_words(r_ks["key_text"], ctx["wordlist"])
        entry = {
            "segment": seg,
            "lp2_start": start,
            "length": len(c_win),
            "scan": int(pos["scan"][start]),
            "keyskip_score": round(r_ks["score"], 3),
            "null_matched_score": round(r_null["score"], 3),
            "delta_vs_null": round(r_ks["score"] - r_null["score"], 3),
            "v_delete_score": round(r_vd["score"], 3),
            "none_score": round(r_no["score"], 3),
            "n_skips_keyskip": r_ks["n_skips"],
            "plain_word_score": round(float(en_p["match_fraction"]), 4),
            "key_word_score": round(float(en_k.get("unspaced_char_fraction", en_k["char_fraction"])), 4),
            "plain_preview": r_ks["plain_text"][:60],
            "key_preview": r_ks["key_text"][:60],
        }
        per_segment.append(entry)
        if r_ks["score"] > best_score:
            best_score = r_ks["score"]
            best_entry = entry

        if not quick and len(idxs) >= 3 * win_len:
            # Test a second interior window per longer testable section with its own matched null
            mid_s = idxs[len(idxs) // 2]
            mid_e = min(idxs[-1] + 1, mid_s + win_len)
            cm = [int(pos["rune"][i]) for i in range(mid_s, mid_e)]
            wem = [bool(pos["is_word_end"][i]) for i in range(mid_s, mid_e)]
            rm = blind_decode_running_key(cm, word_ends=wem, mode="keyskip", beam_width=512, sign="sub")
            rng_m = random.Random(4500 + seg)
            null_cm: list[int] = []
            for _ in range(len(cm)):
                cand = rng_m.randrange(_N)
                while null_cm and cand == null_cm[-1] and rng_m.random() >= 0.193:
                    cand = rng_m.randrange(_N)
                null_cm.append(cand)
            rm_null = blind_decode_running_key(null_cm, word_ends=wem, mode="keyskip", beam_width=512, sign="sub")
            trials += 2
            en_pm = score_english_words(rm["plain_text"], ctx["wordlist"])
            en_km = score_english_words(rm["key_text"], ctx["wordlist"])
            mid_entry = {
                "segment": seg,
                "lp2_start": mid_s,
                "length": len(cm),
                "scan": int(pos["scan"][mid_s]),
                "keyskip_score": round(rm["score"], 3),
                "null_matched_score": round(rm_null["score"], 3),
                "delta_vs_null": round(rm["score"] - rm_null["score"], 3),
                "n_skips_keyskip": rm["n_skips"],
                "plain_word_score": round(float(en_pm["match_fraction"]), 4),
                "key_word_score": round(float(en_km.get("unspaced_char_fraction", en_km["char_fraction"])), 4),
                "plain_preview": rm["plain_text"][:60],
                "key_preview": rm["key_text"][:60],
            }
            per_segment.append(mid_entry)
            if rm["score"] > best_score:
                best_score = rm["score"]
                best_entry = mid_entry

    deltas = [e["delta_vs_null"] for e in per_segment]
    return {
        "n_windows": len(per_segment),
        "segments_covered": sorted({e["segment"] for e in per_segment}),
        "best_keyskip_score": round(best_score, 3),
        "mean_delta_vs_null": round(float(np.mean(deltas)), 3) if deltas else 0.0,
        "max_delta_vs_null": round(float(np.max(deltas)), 3) if deltas else 0.0,
        "best_window": best_entry,
        "windows": per_segment,
    }, trials


def _overlaps_planted(cand: dict[str, Any], ie: int, je: int, planted_len: int = 600) -> bool:
    """Return True iff `cand` has matching lag (±80) and overlaps the planted interval."""
    lag_ok = abs((cand["j"] - cand["i"]) - (je - ie)) <= 80
    min_ov = min(100, planted_len // 2)
    ov_i = min(cand["i"] + cand["length"], ie + planted_len) - max(cand["i"], ie)
    ov_j = min(cand["j"] + cand["length"], je + planted_len) - max(cand["j"], je)
    return bool(lag_ok and ov_i >= min_ov and ov_j >= min_ov)


def _run_c26_calibration(quick: bool = False) -> tuple[dict[str, Any], int]:
    """Calibrate C26 on 20 reuse-free books, 20 keyskip reuse books, and 10 V-DELETE reuse books."""
    plain_book = _extract_emerson_runes(0, 13500)
    n_null = 4 if quick else 20
    n_ks_pos = 3 if quick else 20
    n_vd_pos = 2 if quick else 10
    trials = 0

    # 1. Reuse-free null books (12,956 runes each)
    null_top_scores: list[float] = []
    null_top_s1: list[float] = []
    for idx in range(n_null):
        seed = 55 if idx == 0 else (800 + idx)
        rng = random.Random(seed)
        key_null = [rng.randrange(_N) for _ in range(14000)]
        sim_null = rc.sim_keyskip(plain_book, key_null, seed=seed)
        raw, _ = _raw_depth_scan(sim_null["cipher"][:12956], None, min_len=150, max_claims=3, mode="keyskip")
        top = raw[0] if raw else {"s2_score": -1e9, "s1_score": -1e9}
        null_top_scores.append(round(float(top["s2_score"]), 4))
        null_top_s1.append(round(float(top["s1_score"]), 4))
        trials += 1080  # ~1080 lag scans per 12,956-rune book

    # Choose threshold strictly enforcing false_win_rate <= 0.05 on the null set
    sorted_null = sorted(null_top_scores)
    # 95th percentile cutoff (at most floor(0.05 * n_null) false positives)
    p95 = sorted_null[-1] if n_null < 20 else sorted_null[n_null - 2]
    thr_ks = max(DEFAULT_THRESHOLDS["keyskip"], round(p95 + 0.05, 4))
    false_wins = sum(1 for sc in null_top_scores if sc >= thr_ks)
    false_win_rate = false_wins / max(1, n_null)

    # 1b. Dual-relation (check_both_relations=True) reuse-free null books for keyskip
    dual_null_top_scores: list[float] = []
    dual_null_top_relations: list[int] = []
    for idx in range(n_null):
        seed = 55 if idx == 0 else (800 + idx)
        rng = random.Random(seed)
        key_null = [rng.randrange(_N) for _ in range(14000)]
        sim_null = rc.sim_keyskip(plain_book, key_null, seed=seed)
        raw, _ = _raw_depth_scan(
            sim_null["cipher"][:12956],
            None,
            min_len=150,
            max_claims=1,
            mode="keyskip",
            check_both_relations=True,
        )
        top = raw[0] if raw else {"s2_score": -1e9, "relation": -1}
        dual_null_top_scores.append(round(float(top["s2_score"]), 4))
        dual_null_top_relations.append(int(top.get("relation", -1)))
        trials += 2160
    sorted_dual = sorted(dual_null_top_scores)
    dual_p95 = sorted_dual[-1] if n_null < 20 else sorted_dual[n_null - 2]
    thr_ks_dual = max(DEFAULT_THRESHOLDS["keyskip_dual"], round(dual_p95 + 0.05, 4))
    dual_false_wins = sum(1 for sc in dual_null_top_scores if sc >= thr_ks_dual)
    dual_false_win_rate = dual_false_wins / max(1, n_null)

    # 2. Planted 600-rune keyskip reuse books (count only ON-TARGET above-threshold detections)
    ks_top_scores: list[float] = []
    ks_detected = 0
    ks_off_target_fp = 0
    ks_off_target_books = 0
    ks_loc_20 = 0
    ks_loc_20_det = 0
    ks_loc_80 = 0
    ks_loc_80_det = 0
    ks_err_i: list[int] = []
    ks_err_j: list[int] = []
    base_rng = random.Random(55)
    base_key = [base_rng.randrange(_N) for _ in range(14000)]
    for idx in range(n_ks_pos):
        kp = list(base_key)
        if idx == 0:
            ip, jp = 1000, 5000
            sim_seed = 56
        else:
            ip = 600 + idx * 320
            jp = ip + 2500 + (idx % 5) * 600
            sim_seed = 850 + idx
        kp[jp : jp + 600] = kp[ip : ip + 600]
        sim_pos = rc.sim_keyskip(plain_book, kp, seed=sim_seed)
        k2c = sim_pos["key_to_cipher_pos"]
        ie, je = _find_cpos(k2c, ip), _find_cpos(k2c, jp)
        raw, _ = _raw_depth_scan(sim_pos["cipher"][:12956], None, min_len=150, max_claims=10, mode="keyskip")
        top_sc = float(raw[0]["s2_score"]) if raw else -1e9
        ks_top_scores.append(round(top_sc, 4))
        hits_thr = [c for c in raw if c["s2_score"] >= thr_ks]
        on_target = [c for c in hits_thr if _overlaps_planted(c, ie, je, 600)]
        off_target = [c for c in hits_thr if not _overlaps_planted(c, ie, je, 600)]
        if on_target:
            ks_detected += 1
        if off_target:
            ks_off_target_fp += len(off_target)
            ks_off_target_books += 1
        h20 = next((c for c in raw if abs(c["i"] - ie) <= 20 and abs(c["j"] - je) <= 20), None)
        h20_det = next((c for c in hits_thr if abs(c["i"] - ie) <= 20 and abs(c["j"] - je) <= 20), None)
        h80 = next((c for c in raw if abs(c["i"] - ie) <= 80 and abs(c["j"] - je) <= 80), None)
        h80_det = next((c for c in hits_thr if abs(c["i"] - ie) <= 80 and abs(c["j"] - je) <= 80), None)
        if h20 is not None:
            ks_loc_20 += 1
        if h20_det is not None:
            ks_loc_20_det += 1
        if h80 is not None:
            ks_loc_80 += 1
            ks_err_i.append(h80["i"] - ie)
            ks_err_j.append(h80["j"] - je)
        if h80_det is not None:
            ks_loc_80_det += 1
        trials += 1080

    # 3. Planted 600-rune V-DELETE reuse books (count only ON-TARGET above-threshold detections)
    vd_top_scores: list[float] = []
    vd_detected = 0
    vd_off_target_fp = 0
    vd_loc_80 = 0
    vd_loc_80_det = 0
    for idx in range(n_vd_pos):
        kp = list(base_key)
        ip = 700 + idx * 450
        jp = ip + 3500
        kp[jp : jp + 600] = kp[ip : ip + 600]
        sim_vd = rc.sim_v_delete(plain_book, kp, seed=950 + idx)
        kept = sim_vd["kept_plain_indices"]
        k2c_v = {kp_i: ci for ci, kp_i in enumerate(kept)}
        ie, je = _find_cpos(k2c_v, ip), _find_cpos(k2c_v, jp)
        raw, _ = _raw_depth_scan(sim_vd["cipher"][:12956], None, min_len=150, max_claims=10, mode="v_delete")
        top_sc = float(raw[0]["s2_score"]) if raw else -1e9
        vd_top_scores.append(round(top_sc, 4))
        hits_thr = [c for c in raw if c["s2_score"] >= thr_ks]
        on_target = [c for c in hits_thr if _overlaps_planted(c, ie, je, 600)]
        off_target = [c for c in hits_thr if not _overlaps_planted(c, ie, je, 600)]
        if on_target:
            vd_detected += 1
        if off_target:
            vd_off_target_fp += len(off_target)
        if any(abs(c["i"] - ie) <= 80 and abs(c["j"] - je) <= 80 for c in raw):
            vd_loc_80 += 1
        if any(abs(c["i"] - ie) <= 80 and abs(c["j"] - je) <= 80 for c in hits_thr):
            vd_loc_80_det += 1
        trials += 1080

    # 4. Exact zero-drift (mode="none") null calibration & multi-scale positive controls (600, 360, 250)
    p_none = plain_book[:12956]
    n_none_null = 4 if quick else 20
    none_null_scores: list[float] = []
    for idx in range(n_none_null):
        rn = random.Random(1200 + idx)
        k_nn = [rn.randrange(_N) for _ in range(len(p_none))]
        c_nn = [(p + kk) % _N for p, kk in zip(p_none, k_nn)]
        raw_nn, _ = _raw_depth_scan(c_nn, None, min_len=150, max_claims=1, mode="none")
        none_null_scores.append(round(float(raw_nn[0]["s2_score"]) if raw_nn else -1e9, 4))
        trials += 12800
    sorted_none = sorted(none_null_scores)
    none_p95 = sorted_none[-1] if n_none_null < 20 else sorted_none[n_none_null - 2]
    thr_none = max(DEFAULT_THRESHOLDS["none"], round(none_p95 + 0.05, 4))
    none_false_wins = sum(1 for sc in none_null_scores if sc >= thr_none)
    none_false_win_rate = none_false_wins / max(1, n_none_null)

    def _check_none_planted(plen: int) -> tuple[bool, dict[str, Any] | None]:
        k_pl = list(base_key)
        k_pl[5000 : 5000 + plen] = k_pl[1000 : 1000 + plen]
        c_pl = [(p + k) % _N for p, k in zip(p_none, k_pl[: len(p_none)])]
        raw_pl, _ = _raw_depth_scan(c_pl, None, min_len=150, max_claims=5, mode="none")
        top_pl = raw_pl[0] if raw_pl else None
        hit_ok = any(
            c["s2_score"] >= thr_none
            and _overlaps_planted(c, 1000, 5000, plen)
            and abs(c["i"] - 1000) <= 50
            and abs(c["j"] - 5000) <= 50
            for c in raw_pl
        )
        return hit_ok, top_pl

    none_hit_ok, none_pos_top = _check_none_planted(600)
    none_mid_hit_ok, none_mid_top = _check_none_planted(360)
    none_short_hit_ok, none_short_top = _check_none_planted(250)
    trials += 3 * 12800

    # 4b. Dual-relation (check_both_relations=True) no-drift null calibration & opposite-sign (relation == 1) positive controls
    none_dual_null_scores: list[float] = []
    for idx in range(n_none_null):
        rn = random.Random(1200 + idx)
        k_nn = [rn.randrange(_N) for _ in range(len(p_none))]
        c_nn = [(p + kk) % _N for p, kk in zip(p_none, k_nn)]
        raw_nn, _ = _raw_depth_scan(c_nn, None, min_len=150, max_claims=1, mode="none", check_both_relations=True)
        none_dual_null_scores.append(round(float(raw_nn[0]["s2_score"]) if raw_nn else -1e9, 4))
        trials += 2 * 12800
    sorted_none_dual = sorted(none_dual_null_scores)
    none_dual_p95 = sorted_none_dual[-1] if n_none_null < 20 else sorted_none_dual[n_none_null - 2]
    thr_none_dual = max(DEFAULT_THRESHOLDS["none_dual"], round(none_dual_p95 + 0.05, 4))
    none_dual_false_wins = sum(1 for sc in none_dual_null_scores if sc >= thr_none_dual)
    none_dual_false_win_rate = none_dual_false_wins / max(1, n_none_null)

    # Planted opposite-sign (relation == 1: c1 = p1 + k, c2 = p2 - k) 600-rune stretch at (1000, 5000)
    c_rel1 = [(p + k) % _N for p, k in zip(p_none, base_key[: len(p_none)])]
    for t in range(600):
        c_rel1[5000 + t] = (p_none[5000 + t] - base_key[1000 + t]) % _N
    claims_rel1 = find_depth(
        c_rel1,
        min_len=150,
        max_claims=5,
        mode="none",
        threshold=thr_none_dual,
        check_both_relations=True,
    )
    rel1_pos_top = claims_rel1[0] if claims_rel1 else None
    rel1_hit_ok = any(
        c["relation"] == 1
        and c["s2_score"] >= thr_none_dual
        and _overlaps_planted(c, 1000, 5000, 600)
        and abs(c["i"] - 1000) <= 50
        and abs(c["j"] - 5000) <= 50
        for c in claims_rel1
    )
    trials += 2 * 12800

    # Cross-pair opposite-sign (relation == 1) 400-rune stretch at (500, 800) on 2,000-rune slices
    xp1 = plain_book[:2000]
    xp2 = plain_book[3000:5000]
    xrng = random.Random(1301)
    xk1 = [xrng.randrange(_N) for _ in range(2000)]
    xk2 = [xrng.randrange(_N) for _ in range(2000)]
    for t in range(400):
        xk2[800 + t] = xk1[500 + t]
    xc1 = [(p + k) % _N for p, k in zip(xp1, xk1)]
    xc2 = [(p - k) % _N for p, k in zip(xp2, xk2)]
    claims_xrel1 = find_depth(
        xc1,
        cipher2=xc2,
        min_len=150,
        max_claims=5,
        mode="none",
        threshold=thr_none_dual,
        check_both_relations=True,
    )
    xrel1_top = claims_xrel1[0] if claims_xrel1 else None
    xrel1_hit_ok = any(
        c["relation"] == 1
        and c["s2_score"] >= thr_none_dual
        and _overlaps_planted(c, 500, 800, 400)
        and abs(c["i"] - 500) <= 50
        and abs(c["j"] - 800) <= 50
        for c in claims_xrel1
    )
    trials += 2 * 3700

    return {
        "n_null_books": n_null,
        "n_keyskip_pos_books": n_ks_pos,
        "n_v_delete_pos_books": n_vd_pos,
        "n_none_null_books": n_none_null,
        "threshold_keyskip": thr_ks,
        "threshold_keyskip_dual": thr_ks_dual,
        "threshold_v_delete": thr_ks,
        "threshold_none": thr_none,
        "threshold_none_dual": thr_none_dual,
        "null_top_scores": null_top_scores,
        "null_top_s1_scores": null_top_s1,
        "null_mean": round(float(np.mean(null_top_scores)), 4),
        "null_max": round(float(np.max(null_top_scores)), 4),
        "null_p95": round(float(p95), 4),
        "false_wins": false_wins,
        "false_win_rate": round(false_win_rate, 4),
        "dual_null_top_scores": dual_null_top_scores,
        "dual_null_top_relations": dual_null_top_relations,
        "dual_null_mean": round(float(np.mean(dual_null_top_scores)), 4),
        "dual_null_max": round(float(np.max(dual_null_top_scores)), 4),
        "dual_null_p95": round(float(dual_p95), 4),
        "dual_false_wins": dual_false_wins,
        "dual_false_win_rate": round(dual_false_win_rate, 4),
        "none_null_top_scores": none_null_scores,
        "none_null_mean": round(float(np.mean(none_null_scores)), 4),
        "none_null_max": round(float(np.max(none_null_scores)), 4),
        "none_null_p95": round(float(none_p95), 4),
        "none_false_wins": none_false_wins,
        "none_false_win_rate": round(none_false_win_rate, 4),
        "none_dual_null_top_scores": none_dual_null_scores,
        "none_dual_null_mean": round(float(np.mean(none_dual_null_scores)), 4),
        "none_dual_null_max": round(float(np.max(none_dual_null_scores)), 4),
        "none_dual_null_p95": round(float(none_dual_p95), 4),
        "none_dual_false_wins": none_dual_false_wins,
        "none_dual_false_win_rate": round(none_dual_false_win_rate, 4),
        "keyskip_top_scores": ks_top_scores,
        "keyskip_mean": round(float(np.mean(ks_top_scores)), 4),
        "keyskip_detected_count": ks_detected,
        "keyskip_detection_rate": round(ks_detected / max(1, n_ks_pos), 4),
        "keyskip_off_target_fp_count": ks_off_target_fp,
        "keyskip_off_target_fp_books": ks_off_target_books,
        "keyskip_localized_20_count": ks_loc_20,
        "keyskip_localized_20_detected_count": ks_loc_20_det,
        "keyskip_localized_80_count": ks_loc_80,
        "keyskip_localized_80_detected_count": ks_loc_80_det,
        "keyskip_mean_abs_err_i": round(float(np.mean(np.abs(ks_err_i))), 2) if ks_err_i else None,
        "keyskip_mean_abs_err_j": round(float(np.mean(np.abs(ks_err_j))), 2) if ks_err_j else None,
        "v_delete_top_scores": vd_top_scores,
        "v_delete_mean": round(float(np.mean(vd_top_scores)), 4),
        "v_delete_detected_count": vd_detected,
        "v_delete_detection_rate": round(vd_detected / max(1, n_vd_pos), 4),
        "v_delete_off_target_fp_count": vd_off_target_fp,
        "v_delete_localized_80_count": vd_loc_80,
        "v_delete_localized_80_detected_count": vd_loc_80_det,
        "mode_none_planted_hit_ok": none_hit_ok,
        "mode_none_planted_top": none_pos_top,
        "mode_none_mid_planted_hit_ok": none_mid_hit_ok,
        "mode_none_mid_planted_top": none_mid_top,
        "mode_none_short_planted_hit_ok": none_short_hit_ok,
        "mode_none_short_planted_top": none_short_top,
        "mode_none_rel1_planted_hit_ok": rel1_hit_ok,
        "mode_none_rel1_planted_top": rel1_pos_top,
        "cross_pair_rel1_planted_hit_ok": xrel1_hit_ok,
        "cross_pair_rel1_planted_top": xrel1_top,
        "note": (
            "Separate calibrated thresholds for single-relation and dual-relation (check_both_relations=True) "
            "drift (keyskip/v_delete, lag_step=12) and no-drift (none, lag_step=1) regimes enforce "
            "false_win_rate <= 0.05 on 20 reuse-free 12,956-rune books per regime. Stage 1 uses analytical sum "
            "LLR tables for relation == 1 (c1 + c2 = p1 + p2). Detections count only on-target above-threshold "
            "overlaps; off-target FPs are reported separately."
        ),
    }, trials


def _run_c26_lp2_scan(
    ctx: dict[str, Any],
    threshold: float,
    threshold_none: float | None = None,
    threshold_dual: float | None = None,
    quick: bool = False,
) -> tuple[dict[str, Any], int]:
    """Scan real LP2 (12,956 runes): forward, reversed, V-DELETE, no-drift, and T7 cross-pairs."""
    thr_none = DEFAULT_THRESHOLDS["none"] if threshold_none is None else float(threshold_none)
    thr_dual = DEFAULT_THRESHOLDS["keyskip_dual"] if threshold_dual is None else float(threshold_dual)
    lp2 = [int(r) for r in ctx["lp2_all_runes"]]
    assert len(lp2) == 12956, f"Expected 12,956 LP2 runes, got {len(lp2)}"
    trials = 0

    fwd_ks_raw, dt_ks = _raw_depth_scan(lp2, None, min_len=150, max_claims=10, mode="keyskip", check_both_relations=True)
    trials += 2160
    fwd_vd_raw, dt_vd = _raw_depth_scan(lp2, None, min_len=150, max_claims=10, mode="v_delete", check_both_relations=False)
    trials += 1080
    fwd_no_raw, dt_no = _raw_depth_scan(lp2, None, min_len=150, max_claims=10, mode="none", check_both_relations=False)
    trials += 12800

    # Reversed LP2 vs forward LP2 (tests reversed key / palindromic reuse)
    rev_raw, dt_rev = _raw_depth_scan(lp2, lp2[::-1], min_len=150, max_claims=5, mode="keyskip", check_both_relations=True)
    trials += 2160

    # T7 session cross-pairs (boundaries at [2739, 3139, 3851, 4388])
    sessions = {
        "S1_0_2739": lp2[0:2739],
        "G1_2739_3139": lp2[2739:3139],
        "S2_3139_4388": lp2[3139:4388],
        "S3_4388_12956": lp2[4388:12956],
    }
    t7_pairs: list[dict[str, Any]] = []
    pair_specs = [
        ("S1_0_2739", "S2_3139_4388"),
        ("S1_0_2739", "S3_4388_12956"),
        ("S2_3139_4388", "S3_4388_12956"),
        ("G1_2739_3139", "S3_4388_12956"),
    ]
    if quick:
        pair_specs = pair_specs[:2]
    for a_name, b_name in pair_specs:
        raw_p, _ = _raw_depth_scan(
            sessions[a_name], sessions[b_name], min_len=150, max_claims=3, mode="keyskip", check_both_relations=True
        )
        top_p = raw_p[0] if raw_p else None
        t7_pairs.append(
            {
                "pair": f"{a_name}__vs__{b_name}",
                "top_candidate": top_p,
                "claims_above_threshold": [c for c in raw_p if c["s2_score"] >= thr_dual],
            }
        )
        trials += 600

    claims_ks = [c for c in fwd_ks_raw if c["s2_score"] >= thr_dual]
    claims_vd = [c for c in fwd_vd_raw if c["s2_score"] >= threshold]
    claims_no = [c for c in fwd_no_raw if c["s2_score"] >= thr_none]
    claims_rev = [c for c in rev_raw if c["s2_score"] >= thr_dual]

    best_score = max(
        [c["s2_score"] for c in (fwd_ks_raw[:1] + fwd_vd_raw[:1] + fwd_no_raw[:1] + rev_raw[:1])]
        + [p["top_candidate"]["s2_score"] for p in t7_pairs if p["top_candidate"]]
        + [0.0]
    )

    return {
        "lp2_len": len(lp2),
        "threshold_used": threshold,
        "threshold_dual_used": thr_dual,
        "threshold_none_used": thr_none,
        "forward_keyskip": {
            "elapsed_sec": round(dt_ks, 2),
            "top_candidates": fwd_ks_raw[:5],
            "claims": claims_ks,
        },
        "forward_v_delete": {
            "elapsed_sec": round(dt_vd, 2),
            "top_candidates": fwd_vd_raw[:5],
            "claims": claims_vd,
        },
        "forward_none": {
            "elapsed_sec": round(dt_no, 2),
            "top_candidates": fwd_no_raw[:5],
            "claims": claims_no,
        },
        "reversed_keyskip": {
            "elapsed_sec": round(dt_rev, 2),
            "top_candidates": rev_raw[:5],
            "claims": claims_rev,
        },
        "t7_cross_pairs": t7_pairs,
        "best_score": round(float(best_score), 4),
        "total_claims": len(claims_ks) + len(claims_vd) + len(claims_no) + len(claims_rev) + sum(
            len(p["claims_above_threshold"]) for p in t7_pairs
        ),
    }, trials


def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage BD pipeline and write `results/stage_bd_blind_rk_depth.json`."""
    t_start = time.perf_counter()
    ctx = load_lp_context()

    c23_controls, t1 = _run_c23_controls(ctx, quick=quick)
    c23_lp2, t2 = _run_c23_lp2_windows(ctx, quick=quick)
    c26_cal, t3 = _run_c26_calibration(quick=quick)
    thr_ks = float(c26_cal["threshold_keyskip"])
    thr_ks_dual = float(c26_cal["threshold_keyskip_dual"])
    thr_none = float(c26_cal["threshold_none"])
    c26_lp2, t4 = _run_c26_lp2_scan(
        ctx,
        threshold=thr_ks,
        threshold_none=thr_none,
        threshold_dual=thr_ks_dual,
        quick=quick,
    )

    total_trials = t1 + t2 + t3 + t4
    pos_ok = bool(
        c23_controls["passed"]
        and c26_cal["mode_none_planted_hit_ok"]
        and c26_cal["mode_none_short_planted_hit_ok"]
        and c26_cal["mode_none_rel1_planted_hit_ok"]
        and c26_cal["cross_pair_rel1_planted_hit_ok"]
        and c26_cal["keyskip_detected_count"] >= 1
        and c26_cal["keyskip_localized_80_detected_count"] >= 1
    )
    neg_ok = bool(
        c23_controls["otp_null_fp"] == 0
        and c26_cal["false_win_rate"] <= 0.05
        and c26_cal["dual_false_win_rate"] <= 0.05
        and c26_cal["none_false_win_rate"] <= 0.05
        and c26_cal["none_dual_false_win_rate"] <= 0.05
    )

    hits: list[dict[str, Any]] = []
    # Promote claims from ALL C26 sources (including t7_cross_pairs)
    for src_name in ("forward_keyskip", "forward_v_delete", "forward_none", "reversed_keyskip"):
        for cl in c26_lp2[src_name]["claims"]:
            hits.append({"family": f"c26_{src_name}", **cl})
    for pair_entry in c26_lp2["t7_cross_pairs"]:
        for cl in pair_entry["claims_above_threshold"]:
            hits.append({"family": f"c26_t7_{pair_entry['pair']}", **cl})

    # Promote any C23 LP2 window exceeding its calibrated threshold
    c23_thr = float(c23_controls["keyskip_score_threshold"])
    c23_hits: list[dict[str, Any]] = []
    for win in c23_lp2["windows"]:
        if float(win["keyskip_score"]) >= c23_thr:
            h = {"family": "c23_lp2_window", **win}
            hits.append(h)
            c23_hits.append(h)

    # Regime-consistent leading (score, threshold) selected by margin above its own regime threshold
    c26_regime_candidates: list[tuple[float, float, str]] = []
    for src_name, reg_thr in (
        ("forward_keyskip", thr_ks_dual),
        ("forward_v_delete", thr_ks),
        ("forward_none", thr_none),
        ("reversed_keyskip", thr_ks_dual),
    ):
        top_list = c26_lp2[src_name]["top_candidates"]
        if top_list:
            c26_regime_candidates.append((float(top_list[0]["s2_score"]), reg_thr, src_name))
    for pair_entry in c26_lp2["t7_cross_pairs"]:
        tp = pair_entry["top_candidate"]
        if tp is not None:
            c26_regime_candidates.append((float(tp["s2_score"]), thr_ks_dual, f"t7_{pair_entry['pair']}"))

    if c26_regime_candidates:
        lead_score, lead_thr, lead_regime = max(c26_regime_candidates, key=lambda x: x[0] - x[1])
    else:
        lead_score, lead_thr, lead_regime = 0.0, thr_ks, "forward_keyskip"

    if c23_hits and lead_score < lead_thr:
        top_c23 = max(c23_hits, key=lambda w: float(w["keyskip_score"]))
        lead_score, lead_thr, lead_regime = float(top_c23["keyskip_score"]), c23_thr, "c23_lp2_window"

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if hits else "COMPLETED",
        "controls": {
            "valid": bool(pos_ok and neg_ok),
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
            "details": {
                "c23_tier_a_acc": c23_controls["tier_a_acc"],
                "c23_tier_b_acc": c23_controls["tier_b_acc"],
                "c23_tier_c_v_delete_lcs": c23_controls["tier_c_v_delete_lcs"],
                "c23_otp_null_fp": c23_controls["otp_null_fp"],
                "c26_false_win_rate": c26_cal["false_win_rate"],
                "c26_dual_false_win_rate": c26_cal["dual_false_win_rate"],
                "c26_none_false_win_rate": c26_cal["none_false_win_rate"],
                "c26_none_dual_false_win_rate": c26_cal["none_dual_false_win_rate"],
                "c26_mode_none_planted_hit_ok": c26_cal["mode_none_planted_hit_ok"],
                "c26_mode_none_mid_planted_hit_ok": c26_cal["mode_none_mid_planted_hit_ok"],
                "c26_mode_none_short_planted_hit_ok": c26_cal["mode_none_short_planted_hit_ok"],
                "c26_mode_none_rel1_planted_hit_ok": c26_cal["mode_none_rel1_planted_hit_ok"],
                "c26_cross_pair_rel1_planted_hit_ok": c26_cal["cross_pair_rel1_planted_hit_ok"],
                "c26_keyskip_detected_count": c26_cal["keyskip_detected_count"],
                "c26_keyskip_detection_rate": c26_cal["keyskip_detection_rate"],
                "c26_keyskip_off_target_fp_count": c26_cal["keyskip_off_target_fp_count"],
                "c26_keyskip_localized_20_detected_count": c26_cal["keyskip_localized_20_detected_count"],
                "c26_keyskip_localized_80_detected_count": c26_cal["keyskip_localized_80_detected_count"],
                "best_score_regime": lead_regime,
                "best_score_margin": round(lead_score - lead_thr, 4),
            },
        },
        "trials": int(total_trials),
        "best_score": round(float(lead_score), 4),
        "threshold": round(float(lead_thr), 4),
        "hits": hits,
        "findings": {
            "c23_blind_controls": c23_controls,
            "c23_lp2_windows": c23_lp2,
            "c26_depth_calibration": c26_cal,
            "c26_lp2_scan": c26_lp2,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }
    validate_report_schema(report)
    write_report(STAGE_ID, report, results_dir=RESULTS_DIR)
    return report


if __name__ == "__main__":
    rep = run(quick="--quick" in sys.argv)
    print(
        f"[{rep['stage']}] status={rep['status']} controls_valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']} threshold={rep['threshold']} "
        f"hits={len(rep['hits'])} elapsed={rep['elapsed_sec']}s"
    )

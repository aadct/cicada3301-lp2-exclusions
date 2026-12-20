"""Stage BA (T2): Direction 1 — Alternative Anti-Doublet Filters & C13/C17 Audits."""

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

from . import common, round2_common as rc
from tools.lpcore import gematria as lp_gematria
from tools.lpcore import keys as lp_keys
from tools.lpcore import stats as lp_stats

_STAGE_ID = "stage_ba_alt_filters"
_CPP_PATH = Path(__file__).resolve().parent / "stage_ba_engine.cpp"
_LIB_PATH = Path(__file__).resolve().parent / "libstage_ba.so"

_MODES: dict[str, int] = {"sub": 0, "beaufort": 1, "add": 2}
_MODE_NAMES: tuple[str, ...] = ("sub", "beaufort", "add")

_LM_CACHE: dict[tuple[int, str], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _load_lib() -> ctypes.CDLL:
    rc.compile_shared_lib(_CPP_PATH, _LIB_PATH)
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_flt_p = ctypes.POINTER(ctypes.c_float)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)

    lib.lcs_length_c.argtypes = [c_int_p, ctypes.c_int, c_int_p, ctypes.c_int]
    lib.lcs_length_c.restype = ctypes.c_int

    lib.decode_v_delete_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        c_flt_p, c_flt_p, c_flt_p, c_flt_p,
        c_int_p, c_int_p, c_int_p, c_dbl_p,
    ]
    lib.decode_v_delete_c.restype = ctypes.c_int

    lib.decode_v_silent_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
        c_flt_p, c_flt_p, c_flt_p, c_flt_p,
        c_int_p, c_int_p, c_int_p, c_dbl_p,
    ]
    lib.decode_v_silent_c.restype = ctypes.c_int

    lib.decode_v_twolayer_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_flt_p, c_flt_p, c_flt_p, c_flt_p,
        c_int_p, c_int_p, c_int_p, c_dbl_p,
    ]
    lib.decode_v_twolayer_c.restype = ctypes.c_int

    lib.sweep_alt_filters_c.argtypes = [
        ctypes.c_int,
        ctypes.c_int, c_int_p, c_int_p, c_int_p,
        ctypes.c_int, c_int_p, c_int_p, c_int_p,
        c_int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        c_flt_p, c_flt_p, c_flt_p, c_flt_p,
        c_dbl_p,
    ]
    lib.sweep_alt_filters_c.restype = ctypes.c_int
    return lib


_LIB = _load_lib()


def _get_dense_lm(lm: dict[str, Any] | None, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build or retrieve contiguous float32 dense 1..4-gram log-prob tables for C++."""
    if lm is None:
        lm = rc.build_rune_lm(order=4)
    cache_key = (id(lm), kind)
    cached = _LM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    table = lm[kind]
    vocab = int(table["vocab_size"])
    order = int(lm["order"])
    raw_w = list(lm["weights"])
    while len(raw_w) < 4:
        raw_w.append(0.0)
    w = raw_w[:4]

    p1 = np.asarray(table["unigram_probs"], dtype=np.float64)
    counts = table["counts"]
    prefix_totals = table["prefix_totals"]

    term2 = np.broadcast_to(p1, (vocab, vocab)).copy()
    if order >= 2:
        alpha2 = 0.10
        for pref, denom in prefix_totals[2].items():
            if denom > 0:
                a = pref[0]
                row = np.full(vocab, alpha2, dtype=np.float64)
                for sym in range(vocab):
                    c_val = counts[2].get((a, sym), 0)
                    if c_val:
                        row[sym] += c_val
                term2[a, :] = row / (denom + alpha2 * vocab)

    term3 = np.broadcast_to(p1, (vocab, vocab, vocab)).copy()
    if order >= 3:
        alpha3 = 0.05
        c3 = counts[3]
        # Group non-zero 3-gram counts by 2-gram prefix
        by_pref3: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for gram, cnt in c3.items():
            by_pref3.setdefault((gram[0], gram[1]), []).append((gram[2], cnt))
        for pref, denom in prefix_totals[3].items():
            if denom > 0:
                a, b = pref
                row = np.full(vocab, alpha3, dtype=np.float64)
                for sym, cnt in by_pref3.get(pref, ()):
                    row[sym] += cnt
                term3[a, b, :] = row / (denom + alpha3 * vocab)

    term4 = np.broadcast_to(p1, (vocab, vocab, vocab, vocab)).copy()
    if order >= 4:
        alpha4 = 0.02
        c4 = counts[4]
        by_pref4: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
        for gram, cnt in c4.items():
            by_pref4.setdefault((gram[0], gram[1], gram[2]), []).append((gram[3], cnt))
        for pref, denom in prefix_totals[4].items():
            if denom > 0:
                a, b, c = pref
                row = np.full(vocab, alpha4, dtype=np.float64)
                for sym, cnt in by_pref4.get(pref, ()):
                    row[sym] += cnt
                term4[a, b, c, :] = row / (denom + alpha4 * vocab)

    prob1 = p1
    prob2 = w[0] * p1[None, :] + w[1] * term2 + (w[2] + w[3]) * p1[None, :]
    prob3 = (
        w[0] * p1[None, None, :]
        + w[1] * term2[None, :, :]
        + w[2] * term3
        + w[3] * p1[None, None, :]
    )
    prob4 = (
        w[0] * p1[None, None, None, :]
        + w[1] * term2[None, None, :, :]
        + w[2] * term3[None, :, :, :]
        + w[3] * term4
    )

    result = (
        np.ascontiguousarray(np.log(prob1), dtype=np.float32),
        np.ascontiguousarray(np.log(prob2), dtype=np.float32),
        np.ascontiguousarray(np.log(prob3), dtype=np.float32),
        np.ascontiguousarray(np.log(prob4), dtype=np.float32),
    )
    _LM_CACHE[cache_key] = result
    return result


def _as_int32_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int))


def _as_flt32_ptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _spaced_indices_to_latin(indices: Sequence[int]) -> str:
    return "".join(" " if r == rc.SPACE_TOKEN else lp_gematria.LATIN[r % rc.N_RUNES] for r in indices)


def lcs_ratio(a: Sequence[int], b: Sequence[int]) -> float:
    """Return Longest Common Subsequence ratio in [0, 1] via fast C++ linear-space DP."""
    la = len(a)
    lb = len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    arr_a = np.ascontiguousarray(a, dtype=np.int32)
    arr_b = np.ascontiguousarray(b, dtype=np.int32)
    lcs_len = int(_LIB.lcs_length_c(_as_int32_ptr(arr_a), la, _as_int32_ptr(arr_b), lb))
    return float(lcs_len) / float(max(la, lb))


def decode_v_delete(
    cipher: Sequence[int],
    key: Sequence[int],
    lm: dict[str, Any] | None = None,
    beam_width: int = 256,
    mode: str = "sub",
) -> dict[str, Any]:
    """Hidden-step C++ beam decoder for V-DELETE (surviving cipher aligned to Runeglish LM)."""
    if mode not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {_MODE_NAMES}")
    if not cipher or not key:
        raise ValueError("cipher and key must be non-empty")
    c_arr = np.ascontiguousarray([int(x) % rc.N_RUNES for x in cipher], dtype=np.int32)
    k_arr = np.ascontiguousarray([int(x) % rc.N_RUNES for x in key], dtype=np.int32)
    c_len = int(c_arr.size)
    lp1, lp2, lp3, lp4 = _get_dense_lm(lm, "unspaced")

    out_plain = np.empty(c_len, dtype=np.int32)
    out_kpos = np.empty(c_len, dtype=np.int32)
    out_del = ctypes.c_int(0)
    out_score = ctypes.c_double(0.0)

    rc_code = _LIB.decode_v_delete_c(
        _as_int32_ptr(c_arr), c_len,
        _as_int32_ptr(k_arr), int(k_arr.size),
        _MODES[mode], 0.187, int(beam_width), 4,
        _as_flt32_ptr(lp1), _as_flt32_ptr(lp2), _as_flt32_ptr(lp3), _as_flt32_ptr(lp4),
        _as_int32_ptr(out_plain), _as_int32_ptr(out_kpos),
        ctypes.byref(out_del), ctypes.byref(out_score),
    )
    if rc_code != 0:
        raise RuntimeError(f"decode_v_delete_c failed with code {rc_code}")

    plain_list = out_plain.tolist()
    return {
        "plain_idx": plain_list,
        "key_positions": out_kpos.tolist(),
        "deleted_count": int(out_del.value),
        "score": float(out_score.value),
        "mode": mode,
        "latin": lp_gematria.indices_to_latin(plain_list),
    }


def decode_v_silent(
    cipher: Sequence[int],
    key36: Sequence[int],
    lm: dict[str, Any] | None = None,
    beam_width: int = 256,
    mode: str = "sub",
    mod: int = 36,
) -> dict[str, Any]:
    """Hidden-step C++ beam decoder for V-SILENT over extended mod (29..mod-1 silent)."""
    if mode not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {_MODE_NAMES}")
    if mod < rc.N_RUNES:
        raise ValueError(f"mod must be >= {rc.N_RUNES}, got {mod}")
    if not cipher or not key36:
        raise ValueError("cipher and key36 must be non-empty")

    c_arr = np.ascontiguousarray([int(x) % rc.N_RUNES for x in cipher], dtype=np.int32)
    k_arr = np.ascontiguousarray([int(x) % mod for x in key36], dtype=np.int32)
    c_len = int(c_arr.size)
    lp1, lp2, lp3, lp4 = _get_dense_lm(lm, "spaced")

    out_plain = np.zeros(c_len, dtype=np.int32)
    out_kpos = np.zeros(c_len, dtype=np.int32)
    out_silent = ctypes.c_int(0)
    out_score = ctypes.c_double(0.0)

    rc_code = _LIB.decode_v_silent_c(
        _as_int32_ptr(c_arr), c_len,
        _as_int32_ptr(k_arr), int(k_arr.size),
        _MODES[mode], int(mod), 0.19, int(beam_width), 6,
        _as_flt32_ptr(lp1), _as_flt32_ptr(lp2), _as_flt32_ptr(lp3), _as_flt32_ptr(lp4),
        _as_int32_ptr(out_plain), _as_int32_ptr(out_kpos),
        ctypes.byref(out_silent), ctypes.byref(out_score),
    )
    if rc_code == -2:
        # Impossible mod-domain constraints under wrong key
        return {
            "plain_idx": [],
            "key_positions": [],
            "silent_count": 0,
            "score": float(out_score.value),
            "mode": mode,
            "mod": int(mod),
            "latin": "",
        }
    if rc_code != 0:
        raise RuntimeError(f"decode_v_silent_c failed with code {rc_code}")

    plain_list = out_plain.tolist()
    return {
        "plain_idx": plain_list,
        "key_positions": out_kpos.tolist(),
        "silent_count": int(out_silent.value),
        "score": float(out_score.value),
        "mode": mode,
        "mod": int(mod),
        "latin": _spaced_indices_to_latin(plain_list),
    }


def decode_v_twolayer(
    cipher: Sequence[int],
    key: Sequence[int],
    lm: dict[str, Any] | None = None,
    jump_penalty: float = 3.5,
    beam_width: int = 256,
    mode: str = "sub",
) -> dict[str, Any]:
    """Hidden-step C++ beam decoder for V-TWOLAYER (1- or 2-step jumps on would-be doublets)."""
    if mode not in _MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {_MODE_NAMES}")
    if not cipher or not key:
        raise ValueError("cipher and key must be non-empty")
    c_arr = np.ascontiguousarray([int(x) % rc.N_RUNES for x in cipher], dtype=np.int32)
    k_arr = np.ascontiguousarray([int(x) % rc.N_RUNES for x in key], dtype=np.int32)
    c_len = int(c_arr.size)
    lp1, lp2, lp3, lp4 = _get_dense_lm(lm, "unspaced")

    out_plain = np.empty(c_len, dtype=np.int32)
    out_kpos = np.empty(c_len, dtype=np.int32)
    out_jumps = ctypes.c_int(0)
    out_score = ctypes.c_double(0.0)

    rc_code = _LIB.decode_v_twolayer_c(
        _as_int32_ptr(c_arr), c_len,
        _as_int32_ptr(k_arr), int(k_arr.size),
        _MODES[mode], 0.20, float(jump_penalty), int(beam_width),
        _as_flt32_ptr(lp1), _as_flt32_ptr(lp2), _as_flt32_ptr(lp3), _as_flt32_ptr(lp4),
        _as_int32_ptr(out_plain), _as_int32_ptr(out_kpos),
        ctypes.byref(out_jumps), ctypes.byref(out_score),
    )
    if rc_code != 0:
        raise RuntimeError(f"decode_v_twolayer_c failed with code {rc_code}")

    plain_list = out_plain.tolist()
    return {
        "plain_idx": plain_list,
        "key_positions": out_kpos.tolist(),
        "jump_count": int(out_jumps.value),
        "score": float(out_score.value),
        "mode": mode,
        "latin": lp_gematria.indices_to_latin(plain_list),
    }


# ---------------------------------------------------------------------------
# C17 Constructions: V-PRODUCT, V-PREFIX, V-INTERVAL (state-hygienic)
# ---------------------------------------------------------------------------


def sim_v_product(plain: Sequence[int], key: Sequence[int], seed: int = 3301) -> dict[str, Any]:
    """C17 V-PRODUCT: 2-key product mod 53 with silent >=29 + anti-doublet re-keying."""
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    klen = len(key)
    mod = 53
    stride = 13
    cipher: list[int] = []
    key_offsets: list[int] = []
    plain_ref: list[int] = []
    j = 0
    for p in plain:
        p_val = int(p) % rc.N_RUNES
        u = j
        j += 1
        k_prod = (29 * int(key[u % klen]) + int(key[(u + stride) % klen])) % mod
        z = (p_val + k_prod) % mod
        if z >= rc.N_RUNES:
            continue
        if cipher and z == cipher[-1] and rng.random() >= 0.19:
            u = j
            j += 1
            k_prod = (29 * int(key[u % klen]) + int(key[(u + stride) % klen])) % mod
            z = (p_val + k_prod) % mod
            if z >= rc.N_RUNES:
                continue
        cipher.append(z)
        key_offsets.append(u)
        plain_ref.append(p_val)

    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    return {
        "cipher": cipher,
        "plain_ref": plain_ref,
        "doublets": doublets,
        "doublet_rate": doublets / max(1, len(cipher) - 1),
        "state": {
            "construction": "V-PRODUCT",
            "key_offsets": key_offsets,
            "mod": mod,
            "stride": stride,
        },
    }


def oracle_decode_v_product(cipher: Sequence[int], key: Sequence[int], state: dict[str, Any]) -> list[int]:
    """Hygienic oracle decoder for V-PRODUCT (rejects impossible decodes >= 29)."""
    klen = len(key)
    mod = int(state["mod"])
    stride = int(state["stride"])
    out: list[int] = []
    for c, u in zip(cipher, state["key_offsets"]):
        k_prod = (29 * int(key[u % klen]) + int(key[(u + stride) % klen])) % mod
        p = (int(c) - k_prod) % mod
        if p < rc.N_RUNES:
            out.append(p)
    return out


def sim_v_prefix(plain: Sequence[int], key: Sequence[int], seed: int = 3301) -> dict[str, Any]:
    """C17 V-PREFIX: prefix-consistency keyed anti-doublet filter over mod 29."""
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    klen = len(key)
    pmod = 7
    pkeep = 4
    cipher: list[int] = []
    key_positions: list[int] = []
    plain_ref: list[int] = []
    j = 0
    for p in plain:
        p_val = int(p) % rc.N_RUNES
        attempts = 0
        max_attempts = max(64, klen * 4)
        while True:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError("sim_v_prefix: key stream cannot satisfy prefix filter constraint")
            u = j
            j += 1
            c = (p_val + int(key[u % klen])) % rc.N_RUNES
            if ((c + int(key[(u + 1) % klen])) % pmod) >= pkeep:
                continue
            if cipher and c == cipher[-1] and rng.random() >= 0.19:
                continue
            break
        cipher.append(c)
        key_positions.append(u)
        plain_ref.append(p_val)

    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    return {
        "cipher": cipher,
        "plain_ref": plain_ref,
        "doublets": doublets,
        "doublet_rate": doublets / max(1, len(cipher) - 1),
        "state": {
            "construction": "V-PREFIX",
            "key_positions": key_positions,
            "prefix_mod": pmod,
            "prefix_keep": pkeep,
        },
    }


def oracle_decode_v_prefix(cipher: Sequence[int], key: Sequence[int], state: dict[str, Any]) -> list[int]:
    """Hygienic oracle decoder for V-PREFIX (validates key-prefix parity check)."""
    klen = len(key)
    pmod = int(state["prefix_mod"])
    pkeep = int(state["prefix_keep"])
    out: list[int] = []
    for c, u in zip(cipher, state["key_positions"]):
        c_val = int(c) % rc.N_RUNES
        if ((c_val + int(key[(u + 1) % klen])) % pmod) < pkeep:
            out.append((c_val - int(key[u % klen])) % rc.N_RUNES)
    return out


def sim_v_interval(plain: Sequence[int], key: Sequence[int], seed: int = 3301) -> dict[str, Any]:
    """C17 V-INTERVAL: cyclic interval-conditioned anti-doublet filter over mod 29."""
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    klen = len(key)
    width = 16
    cipher: list[int] = []
    key_positions: list[int] = []
    plain_ref: list[int] = []
    j = 0
    for p in plain:
        p_val = int(p) % rc.N_RUNES
        attempts = 0
        max_attempts = max(64, klen * 4)
        while True:
            attempts += 1
            if attempts > max_attempts:
                raise ValueError("sim_v_interval: key stream cannot satisfy interval filter constraint")
            u = j
            j += 1
            c = (p_val + int(key[u % klen])) % rc.N_RUNES
            if ((int(key[(u + 1) % klen]) - c) % rc.N_RUNES) >= width:
                continue
            if cipher and c == cipher[-1] and rng.random() >= 0.19:
                continue
            break
        cipher.append(c)
        key_positions.append(u)
        plain_ref.append(p_val)

    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    return {
        "cipher": cipher,
        "plain_ref": plain_ref,
        "doublets": doublets,
        "doublet_rate": doublets / max(1, len(cipher) - 1),
        "state": {
            "construction": "V-INTERVAL",
            "key_positions": key_positions,
            "interval_width": width,
        },
    }


def oracle_decode_v_interval(cipher: Sequence[int], key: Sequence[int], state: dict[str, Any]) -> list[int]:
    """Hygienic oracle decoder for V-INTERVAL (validates cyclic interval condition)."""
    klen = len(key)
    width = int(state["interval_width"])
    out: list[int] = []
    for c, u in zip(cipher, state["key_positions"]):
        c_val = int(c) % rc.N_RUNES
        if ((int(key[(u + 1) % klen]) - c_val) % rc.N_RUNES) < width:
            out.append((c_val - int(key[u % klen])) % rc.N_RUNES)
    return out


# ---------------------------------------------------------------------------
# Controls & Audits
# ---------------------------------------------------------------------------


def _load_emerson_runes(limit: int = 3000, include_spaces: bool = False) -> list[int]:
    path = common.UPSTREAM_DIR / "data" / "corpora" / "emerson_essays.txt"
    tokens = rc.text_to_runeglish_tokens(
        path.read_text(encoding="utf-8", errors="ignore"),
        include_spaces=include_spaces,
    )
    return tokens[:limit]


def _run_v_delete_controls(
    lp1_runes: list[int],
    emerson_runes: list[int],
    lm: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    rng = random.Random(20261201)
    lcs_vals: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    separated = 0
    wrong_key_fp = 0
    cases: list[dict[str, Any]] = []

    for idx in range(12):
        src = lp1_runes if idx % 2 == 0 else emerson_runes
        offset = (idx * 130) % max(1, len(src) - 200)
        plain = src[offset : offset + 180]
        mode = _MODE_NAMES[idx % 3]
        key = [rng.randrange(rc.N_RUNES) for _ in range(420)]
        wrong_key = [rng.randrange(rc.N_RUNES) for _ in range(420)]
        sim = rc.sim_v_delete(plain, key, delete_prob=0.187, seed=1000 + idx, mode=mode)
        dec_ok = decode_v_delete(sim["cipher"], key, lm=lm, beam_width=256, mode=mode)
        dec_bad = decode_v_delete(sim["cipher"], wrong_key, lm=lm, beam_width=256, mode=mode)
        lcs = lcs_ratio(dec_ok["plain_idx"], sim["survivor_plain"])
        lcs_vals.append(lcs)
        pos_scores.append(dec_ok["score"])
        neg_scores.append(dec_bad["score"])
        if dec_ok["score"] > dec_bad["score"]:
            separated += 1
        if dec_bad["score"] >= threshold:
            wrong_key_fp += 1
        cases.append(
            {
                "idx": idx,
                "source": "lp1" if idx % 2 == 0 else "emerson",
                "mode": mode,
                "lcs": round(lcs, 4),
                "pos_score": round(dec_ok["score"], 4),
                "neg_score": round(dec_bad["score"], 4),
                "deleted_true": len(sim["deleted_positions"]),
                "deleted_pred": dec_ok["deleted_count"],
            }
        )

    mean_lcs = sum(lcs_vals) / len(lcs_vals)
    min_lcs = min(lcs_vals)
    min_pos = min(pos_scores)
    pos_above = sum(1 for s in pos_scores if s >= threshold)
    passed = (
        mean_lcs >= 0.80
        and min_lcs >= 0.70
        and min_pos >= threshold
        and separated == len(cases)
        and wrong_key_fp == 0
    )
    return {
        "n_controls": len(cases),
        "mean_lcs": round(mean_lcs, 4),
        "min_lcs": round(min_lcs, 4),
        "min_pos_score": round(min_pos, 4),
        "max_neg_score": round(max(neg_scores), 4),
        "threshold": threshold,
        "pos_above_threshold": pos_above,
        "separation_rate": round(separated / len(cases), 4),
        "wrong_key_fp": wrong_key_fp,
        "passed": passed,
        "cases": cases[:4],
    }


def _run_v_silent_controls(
    lp1_spaced: list[int],
    emerson_spaced: list[int],
    lm: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    rng = random.Random(20261202)
    lcs_vals: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    separated = 0
    wrong_key_fp = 0
    cases: list[dict[str, Any]] = []

    for idx in range(12):
        src = lp1_spaced if idx % 2 == 0 else emerson_spaced
        offset = (idx * 150) % max(1, len(src) - 220)
        plain_ws = src[offset : offset + 210]
        mode = _MODE_NAMES[idx % 3]
        mod = (36, 36, 35, 37)[idx % 4]
        key_m = [rng.randrange(mod) for _ in range(520)]
        wrong_key_m = [rng.randrange(mod) for _ in range(520)]
        sim = rc.sim_v_silent(plain_ws, key_m, mod=mod, seed=2000 + idx, mode=mode)
        dec_ok = decode_v_silent(sim["cipher"], key_m, lm=lm, beam_width=256, mode=mode, mod=mod)
        dec_bad = decode_v_silent(sim["cipher"], wrong_key_m, lm=lm, beam_width=256, mode=mode, mod=mod)
        lcs = lcs_ratio(dec_ok["plain_idx"], sim["printed_plain"])
        lcs_vals.append(lcs)
        pos_scores.append(dec_ok["score"])
        neg_scores.append(dec_bad["score"])
        if dec_ok["score"] > dec_bad["score"]:
            separated += 1
        if dec_bad["score"] >= threshold:
            wrong_key_fp += 1
        cases.append(
            {
                "idx": idx,
                "source": "lp1" if idx % 2 == 0 else "emerson",
                "mode": mode,
                "mod": mod,
                "lcs": round(lcs, 4),
                "pos_score": round(dec_ok["score"], 4),
                "neg_score": round(dec_bad["score"], 4),
                "silent_true": len(sim["silent_positions"]),
                "silent_pred": dec_ok["silent_count"],
            }
        )

    mean_lcs = sum(lcs_vals) / len(lcs_vals)
    min_lcs = min(lcs_vals)
    min_pos = min(pos_scores)
    pos_above = sum(1 for s in pos_scores if s >= threshold)
    passed = (
        mean_lcs >= 0.80
        and min_lcs >= 0.70
        and min_pos >= threshold
        and separated == len(cases)
        and wrong_key_fp == 0
    )
    return {
        "n_controls": len(cases),
        "mean_lcs": round(mean_lcs, 4),
        "min_lcs": round(min_lcs, 4),
        "min_pos_score": round(min_pos, 4),
        "max_neg_score": round(max(neg_scores), 4),
        "threshold": threshold,
        "pos_above_threshold": pos_above,
        "separation_rate": round(separated / len(cases), 4),
        "wrong_key_fp": wrong_key_fp,
        "passed": passed,
        "cases": cases[:4],
    }


def _run_v_twolayer_c13_audit(
    ctx: dict[str, Any],
    lp1_runes: list[int],
    emerson_runes: list[int],
    lm: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    """V-TWOLAYER C13 identifiability audit at L=240 (small-alphabet LLR + jump decoder)."""
    q = ctx["q"]
    rng = random.Random(20261203)
    L = 240

    # Part 1: C13 labelled unigram LLR identifiability under V-TWOLAYER at L=240
    digit_w = [1.0 if i < 10 else 0.0 for i in range(29)]
    hex_w = [1.0 if i < 16 else 0.0 for i in range(29)]
    az_w = [1.0 if i < 26 else 0.0 for i in range(29)]
    families = {
        "decimal_digits": (digit_w, 10),
        "hex_digits": (hex_w, 16),
        "letters_az": (az_w, 26),
    }

    c13_results: dict[str, Any] = {}
    for fname, (weights, alph_size) in families.items():
        model = lp_stats.cipher_distribution(q, lp_stats.values_distribution(weights), "sub")
        llrs_pos: list[float] = []
        llrs_flat: list[float] = []
        for trial in range(20):
            off = (trial * 97) % max(1, len(lp1_runes) - L)
            plain = lp1_runes[off : off + L]
            key_small = [rng.randrange(alph_size) for _ in range(L + 80)]
            key_flat = [rng.randrange(29) for _ in range(L + 80)]
            sim_pos = rc.sim_v_twolayer(plain, key_small, jump_prob=0.20, seed=3000 + trial, mode="sub")
            sim_flat = rc.sim_v_twolayer(plain, key_flat, jump_prob=0.20, seed=3100 + trial, mode="sub")
            cnt_pos = [0] * 29
            cnt_flat = [0] * 29
            for r in sim_pos["cipher"]:
                cnt_pos[r] += 1
            for r in sim_flat["cipher"]:
                cnt_flat[r] += 1
            llrs_pos.append(lp_stats.unigram_llr(cnt_pos, model))
            llrs_flat.append(lp_stats.unigram_llr(cnt_flat, model))
        c13_results[fname] = {
            "L": L,
            "mean_own_llr": round(sum(llrs_pos) / len(llrs_pos), 3),
            "mean_flat_llr": round(sum(llrs_flat) / len(llrs_flat), 3),
            "flat_excluded_lt_minus2": sum(1 for x in llrs_flat if x <= -2.0),
            "own_false_exclusions": sum(1 for x in llrs_pos if x <= -2.0),
        }

    # Part 2: V-TWOLAYER hidden-jump decoder identifiability at L=240
    lcs_vals: list[float] = []
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    kpos_accs: list[float] = []
    separated = 0
    wrong_key_fp = 0
    for idx in range(12):
        src = lp1_runes if idx % 2 == 0 else emerson_runes
        off = (idx * 140) % max(1, len(src) - L)
        plain = src[off : off + L]
        mode = _MODE_NAMES[idx % 3]
        key = [rng.randrange(29) for _ in range(L + 120)]
        wrong_key = [rng.randrange(29) for _ in range(L + 120)]
        sim = rc.sim_v_twolayer(plain, key, jump_prob=0.20, seed=4000 + idx, mode=mode)
        dec_ok = decode_v_twolayer(sim["cipher"], key, lm=lm, jump_penalty=3.5, beam_width=256, mode=mode)
        dec_bad = decode_v_twolayer(sim["cipher"], wrong_key, lm=lm, jump_penalty=3.5, beam_width=256, mode=mode)
        lcs = lcs_ratio(dec_ok["plain_idx"], plain)
        kacc = sum(1 for a, b in zip(dec_ok["key_positions"], sim["key_positions"]) if a == b) / L
        lcs_vals.append(lcs)
        kpos_accs.append(kacc)
        pos_scores.append(dec_ok["score"])
        neg_scores.append(dec_bad["score"])
        if dec_ok["score"] > dec_bad["score"]:
            separated += 1
        if dec_bad["score"] >= threshold:
            wrong_key_fp += 1

    mean_lcs = sum(lcs_vals) / len(lcs_vals)
    min_lcs = min(lcs_vals)
    min_pos = min(pos_scores)
    pos_above = sum(1 for s in pos_scores if s >= threshold)
    passed = (
        mean_lcs >= 0.80
        and min_lcs >= 0.70
        and min_pos >= threshold
        and separated == 12
        and wrong_key_fp == 0
    )
    return {
        "window_len": L,
        "c13_alphabet_llr_under_twolayer": c13_results,
        "decoder_controls": {
            "n_controls": 12,
            "mean_lcs": round(mean_lcs, 4),
            "min_lcs": round(min_lcs, 4),
            "mean_key_pos_acc": round(sum(kpos_accs) / len(kpos_accs), 4),
            "min_pos_score": round(min_pos, 4),
            "max_neg_score": round(max(neg_scores), 4),
            "threshold": threshold,
            "pos_above_threshold": pos_above,
            "separation_rate": round(separated / 12.0, 4),
            "wrong_key_fp": wrong_key_fp,
        },
        "passed": passed,
    }


def _verify_c17_constructions(n_trials: int) -> dict[str, Any]:
    """Verify C17 law, opacity, readability, and state-hygiene across V-PRODUCT/PREFIX/INTERVAL."""
    constructions = (
        ("V-PRODUCT", sim_v_product, oracle_decode_v_product),
        ("V-PREFIX", sim_v_prefix, oracle_decode_v_prefix),
        ("V-INTERVAL", sim_v_interval, oracle_decode_v_interval),
    )
    summary: dict[str, Any] = {}
    all_passed = True

    for name, sim_fn, oracle_fn in constructions:
        dbl_rates: list[float] = []
        chi2_vals: list[float] = []
        ok_lcs: list[float] = []
        bad_lcs: list[float] = []
        hygiene_ok = True

        for t in range(n_trials):
            rng = random.Random(5000 + t)
            plain = [rng.randrange(rc.N_RUNES) for _ in range(2000)]
            key = [rng.randrange(rc.N_RUNES) for _ in range(4000)]
            wrong_key = [rng.randrange(rc.N_RUNES) for _ in range(4000)]

            res = sim_fn(plain, key, seed=3301 + t)
            c = res["cipher"]
            state = res["state"]
            dbl_rate = sum(1 for i in range(len(c) - 1) if c[i] == c[i + 1]) / max(1, len(c) - 1)
            dbl_rates.append(dbl_rate)

            counts = Counter(c)
            exp = len(c) / float(rc.N_RUNES)
            chi2 = sum((counts[r] - exp) ** 2 / exp for r in range(rc.N_RUNES))
            chi2_vals.append(chi2)

            rec_ok = oracle_fn(c, key, state)
            rec_bad = oracle_fn(c, wrong_key, state)
            ok_lcs.append(lcs_ratio(rec_ok, res["plain_ref"]))
            bad_lcs.append(lcs_ratio(rec_bad, res["plain_ref"]))

            # State hygiene check: no plaintext/key fields or values in state
            forbidden_keys = {"plain", "plain_ref", "key", "wrong_key", "key36"}
            if forbidden_keys & set(state.keys()):
                hygiene_ok = False
            for v in state.values():
                if v == plain or v == res["plain_ref"] or v == key:
                    hygiene_ok = False

        c17_law_ok = max(dbl_rates) < 0.018
        opacity_ok = (sum(chi2_vals) / len(chi2_vals)) < 65.0
        readability_ok = min(ok_lcs) >= 0.80 and max(bad_lcs) <= 0.25
        passed = c17_law_ok and opacity_ok and readability_ok and hygiene_ok
        if not passed:
            all_passed = False

        summary[name] = {
            "trials": n_trials,
            "mean_doublet_rate": round(sum(dbl_rates) / len(dbl_rates), 5),
            "max_doublet_rate": round(max(dbl_rates), 5),
            "mean_cipher_chi2_df28": round(sum(chi2_vals) / len(chi2_vals), 2),
            "min_right_key_lcs": round(min(ok_lcs), 4),
            "max_wrong_key_lcs": round(max(bad_lcs), 4),
            "c17_law_passed": c17_law_ok,
            "opacity_passed": opacity_ok,
            "readability_passed": readability_ok,
            "state_hygiene_passed": hygiene_ok,
            "passed": passed,
        }

    summary["all_passed"] = all_passed
    return summary


# ---------------------------------------------------------------------------
# LP2 Key-Stream Bank & OpenMP Sweep
# ---------------------------------------------------------------------------


def _cyclic_repeat(seq: Sequence[int], target_len: int) -> list[int]:
    if not seq:
        return [0] * target_len
    k = len(seq)
    return [int(seq[i % k]) for i in range(target_len)]


def _build_key_bank(
    ctx: dict[str, Any],
    target_len: int = 512,
    mod: int = rc.N_RUNES,
) -> list[dict[str, Any]]:
    """Build >= 100 diverse Cicada key streams modulo `mod` (preserving 29..mod-1 for V-SILENT)."""
    if mod < rc.N_RUNES:
        raise ValueError(f"mod must be >= {rc.N_RUNES}, got {mod}")
    include_spaces = mod > rc.N_RUNES
    bank: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()

    def add_key(name: str, category: str, raw: Sequence[int]) -> None:
        if not raw:
            return
        vals = [int(x) % mod for x in raw]
        key_full = _cyclic_repeat(vals, target_len)
        sig = tuple(key_full[:64])
        if sig in seen:
            return
        seen.add(sig)
        bank.append({"name": name, "category": category, "key": key_full})

    # 1. >= 35 LP1 / Cicada keywords (plus reversed)
    keywords = [
        "DIVINITY", "FIRFUMFERENFE", "CIRCUMFERENCE", "INSTAR", "PARABLE",
        "ANEND", "AWARNING", "WELCOME", "WISDOM", "SOMEWISDOM",
        "KNOWTHIS", "AKOAN", "ANINSTRUCTION", "THELOSSOFDIVINITY", "LIBERPRIMUS",
        "PRIMUS", "CICADA", "PRIMES", "TOTIENT", "SURFACE",
        "TUNNELING", "EMERGE", "PILGRIM", "MOBIUS", "EULER",
        "SHED", "WITHIN", "FOLLY", "COMMAND", "SACRED",
        "TRUTH", "CONSUME", "BELIEVE", "NOTHING", "SHADOWS",
        "AETHER", "BUFFER", "EMERSON", "CROWLEY", "WELCOMEPILGRIM",
        "CIRCUMFERENCES", "INSTRUCTION", "LOSS", "BEING",
    ]
    for kw in keywords:
        toks = rc.text_to_runeglish_tokens(kw, include_spaces=False)
        add_key(f"kw:{kw}", "keywords", toks)
        if len(toks) > 2:
            add_key(f"kw_rev:{kw}", "keywords", list(reversed(toks)))

    # 2. Numeric streams (reduced modulo `mod`)
    primes = lp_keys.prime_stream(target_len)
    add_key("num:primes", "numeric", primes)
    add_key("num:phi_primes", "numeric", [p - 1 for p in primes])
    add_key("num:primes_plus1", "numeric", [p + 1 for p in primes])
    for cname in ("pi", "e", "phi", "sqrt2", "sqrt3"):
        add_key(f"num:{cname}_b29", "numeric", lp_keys.constant_digits(cname, target_len, base=29))
        add_key(f"num:{cname}_b10", "numeric", lp_keys.constant_digits(cname, target_len, base=10))
        if mod != rc.N_RUNES:
            add_key(f"num:{cname}_b{mod}", "numeric", lp_keys.constant_digits(cname, target_len, base=mod))
    fib = [1, 1]
    while len(fib) < target_len:
        fib.append((fib[-1] + fib[-2]) % mod)
    add_key("num:fibonacci", "numeric", fib)
    luc = [2, 1]
    while len(luc) < target_len:
        luc.append((luc[-1] + luc[-2]) % mod)
    add_key("num:lucas", "numeric", luc)
    add_key("num:grid_bytes", "numeric", list(ctx["grid_bytes"]))
    add_key("num:grid_5bit", "numeric", lp_keys.grid_5bit(ctx["corpus"]))
    add_key("num:grid_digits", "numeric", lp_keys.grid_digits(ctx["corpus"]))
    ms05 = rc.extract_05_magic_square()
    flat_ms05 = [v for row in ms05["rows"] for v in row]
    add_key("num:05_magic_square", "numeric", flat_ms05)
    add_key("num:scan50_cuneiform", "numeric", [10, 7, 10, 3, 50, 5, 1])

    # 3. Local running-key texts (LP1, Emerson, Self-Reliance, Liber AL, Deor; retain SPACE_TOKEN=29 for mod>29)
    if include_spaces:
        lp1_plain: list[int] = []
        for w in ctx["plain_words"]:
            if lp1_plain:
                lp1_plain.append(rc.SPACE_TOKEN)
            lp1_plain.extend(w)
    else:
        lp1_plain = [r for w in ctx["plain_words"] for r in w]
    for off in (0, 120, 240):
        if off + target_len <= len(lp1_plain):
            add_key(f"text:lp1_off{off}", "running_key", lp1_plain[off : off + target_len])
    add_key("text:lp1_rev", "running_key", list(reversed(lp1_plain[:target_len])))

    corpora_dir = common.UPSTREAM_DIR / "data" / "corpora"
    for fname in ("emerson_essays.txt", "self_reliance.txt", "liber_al_vel_legis.txt", "deor_poem.txt"):
        txt = (corpora_dir / fname).read_text(encoding="utf-8", errors="ignore")
        toks = rc.text_to_runeglish_tokens(txt, include_spaces=include_spaces)
        for off in (0, 250, 600):
            if off + target_len <= len(toks):
                add_key(f"text:{fname}_off{off}", "running_key", toks[off : off + target_len])
        if len(toks) >= 64:
            add_key(f"text:{fname}_rev", "running_key", list(reversed(toks[:target_len])))

    # 4. OutGuess & PGP payloads (raw bytes reduced modulo `mod`, texts retain spaces for mod>29)
    og_dir = common.UPSTREAM_DIR / "data" / "outguess"
    for og_file in sorted(og_dir.iterdir()):
        raw_b = og_file.read_bytes()
        add_key(f"og_bytes:{og_file.name}", "outguess_pgp", list(raw_b[:target_len]))
        if og_file.suffix == ".txt":
            toks = rc.text_to_runeglish_tokens(raw_b.decode("utf-8", errors="ignore"), include_spaces=include_spaces)
            if len(toks) >= 16:
                add_key(f"og_runes:{og_file.name}", "outguess_pgp", toks)
    add_key("og:an_end_hash", "outguess_pgp", list(ctx["an_end_hash"]))

    for pgp_msg in rc.extract_local_pgp_messages():
        toks = rc.text_to_runeglish_tokens(pgp_msg["body"], include_spaces=include_spaces)
        if len(toks) >= 16:
            add_key(f"pgp_runes:{pgp_msg['id']}", "outguess_pgp", toks)
        add_key(f"pgp_bytes:{pgp_msg['id']}", "outguess_pgp", list(pgp_msg["body"].encode("utf-8")[:target_len]))

    # 5. Hash / PRNG streams (reduced modulo `mod`)
    for seed_str in ("3301", "DIVINITY", "FIRFUMFERENFE", "CIRCUMFERENCE", "7A35090F", "1033"):
        for algo in ("sha256", "sha512"):
            digest = hashlib.new(algo, seed_str.encode("utf-8")).digest()
            stream: list[int] = []
            cur = digest
            while len(stream) < target_len:
                stream.extend(b % mod for b in cur)
                cur = hashlib.new(algo, cur).digest()
            add_key(f"hash:{algo}:{seed_str}", "hash_prng", stream[:target_len])

    for s_int in (3301, 1033, 1, 0):
        prng = random.Random(s_int)
        add_key(f"prng:mt19937_{s_int}", "hash_prng", [prng.randrange(mod) for _ in range(target_len)])

    return bank


def _run_lp2_model_sweep(
    model_name: str,
    model_type: int,
    ciphers: list[tuple[str, list[int]]],
    key_banks_by_mod: dict[int, list[dict[str, Any]]],
    lm: dict[str, Any],
    mods_list: Sequence[int],
    beam_width: int,
    threshold: float,
    ctx: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run OpenMP sweep for one anti-doublet model over LP2 segments and verify top hits."""
    n_c = len(ciphers)
    n_m = len(_MODE_NAMES)

    c_offsets = np.zeros(n_c, dtype=np.int32)
    c_lens = np.zeros(n_c, dtype=np.int32)
    c_flat_list: list[int] = []
    for i, (_cname, c_seq) in enumerate(ciphers):
        c_offsets[i] = len(c_flat_list)
        c_lens[i] = len(c_seq)
        c_flat_list.extend(c_seq)
    c_flat = np.ascontiguousarray(c_flat_list, dtype=np.int32)

    modes_arr = np.asarray([_MODES[m] for m in _MODE_NAMES], dtype=np.int32)
    kind = "spaced" if model_type == 1 else "unspaced"
    lp1, lp2, lp3, lp4 = _get_dense_lm(lm, kind)

    if model_type == 0:
        param1, param2 = 0.187, 4.0
    elif model_type == 1:
        param1, param2 = 0.19, 6.0
    else:
        param1, param2 = 0.20, 3.5

    total_trials = 0
    best_score = float("-inf")
    best_meta: dict[str, Any] = {}
    all_candidates: list[dict[str, Any]] = []
    verified_hits: list[dict[str, Any]] = []
    category_best: dict[str, float] = {}
    keys_tested_per_mod: dict[str, int] = {}

    for mod in mods_list:
        mod_int = int(mod)
        key_bank = key_banks_by_mod[mod_int]
        n_k = len(key_bank)
        keys_tested_per_mod[str(mod_int)] = n_k

        k_offsets = np.zeros(n_k, dtype=np.int32)
        k_lens = np.zeros(n_k, dtype=np.int32)
        k_flat_list: list[int] = []
        for i, item in enumerate(key_bank):
            k_offsets[i] = len(k_flat_list)
            seq = item["key"]
            k_lens[i] = len(seq)
            k_flat_list.extend(seq)
        k_flat = np.ascontiguousarray(k_flat_list, dtype=np.int32)

        out_scores = np.empty(n_c * n_k * n_m, dtype=np.float64)
        ran = int(
            _LIB.sweep_alt_filters_c(
                model_type,
                n_c, _as_int32_ptr(c_flat), _as_int32_ptr(c_offsets), _as_int32_ptr(c_lens),
                n_k, _as_int32_ptr(k_flat), _as_int32_ptr(k_offsets), _as_int32_ptr(k_lens),
                _as_int32_ptr(modes_arr), n_m,
                mod_int, float(param1), float(param2), int(beam_width),
                _as_flt32_ptr(lp1), _as_flt32_ptr(lp2), _as_flt32_ptr(lp3), _as_flt32_ptr(lp4),
                out_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        total_trials += ran

        above_thresh = np.flatnonzero(out_scores >= threshold)
        top_set = list(np.argsort(out_scores)[::-1][:20])
        seen_idx: set[int] = set()
        inspect_indices: list[int] = []
        for idx_val in list(above_thresh) + top_set:
            iv = int(idx_val)
            if iv not in seen_idx:
                seen_idx.add(iv)
                inspect_indices.append(iv)
        inspect_indices.sort(key=lambda iv: float(out_scores[iv]), reverse=True)
        inspect_indices = inspect_indices[:20]

        for idx in inspect_indices:
            sc = float(out_scores[idx])
            m_idx = idx % n_m
            tmp = idx // n_m
            k_idx = tmp % n_k
            c_idx = tmp // n_k
            cname = ciphers[c_idx][0]
            kentry = key_bank[k_idx]
            mode = _MODE_NAMES[m_idx]
            cand = {
                "model": model_name,
                "mod": mod_int,
                "target": cname,
                "key_name": kentry["name"],
                "category": kentry["category"],
                "mode": mode,
                "score": round(sc, 5),
            }
            all_candidates.append(cand)
            if sc > best_score:
                best_score = sc
                best_meta = dict(cand)

        # Track per-category best scores
        scores_3d = out_scores.reshape(n_c, n_k, n_m)
        for k_idx, kentry in enumerate(key_bank):
            cat = kentry["category"]
            sub_max = float(np.max(scores_3d[:, k_idx, :]))
            if cat not in category_best or sub_max > category_best[cat]:
                category_best[cat] = sub_max

    all_candidates.sort(key=lambda d: d["score"], reverse=True)
    # Inspect up to 20 candidates >= threshold before truncating top_candidates to 5 for display
    to_verify = [c for c in all_candidates if c["score"] >= threshold][:20]
    for cand in to_verify:
        c_seq = dict(ciphers)[cand["target"]]
        k_bank_mod = key_banks_by_mod[cand["mod"]]
        k_seq = next(k["key"] for k in k_bank_mod if k["name"] == cand["key_name"])
        if model_type == 0:
            dec = decode_v_delete(c_seq, k_seq, lm=lm, beam_width=256, mode=cand["mode"])
        elif model_type == 1:
            dec = decode_v_silent(c_seq, k_seq, lm=lm, beam_width=256, mode=cand["mode"], mod=cand["mod"])
        else:
            dec = decode_v_twolayer(c_seq, k_seq, lm=lm, beam_width=256, mode=cand["mode"])
        ws = common.score_english_words(dec["latin"], ctx["wordlist"])
        cand["beam256_score"] = round(dec["score"], 5)
        cand["english_score"] = ws
        if dec["score"] >= threshold and (ws["match_fraction"] >= 0.45 or ws.get("unspaced_char_fraction", 0.0) >= 0.55):
            verified_hits.append(
                {
                    "stage": _STAGE_ID,
                    "model": model_name,
                    "mod": cand["mod"],
                    "target": cand["target"],
                    "key_name": cand["key_name"],
                    "mode": cand["mode"],
                    "score": round(dec["score"], 5),
                    "decoded_runes": [r for r in dec["plain_idx"] if r < rc.N_RUNES],
                    "preview": dec["latin"][:240],
                }
            )

    top_candidates = all_candidates[:5]
    summary = {
        "trials": total_trials,
        "mods_tested": [int(m) for m in mods_list],
        "segments_tested": [c[0] for c in ciphers],
        "keys_tested": max(keys_tested_per_mod.values()) if keys_tested_per_mod else 0,
        "keys_tested_per_mod": keys_tested_per_mod,
        "best_score": round(best_score, 5),
        "threshold": threshold,
        "best_candidate": best_meta,
        "category_best_scores": {k: round(v, 5) for k, v in sorted(category_best.items())},
        "top_candidates": top_candidates,
        "verified_hits": len(verified_hits),
    }
    return summary, verified_hits


def run(quick: bool = False) -> dict[str, Any]:
    """Run Stage BA controls, C13/C17 audits, and real LP2 sweeps."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()
    lm = rc.build_rune_lm(order=4)
    lp1_runes = [r for w in ctx["plain_words"] for r in w]
    lp1_spaced: list[int] = []
    for w in ctx["plain_words"]:
        if lp1_spaced:
            lp1_spaced.append(rc.SPACE_TOKEN)
        lp1_spaced.extend(w)
    emerson_runes = _load_emerson_runes(limit=3500, include_spaces=False)
    emerson_spaced = _load_emerson_runes(limit=5000, include_spaces=True)
    threshold = 0.25

    del_ctrl = _run_v_delete_controls(lp1_runes, emerson_runes, lm, threshold)
    sil_ctrl = _run_v_silent_controls(lp1_spaced, emerson_spaced, lm, threshold)
    two_audit = _run_v_twolayer_c13_audit(ctx, lp1_runes, emerson_runes, lm, threshold)
    c17_res = _verify_c17_constructions(n_trials=3 if quick else 10)

    segs = (7, 11, 15) if quick else common.TESTABLE_SEGMENTS
    ciphers = [(f"seg_{seg}", ctx["lp2_segments"][seg][:240]) for seg in segs]
    sil_mods = (36,) if quick else (35, 36, 37)
    all_mods = (rc.N_RUNES,) + sil_mods
    key_banks_by_mod: dict[int, list[dict[str, Any]]] = {}
    for m in all_mods:
        kb = _build_key_bank(ctx, target_len=480, mod=m)
        if quick:
            kb = kb[:48]
        key_banks_by_mod[m] = kb

    beam_sweep = 64 if quick else 96
    s_del, h_del = _run_lp2_model_sweep("V-DELETE", 0, ciphers, key_banks_by_mod, lm, (rc.N_RUNES,), beam_sweep, threshold, ctx)
    s_sil, h_sil = _run_lp2_model_sweep("V-SILENT", 1, ciphers, key_banks_by_mod, lm, sil_mods, beam_sweep, threshold, ctx)
    s_two, h_two = _run_lp2_model_sweep("V-TWOLAYER", 2, ciphers, key_banks_by_mod, lm, (rc.N_RUNES,), beam_sweep, threshold, ctx)

    all_hits = h_del + h_sil + h_two
    total_trials = s_del["trials"] + s_sil["trials"] + s_two["trials"]
    best_score = max(s_del["best_score"], s_sil["best_score"], s_two["best_score"])

    pos_ok = bool(del_ctrl["passed"] and sil_ctrl["passed"] and two_audit["passed"] and c17_res["all_passed"])
    neg_ok = bool(
        del_ctrl["wrong_key_fp"] == 0
        and sil_ctrl["wrong_key_fp"] == 0
        and two_audit["decoder_controls"]["wrong_key_fp"] == 0
    )
    controls_valid = pos_ok and neg_ok

    elapsed = time.perf_counter() - t0
    report: dict[str, Any] = {
        "stage": _STAGE_ID,
        "status": "HIT" if all_hits else "COMPLETED",
        "controls": {
            "valid": controls_valid,
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
            "details": {
                "v_delete_mean_lcs": del_ctrl["mean_lcs"],
                "v_silent_mean_lcs": sil_ctrl["mean_lcs"],
                "v_twolayer_mean_lcs": two_audit["decoder_controls"]["mean_lcs"],
                "c17_all_passed": c17_res["all_passed"],
            },
        },
        "trials": int(total_trials),
        "best_score": round(float(best_score), 5),
        "threshold": threshold,
        "hits": all_hits,
        "findings": {
            "v_delete_controls": del_ctrl,
            "v_silent_controls": sil_ctrl,
            "v_twolayer_c13_audit": two_audit,
            "c17_constructions": c17_res,
            "lp2_v_delete_sweep": s_del,
            "lp2_v_silent_sweep": s_sil,
            "lp2_v_twolayer_sweep": s_two,
        },
        "elapsed_sec": round(elapsed, 3),
    }
    common.write_report(_STAGE_ID, report)
    return report


if __name__ == "__main__":
    import json

    rep = run(quick=False)
    print(
        json.dumps(
            {
                "stage": rep["stage"],
                "status": rep["status"],
                "controls_valid": rep["controls"]["valid"],
                "trials": rep["trials"],
                "best_score": rep["best_score"],
                "threshold": rep["threshold"],
                "hits": len(rep["hits"]),
                "elapsed_sec": rep["elapsed_sec"],
            },
            indent=2,
        )
    )

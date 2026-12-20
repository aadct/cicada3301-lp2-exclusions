"""Stage BB: Transposition, fake spaces, order-free IoC, and 8-register panel (Direction 2)."""

from __future__ import annotations

import ctypes
import hashlib
import math
import random
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import common, round2_common
from .common import ALL_LP2_SEGMENTS, TESTABLE_SEGMENTS, UPSTREAM_DIR, load_lp_context, write_report
from .round2_common import (
    N_RUNES,
    REGISTER_NAMES,
    REGISTER_PROFILES,
    build_extended_seed_corpus,
    build_rune_lm,
    compile_shared_lib,
    extract_05_magic_square,
    extract_local_pgp_messages,
    score_lm_sequence,
    score_register_llr,
    sim_keyskip,
    sim_v_twolayer,
    text_to_runeglish_tokens,
)
from tools.lpcore import keys as lp_keys  # noqa: E402

STAGE_ID = "stage_bb_transposition_registers"
_DIR = Path(__file__).resolve().parent
_CPP_PATH = _DIR / "stage_bb_engine.cpp"
_LIB_PATH = _DIR / "libstage_bb.so"

_MODE_TO_INT = {"sub": 0, "add": 1, "beaufort": 2}
_SKIP_TO_MAX_STEP = {"no_skip": 1, "keyskip1": 2, "keyskip2": 4}
_Z_THRESHOLD = 6.0


def _load_lib() -> ctypes.CDLL:
    compile_shared_lib(_CPP_PATH, _LIB_PATH)
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)

    lib.word_length_mi_c.argtypes = [c_int_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, c_dbl_p]
    lib.word_length_mi_c.restype = ctypes.c_int

    lib.score_orderfree_ioc_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        c_dbl_p, c_int_p,
    ]
    lib.score_orderfree_ioc_c.restype = ctypes.c_int

    lib.sweep_orderfree_ioc_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, c_int_p, c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int,
        c_dbl_p, c_dbl_p, c_int_p,
    ]
    lib.sweep_orderfree_ioc_c.restype = ctypes.c_int

    lib.sweep_stream_offsets_c.argtypes = [
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int, ctypes.c_int,
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        c_int_p, ctypes.c_int,
        ctypes.c_int,
        c_dbl_p, c_dbl_p, c_int_p,
    ]
    lib.sweep_stream_offsets_c.restype = ctypes.c_int

    lib.score_lag_ioc_c.argtypes = [c_int_p, ctypes.c_int, ctypes.c_int, c_dbl_p]
    lib.score_lag_ioc_c.restype = ctypes.c_int
    return lib


_LIB = _load_lib()


def word_length_mi(lengths: Sequence[int], n_perm: int = 1000, seed: int = 3301) -> dict[str, Any]:
    """Compute lag-1 and lag-2 word-length mutual information and permutation z-scores."""
    if n_perm <= 0:
        raise ValueError(f"n_perm must be positive, got {n_perm}")
    seq = [int(x) for x in lengths]
    n = len(seq)
    if n < 4:
        return {
            "n": n,
            "n_perm": n_perm,
            "mi_lag1": 0.0,
            "perm_mean_lag1": 0.0,
            "perm_sd_lag1": 0.0,
            "z": 0.0,
            "z_lag1": 0.0,
            "p_value_lag1": 1.0,
            "mi_lag2": 0.0,
            "perm_mean_lag2": 0.0,
            "perm_sd_lag2": 0.0,
            "z_lag2": 0.0,
            "p_value_lag2": 1.0,
            "mean_len": sum(seq) / n if n else 0.0,
            "sd_len": 0.0,
        }

    arr = (ctypes.c_int * n)(*seq)
    out = (ctypes.c_double * 10)()
    rc_code = _LIB.word_length_mi_c(arr, n, int(n_perm), int(seed), out)
    if rc_code != 0:
        raise RuntimeError(f"word_length_mi_c failed with code {rc_code}")

    mean_len = sum(seq) / n
    var_len = sum((x - mean_len) ** 2 for x in seq) / n
    return {
        "n": n,
        "n_perm": int(n_perm),
        "mi_lag1": float(out[0]),
        "perm_mean_lag1": float(out[1]),
        "perm_sd_lag1": float(out[2]),
        "z": float(out[3]),
        "z_lag1": float(out[3]),
        "p_value_lag1": float(out[4]),
        "mi_lag2": float(out[5]),
        "perm_mean_lag2": float(out[6]),
        "perm_sd_lag2": float(out[7]),
        "z_lag2": float(out[8]),
        "p_value_lag2": float(out[9]),
        "mean_len": float(mean_len),
        "sd_len": float(math.sqrt(var_len)),
    }


def _transposition_perm(n: int, kind: str, param: Any) -> list[int]:
    """Return permutation `perm` of `0..n-1` such that `out[i] = seq[perm[i]]`."""
    if n <= 1:
        return list(range(n))
    norm_kind = kind.strip().lower()

    if norm_kind in ("reverse", "reversal"):
        return list(range(n - 1, -1, -1))

    if norm_kind == "columnar":
        if isinstance(param, (tuple, list)):
            if len(param) != 2:
                raise ValueError(f"columnar tuple param must be (width, col_order), got {param!r}")
            w = int(param[0])
            col_order = [int(c) for c in param[1]]
            if w <= 0:
                raise ValueError(f"columnar width must be positive, got {w}")
            if sorted(col_order) != list(range(w)):
                raise ValueError(f"col_order must be a permutation of 0..{w - 1}, got {col_order!r}")
        else:
            w = int(param)
            col_order = list(range(w))
        if w <= 1:
            return list(range(n))
        if w >= n and col_order == list(range(w)):
            return list(range(n))
        perm: list[int] = []
        for col in col_order:
            for idx in range(col, n, w):
                perm.append(idx)
        return perm

    if norm_kind == "rail_fence":
        r = int(param)
        if r <= 1 or r >= n:
            return list(range(n))
        rails: list[list[int]] = [[] for _ in range(r)]
        rail = 0
        step = 1
        for i in range(n):
            rails[rail].append(i)
            if rail == 0:
                step = 1
            elif rail == r - 1:
                step = -1
            rail += step
        return [idx for row in rails for idx in row]

    if norm_kind == "block_reverse":
        b = int(param)
        if b <= 1:
            return list(range(n))
        perm = []
        for start in range(0, n, b):
            end = min(n, start + b)
            perm.extend(range(end - 1, start - 1, -1))
        return perm

    if norm_kind in ("boustrophedon", "route_boustrophedon"):
        w = int(param)
        if w <= 1:
            return list(range(n))
        perm = []
        rows = (n + w - 1) // w
        for row in range(rows):
            start = row * w
            end = min(n, start + w)
            if row % 2 == 0:
                perm.extend(range(start, end))
            else:
                perm.extend(range(end - 1, start - 1, -1))
        return perm

    if norm_kind == "route_snake_col":
        w = int(param)
        if w <= 1 or w >= n:
            return list(range(n))
        rows = (n + w - 1) // w
        perm = []
        for col in range(w):
            row_iter = range(rows) if col % 2 == 0 else range(rows - 1, -1, -1)
            for row in row_iter:
                idx = row * w + col
                if idx < n:
                    perm.append(idx)
        return perm

    if norm_kind in ("spiral", "route_spiral"):
        w = int(param)
        if w <= 1:
            return list(range(n))
        rows = (n + w - 1) // w
        top, bottom, left, right = 0, rows - 1, 0, w - 1
        perm = []
        while top <= bottom and left <= right:
            for c in range(left, right + 1):
                idx = top * w + c
                if idx < n:
                    perm.append(idx)
            top += 1
            for r in range(top, bottom + 1):
                idx = r * w + right
                if idx < n:
                    perm.append(idx)
            right -= 1
            if top <= bottom:
                for c in range(right, left - 1, -1):
                    idx = bottom * w + c
                    if idx < n:
                        perm.append(idx)
                bottom -= 1
            if left <= right:
                for r in range(bottom, top - 1, -1):
                    idx = r * w + left
                    if idx < n:
                        perm.append(idx)
                left += 1
        return perm

    if norm_kind in ("diagonal", "route_diagonal"):
        w = int(param)
        if w <= 1:
            return list(range(n))
        rows = (n + w - 1) // w
        perm = []
        for d in range(rows + w - 1):
            r_start = max(0, d - (w - 1))
            r_end = min(rows - 1, d)
            for r in range(r_start, r_end + 1):
                c = d - r
                idx = r * w + c
                if idx < n:
                    perm.append(idx)
        return perm

    raise ValueError(f"Unknown transposition kind {kind!r}")


def apply_transposition(seq: Sequence[int], kind: str, param: Any = 1, inverse: bool = False) -> list[int]:
    """Apply a classical transposition (or its exact inverse) to `seq`."""
    data = list(seq)
    n = len(data)
    perm = _transposition_perm(n, kind, param)
    if not inverse:
        return [data[idx] for idx in perm]
    out = [data[0]] * n if n else []
    for out_pos, src_idx in enumerate(perm):
        out[src_idx] = data[out_pos]
    return out


def score_orderfree_ioc(
    cipher: Sequence[int],
    key: Sequence[int],
    mode: str = "sub",
    skip_variant: str = "keyskip1",
    f_interrupter: bool = False,
    *,
    beam_width: int = 32,
    n_null: int = 24,
    seed: int = 3301,
    return_decoded: bool = False,
) -> dict[str, Any]:
    """Order-free, alphabet-free IoC + chi2 detector with skip-sync beam alignment."""
    if mode not in _MODE_TO_INT:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {tuple(_MODE_TO_INT)}")
    if skip_variant not in _SKIP_TO_MAX_STEP:
        raise ValueError(
            f"Unknown skip_variant {skip_variant!r}; expected one of {tuple(_SKIP_TO_MAX_STEP)}"
        )
    if len(cipher) < 2:
        raise ValueError("cipher must contain at least 2 runes")
    if not key:
        raise ValueError("key must not be empty")

    n = len(cipher)
    klen = len(key)
    c_arr = (ctypes.c_int * n)(*[int(x) % N_RUNES for x in cipher])
    k_arr = (ctypes.c_int * klen)(*[int(x) % N_RUNES for x in key])
    out_stats = (ctypes.c_double * 8)()
    dec_arr = (ctypes.c_int * n)() if return_decoded else None

    rc_code = _LIB.score_orderfree_ioc_c(
        c_arr,
        n,
        k_arr,
        klen,
        _MODE_TO_INT[mode],
        _SKIP_TO_MAX_STEP[skip_variant],
        1 if f_interrupter else 0,
        int(beam_width),
        int(n_null),
        int(seed),
        out_stats,
        dec_arr,
    )
    if rc_code != 0:
        raise RuntimeError(f"score_orderfree_ioc_c failed with code {rc_code}")

    res: dict[str, Any] = {
        "n": n,
        "ioc": float(out_stats[0]),
        "chi2": float(out_stats[1]),
        "z": float(out_stats[2]),
        "z_raw": float(out_stats[3]),
        "skips_estimated": int(round(out_stats[4])),
        "null_mean_ioc": float(out_stats[5]),
        "null_sd_ioc": float(out_stats[6]),
        "p_value": float(out_stats[7]),
        "mode": mode,
        "skip_variant": skip_variant,
        "f_interrupter": bool(f_interrupter),
    }
    if dec_arr is not None:
        res["decoded"] = list(dec_arr)
    return res


@lru_cache(maxsize=1)
def _get_cached_lm() -> dict[str, Any]:
    return build_rune_lm(order=4)


@lru_cache(maxsize=1)
def _register_null_params() -> dict[str, tuple[float, float]]:
    log_u = math.log(1.0 / N_RUNES)
    params: dict[str, tuple[float, float]] = {}
    for reg in REGISTER_NAMES:
        prof = REGISTER_PROFILES[reg]
        vals = [math.log(prof[r]) - log_u for r in range(N_RUNES)]
        mu = sum(vals) / N_RUNES
        var = sum((v - mu) ** 2 for v in vals) / N_RUNES
        params[reg] = (mu, math.sqrt(var))
    return params


def score_all_registers(runes: Sequence[int]) -> dict[str, Any]:
    """Score a rune sequence across all 8 language/script registers (LLR, z, and LM orientation)."""
    seq = [int(r) % N_RUNES for r in runes if 0 <= int(r) < N_RUNES]
    n = len(seq)
    null_params = _register_null_params()
    per_register: dict[str, dict[str, float]] = {}
    llrs: dict[str, float] = {}
    z_scores: dict[str, float] = {}

    for reg in REGISTER_NAMES:
        total_llr = float(score_register_llr(seq, reg))
        mu, sd = null_params[reg]
        z = (total_llr - n * mu) / (math.sqrt(n) * sd) if n > 0 and sd > 0.0 else 0.0
        llrs[reg] = total_llr
        z_scores[reg] = float(z)
        per_register[reg] = {
            "total_llr": total_llr,
            "llr_per_rune": total_llr / n if n else 0.0,
            "z": float(z),
        }

    lm = _get_cached_lm()
    lm_fwd = float(score_lm_sequence(lm, seq)) if n > 0 else 0.0
    lm_rev = float(score_lm_sequence(lm, seq[::-1])) if n > 0 else 0.0

    best_reg = max(REGISTER_NAMES, key=lambda r: z_scores[r]) if n > 0 else REGISTER_NAMES[0]
    if best_reg in ("EN_RUNEGLISH", "EN_REVERSED") and lm_rev > lm_fwd + 1e-6:
        best_reg = "EN_REVERSED"
    elif best_reg in ("EN_RUNEGLISH", "EN_REVERSED"):
        best_reg = "EN_RUNEGLISH"

    return {
        "n": n,
        "per_register": per_register,
        "llrs": llrs,
        "z_scores": z_scores,
        "lm_forward_per_rune": lm_fwd,
        "lm_reversed_per_rune": lm_rev,
        "best_register": best_reg,
        "best_llr": llrs[best_reg],
        "best_z": z_scores[best_reg],
    }


def _score_lag_ioc_cpp(seq: Sequence[int], max_lag: int = 40) -> dict[str, Any]:
    n = len(seq)
    if n < 8:
        return {
            "best_lag_ioc": 0.0,
            "best_lag": 1,
            "best_lag_z": 0.0,
            "lag1_ioc": 0.0,
            "lag1_z": 0.0,
            "best_col_ioc": 0.0,
            "best_col_period": 2,
            "best_col_z": 0.0,
        }
    arr = (ctypes.c_int * n)(*[int(x) % N_RUNES for x in seq])
    out = (ctypes.c_double * 8)()
    rc_code = _LIB.score_lag_ioc_c(arr, n, int(max_lag), out)
    if rc_code != 0:
        raise RuntimeError(f"score_lag_ioc_c failed with code {rc_code}")
    return {
        "best_lag_ioc": float(out[0]),
        "best_lag": int(round(out[1])),
        "best_lag_z": float(out[2]),
        "lag1_ioc": float(out[3]),
        "lag1_z": float(out[4]),
        "best_col_ioc": float(out[5]),
        "best_col_period": int(round(out[6])),
        "best_col_z": float(out[7]),
    }


def _sweep_keys_cpp(
    cipher: Sequence[int],
    keys: Sequence[Sequence[int]],
    modes: Sequence[str],
    skip_variants: Sequence[str],
    f_ints: Sequence[bool],
    beam_width: int = 16,
) -> tuple[list[float], list[float], list[int]]:
    n = len(cipher)
    n_keys = len(keys)
    c_arr = (ctypes.c_int * n)(*[int(x) % N_RUNES for x in cipher])
    flat: list[int] = []
    offsets: list[int] = []
    lens: list[int] = []
    for k in keys:
        offsets.append(len(flat))
        lens.append(len(k))
        flat.extend(int(x) % N_RUNES for x in k)

    k_flat = (ctypes.c_int * max(1, len(flat)))(*flat) if flat else (ctypes.c_int * 1)(0)
    k_offs = (ctypes.c_int * n_keys)(*offsets)
    k_lens = (ctypes.c_int * n_keys)(*lens)
    m_arr = (ctypes.c_int * len(modes))(*[_MODE_TO_INT[m] for m in modes])
    s_arr = (ctypes.c_int * len(skip_variants))(*[_SKIP_TO_MAX_STEP[sv] for sv in skip_variants])
    f_arr = (ctypes.c_int * len(f_ints))(*[1 if f else 0 for f in f_ints])

    total = n_keys * len(modes) * len(skip_variants) * len(f_ints)
    out_ioc = (ctypes.c_double * total)()
    out_z = (ctypes.c_double * total)()
    out_sk = (ctypes.c_int * total)()

    rc_code = _LIB.sweep_orderfree_ioc_c(
        c_arr, n,
        k_flat, k_offs, k_lens, n_keys,
        m_arr, len(modes),
        s_arr, len(skip_variants),
        f_arr, len(f_ints),
        int(beam_width),
        out_ioc, out_z, out_sk,
    )
    if rc_code != 0:
        raise RuntimeError(f"sweep_orderfree_ioc_c failed with code {rc_code}")
    return list(out_ioc), list(out_z), list(out_sk)


def _sweep_stream_offsets_cpp(
    cipher: Sequence[int],
    stream: Sequence[int],
    offsets: Sequence[int],
    key_slice_len: int,
    modes: Sequence[str],
    skip_variants: Sequence[str],
    f_ints: Sequence[bool],
    beam_width: int = 16,
) -> tuple[list[float], list[float], list[int]]:
    n = len(cipher)
    slen = len(stream)
    noffs = len(offsets)
    c_arr = (ctypes.c_int * n)(*[int(x) % N_RUNES for x in cipher])
    st_arr = (ctypes.c_int * slen)(*[int(x) % N_RUNES for x in stream])
    off_arr = (ctypes.c_int * noffs)(*[int(o) for o in offsets])
    m_arr = (ctypes.c_int * len(modes))(*[_MODE_TO_INT[m] for m in modes])
    s_arr = (ctypes.c_int * len(skip_variants))(*[_SKIP_TO_MAX_STEP[sv] for sv in skip_variants])
    f_arr = (ctypes.c_int * len(f_ints))(*[1 if f else 0 for f in f_ints])

    total = noffs * len(modes) * len(skip_variants) * len(f_ints)
    out_ioc = (ctypes.c_double * total)()
    out_z = (ctypes.c_double * total)()
    out_sk = (ctypes.c_int * total)()

    rc_code = _LIB.sweep_stream_offsets_c(
        c_arr, n,
        st_arr, slen,
        off_arr, noffs, int(key_slice_len),
        m_arr, len(modes),
        s_arr, len(skip_variants),
        f_arr, len(f_ints),
        int(beam_width),
        out_ioc, out_z, out_sk,
    )
    if rc_code != 0:
        raise RuntimeError(f"sweep_stream_offsets_c failed with code {rc_code}")
    return list(out_ioc), list(out_z), list(out_sk)


def _get_orderfree_null_baseline(
    coarse_n: int,
    skip_variant: str,
    f_interrupter: bool,
    beam_width: int,
    n_null: int,
    cache: dict[tuple[int, str, bool, int], tuple[float, float]],
) -> tuple[float, float]:
    """Return cached (null_mean_ioc, null_sd_ioc) for a given order-free scoring regime."""
    ckey = (coarse_n, skip_variant, bool(f_interrupter), int(beam_width))
    if ckey in cache:
        return cache[ckey]
    if skip_variant == "no_skip" and not f_interrupter:
        denom_pairs = float(coarse_n) * float(coarse_n - 1)
        val = (1.0 / N_RUNES, math.sqrt(56.0 / (841.0 * denom_pairs)))
        cache[ckey] = val
        return val
    cal_rng = random.Random(3301 + coarse_n * 17 + beam_width)
    dummy_c = [cal_rng.randrange(N_RUNES) for _ in range(coarse_n)]
    dummy_k = [cal_rng.randrange(N_RUNES) for _ in range(coarse_n + 256)]
    res = score_orderfree_ioc(
        dummy_c,
        dummy_k,
        mode="sub",
        skip_variant=skip_variant,
        f_interrupter=f_interrupter,
        beam_width=beam_width,
        n_null=n_null,
        seed=3301,
        return_decoded=False,
    )
    val = (float(res["null_mean_ioc"]), float(res["null_sd_ioc"]))
    cache[ckey] = val
    return val


def _stratify_candidates(
    candidates: Sequence[dict[str, Any]],
    group_fn: Any,
    sig_fn: Any,
    per_group: int,
    total_cap: int,
) -> list[dict[str, Any]]:
    """Deduplicate by signature, guarantee top `per_group` per stratum, and fill up to `total_cap`."""
    best_by_sig: dict[Any, dict[str, Any]] = {}
    for cand in candidates:
        sig = sig_fn(cand)
        prev = best_by_sig.get(sig)
        if prev is None or cand["coarse_z"] > prev["coarse_z"]:
            best_by_sig[sig] = cand

    deduped = sorted(best_by_sig.values(), key=lambda d: d["coarse_z"], reverse=True)
    selected: list[dict[str, Any]] = []
    selected_sigs: set[Any] = set()
    groups: dict[Any, list[dict[str, Any]]] = {}
    for cand in deduped:
        groups.setdefault(group_fn(cand), []).append(cand)

    for gkey in sorted(groups):
        for cand in groups[gkey][:per_group]:
            sig = sig_fn(cand)
            if sig not in selected_sigs:
                selected_sigs.add(sig)
                selected.append(cand)

    for cand in deduped:
        if len(selected) >= total_cap:
            break
        sig = sig_fn(cand)
        if sig not in selected_sigs:
            selected_sigs.add(sig)
            selected.append(cand)

    selected.sort(key=lambda d: d["coarse_z"], reverse=True)
    return selected[:total_cap]


def _first_n_primes_and_phi(count: int) -> tuple[list[int], list[int]]:
    primes: list[int] = []
    phi: list[int] = []
    p_gen = lp_keys.primes()
    for _ in range(count):
        p = next(p_gen)
        primes.append(p % N_RUNES)
        phi.append((p - 1) % N_RUNES)
    return primes, phi


def _build_local_running_keys(ctx: dict[str, Any]) -> list[tuple[str, list[int]]]:
    corpora_dir = UPSTREAM_DIR / "data" / "corpora"
    entries: list[tuple[str, list[int]]] = []

    lp1_plain = [r for w in ctx["plain_words"] for r in w]
    if lp1_plain:
        entries.append(("lp1_plaintext", lp1_plain))

    for fname in ("emerson_essays.txt", "self_reliance.txt", "liber_al_vel_legis.txt", "deor_poem.txt"):
        fpath = corpora_dir / fname
        if fpath.is_file():
            raw = fpath.read_text(encoding="utf-8", errors="ignore")
            if fname == "emerson_essays.txt":
                raw = round2_common._strip_gutenberg_boilerplate(raw)
            toks = text_to_runeglish_tokens(raw, include_spaces=False)
            if len(toks) > 14000:
                for off in range(0, min(len(toks) - 13000, 60000), 5000):
                    entries.append((f"{fname}@off{off}", toks[off : off + 14000]))
            else:
                entries.append((fname, toks))

    pgps = extract_local_pgp_messages()
    pgp_concat: list[int] = []
    for blk in pgps:
        btoks = text_to_runeglish_tokens(blk["body"], include_spaces=False)
        if len(btoks) >= 20:
            entries.append((f"pgp:{blk['id']}", btoks))
            pgp_concat.extend(btoks)
    if pgp_concat:
        entries.append(("pgp_all_concat", pgp_concat))

    grid_b = [b % N_RUNES for b in ctx["grid_bytes"]]
    if grid_b:
        entries.append(("grid_bytes_mod29", grid_b))
    an_end_b = [b % N_RUNES for b in ctx["an_end_hash"]]
    if an_end_b:
        entries.append(("an_end_hash_mod29", an_end_b))

    try:
        sq = extract_05_magic_square()
        flat_sq = [v % N_RUNES for row in sq["rows"] for v in row]
        entries.append(("page05_magic_square_mod29", flat_sq))
    except Exception:
        pass

    return [(name, seq) for name, seq in entries if seq]


def _run_word_length_forensics(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    corpus = ctx["corpus"]
    lp1_wl = [len(w.runes) for w in corpus.rune_words() if w.segment < 7]
    lp2_wl = [len(w.runes) for w in corpus.rune_words() if w.segment in ALL_LP2_SEGMENTS]

    n_perm = 400 if quick else 1000
    lp1_res = word_length_mi(lp1_wl, n_perm=n_perm, seed=3301)
    lp2_res = word_length_mi(lp2_wl, n_perm=n_perm, seed=3301)

    per_segment: dict[str, Any] = {}
    for seg in TESTABLE_SEGMENTS:
        seg_wl = [len(w.runes) for w in corpus.rune_words(segment=seg)]
        if len(seg_wl) >= 16:
            per_segment[str(seg)] = word_length_mi(seg_wl, n_perm=300 if quick else 500, seed=3301 + seg)

    # Held-out English corpora word lengths (prose controls + Old English verse reference)
    corpora_dir = UPSTREAM_DIR / "data" / "corpora"
    corpora_res: dict[str, Any] = {}
    prose_corpora = ("emerson_essays.txt", "self_reliance.txt", "liber_al_vel_legis.txt")
    for fname in (*prose_corpora, "deor_poem.txt"):
        raw = (corpora_dir / fname).read_text(encoding="utf-8", errors="ignore")
        if fname == "emerson_essays.txt":
            raw = round2_common._strip_gutenberg_boilerplate(raw)
        toks = text_to_runeglish_tokens(raw, include_spaces=True)
        wls: list[int] = []
        cur = 0
        for t in toks:
            if t == round2_common.SPACE_TOKEN:
                if cur > 0:
                    wls.append(cur)
                    cur = 0
            else:
                cur += 1
        if cur > 0:
            wls.append(cur)
        wls = wls[:2500]
        corpora_res[fname] = word_length_mi(wls, n_perm=300 if quick else 500, seed=3301)

    # Null control: shuffled LP1 word lengths (20 seeds)
    rng = random.Random(3301)
    shuf_zs: list[float] = []
    for i in range(20):
        sh = lp1_wl[:]
        rng.shuffle(sh)
        shuf_zs.append(word_length_mi(sh, n_perm=200, seed=4000 + i)["z"])
    null_fpr = sum(1 for z in shuf_zs if z >= 2.5) / len(shuf_zs)

    # Inverse transposition search over LP2 word lengths
    wl_trans_best = {"kind": "none", "param": 0, "z": lp2_res["z"]}
    wl_trans_trials = 0
    wl_candidates: list[tuple[str, Any]] = [("reverse", 1)]
    wl_candidates.extend(("columnar", w) for w in range(2, 17))
    wl_candidates.extend(("rail_fence", r) for r in range(2, 16))
    wl_candidates.extend(("boustrophedon", w) for w in range(2, 17))
    wl_candidates.extend(("spiral", w) for w in range(2, 17))
    wl_candidates.extend(("diagonal", w) for w in range(2, 17))
    wl_candidates.extend(("block_reverse", b) for b in range(2, 30))

    for kind, param in wl_candidates:
        inv_wl = apply_transposition(lp2_wl, kind, param, inverse=True)
        res = word_length_mi(inv_wl, n_perm=200, seed=3301)
        wl_trans_trials += 1
        if res["z"] > wl_trans_best["z"]:
            wl_trans_best = {"kind": kind, "param": param, "z": res["z"], "mi_lag1": res["mi_lag1"]}

    pos_ok = (
        lp1_res["z"] > 2.0
        and all(corpora_res[fn]["z"] > 2.0 for fn in prose_corpora)
        and corpora_res["deor_poem.txt"]["z"] > 1.5
    )
    neg_ok = lp2_res["z"] < 1.5 and null_fpr <= 0.05

    return {
        "lp1": lp1_res,
        "lp2": lp2_res,
        "lp2_per_segment": per_segment,
        "corpora": corpora_res,
        "null_shuffled_lp1_max_z": max(shuf_zs),
        "null_shuffled_lp1_fpr_at_2_5": null_fpr,
        "lp2_word_transposition_trials": wl_trans_trials,
        "lp2_word_transposition_best": wl_trans_best,
        "controls_passed": bool(pos_ok and neg_ok),
        "trials": 2 + len(per_segment) + len(corpora_res) + len(shuf_zs) + wl_trans_trials,
    }


def _run_orderfree_sweep(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    lp2 = ctx["lp2_all_runes"]
    lp1_plain = [r for w in ctx["plain_words"] for r in w][:400]

    # 1. Positive controls across transposition + re-lettering + modes + skip_variants + F-interrupter
    pos_cases: list[dict[str, Any]] = []
    rng = random.Random(2026)
    trans_specs = [
        ("columnar", 7, "sub", "keyskip1", False),
        ("rail_fence", 4, "sub", "keyskip1", False),
        ("block_reverse", 6, "add", "keyskip1", False),
        ("spiral", 7, "beaufort", "keyskip1", False),
        ("boustrophedon", 8, "sub", "no_skip", False),
        ("diagonal", 7, "sub", "keyskip2", False),
        ("columnar", 5, "sub", "keyskip1", True),
        ("reverse", 1, "add", "keyskip2", False),
    ]
    for idx, (tkind, tparam, mode, sv, fint) in enumerate(trans_specs):
        perm_p = apply_transposition(lp1_plain, tkind, tparam, inverse=False)
        alpha = list(range(N_RUNES))
        rng.shuffle(alpha)
        relet = [alpha[x] for x in perm_p]
        key = [rng.randrange(N_RUNES) for _ in range(900)]
        if sv == "no_skip" and not fint:
            cipher = [round2_common._encrypt_step(p, key[i], mode, N_RUNES) for i, p in enumerate(relet)]
        elif fint:
            cipher = []
            j = 0
            for p in relet:
                if p == 0:
                    cipher.append(0)
                else:
                    cipher.append(round2_common._encrypt_step(p, key[j], mode, N_RUNES))
                    j += 1
        elif sv == "keyskip1":
            cipher = sim_keyskip(relet, key, seed=11 + idx, mode=mode)["cipher"]
        else:
            cipher = sim_v_twolayer(relet, key, seed=21 + idx, mode=mode)["cipher"]

        res = score_orderfree_ioc(cipher, key, mode=mode, skip_variant=sv, f_interrupter=fint, n_null=24, seed=3301 + idx)
        pos_cases.append({
            "case": f"{tkind}({tparam})/{mode}/{sv}/fint={fint}",
            "ioc": res["ioc"],
            "z": res["z"],
            "passed": res["ioc"] > 0.050 and res["z"] > 5.0,
        })

    # 2. Negative controls: 30 random uniform ciphers
    neg_zs: list[float] = []
    for idx in range(30):
        rciph = [rng.randrange(N_RUNES) for _ in range(400)]
        rkey = [rng.randrange(N_RUNES) for _ in range(800)]
        sv = ("no_skip", "keyskip1", "keyskip2")[idx % 3]
        mode = ("sub", "add", "beaufort")[idx % 3]
        res = score_orderfree_ioc(rciph, rkey, mode=mode, skip_variant=sv, n_null=24, seed=7000 + idx)
        neg_zs.append(res["z"])
    neg_fpr = sum(1 for z in neg_zs if z >= 5.0) / len(neg_zs)

    pos_passed = all(c["passed"] for c in pos_cases)
    neg_passed = neg_fpr == 0.0 and (sum(neg_zs) / len(neg_zs)) < 1.5

    # 3. Real LP2 numeric stream sweeps: primes and phi(p) at offsets 0..5000
    max_offset = 5000
    n_offsets = max_offset + 1
    primes_buf, phi_buf = _first_n_primes_and_phi(max_offset + len(lp2) + 1024)
    offsets_all = list(range(n_offsets))
    lp2_coarse = lp2[:800]
    modes = ("sub", "add", "beaufort")

    trials = 0
    best_candidates: list[dict[str, Any]] = []
    n_cal_null = 16 if quick else 24
    coarse_cal_cache: dict[tuple[int, str, bool, int], tuple[float, float]] = {}

    def _select_stratified_indices(
        iocs: list[float],
        zs_raw: list[float],
        coarse_n: int,
        n_m: int,
        svs: Sequence[str],
        f_ints: Sequence[bool],
        beam_w: int,
        per_regime: int,
    ) -> list[tuple[int, int, int, int, int, float]]:
        n_s = len(svs)
        n_f = len(f_ints)
        regime_nulls = [
            [
                _get_orderfree_null_baseline(coarse_n, svs[si], f_ints[fi], beam_w, n_cal_null, coarse_cal_cache)
                for fi in range(n_f)
            ]
            for si in range(n_s)
        ]
        buckets: dict[tuple[int, int], list[tuple[int, int, int, int, int, float]]] = {}
        for idx, (ioc_val, _z_raw) in enumerate(zip(iocs, zs_raw)):
            rem = idx
            fi = rem % n_f; rem //= n_f
            si = rem % n_s; rem //= n_s
            mi = rem % n_m; rem //= n_m
            item_i = rem
            null_mean, null_sd = regime_nulls[si][fi]
            z_cal = (ioc_val - null_mean) / null_sd if null_sd > 0.0 else _z_raw
            buckets.setdefault((si, fi), []).append((idx, item_i, mi, si, fi, float(z_cal)))
        picked: list[tuple[int, int, int, int, int, float]] = []
        for bkey in sorted(buckets):
            rows = buckets[bkey]
            rows.sort(key=lambda t: t[5], reverse=True)
            picked.extend(rows[:per_regime])
        return picked

    def _collect_top_stream(
        stream_name: str,
        stream_buf: list[int],
        offs: list[int],
        cipher_target: list[int],
        svs: tuple[str, ...],
        f_ints: tuple[bool, ...],
        beam_w: int,
    ) -> list[dict[str, Any]]:
        nonlocal trials
        iocs, zs, sks = _sweep_stream_offsets_cpp(
            cipher_target, stream_buf, offs, len(cipher_target) + 256, modes, svs, f_ints, beam_width=beam_w
        )
        trials += len(iocs)
        per_reg = 6 if (len(svs) * len(f_ints) == 1) else 4
        picked = _select_stratified_indices(
            iocs, zs, len(cipher_target), len(modes), svs, f_ints, beam_w, per_reg
        )
        out: list[dict[str, Any]] = []
        for idx, oi, mi, si, fi, z_cal in picked:
            off = offs[oi]
            out.append({
                "family": "numeric_stream",
                "name": f"{stream_name}@off{off}",
                "stream": stream_name,
                "offset": off,
                "mode": modes[mi],
                "skip_variant": svs[si],
                "f_interrupter": f_ints[fi],
                "coarse_n": len(cipher_target),
                "coarse_ioc": iocs[idx],
                "coarse_z": z_cal,
                "coarse_z_raw": zs[idx],
                "skips_estimated": sks[idx],
            })
        return out

    # Full LP2 no_skip across all 5,001 offsets for primes & phi(p)
    best_candidates.extend(_collect_top_stream("primes_mod29", primes_buf, offsets_all, lp2, ("no_skip",), (False,), 1))
    best_candidates.extend(_collect_top_stream("phi_p_mod29", phi_buf, offsets_all, lp2, ("no_skip",), (False,), 1))
    # Coarse LP2 keyskip1 across all 5,001 offsets for primes & phi(p)
    best_candidates.extend(_collect_top_stream("primes_mod29", primes_buf, offsets_all, lp2_coarse, ("keyskip1",), (False,), 12))
    best_candidates.extend(_collect_top_stream("phi_p_mod29", phi_buf, offsets_all, lp2_coarse, ("keyskip1",), (False,), 12))
    # Priority offsets on 1200-rune prefix across keyskip1, keyskip2, F-interrupter + full LP2 on special offsets
    lp2_mid = lp2[:1200]
    priority_offs = sorted(set(list(range(0, 60 if quick else 120)) + [330, 761, 1033, 1206, 3299, 3301, 4516]))
    best_candidates.extend(_collect_top_stream("primes_mod29", primes_buf, priority_offs, lp2_mid, ("keyskip1", "keyskip2"), (False, True), 16))
    best_candidates.extend(_collect_top_stream("phi_p_mod29", phi_buf, priority_offs, lp2_mid, ("keyskip1", "keyskip2"), (False, True), 16))
    special_offs = [0, 1, 1033, 3301]
    best_candidates.extend(_collect_top_stream("primes_mod29", primes_buf, special_offs, lp2, ("keyskip1", "keyskip2"), (False, True), 24))
    best_candidates.extend(_collect_top_stream("phi_p_mod29", phi_buf, special_offs, lp2, ("keyskip1", "keyskip2"), (False, True), 24))

    # 4. Extended seeds (>= 250) + SHA-256 / SHA-512 phrases
    seeds = build_extended_seed_corpus(ctx)
    seed_keys: list[tuple[str, list[int]]] = []
    for s in seeds:
        rtoks = text_to_runeglish_tokens(s, include_spaces=False)
        if rtoks:
            seed_keys.append((f"seed_rune:{s[:32]}", rtoks))
        h256 = [b % N_RUNES for b in hashlib.sha256(s.encode("utf-8")).digest()]
        seed_keys.append((f"sha256:{s[:32]}", h256))
        h512 = [b % N_RUNES for b in hashlib.sha512(s.encode("utf-8")).digest()]
        seed_keys.append((f"sha512:{s[:32]}", h512))

    sv_seed = ("no_skip", "keyskip1", "keyskip2")
    f_seed = (False, True)
    iocs_s, zs_s, sks_s = _sweep_keys_cpp(
        lp2[:600], [k for _, k in seed_keys], modes, sv_seed, f_seed, beam_width=12
    )
    trials += len(iocs_s)
    for idx, ki, mi, si, fi, z_cal in _select_stratified_indices(
        iocs_s, zs_s, 600, len(modes), sv_seed, f_seed, 12, 4
    ):
        kname, kseq = seed_keys[ki]
        best_candidates.append({
            "family": "extended_seed_hash",
            "name": kname,
            "key_seq": kseq,
            "mode": modes[mi],
            "skip_variant": sv_seed[si],
            "f_interrupter": f_seed[fi],
            "coarse_n": 600,
            "coarse_ioc": iocs_s[idx],
            "coarse_z": z_cal,
            "coarse_z_raw": zs_s[idx],
            "skips_estimated": sks_s[idx],
        })

    # 5. Local running-key texts on 1200-rune prefix + top full LP2
    rk_entries = _build_local_running_keys(ctx)
    rk_iocs, rk_zs, rk_sks = _sweep_keys_cpp(
        lp2_mid, [k for _, k in rk_entries], modes, sv_seed, f_seed, beam_width=16
    )
    trials += len(rk_iocs)
    for idx, ki, mi, si, fi, z_cal in _select_stratified_indices(
        rk_iocs, rk_zs, len(lp2_mid), len(modes), sv_seed, f_seed, 16, 4
    ):
        kname, kseq = rk_entries[ki]
        best_candidates.append({
            "family": "local_running_key",
            "name": kname,
            "key_seq": kseq,
            "mode": modes[mi],
            "skip_variant": sv_seed[si],
            "f_interrupter": f_seed[fi],
            "coarse_n": len(lp2_mid),
            "coarse_ioc": rk_iocs[idx],
            "coarse_z": z_cal,
            "coarse_z_raw": rk_zs[idx],
            "skips_estimated": rk_sks[idx],
        })

    # Full-LP2 calibrated verification of stratified top candidates (caching null stats per config)
    verified_top: list[dict[str, Any]] = []
    null_cal_cache: dict[tuple[str, bool], tuple[float, float]] = {}
    for (cn, sv, fint, bw), val in coarse_cal_cache.items():
        if cn == len(lp2) and bw == 24:
            null_cal_cache[(sv, fint)] = val

    verify_pool = _stratify_candidates(
        best_candidates,
        group_fn=lambda d: (d["family"], d["skip_variant"], d["f_interrupter"]),
        sig_fn=lambda d: (d["name"], d["mode"], d["skip_variant"], d["f_interrupter"]),
        per_group=2,
        total_cap=36,
    )
    for cand in verify_pool:
        if cand["family"] == "numeric_stream":
            buf = primes_buf if cand["stream"] == "primes_mod29" else phi_buf
            off = cand["offset"]
            key_seq = buf[off : off + len(lp2) + 512]
        else:
            key_seq = cand["key_seq"]
        cal_key = (cand["skip_variant"], cand["f_interrupter"])
        need_null = 0 if cal_key in null_cal_cache else n_cal_null
        full_res = score_orderfree_ioc(
            lp2,
            key_seq,
            mode=cand["mode"],
            skip_variant=cand["skip_variant"],
            f_interrupter=cand["f_interrupter"],
            beam_width=24,
            n_null=need_null,
            seed=3301,
            return_decoded=True,
        )
        if cal_key not in null_cal_cache:
            null_cal_cache[cal_key] = (full_res["null_mean_ioc"], full_res["null_sd_ioc"])
        null_mean, null_sd = null_cal_cache[cal_key]
        z_cal = (full_res["ioc"] - null_mean) / null_sd if null_sd > 0.0 else full_res["z_raw"]
        reg_res = score_all_registers(full_res["decoded"])
        verified_top.append({
            "family": cand["family"],
            "name": cand["name"],
            "mode": cand["mode"],
            "skip_variant": cand["skip_variant"],
            "f_interrupter": cand["f_interrupter"],
            "coarse_z": cand["coarse_z"],
            "coarse_z_raw": cand["coarse_z_raw"],
            "ioc": full_res["ioc"],
            "chi2": full_res["chi2"],
            "z": float(z_cal),
            "z_raw": full_res["z_raw"],
            "skips_estimated": full_res["skips_estimated"],
            "best_register": reg_res["best_register"],
            "best_register_z": reg_res["best_z"],
            "decoded_preview_sample": full_res["decoded"][:40],
        })

    verified_top.sort(key=lambda d: d["z"], reverse=True)
    best_z = verified_top[0]["z"] if verified_top else 0.0

    return {
        "positive_controls": pos_cases,
        "negative_control_count": len(neg_zs),
        "negative_control_max_z": max(neg_zs),
        "negative_control_mean_z": sum(neg_zs) / len(neg_zs),
        "negative_control_fpr_at_5": neg_fpr,
        "controls_passed": bool(pos_passed and neg_passed),
        "seed_corpus_count": len(seeds),
        "running_key_streams_count": len(rk_entries),
        "numeric_offsets_tested": n_offsets,
        "trials": trials,
        "best_z": float(best_z),
        "top_candidates": verified_top[:15],
    }


def _run_transposition_sweep(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    lp2 = ctx["lp2_all_runes"]
    lp1_plain = [r for w in ctx["plain_words"] for r in w][:400]
    lm = _get_cached_lm()

    # Controls: periodic Vigenere (period=7 and 11) scrambled by classical transpositions
    rng = random.Random(3301)
    pos_controls: list[dict[str, Any]] = []
    for tkind, tparam, period in (
        ("columnar", 7, 7),
        ("rail_fence", 5, 11),
        ("block_reverse", 8, 7),
        ("spiral", 7, 9),
        ("boustrophedon", 7, 7),
        ("diagonal", 7, 11),
        ("reverse", 1, 7),
    ):
        vkey = [rng.randrange(N_RUNES) for _ in range(period)]
        vig = [(p + vkey[i % period]) % N_RUNES for i, p in enumerate(lp1_plain)]
        scrambled = apply_transposition(vig, tkind, tparam, inverse=False)
        restored = apply_transposition(scrambled, tkind, tparam, inverse=True)
        raw_lag = _score_lag_ioc_cpp(scrambled, max_lag=20)
        rest_lag = _score_lag_ioc_cpp(restored, max_lag=20)
        pos_controls.append({
            "kind": tkind,
            "param": tparam,
            "period": period,
            "scrambled_col_z": raw_lag["best_col_z"],
            "restored_col_ioc": rest_lag["best_col_ioc"],
            "restored_col_z": rest_lag["best_col_z"],
            "roundtrip_ok": restored == vig,
            "passed": restored == vig and rest_lag["best_col_ioc"] > 0.050 and rest_lag["best_col_z"] > 5.0,
        })

    neg_col_zs: list[float] = []
    for i in range(30):
        rseq = [rng.randrange(N_RUNES) for _ in range(400)]
        neg_col_zs.append(_score_lag_ioc_cpp(rseq, max_lag=20)["best_col_z"])
    neg_fpr = sum(1 for z in neg_col_zs if z >= 5.0) / len(neg_col_zs)

    trans_specs: list[tuple[str, Any]] = [("reverse", 1)]
    trans_specs.extend(("columnar", w) for w in range(2, 17))
    trans_specs.extend(("rail_fence", r) for r in range(2, 16))
    trans_specs.extend(("boustrophedon", w) for w in range(2, 17))
    trans_specs.extend(("route_snake_col", w) for w in range(2, 17))
    trans_specs.extend(("spiral", w) for w in range(2, 17))
    trans_specs.extend(("diagonal", w) for w in range(2, 17))
    trans_specs.extend(("block_reverse", b) for b in range(2, 30))

    targets: list[tuple[str, list[int]]] = [("lp2_full", lp2)]
    for seg in TESTABLE_SEGMENTS:
        targets.append((f"seg_{seg}", ctx["lp2_segments"][seg]))

    # Also test key-pairings on inverse-transposed full LP2 against top numeric/LP1 keys
    primes_buf, phi_buf = _first_n_primes_and_phi(len(lp2) + 64)
    pair_keys: list[tuple[str, list[int]]] = [
        ("primes_mod29", primes_buf),
        ("phi_p_mod29", phi_buf),
        ("DIVINITY", text_to_runeglish_tokens("DIVINITY")),
        ("FIRFUMFERENFE", text_to_runeglish_tokens("FIRFUMFERENFE")),
        ("CIRCUMFERENCE", text_to_runeglish_tokens("CIRCUMFERENCE")),
        ("CICADA", text_to_runeglish_tokens("CICADA")),
    ]

    trials = 0
    top_lag_hits: list[dict[str, Any]] = []
    top_lm_hits: list[dict[str, Any]] = []

    for tname, seq in targets:
        for kind, param in trans_specs:
            inv = apply_transposition(seq, kind, param, inverse=True)
            lag_res = _score_lag_ioc_cpp(inv, max_lag=40)
            lm_score = score_lm_sequence(lm, inv)
            trials += 1
            rec = {
                "target": tname,
                "kind": kind,
                "param": param,
                "best_col_z": lag_res["best_col_z"],
                "best_col_ioc": lag_res["best_col_ioc"],
                "best_col_period": lag_res["best_col_period"],
                "best_lag_z": lag_res["best_lag_z"],
                "best_lag": lag_res["best_lag"],
                "lm_per_rune": lm_score,
            }
            top_lag_hits.append(rec)
            top_lm_hits.append(rec)

    # Pair full-LP2 inverse transpositions with top keys using C++ sweep (calibrated coarse -> full LP2 verification)
    selected_specs = trans_specs if not quick else trans_specs[:40]
    paired_modes = ("sub", "add", "beaufort")
    paired_svs = ("no_skip", "keyskip1")
    paired_fints = (False,)
    paired_coarse_n = 800
    paired_n_null = 16 if quick else 24
    paired_coarse_cache: dict[tuple[int, str, bool, int], tuple[float, float]] = {}
    paired_null_by_sv = {
        sv: _get_orderfree_null_baseline(paired_coarse_n, sv, False, 16, paired_n_null, paired_coarse_cache)
        for sv in paired_svs
    }

    paired_coarse_cands: list[dict[str, Any]] = []
    for k, p in selected_specs:
        label = f"{k}:{p}"
        inv_seq = apply_transposition(lp2, k, p, inverse=True)
        iocs, zs, _ = _sweep_keys_cpp(
            inv_seq[:paired_coarse_n],
            [kseq for _, kseq in pair_keys],
            paired_modes,
            paired_svs,
            paired_fints,
            beam_width=16,
        )
        trials += len(iocs)
        for idx, (ioc_val, z_raw) in enumerate(zip(iocs, zs)):
            rem = idx
            _fi = rem % len(paired_fints); rem //= len(paired_fints)
            si = rem % len(paired_svs); rem //= len(paired_svs)
            mi = rem % len(paired_modes); rem //= len(paired_modes)
            ki = rem
            sv = paired_svs[si]
            null_mean, null_sd = paired_null_by_sv[sv]
            z_cal = (ioc_val - null_mean) / null_sd if null_sd > 0.0 else z_raw
            paired_coarse_cands.append({
                "transposition": label,
                "kind": k,
                "param": p,
                "key_name": pair_keys[ki][0],
                "key_seq": pair_keys[ki][1],
                "mode": paired_modes[mi],
                "skip_variant": sv,
                "coarse_ioc": float(ioc_val),
                "coarse_z": float(z_cal),
                "coarse_z_raw": float(z_raw),
            })

    paired_verify_pool = _stratify_candidates(
        paired_coarse_cands,
        group_fn=lambda d: d["skip_variant"],
        sig_fn=lambda d: (d["transposition"], d["key_name"], d["mode"], d["skip_variant"]),
        per_group=4,
        total_cap=12,
    )
    paired_full_null_cache: dict[str, tuple[float, float]] = {}
    paired_top: list[dict[str, Any]] = []
    for cand in paired_verify_pool:
        inv_seq = apply_transposition(lp2, cand["kind"], cand["param"], inverse=True)
        sv = cand["skip_variant"]
        need_null = 0 if sv in paired_full_null_cache else paired_n_null
        full_res = score_orderfree_ioc(
            inv_seq,
            cand["key_seq"],
            mode=cand["mode"],
            skip_variant=sv,
            f_interrupter=False,
            beam_width=24,
            n_null=need_null,
            seed=3301,
            return_decoded=True,
        )
        if sv not in paired_full_null_cache:
            paired_full_null_cache[sv] = (full_res["null_mean_ioc"], full_res["null_sd_ioc"])
        null_mean, null_sd = paired_full_null_cache[sv]
        z_cal = (full_res["ioc"] - null_mean) / null_sd if null_sd > 0.0 else full_res["z_raw"]
        reg_res = score_all_registers(full_res["decoded"])
        paired_top.append({
            "transposition": cand["transposition"],
            "kind": cand["kind"],
            "param": cand["param"],
            "key_name": cand["key_name"],
            "mode": cand["mode"],
            "skip_variant": sv,
            "coarse_z": cand["coarse_z"],
            "coarse_z_raw": cand["coarse_z_raw"],
            "ioc": float(full_res["ioc"]),
            "chi2": float(full_res["chi2"]),
            "z": float(z_cal),
            "z_raw": float(full_res["z_raw"]),
            "skips_estimated": full_res["skips_estimated"],
            "best_register": reg_res["best_register"],
            "best_register_z": reg_res["best_z"],
        })

    paired_top.sort(key=lambda d: d["z"], reverse=True)
    best_paired = paired_top[0] if paired_top else {"z": 0.0, "z_raw": 0.0}

    top_lag_hits.sort(key=lambda d: max(d["best_col_z"], d["best_lag_z"]), reverse=True)
    top_lm_hits.sort(key=lambda d: d["lm_per_rune"], reverse=True)

    best_col_z = max(r["best_col_z"] for r in top_lag_hits)
    best_lag_z = max(r["best_lag_z"] for r in top_lag_hits)

    return {
        "positive_controls": pos_controls,
        "negative_control_max_col_z": max(neg_col_zs),
        "negative_control_fpr_at_5": neg_fpr,
        "controls_passed": bool(all(c["passed"] for c in pos_controls) and neg_fpr == 0.0),
        "transposition_family_count": len(trans_specs),
        "targets_tested": len(targets),
        "trials": trials,
        "best_col_z": float(best_col_z),
        "best_lag_z": float(best_lag_z),
        "best_paired_key_z": float(best_paired["z"]),
        "best_paired_key_z_raw": float(best_paired["z_raw"]),
        "best_paired_detail": best_paired,
        "top_paired_candidates": paired_top[:10],
        "top_lag_candidates": top_lag_hits[:10],
        "top_lm_candidates": top_lm_hits[:10],
    }


def _run_register_panel(
    ctx: dict[str, Any],
    orderfree_top: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    rng = random.Random(3301)

    # Positive controls: real LP1, reversed LP1, Old English Deor, + synthetic draws for all 8 registers
    lp1_plain = [r for w in ctx["plain_words"] for r in w]
    deor_raw = (UPSTREAM_DIR / "data" / "corpora" / "deor_poem.txt").read_text(encoding="utf-8")
    deor_runes = text_to_runeglish_tokens("\n".join(deor_raw.splitlines()[1:]), include_spaces=False)

    real_pos: list[dict[str, Any]] = []
    for name, seq, expected in (
        ("LP1_plaintext", lp1_plain, "EN_RUNEGLISH"),
        ("LP1_reversed", lp1_plain[::-1], "EN_REVERSED"),
        ("Deor_OldEnglish", deor_runes, "OLD_ENGLISH"),
    ):
        res = score_all_registers(seq)
        real_pos.append({
            "name": name,
            "expected": expected,
            "predicted": res["best_register"],
            "z": res["best_z"],
            "passed": res["best_register"] == expected and res["best_z"] > 5.0,
        })

    synth_pos: list[dict[str, Any]] = []
    for reg in REGISTER_NAMES:
        prof = REGISTER_PROFILES[reg]
        sample = rng.choices(range(N_RUNES), weights=prof, k=400)
        res = score_all_registers(sample)
        expected_set = {reg} if reg != "EN_REVERSED" else {"EN_REVERSED", "EN_RUNEGLISH"}
        synth_pos.append({
            "expected": reg,
            "predicted": res["best_register"],
            "self_z": res["z_scores"][reg],
            "passed": res["best_register"] in expected_set and res["z_scores"][reg] > 5.0,
        })

    # Null controls: 200 uniform 400-rune streams
    null_max_zs: list[float] = []
    for _ in range(200):
        rseq = [rng.randrange(N_RUNES) for _ in range(400)]
        null_max_zs.append(score_all_registers(rseq)["best_z"])
    null_fpr = sum(1 for z in null_max_zs if z >= 5.0) / len(null_max_zs)

    # Evaluate LP2 full and segments
    lp2_full_res = score_all_registers(ctx["lp2_all_runes"])
    lp2_seg_res = {
        str(seg): score_all_registers(ctx["lp2_segments"][seg])
        for seg in TESTABLE_SEGMENTS
    }

    best_lp2_reg_z = max(
        [lp2_full_res["best_z"]] + [v["best_z"] for v in lp2_seg_res.values()]
    )

    pos_ok = all(r["passed"] for r in real_pos) and all(r["passed"] for r in synth_pos)
    neg_ok = null_fpr <= 0.01

    return {
        "register_names": list(REGISTER_NAMES),
        "real_positive_controls": real_pos,
        "synthetic_8reg_controls": synth_pos,
        "null_trials": len(null_max_zs),
        "null_max_z": max(null_max_zs),
        "null_fpr_at_5": null_fpr,
        "controls_passed": bool(pos_ok and neg_ok),
        "lp2_full": {
            "best_register": lp2_full_res["best_register"],
            "best_z": lp2_full_res["best_z"],
            "z_scores": lp2_full_res["z_scores"],
        },
        "lp2_per_segment_best": {
            seg: {"best_register": v["best_register"], "best_z": v["best_z"]}
            for seg, v in lp2_seg_res.items()
        },
        "orderfree_top_register_summary": [
            {
                "name": c["name"],
                "best_register": c["best_register"],
                "best_register_z": c["best_register_z"],
            }
            for c in orderfree_top[:10]
        ],
        "best_z": float(best_lp2_reg_z),
        "trials": len(real_pos) + len(synth_pos) + len(null_max_zs) + 1 + len(lp2_seg_res),
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage BB (Direction 2) and write results/stage_bb_transposition_registers.json."""
    t0 = time.perf_counter()
    ctx = load_lp_context()

    wl_findings = _run_word_length_forensics(ctx, quick=quick)
    ioc_findings = _run_orderfree_sweep(ctx, quick=quick)
    trans_findings = _run_transposition_sweep(ctx, quick=quick)
    reg_findings = _run_register_panel(ctx, ioc_findings["top_candidates"])

    pos_passed = bool(
        wl_findings["controls_passed"]
        and ioc_findings["controls_passed"]
        and trans_findings["controls_passed"]
        and reg_findings["controls_passed"]
    )
    neg_passed = bool(
        wl_findings["null_shuffled_lp1_fpr_at_2_5"] <= 0.05
        and ioc_findings["negative_control_fpr_at_5"] == 0.0
        and trans_findings["negative_control_fpr_at_5"] == 0.0
        and reg_findings["null_fpr_at_5"] <= 0.01
    )
    controls_valid = pos_passed and neg_passed

    total_trials = (
        wl_findings["trials"]
        + ioc_findings["trials"]
        + trans_findings["trials"]
        + reg_findings["trials"]
    )
    best_score = max(
        ioc_findings["best_z"],
        trans_findings["best_col_z"],
        trans_findings["best_lag_z"],
        trans_findings["best_paired_key_z"],
        reg_findings["best_z"],
    )

    hits: list[dict[str, Any]] = []
    if best_score >= _Z_THRESHOLD:
        for cand in ioc_findings["top_candidates"]:
            if cand["z"] >= _Z_THRESHOLD:
                hits.append({
                    "source": "orderfree_ioc_sweep",
                    "name": cand["name"],
                    "mode": cand["mode"],
                    "skip_variant": cand["skip_variant"],
                    "f_interrupter": cand["f_interrupter"],
                    "score": cand["z"],
                    "ioc": cand["ioc"],
                    "best_register": cand["best_register"],
                })
        for cand in trans_findings["top_lag_candidates"]:
            lag_or_col_z = max(cand["best_col_z"], cand["best_lag_z"])
            if lag_or_col_z >= _Z_THRESHOLD:
                hits.append({
                    "source": "transposition_sweep_lag_col",
                    "target": cand["target"],
                    "kind": cand["kind"],
                    "param": cand["param"],
                    "score": float(lag_or_col_z),
                    "best_col_z": cand["best_col_z"],
                    "best_col_period": cand["best_col_period"],
                    "best_lag_z": cand["best_lag_z"],
                    "best_lag": cand["best_lag"],
                })
        for cand in trans_findings["top_paired_candidates"]:
            if cand["z"] >= _Z_THRESHOLD:
                hits.append({
                    "source": "transposition_sweep_paired",
                    "transposition": cand["transposition"],
                    "key_name": cand["key_name"],
                    "mode": cand["mode"],
                    "skip_variant": cand["skip_variant"],
                    "score": cand["z"],
                    "ioc": cand["ioc"],
                    "best_register": cand["best_register"],
                })
        if reg_findings["lp2_full"]["best_z"] >= _Z_THRESHOLD:
            hits.append({
                "source": "multi_register_panel",
                "target": "lp2_full",
                "best_register": reg_findings["lp2_full"]["best_register"],
                "score": reg_findings["lp2_full"]["best_z"],
            })
        for seg, sres in reg_findings["lp2_per_segment_best"].items():
            if sres["best_z"] >= _Z_THRESHOLD:
                hits.append({
                    "source": "multi_register_panel",
                    "target": f"seg_{seg}",
                    "best_register": sres["best_register"],
                    "score": sres["best_z"],
                })

    status = "HIT" if hits else "COMPLETED"
    elapsed = time.perf_counter() - t0

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": {
            "valid": controls_valid,
            "positive_passed": pos_passed,
            "negative_passed": neg_passed,
            "details": {
                "word_length_controls_ok": wl_findings["controls_passed"],
                "orderfree_controls_ok": ioc_findings["controls_passed"],
                "transposition_controls_ok": trans_findings["controls_passed"],
                "register_controls_ok": reg_findings["controls_passed"],
            },
        },
        "trials": int(total_trials),
        "best_score": float(best_score),
        "threshold": float(_Z_THRESHOLD),
        "hits": hits,
        "findings": {
            "word_length_forensics": wl_findings,
            "orderfree_ioc_sweep": ioc_findings,
            "transposition_sweep": trans_findings,
            "multi_register_panel": reg_findings,
        },
        "elapsed_sec": round(float(elapsed), 3),
    }

    write_report(STAGE_ID, report)
    return report


__all__ = [
    "STAGE_ID",
    "word_length_mi",
    "score_orderfree_ioc",
    "apply_transposition",
    "score_all_registers",
    "run",
]


if __name__ == "__main__":
    rep = run(quick=False)
    print(
        f"[{STAGE_ID}] status={rep['status']} controls={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']:.3f} elapsed={rep['elapsed_sec']}s"
    )

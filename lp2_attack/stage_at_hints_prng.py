"""LP1 circumference/divinity hints suite and Stage AT seeded hash/PRNG generators."""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import struct
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import common

STAGE_ID = "stage_at_hints_prng"
THRESHOLD_LOG_LR = 30.0
RUNE_MOD = 29
_REJECTION_LIMIT = 232  # 8 * 29 <= 256 for unbiased byte-to-mod29 rejection sampling

_MASK32 = 0xFFFFFFFF
_MASK64 = 0xFFFFFFFFFFFFFFFF
_MODEXP_P = 1000000007  # Blum prime (p % 4 == 3)
_MODEXP_Q = 1000000087  # Blum prime (q % 4 == 3)
_MODEXP_M = _MODEXP_P * _MODEXP_Q
_MODEXP_E = 65537

_KECCAK_RC: tuple[int, ...] = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)

HASH_ALGOS: tuple[str, ...] = ("sha512", "sha256", "sha3_512", "keccak_512", "md5", "sha1")
HASH_MODES: tuple[str, ...] = ("counter", "iterated")
PRNG_ALGOS: tuple[str, ...] = (
    "mt19937",
    "glibc_lcg",
    "nr_lcg",
    "java_lcg",
    "xorshift32",
    "xorshift64",
    "rc4",
    "modexp",
)


def _keccak_f1600(s: list[int]) -> None:
    """Apply the 24-round Keccak-f[1600] permutation in-place on 25 64-bit lanes."""
    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24 = s
    mask = _MASK64
    for rc in _KECCAK_RC:
        c0 = s0 ^ s5 ^ s10 ^ s15 ^ s20
        c1 = s1 ^ s6 ^ s11 ^ s16 ^ s21
        c2 = s2 ^ s7 ^ s12 ^ s17 ^ s22
        c3 = s3 ^ s8 ^ s13 ^ s18 ^ s23
        c4 = s4 ^ s9 ^ s14 ^ s19 ^ s24

        d0 = c4 ^ (((c1 << 1) | (c1 >> 63)) & mask)
        d1 = c0 ^ (((c2 << 1) | (c2 >> 63)) & mask)
        d2 = c1 ^ (((c3 << 1) | (c3 >> 63)) & mask)
        d3 = c2 ^ (((c4 << 1) | (c4 >> 63)) & mask)
        d4 = c3 ^ (((c0 << 1) | (c0 >> 63)) & mask)

        b0 = s0 ^ d0
        t = s1 ^ d1; b10 = ((t << 1) | (t >> 63)) & mask
        t = s2 ^ d2; b20 = ((t << 62) | (t >> 2)) & mask
        t = s3 ^ d3; b5 = ((t << 28) | (t >> 36)) & mask
        t = s4 ^ d4; b15 = ((t << 27) | (t >> 37)) & mask
        t = s5 ^ d0; b16 = ((t << 36) | (t >> 28)) & mask
        t = s6 ^ d1; b1 = ((t << 44) | (t >> 20)) & mask
        t = s7 ^ d2; b11 = ((t << 6) | (t >> 58)) & mask
        t = s8 ^ d3; b21 = ((t << 55) | (t >> 9)) & mask
        t = s9 ^ d4; b6 = ((t << 20) | (t >> 44)) & mask
        t = s10 ^ d0; b7 = ((t << 3) | (t >> 61)) & mask
        t = s11 ^ d1; b17 = ((t << 10) | (t >> 54)) & mask
        t = s12 ^ d2; b2 = ((t << 43) | (t >> 21)) & mask
        t = s13 ^ d3; b12 = ((t << 25) | (t >> 39)) & mask
        t = s14 ^ d4; b22 = ((t << 39) | (t >> 25)) & mask
        t = s15 ^ d0; b23 = ((t << 41) | (t >> 23)) & mask
        t = s16 ^ d1; b8 = ((t << 45) | (t >> 19)) & mask
        t = s17 ^ d2; b18 = ((t << 15) | (t >> 49)) & mask
        t = s18 ^ d3; b3 = ((t << 21) | (t >> 43)) & mask
        t = s19 ^ d4; b13 = ((t << 8) | (t >> 56)) & mask
        t = s20 ^ d0; b14 = ((t << 18) | (t >> 46)) & mask
        t = s21 ^ d1; b24 = ((t << 2) | (t >> 62)) & mask
        t = s22 ^ d2; b9 = ((t << 61) | (t >> 3)) & mask
        t = s23 ^ d3; b19 = ((t << 56) | (t >> 8)) & mask
        t = s24 ^ d4; b4 = ((t << 14) | (t >> 50)) & mask

        s0 = (b0 ^ ((~b1) & b2)) ^ rc
        s1 = b1 ^ ((~b2) & b3); s2 = b2 ^ ((~b3) & b4); s3 = b3 ^ ((~b4) & b0); s4 = b4 ^ ((~b0) & b1)
        s5 = b5 ^ ((~b6) & b7); s6 = b6 ^ ((~b7) & b8); s7 = b7 ^ ((~b8) & b9); s8 = b8 ^ ((~b9) & b5); s9 = b9 ^ ((~b5) & b6)
        s10 = b10 ^ ((~b11) & b12); s11 = b11 ^ ((~b12) & b13); s12 = b12 ^ ((~b13) & b14); s13 = b13 ^ ((~b14) & b10); s14 = b14 ^ ((~b10) & b11)
        s15 = b15 ^ ((~b16) & b17); s16 = b16 ^ ((~b17) & b18); s17 = b17 ^ ((~b18) & b19); s18 = b18 ^ ((~b19) & b15); s19 = b19 ^ ((~b15) & b16)
        s20 = b20 ^ ((~b21) & b22); s21 = b21 ^ ((~b22) & b23); s22 = b22 ^ ((~b23) & b24); s23 = b23 ^ ((~b24) & b20); s24 = b24 ^ ((~b20) & b21)
    s[:] = (s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19, s20, s21, s22, s23, s24)


def keccak_512(data: bytes) -> bytes:
    """Compute pre-2015 Keccak-512 digest (domain separation pad 0x01, rate 72 bytes)."""
    rate = 72
    rem = len(data) % rate
    pad_len = rate - rem
    pad = bytearray(pad_len)
    pad[0] = 0x01
    pad[-1] |= 0x80
    padded = data + bytes(pad)

    state = [0] * 25
    for w0, w1, w2, w3, w4, w5, w6, w7, w8 in struct.iter_unpack("<9Q", padded):
        state[0] ^= w0
        state[1] ^= w1
        state[2] ^= w2
        state[3] ^= w3
        state[4] ^= w4
        state[5] ^= w5
        state[6] ^= w6
        state[7] ^= w7
        state[8] ^= w8
        _keccak_f1600(state)

    return struct.pack("<8Q", *state[:8])


def rc4_crypt(key: bytes, data: bytes, drop: int = 0) -> bytes:
    """Apply standard RC4 stream cipher with optional keystream drop count."""
    if not key:
        raise ValueError("RC4 key must not be empty")
    if drop < 0:
        raise ValueError("RC4 drop must be non-negative")

    klen = len(key)
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % klen]) & 0xFF
        s[i], s[j] = s[j], s[i]

    i = 0
    j = 0
    for _ in range(drop):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]

    out = bytearray(len(data))
    for idx, b in enumerate(data):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        out[idx] = b ^ s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def _split_page_rune_lines(page_raw: str) -> list[list[int]]:
    """Split a canonical page string into non-empty lists of rune indices per line."""
    from tools.lpcore import gematria as lp_gematria

    delim = "/" if "/" in page_raw else "\n"
    lines: list[list[int]] = []
    for chunk in page_raw.split(delim):
        runes = lp_gematria.runes_to_indices(chunk)
        if runes:
            lines.append(runes)
    return lines


def shed_page_border(page_raw: str) -> list[int]:
    """Strip the top/bottom rune lines and first/last rune of each middle line."""
    lines = _split_page_rune_lines(page_raw)
    if len(lines) <= 2:
        return []
    interior: list[int] = []
    for row in lines[1:-1]:
        if len(row) > 2:
            interior.extend(row[1:-1])
    return interior


def extract_page_border(page_raw: str) -> list[int]:
    """Extract only the perimeter border runes stripped by `shed_page_border`."""
    lines = _split_page_rune_lines(page_raw)
    if not lines:
        return []
    if len(lines) == 1:
        return list(lines[0])
    border: list[int] = list(lines[0])
    for row in lines[1:-1]:
        if len(row) == 1:
            border.append(row[0])
        else:
            border.append(row[0])
            border.append(row[-1])
    border.extend(lines[-1])
    return border


def _digest(algo: str, data: bytes) -> bytes:
    """Compute digest bytes for one of the supported Stage AT hash algorithms."""
    name = algo.lower()
    if name == "sha512":
        return hashlib.sha512(data).digest()
    if name == "sha256":
        return hashlib.sha256(data).digest()
    if name == "sha3_512":
        return hashlib.sha3_512(data).digest()
    if name == "keccak_512":
        return keccak_512(data)
    if name == "md5":
        return hashlib.md5(data).digest()
    if name == "sha1":
        return hashlib.sha1(data).digest()
    raise ValueError(f"Unsupported hash algorithm {algo!r}; expected one of {HASH_ALGOS}")


def _to_seed_bytes(seed: bytes | bytearray | str | int) -> bytes:
    if isinstance(seed, (bytes, bytearray)):
        return bytes(seed) if seed else b"\x00"
    if isinstance(seed, str):
        encoded = seed.encode("utf-8")
        return encoded if encoded else b"\x00"
    if isinstance(seed, int) and not isinstance(seed, bool):
        return str(seed).encode("ascii")
    raise TypeError(f"Unsupported seed type: {type(seed).__name__}")


def _to_seed_int(seed: int | bytes | bytearray | str) -> int:
    if isinstance(seed, int) and not isinstance(seed, bool):
        return seed
    if isinstance(seed, (bytes, bytearray)):
        return int.from_bytes(bytes(seed), "big") if seed else 0
    if isinstance(seed, str):
        return int.from_bytes(seed.encode("utf-8"), "big") if seed else 0
    raise TypeError(f"Unsupported seed type: {type(seed).__name__}")


def _append_bytes_as_runes(out: list[int], buf: bytes, length: int, mapping: str) -> None:
    if mapping == "mod":
        for b in buf:
            out.append(b % RUNE_MOD)
            if len(out) >= length:
                return
    elif mapping == "rejection":
        for b in buf:
            if b < _REJECTION_LIMIT:
                out.append(b % RUNE_MOD)
                if len(out) >= length:
                    return
    else:
        raise ValueError(f"Unsupported rune mapping {mapping!r}; expected 'mod' or 'rejection'")


def hash_chain_stream(
    seed: bytes | str | int,
    algo: str,
    length: int,
    mode: str = "counter",
    mapping: str = "mod",
) -> list[int]:
    """Generate a deterministic mod-29 rune stream from a hash chain or counter."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return []
    if mode not in HASH_MODES:
        raise ValueError(f"Unsupported hash chain mode {mode!r}; expected one of {HASH_MODES}")

    seed_bytes = _to_seed_bytes(seed)
    out: list[int] = []
    if mode == "counter":
        ctr = 0
        while len(out) < length:
            block = _digest(algo, seed_bytes + ctr.to_bytes(4, "big"))
            _append_bytes_as_runes(out, block, length, mapping)
            ctr += 1
    else:
        state = _digest(algo, seed_bytes)
        while len(out) < length:
            _append_bytes_as_runes(out, state, length, mapping)
            if len(out) < length:
                state = _digest(algo, state)
    return out[:length]


def prng_stream(
    seed: int | bytes | str,
    algo: str,
    length: int,
    mapping: str = "mod",
    drop: int = 0,
) -> list[int]:
    """Generate a deterministic mod-29 rune stream from a named PRNG."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return []
    if mapping not in ("mod", "rejection"):
        raise ValueError(f"Unsupported rune mapping {mapping!r}; expected 'mod' or 'rejection'")

    name = algo.lower()
    if name == "rc4":
        key = _to_seed_bytes(seed)
        if mapping == "mod":
            raw = rc4_crypt(key, bytes(length), drop=drop)
            return [b % RUNE_MOD for b in raw]
        out: list[int] = []
        raw = rc4_crypt(key, bytes(max(length * 2, 64)), drop=drop)
        _append_bytes_as_runes(out, raw, length, "rejection")
        extra_drop = drop + len(raw)
        while len(out) < length:
            chunk = rc4_crypt(key, bytes(max(length, 64)), drop=extra_drop)
            _append_bytes_as_runes(out, chunk, length, "rejection")
            extra_drop += len(chunk)
        return out[:length]

    if name == "mt19937":
        rng = random.Random(seed)
        if mapping == "mod":
            return [rng.randrange(RUNE_MOD) for _ in range(length)]
        out = []
        while len(out) < length:
            b = rng.getrandbits(8)
            if b < _REJECTION_LIMIT:
                out.append(b % RUNE_MOD)
        return out

    seed_int = _to_seed_int(seed)
    out = []

    if name == "glibc_lcg":
        state = seed_int & 0x7FFFFFFF
        while len(out) < length:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            val = (state >> 16) & 0x7FFF
            if mapping == "mod" or (val & 0xFF) < _REJECTION_LIMIT:
                out.append((val if mapping == "mod" else (val & 0xFF)) % RUNE_MOD)
        return out

    if name == "nr_lcg":
        state = seed_int & _MASK32
        while len(out) < length:
            state = (1664525 * state + 1013904223) & _MASK32
            val = (state >> 16) & 0xFFFF
            if mapping == "mod" or (val & 0xFF) < _REJECTION_LIMIT:
                out.append((val if mapping == "mod" else (val & 0xFF)) % RUNE_MOD)
        return out

    if name == "java_lcg":
        mask48 = (1 << 48) - 1
        state = (seed_int ^ 0x5DEECE66D) & mask48
        while len(out) < length:
            state = (state * 0x5DEECE66D + 0xB) & mask48
            val = (state >> 16) & _MASK32
            if mapping == "mod" or (val & 0xFF) < _REJECTION_LIMIT:
                out.append((val if mapping == "mod" else (val & 0xFF)) % RUNE_MOD)
        return out

    if name == "xorshift32":
        state = seed_int & _MASK32
        if state == 0:
            state = 0x6D2B79F5
        while len(out) < length:
            state ^= (state << 13) & _MASK32
            state ^= state >> 17
            state ^= (state << 5) & _MASK32
            if mapping == "mod" or (state & 0xFF) < _REJECTION_LIMIT:
                out.append((state if mapping == "mod" else (state & 0xFF)) % RUNE_MOD)
        return out

    if name == "xorshift64":
        state = seed_int & _MASK64
        if state == 0:
            state = 0x9E3779B97F4A7C15
        while len(out) < length:
            state ^= (state << 13) & _MASK64
            state ^= state >> 7
            state ^= (state << 17) & _MASK64
            if mapping == "mod" or (state & 0xFF) < _REJECTION_LIMIT:
                out.append((state if mapping == "mod" else (state & 0xFF)) % RUNE_MOD)
        return out

    if name == "modexp":
        x = (seed_int % (_MODEXP_M - 3)) + 2
        while math.gcd(x, _MODEXP_M) != 1:
            x = (x + 1) % _MODEXP_M
            if x < 2:
                x = 2
        while len(out) < length:
            x = pow(x, _MODEXP_E, _MODEXP_M)
            if mapping == "mod" or (x & 0xFF) < _REJECTION_LIMIT:
                out.append((x if mapping == "mod" else (x & 0xFF)) % RUNE_MOD)
        return out

    raise ValueError(f"Unsupported PRNG algorithm {algo!r}; expected one of {PRNG_ALGOS}")


def _viterbi_decode_runes(
    cipher: Sequence[int],
    long_key: Sequence[int],
    q: Sequence[float],
    start: int,
    mode: str,
    rho: float = 0.02,
    eps: float = 0.1,
) -> list[int]:
    """Decode cipher runes along the Viterbi-optimal drift path starting at `start`."""
    from tools.lpcore import detect as lp_detect

    ratio = lp_detect.emission_ratios(q, eps)
    log_r = [math.log(r) for r in ratio]
    log_stay = math.log(rho)
    log_adv = math.log(1.0 - 2.0 * rho)
    log_skip = math.log(rho)
    klen = len(long_key)

    dp: dict[int, float] = {start: 0.0}
    back: list[dict[int, int]] = []
    for i, c in enumerate(cipher):
        if i == 0:
            nxt_dp: dict[int, float] = {}
            for j, sc in dp.items():
                k = long_key[j] if j < klen else 0
                p = (c - k) % RUNE_MOD if mode == "sub" else ((c + k) % RUNE_MOD if mode == "add" else (k - c) % RUNE_MOD)
                nxt_dp[j] = sc + (log_r[p] if j < klen else 0.0)
            dp = nxt_dp
            back.append({start: start})
            continue

        nxt_dp = {}
        bp: dict[int, int] = {}
        best_prev = max(dp.values())
        active = {j: v for j, v in dp.items() if v >= best_prev - 25.0}
        for j, sc in active.items():
            for dj, step_pen in ((0, log_stay), (1, log_adv), (2, log_skip)):
                nj = j + dj
                k = long_key[nj] if nj < klen else 0
                p = (c - k) % RUNE_MOD if mode == "sub" else ((c + k) % RUNE_MOD if mode == "add" else (k - c) % RUNE_MOD)
                cand = sc + step_pen + (log_r[p] if nj < klen else 0.0)
                if nj not in nxt_dp or cand > nxt_dp[nj]:
                    nxt_dp[nj] = cand
                    bp[nj] = j
        dp = nxt_dp
        back.append(bp)

    cur_j = max(dp, key=lambda idx: dp[idx])
    path = [0] * len(cipher)
    for i in range(len(cipher) - 1, -1, -1):
        path[i] = cur_j
        cur_j = back[i][cur_j]

    out: list[int] = []
    for c, j in zip(cipher, path):
        k = long_key[j] if j < klen else 0
        p = (c - k) % RUNE_MOD if mode == "sub" else ((c + k) % RUNE_MOD if mode == "add" else (k - c) % RUNE_MOD)
        out.append(p)
    return out


def _verify_hit(
    label: str,
    cipher: Sequence[int],
    long_key: Sequence[int],
    q: Sequence[float],
    wordlist: set[str],
    mode: str,
    score: float,
    word_lengths: Sequence[int] | None = None,
    starts: Sequence[int] = (0,),
) -> dict[str, Any] | None:
    """Verify a candidate exceeding threshold by Runeglish decoding and wordlist matching."""
    from tools.lpcore import fastdetect, gematria as lp_gematria

    if score < THRESHOLD_LOG_LR:
        return None
    probe = cipher[: min(400, len(cipher))]
    best_start = max(starts, key=lambda s: fastdetect.log_lr(probe, long_key, q, mode=mode, starts=(s,)))
    prefix = cipher[: min(240, len(cipher))]
    decoded_runes = _viterbi_decode_runes(prefix, long_key, q, best_start, mode=mode)
    if word_lengths:
        words_latin: list[str] = []
        pos = 0
        for wlen in word_lengths:
            if pos + wlen > len(decoded_runes):
                break
            words_latin.append(lp_gematria.indices_to_latin(decoded_runes[pos : pos + wlen]))
            pos += wlen
        preview = " ".join(words_latin) if words_latin else lp_gematria.indices_to_latin(decoded_runes)
        wscore = common.score_english_words(preview, wordlist)
        coverage = float(wscore["match_fraction"])
        verified = coverage >= 0.25 and float(wscore["char_fraction"]) >= 0.25
    else:
        preview = lp_gematria.indices_to_latin(decoded_runes)
        wscore = common.score_english_words(preview, wordlist)
        coverage = float(wscore.get("unspaced_char_fraction", wscore["match_fraction"]))
        verified = coverage >= 0.50

    if not verified:
        return None
    return {
        "label": label,
        "mode": mode,
        "best_start": best_start,
        "log_lr": round(score, 4),
        "coverage": round(coverage, 4),
        "preview": preview[:120],
        "word_score": wscore,
    }


def _peel_outer_layer(cipher: Sequence[int], outer_name: str, outer_key: Sequence[int] | None) -> list[int]:
    """Apply the first (circumference/outer) peeling layer to `cipher`."""
    if outer_name.endswith("_sub"):
        assert outer_key is not None
        klen = len(outer_key)
        return [(c - outer_key[i % klen]) % RUNE_MOD for i, c in enumerate(cipher)]
    if outer_name.endswith("_add"):
        assert outer_key is not None
        klen = len(outer_key)
        return [(c + outer_key[i % klen]) % RUNE_MOD for i, c in enumerate(cipher)]
    if outer_name.endswith("_beaufort"):
        assert outer_key is not None
        klen = len(outer_key)
        return [(outer_key[i % klen] - c) % RUNE_MOD for i, c in enumerate(cipher)]
    if outer_name == "atbash":
        return [(RUNE_MOD - 1 - c) % RUNE_MOD for c in cipher]
    if outer_name == "atbash_shift3":
        return [(RUNE_MOD - 1 - c + 3) % RUNE_MOD for c in cipher]
    if outer_name == "shift_24":
        return [(c - 24) % RUNE_MOD for c in cipher]
    raise ValueError(f"Unknown outer peel: {outer_name}")


def _run_circumference_divinity_suite(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    """Run LP1 'shed our own circumferences, find the divinity within' cryptanalysis."""
    from tools.lpcore import ciphers as lp_ciphers, fastdetect, gematria as lp_gematria, keys as lp_keys, solved

    corpus = ctx["corpus"]
    q = ctx["q"]
    wordlist = ctx["wordlist"]
    seg7 = ctx["lp2_segments"][7]
    seg15 = ctx["lp2_segments"][15]
    lp2_all = ctx["lp2_all_runes"]
    seg7_wlens = [len(w.runes) for w in corpus.rune_words(7)]

    # 1. Two-layer CIRCUMFERENCE/FIRFUMFERENFE + DIVINITY/prime/totient peeling (>= 50 trials)
    circ_key = tuple(lp_gematria.runes_to_indices("ᚳᛁᚱᚳᚢᛗᚠᛖᚱᛖᚾᚳᛖ"))  # CIRCUMFERENCE
    circ_s_key = tuple(lp_gematria.runes_to_indices("ᚳᛁᚱᚳᚢᛗᚠᛖᚱᛖᚾᚳᛖᛋ"))
    firf_s_key = tuple(lp_gematria.runes_to_indices("ᚠᛁᚱᚠᚢᛗᚠᛖᚱᛖᚾᚠᛖᛋ"))
    voice_circ = tuple(lp_gematria.runes_to_indices("ᚦᛖᛁᛁᛋᚦᛖᚢᚩᛁᚳᛖᚩᚠᚦᛖᚳᛁᚱᚳᚢᛗᚠᛖᚱᛖᚾᚳᛖ"))
    div_within = tuple(lp_gematria.runes_to_indices("ᛞᛁᚢᛁᚾᛁᛏᚣᚹᛁᚦᛁᚾ"))
    loss_div = tuple(lp_gematria.runes_to_indices("ᚦᛖᛚᚩᛋᛋᚩᚠᛞᛁᚢᛁᚾᛁᛏᚣ"))

    outer_specs: list[tuple[str, Sequence[int] | None]] = [
        ("firfumferenfe_sub", solved.FIRFUMFERENFE),
        ("firfumferenfe_beaufort", solved.FIRFUMFERENFE),
        ("firfumferenfe_add", solved.FIRFUMFERENFE),
        ("circumference_sub", circ_key),
        ("circumference_beaufort", circ_key),
        ("circumference_add", circ_key),
        ("firfumferenfes_sub", firf_s_key),
        ("circumferences_sub", circ_s_key),
        ("voice_circumference_sub", voice_circ),
        ("atbash", None),
        ("atbash_shift3", None),
        ("shift_24", None),
    ]

    need_len = len(seg7) + 64
    primes_mod = [p % RUNE_MOD for p in lp_keys.prime_stream(need_len)]
    totient_mod = [(p - 1) % RUNE_MOD for p in lp_keys.prime_stream(need_len)]
    fib_3301_primes = [(3301 - p) % RUNE_MOD for p in lp_keys.prime_stream(need_len)]

    def _rep(k: Sequence[int]) -> list[int]:
        kl = len(k)
        return [k[i % kl] for i in range(need_len)]

    inner_specs: list[tuple[str, list[int], Sequence[int]]] = [
        ("divinity", _rep(solved.DIVINITY), range(len(solved.DIVINITY))),
        ("divinity_within", _rep(div_within), range(len(div_within))),
        ("loss_of_divinity", _rep(loss_div), range(len(loss_div))),
        ("divinity_prime_vals", _rep([lp_gematria.PRIME_VALUES[r] % RUNE_MOD for r in solved.DIVINITY]), range(len(solved.DIVINITY))),
        ("divinity_totient_vals", _rep([(lp_gematria.PRIME_VALUES[r] - 1) % RUNE_MOD for r in solved.DIVINITY]), range(len(solved.DIVINITY))),
        ("primes", primes_mod, (0,)),
        ("totient", totient_mod, (0,)),
        ("3301_minus_primes", fib_3301_primes, (0,)),
    ]

    two_layer_trials = 0
    best_two_layer = float("-inf")
    best_two_layer_meta: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []
    probe7 = seg7[:400] if quick else seg7

    for outer_name, outer_key in outer_specs:
        peeled = _peel_outer_layer(probe7, outer_name, outer_key)
        for inner_name, inner_key, starts in inner_specs:
            for inner_mode in ("sub", "beaufort"):
                score = fastdetect.log_lr(peeled, inner_key, q, mode=inner_mode, starts=starts)
                two_layer_trials += 1
                if score > best_two_layer:
                    best_two_layer = score
                    best_two_layer_meta = {
                        "outer": outer_name,
                        "inner": inner_name,
                        "inner_mode": inner_mode,
                        "log_lr": round(score, 4),
                    }
                if score >= THRESHOLD_LOG_LR:
                    full_peeled = _peel_outer_layer(seg7, outer_name, outer_key)
                    full_score = fastdetect.log_lr(full_peeled, inner_key, q, mode=inner_mode, starts=starts)
                    verified = _verify_hit(
                        f"two_layer:{outer_name}+{inner_name}",
                        full_peeled,
                        inner_key,
                        q,
                        wordlist,
                        inner_mode,
                        full_score,
                        word_lengths=seg7_wlens,
                        starts=starts,
                    )
                    if verified is not None:
                        hits.append(verified)

    # 2. Perimeter border shedding (scans 17..72)
    lp2_pages = [p for p in corpus.pages if 17 <= p.scan <= 72]
    interior_runes: list[int] = []
    border_runes: list[int] = []
    nonempty_interior_pages = 0
    for p in lp2_pages:
        intr = shed_page_border(p.raw)
        bdr = extract_page_border(p.raw)
        if intr:
            nonempty_interior_pages += 1
        interior_runes.extend(intr)
        border_runes.extend(bdr)

    border_trials = 0
    best_border = float("-inf")
    best_border_meta: dict[str, Any] = {}
    intr_probe = interior_runes[: min(600, len(interior_runes))]
    bdr_probe = border_runes[: min(600, len(border_runes))]
    bdr_rep = (border_runes * ((len(intr_probe) // max(1, len(border_runes))) + 2))[: len(intr_probe) + 32]
    intr_rep = (interior_runes * ((len(bdr_probe) // max(1, len(interior_runes))) + 2))[: len(bdr_probe) + 32]
    border_candidates: list[tuple[str, Sequence[int], Sequence[int], Sequence[int]]] = [
        ("interior_by_divinity", intr_probe, _rep(solved.DIVINITY), range(8)),
        ("interior_by_firfumferenfe", intr_probe, _rep(solved.FIRFUMFERENFE), range(13)),
        ("interior_by_totient", intr_probe, totient_mod, (0,)),
        ("interior_by_primes", intr_probe, primes_mod, (0,)),
        ("interior_by_border", intr_probe, bdr_rep, range(8)),
        ("border_by_divinity", bdr_probe, _rep(solved.DIVINITY), range(8)),
        ("border_by_interior", bdr_probe, intr_rep, range(8)),
    ]
    for cname, tgt, kstream, starts in border_candidates:
        for mode in ("sub", "beaufort"):
            sc = fastdetect.log_lr(tgt, kstream, q, mode=mode, starts=starts)
            border_trials += 1
            if sc > best_border:
                best_border = sc
                best_border_meta = {"candidate": cname, "mode": mode, "log_lr": round(sc, 4)}
            verified = _verify_hit(f"border:{cname}", tgt, kstream, q, wordlist, mode, sc, starts=starts)
            if verified is not None:
                hits.append(verified)

    # 3. Geometric circumference & area streams
    geom_len = len(seg7) + 32
    primes_geom = lp_keys.prime_stream(geom_len)
    geom_streams: dict[str, list[int]] = {
        "2pi_r_round": [round(2.0 * math.pi * r) % RUNE_MOD for r in range(1, geom_len + 1)],
        "2pi_r_floor": [int(2.0 * math.pi * r) % RUNE_MOD for r in range(1, geom_len + 1)],
        "pi_r2_round": [round(math.pi * r * r) % RUNE_MOD for r in range(1, geom_len + 1)],
        "pi_r2_floor": [int(math.pi * r * r) % RUNE_MOD for r in range(1, geom_len + 1)],
        "2pi_p_round": [round(2.0 * math.pi * p) % RUNE_MOD for p in primes_geom],
        "2pi_p_floor": [int(2.0 * math.pi * p) % RUNE_MOD for p in primes_geom],
        "pi_p2_round": [round(math.pi * p * p) % RUNE_MOD for p in primes_geom],
        "2pi_totient_round": [round(2.0 * math.pi * (p - 1)) % RUNE_MOD for p in primes_geom],
        "pi_base29": lp_keys.constant_digits("pi", geom_len, RUNE_MOD),
        "tau_base29": [(2 * d) % RUNE_MOD for d in lp_keys.constant_digits("pi", geom_len, RUNE_MOD)],
    }
    geom_trials = 0
    best_geom = float("-inf")
    best_geom_meta: dict[str, Any] = {}
    for gname, gkey in geom_streams.items():
        for mode in ("sub", "beaufort", "add"):
            sc = fastdetect.log_lr(probe7, gkey, q, mode=mode, starts=(0,))
            geom_trials += 1
            if sc > best_geom:
                best_geom = sc
                best_geom_meta = {"stream": gname, "mode": mode, "log_lr": round(sc, 4)}
            verified = _verify_hit(
                f"geom:{gname}", seg7, gkey, q, wordlist, mode, sc, word_lengths=seg7_wlens, starts=(0,)
            )
            if verified is not None:
                hits.append(verified)

    # 4. LP1 running keys
    plain_words = ctx["plain_words"]
    lp1_plain_all = [r for w in plain_words for r in w]
    lp1_plain_0_6 = [r for s in (0, 1, 2, 3, 4, 5, 6) for r in corpus.segment_runes(s)]
    lp1_seg4 = corpus.segment_runes(4)
    lp1_seg5 = corpus.segment_runes(5)
    lp1_keys: dict[str, list[int]] = {
        "lp1_solved_plain": lp1_plain_all,
        "lp1_solved_plain_rev": list(reversed(lp1_plain_all)),
        "lp1_cipher_0_6": lp1_plain_0_6,
        "lp1_cipher_0_6_rev": list(reversed(lp1_plain_0_6)),
        "lp1_word_sums": [lp_gematria.gematria_sum(w) % RUNE_MOD for w in plain_words],
        "lp1_prime_vals": [lp_gematria.PRIME_VALUES[r] % RUNE_MOD for r in lp1_plain_all],
        "lp1_totient_vals": [(lp_gematria.PRIME_VALUES[r] - 1) % RUNE_MOD for r in lp1_plain_all],
        "lp1_seg4_plus_seg5": lp1_seg4 + lp1_seg5,
    }
    lp1_trials = 0
    best_lp1 = float("-inf")
    best_lp1_meta: dict[str, Any] = {}
    probe_lp1_target = seg7[:400]
    for kname, kseq in lp1_keys.items():
        if len(kseq) < 64:
            continue
        reps = (len(seg7) // len(kseq)) + 2
        long_k = (kseq * reps)[: len(seg7) + len(kseq)]
        starts_range = range(min(len(kseq), 120 if quick else 250))
        for mode in ("sub", "beaufort", "add"):
            sc = fastdetect.log_lr(probe_lp1_target, long_k, q, mode=mode, starts=starts_range)
            lp1_trials += 1
            if sc > best_lp1:
                best_lp1 = sc
                best_lp1_meta = {"key": kname, "mode": mode, "log_lr": round(sc, 4)}
            if sc >= THRESHOLD_LOG_LR:
                sc_full = fastdetect.log_lr(seg7, long_k, q, mode=mode, starts=starts_range)
                verified = _verify_hit(
                    f"lp1_key:{kname}", seg7, long_k, q, wordlist, mode, sc_full, word_lengths=seg7_wlens, starts=starts_range
                )
                if verified is not None:
                    hits.append(verified)

    best_overall = max(best_two_layer, best_border, best_geom, best_lp1)
    return {
        "two_layer_trials": two_layer_trials,
        "best_two_layer_log_lr": round(best_two_layer, 4),
        "best_two_layer": best_two_layer_meta,
        "border_shedding": {
            "lp2_pages_count": len(lp2_pages),
            "nonempty_interior_pages": nonempty_interior_pages,
            "interior_rune_count": len(interior_runes),
            "border_rune_count": len(border_runes),
            "trials": border_trials,
            "best_log_lr": round(best_border, 4),
            "best_candidate": best_border_meta,
        },
        "geometric_streams": {
            "stream_count": len(geom_streams),
            "trials": geom_trials,
            "best_log_lr": round(best_geom, 4),
            "best_candidate": best_geom_meta,
        },
        "lp1_running_keys": {
            "key_count": len(lp1_keys),
            "trials": lp1_trials,
            "best_log_lr": round(best_lp1, 4),
            "best_candidate": best_lp1_meta,
        },
        "total_trials": two_layer_trials + border_trials + geom_trials + lp1_trials,
        "best_log_lr": round(best_overall, 4),
        "hits": hits,
    }


def _build_cicada_seeds(ctx: dict[str, Any]) -> list[tuple[str, bytes, int]]:
    """Build >= 24 canonical Cicada seeds (words, hashes, grid, outguess hints, numbers)."""
    og_dir = common.UPSTREAM_DIR / "data" / "outguess"
    an_end_hash = ctx["an_end_hash"]
    grid_bytes = ctx["grid_bytes"]
    folly_bytes = (og_dir / "folly_hint.txt").read_bytes()
    wisdom_bytes = (og_dir / "wisdom_hint.txt").read_bytes()
    page00_bytes = (og_dir / "page_00.txt").read_bytes()
    page08_bytes = (og_dir / "page_08.txt").read_bytes()

    seeds: list[tuple[str, bytes, int]] = [
        ("str_3301", b"3301", 3301),
        ("str_DIVINITY", b"DIVINITY", int.from_bytes(b"DIVINITY", "big")),
        ("str_CIRCUMFERENCE", b"CIRCUMFERENCE", int.from_bytes(b"CIRCUMFERENCE", "big")),
        ("str_FIRFUMFERENFE", b"FIRFUMFERENFE", int.from_bytes(b"FIRFUMFERENFE", "big")),
        ("str_INSTAR", b"INSTAR", int.from_bytes(b"INSTAR", "big")),
        ("str_PARABLE", b"PARABLE", int.from_bytes(b"PARABLE", "big")),
        ("str_AN_END", b"AN END", int.from_bytes(b"AN END", "big")),
        ("str_WELCOMEPILGRIM", b"WELCOMEPILGRIM", int.from_bytes(b"WELCOMEPILGRIM", "big")),
        ("str_PRIMES", b"PRIMES", int.from_bytes(b"PRIMES", "big")),
        ("str_TOTIENT", b"TOTIENT", int.from_bytes(b"TOTIENT", "big")),
        ("str_WISDOM", b"WISDOM", int.from_bytes(b"WISDOM", "big")),
        ("str_KOAN", b"KOAN", int.from_bytes(b"KOAN", "big")),
        ("str_7A35090F", b"7A35090F", 0x7A35090F),
        ("an_end_hash_bytes", an_end_hash, int.from_bytes(an_end_hash[:8], "big")),
        ("an_end_hash_hex", an_end_hash.hex().encode("ascii"), int.from_bytes(an_end_hash[8:16], "big")),
        ("grid_bytes", grid_bytes, int.from_bytes(grid_bytes[:8], "big")),
        ("folly_hint", folly_bytes, int.from_bytes(folly_bytes[:8], "big")),
        ("wisdom_hint", wisdom_bytes, int.from_bytes(wisdom_bytes[:8], "big")),
        ("page_00_txt", page00_bytes, int.from_bytes(page00_bytes[:8], "big")),
        ("page_08_txt", page08_bytes, int.from_bytes(page08_bytes[:8], "big")),
        ("int_1033", b"1033", 1033),
        ("int_1729", b"1729", 1729),
        ("int_3299", b"3299", 3299),
        ("int_167", b"167", 167),
    ]
    return seeds


def _run_stage_at_suite(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    """Run Stage AT hash chains and PRNG generators across >= 20 Cicada seeds."""
    from tools.lpcore import fastdetect

    q = ctx["q"]
    wordlist = ctx["wordlist"]
    seg7 = ctx["lp2_segments"][7]
    seg15 = ctx["lp2_segments"][15]
    seg7_wlens = [len(w.runes) for w in ctx["corpus"].rune_words(7)]
    seg15_wlens = [len(w.runes) for w in ctx["corpus"].rune_words(15)]

    seeds = _build_cicada_seeds(ctx)
    probe7 = seg7[:400]
    probe15 = seg15[:400]
    stream_len = 460
    mappings = ("mod",) if quick else ("mod", "rejection")
    cipher_modes = ("sub", "beaufort") if quick else ("sub", "beaufort", "add")

    hash_trials = 0
    best_hash = float("-inf")
    best_hash_meta: dict[str, Any] = {}
    prng_trials = 0
    best_prng = float("-inf")
    best_prng_meta: dict[str, Any] = {}
    hits: list[dict[str, Any]] = []

    targets = (("seg7", probe7, seg7, seg7_wlens),) if quick else (
        ("seg7", probe7, seg7, seg7_wlens),
        ("seg15", probe15, seg15, seg15_wlens),
    )

    for sname, sbytes, _sint in seeds:
        for algo in HASH_ALGOS:
            for hmode in HASH_MODES:
                for mapping in mappings:
                    key = hash_chain_stream(sbytes, algo, stream_len, mode=hmode, mapping=mapping)
                    for tname, probe, full_seg, wlens in targets:
                        for cmode in cipher_modes:
                            sc = fastdetect.log_lr(probe, key, q, mode=cmode, starts=(0,))
                            hash_trials += 1
                            if sc > best_hash:
                                best_hash = sc
                                best_hash_meta = {
                                    "seed": sname,
                                    "algo": algo,
                                    "hash_mode": hmode,
                                    "mapping": mapping,
                                    "target": tname,
                                    "cipher_mode": cmode,
                                    "log_lr": round(sc, 4),
                                }
                            if sc >= THRESHOLD_LOG_LR:
                                full_key = hash_chain_stream(
                                    sbytes, algo, len(full_seg) + 64, mode=hmode, mapping=mapping
                                )
                                sc_full = fastdetect.log_lr(full_seg, full_key, q, mode=cmode, starts=(0,))
                                verified = _verify_hit(
                                    f"hash:{algo}:{hmode}:{sname}:{tname}",
                                    full_seg,
                                    full_key,
                                    q,
                                    wordlist,
                                    cmode,
                                    sc_full,
                                    word_lengths=wlens,
                                    starts=(0,),
                                )
                                if verified is not None:
                                    hits.append(verified)

    for sname, sbytes, sint in seeds:
        for algo in PRNG_ALGOS:
            seed_val: int | bytes = sbytes if algo == "rc4" else sint
            for mapping in mappings:
                key = prng_stream(seed_val, algo, stream_len, mapping=mapping)
                for tname, probe, full_seg, wlens in targets:
                    for cmode in cipher_modes:
                        sc = fastdetect.log_lr(probe, key, q, mode=cmode, starts=(0,))
                        prng_trials += 1
                        if sc > best_prng:
                            best_prng = sc
                            best_prng_meta = {
                                "seed": sname,
                                "algo": algo,
                                "mapping": mapping,
                                "target": tname,
                                "cipher_mode": cmode,
                                "log_lr": round(sc, 4),
                            }
                        if sc >= THRESHOLD_LOG_LR:
                            full_key = prng_stream(seed_val, algo, len(full_seg) + 64, mapping=mapping)
                            sc_full = fastdetect.log_lr(full_seg, full_key, q, mode=cmode, starts=(0,))
                            verified = _verify_hit(
                                f"prng:{algo}:{sname}:{tname}",
                                full_seg,
                                full_key,
                                q,
                                wordlist,
                                cmode,
                                sc_full,
                                word_lengths=wlens,
                                starts=(0,),
                            )
                            if verified is not None:
                                hits.append(verified)

    return {
        "seed_count": len(seeds),
        "seed_names": [s[0] for s in seeds],
        "hash_algorithms": list(HASH_ALGOS),
        "hash_modes": list(HASH_MODES),
        "prng_algorithms": list(PRNG_ALGOS),
        "hash_chain_trials": hash_trials,
        "best_hash_log_lr": round(best_hash, 4),
        "best_hash_candidate": best_hash_meta,
        "prng_trials": prng_trials,
        "best_prng_log_lr": round(best_prng, 4),
        "best_prng_candidate": best_prng_meta,
        "total_trials": hash_trials + prng_trials,
        "best_log_lr": round(max(best_hash, best_prng), 4),
        "hits": hits,
    }


def _run_controls(ctx: dict[str, Any]) -> dict[str, Any]:
    """Run planted positive controls and anti-doublet synthetic null controls."""
    from tools.lpcore import fastdetect, gematria as lp_gematria, keys as lp_keys, solved

    q = ctx["q"]
    wordlist = ctx["wordlist"]
    plain_words = ctx["plain_words"]
    plain_400 = [r for w in plain_words for r in w][:400]
    plain_wlens = [len(w) for w in plain_words]

    # 1. Exact vector & deterministic API checks
    keccak_empty_ok = keccak_512(b"").hex() == (
        "0eab42de4c3ceb9235fc91acffe746b29c29a8c366b7c60e4e67c466f36a4304"
        "c00fa9caf9d87976ba469bcbe06713b435f091ef2769fb160cdab33d3670680e"
    )
    keccak_abc_ok = keccak_512(b"abc").hex() == (
        "18587dc2ea106b9a1563e32b3312421ca164c7f1f07bc922a9c83d77cea3a1e5"
        "d0c69910739025372dc14ac9642629379540c17e2a65b19d77aa511a9d00bb96"
    )
    keccak_ne_sha3_ok = keccak_512(b"abc") != hashlib.sha3_512(b"abc").digest()
    rc4_vec_ok = rc4_crypt(bytes.fromhex("0102030405"), bytes(16), drop=0).hex() == "b2396305f03dc027ccc3524a0a1118a8"
    shed_border_ok = shed_page_border("ᚠᚢᚦᚩ/\nᚱᚳᚷᚹ/\nᚻᚾᛁᛄ/\nᛇᛈᛉᛋ") == [5, 6, 9, 10]

    # 2. Two-layer FIRFUMFERENFE + DIVINITY positive control (anti-doublet keep=0.19)
    div_long = [solved.DIVINITY[i % len(solved.DIVINITY)] for i in range(460)]
    inner_cipher = lp_keys.encrypt_dodging(plain_400, div_long[3:], keep=0.19, seed=3301, rekey="next")
    firf = solved.FIRFUMFERENFE
    two_layer_cipher = [(c + firf[i % len(firf)]) % RUNE_MOD for i, c in enumerate(inner_cipher)]
    peeled = _peel_outer_layer(two_layer_cipher, "firfumferenfe_sub", firf)
    two_layer_pos_lr = fastdetect.log_lr(peeled, div_long, q, mode="sub", starts=range(len(solved.DIVINITY)))
    two_layer_hit = _verify_hit(
        "ctrl_two_layer", peeled, div_long, q, wordlist, "sub", two_layer_pos_lr,
        word_lengths=plain_wlens, starts=range(len(solved.DIVINITY)),
    )
    wrong_peel = _peel_outer_layer(two_layer_cipher, "shift_24", None)
    two_layer_wrong_lr = fastdetect.log_lr(wrong_peel, div_long, q, mode="sub", starts=range(len(solved.DIVINITY)))

    # 3. Stage AT hash-chain positive control (keccak_512 counter)
    hash_key = hash_chain_stream(b"DIVINITY", "keccak_512", 460, mode="counter")
    hash_cipher = lp_keys.encrypt_dodging(plain_400, hash_key, keep=0.19, seed=4401, rekey="next")
    hash_pos_lr = fastdetect.log_lr(hash_cipher, hash_key, q, mode="sub", starts=(0,))
    hash_hit = _verify_hit("ctrl_hash_keccak", hash_cipher, hash_key, q, wordlist, "sub", hash_pos_lr, word_lengths=plain_wlens)

    # 4. Stage AT PRNG positive controls (mt19937 and rc4)
    mt_key = prng_stream(3301, "mt19937", 460)
    mt_cipher = lp_keys.encrypt_dodging(plain_400, mt_key, keep=0.19, seed=5501, rekey="next")
    mt_pos_lr = fastdetect.log_lr(mt_cipher, mt_key, q, mode="sub", starts=(0,))
    mt_hit = _verify_hit("ctrl_prng_mt19937", mt_cipher, mt_key, q, wordlist, "sub", mt_pos_lr, word_lengths=plain_wlens)

    rc4_key = prng_stream(b"CIRCUMFERENCE", "rc4", 460)
    rc4_cipher = lp_keys.encrypt_dodging(plain_400, rc4_key, keep=0.19, seed=6601, rekey="next")
    rc4_pos_lr = fastdetect.log_lr(rc4_cipher, rc4_key, q, mode="sub", starts=(0,))
    rc4_hit = _verify_hit("ctrl_prng_rc4", rc4_cipher, rc4_key, q, wordlist, "sub", rc4_pos_lr, word_lengths=plain_wlens)

    # 5. Synthetic null controls (5 flat-key anti-doublet ciphertexts)
    null_scores: list[float] = []
    null_false_hits = 0
    for idx in range(5):
        rand_key = lp_keys.random_key(460, seed=9000 + idx)
        null_cipher = lp_keys.encrypt_dodging(plain_400, rand_key, keep=0.19, seed=8000 + idx, rekey="next")
        peeled_null = _peel_outer_layer(null_cipher, "firfumferenfe_sub", firf)
        s_two = fastdetect.log_lr(peeled_null, div_long, q, mode="sub", starts=range(len(solved.DIVINITY)))
        s_hash = fastdetect.log_lr(null_cipher, hash_key, q, mode="sub", starts=(0,))
        s_mt = fastdetect.log_lr(null_cipher, mt_key, q, mode="sub", starts=(0,))
        null_scores.extend([round(s_two, 4), round(s_hash, 4), round(s_mt, 4)])
        if max(s_two, s_hash, s_mt) >= THRESHOLD_LOG_LR:
            null_false_hits += 1

    # 6. Gibberish rejection check
    gibberish_latin = lp_gematria.indices_to_latin(lp_keys.random_key(200, seed=777))
    gib_score = common.score_english_words(gibberish_latin, wordlist)
    gibberish_rejected = float(gib_score.get("unspaced_char_fraction", gib_score["match_fraction"])) < 0.50

    positive_passed = bool(
        keccak_empty_ok
        and keccak_abc_ok
        and keccak_ne_sha3_ok
        and rc4_vec_ok
        and shed_border_ok
        and two_layer_pos_lr >= THRESHOLD_LOG_LR
        and two_layer_hit is not None
        and hash_pos_lr >= THRESHOLD_LOG_LR
        and hash_hit is not None
        and mt_pos_lr >= THRESHOLD_LOG_LR
        and mt_hit is not None
        and rc4_pos_lr >= THRESHOLD_LOG_LR
        and rc4_hit is not None
    )
    negative_passed = bool(
        two_layer_wrong_lr < THRESHOLD_LOG_LR
        and null_false_hits == 0
        and max(null_scores) < THRESHOLD_LOG_LR
        and gibberish_rejected
    )

    return {
        "valid": bool(positive_passed and negative_passed),
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "details": {
            "keccak_empty_ok": keccak_empty_ok,
            "keccak_abc_ok": keccak_abc_ok,
            "keccak_ne_sha3_ok": keccak_ne_sha3_ok,
            "rc4_vector_ok": rc4_vec_ok,
            "shed_border_vector_ok": shed_border_ok,
            "two_layer_positive_log_lr": round(two_layer_pos_lr, 4),
            "two_layer_wrong_peel_log_lr": round(two_layer_wrong_lr, 4),
            "two_layer_positive_coverage": two_layer_hit["coverage"] if two_layer_hit else 0.0,
            "hash_chain_positive_log_lr": round(hash_pos_lr, 4),
            "hash_chain_positive_coverage": hash_hit["coverage"] if hash_hit else 0.0,
            "prng_positive_log_lr": round(mt_pos_lr, 4),
            "prng_positive_coverage": mt_hit["coverage"] if mt_hit else 0.0,
            "rc4_positive_log_lr": round(rc4_pos_lr, 4),
            "rc4_positive_coverage": rc4_hit["coverage"] if rc4_hit else 0.0,
            "null_false_hits": null_false_hits,
            "null_max_log_lr": max(null_scores),
            "null_scores": null_scores,
            "gibberish_rejected": gibberish_rejected,
        },
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute LP1 hints suite and Stage AT hash/PRNG suite and write the JSON report."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()

    controls = _run_controls(ctx)
    cd_findings = _run_circumference_divinity_suite(ctx, quick=quick)
    at_findings = _run_stage_at_suite(ctx, quick=quick)

    all_hits = list(cd_findings["hits"]) + list(at_findings["hits"])
    total_trials = int(cd_findings["total_trials"]) + int(at_findings["total_trials"])
    best_score = round(max(float(cd_findings["best_log_lr"]), float(at_findings["best_log_lr"])), 4)
    status = "HIT" if all_hits else ("COMPLETED" if controls["valid"] else "FAILED")
    elapsed = round(time.perf_counter() - t0, 4)

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": controls,
        "trials": total_trials,
        "best_score": best_score,
        "threshold": THRESHOLD_LOG_LR,
        "hits": all_hits,
        "findings": {
            "quick_mode": quick,
            "circumference_divinity": cd_findings,
            "stage_at": at_findings,
        },
        "elapsed_sec": elapsed,
    }
    common.write_report(STAGE_ID, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LP1 circumference/divinity hints and Stage AT hash/PRNG suite.")
    parser.add_argument("--quick", action="store_true", help="Run a faster subset while keeping full contract coverage.")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{STAGE_ID}] status={rep['status']} controls_valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']} hits={len(rep['hits'])} "
        f"elapsed={rep['elapsed_sec']:.2f}s"
    )
    return 0 if rep["controls"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

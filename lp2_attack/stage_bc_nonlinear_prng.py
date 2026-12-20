"""Stage BC (T4): Nonlinear/Binary Generators, C12 PRNG Sweeps, and C24 State Recovery."""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

from . import common
from . import round2_common as rc
from .run_all import verify_candidate_hit

STAGE_ID = "stage_bc_nonlinear_prng"
N_RUNES = 29
MASK32 = 0xFFFFFFFF
MASK48 = (1 << 48) - 1
MASK64 = 0xFFFFFFFFFFFFFFFF
JAVA_A = 0x5DEECE66D
JAVA_C = 0xB
THRESHOLD_LOG_LR = 25.0

_CPP_PATH = Path(__file__).resolve().parent / "stage_bc_engine.cpp"
_LIB_PATH = Path(__file__).resolve().parent / "libstage_bc.so"

_MODES = ("sub", "beaufort", "add")


class _SweepCandidate(ctypes.Structure):
    _fields_ = [
        ("id1", ctypes.c_int),
        ("id2", ctypes.c_int),
        ("id3", ctypes.c_int),
        ("mode", ctypes.c_int),
        ("log_lr", ctypes.c_double),
        ("raw_ll", ctypes.c_double),
    ]


class _C12CascadeDiag(ctypes.Structure):
    _fields_ = [
        ("stage1_passed", ctypes.c_longlong),
        ("stage2_passed", ctypes.c_longlong),
        ("best_stage1_ll", ctypes.c_double),
        ("best_stage2_ll", ctypes.c_double),
        ("best_stage3_ll", ctypes.c_double),
    ]


def _load_lib() -> ctypes.CDLL:
    rc.compile_shared_lib(_CPP_PATH, _LIB_PATH)
    lib = ctypes.CDLL(str(_LIB_PATH))

    lib.glibc_hmm_score_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.glibc_hmm_score_c.restype = ctypes.c_double

    lib.glibc_hmm_calibrate_null_c.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.glibc_hmm_calibrate_null_c.restype = None

    lib.recover_java_lll_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.recover_java_lll_c.restype = ctypes.c_int

    lib.score_keystreams_batch_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.score_keystreams_batch_c.restype = None

    lib.sweep_gf2_lfsr_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(_SweepCandidate),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sweep_gf2_lfsr_c.restype = ctypes.c_int

    lib.sweep_c12_prng_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.POINTER(_SweepCandidate),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sweep_c12_prng_c.restype = ctypes.c_int

    lib.sweep_c12_prng_diag_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.POINTER(_SweepCandidate),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_C12CascadeDiag),
    ]
    lib.sweep_c12_prng_diag_c.restype = ctypes.c_int

    lib.sweep_nonlinear_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(_SweepCandidate),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sweep_nonlinear_c.restype = ctypes.c_int

    lib.mt19937_lag_audit_c.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mt19937_lag_audit_c.restype = None

    return lib


_LIB = _load_lib()
_LP1_Q_CACHE: list[float] | None = None
_GLIBC_NULL_CACHE: dict[tuple[int, str], tuple[float, float]] = {}


def _get_lp1_q() -> list[float]:
    global _LP1_Q_CACHE
    if _LP1_Q_CACHE is None:
        ctx = common.load_lp_context()
        _LP1_Q_CACHE = [float(x) for x in ctx["q"]]
    return _LP1_Q_CACHE


# =========================================================================
# Exported PRNG & Cryptanalysis Primitives
# =========================================================================


def glibc_random_stream(
    seed: int = 1,
    n: int = 32,
    state_words: Sequence[int] | None = None,
) -> list[int]:
    """Generate exact glibc TYPE_3 `random()` 31-bit outputs."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return []

    if state_words is not None:
        if len(state_words) != 31:
            raise ValueError(f"state_words must have length 31, got {len(state_words)}")
        st = [int(w) & MASK32 for w in state_words]
        fptr, rptr = 3, 0
    else:
        word = int(seed) & MASK32
        if word >= 0x80000000:
            word -= 0x100000000
        if word == 0:
            word = 1
        st = [0] * 31
        st[0] = word & MASK32
        for i in range(1, 31):
            # Exact glibc __srandom_r C division/modulo semantics (truncating toward zero)
            hi = int(word / 127773)
            lo = word - hi * 127773
            word = 16807 * lo - 2836 * hi
            if word < 0:
                word += 2147483647
            st[i] = word & MASK32
        fptr, rptr = 3, 0
        for _ in range(310):
            st[fptr] = (st[fptr] + st[rptr]) & MASK32
            fptr = (fptr + 1) % 31
            rptr = (rptr + 1) % 31

    out: list[int] = []
    for _ in range(n):
        st[fptr] = (st[fptr] + st[rptr]) & MASK32
        out.append((st[fptr] >> 1) & 0x7FFFFFFF)
        fptr = (fptr + 1) % 31
        rptr = (rptr + 1) % 31
    return out


def _build_glibc_em_hit(q: Sequence[float], sign: str) -> list[float]:
    if sign not in _MODES:
        raise ValueError(f"Unknown sign {sign!r}; expected one of {_MODES}")
    dist_p = [0.0] * N_RUNES
    for a in range(N_RUNES):
        qa = q[a]
        for b in range(N_RUNES):
            qab = qa * q[b]
            for c in range(N_RUNES):
                idx = (a - b - c) % N_RUNES
                if sign == "beaufort":
                    idx = (-idx) % N_RUNES
                dist_p[idx] += qab * q[c]

    if sign == "add":
        delta_k = {0: 0.375, 28: 0.125, 8: 0.375, 7: 0.125}
    else:
        delta_k = {0: 0.375, 1: 0.125, 21: 0.375, 22: 0.125}

    dist_hit = [0.0] * N_RUNES
    for dp, pp in enumerate(dist_p):
        for dk, pk in delta_k.items():
            dist_hit[(dp + dk) % N_RUNES] += pp * pk

    return [0.916 * (h * N_RUNES) + 0.084 for h in dist_hit]


def glibc_lag_distinguisher(cipher: Sequence[int], sign: str = "sub") -> dict[str, Any]:
    """Run C24 Tier-3 drift-aware 6-state Forward HMM distinguisher for glibc lag-3/31."""
    if sign not in _MODES:
        raise ValueError(f"Unknown sign {sign!r}; expected one of {_MODES}")
    n = len(cipher)
    for x in cipher:
        if not (0 <= x < N_RUNES):
            raise ValueError(f"Cipher rune out of range [0, 28]: {x}")
    if n < 40:
        return {
            "z": 0.0,
            "log_lr": 0.0,
            "null_mean": 0.0,
            "null_sd": 1.0,
            "p_value": 1.0,
            "sign": sign,
            "n": n,
        }

    q = _get_lp1_q()
    em_hit = _build_glibc_em_hit(q, sign)
    c_arr = (ctypes.c_int * n)(*cipher)
    em_arr = (ctypes.c_double * N_RUNES)(*em_hit)
    score = float(_LIB.glibc_hmm_score_c(c_arr, n, em_arr))

    cache_key = (n, sign)
    if cache_key not in _GLIBC_NULL_CACHE:
        q_arr = (ctypes.c_double * N_RUNES)(*q)
        m_out = ctypes.c_double(0.0)
        s_out = ctypes.c_double(1.0)
        _LIB.glibc_hmm_calibrate_null_c(
            n,
            q_arr,
            em_arr,
            200,
            ctypes.c_uint64(3301 + n),
            ctypes.byref(m_out),
            ctypes.byref(s_out),
        )
        _GLIBC_NULL_CACHE[cache_key] = (float(m_out.value), max(float(s_out.value), 1e-6))

    null_mean, null_sd = _GLIBC_NULL_CACHE[cache_key]
    z = (score - null_mean) / null_sd
    p_value = 0.5 * math.erfc(z / math.sqrt(2.0))
    return {
        "z": float(z),
        "log_lr": float(score),
        "null_mean": float(null_mean),
        "null_sd": float(null_sd),
        "p_value": float(p_value),
        "sign": sign,
        "n": n,
    }


def java_random_next_int29(
    seed: int = 0,
    n: int = 32,
    raw_state48: int | None = None,
) -> list[int]:
    """Generate exact OpenJDK `java.util.Random.nextInt(29)` outputs."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n == 0:
        return []
    if raw_state48 is not None:
        st = int(raw_state48) & MASK48
    else:
        st = (int(seed) ^ JAVA_A) & MASK48

    out: list[int] = []
    limit = 1 << 31
    while len(out) < n:
        st = (st * JAVA_A + JAVA_C) & MASK48
        u = st >> 17
        r = u % N_RUNES
        if u - r + 28 < limit:
            out.append(r)
    return out


def recover_java_random_state_lll(
    outputs: Sequence[int],
    max_low_bits: int = 17,
) -> dict[str, Any]:
    """Recover the exact 48-bit internal state of `java.util.Random` from `nextInt(29)` outputs via LLL."""
    if max_low_bits < 1 or max_low_bits > 32:
        raise ValueError(f"max_low_bits must be in [1, 32], got {max_low_bits}")
    outs = [int(x) for x in outputs]
    for x in outs:
        if not (0 <= x < N_RUNES):
            raise ValueError(f"Output out of range [0, 28]: {x}")
    if len(outs) < 12:
        return {
            "found": False,
            "state48": None,
            "seed_candidate": None,
            "outputs_checked": len(outs),
            "max_low_bits": max_low_bits,
            "elapsed_ms": 0.0,
        }

    t0 = time.perf_counter()
    c_outs = (ctypes.c_int * len(outs))(*outs)
    out_state = ctypes.c_uint64(0)
    ok = int(_LIB.recover_java_lll_c(c_outs, len(outs), int(max_low_bits), ctypes.byref(out_state)))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if ok == 1:
        st48 = int(out_state.value) & MASK48
        return {
            "found": True,
            "state48": st48,
            "seed_candidate": (st48 ^ JAVA_A) & MASK48,
            "outputs_checked": len(outs),
            "max_low_bits": max_low_bits,
            "elapsed_ms": elapsed_ms,
        }
    return {
        "found": False,
        "state48": None,
        "seed_candidate": None,
        "outputs_checked": len(outs),
        "max_low_bits": max_low_bits,
        "elapsed_ms": elapsed_ms,
    }


def php_mt_rand_stream(
    seed: int,
    n: int,
    legacy_bug: bool = True,
    mode: str = "mod29",
) -> list[int]:
    """Generate PHP `mt_rand` stream (supporting PHP < 7.1 `u & 1` legacy bug and modern MT19937)."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if mode not in ("mod29", "range29", "plus1", "raw31", "raw32"):
        raise ValueError(f"Unsupported mode {mode!r}")
    if n == 0:
        return []

    mt = [0] * 624
    mt[0] = int(seed) & MASK32
    for i in range(1, 624):
        mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & MASK32

    def twist() -> None:
        for i in range(624):
            i1 = (i + 1) % 624
            y = (mt[i] & 0x80000000) | (mt[i1] & 0x7FFFFFFF)
            lsb = (mt[i] & 1) if legacy_bug else (mt[i1] & 1)
            mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if lsb else 0)

    out: list[int] = []
    idx = 624
    for _ in range(n):
        if idx >= 624:
            twist()
            idx = 0
        y = mt[idx]
        idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        y &= MASK32
        s1 = y >> 1
        if mode == "mod29":
            out.append(s1 % N_RUNES)
        elif mode == "range29":
            out.append(int(29.0 * s1 / 2147483648.0))
        elif mode == "plus1":
            out.append((s1 + 1) % N_RUNES)
        elif mode == "raw31":
            out.append(s1)
        else:
            out.append(y)
    return out


def gf2_lfsr_stream(
    degree: int,
    tap_mask: int,
    init_state: int,
    n: int,
    mapping: str = "mod29_5bit",
) -> list[int]:
    """Generate a GF(2) Fibonacci LFSR rune stream."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if degree < 1 or degree > 64:
        raise ValueError(f"degree must be in [1, 64], got {degree}")
    if mapping not in ("mod29_5bit", "mod29_8bit", "rejection_5bit", "rejection_8bit", "bits"):
        raise ValueError(f"Unsupported mapping {mapping!r}")
    deg_mask = (1 << degree) - 1
    st = int(init_state) & deg_mask
    taps = int(tap_mask) & deg_mask
    if st == 0:
        raise ValueError("init_state (modulo 2^degree) must be non-zero")
    if taps == 0:
        raise ValueError("tap_mask (modulo 2^degree) must be non-zero")
    if n == 0:
        return []

    if mapping == "bits":
        out: list[int] = []
        for _ in range(n):
            bit = st & 1
            fb = (st & taps).bit_count() & 1
            st = (st >> 1) | (fb << (degree - 1))
            out.append(bit)
        return out

    bits_per_sym = 5 if "5bit" in mapping else 8
    reject = mapping.startswith("rejection")
    limit = 29 if bits_per_sym == 5 else 232

    out = []
    max_steps = n * 64 + 1024
    steps = 0
    while len(out) < n and steps < max_steps:
        val = 0
        for _ in range(bits_per_sym):
            bit = st & 1
            fb = (st & taps).bit_count() & 1
            st = (st >> 1) | (fb << (degree - 1))
            val = (val << 1) | bit
            steps += 1
        if not reject or val < limit:
            out.append(val % N_RUNES)
    if len(out) < n:
        raise ValueError("LFSR tap_mask/init_state failed to emit enough symbols under rejection sampling")
    return out


def bbs_stream(
    modulus: int,
    seed: int,
    n: int,
    mapping: str = "mod29",
) -> list[int]:
    """Generate a Blum Blum Shub (`x_{i+1} = x_i^2 mod modulus`) rune stream."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if modulus < 4:
        raise ValueError(f"modulus must be >= 4, got {modulus}")
    if mapping not in ("mod29", "5bit", "8bit", "lsb_rejection"):
        raise ValueError(f"Unsupported mapping {mapping!r}")
    x = int(seed) % int(modulus)
    if x <= 1 or math.gcd(x, modulus) != 1:
        raise ValueError("seed must be > 1 and coprime to modulus")
    if n == 0:
        return []

    out: list[int] = []
    if mapping == "mod29":
        for _ in range(n):
            x = pow(x, 2, modulus)
            out.append(x % N_RUNES)
        return out

    bits_per_sym = 5 if mapping in ("5bit", "lsb_rejection") else 8
    reject = mapping == "lsb_rejection"
    max_steps = n * 64 + 1024
    steps = 0
    while len(out) < n and steps < max_steps:
        val = 0
        for _ in range(bits_per_sym):
            x = pow(x, 2, modulus)
            val = (val << 1) | (x & 1)
            steps += 1
        if not reject or val < 29:
            out.append(val % N_RUNES)
    if len(out) < n:
        raise ValueError("BBS parameters failed to emit enough symbols under rejection")
    return out


# =========================================================================
# Internal Stream Generators & Scoring Helpers for Stage BC Sweeps
# =========================================================================


def _berlekamp_massey_gf2(bits: Sequence[int]) -> int:
    """Exact Berlekamp-Massey linear complexity over GF(2)."""
    n = len(bits)
    c = 1
    b = 1
    L = 0
    m = -1
    s = 0
    for idx, bit in enumerate(bits):
        s = (s << 1) | (bit & 1)
        # Discrepancy d = sum_{j=0..L} c_j * bits[idx - j] mod 2
        # Compute via bitmask:
        window = s & ((1 << (L + 1)) - 1)
        d = (c & window).bit_count() & 1
        if d:
            t = c
            c ^= b << (idx - m)
            if 2 * L <= idx:
                L = idx + 1 - L
                m = idx
                b = t
    return L


def _rc4_keystream(key: bytes, length: int, drop: int = 0) -> bytes:
    s = list(range(256))
    j = 0
    klen = len(key)
    for i in range(256):
        j = (j + s[i] + key[i % klen]) & 0xFF
        s[i], s[j] = s[j], s[i]
    i = j = 0
    total = drop + length
    out = bytearray(length)
    for step in range(total):
        i = (i + 1) & 0xFF
        j = (j + s[i]) & 0xFF
        s[i], s[j] = s[j], s[i]
        if step >= drop:
            out[step - drop] = s[(s[i] + s[j]) & 0xFF]
    return bytes(out)


def _chacha20_keystream(key32: bytes, nonce16: bytes, length: int) -> bytes:
    cipher = Cipher(algorithms.ChaCha20(key32, nonce16), mode=None)
    enc = cipher.encryptor()
    return enc.update(b"\x00" * length)


def _bytes_to_runes(buf: bytes, length: int, rejection: bool = False) -> list[int]:
    if not rejection:
        return [b % N_RUNES for b in buf[:length]]
    out = [b % N_RUNES for b in buf if b < 232]
    return out[:length]


def _hash_ctr_runes(seed_bytes: bytes, algo: str, length: int, rejection: bool = False) -> list[int]:
    out: list[int] = []
    ctr = 0
    need = length * 2 if rejection else length
    raw = bytearray()
    while len(raw) < need:
        block_in = seed_bytes + ctr.to_bytes(4, "big")
        if algo == "sha256":
            raw.extend(hashlib.sha256(block_in).digest())
        elif algo == "sha512":
            raw.extend(hashlib.sha512(block_in).digest())
        elif algo == "hmac_sha256":
            raw.extend(hmac.new(seed_bytes, ctr.to_bytes(4, "big"), hashlib.sha256).digest())
        else:
            raise ValueError(algo)
        ctr += 1
    out = _bytes_to_runes(bytes(raw), length, rejection=rejection)
    while len(out) < length:
        block_in = seed_bytes + ctr.to_bytes(4, "big")
        d = hashlib.sha256(block_in).digest()
        out.extend(_bytes_to_runes(d, length - len(out), rejection=rejection))
        ctr += 1
    return out[:length]


def _pbkdf2_runes(seed_bytes: bytes, salt: bytes, iters: int, length: int) -> list[int]:
    dk_len = ((length + 31) // 32) * 32
    raw = hashlib.pbkdf2_hmac("sha256", seed_bytes, salt, iters, dklen=dk_len)
    return [b % N_RUNES for b in raw[:length]]


def _score_batch_cpp(
    cipher: Sequence[int],
    keystreams: Sequence[Sequence[int]],
    q: Sequence[float],
    eps: float = 0.03,
) -> tuple[list[float], list[int], list[float]]:
    if not keystreams:
        return [], [], []
    n_keys = len(keystreams)
    stride = len(keystreams[0])
    c_len = len(cipher)
    c_arr = (ctypes.c_int * c_len)(*cipher)
    q_arr = (ctypes.c_double * N_RUNES)(*q)

    flat = (ctypes.c_int * (n_keys * stride))()
    idx = 0
    for ks in keystreams:
        for v in ks:
            flat[idx] = int(v)
            idx += 1

    out_ll = (ctypes.c_double * n_keys)()
    out_mode = (ctypes.c_int * n_keys)()
    out_raw = (ctypes.c_double * n_keys)()
    _LIB.score_keystreams_batch_c(
        c_arr,
        c_len,
        flat,
        n_keys,
        stride,
        q_arr,
        float(eps),
        out_ll,
        out_mode,
        out_raw,
    )
    return [float(out_ll[i]) for i in range(n_keys)], [int(out_mode[i]) for i in range(n_keys)], [float(out_raw[i]) for i in range(n_keys)]


def _viterbi_decode(cipher: Sequence[int], key: Sequence[int], q: Sequence[float], mode: str, eps: float = 0.03) -> list[int]:
    from .stage_at_hints_prng import _viterbi_decode_runes
    return _viterbi_decode_runes(cipher, key, q, start=0, mode=mode, rho=0.02, eps=eps)


def _check_and_verify_hit(
    label: str,
    cipher: Sequence[int],
    key: Sequence[int],
    mode: str,
    score: float,
    ctx: dict[str, Any],
) -> dict[str, Any] | None:
    if score < THRESHOLD_LOG_LR:
        return None
    decoded_runes = _viterbi_decode(cipher, key, ctx["q"], mode, eps=0.03)
    from tools.lpcore import gematria as lp_gematria
    preview = lp_gematria.indices_to_latin(decoded_runes[:200])
    cand = {
        "label": label,
        "mode": mode,
        "log_lr": float(score),
        "decoded_runes": decoded_runes,
        "preview": preview,
    }
    ver = verify_candidate_hit(cand, STAGE_ID, ctx)
    if ver.get("verified"):
        cand["verification"] = ver
        return cand
    return None


def _gen_nonlinear_cpp_stream(gen: int, seed: int, length: int) -> list[int]:
    """Mirror `gen_nl` in stage_bc_engine.cpp bit-for-bit for hit verification."""
    out: list[int] = []
    if gen == 0:
        st = seed & MASK32
        if st == 0:
            st = 0x6D2B79F5
        for _ in range(length):
            st = (st ^ (st << 13)) & MASK32
            st = (st ^ (st >> 17)) & MASK32
            st = (st ^ (st << 5)) & MASK32
            out.append(st % N_RUNES)
        return out
    if gen == 1:
        st = seed & MASK64
        if st == 0:
            st = 0x9E3779B97F4A7C15
        for _ in range(length):
            st = (st ^ (st << 13)) & MASK64
            st = (st ^ (st >> 7)) & MASK64
            st = (st ^ (st << 17)) & MASK64
            out.append(st % N_RUNES)
        return out
    if gen == 2:
        sm = seed & MASK64

        def next_sm() -> int:
            nonlocal sm
            sm = (sm + 0x9E3779B97F4A7C15) & MASK64
            z = ((sm ^ (sm >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
            return (z ^ (z >> 31)) & MASK64

        s = [next_sm(), next_sm(), next_sm(), next_sm()]

        def rotl(x: int, k: int) -> int:
            return ((x << k) | (x >> (64 - k))) & MASK64

        for _ in range(length):
            res = (rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
            t = (s[1] << 17) & MASK64
            s[2] ^= s[0]
            s[3] ^= s[1]
            s[1] ^= s[2]
            s[0] ^= s[3]
            s[2] ^= t
            s[3] = rotl(s[3], 45)
            out.append(res % N_RUNES)
        return out
    if gen == 3:
        st = seed & MASK32
        if st == 0:
            st = 0xACE13301
        for _ in range(length):
            val = 0
            for _ in range(5):
                bit = st & 1
                fb = (
                    (st >> 0) ^ (st >> 2) ^ (st >> 7) ^ (st >> 13)
                    ^ ((st >> 3) & (st >> 11)) ^ ((st >> 5) & (st >> 17))
                    ^ ((st >> 9) & (st >> 19) & (st >> 23))
                ) & 1
                st = ((st >> 1) | (fb << 31)) & MASK32
                val = (val << 1) | bit
            out.append(val % N_RUNES)
        return out
    raise ValueError(f"Unknown nonlinear C++ generator id: {gen}")


# =========================================================================
# 6 Suite Runners + Controls
# =========================================================================


def _run_gf2_lfsr_suite(ctx: dict[str, Any], seed_ints: Sequence[int], quick: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]
    q = ctx["q"]
    wordlist = ctx["wordlist"]
    base_plain = [r for w in ctx["plain_words"] for r in w]

    # Positive control: GF(2) d=7 LFSR under keyskip on LP1 plaintext
    pos_plain = base_plain[:300]
    pos_key = gf2_lfsr_stream(7, 0b1000011, 37, 360, mapping="mod29_5bit")
    pos_sim = rc.sim_keyskip(pos_plain, pos_key, seed=3301, mode="sub")

    c_pos = (ctypes.c_int * len(pos_sim["cipher"]))(*pos_sim["cipher"])
    q_arr = (ctypes.c_double * N_RUNES)(*q)
    ex_arr = (ctypes.c_uint32 * len(seed_ints))(*seed_ints)
    cands = (_SweepCandidate * 16)()
    tr_pos = ctypes.c_longlong(0)
    best_pos = ctypes.c_double(0.0)
    n_pos = int(_LIB.sweep_gf2_lfsr_c(
        c_pos, len(pos_sim["cipher"]), q_arr, 0.03, 7, 7, ex_arr, len(seed_ints),
        THRESHOLD_LOG_LR, cands, 16, ctypes.byref(tr_pos), ctypes.byref(best_pos),
    ))
    pos_recovered = any(
        cands[i].id1 == 7 and cands[i].id2 == 0b1000011 and (cands[i].id3 & 0xFFFFF) == 37
        for i in range(n_pos)
    )

    # Negative control: random keystream under keyskip
    rng = random.Random(404)
    null_key = [rng.randrange(N_RUNES) for _ in range(360)]
    null_sim = rc.sim_keyskip(pos_plain, null_key, seed=405, mode="sub")
    c_null = (ctypes.c_int * len(null_sim["cipher"]))(*null_sim["cipher"])
    tr_null = ctypes.c_longlong(0)
    best_null = ctypes.c_double(0.0)
    n_null = int(_LIB.sweep_gf2_lfsr_c(
        c_null, len(null_sim["cipher"]), q_arr, 0.03, 5, 8, ex_arr, min(len(seed_ints), 8),
        THRESHOLD_LOG_LR, cands, 16, ctypes.byref(tr_null), ctypes.byref(best_null),
    ))

    # Berlekamp-Massey bit-plane audit on LP2 vs planted raw GF(2) LFSR bits
    bm_lp2: dict[str, Any] = {}
    for b in range(5):
        plane = [(r >> b) & 1 for r in lp2[:1024]]
        L256 = _berlekamp_massey_gf2(plane[:256])
        L512 = _berlekamp_massey_gf2(plane[:512])
        L1024 = _berlekamp_massey_gf2(plane[:1024])
        bm_lp2[f"bit_{b}"] = {"L_256": L256, "L_512": L512, "L_1024": L1024}

    raw_lfsr_bits = gf2_lfsr_stream(11, 0b101, 1, 512, mapping="bits")
    bm_pos_ctrl = _berlekamp_massey_gf2(raw_lfsr_bits[:512])

    # Real LP2 sweep d=5..15 (or d=5..12 in quick mode)
    max_deg = 12 if quick else 15
    c_lp2 = (ctypes.c_int * len(lp2))(*lp2)
    tr_lp2 = ctypes.c_longlong(0)
    best_lp2 = ctypes.c_double(0.0)
    n_lp2 = int(_LIB.sweep_gf2_lfsr_c(
        c_lp2, len(lp2), q_arr, 0.03, 5, max_deg, ex_arr, len(seed_ints),
        THRESHOLD_LOG_LR, cands, 16, ctypes.byref(tr_lp2), ctypes.byref(best_lp2),
    ))

    verified_hits: list[dict[str, Any]] = []
    mapping_names = ("mod29_5bit", "mod29_8bit", "rejection_5bit", "rejection_8bit")
    for i in range(n_lp2):
        deg = cands[i].id1
        taps = cands[i].id2
        mp_idx = (cands[i].id3 >> 20) & 0xF
        st0 = cands[i].id3 & 0xFFFFF
        m_name = _MODES[cands[i].mode]
        ks = gf2_lfsr_stream(deg, taps, st0, len(lp2) + 512, mapping=mapping_names[mp_idx])
        vh = _check_and_verify_hit(f"gf2_d{deg}_t{taps}_s{st0}_{mapping_names[mp_idx]}", lp2, ks, m_name, cands[i].log_lr, ctx)
        if vh is not None:
            verified_hits.append(vh)

    return {
        "trials": int(tr_lp2.value),
        "degrees": [5, max_deg],
        "best_log_lr": float(best_lp2.value),
        "candidates_above_threshold": n_lp2,
        "verified_hits": verified_hits,
        "berlekamp_massey_bitplanes": bm_lp2,
        "berlekamp_massey_pos_control_L512": int(bm_pos_ctrl),
        "controls": {
            "positive_passed": bool(pos_recovered and best_pos.value >= THRESHOLD_LOG_LR),
            "positive_best_ll": float(best_pos.value),
            "negative_passed": bool(n_null == 0 and best_null.value < THRESHOLD_LOG_LR),
            "negative_best_ll": float(best_null.value),
            "bm_positive_passed": bool(bm_pos_ctrl <= 15),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _run_nonlinear_suite(
    ctx: dict[str, Any],
    seed_strs: Sequence[str],
    seed_ints: Sequence[int],
    quick: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]
    q = ctx["q"]
    base_plain = [r for w in ctx["plain_words"] for r in w]
    pos_plain = base_plain[:300]
    klen_pos = 360
    klen_lp2 = len(lp2) + 512

    # 1. Positive controls across NLFSR/xorshift/BBS/RC4/ChaCha20/SHA256/HMAC/PBKDF2
    pos_cases = [
        ("bbs", bbs_stream(3301 * 761, 17, klen_pos, mapping="mod29")),
        ("rc4", _bytes_to_runes(_rc4_keystream(b"DIVINITY", klen_pos, drop=256), klen_pos)),
        ("chacha20", _bytes_to_runes(_chacha20_keystream(hashlib.sha256(b"3301").digest(), b"LP2".ljust(16, b"\x00"), klen_pos), klen_pos)),
        ("sha256_ctr", _hash_ctr_runes(b"FIRFUMFERENFE", "sha256", klen_pos)),
        ("hmac_sha256", _hash_ctr_runes(b"CIRCUMFERENCE", "hmac_sha256", klen_pos)),
        ("pbkdf2", _pbkdf2_runes(b"INSTAR", b"3301", 1000, klen_pos)),
    ]
    pos_results: dict[str, float] = {}
    for name, ks in pos_cases:
        sim = rc.sim_keyskip(pos_plain, ks, seed=3301, mode="sub")
        lls, _, _ = _score_batch_cpp(sim["cipher"], [ks], q, eps=0.03)
        pos_results[name] = lls[0]

    # Negative control: 40 random keys on pos_plain
    rng = random.Random(505)
    null_ks = [[rng.randrange(N_RUNES) for _ in range(klen_pos)] for _ in range(40)]
    null_sim = rc.sim_keyskip(pos_plain, null_ks[0], seed=506, mode="sub")
    null_lls, _, _ = _score_batch_cpp(null_sim["cipher"], null_ks[1:], q, eps=0.03)
    max_null_ll = max(null_lls)

    # 2. C++/OpenMP sweep of xorshift32, xorshift64, xoshiro256**, nlfsr32
    n_seq = 5000 if quick else 30000
    all_u64 = list(range(1, n_seq + 1)) + [int(x) for x in seed_ints]
    # Deduplicate preserving order
    seen_u64: set[int] = set()
    u64_seeds: list[int] = []
    for x in all_u64:
        if x not in seen_u64:
            seen_u64.add(x)
            u64_seeds.append(x)

    # Positive control for C++ sweep_nonlinear_c (xorshift32 seed=3301)
    xs_cpp_key = _gen_nonlinear_cpp_stream(0, 3301, klen_pos)
    xs_sim = rc.sim_keyskip(pos_plain, xs_cpp_key, seed=77, mode="sub")
    c_xs = (ctypes.c_int * len(xs_sim["cipher"]))(*xs_sim["cipher"])
    q_arr = (ctypes.c_double * N_RUNES)(*q)
    sd_arr_pos = (ctypes.c_uint64 * 10)(*range(3295, 3305))
    cands = (_SweepCandidate * 16)()
    tr_xs = ctypes.c_longlong(0)
    best_xs = ctypes.c_double(0.0)
    n_xs = int(_LIB.sweep_nonlinear_c(
        c_xs, len(xs_sim["cipher"]), q_arr, 0.03, sd_arr_pos, 10,
        THRESHOLD_LOG_LR, cands, 16, ctypes.byref(tr_xs), ctypes.byref(best_xs),
    ))
    pos_results["xorshift32_cpp"] = float(best_xs.value)

    c_lp2 = (ctypes.c_int * len(lp2))(*lp2)
    sd_arr = (ctypes.c_uint64 * len(u64_seeds))(*u64_seeds)
    tr_nl = ctypes.c_longlong(0)
    best_nl = ctypes.c_double(0.0)
    n_nl = int(_LIB.sweep_nonlinear_c(
        c_lp2, len(lp2), q_arr, 0.03, sd_arr, len(u64_seeds),
        THRESHOLD_LOG_LR, cands, 16, ctypes.byref(tr_nl), ctypes.byref(best_nl),
    ))
    nl_cpp_names = ("xorshift32", "xorshift64", "xoshiro256ss", "nlfsr32")
    verified_hits: list[dict[str, Any]] = []
    for i in range(n_nl):
        gen_id = int(cands[i].id1)
        si = int(cands[i].id2)
        sd_val = u64_seeds[si] if 0 <= si < len(u64_seeds) else (int(cands[i].id3) & MASK32)
        ks_nl = _gen_nonlinear_cpp_stream(gen_id, sd_val, klen_lp2)
        vh = _check_and_verify_hit(
            f"{nl_cpp_names[gen_id]}_seed_{sd_val}",
            lp2, ks_nl, _MODES[cands[i].mode], float(cands[i].log_lr), ctx,
        )
        if vh is not None:
            verified_hits.append(vh)

    # 3. Python-generated crypto/BBS keystreams scored in C++/OpenMP batch
    batch_labels: list[str] = []
    batch_ks: list[list[int]] = []

    # Blum primes p === 3 (mod 4)
    blum_primes = [7, 11, 19, 23, 31, 43, 47, 59, 67, 71, 79, 83, 103, 107, 127, 131, 167, 199, 251, 311, 499]
    bbs_seeds = [3, 5, 13, 17, 29, 37, 53, 73, 101, 137, 1033, 3301]
    max_bp = 8 if quick else len(blum_primes)
    for i in range(max_bp):
        for j in range(i + 1, max_bp):
            mod_n = blum_primes[i] * blum_primes[j]
            for bseed in bbs_seeds[: (4 if quick else 8)]:
                if math.gcd(bseed, mod_n) == 1 and (bseed % mod_n) > 1:
                    batch_labels.append(f"bbs_{mod_n}_{bseed}")
                    batch_ks.append(bbs_stream(mod_n, bseed, klen_lp2, mapping="mod29"))

    # Extended string seeds for RC4, ChaCha20, SHA-256, SHA-512, HMAC-SHA256, PBKDF2
    max_str_seeds = seed_strs[: (60 if quick else min(len(seed_strs), 200))]
    for s in max_str_seeds:
        sb = s.encode("utf-8")
        sha256_k = hashlib.sha256(sb).digest()
        batch_labels.append(f"rc4_d0_{s[:24]}")
        batch_ks.append(_bytes_to_runes(_rc4_keystream(sb, klen_lp2, drop=0), klen_lp2))
        batch_labels.append(f"rc4_d256_{s[:24]}")
        batch_ks.append(_bytes_to_runes(_rc4_keystream(sb, klen_lp2, drop=256), klen_lp2))
        batch_labels.append(f"chacha20_{s[:24]}")
        batch_ks.append(_bytes_to_runes(_chacha20_keystream(sha256_k, b"\x00" * 16, klen_lp2), klen_lp2))
        batch_labels.append(f"sha256_ctr_{s[:24]}")
        batch_ks.append(_hash_ctr_runes(sb, "sha256", klen_lp2, rejection=False))
        batch_labels.append(f"sha512_ctr_{s[:24]}")
        batch_ks.append(_hash_ctr_runes(sb, "sha512", klen_lp2, rejection=False))
        batch_labels.append(f"hmac_sha256_{s[:24]}")
        batch_ks.append(_hash_ctr_runes(sb, "hmac_sha256", klen_lp2, rejection=False))

    for s in max_str_seeds[: (20 if quick else 50)]:
        sb = s.encode("utf-8")
        for salt in (b"", b"3301", b"cicada"):
            batch_labels.append(f"pbkdf2_{s[:20]}_{salt.decode()}")
            batch_ks.append(_pbkdf2_runes(sb, salt, 1000, klen_lp2))

    # Score in chunks of 256 to keep memory small
    best_batch_ll = -1e9
    best_batch_label = ""
    batch_trials = 0
    for start in range(0, len(batch_ks), 256):
        chunk_ks = batch_ks[start : start + 256]
        chunk_lbls = batch_labels[start : start + 256]
        lls, modes, _ = _score_batch_cpp(lp2, chunk_ks, q, eps=0.03)
        batch_trials += len(chunk_ks) * 3
        for lbl, ks, ll, m_idx in zip(chunk_lbls, chunk_ks, lls, modes):
            if ll > best_batch_ll:
                best_batch_ll = ll
                best_batch_label = lbl
            if ll >= THRESHOLD_LOG_LR:
                vh = _check_and_verify_hit(lbl, lp2, ks, _MODES[m_idx], ll, ctx)
                if vh is not None:
                    verified_hits.append(vh)

    pos_all_ok = all(v >= THRESHOLD_LOG_LR for v in pos_results.values())
    return {
        "trials": int(tr_nl.value) + batch_trials,
        "cpp_best_log_lr": float(best_nl.value),
        "crypto_batch_streams": len(batch_ks),
        "crypto_best_log_lr": float(best_batch_ll),
        "crypto_best_label": best_batch_label,
        "best_log_lr": float(max(best_nl.value, best_batch_ll)),
        "verified_hits": verified_hits,
        "controls": {
            "positive_passed": bool(pos_all_ok and n_xs >= 1),
            "positive_scores": {k: round(v, 3) for k, v in pos_results.items()},
            "negative_passed": bool(max_null_ll < THRESHOLD_LOG_LR),
            "negative_max_ll": float(max_null_ll),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _run_glibc_c24_suite(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]
    q = ctx["q"]
    base_plain = [r for w in ctx["plain_words"] for r in w]
    plain = (base_plain * 6)[:13500]

    # Calibrate null distribution on 200 independent keyskip nulls (separate from calibration cache)
    n_null = 200
    n_pos = 40 if quick else 50
    rng = random.Random(9001)

    null_zs: list[float] = []
    for i in range(n_null):
        k_null = [rng.randrange(N_RUNES) for _ in range(14000)]
        sim_n = rc.sim_keyskip(plain, k_null, seed=10000 + i, mode="sub")
        res_n = glibc_lag_distinguisher(sim_n["cipher"][:12956], sign="sub")
        null_zs.append(res_n["z"])

    null_zs_sorted = sorted(null_zs)
    thresh_5pct = null_zs_sorted[int(0.95 * n_null)]
    # Enforce standard normal 5% threshold >= 1.64485 if empirical happened to be lower, or report both
    eval_thresh = max(1.64485, thresh_5pct)
    null_fpr = sum(1 for z in null_zs if z >= eval_thresh) / n_null

    pos_zs: list[float] = []
    for i in range(n_pos):
        prng = random.Random(20000 + i)
        sw = [prng.randrange(1 << 31) for _ in range(31)]
        k_raw = glibc_random_stream(state_words=sw, n=14000)
        k_pos = [x % N_RUNES for x in k_raw]
        sim_p = rc.sim_keyskip(plain, k_pos, seed=30000 + i, mode="sub")
        res_p = glibc_lag_distinguisher(sim_p["cipher"][:12956], sign="sub")
        pos_zs.append(res_p["z"])

    power_5pct = sum(1 for z in pos_zs if z >= eval_thresh) / n_pos
    pos_sorted = sorted(pos_zs)

    # Evaluate on real LP2 across sub, beaufort, add
    lp2_scores = {m: glibc_lag_distinguisher(lp2, sign=m) for m in _MODES}
    best_lp2_z = max(v["z"] for v in lp2_scores.values())

    return {
        "trials": n_null + n_pos + len(_MODES),
        "n_positives": n_pos,
        "n_nulls": n_null,
        "threshold_5pct_z": float(eval_thresh),
        "null_fpr_at_5pct": float(null_fpr),
        "power_at_5pct_fpr": float(power_5pct),
        "pos_z_min": float(pos_sorted[0]),
        "pos_z_median": float(pos_sorted[len(pos_sorted) // 2]),
        "pos_z_max": float(pos_sorted[-1]),
        "lp2_scores": lp2_scores,
        "best_lp2_z": float(best_lp2_z),
        "controls": {
            "positive_passed": bool(power_5pct >= 0.70),
            "negative_passed": bool(null_fpr <= 0.06),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _run_java_lll_suite(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]

    test_states = [
        0x123456789ABC,
        0xABCDEF012345,
        0x000100000001,
        0xFEEDFACE1234,
        0x9876543210FE,
    ]
    recovered_count = 0
    state_details: list[dict[str, Any]] = []
    for st in test_states:
        outs = java_random_next_int29(raw_state48=st, n=20)
        rec = recover_java_random_state_lll(outs)
        ok = bool(rec["found"] and rec["state48"] == st)
        if ok:
            recovered_count += 1
        state_details.append({"target": hex(st), "gt_2p32": st > (1 << 32), "recovered": ok, "elapsed_ms": round(rec["elapsed_ms"], 2)})

    # Negative control: random sequences
    rng = random.Random(606)
    null_fp = 0
    for _ in range(20):
        rnd = [rng.randrange(N_RUNES) for _ in range(20)]
        if recover_java_random_state_lll(rnd)["found"]:
            null_fp += 1

    # LP2 raw and modal-plaintext-subtracted sliding windows
    modal_p = max(range(N_RUNES), key=lambda r: ctx["q"][r])
    step = 800 if quick else 300
    windows_checked = 0
    lp2_hits: list[dict[str, Any]] = []
    verified_hits: list[dict[str, Any]] = []
    for pos in range(0, len(lp2) - 24, step):
        win = lp2[pos : pos + 20]
        r_raw = recover_java_random_state_lll(win)
        windows_checked += 1
        if r_raw["found"]:
            hit_info = {"pos": pos, "kind": "raw", "state48": r_raw["state48"]}
            lp2_hits.append(hit_info)
            ks_raw = java_random_next_int29(raw_state48=r_raw["state48"], n=len(lp2) - pos + 64)
            lls, modes, _ = _score_batch_cpp(lp2[pos:], [ks_raw], ctx["q"], eps=0.03)
            vh = _check_and_verify_hit(f"java_lll_raw_pos{pos}_s{r_raw['state48']}", lp2[pos:], ks_raw, _MODES[modes[0]], lls[0], ctx)
            if vh is not None:
                verified_hits.append(vh)
        win_sub = [(c - modal_p) % N_RUNES for c in win]
        r_sub = recover_java_random_state_lll(win_sub)
        windows_checked += 1
        if r_sub["found"]:
            hit_info = {"pos": pos, "kind": "modal_sub", "state48": r_sub["state48"]}
            lp2_hits.append(hit_info)
            ks_sub = java_random_next_int29(raw_state48=r_sub["state48"], n=len(lp2) - pos + 64)
            lls, modes, _ = _score_batch_cpp(lp2[pos:], [ks_sub], ctx["q"], eps=0.03)
            vh = _check_and_verify_hit(f"java_lll_modal_pos{pos}_s{r_sub['state48']}", lp2[pos:], ks_sub, _MODES[modes[0]], lls[0], ctx)
            if vh is not None:
                verified_hits.append(vh)

    return {
        "trials": len(test_states) + 20 + windows_checked,
        "positive_recovered": recovered_count,
        "positive_total": len(test_states),
        "null_false_positives": null_fp,
        "windows_checked": windows_checked,
        "lp2_hits": lp2_hits,
        "verified_hits": verified_hits,
        "state_details": state_details,
        "controls": {
            "positive_passed": bool(recovered_count == len(test_states)),
            "negative_passed": bool(null_fp == 0),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _gen_c12_python_stream(family: int, seed: int, variant: int, length: int) -> list[int]:
    if family in (0, 1):
        return php_mt_rand_stream(seed, length, legacy_bug=(family == 0), mode=("mod29", "range29", "plus1")[variant])
    if family == 2:
        rng = random.Random(seed)
        if variant == 0:
            return [int(rng.random() * N_RUNES) for _ in range(length)]
        out: list[int] = []
        while len(out) < length:
            v = rng.getrandbits(5)
            if v < N_RUNES:
                out.append(v)
        return out
    if family == 3:
        mt = [0] * 624
        mt[0] = int(seed) & MASK32
        for i in range(1, 624):
            mt[i] = (1812433253 * (mt[i - 1] ^ (mt[i - 1] >> 30)) + i) & MASK32
        idx = 624
        scaling = MASK32 // N_RUNES
        past = N_RUNES * scaling
        res: list[int] = []
        while len(res) < length:
            if idx >= 624:
                for i in range(624):
                    i1 = (i + 1) % 624
                    y = (mt[i] & 0x80000000) | (mt[i1] & 0x7FFFFFFF)
                    mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if (mt[i1] & 1) else 0)
                idx = 0
            w = mt[idx]
            idx += 1
            w ^= w >> 11
            w ^= (w << 7) & 0x9D2C5680
            w ^= (w << 15) & 0xEFC60000
            w ^= w >> 18
            w &= MASK32
            if variant == 1:
                res.append(w % N_RUNES)
            elif w < past:
                res.append(w // scaling)
        return res
    if family == 4:
        if variant == 0:
            return java_random_next_int29(seed=seed, n=length)
        st = (int(seed) ^ JAVA_A) & MASK48
        out = []
        for _ in range(length):
            st = (st * JAVA_A + JAVA_C) & MASK48
            out.append((st >> 17) % N_RUNES)
        return out
    if family == 5:
        z = seed % 2147483647
        if z <= 0:
            z = 1
        res = []
        for _ in range(length):
            z = (16807 * z) % 2147483647
            res.append((29 * z) // 2147483647 if variant == 0 else z % N_RUNES)
        return res
    if family == 6:
        return [x % N_RUNES for x in glibc_random_stream(seed=seed, n=length)]
    raise ValueError(family)


def _run_c12_suite(ctx: dict[str, Any], seed_ints: Sequence[int], quick: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]
    q = ctx["q"]
    q_arr = (ctypes.c_double * N_RUNES)(*q)
    base_plain = [r for w in ctx["plain_words"] for r in w]
    pos_plain = base_plain[:300]

    # Positive controls across PHP mt_rand (0), Python 2.7 MT (2), C++ std::mt19937 (3), Java Random (4), TeX pgf (5), glibc (6)
    pos_specs = [
        ("php_mt_rand_legacy", 0, 0, 12345),
        ("python27_mt19937", 2, 0, 3301),
        ("cpp_std_mt19937", 3, 0, 4242),
        ("java_random", 4, 0, 1388534400),
        ("tex_pgf", 5, 0, 761),
        ("glibc_random", 6, 0, 2014),
    ]
    pos_controls: dict[str, dict[str, Any]] = {}
    cands = (_SweepCandidate * 16)()
    tr_tmp = ctypes.c_longlong(0)
    best_tmp = ctypes.c_double(0.0)
    empty_seeds = (ctypes.c_uint32 * 1)(0)

    for cname, fam, var, sd in pos_specs:
        ks = _gen_c12_python_stream(fam, sd, var, 360)
        sim = rc.sim_keyskip(pos_plain, ks, seed=101 + fam, mode="sub")
        c_pos = (ctypes.c_int * len(sim["cipher"]))(*sim["cipher"])
        n_hit = int(_LIB.sweep_c12_prng_c(
            c_pos, len(sim["cipher"]), q_arr, 0.03, fam, var,
            empty_seeds, 0, sd - 25, 51, THRESHOLD_LOG_LR,
            cands, 16, ctypes.byref(tr_tmp), ctypes.byref(best_tmp),
        ))
        found = any(cands[i].id3 == sd for i in range(n_hit))
        pos_controls[cname] = {"found": found, "best_ll": round(float(best_tmp.value), 3)}

    # Also test C++ std::mt19937 positive control (family 3) using C++ seed=4242
    # Sweep range around 4242 on random null to verify negative control
    rng = random.Random(707)
    null_c = [rng.randrange(N_RUNES) for _ in range(300)]
    c_null = (ctypes.c_int * len(null_c))(*null_c)
    n_null_hit = int(_LIB.sweep_c12_prng_c(
        c_null, len(null_c), q_arr, 0.03, 0, 0,
        empty_seeds, 0, 0, 500, THRESHOLD_LOG_LR,
        cands, 16, ctypes.byref(tr_tmp), ctypes.byref(best_tmp),
    ))
    neg_passed = bool(n_null_hit == 0 and best_tmp.value < THRESHOLD_LOG_LR)

    # Real LP2 sweep:
    # Timestamps: 2013-12-01 00:00:00 UTC (1385856000) .. 2014-05-01 23:59:59 UTC (1398988799) -> 13,132,800 sec
    ts_start = 1385856000
    ts_count_full = 13132800
    range_low_count = 100000 if quick else 500001
    ts_count = 120000 if quick else ts_count_full

    c_lp2 = (ctypes.c_int * len(lp2))(*lp2)
    ex_arr = (ctypes.c_uint32 * len(seed_ints))(*seed_ints)

    family_configs = [
        ("php_mt_rand_legacy_mod29", 0, 0, True),
        ("php_mt_rand_legacy_range29", 0, 1, False),
        ("php_mt_rand_legacy_plus1", 0, 2, False),
        ("php_mt_rand_modern_mod29", 1, 0, False),
        ("python27_mt19937_res53", 2, 0, True),
        ("python27_mt19937_bits5", 2, 1, False),
        ("cpp_std_mt19937_uniform", 3, 0, True),
        ("cpp_std_mt19937_mod29", 3, 1, False),
        ("java_random_nextInt29", 4, 0, True),
        ("java_random_shift17_mod29", 4, 1, False),
        ("tex_pgf_range29", 5, 0, True),
        ("tex_pgf_mod29", 5, 1, False),
        ("glibc_random_mod29", 6, 0, True),
    ]

    total_trials = 0
    total_s1_passed = 0
    total_s2_passed = 0
    overall_best_s1 = -1e9
    overall_best_s2 = -1e9
    overall_best_s3 = -1e9
    best_ll = -1e9
    best_family = ""
    family_summary: dict[str, Any] = {}
    verified_hits: list[dict[str, Any]] = []

    for fname, fam, var, sweep_ts in family_configs:
        # 1) [0 .. 500000] + extended seeds
        tr1 = ctypes.c_longlong(0)
        b1 = ctypes.c_double(-1e9)
        d1 = _C12CascadeDiag()
        nh1 = int(_LIB.sweep_c12_prng_diag_c(
            c_lp2, len(lp2), q_arr, 0.03, fam, var,
            ex_arr, len(seed_ints), 0, range_low_count, THRESHOLD_LOG_LR,
            cands, 16, ctypes.byref(tr1), ctypes.byref(b1), ctypes.byref(d1),
        ))
        trials_f = int(tr1.value)
        best_f = float(b1.value)
        s1_f = int(d1.stage1_passed)
        s2_f = int(d1.stage2_passed)
        bs1_f = float(d1.best_stage1_ll)
        bs2_f = float(d1.best_stage2_ll)
        bs3_f = float(d1.best_stage3_ll)
        for i in range(nh1):
            sd = cands[i].id3 & MASK32
            ks = _gen_c12_python_stream(fam, sd, var, len(lp2) + 512)
            vh = _check_and_verify_hit(f"{fname}_seed_{sd}", lp2, ks, _MODES[cands[i].mode], cands[i].log_lr, ctx)
            if vh is not None:
                verified_hits.append(vh)

        # 2) 2013-12-01 .. 2014-05-01 timestamps for primary variant of each family
        if sweep_ts:
            cur_ts_count = ts_count
            tr2 = ctypes.c_longlong(0)
            b2 = ctypes.c_double(-1e9)
            d2 = _C12CascadeDiag()
            nh2 = int(_LIB.sweep_c12_prng_diag_c(
                c_lp2, len(lp2), q_arr, 0.03, fam, var,
                empty_seeds, 0, ts_start, cur_ts_count, THRESHOLD_LOG_LR,
                cands, 16, ctypes.byref(tr2), ctypes.byref(b2), ctypes.byref(d2),
            ))
            trials_f += int(tr2.value)
            s1_f += int(d2.stage1_passed)
            s2_f += int(d2.stage2_passed)
            bs1_f = max(bs1_f, float(d2.best_stage1_ll))
            bs2_f = max(bs2_f, float(d2.best_stage2_ll))
            bs3_f = max(bs3_f, float(d2.best_stage3_ll))
            if s2_f > 0:
                best_f = bs3_f
            elif s1_f > 0:
                best_f = bs2_f
            else:
                best_f = bs1_f
            for i in range(nh2):
                sd = cands[i].id3 & MASK32
                ks = _gen_c12_python_stream(fam, sd, var, len(lp2) + 512)
                vh = _check_and_verify_hit(f"{fname}_ts_{sd}", lp2, ks, _MODES[cands[i].mode], cands[i].log_lr, ctx)
                if vh is not None:
                    verified_hits.append(vh)

        total_trials += trials_f
        total_s1_passed += s1_f
        total_s2_passed += s2_f
        overall_best_s1 = max(overall_best_s1, bs1_f)
        overall_best_s2 = max(overall_best_s2, bs2_f)
        overall_best_s3 = max(overall_best_s3, bs3_f)
        if best_f > best_ll:
            best_ll = best_f
            best_family = fname
        family_summary[fname] = {
            "trials": trials_f,
            "best_log_lr": round(best_f, 3),
            "stage1_passed": s1_f,
            "stage2_passed": s2_f,
            "best_stage1_ll": round(bs1_f, 3),
            "best_stage2_ll": round(bs2_f, 3) if s1_f > 0 else None,
            "best_stage3_ll": round(bs3_f, 3) if s2_f > 0 else None,
        }

    return {
        "trials": total_trials,
        "best_log_lr": float(best_ll),
        "best_family": best_family,
        "cascade_diag": {
            "stage1_len": 48,
            "stage1_threshold": 2.0,
            "stage1_passed": total_s1_passed,
            "best_stage1_ll": round(float(overall_best_s1), 3),
            "stage2_len": 256,
            "stage2_threshold": 10.0,
            "stage2_passed": total_s2_passed,
            "best_stage2_ll": round(float(overall_best_s2), 3) if total_s1_passed > 0 else None,
            "best_stage3_ll": round(float(overall_best_s3), 3) if total_s2_passed > 0 else None,
        },
        "families": family_summary,
        "verified_hits": verified_hits,
        "controls": {
            "positive_passed": all(v["found"] for v in pos_controls.values()),
            "positive_details": pos_controls,
            "negative_passed": neg_passed,
            "negative_best_ll": float(best_tmp.value),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _mt_untemper(y: int) -> int:
    y ^= y >> 18
    y ^= (y << 15) & 0xEFC60000
    # Invert y ^= (y << 7) & 0x9D2C5680 in 7-bit steps
    t = y
    for _ in range(4):
        t = y ^ ((t << 7) & 0x9D2C5680)
    y = t
    # Invert y ^= (y >> 11) in 11-bit steps
    t = y
    t = y ^ (t >> 11)
    y = y ^ (t >> 11)
    return y & MASK32


def _mt_gf2_audit_words(words: Sequence[int]) -> dict[str, Any]:
    """Check MT19937 state-twist consistency on raw 32-bit words (or 5-bit MSB/LSB bit-planes)."""
    n = len(words)
    if n <= 624:
        return {"checked": 0, "exact_matches": 0, "match_fraction": 0.0}
    states = [_mt_untemper(w) for w in words]
    matches = 0
    checked = n - 624
    for i in range(checked):
        y = (states[i] & 0x80000000) | (states[i + 1] & 0x7FFFFFFF)
        pred = states[i + 397] ^ (y >> 1) ^ (0x9908B0DF if (states[i + 1] & 1) else 0)
        if pred == states[i + 624]:
            matches += 1
    return {"checked": checked, "exact_matches": matches, "match_fraction": matches / checked}


def _run_mt19937_lag_audit(ctx: dict[str, Any], quick: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    lp2 = ctx["lp2_all_runes"]
    max_lag = 1000

    # Positive control 1: exact MT19937 word twist audit
    rng = random.Random(3301)
    pos_words = [rng.getrandbits(32) for _ in range(800)]
    pos_word_res = _mt_gf2_audit_words(pos_words)

    # Positive control 2: MT19937 keystream reused after 624 steps (period/lag=624 contingency chi2)
    pos_stream_reuse = ([r % N_RUNES for r in pos_words[:624]] * 4)[:2496]
    c_reuse = (ctypes.c_int * len(pos_stream_reuse))(*pos_stream_reuse)
    chi_buf = (ctypes.c_double * (max_lag + 1))()
    max_z = ctypes.c_double(0.0)
    best_lag = ctypes.c_int(0)
    z227 = ctypes.c_double(0.0)
    z397 = ctypes.c_double(0.0)
    z624 = ctypes.c_double(0.0)
    _LIB.mt19937_lag_audit_c(
        c_reuse, len(pos_stream_reuse), max_lag, chi_buf,
        ctypes.byref(max_z), ctypes.byref(best_lag),
        ctypes.byref(z227), ctypes.byref(z397), ctypes.byref(z624),
    )
    pos_lag624_z = float(z624.value)

    # Negative control: uniform random stream of length 12,956
    null_stream = [rng.randrange(N_RUNES) for _ in range(len(lp2))]
    c_null = (ctypes.c_int * len(null_stream))(*null_stream)
    _LIB.mt19937_lag_audit_c(
        c_null, len(null_stream), max_lag, chi_buf,
        ctypes.byref(max_z), ctypes.byref(best_lag),
        ctypes.byref(z227), ctypes.byref(z397), ctypes.byref(z624),
    )
    null_max_z = float(max_z.value)

    # Real LP2 lag-1..1000 contingency chi2 audit (focusing on 227, 397, 624 & drift offsets)
    c_lp2 = (ctypes.c_int * len(lp2))(*lp2)
    _LIB.mt19937_lag_audit_c(
        c_lp2, len(lp2), max_lag, chi_buf,
        ctypes.byref(max_z), ctypes.byref(best_lag),
        ctypes.byref(z227), ctypes.byref(z397), ctypes.byref(z624),
    )
    lp2_max_z = float(max_z.value)
    lp2_best_lag = int(best_lag.value)
    lp2_227 = float(z227.value)
    lp2_397 = float(z397.value)
    lp2_624 = float(z624.value)

    # Drift-window audit around 227, 397, 624 (+-15)
    drift_windows = {}
    for center in (227, 397, 624):
        drift_windows[str(center)] = {
            str(lag): round(float(chi_buf[lag]), 3)
            for lag in range(center - 15, center + 16)
        }

    # Bit-plane parity audit at lag (397, 624): b[i] ^ b[i+397] ^ b[i+624]
    bitplane_parity: dict[str, Any] = {}
    for b in range(5):
        plane = [(r >> b) & 1 for r in lp2]
        n_chk = len(plane) - 624
        ones = sum(plane[i] ^ plane[i + 397] ^ plane[i + 624] for i in range(n_chk))
        z_par = (ones - 0.5 * n_chk) / (0.5 * math.sqrt(n_chk))
        bitplane_parity[f"bit_{b}"] = {"ones": ones, "total": n_chk, "z": round(z_par, 3)}

    return {
        "trials": max_lag + 5 + len(lp2),
        "lp2_max_z": lp2_max_z,
        "lp2_best_lag": lp2_best_lag,
        "lp2_lag227_z": lp2_227,
        "lp2_lag397_z": lp2_397,
        "lp2_lag624_z": lp2_624,
        "drift_windows": drift_windows,
        "bitplane_parity": bitplane_parity,
        "controls": {
            "positive_passed": bool(pos_word_res["match_fraction"] == 1.0 and pos_lag624_z >= 50.0),
            "positive_untemper_match_fraction": pos_word_res["match_fraction"],
            "positive_lag624_z": pos_lag624_z,
            "negative_passed": bool(null_max_z < 6.0),
            "negative_max_z": null_max_z,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage BC (Direction 3): GF(2) LFSRs, nonlinear PRNGs, C12 sweeps, and C24 state recovery."""
    t_start = time.perf_counter()
    ctx = common.load_lp_context()

    seed_strs = rc.build_extended_seed_corpus(ctx)
    seed_ints_set: set[int] = {
        0, 1, 2, 3, 5, 7, 10, 11, 13, 17, 19, 23, 29, 36, 37, 50, 73, 103, 137,
        761, 1033, 1729, 2013, 2014, 3299, 3301, 4516, 5051, 107103, 336351,
    }
    for s in seed_strs:
        if s.isdigit():
            seed_ints_set.add(int(s) & MASK32)
        seed_ints_set.add(int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "big"))
        seed_ints_set.add(int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:4], "little"))
    seed_ints = sorted(seed_ints_set)

    gf2_res = _run_gf2_lfsr_suite(ctx, seed_ints, quick=quick)
    nl_res = _run_nonlinear_suite(ctx, seed_strs, seed_ints, quick=quick)
    glibc_res = _run_glibc_c24_suite(ctx, quick=quick)
    java_res = _run_java_lll_suite(ctx, quick=quick)
    c12_res = _run_c12_suite(ctx, seed_ints, quick=quick)
    mt_res = _run_mt19937_lag_audit(ctx, quick=quick)

    all_hits = (
        gf2_res["verified_hits"]
        + nl_res["verified_hits"]
        + java_res["verified_hits"]
        + c12_res["verified_hits"]
    )
    total_trials = (
        gf2_res["trials"]
        + nl_res["trials"]
        + glibc_res["trials"]
        + java_res["trials"]
        + c12_res["trials"]
        + mt_res["trials"]
    )
    best_score = max(
        gf2_res["best_log_lr"],
        nl_res["best_log_lr"],
        c12_res["best_log_lr"],
        glibc_res["best_lp2_z"],
        mt_res["lp2_max_z"],
    )

    pos_ok = all(
        d["controls"]["positive_passed"]
        for d in (gf2_res, nl_res, glibc_res, java_res, c12_res, mt_res)
    )
    neg_ok = all(
        d["controls"]["negative_passed"]
        for d in (gf2_res, nl_res, glibc_res, java_res, c12_res, mt_res)
    )

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if all_hits else "COMPLETED",
        "controls": {
            "valid": bool(pos_ok and neg_ok),
            "positive_passed": bool(pos_ok),
            "negative_passed": bool(neg_ok),
            "details": {
                "gf2_lfsr": gf2_res["controls"],
                "nonlinear": nl_res["controls"],
                "glibc_c24": glibc_res["controls"],
                "java_lll_c24": java_res["controls"],
                "c12_prng_sweeps": c12_res["controls"],
                "mt19937_lag_audit": mt_res["controls"],
            },
        },
        "trials": int(total_trials),
        "best_score": float(best_score),
        "threshold": float(THRESHOLD_LOG_LR),
        "hits": all_hits,
        "findings": {
            "gf2_lfsr_sweep": {k: v for k, v in gf2_res.items() if k != "verified_hits"},
            "nonlinear_generators": {k: v for k, v in nl_res.items() if k != "verified_hits"},
            "glibc_full_state_c24": glibc_res,
            "java_lll_c24": {k: v for k, v in java_res.items() if k != "verified_hits"},
            "c12_prng_sweeps": {k: v for k, v in c12_res.items() if k != "verified_hits"},
            "mt19937_lag_audit": mt_res,
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }

    common.write_report(STAGE_ID, report)
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Stage BC: Nonlinear & Binary PRNG State Recovery")
    parser.add_argument("--quick", action="store_true", help="Run reduced-range quick sweep")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{STAGE_ID}] status={rep['status']} valid={rep['controls']['valid']} "
        f"trials={rep['trials']} best_score={rep['best_score']:.3f} elapsed={rep['elapsed_sec']}s"
    )
    return 0


__all__ = [
    "STAGE_ID",
    "glibc_random_stream",
    "glibc_lag_distinguisher",
    "java_random_next_int29",
    "recover_java_random_state_lll",
    "php_mt_rand_stream",
    "gf2_lfsr_stream",
    "bbs_stream",
    "run",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())

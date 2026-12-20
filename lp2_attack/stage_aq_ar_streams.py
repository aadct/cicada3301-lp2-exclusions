"""Stage AQ (lag-1 diff & sum across >=40 arithmetic/named streams) and Stage AR (scan-32 square generator)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import count
import math
import time
from typing import Any

import numpy as np

from . import common

STAGE_ID = "stage_aq_ar_streams"
THRESHOLD_LOG_LR = 30.0
EXCLUDE_LOG_LR = -10.0
MODES: tuple[str, ...] = ("sub", "add", "beaufort")
DEFAULT_STARTS = 256
EARLY_EXIT_MIN_RUNES = 320
EARLY_EXIT_SCORE = -40.0

EXPECTED_SCAN32_SQUARE_16: list[int] = [
    3299, 3298, 3296, 3294,
    3288, 3278, 3258, 3222,
    3152, 3038, 2838, 2472,
    1820, 708, 1206, 4516,
]

# 18 Cicada-themed / low-to-medium moduli + 30 verified high-period moduli (M > 1963 and pi(M) > 11781) = 48 moduli.
LOW_AND_CICADA_MODULI: tuple[int, ...] = (
    16, 29, 32, 55, 89, 144, 233, 256, 377, 610, 761, 987,
    1033, 1729, 3301, 4516, 7817, 12956,
)
HIGH_PERIOD_MODULI: tuple[int, ...] = (
    5903, 5923, 5927, 5953, 5987, 6007, 6197, 6250, 6257, 8192,
    9973, 10000, 10007, 12007, 12500, 13001, 15013, 16384, 19997, 20000,
    20011, 23107, 25000, 29989, 30011, 32768, 42913, 50021, 50023, 60013,
)
ALL_AR_MODULI: tuple[int, ...] = LOW_AND_CICADA_MODULI + HIGH_PERIOD_MODULI

_PRIMES_CACHE: np.ndarray | None = None
_WORKER_STATE: dict[str, Any] = {}


def _ensure_primes(min_count: int) -> np.ndarray:
    """Return a cached NumPy array containing at least `min_count` primes (0-indexed: p(1)=2 at [0])."""
    global _PRIMES_CACHE
    if _PRIMES_CACHE is not None and len(_PRIMES_CACHE) >= min_count:
        return _PRIMES_CACHE

    n = max(min_count, 1024)
    if n < 6:
        limit = 15
    else:
        ln_n = math.log(n)
        limit = int(n * (ln_n + math.log(ln_n) + 2.5)) + 64

    while True:
        sieve = np.ones(limit + 1, dtype=bool)
        sieve[:2] = False
        root = math.isqrt(limit)
        for p in range(2, root + 1):
            if sieve[p]:
                sieve[p * p :: p] = False
        primes_arr = np.flatnonzero(sieve)
        if len(primes_arr) >= min_count:
            _PRIMES_CACHE = primes_arr
            return primes_arr
        limit = int(limit * 1.5) + 128


def _fib_indices(length: int, modulus: int | None, dedup_fib: bool) -> list[int]:
    """Generate `length` Fibonacci indices (optionally deduplicating the initial 1 and reducing mod `modulus`)."""
    if length == 0:
        return []
    out: list[int] = []
    if dedup_fib:
        out.append(0)
        if length == 1:
            return out
        a, b = 1, 2
        if modulus is not None:
            a %= modulus
            b %= modulus
        for _ in range(1, length):
            out.append(a)
            nxt = a + b
            if modulus is not None:
                nxt %= modulus
            a, b = b, nxt
    else:
        a, b = 0, 1
        if modulus is not None:
            b %= modulus
        for _ in range(length):
            out.append(a)
            nxt = a + b
            if modulus is not None:
                nxt %= modulus
            a, b = b, nxt
    return out


def lag1_transform(stream: Sequence[int], op: str = "diff") -> list[int]:
    """Compute mod-29 lag-1 difference (c_i - c_{i-1}) or sum (c_i + c_{i-1}) of a rune sequence."""
    if op not in ("diff", "sum"):
        raise ValueError(f"Unknown lag-1 op {op!r}; expected 'diff' or 'sum'")
    if len(stream) < 2:
        return []
    mod = 29
    if op == "diff":
        return [(stream[i] - stream[i - 1]) % mod for i in range(1, len(stream))]
    return [(stream[i] + stream[i - 1]) % mod for i in range(1, len(stream))]


def scan32_square_stream(
    length: int,
    modulus: int | None = None,
    signed: bool = True,
    dedup_fib: bool = True,
) -> list[int]:
    """Generate the scan-32 Fibonacci-prime square sequence 3301 - p((F_n mod M) + 1).

    When `modulus` is None, returns raw unreduced integer values (signed: 3301 - p; unsigned: |3301 - p|).
    When `modulus` is an integer >= 1, computes F_n mod `modulus` and returns values reduced mod 29.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if modulus is not None and modulus <= 0:
        raise ValueError("modulus must be positive")
    if length == 0:
        return []

    fibs = _fib_indices(length, modulus, dedup_fib=dedup_fib)
    max_idx = max(fibs)
    primes_arr = _ensure_primes(max_idx + 1)

    if modulus is None:
        if signed:
            return [3301 - int(primes_arr[idx]) for idx in fibs]
        return [abs(3301 - int(primes_arr[idx])) for idx in fibs]

    if signed:
        return [(3301 - int(primes_arr[idx])) % 29 for idx in fibs]
    return [abs(3301 - int(primes_arr[idx])) % 29 for idx in fibs]


def pisano_period(modulus: int) -> int:
    """Compute the exact Pisano period pi(modulus) via prime-power factorization and Fibonacci matrix exponentiation."""
    if modulus <= 0:
        raise ValueError("modulus must be positive")
    if modulus == 1:
        return 1

    factors: dict[int, int] = {}
    tmp = modulus
    d = 2
    while d * d <= tmp:
        while tmp % d == 0:
            factors[d] = factors.get(d, 0) + 1
            tmp //= d
        d += 1
    if tmp > 1:
        factors[tmp] = factors.get(tmp, 0) + 1

    def mat_mul(a: tuple[int, int, int, int], b: tuple[int, int, int, int], mod: int) -> tuple[int, int, int, int]:
        return (
            (a[0] * b[0] + a[1] * b[2]) % mod,
            (a[0] * b[1] + a[1] * b[3]) % mod,
            (a[2] * b[0] + a[3] * b[2]) % mod,
            (a[2] * b[1] + a[3] * b[3]) % mod,
        )

    def mat_pow(exp: int, mod: int) -> tuple[int, int, int, int]:
        res = (1, 0, 0, 1)
        base = (1, 1, 1, 0)
        while exp > 0:
            if exp & 1:
                res = mat_mul(res, base, mod)
            base = mat_mul(base, base, mod)
            exp >>= 1
        return res

    def divisors(x: int) -> list[int]:
        f: dict[int, int] = {}
        t = x
        dd = 2
        while dd * dd <= t:
            while t % dd == 0:
                f[dd] = f.get(dd, 0) + 1
                t //= dd
            dd += 1
        if t > 1:
            f[t] = f.get(t, 0) + 1
        ds = [1]
        for p, e in f.items():
            cur: list[int] = []
            pow_p = 1
            for _ in range(e + 1):
                cur.extend(v * pow_p for v in ds)
                pow_p *= p
            ds = cur
        return sorted(ds)

    lcm_val = 1
    for p, e in factors.items():
        if p == 2:
            pi_p = 3
        elif p == 5:
            pi_p = 20
        else:
            bound = (p - 1) if (p % 5 in (1, 4)) else 2 * (p + 1)
            pi_p = next(cand for cand in divisors(bound) if mat_pow(cand, p) == (1, 0, 0, 1))
        pi_pe = pi_p * (p ** (e - 1))
        lcm_val = math.lcm(lcm_val, pi_pe)
    return lcm_val


def _tiled(seq: Sequence[int], length: int) -> list[int]:
    if not seq:
        raise ValueError("Cannot tile an empty key sequence")
    n = len(seq)
    if n >= length:
        return list(seq[:length])
    reps = (length // n) + 1
    return (list(seq) * reps)[:length]


def _build_extended_arithmetic(length: int) -> dict[str, list[int]]:
    """Build 12 additional number-theoretic arithmetic sequences (n = 1..length, mod 29) beyond C28."""
    # Smallest prime factor (SPF) sieve for n = 1..length
    spf = list(range(length + 1))
    for i in range(2, math.isqrt(length) + 1):
        if spf[i] == i:
            for j in range(i * i, length + 1, i):
                if spf[j] == j:
                    spf[j] = i

    mobius = [0] * length
    omega_d = [0] * length
    big_omega = [0] * length
    tau_div = [0] * length
    carmichael = [0] * length
    jordan_j2 = [0] * length

    mobius[0] = 1
    tau_div[0] = 1
    carmichael[0] = 1
    jordan_j2[0] = 1

    for n in range(2, length + 1):
        x = n
        mu = 1
        od = 0
        bo = 0
        tau = 1
        lam = 1
        j2 = 1
        while x > 1:
            p = spf[x]
            cnt = 0
            p_pow = 1
            while x % p == 0:
                x //= p
                cnt += 1
                p_pow *= p
            od += 1
            bo += cnt
            tau *= cnt + 1
            if cnt > 1:
                mu = 0
            else:
                mu = -mu
            if p == 2 and cnt >= 3:
                lam_pe = p_pow // 4
            else:
                lam_pe = (p_pow // p) * (p - 1)
            lam = math.lcm(lam, lam_pe)
            j2 *= (p_pow * p_pow - (p_pow // p) * (p_pow // p))
        idx = n - 1
        mobius[idx] = mu % 29
        omega_d[idx] = od % 29
        big_omega[idx] = bo % 29
        tau_div[idx] = tau % 29
        carmichael[idx] = lam % 29
        jordan_j2[idx] = j2 % 29

    fib = [0] * length
    luc = [0] * length
    a, b = 1, 1
    la, lb = 1, 3
    for i in range(length):
        fib[i] = a % 29
        a, b = b, (a + b) % 29
        luc[i] = la % 29
        la, lb = lb, (la + lb) % 29

    # Catalan C_n mod 29 via Lucas's theorem (base 29 factorials + inv)
    fact29 = [1] * 29
    for k in range(2, 29):
        fact29[k] = (fact29[k - 1] * k) % 29
    inv29 = [1] * 29
    for k in range(1, 29):
        inv29[k] = pow(fact29[k], 27, 29)

    def comb_mod29(n_val: int, r_val: int) -> int:
        res = 1
        nn, rr = n_val, r_val
        while nn > 0 or rr > 0:
            ni = nn % 29
            ri = rr % 29
            if ri > ni:
                return 0
            res = (res * fact29[ni] * inv29[ri] * inv29[ni - ri]) % 29
            nn //= 29
            rr //= 29
        return res

    catalan = [((comb_mod29(2 * n, n) - comb_mod29(2 * n, n - 1)) % 29) for n in range(1, length + 1)]

    primes_arr = _ensure_primes(length)
    p_slice = primes_arr[:length]
    tot_chain = (np.cumsum((p_slice - 1) % 29) % 29).tolist()
    p_plus_1 = ((p_slice + 1) % 29).tolist()
    p_sq = ((p_slice % 29) ** 2 % 29).tolist()

    return {
        "ext_mobius": mobius,
        "ext_omega_distinct": omega_d,
        "ext_bigomega": big_omega,
        "ext_tau_divisors": tau_div,
        "ext_carmichael_lambda": carmichael,
        "ext_jordan_j2": jordan_j2,
        "ext_fibonacci": fib,
        "ext_lucas": luc,
        "ext_catalan": catalan,
        "ext_prime_totient_chain": tot_chain,
        "ext_p_plus_1": p_plus_1,
        "ext_prime_squared": p_sq,
    }


def _build_aq_streams(ctx: dict[str, Any], key_length: int) -> dict[str, tuple[list[int], int]]:
    """Build >= 40 Stage AQ streams: Stage I (3), Stage R (25), C27/AG (10), C28/AH (12), Extended (12) = 62 streams.

    Returns `{name: (tiled_mod29_key, natural_start_window)}`.
    """
    from tools import run_stage_ag, run_stage_ah, run_stage_r
    from tools.lpcore import keys as lp_keys

    corpus = ctx["corpus"]
    plain_words = ctx["plain_words"]

    streams: dict[str, tuple[list[int], int]] = {}

    # 1. Stage I (3 streams)
    primes_arr = _ensure_primes(key_length)
    streams["I_primes"] = ((primes_arr[:key_length] % 29).tolist(), DEFAULT_STARTS)
    wsum = [x % 29 for x in lp_keys.word_sum_stream(plain_words)]
    streams["I_word_sums"] = (_tiled(wsum, key_length), min(len(wsum), DEFAULT_STARTS))
    pval = [x % 29 for x in lp_keys.plaintext_value_stream(plain_words)]
    streams["I_plaintext_values"] = (_tiled(pval, key_length), min(len(pval), DEFAULT_STARTS))

    # 2. Stage R (25 sources, mod 29 mapping)
    r_raw = run_stage_r.raw_sources(corpus)
    for name, (values, _alphabet) in r_raw.items():
        mod_vals = [v % 29 for v in values]
        streams[f"R_{name}"] = (_tiled(mod_vals, key_length), min(len(mod_vals), DEFAULT_STARTS))

    # 3. C27 / Stage AG (10 base-29 streams)
    ag_src = run_stage_ag.sources(key_length)
    for name, seq in ag_src.items():
        streams[f"AG_{name}"] = (seq[:key_length], DEFAULT_STARTS)

    # 4. C28 / Stage AH (12 arithmetic sequences mod 29)
    ah_src = run_stage_ah.sources(key_length)
    for name, seq in ah_src.items():
        streams[f"AH_{name}"] = (seq[:key_length], DEFAULT_STARTS)

    # 5. Extended arithmetic functions beyond C28's six (12 streams)
    ext_src = _build_extended_arithmetic(key_length)
    for name, seq in ext_src.items():
        streams[name] = (seq[:key_length], DEFAULT_STARTS)

    return streams


def _vec_log_lr_87(
    cipher: Sequence[int],
    key: Sequence[int],
    q: Sequence[float],
    starts_count: int,
    early_exit_score: float | None = None,
    early_exit_min: int = EARLY_EXIT_MIN_RUNES,
) -> tuple[np.ndarray, int, bool]:
    """Exact forward log_lr across all 3 modes x 29 shifts = 87 hypotheses simultaneously.

    Matches `tools.lpcore.fastdetect.log_lr` to floating-point precision (~1e-12 nats) when `early_exit_score` is None.
    """
    from tools.lpcore import detect

    ratio = np.asarray(detect.emission_ratios(q, detect.EPS), dtype=np.float64)
    shifts = np.arange(29, dtype=np.int64)
    e_sub = ratio[(np.arange(29)[:, None] - shifts[None, :]) % 29].T
    e_add = ratio[(np.arange(29)[:, None] + shifts[None, :]) % 29].T

    key_arr = np.asarray(key, dtype=np.int64)
    klen = len(key_arr)
    s_cnt = min(starts_count, klen) if klen > 0 else 1
    lo, hi = 0, s_cnt
    max_w = s_cnt + 2 * len(cipher) + 4
    buf = np.zeros((87, max_w), dtype=np.float64)
    nxt = np.zeros((87, max_w), dtype=np.float64)
    buf[:, :s_cnt] = 1.0 / s_cnt
    span = s_cnt

    stay, adv, skip, prune = detect.RHO, 1.0 - 2.0 * detect.RHO, detect.RHO, detect.PRUNE
    total = np.zeros(87, dtype=np.float64)

    for i, c in enumerate(cipher):
        if i:
            nspan = span + 2
            b = buf[:, :span]
            n = nxt[:, :nspan]
            n.fill(0.0)
            n[:, :-2] += stay * b
            n[:, 1:-1] += adv * b
            n[:, 2:] += skip * b
            buf, nxt = nxt, buf
            span = nspan
            hi += 2
        valid_hi = min(hi, klen)
        if valid_hi > lo:
            ks = key_arr[lo:valid_hi]
            sl = valid_hi - lo
            buf[:29, :sl] *= e_sub[:, (c - ks) % 29]
            buf[29:58, :sl] *= e_add[:, (c + ks) % 29]
            buf[58:, :sl] *= e_add[:, (ks - c) % 29]
        b = buf[:, :span]
        norms = b.sum(axis=1)
        total += np.log(norms)
        b /= norms[:, None]
        row_max = b.max(axis=1, keepdims=True)
        keep = b >= row_max * prune
        b *= keep
        nz = np.flatnonzero(np.any(keep, axis=0))
        if len(nz) < span:
            l_idx, r_idx = int(nz[0]), int(nz[-1]) + 1
            new_span = r_idx - l_idx
            b[:, :new_span] = b[:, l_idx:r_idx]
            span = new_span
            lo += l_idx
            hi = lo + span
        if early_exit_score is not None and (i + 1) >= early_exit_min and ((i + 1) & 31) == 0:
            if float(total.max()) <= early_exit_score:
                return total, i + 1, True
    return total, len(cipher), False


def _viterbi_decode_runes(
    cipher: Sequence[int],
    long_key: Sequence[int],
    q: Sequence[float],
    start: int,
    mode: str = "sub",
    shift: int = 0,
) -> list[int]:
    """Decode cipher runes from `start` along `long_key` + `shift` using anti-doublet Viterbi alignment."""
    from tools.lpcore import detect

    log_r = [math.log(x) for x in detect.emission_ratios(q, detect.EPS)]
    t_probs = (math.log(detect.RHO), math.log(1.0 - 2.0 * detect.RHO), math.log(detect.RHO))
    klen = len(long_key)
    dp: dict[int, float] = {start: 0.0}
    back: list[dict[int, int]] = []
    for i, c in enumerate(cipher):
        if i > 0:
            ndp: dict[int, float] = {}
            bp: dict[int, int] = {}
            for idx, sc in dp.items():
                for step, lp in enumerate(t_probs):
                    ni = min(idx + step, klen - 1)
                    cand = sc + lp
                    if ni not in ndp or cand > ndp[ni]:
                        ndp[ni] = cand
                        bp[ni] = idx
            dp = ndp
            back.append(bp)
        new_dp: dict[int, float] = {}
        for idx, sc in dp.items():
            k = (long_key[idx] + shift) % 29
            p = (c - k) % 29 if mode == "sub" else ((c + k) % 29 if mode == "add" else (k - c) % 29)
            new_dp[idx] = sc + log_r[p]
        mx = max(new_dp.values())
        dp = {idx: sc for idx, sc in new_dp.items() if sc >= mx - 25.0}

    cur = max(dp, key=dp.__getitem__)
    path = [cur]
    for bp in reversed(back):
        cur = bp[cur]
        path.append(cur)
    path.reverse()

    out: list[int] = []
    for c, idx in zip(cipher, path):
        k = (long_key[idx] + shift) % 29
        out.append((c - k) % 29 if mode == "sub" else ((c + k) % 29 if mode == "add" else (k - c) % 29))
    return out


def _verify_hit_candidate(
    label: str,
    target: str,
    cipher: Sequence[int],
    key: Sequence[int],
    q: Sequence[float],
    wordlist: set[str],
    starts_count: int,
    mode: str,
    shift: int,
    score: float,
    word_lengths: Sequence[int] | None = None,
) -> dict[str, Any] | None:
    """Confirm candidate via `fastdetect.log_lr`, align best start, and verify Runeglish against wordlist."""
    from tools.lpcore import fastdetect, gematria as lp_gematria

    if score < THRESHOLD_LOG_LR:
        return None
    exact_lr = fastdetect.log_lr(cipher, key, q, mode=mode, shift=shift, starts=range(starts_count))
    if exact_lr < THRESHOLD_LOG_LR:
        return None

    probe = cipher[: min(400, len(cipher))]
    best_start = max(
        range(min(starts_count, len(key))),
        key=lambda s: fastdetect.log_lr(probe, key, q, mode=mode, shift=shift, starts=(s,)),
    )
    prefix = cipher[: min(200, len(cipher))]
    decoded_runes = _viterbi_decode_runes(prefix, key, q, best_start, mode=mode, shift=shift)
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
        verified = coverage >= 0.60

    if not verified:
        return None
    return {
        "label": label,
        "target": target,
        "mode": mode,
        "shift": shift,
        "best_start": best_start,
        "log_lr": round(exact_lr, 4),
        "coverage": round(coverage, 4),
        "preview": preview[:120],
        "word_score": wscore,
    }


def _init_aq_worker(payload: dict[str, Any]) -> None:
    _WORKER_STATE.clear()
    _WORKER_STATE.update(payload)


def _eval_aq_job(job: tuple[str, str, str, str]) -> dict[str, Any]:
    stream_name, target_name, op, direction = job
    key, starts_count = _WORKER_STATE["streams"][stream_name]
    cipher = _WORKER_STATE["ciphers"][(target_name, op, direction)]
    q = _WORKER_STATE["q"]

    scores, runes_used, early_stopped = _vec_log_lr_87(
        cipher,
        key,
        q,
        starts_count=starts_count,
        early_exit_score=EARLY_EXIT_SCORE,
        early_exit_min=EARLY_EXIT_MIN_RUNES,
    )
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    mode_idx, shift = divmod(best_idx, 29)
    return {
        "stream": stream_name,
        "target": target_name,
        "op": op,
        "direction": direction,
        "mode": MODES[mode_idx],
        "shift": shift,
        "best_score": best_score,
        "runes_used": runes_used,
        "early_stopped": early_stopped,
        "starts_count": starts_count,
        "trials": 87,
    }


def _eval_ar_job(job: tuple[int, bool, str, str]) -> dict[str, Any]:
    modulus, signed, variant, target_name = job
    key = _WORKER_STATE["ar_keys"][(modulus, signed)]
    cipher = _WORKER_STATE["ciphers"][(target_name, variant)]
    q = _WORKER_STATE["q"]

    scores, runes_used, early_stopped = _vec_log_lr_87(
        cipher,
        key,
        q,
        starts_count=DEFAULT_STARTS,
        early_exit_score=EARLY_EXIT_SCORE,
        early_exit_min=EARLY_EXIT_MIN_RUNES,
    )
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    mode_idx, shift = divmod(best_idx, 29)
    return {
        "modulus": modulus,
        "signed": signed,
        "variant": variant,
        "target": target_name,
        "mode": MODES[mode_idx],
        "shift": shift,
        "best_score": best_score,
        "runes_used": runes_used,
        "early_stopped": early_stopped,
        "starts_count": DEFAULT_STARTS,
        "trials": 87,
    }


def _run_controls(
    ctx: dict[str, Any],
    aq_streams: dict[str, tuple[list[int], int]],
) -> dict[str, Any]:
    """Run mathematical vector checks, fastdetect equivalence, planted positive controls, and synthetic nulls."""
    from tools.lpcore import fastdetect, gematria as lp_gematria, keys as lp_keys

    q = ctx["q"]
    plain_words = ctx["plain_words"]
    plain_runes = [r for w in plain_words for r in w]
    plain_1000 = _tiled(plain_runes, 1000)

    # 1. Exact mathematical unit vectors
    lag1_diff_ok = lag1_transform([1, 5, 2], "diff") == [4, 26]
    lag1_sum_ok = lag1_transform([1, 5, 2], "sum") == [6, 7]
    square_16_obs = scan32_square_stream(16, modulus=None, signed=False, dedup_fib=True)
    square_16_ok = square_16_obs == EXPECTED_SCAN32_SQUARE_16

    # 2. Exact equivalence between _vec_log_lr_87 and fastdetect.log_lr across all 87 (mode, shift) pairs
    eq_cipher = ctx["lp2_segments"][7][:200]
    eq_key = aq_streams["I_primes"][0][:600]
    max_vec_diff = 0.0
    for m_idx, mode in enumerate(MODES):
        vec_scores, _, _ = _vec_log_lr_87(eq_cipher, eq_key, q, starts_count=64, early_exit_score=None)
        offset = m_idx * 29
        for shift in range(29):
            ref = fastdetect.log_lr(eq_cipher, eq_key, q, mode=mode, shift=shift, starts=range(64))
            diff = abs(float(vec_scores[offset + shift]) - ref)
            if diff > max_vec_diff:
                max_vec_diff = diff
    vec_equiv_ok = max_vec_diff < 1e-8

    # 3. Stage AQ planted positive controls (diff fwd, sum fwd, diff bwd, with keep=0.19 anti-doublet dodging)
    pos_aq_scores: dict[str, float] = {}
    rng_seed_base = 3301
    # 3a. Forward lag-1 diff (c_i - c_{i-1} = p_i + k_i)
    k_pos_diff = aq_streams["AG_pi"][0]
    start_diff = 41
    dodged_diff = lp_keys.encrypt_dodging(plain_1000, k_pos_diff[start_diff:], keep=0.19, seed=rng_seed_base, rekey="next")
    c_pos_diff = [5]
    for d in dodged_diff:
        c_pos_diff.append((c_pos_diff[-1] + d) % 29)
    obs_diff = lag1_transform(c_pos_diff, "diff")
    lr_pos_diff = fastdetect.log_lr(obs_diff, k_pos_diff, q, mode="sub", shift=0, starts=range(DEFAULT_STARTS))
    vec_diff, _, stopped_diff = _vec_log_lr_87(obs_diff, k_pos_diff, q, starts_count=DEFAULT_STARTS, early_exit_score=EARLY_EXIT_SCORE)
    pos_aq_scores["diff_fwd_fastdetect"] = round(lr_pos_diff, 4)
    pos_aq_scores["diff_fwd_vec"] = round(float(vec_diff[0]), 4)

    # 3b. Forward lag-1 sum (c_i + c_{i-1} = p_i + k_i)
    k_pos_sum = aq_streams["AH_totient raw"][0]
    start_sum = 73
    dodged_sum = lp_keys.encrypt_dodging(plain_1000, k_pos_sum[start_sum:], keep=0.19, seed=rng_seed_base + 1, rekey="next")
    c_pos_sum = [11]
    for s_val in dodged_sum:
        c_pos_sum.append((s_val - c_pos_sum[-1]) % 29)
    obs_sum = lag1_transform(c_pos_sum, "sum")
    lr_pos_sum = fastdetect.log_lr(obs_sum, k_pos_sum, q, mode="sub", shift=0, starts=range(DEFAULT_STARTS))
    vec_sum, _, stopped_sum = _vec_log_lr_87(obs_sum, k_pos_sum, q, starts_count=DEFAULT_STARTS, early_exit_score=EARLY_EXIT_SCORE)
    pos_aq_scores["sum_fwd_fastdetect"] = round(lr_pos_sum, 4)
    pos_aq_scores["sum_fwd_vec"] = round(float(vec_sum[0]), 4)

    # 3c. Backward lag-1 diff (key consumed backwards from end of section)
    k_pos_bwd = aq_streams["ext_fibonacci"][0]
    start_bwd = 19
    dodged_bwd = lp_keys.encrypt_dodging(plain_1000, k_pos_bwd[start_bwd:], keep=0.19, seed=rng_seed_base + 2, rekey="next")
    rev_dodged = dodged_bwd[::-1]
    c_pos_bwd = [3]
    for d in rev_dodged:
        c_pos_bwd.append((c_pos_bwd[-1] + d) % 29)
    obs_bwd = lag1_transform(c_pos_bwd, "diff")[::-1]
    lr_pos_bwd = fastdetect.log_lr(obs_bwd, k_pos_bwd, q, mode="sub", shift=0, starts=range(DEFAULT_STARTS))
    pos_aq_scores["diff_bwd_fastdetect"] = round(lr_pos_bwd, 4)

    # 4. Stage AR planted positive controls (modulus=10000 signed & modulus=3301 unsigned)
    ar_key_10000 = scan32_square_stream(3000, modulus=10000, signed=True, dedup_fib=True)
    c_ar_raw = lp_keys.encrypt_dodging(plain_1000, ar_key_10000[87:], keep=0.19, seed=rng_seed_base + 3, rekey="next")
    lr_ar_raw = fastdetect.log_lr(c_ar_raw, ar_key_10000, q, mode="sub", shift=0, starts=range(DEFAULT_STARTS))
    vec_ar_raw, _, stopped_ar = _vec_log_lr_87(c_ar_raw, ar_key_10000, q, starts_count=DEFAULT_STARTS, early_exit_score=EARLY_EXIT_SCORE)

    ar_key_3301 = scan32_square_stream(3000, modulus=3301, signed=False, dedup_fib=True)
    dodged_ar_diff = lp_keys.encrypt_dodging(plain_1000, ar_key_3301[55:], keep=0.19, seed=rng_seed_base + 4, rekey="next")
    c_ar_diff = [9]
    for d in dodged_ar_diff:
        c_ar_diff.append((c_ar_diff[-1] + d) % 29)
    lr_ar_diff = fastdetect.log_lr(
        lag1_transform(c_ar_diff, "diff"), ar_key_3301, q, mode="sub", shift=0, starts=range(DEFAULT_STARTS)
    )

    # 5. Synthetic null controls (5 flat-key anti-doublet ciphertexts tested on AQ and AR)
    null_aq_max = float("-inf")
    null_ar_max = float("-inf")
    for idx in range(5):
        flat_key = lp_keys.random_key(3000, 9100 + idx)
        null_cipher = lp_keys.encrypt_dodging(plain_1000, flat_key, keep=0.19, seed=9200 + idx, rekey="next")
        for op in ("diff", "sum"):
            t_null = lag1_transform(null_cipher, op)
            sc_aq, _, _ = _vec_log_lr_87(t_null, aq_streams["AG_pi"][0], q, starts_count=DEFAULT_STARTS)
            null_aq_max = max(null_aq_max, float(sc_aq.max()))
        sc_ar_raw, _, _ = _vec_log_lr_87(null_cipher, ar_key_10000, q, starts_count=DEFAULT_STARTS)
        sc_ar_diff, _, _ = _vec_log_lr_87(lag1_transform(null_cipher, "diff"), ar_key_3301, q, starts_count=DEFAULT_STARTS)
        null_ar_max = max(null_ar_max, float(sc_ar_raw.max()), float(sc_ar_diff.max()))

    # 6. Non-tautological wordlist verification guard (gibberish rejected, true plaintext accepted)
    gibberish_runes = lp_keys.random_key(120, 777)
    gibberish_latin = lp_gematria.indices_to_latin(gibberish_runes)
    gib_score = common.score_english_words(gibberish_latin, ctx["wordlist"])
    gibberish_rejected = float(gib_score.get("unspaced_char_fraction", 0.0)) < 0.60

    true_latin = lp_gematria.indices_to_latin(plain_runes[:120])
    true_score = common.score_english_words(true_latin, ctx["wordlist"])
    true_accepted = float(true_score.get("unspaced_char_fraction", 0.0)) >= 0.60

    positive_passed = (
        lag1_diff_ok
        and lag1_sum_ok
        and square_16_ok
        and vec_equiv_ok
        and lr_pos_diff >= THRESHOLD_LOG_LR
        and lr_pos_sum >= THRESHOLD_LOG_LR
        and lr_pos_bwd >= THRESHOLD_LOG_LR
        and lr_ar_raw >= THRESHOLD_LOG_LR
        and lr_ar_diff >= THRESHOLD_LOG_LR
        and not (stopped_diff or stopped_sum or stopped_ar)
        and true_accepted
    )
    negative_passed = (
        null_aq_max < THRESHOLD_LOG_LR
        and null_ar_max < THRESHOLD_LOG_LR
        and gibberish_rejected
    )

    return {
        "valid": bool(positive_passed and negative_passed),
        "positive_passed": bool(positive_passed),
        "negative_passed": bool(negative_passed),
        "details": {
            "lag1_vectors_ok": bool(lag1_diff_ok and lag1_sum_ok),
            "square_16_ok": bool(square_16_ok),
            "vec_vs_fastdetect_max_diff": round(max_vec_diff, 12),
            "aq_positive_scores": pos_aq_scores,
            "ar_positive_raw_log_lr": round(lr_ar_raw, 4),
            "ar_positive_diff_log_lr": round(lr_ar_diff, 4),
            "null_aq_max_log_lr": round(null_aq_max, 4),
            "null_ar_max_log_lr": round(null_ar_max, 4),
            "gibberish_rejected": bool(gibberish_rejected),
            "true_unspaced_accepted": bool(true_accepted),
        },
    }


def _confirm_with_fastdetect(
    cand: dict[str, Any],
    cipher: Sequence[int],
    key: Sequence[int],
    q: Sequence[float],
) -> float:
    from tools.lpcore import fastdetect

    return float(
        fastdetect.log_lr(
            cipher,
            key,
            q,
            mode=cand["mode"],
            shift=cand["shift"],
            starts=range(cand["starts_count"]),
        )
    )


def run(quick: bool = False) -> dict[str, Any]:
    """Execute Stage AQ (lag-1 streams) and Stage AR (scan-32 square moduli sweep), writing JSON report."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()
    q = ctx["q"]
    lp2_all = ctx["lp2_all_runes"]
    wordlist = ctx["wordlist"]
    corpus_words = ctx["corpus"].rune_words()

    key_len = DEFAULT_STARTS + 2 * len(lp2_all) + 16
    aq_streams = _build_aq_streams(ctx, key_len)

    controls = _run_controls(ctx, aq_streams)

    target_names = ["seg_7", "lp2_all"] if quick else [f"seg_{s}" for s in common.TESTABLE_SEGMENTS] + ["lp2_all"]
    raw_targets: dict[str, list[int]] = {
        "lp2_all": lp2_all,
        **{f"seg_{s}": ctx["lp2_segments"][s] for s in common.TESTABLE_SEGMENTS},
    }
    word_lengths_map: dict[str, list[int]] = {
        "lp2_all": [len(w.runes) for w in corpus_words if w.segment in common.ALL_LP2_SEGMENTS],
        **{f"seg_{s}": [len(w.runes) for w in corpus_words if w.segment == s] for s in common.TESTABLE_SEGMENTS},
    }

    # --- Stage AQ ---
    aq_ciphers: dict[tuple[str, str, str], list[int]] = {}
    for tname in target_names:
        seq = raw_targets[tname]
        for op in ("diff", "sum"):
            tr = lag1_transform(seq, op)
            aq_ciphers[(tname, op, "forward")] = tr
            aq_ciphers[(tname, op, "backward")] = tr[::-1]

    aq_jobs = [
        (sname, tname, op, direction)
        for sname in aq_streams
        for tname in target_names
        for op in ("diff", "sum")
        for direction in ("forward", "backward")
    ]

    aq_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_aq_worker,
        initargs=({"streams": aq_streams, "ciphers": aq_ciphers, "q": q},),
    ) as pool:
        for res in pool.map(_eval_aq_job, aq_jobs, chunksize=8):
            aq_results.append(res)

    aq_results.sort(key=lambda r: r["best_score"], reverse=True)
    aq_trials = sum(r["trials"] for r in aq_results)
    aq_top = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in item.items()}
        for item in aq_results[:10]
    ]
    for item in aq_top[:3]:
        c_seq = aq_ciphers[(item["target"], item["op"], item["direction"])]
        k_seq, _ = aq_streams[item["stream"]]
        item["fastdetect_log_lr"] = round(_confirm_with_fastdetect(item, c_seq, k_seq, q), 4)

    aq_hits: list[dict[str, Any]] = []
    for item in aq_results:
        if item["best_score"] < THRESHOLD_LOG_LR:
            break
        c_seq = aq_ciphers[(item["target"], item["op"], item["direction"])]
        k_seq, scnt = aq_streams[item["stream"]]
        hit = _verify_hit_candidate(
            label=f"AQ:{item['stream']}:{item['op']}:{item['direction']}",
            target=item["target"],
            cipher=c_seq,
            key=k_seq,
            q=q,
            wordlist=wordlist,
            starts_count=scnt,
            mode=item["mode"],
            shift=item["shift"],
            score=item["best_score"],
            word_lengths=None,
        )
        if hit is not None:
            aq_hits.append(hit)

    # --- Stage AR ---
    square_16_obs = scan32_square_stream(16, modulus=None, signed=False, dedup_fib=True)
    square_16_verified = square_16_obs == EXPECTED_SCAN32_SQUARE_16

    moduli_details: list[dict[str, Any]] = []
    ar_keys: dict[tuple[int, bool], list[int]] = {}
    for mod in ALL_AR_MODULI:
        pi_m = pisano_period(mod)
        is_high = mod > 1963 and pi_m > 11781
        moduli_details.append({"modulus": mod, "pisano_period": pi_m, "is_high_period": is_high})
        for signed in (True, False):
            ar_keys[(mod, signed)] = scan32_square_stream(key_len, modulus=mod, signed=signed, dedup_fib=True)

    high_period_count = sum(1 for m in moduli_details if m["is_high_period"])

    ar_ciphers: dict[tuple[str, str], list[int]] = {}
    for tname in target_names:
        seq = raw_targets[tname]
        ar_ciphers[(tname, "raw")] = seq
        ar_ciphers[(tname, "lag1_diff")] = lag1_transform(seq, "diff")

    ar_jobs = [
        (mod, signed, variant, tname)
        for mod in ALL_AR_MODULI
        for signed in (True, False)
        for variant in ("raw", "lag1_diff")
        for tname in target_names
    ]

    ar_results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=4,
        initializer=_init_aq_worker,
        initargs=({"ar_keys": ar_keys, "ciphers": ar_ciphers, "q": q},),
    ) as pool:
        for res in pool.map(_eval_ar_job, ar_jobs, chunksize=8):
            ar_results.append(res)

    ar_results.sort(key=lambda r: r["best_score"], reverse=True)
    ar_trials = sum(r["trials"] for r in ar_results)
    ar_top = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in item.items()}
        for item in ar_results[:10]
    ]
    for item in ar_top[:3]:
        c_seq = ar_ciphers[(item["target"], item["variant"])]
        k_seq = ar_keys[(item["modulus"], item["signed"])]
        item["fastdetect_log_lr"] = round(_confirm_with_fastdetect(item, c_seq, k_seq, q), 4)

    ar_hits: list[dict[str, Any]] = []
    for item in ar_results:
        if item["best_score"] < THRESHOLD_LOG_LR:
            break
        c_seq = ar_ciphers[(item["target"], item["variant"])]
        k_seq = ar_keys[(item["modulus"], item["signed"])]
        wlens = word_lengths_map[item["target"]] if item["variant"] == "raw" else None
        hit = _verify_hit_candidate(
            label=f"AR:mod={item['modulus']}:signed={item['signed']}:{item['variant']}",
            target=item["target"],
            cipher=c_seq,
            key=k_seq,
            q=q,
            wordlist=wordlist,
            starts_count=DEFAULT_STARTS,
            mode=item["mode"],
            shift=item["shift"],
            score=item["best_score"],
            word_lengths=wlens,
        )
        if hit is not None:
            ar_hits.append(hit)

    all_hits = aq_hits + ar_hits
    aq_best = float(aq_results[0]["best_score"]) if aq_results else 0.0
    ar_best = float(ar_results[0]["best_score"]) if ar_results else 0.0
    best_score = round(max(aq_best, ar_best), 4)

    status = "HIT" if all_hits else ("COMPLETED" if controls["valid"] else "FAILED")
    elapsed = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "controls": controls,
        "trials": int(aq_trials + ar_trials),
        "best_score": best_score,
        "threshold": float(THRESHOLD_LOG_LR),
        "hits": all_hits,
        "findings": {
            "quick_mode": quick,
            "stage_aq": {
                "stream_count": len(aq_streams),
                "stream_names": list(aq_streams.keys()),
                "ops": ["diff", "sum"],
                "directions": ["forward", "backward"],
                "targets": target_names,
                "trials": int(aq_trials),
                "best_log_lr": round(aq_best, 4),
                "best_candidate": aq_top[0] if aq_top else None,
                "top_candidates": aq_top,
                "hits": aq_hits,
            },
            "stage_ar": {
                "square_16_expected": EXPECTED_SCAN32_SQUARE_16,
                "square_16_observed": square_16_obs,
                "square_16_verified": bool(square_16_verified),
                "moduli_tested": len(ALL_AR_MODULI),
                "high_period_moduli_count": high_period_count,
                "moduli_details": moduli_details,
                "variants": ["signed", "unsigned"],
                "cipher_forms": ["raw", "lag1_diff"],
                "targets": target_names,
                "trials": int(ar_trials),
                "best_log_lr": round(ar_best, 4),
                "best_candidate": ar_top[0] if ar_top else None,
                "top_candidates": ar_top,
                "hits": ar_hits,
            },
        },
        "elapsed_sec": elapsed,
    }

    common.write_report(STAGE_ID, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage AQ (lag-1 streams) and Stage AR (scan-32 square generator).")
    parser.add_argument("--quick", action="store_true", help="Run reduced target subset for fast verification.")
    args = parser.parse_args(argv)
    rep = run(quick=args.quick)
    print(
        f"[{rep['stage']}] status={rep['status']} controls_valid={rep['controls']['valid']} "
        f"aq_streams={rep['findings']['stage_aq']['stream_count']} "
        f"ar_moduli={rep['findings']['stage_ar']['moduli_tested']} "
        f"ar_high={rep['findings']['stage_ar']['high_period_moduli_count']} "
        f"trials={rep['trials']} best_score={rep['best_score']} hits={len(rep['hits'])} "
        f"elapsed={rep['elapsed_sec']}s"
    )
    return 0 if rep["controls"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

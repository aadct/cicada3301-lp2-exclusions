#!/usr/bin/env python3
"""Forensic anatomy of the LP2 anomaly triad + synthetic generator tournament."""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "upstream"
sys.path.insert(0, str(UPSTREAM))
from tools.lpcore import gematria  # noqa: E402

RUNE_TO_IDX = {r: i for i, r in enumerate(gematria.RUNES)}
RUNE_SET = set(RUNE_TO_IDX.keys())


def load_lp2_words() -> tuple[list[list[int]], list[int], np.ndarray]:
    """Load canonical LP2 words (pages 17..72, joining slash-broken words across lines)."""
    raw_chunks = []
    for pnum in range(17, 73):
        p = UPSTREAM / "pages" / f"page_{pnum:02d}" / "runes.txt"
        if p.exists():
            raw_chunks.append(p.read_text(encoding="utf-8"))
    # Join line-break slashes: '-' or rune followed by '/\n' continues same word
    text = "".join(raw_chunks)
    # Remove linebreaks preceded by nothing special vs '/'
    text = text.replace("/\r\n", "").replace("/\n", "").replace("/", "")
    words: list[list[int]] = []
    cur: list[int] = []
    for ch in text:
        if ch in RUNE_SET:
            cur.append(RUNE_TO_IDX[ch])
        elif cur:
            words.append(cur)
            cur = []
    if cur:
        words.append(cur)
    seq = [x for w in words for x in w]
    is_end = np.zeros(len(seq), dtype=np.uint8)
    pos = 0
    for w in words:
        pos += len(w)
        is_end[pos - 1] = 1
    return words, seq, is_end


def forensic_lag5(words: list[list[int]]) -> dict[str, Any]:
    """Deep decomposition of the intra-word lag=5 echo on LP2."""
    # Check sum%2, sum%4, rest_sum%2 (EXCLUDING w[i] and w[i+5]!), rest_sum%4,
    # parity of w[i], parity of w[i+5], sum(w[i]+w[i+5])%4, first/last rune parity
    by_s2 = {0: [0, 0], 1: [0, 0]}
    by_s4 = {k: [0, 0] for k in range(4)}
    by_rest2 = {0: [0, 0], 1: [0, 0]}
    by_rest4 = {k: [0, 0] for k in range(4)}
    by_pair_par = {(a, b): [0, 0] for a in (0, 1) for b in (0, 1)}
    by_hit_wi_par = {0: [0, 0], 1: [0, 0]}  # among s2==0 and s2==1, is hit w[i] even or odd?
    by_hit_wi_mod4 = {k: [0, 0] for k in range(4)}
    by_s2_and_wi_par = {(s, wp): [0, 0] for s in (0, 1) for wp in (0, 1)}
    by_s2_and_slot = {(s, sl): [0, 0] for s in (0, 1) for sl in range(5)}
    by_s2_and_len = {}
    by_lag_s2 = {lag: {0: [0, 0], 1: [0, 0]} for lag in range(1, 13)}
    # Check if w[i] == w[i+5] triggers w[i+1] == w[i+6] (bursts)
    burst_next = {0: [0, 0], 1: [0, 0]}

    # Also test exact rest_sum%2 == 0 vs sum%2 == 0!
    # Crucially: if w[i]==w[i+5], then (w[i]+w[i+5])%2 == 0 ALWAYS,
    # so sum%2 == rest_sum%2 for hits, and differs for non-hits with odd w[i]+w[i+5].
    for w in words:
        L = len(w)
        S = sum(w)
        s2 = S % 2
        s4 = S % 4
        for lag in range(1, 13):
            for i in range(L - lag):
                h = 1 if w[i] == w[i + lag] else 0
                by_lag_s2[lag][s2][0] += h
                by_lag_s2[lag][s2][1] += 1
        if L >= 6:
            by_s2_and_len.setdefault((s2, min(L, 10)), [0, 0])
            for i in range(L - 5):
                a, b = w[i], w[i + 5]
                h = 1 if a == b else 0
                r2 = (S - a - b) % 2
                r4 = (S - a - b) % 4
                by_s2[s2][0] += h; by_s2[s2][1] += 1
                by_s4[s4][0] += h; by_s4[s4][1] += 1
                by_rest2[r2][0] += h; by_rest2[r2][1] += 1
                by_rest4[r4][0] += h; by_rest4[r4][1] += 1
                by_pair_par[(a % 2, b % 2)][0] += h; by_pair_par[(a % 2, b % 2)][1] += 1
                by_s2_and_wi_par[(s2, a % 2)][0] += h; by_s2_and_wi_par[(s2, a % 2)][1] += 1
                by_s2_and_slot[(s2, i % 5)][0] += h; by_s2_and_slot[(s2, i % 5)][1] += 1
                by_s2_and_len[(s2, min(L, 10))][0] += h; by_s2_and_len[(s2, min(L, 10))][1] += 1
                if h:
                    by_hit_wi_par[s2][a % 2] += 1
                    by_hit_wi_mod4[s4][0] += (1 if a % 2 == 0 else 0)
                    by_hit_wi_mod4[s4][1] += (1 if a % 2 == 1 else 0)
                if i + 6 < L:
                    burst_next[s2][0] += (1 if (h and w[i + 1] == w[i + 6]) else 0)
                    burst_next[s2][1] += h

    # CRITICAL TEST: if we compute sum(w) mod 2 WITHOUT w[i] and w[i+5] (rest_sum%2),
    # does the lag=5 effect stay equally strong or strengthen?
    # Also test: sum(w)%4 -> if m4=0 hit has 2*a ≡ 0 mod 4 (even a) vs 2*a ≡ 2 mod 4 (odd a)!
    def fmt(d):
        return {str(k): f"{v[0]}/{v[1]} ({(v[0]/v[1] if v[1] else 0):.4f})" for k, v in d.items()}

    # Sum-mod-4 exact comparison: on rest4==0, is hit rate higher for even a (adds 0 mod 4) than odd a (adds 2 mod 4)?
    # That tests whether the generator actually cares about TOTAL sum(w)%4 == 0!
    m4_direct = {(r4, ap): [0, 0] for r4 in range(4) for ap in (0, 1)}
    for w in words:
        S = sum(w)
        for i in range(len(w) - 5):
            a, b = w[i], w[i + 5]
            r4 = (S - a - b) % 4
            m4_direct[(r4, a % 2)][0] += (1 if a == b else 0)
            m4_direct[(r4, a % 2)][1] += 1

    # Check if sum(c)%2 is predicted by w[i]%2 when i is hit, vs exact binomial p=0.5
    # Under mod-29 even runes = {0,2,...,28} -> 15 EVEN, 14 ODD! (p_even = 15/29 = 0.5172)
    return {
        "by_sum2": fmt(by_s2),
        "by_sum4": fmt(by_s4),
        "by_rest_sum2": fmt(by_rest2),
        "by_rest_sum4": fmt(by_rest4),
        "by_pair_parity": fmt(by_pair_par),
        "by_s2_and_wi_parity": fmt(by_s2_and_wi_par),
        "hit_wi_even_vs_odd_given_s4": {str(k): {"even": v[0], "odd": v[1]} for k, v in by_hit_wi_mod4.items()},
        "rest4_x_wi_parity_DIRECT_TEST_OF_SUM4": fmt(m4_direct),
        "by_s2_and_slot_mod5": fmt(by_s2_and_slot),
        "burst_next_given_hit": fmt(burst_next),
        "lag_1_to_12_by_sum2": {
            str(lag): {
                "even": f"{v[0][0]}/{v[0][1]} ({v[0][0]/v[0][1]:.4f})",
                "odd": f"{v[1][0]}/{v[1][1]} ({v[1][0]/v[1][1]:.4f})",
                "ratio": round((v[0][0]/v[0][1]) / max(1e-9, v[1][0]/v[1][1]), 3),
            }
            for lag, v in by_lag_s2.items()
        },
        "by_s2_and_len": fmt(dict(sorted(by_s2_and_len.items()))),
    }


def info_budget(words: list[list[int]]) -> dict[str, Any]:
    """Compute exact KL information cost (bits) of all 3 confirmed LP2 anomalies."""
    seq = [x for w in words for x in w]
    n = len(seq)
    # 1) Doublet suppression
    p0 = 1.0 / 29.0
    dub = sum(1 for i in range(n - 1) if seq[i] == seq[i + 1])
    q_dub = dub / (n - 1)
    kl_dub = q_dub * math.log2(q_dub / p0) + (1 - q_dub) * math.log2((1 - q_dub) / (1 - p0))
    bits_dub = (n - 1) * kl_dub

    # 2) Intra-word lag=5 on sum%2 == 0
    ev_h = ev_t = od_h = od_t = 0
    for w in words:
        s2 = sum(w) % 2
        for i in range(len(w) - 5):
            h = 1 if w[i] == w[i + 5] else 0
            if s2 == 0:
                ev_h += h; ev_t += 1
            else:
                od_h += h; od_t += 1
    q_ev = ev_h / ev_t
    kl_ev = q_ev * math.log2(q_ev / p0) + (1 - q_ev) * math.log2((1 - q_ev) / (1 - p0))
    bits_ev = ev_t * kl_ev

    # 3) Odd close same-length first-rune avoidance (rd <= 24)
    odd_h = odd_t = 0
    for i, w in enumerate(words):
        if sum(w) % 2 != 1:
            continue
        for j in range(max(0, i - 10), i):
            w2 = words[j]
            if sum(w2) % 2 != 1 or len(w2) != len(w):
                continue
            # Rune distance between starts
            rd = sum(len(words[k]) for k in range(j, i))
            if rd <= 24:
                odd_t += 1
                if w[0] == w2[0]:
                    odd_h += 1
    q_od = max(odd_h, 1e-6) / odd_t
    kl_od = q_od * math.log2(q_od / p0) + (1 - q_od) * math.log2((1 - q_od) / (1 - p0))
    bits_od = odd_t * kl_od

    # Also test: does sum(w)%4=0 cost?
    total_bits = bits_dub + bits_ev + bits_od
    return {
        "N_runes": n,
        "W_words": len(words),
        "doublets": f"{dub}/{n-1} ({q_dub:.5f})",
        "bits_doublet": round(bits_dub, 1),
        "bits_doublet_per_rune": round(bits_dub / n, 5),
        "lag5_even": f"{ev_h}/{ev_t} ({q_ev:.5f})",
        "lag5_odd": f"{od_h}/{od_t} ({od_h/od_t:.5f})",
        "bits_lag5_even": round(bits_ev, 1),
        "odd_rd24": f"{odd_h}/{odd_t} ({odd_h/odd_t:.5f})",
        "bits_odd_rd24": round(bits_od, 1),
        "total_KL_bits": round(total_bits, 1),
        "total_bits_per_word": round(total_bits / len(words), 4),
    }


def metrics_vec(words: list[list[int]]) -> dict[str, float]:
    seq = [x for w in words for x in w]
    n = len(seq)
    arr = np.array(seq, dtype=np.int32)
    is_end = np.zeros(n, dtype=np.uint8)
    p = 0
    for w in words:
        p += len(w)
        is_end[p - 1] = 1
    iw_h = iw_t = xw_h = xw_t = 0
    for i in range(n - 1):
        eq = 1 if seq[i] == seq[i + 1] else 0
        if is_end[i]:
            xw_t += 1; xw_h += eq
        else:
            iw_t += 1; iw_h += eq
    diffs = (arr[1:] - arr[:-1]) % 29
    nz = diffs[diffs != 0]
    dc = np.bincount(nz, minlength=29)[1:].astype(np.float64)
    c2_d = float(np.sum((dc - len(nz) / 28.0) ** 2 / (len(nz) / 28.0)))

    # 2D delta chi2
    d1 = diffs[:-1]
    d2 = diffs[1:]
    mask = (d1 != 0) & (d2 != 0)
    m2 = np.zeros((28, 28), dtype=np.float64)
    np.add.at(m2, (d1[mask] - 1, d2[mask] - 1), 1.0)
    e2 = m2.sum() / 784.0
    c2_2d = float(np.sum((m2 - e2) ** 2 / e2))

    # lag=5 even/odd & sum%4
    s2 = {0: [0, 0], 1: [0, 0]}
    s4 = {k: [0, 0] for k in range(4)}
    for w in words:
        sw = sum(w)
        for i in range(len(w) - 5):
            h = 1 if w[i] == w[i + 5] else 0
            s2[sw % 2][0] += h; s2[sw % 2][1] += 1
            s4[sw % 4][0] += h; s4[sw % 4][1] += 1

    # cross-word lag=5
    cw_h = cw_t = 0
    w_id = np.empty(n, dtype=np.int32)
    p = 0
    for wi, w in enumerate(words):
        w_id[p:p+len(w)] = wi
        p += len(w)
    cw_mask = w_id[:-5] != w_id[5:]
    cw_h = int(np.sum((arr[:-5] == arr[5:]) & cw_mask))
    cw_t = int(np.sum(cw_mask))

    return {
        "eq_in": iw_h / iw_t,
        "eq_xw": xw_h / xw_t,
        "d_chi2": c2_d,
        "d2d_chi2": c2_2d,
        "l5_ev": s2[0][0] / max(1, s2[0][1]),
        "l5_od": s2[1][0] / max(1, s2[1][1]),
        "l5_ratio": (s2[0][0] / max(1, s2[0][1])) / max(1e-6, (s2[1][0] / max(1, s2[1][1]))),
        "l5_cw": cw_h / cw_t,
        "m4_0": s4[0][0] / max(1, s4[0][1]),
        "m4_2": s4[2][0] / max(1, s4[2][1]),
        "m4_3": s4[3][0] / max(1, s4[3][1]),
        "m4_1": s4[1][0] / max(1, s4[1][1]),
        "ioc": float(np.sum(np.bincount(arr, minlength=29) * (np.bincount(arr, minlength=29) - 1)) / (n * (n - 1))),
    }


def gen_stream(wlens: list[int], mode: str, rng: random.Random) -> list[list[int]]:
    """Generate synthetic LP2-shaped words under candidate minimal mechanisms."""
    p_dup = 0.185
    p_boost5 = 0.0365  # target ~0.070 when base=0.0345

    if mode == "G0_iid":
        return [[rng.randrange(29) for _ in range(L)] for L in wlens]

    if mode == "G1_global_antidub":
        out = []
        prev = -1
        for L in wlens:
            w = []
            for _ in range(L):
                while True:
                    x = rng.randrange(29)
                    if x == prev and rng.random() > p_dup:
                        continue
                    w.append(x); prev = x; break
            out.append(w)
        return out

    if mode == "G2_hard_antidub_plus_insert":
        # Hard 0% anti-doublet base, then 0.68% random overwrite of adjacent equality
        out = []
        prev = -1
        for L in wlens:
            w = []
            for _ in range(L):
                if prev >= 0 and rng.random() < 0.0068:
                    x = prev
                else:
                    x = rng.randrange(28)
                    if x >= prev and prev >= 0:
                        x += 1
                w.append(x); prev = x
            out.append(w)
        return out

    if mode == "G3_antidub_plus_even_lag5_copy":
        # Global doublet suppression + with prob p_boost5 set w[i+5]=w[i] ONLY if sum(w)%2==0
        # Rejection-sample word so prev_end constraint holds and sum%2 condition is self-consistent
        out = []
        prev = -1
        for L in wlens:
            while True:
                w = []
                p0 = prev
                for _ in range(L):
                    while True:
                        x = rng.randrange(29)
                        if x == p0 and rng.random() > p_dup:
                            continue
                        w.append(x); p0 = x; break
                if L >= 6 and (sum(w) % 2 == 0):
                    # Apply lag=5 copy on positions where it doesn't break doublet constraint
                    for i in range(L - 5):
                        if rng.random() < p_boost5:
                            cand = w[i]
                            w[i + 5] = cand
                    # Re-check parity & doublets
                    if sum(w) % 2 != 0:
                        continue
                    bad = False
                    for i in range(L - 1):
                        if w[i] == w[i + 1] and rng.random() > p_dup:
                            bad = True; break
                    if bad:
                        continue
                prev = w[-1]
                out.append(w)
                break
        return out

    if mode == "G4_antidub_plus_m4_graded_copy":
        # Same, but boost ONLY on sum%4==0 (2*p_boost5) and sum%4==2 (0.5*p_boost5)
        out = []
        prev = -1
        for L in wlens:
            while True:
                w = []
                p0 = prev
                for _ in range(L):
                    while True:
                        x = rng.randrange(29)
                        if x == p0 and rng.random() > p_dup:
                            continue
                        w.append(x); p0 = x; break
                s4 = sum(w) % 4
                pb = 0.053 if s4 == 0 else (0.018 if s4 == 2 else 0.0)
                if L >= 6 and pb > 0:
                    for i in range(L - 5):
                        if rng.random() < pb:
                            w[i + 5] = w[i]
                    if sum(w) % 4 != s4:
                        continue
                prev = w[-1]
                out.append(w)
                break
        return out

    if mode == "G5_stream_antidub_plus_cipher_p5_on_even":
        # Simulate a Runeglish-like text encrypted with periodic P=5 key only on even-sum words?
        # Wait: if plaintext is natural English (IoC ~0.068) and key is random per word -> flat deltas,
        # AND lag=5 repeats occur at English IoC (~0.068)!!
        # TEST THAT: English plaintext (p_eq=0.069 at lag=5!) + period-5 word-key ONLY on even-sum(c) words!
        # WAIT: if c[i] = p[i] + k[i%5], then c[i]==c[i+5] iff p[i]==p[i+5] -> rate = 0.069 !!
        probs = np.array([
            0.02, 0.015, 0.015, 0.08, 0.03, 0.02, 0.02, 0.015, 0.06, 0.07, 0.03, 0.01,
            0.01, 0.01, 0.01, 0.04, 0.04, 0.02, 0.07, 0.07, 0.03, 0.02, 0.01, 0.02,
            0.02, 0.015, 0.015, 0.015, 0.015
        ])
        probs /= probs.sum()
        cdf = np.cumsum(probs)

        def sample_en():
            u = rng.random()
            for idx, c in enumerate(cdf):
                if u <= c:
                    return idx
            return 28

        out = []
        prev = -1
        for L in wlens:
            # Rejection sample random key k[0..4] (if even) or independent stream (if odd)
            # Notice: English p[i]==p[i+5] ~ 0.069!!
            for _ in range(40):
                pword = [sample_en() for _ in range(L)]
                k5 = [rng.randrange(29) for _ in range(5)]
                cword = [(pword[i] + k5[i % 5]) % 29 for i in range(L)]
                if sum(cword) % 2 == 1:
                    # Re-encrypt with fresh random key per position (no P=5 echo)
                    cword = [rng.randrange(29) for _ in range(L)]
                    if sum(cword) % 2 != 1:
                        continue
                # Check doublet suppression
                ok = True
                p0 = prev
                for x in cword:
                    if x == p0 and rng.random() > p_dup:
                        ok = False; break
                    p0 = x
                if ok:
                    out.append(cword)
                    prev = cword[-1]
                    break
            else:
                # Fallback
                w = []
                p0 = prev
                for _ in range(L):
                    while True:
                        x = rng.randrange(29)
                        if x == p0 and rng.random() > p_dup:
                            continue
                        w.append(x); p0 = x; break
                out.append(w); prev = w[-1]
        return out

    raise ValueError(mode)


def main():
    words, seq, is_end = load_lp2_words()
    wlens = [len(w) for w in words]
    real = metrics_vec(words)
    f_l5 = forensic_lag5(words)
    ib = info_budget(words)

    print("=== REAL LP2 METRICS ===")
    print(json.dumps(real, indent=2))
    print("\n=== INFO BUDGET (KL bits) ===")
    print(json.dumps(ib, indent=2))
    print("\n=== FORENSIC LAG=5 DECOMPOSITION ===")
    for k in ("by_sum2", "by_sum4", "by_rest_sum2", "by_rest_sum4", "by_s2_and_wi_parity",
              "hit_wi_even_vs_odd_given_s4", "rest4_x_wi_parity_DIRECT_TEST_OF_SUM4",
              "burst_next_given_hit", "by_s2_and_slot_mod5"):
        print(f"  {k}: {f_l5[k]}")

    print("\n=== LAG 1..12 BY sum(w)%2 ===")
    for lag, v in f_l5["lag_1_to_12_by_sum2"].items():
        print(f"  lag={int(lag):2d}: even={v['even']} odd={v['odd']} ratio={v['ratio']}")

    # Generator tournament (M=12 sims each, fast check of distance to real LP2)
    modes = [
        "G0_iid",
        "G1_global_antidub",
        "G2_hard_antidub_plus_insert",
        "G3_antidub_plus_even_lag5_copy",
        "G4_antidub_plus_m4_graded_copy",
        "G5_stream_antidub_plus_cipher_p5_on_even",
    ]
    rng = random.Random(20261226)
    M = 12
    keys = ["eq_in", "eq_xw", "d_chi2", "d2d_chi2", "l5_ev", "l5_od", "l5_ratio", "l5_cw", "m4_0", "m4_2", "m4_3", "m4_1"]
    gen_summary = {}
    print(f"\n=== GENERATOR TOURNAMENT (M={M}) ===")
    print(f"{'Model':40s} {'eq_in':>6s} {'eq_xw':>6s} {'d_c2':>6s} {'d2d':>6s} {'l5_ev':>6s} {'l5_od':>6s} {'rat':>5s} {'m4_0':>6s} {'m4_2':>6s} {'m4_3':>6s} {'m4_1':>6s}")
    print(f"{'REAL LP2':40s} {real['eq_in']:>6.4f} {real['eq_xw']:>6.4f} {real['d_chi2']:>6.1f} {real['d2d_chi2']:>6.1f} {real['l5_ev']:>6.4f} {real['l5_od']:>6.4f} {real['l5_ratio']:>5.2f} {real['m4_0']:>6.4f} {real['m4_2']:>6.4f} {real['m4_3']:>6.4f} {real['m4_1']:>6.4f}")
    for mode in modes:
        vals = [metrics_vec(gen_stream(wlens, mode, rng)) for _ in range(M)]
        avg = {k: float(np.mean([v[k] for v in vals])) for k in keys}
        std = {k: float(np.std([v[k] for v in vals], ddof=1)) for k in keys}
        gen_summary[mode] = {"mean": avg, "std": std}
        print(f"{mode:40s} {avg['eq_in']:>6.4f} {avg['eq_xw']:>6.4f} {avg['d_chi2']:>6.1f} {avg['d2d_chi2']:>6.1f} {avg['l5_ev']:>6.4f} {avg['l5_od']:>6.4f} {avg['l5_ratio']:>5.2f} {avg['m4_0']:>6.4f} {avg['m4_2']:>6.4f} {avg['m4_3']:>6.4f} {avg['m4_1']:>6.4f}")

    # Test G5's delta spectrum — does P=5 key per word on even words keep d_chi2 FLAT? YES, because k[0..4] are random mod 29!
    # Check exact p-value of m4_direct (even vs odd a on rest4==0) and rest_sum2!
    out = {"real": real, "info_budget": ib, "forensic_lag5": f_l5, "generators": gen_summary}
    out_p = REPO_ROOT / "results" / "v2" / "triad_generators.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

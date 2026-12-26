#!/usr/bin/env python3
"""Standalone verification of LP2 intra-word lag=5 burst rate, d5_nz, and r5_nz exclusions."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "upstream"
sys.path.insert(0, str(UPSTREAM))
from tools.lpcore import corpus as lp_corpus, gematria, keys as lp_keys, verify as lp_verify  # noqa: E402

RUNE_TO_IDX = {r: i for i, r in enumerate(gematria.RUNES)}
RUNE_SET = set(RUNE_TO_IDX.keys())

_ALT = gematria.ALTERNATE_SPELLINGS
assert _ALT["ING"] == (21,) and _ALT["A"] == (24,) and _ALT["D"] == (23,) and _ALT["QU"] == (5, 7)


def encode_word_runeglish(tok: str) -> list[int]:
    r: list[int] = []
    i, n = 0, len(tok)
    while i < n:
        if i + 3 <= n and tok[i:i + 3] in _ALT:
            r.extend(_ALT[tok[i:i + 3]]); i += 3; continue
        if i + 2 <= n and tok[i:i + 2] in _ALT:
            r.extend(_ALT[tok[i:i + 2]]); i += 2; continue
        seq = _ALT.get(tok[i])
        if seq is not None:
            r.extend(seq)
        i += 1
    return r


def load_lp2_words() -> tuple[list[list[int]], list[int]]:
    raw_chunks = []
    for pnum in range(17, 73):
        p = UPSTREAM / "pages" / f"page_{pnum:02d}" / "runes.txt"
        if p.exists():
            raw_chunks.append(p.read_text(encoding="utf-8"))
    text = "".join(raw_chunks).replace("/\r\n", "").replace("/\n", "").replace("/", "")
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
    return words, seq


def binom_sf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(k, n + 1))


def z_2prop(h1: int, n1: int, h2: int, n2: int) -> tuple[float, float]:
    p = (h1 + h2) / (n1 + n2)
    se = math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))
    z = (h1 / n1 - h2 / n2) / se
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emerson-path", type=Path, default=None, help="Optional Gutenberg Emerson Essays .txt for Runeglish reference")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "v2" / "lag5_burst_audit.json")
    args = ap.parse_args()

    words, seq = load_lp2_words()
    arr = np.array(seq, dtype=np.int32)
    p0 = 1.0 / 29.0

    # Within-word burst rates for lags 2..10
    within_burst = {}
    for lag in range(2, 11):
        bh = bt = hits = tot = 0
        for w in words:
            for i in range(len(w) - lag):
                tot += 1
                if w[i] == w[i + lag]:
                    hits += 1
                    if i + lag + 1 < len(w):
                        bt += 1
                        if w[i + 1] == w[i + lag + 1]:
                            bh += 1
        within_burst[str(lag)] = {
            "match": f"{hits}/{tot}",
            "match_rate": round(hits / tot, 5),
            "burst": f"{bh}/{bt}",
            "burst_rate": round(bh / bt, 5) if bt else 0.0,
            "burst_p_vs_1_29": float(f"{binom_sf(bh, bt, p0):.3e}") if bt else 1.0,
        }

    # Even/odd split on lag=5 burst and excluding w[2722] (3-rune burst)
    ev_bh = ev_bt = od_bh = od_bt = ev_w_h = ev_w_t = od_w_h = od_w_t = 0
    no2722_bh = no2722_bt = ev_no2722_bh = ev_no2722_bt = 0
    for wi, w in enumerate(words):
        if len(w) < 6:
            continue
        s2 = sum(w) % 2
        has_h = any(w[i] == w[i + 5] for i in range(len(w) - 5))
        if s2 == 0:
            ev_w_t += 1
            ev_w_h += int(has_h)
        else:
            od_w_t += 1
            od_w_h += int(has_h)
        for i in range(len(w) - 6):
            if w[i] == w[i + 5]:
                is_b = 1 if w[i + 1] == w[i + 6] else 0
                if s2 == 0:
                    ev_bt += 1; ev_bh += is_b
                    if wi != 2722:
                        ev_no2722_bt += 1; ev_no2722_bh += is_b
                else:
                    od_bt += 1; od_bh += is_b
                if wi != 2722:
                    no2722_bt += 1; no2722_bh += is_b

    zw, pw = z_2prop(ev_w_h, ev_w_t, od_w_h, od_w_t)

    # Cross-word lag=5 burst
    w_id = np.empty(len(arr), dtype=np.int32)
    pos = 0
    for wi, w in enumerate(words):
        w_id[pos:pos + len(w)] = wi
        pos += len(w)
    cw = w_id[:-5] != w_id[5:]
    eq = (arr[:-5] == arr[5:]) & cw
    cw_bt = int(eq[:-1].sum())
    cw_bh = int((eq[:-1] & (arr[1:-5] == arr[6:])).sum())

    # d5_nz and r5_nz on even words
    d5_nz = []
    r5_nz = []
    for w in words:
        if sum(w) % 2 != 0:
            continue
        for i in range(len(w) - 5):
            a, b = w[i], w[i + 5]
            if a != b:
                d5_nz.append((b - a) % 29)
                if a != 0 and b != 0:
                    r5_nz.append((b * pow(a, -1, 29)) % 29)
    dc = np.bincount(d5_nz, minlength=29)[1:].astype(float)
    d5_chi2 = float(np.sum((dc - dc.sum() / 28.0) ** 2 / (dc.sum() / 28.0)))
    rc = np.bincount(r5_nz, minlength=29)[2:].astype(float)
    r5_chi2 = float(np.sum((rc - rc.sum() / 27.0) ** 2 / (rc.sum() / 27.0)))

    # Direct rest4 x w[i]%2 test for sum(w)%4 == 0 vs == 2 inside even words
    m4_0_h = m4_0_t = m4_2_h = m4_2_t = 0
    for w in words:
        S = sum(w)
        for i in range(len(w) - 5):
            a, b = w[i], w[i + 5]
            r4 = (S - a - b) % 4
            h = 1 if a == b else 0
            if (r4 == 0 and a % 2 == 0) or (r4 == 2 and a % 2 == 1):
                m4_0_t += 1; m4_0_h += h
            elif (r4 == 0 and a % 2 == 1) or (r4 == 2 and a % 2 == 0):
                m4_2_t += 1; m4_2_h += h
    z_m4, p_m4 = z_2prop(m4_0_h, m4_0_t, m4_2_h, m4_2_t)

    # LP1 Runeglish comparison
    corp = lp_corpus.load_corpus()
    tr = lp_verify.load_translation()
    lp1_pw = lp_keys.solved_plaintext_words(corp, tr)
    l1_h = l1_t = l1_bh = l1_bt = 0
    for w in lp1_pw:
        for i in range(len(w) - 5):
            l1_t += 1
            if w[i] == w[i + 5]:
                l1_h += 1
                if i + 6 < len(w):
                    l1_bt += 1
                    l1_bh += int(w[i + 1] == w[i + 6])

    out = {
        "status": "open_exploratory_anomaly",
        "prereg_status": "post-hoc",
        "note": "Does not prove decryption impossibility or establish a cipher break; constrains admissible equality-preserving lag=5 mechanisms.",
        "n_words": len(words),
        "n_runes": len(seq),
        "within_word_lags_2_10": within_burst,
        "lag5_burst_split": {
            "all": {"frac": f"{ev_bh+od_bh}/{ev_bt+od_bt}", "rate": round((ev_bh + od_bh) / (ev_bt + od_bt), 5), "p_vs_1_29": float(f"{binom_sf(ev_bh+od_bh, ev_bt+od_bt, p0):.3e}")},
            "even": {"frac": f"{ev_bh}/{ev_bt}", "rate": round(ev_bh / ev_bt, 5), "p_vs_1_29": float(f"{binom_sf(ev_bh, ev_bt, p0):.3e}")},
            "odd": {"frac": f"{od_bh}/{od_bt}", "rate": round(od_bh / od_bt, 5), "p_vs_1_29": float(f"{binom_sf(od_bh, od_bt, p0):.3e}")},
            "all_excl_w2722": {"frac": f"{no2722_bh}/{no2722_bt}", "rate": round(no2722_bh / no2722_bt, 5), "p_vs_1_29": float(f"{binom_sf(no2722_bh, no2722_bt, p0):.3e}")},
            "even_excl_w2722": {"frac": f"{ev_no2722_bh}/{ev_no2722_bt}", "rate": round(ev_no2722_bh / ev_no2722_bt, 5), "p_vs_1_29": float(f"{binom_sf(ev_no2722_bh, ev_no2722_bt, p0):.3e}")},
            "cross_word": {"frac": f"{cw_bh}/{cw_bt}", "rate": round(cw_bh / cw_bt, 5), "p_vs_1_29": float(f"{binom_sf(cw_bh, cw_bt, p0):.3e}")},
        },
        "word_level_ge1_hit": {
            "even": f"{ev_w_h}/{ev_w_t} ({ev_w_h/ev_w_t:.4f})",
            "odd": f"{od_w_h}/{od_w_t} ({od_w_h/od_w_t:.4f})",
            "z": round(zw, 3),
            "p_2sided": float(f"{pw:.3e}"),
        },
        "within_even_sum4_test": {
            "m4_0": f"{m4_0_h}/{m4_0_t} ({m4_0_h/m4_0_t:.4f})",
            "m4_2": f"{m4_2_h}/{m4_2_t} ({m4_2_h/m4_2_t:.4f})",
            "z": round(z_m4, 3),
            "p_2sided": round(p_m4, 5),
        },
        "even_p5_key_tests": {
            "d5_nz_n": len(d5_nz),
            "d5_nz_chi2_27": round(d5_chi2, 2),
            "r5_nz_n": len(r5_nz),
            "r5_nz_chi2_26": round(r5_chi2, 2),
        },
        "lp1_runeglish_ref": {
            "lag5_match": f"{l1_h}/{l1_t} ({l1_h/l1_t:.4f})",
            "lag5_burst": f"{l1_bh}/{l1_bt} ({(l1_bh/l1_bt if l1_bt else 0):.4f})",
        },
    }

    if args.emerson_path and args.emerson_path.exists():
        raw_em = args.emerson_path.read_text(errors="ignore")
        if "*** START OF" in raw_em:
            raw_em = raw_em.split("*** START OF")[1].split("*** END OF")[0]
        em_d5, em_r5 = [], []
        em_h = em_t = em_bh = em_bt = 0
        for tok in re.findall(r"[A-Za-z]+", raw_em.upper()):
            r = encode_word_runeglish(tok)
            if len(r) >= 6:
                for j in range(len(r) - 5):
                    a, b = r[j], r[j + 5]
                    em_t += 1
                    if a == b:
                        em_h += 1
                        if j + 6 < len(r):
                            em_bt += 1
                            em_bh += int(r[j + 1] == r[j + 6])
                    else:
                        em_d5.append((b - a) % 29)
                        if a != 0 and b != 0:
                            em_r5.append((b * pow(a, -1, 29)) % 29)
        em_d5_a, em_r5_a = np.array(em_d5), np.array(em_r5)
        rng = np.random.default_rng(42)
        d_c2s, r_c2s = [], []
        for _ in range(300):
            s = rng.choice(em_d5_a, size=len(d5_nz), replace=False)
            bc = np.bincount(s, minlength=29)[1:].astype(float)
            d_c2s.append(float(np.sum((bc - bc.sum() / 28.0) ** 2 / (bc.sum() / 28.0))))
            sr = rng.choice(em_r5_a, size=len(r5_nz), replace=False)
            rc2 = np.bincount(sr, minlength=29)[2:].astype(float)
            r_c2s.append(float(np.sum((rc2 - rc2.sum() / 27.0) ** 2 / (rc2.sum() / 27.0))))
        out["emerson_runeglish_ref"] = {
            "lag5_match": f"{em_h}/{em_t} ({em_h/em_t:.4f})",
            "lag5_burst": f"{em_bh}/{em_bt} ({em_bh/em_bt:.4f})",
            "d5_nz_mean": round(float(np.mean(d_c2s)), 2),
            "d5_nz_std": round(float(np.std(d_c2s)), 2),
            "lp2_vs_emerson_d5_z": round((d5_chi2 - float(np.mean(d_c2s))) / float(np.std(d_c2s)), 2),
            "r5_nz_mean": round(float(np.mean(r_c2s)), 2),
            "r5_nz_std": round(float(np.std(r_c2s)), 2),
            "lp2_vs_emerson_r5_z": round((r5_chi2 - float(np.mean(r_c2s))) / float(np.std(r_c2s)), 2),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["lag5_burst_split"], indent=2))
    print("word_level:", out["word_level_ge1_hit"])
    print("d5_nz/r5_nz:", out["even_p5_key_tests"])
    if "emerson_runeglish_ref" in out:
        print("emerson_ref:", out["emerson_runeglish_ref"])


if __name__ == "__main__":
    main()

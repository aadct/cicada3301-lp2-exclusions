#!/usr/bin/env python3
"""Portable FFT running-key scan across external Gutenberg/plain-text corpora (English-only scorer).

Tests BOTH:
1. Raw LP2 runes (4x 512-rune probe windows) under Vigenere (C-K), Beaufort (K-C), Variant (C+K) mod 29 (fwd & rev).
2. Clean true invertible mod-29 D'_i = ((r[t]-r[t-1])%29)-1 mod 28 (2x 512-rune probe windows, fwd & rev).

Includes planted positive controls for ALL 3 raw ops + D'_i, BOTH mid-key AND end-of-key (per Dukotah #62 method lesson).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "upstream"
sys.path.insert(0, str(UPSTREAM))
from tools.lpcore import corpus as lp_corpus, gematria, keys as lp_keys, verify as lp_verify  # noqa: E402

_ALT = gematria.ALTERNATE_SPELLINGS
assert _ALT["ING"] == (21,) and _ALT["A"] == (24,) and _ALT["D"] == (23,) and _ALT["QU"] == (5, 7)


def strip_gutenberg(text: str) -> str:
    m1 = re.search(r"\*\*\*\s*START OF[^\n]*\n", text)
    if m1:
        text = text[m1.end():]
    m2 = re.search(r"\*\*\*\s*END OF[^\n]*", text)
    if m2:
        text = text[:m2.start()]
    return text


def encode_runeglish(text: str) -> np.ndarray:
    """Canonical greedy longest-match encoder derived directly from gematria.ALTERNATE_SPELLINGS."""
    up = re.sub(r"[^A-Za-z]", "", text).upper()
    out, i, n = [], 0, len(up)
    while i < n:
        if i + 3 <= n and up[i:i + 3] in _ALT:
            out.extend(_ALT[up[i:i + 3]]); i += 3; continue
        if i + 2 <= n and up[i:i + 2] in _ALT:
            out.extend(_ALT[up[i:i + 2]]); i += 2; continue
        seq = _ALT.get(up[i])
        if seq is not None:
            out.extend(seq)
        i += 1
    return np.array(out, dtype=np.uint8)


def dprime_mod29(arr: np.ndarray) -> np.ndarray:
    d = (arr[1:].astype(np.int16) - arr[:-1].astype(np.int16)) % 29
    return (d[d != 0] - 1).astype(np.uint8)


def build_lp1_stats():
    corp = lp_corpus.load_corpus()
    tr = lp_verify.load_translation()
    pw = lp_keys.solved_plaintext_words(corp, tr)
    flat = np.array([r for w in pw for r in w], dtype=np.uint8)
    uni = np.bincount(flat, minlength=29).astype(np.float64) + 1.0
    uni /= uni.sum()
    llr_uni = np.log(uni * 29.0)
    llr_uni -= llr_uni.mean()
    std_uni = float(llr_uni.std())

    bg = np.full((29, 29), 0.25, dtype=np.float64)
    for w in pw:
        for i in range(len(w) - 1):
            bg[w[i], w[i + 1]] += 1.0
    bg /= bg.sum(axis=1, keepdims=True)
    llr_bg = np.log(bg / uni[None, :])
    llr_bg -= llr_bg.mean()
    std_bg = float(llr_bg.std())

    dp1 = dprime_mod29(flat)
    u28 = np.bincount(dp1, minlength=28).astype(np.float64) + 1.0
    u28 /= u28.sum()
    llr_u28 = np.log(u28 * 28.0)
    llr_u28 -= llr_u28.mean()
    std_u28 = float(llr_u28.std())
    return llr_uni, std_uni, llr_bg, std_bg, llr_u28, std_u28, flat


def fft_max_scan_mod(probe: np.ndarray, key: np.ndarray, llr: np.ndarray, std_u: float, M: int, ops=(0, 1, 2)):
    W, K = len(probe), len(key)
    if K < W:
        return [], 0, 0.0
    c_fft = np.fft.rfft(llr)
    h_idx = np.arange(1, len(c_fft))
    order = np.argsort(-np.abs(c_fft[h_idx]))
    top_h = h_idx[order[:8]]
    w_scale = np.where((top_h * 2 == M), 1.0, 2.0) / M
    all_pow = np.sum(np.where((h_idx * 2 == M), 1.0, 2.0) * (np.abs(c_fft[h_idx]) ** 2) / M)
    cap_pow = np.sum(w_scale * (np.abs(c_fft[top_h]) ** 2))
    var_frac = float(cap_pow / all_pow)
    sd_approx = std_u * math.sqrt(W * var_frac)

    nfft = 1 << 16
    step = nfft - W + 1
    ang_p = (2.0 * math.pi / M) * probe.astype(np.float64)
    ang_k_base = 2.0 * math.pi / M
    P_vig, P_bea, P_var = [], [], []
    for hi, h in enumerate(top_h):
        ch = c_fft[h] * w_scale[hi]
        ep_neg = np.exp(-1j * h * ang_p)[::-1]
        ep_pos = np.exp(+1j * h * ang_p)[::-1]
        P_vig.append(np.fft.fft(np.conj(ch) * ep_neg, n=nfft))
        P_bea.append(np.fft.fft(ch * ep_neg, n=nfft))
        P_var.append(np.fft.fft(ch * ep_pos, n=nfft))

    hits = []
    for start in range(0, K - W + 1, step):
        end = min(K, start + nfft)
        valid = (end - start) - W + 1
        if valid <= 0:
            break
        k_seg = key[start:end].astype(np.float64)
        acc0 = np.zeros(nfft, dtype=np.float64) if 0 in ops else None
        acc1 = np.zeros(nfft, dtype=np.float64) if 1 in ops else None
        acc2 = np.zeros(nfft, dtype=np.float64) if 2 in ops else None
        for hi, h in enumerate(top_h):
            K_fft = np.fft.fft(np.exp(1j * h * ang_k_base * k_seg), n=nfft)
            if acc0 is not None:
                acc0 += np.fft.ifft(K_fft * P_vig[hi]).real
            if acc1 is not None:
                acc1 += np.fft.ifft(K_fft * P_bea[hi]).real
            if acc2 is not None:
                acc2 += np.fft.ifft(K_fft * P_var[hi]).real
        for op, acc in ((0, acc0), (1, acc1), (2, acc2)):
            if acc is None:
                continue
            vals = acc[W - 1:W - 1 + valid]
            idx = int(np.argmax(vals))
            z = float(vals[idx]) / sd_approx
            if z > 4.2:
                hits.append((z, op, start + idx))
    hits.sort(reverse=True)
    return hits[:5], (K - W + 1) * len(ops), var_frac


def exact_rescore(probe: np.ndarray, key: np.ndarray, off: int, op: int, M: int, llr_u: np.ndarray, std_u: float, llr_bg=None, std_bg=None):
    W = len(probe)
    k = key[off:off + W]
    if op == 0:
        p = (probe.astype(np.int16) - k.astype(np.int16)) % M
    elif op == 1:
        p = (k.astype(np.int16) - probe.astype(np.int16)) % M
    else:
        p = (probe.astype(np.int16) + k.astype(np.int16)) % M
    zu = float(llr_u[p].sum() / (std_u * math.sqrt(W)))
    zb = float(llr_bg[p[:-1], p[1:]].sum() / (std_bg * math.sqrt(W - 1))) if (llr_bg is not None and std_bg is not None) else None
    return zu, zb


def verify_controls(llr_u29, std_u29, llr_bg29, std_bg29, llr_u28, std_u28, lp1_flat):
    rng = np.random.default_rng(20261226)
    pl_key = rng.integers(0, 29, size=5000, dtype=np.uint8)
    pl_pt = lp1_flat[:512]
    results = {}
    for off in (1234, len(pl_key) - 512):  # mid-key AND very-end-of-key!
        for op_i, op_nm, ct_fn in (
            (0, "Vig", lambda p, k: (p + k) % 29),
            (1, "Beau", lambda p, k: (k - p) % 29),
            (2, "Var", lambda p, k: (p - k) % 29),
        ):
            pl_ct = ct_fn(pl_pt.astype(np.int16), pl_key[off:off + 512].astype(np.int16)).astype(np.uint8)
            pl_hits, _, vf29 = fft_max_scan_mod(pl_ct, pl_key, llr_u29, std_u29, 29)
            pl_zu, pl_zb = exact_rescore(pl_ct, pl_key, pl_hits[0][2], pl_hits[0][1], 29, llr_u29, std_u29, llr_bg29, std_bg29)
            assert pl_hits[0][2] == off and pl_hits[0][1] == op_i and pl_zu > 10.0, f"RAW {op_nm}@{off} fail"
            results[f"raw_{op_nm}_off{off}"] = {"zu": round(pl_zu, 2), "zb": round(pl_zb, 2), "vf": round(vf29, 3)}
    pl_dp_pt = dprime_mod29(lp1_flat[:600])[:512]
    pl_dp_key = rng.integers(0, 28, size=5000, dtype=np.uint8)
    for off in (2345, len(pl_dp_key) - 512):  # mid-key AND very-end-of-key!
        pl_dp_ct = ((pl_dp_pt.astype(np.int16) + pl_dp_key[off:off + 512].astype(np.int16)) % 28).astype(np.uint8)
        pl_dp_hits, _, vf28 = fft_max_scan_mod(pl_dp_ct, pl_dp_key, llr_u28, std_u28, 28)
        pl_dp_zu, _ = exact_rescore(pl_dp_ct, pl_dp_key, pl_dp_hits[0][2], pl_dp_hits[0][1], 28, llr_u28, std_u28)
        assert pl_dp_hits[0][2] == off and pl_dp_hits[0][1] == 0 and pl_dp_zu > 6.5, f"DP@{off} fail"
        results[f"dp_Vig_off{off}"] = {"zu": round(pl_dp_zu, 2), "vf": round(vf28, 3)}
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora-dir", type=Path, default=None, help="Directory of .txt corpora (Gutenberg headers stripped automatically)")
    ap.add_argument("--controls-only", action="store_true", help="Only run mid-key and end-of-key planted positive controls")
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "v2" / "new_corpora_rk_scan.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    llr_u29, std_u29, llr_bg29, std_bg29, llr_u28, std_u28, lp1_flat = build_lp1_stats()
    ctrls = verify_controls(llr_u29, std_u29, llr_bg29, std_bg29, llr_u28, std_u28, lp1_flat)
    print("Controls (incl. end-of-key off=4488) PASSED:", ctrls)
    if args.controls_only:
        return

    if args.corpora_dir is None or not args.corpora_dir.is_dir():
        raise SystemExit("Pass --corpora-dir <dir> (see results/v2/gutenberg_corpora_manifest.json for PG IDs/SHA-256)")

    corp = lp_corpus.load_corpus()
    lp2_all = np.array([r for seg in range(7, 16) for r in corp.segment_runes(seg)], dtype=np.uint8)
    dp2_all = dprime_mod29(lp2_all)
    raw_probes = {
        "lp2_start_512": lp2_all[:512], "lp2_mid_512": lp2_all[6000:6512],
        "lp2_end_512": lp2_all[-512:], "lp2_seg15_512": np.array(corp.segment_runes(15)[:512], dtype=np.uint8),
    }
    dp_probes = {"dp2_start_512": dp2_all[:512], "dp2_mid_512": dp2_all[6000:6512]}

    files = sorted(glob.glob(str(args.corpora_dir / "*.txt")))
    total_trials = total_runes = 0
    top_raw, top_dp = [], []
    op_names = ("Vig", "Beau", "Var")
    for fp in files:
        name = os.path.basename(fp)
        k_raw = encode_runeglish(strip_gutenberg(Path(fp).read_text(encoding="utf-8", errors="ignore")))
        if len(k_raw) < 600:
            continue
        total_runes += len(k_raw)
        k_dp = dprime_mod29(k_raw)
        for kdir, kr in (("fwd", k_raw), ("rev", k_raw[::-1])):
            for pname, pr in raw_probes.items():
                hits, tr, _ = fft_max_scan_mod(pr, kr, llr_u29, std_u29, 29)
                total_trials += tr
                for z_est, op, off in hits[:2]:
                    zu, zb = exact_rescore(pr, kr, off, op, 29, llr_u29, std_u29, llr_bg29, std_bg29)
                    if zu > 5.0 or (zb is not None and zb > 4.5):
                        top_raw.append({"book": name, "dir": kdir, "probe": pname, "op": op_names[op], "off": int(off), "z_est": round(z_est, 3), "z_uni": round(zu, 3), "z_bg": round(zb, 3)})
        for kdir, kd in (("fwd", k_dp), ("rev", k_dp[::-1])):
            for pname, pd in dp_probes.items():
                hits, tr, _ = fft_max_scan_mod(pd, kd, llr_u28, std_u28, 28)
                total_trials += tr
                for z_est, op, off in hits[:2]:
                    zu, _ = exact_rescore(pd, kd, off, op, 28, llr_u28, std_u28)
                    if zu > 5.0:
                        top_dp.append({"book": name, "dir": kdir, "probe": pname, "op": op_names[op], "off": int(off), "z_est": round(z_est, 3), "z_uni": round(zu, 3)})
    top_raw.sort(key=lambda x: max(x["z_uni"], x["z_bg"]), reverse=True)
    top_dp.sort(key=lambda x: x["z_uni"], reverse=True)
    out = {
        "language_scope": "English-only (LP1 Runeglish unigram/bigram LLR)",
        "prereg_status": "post-hoc",
        "n_corpora": len(files), "total_key_runes": total_runes, "total_trials": total_trials,
        "z_exp_max_null": round(math.sqrt(2.0 * math.log(max(10, total_trials))), 3),
        "z_bonf_05_local": round(math.sqrt(2.0 * math.log(max(10, total_trials) / 0.05)), 3),
        "planted_controls": ctrls, "top_raw_hits": top_raw[:20], "top_dp_hits": top_dp[:20],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE in {out['elapsed_s']}s | trials={total_trials:,} | E[maxZ]={out['z_exp_max_null']} | Bonf={out['z_bonf_05_local']}")


if __name__ == "__main__":
    main()

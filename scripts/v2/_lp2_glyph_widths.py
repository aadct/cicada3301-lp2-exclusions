#!/usr/bin/env python3
"""Measure Liber Primus glyph widths from raw page scans and simulate greedy line wrapping."""
import math
import pathlib
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from _lp2_layout_loader import ALPH, PAGES_DIR, RMAP, RUNES


def chi2_sf(x: float, df: float) -> float:
    """Exact upper-tail p-value P(chi2(df) >= x) via regularized incomplete gamma."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    z = 0.5 * x
    log_pref = -z + a * math.log(z) - math.lgamma(a)
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        for n in range(1, 2000):
            term *= z / (a + n)
            total += term
            if abs(term) <= 1e-15 * abs(total):
                break
        p_lower = total * math.exp(log_pref)
        return float(max(0.0, min(1.0, 1.0 - p_lower)))
    b = z + 1.0 - a
    c = 1e300
    d = 1.0 / max(b, 1e-300)
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        c = b + an / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    val = h * math.exp(log_pref)
    return float(max(0.0, min(1.0, val)))


def extract_clean_lp2_lines(pages_dir: pathlib.Path = PAGES_DIR, x0: int = 570, x1: int = 1830) -> Dict:
    """Extract pixel-aligned clean LP2 lines (pages 17..72) with exact token segmentations."""
    ink_obs: List[List[int]] = [[] for _ in range(ALPH)]
    clean_lines: List[Dict] = []
    n_matched_pages = 0
    for sp in range(17, 73):
        img_path = pathlib.Path(pages_dir) / f"page_{sp:02d}" / "images" / f"{sp:02d}.jpg"
        txt_path = pathlib.Path(pages_dir) / f"page_{sp:02d}" / "runes.txt"
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if im is None or not txt_path.exists():
            continue
        crop = im[:, x0:x1]
        bg = float(np.median(crop))
        mask = (crop < (bg - 75.0)).astype(np.uint8)
        h_proj = mask.sum(axis=1)
        bands: List[Tuple[int, int]] = []
        start: Optional[int] = None
        for y, v in enumerate(h_proj > 12):
            if v and start is None:
                start = y
            elif not v and start is not None:
                if 80 <= y - start <= 160:
                    bands.append((start, y))
                start = None
        if start is not None and 80 <= len(h_proj) - start <= 160:
            bands.append((start, len(h_proj)))
        rlines = [ln for ln in txt_path.read_text(encoding="utf-8").splitlines() if any(c in RMAP for c in ln)]
        if len(bands) != len(rlines):
            continue
        page_had = False
        for rp, ((y0, y1), rline) in enumerate(zip(bands, rlines)):
            sub = mask[y0:y1]
            v_proj = sub.sum(axis=0)
            segs: List[Tuple[int, int, int, int]] = []
            s: Optional[int] = None
            for x, val in enumerate(v_proj > 0):
                if val and s is None:
                    s = x
                elif not val and s is not None:
                    ys = np.where(sub[:, s:x].sum(axis=1) > 0)[0]
                    if len(ys):
                        segs.append((s, x, x - s, int(ys[-1] - ys[0] + 1)))
                    s = None
            if s is not None:
                ys = np.where(sub[:, s:].sum(axis=1) > 0)[0]
                if len(ys):
                    segs.append((s, sub.shape[1], sub.shape[1] - s, int(ys[-1] - ys[0] + 1)))
            toks = [c for c in rline if (c in RMAP) or c in "-.:"]
            if len(segs) != len(toks):
                continue
            if any((t in RMAP and sg[3] < 60) or (t not in RMAP and sg[3] > 50) for sg, t in zip(segs, toks)):
                continue
            page_had = True
            for sg, t in zip(segs, toks):
                if t in RMAP:
                    ink_obs[RMAP[t]].append(sg[2])
            rl = [RMAP[c] for c in toks if c in RMAP]
            nd = sum(1 for c in toks if c not in RMAP)
            rl_nc0 = [RMAP[c] for c in toks[1:] if c in RMAP]
            nd_nc0 = sum(1 for c in toks[1:] if c not in RMAP)
            tw = float(segs[-1][1] - segs[0][0])
            tw_nc0 = float(segs[-1][1] - segs[1][0]) if len(segs) > 1 else 0.0
            clean_lines.append({
                "sp": sp, "bp": sp - 17, "rp": rp, "rline": rline,
                "end_type": "-/" if rline.endswith("-/") else ("./" if rline.endswith("./") else "R/"),
                "w_px": tw, "w_px_nc0": tw_nc0,
                "x_left": int(segs[0][0] + x0), "x_right": int(segs[-1][1] + x0),
                "runes": rl, "n_dots": nd, "runes_nc0": rl_nc0, "n_dots_nc0": nd_nc0,
                "toks": toks,
            })
        if page_had:
            n_matched_pages += 1
    w_ink = np.array([float(np.median(v)) if v else 0.0 for v in ink_obs], dtype=np.float64)
    n_ink = np.array([len(v) for v in ink_obs], dtype=np.int64)
    return {
        "clean_lines": clean_lines,
        "w_ink": w_ink,
        "n_ink": n_ink,
        "n_matched_pages": n_matched_pages,
    }


def fit_advance_widths(clean_lines: List[Dict], excl_col0: bool = True, n_folds: int = 5) -> Dict:
    """Fit per-rune + dot advance widths via OLS (optionally excluding col 0 from target)."""
    n = len(clean_lines)
    X = np.zeros((n, ALPH + 1), dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    for i, ln in enumerate(clean_lines):
        rs = ln["runes_nc0"] if excl_col0 else ln["runes"]
        nd = ln["n_dots_nc0"] if excl_col0 else ln["n_dots"]
        y[i] = ln["w_px_nc0"] if excl_col0 else ln["w_px"]
        for r in rs:
            X[i, r] += 1.0
        X[i, ALPH] = float(nd)
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    oof_pred = np.zeros(n, dtype=np.float64)
    fold_ids = np.arange(n) % n_folds
    for f in range(n_folds):
        tr = fold_ids != f
        te = fold_ids == f
        cf, _, _, _ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        oof_pred[te] = X[te] @ cf
    oof_err = y - oof_pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    oof_r2 = 1.0 - float(np.sum(oof_err ** 2)) / max(ss_tot, 1e-12)
    return {
        "w_adv": coef[:ALPH].copy(),
        "w_dot": float(coef[ALPH]),
        "resid_std": float(np.std(resid)),
        "max_abs_err": float(np.max(np.abs(resid))),
        "oof_rmse": float(np.sqrt(np.mean(oof_err ** 2))),
        "oof_r2": float(oof_r2),
        "n_lines": n,
    }


def fit_text_only_widths(lines: List[Dict], runes: List[Dict]) -> np.ndarray:
    """Image-free OLS width proxy from runes.txt assuming constant line width (=1.0)."""
    n = len(lines)
    X = np.zeros((n, ALPH + 1), dtype=np.float64)
    y = np.ones(n, dtype=np.float64)
    for i, ln in enumerate(lines):
        for ri in ln["rune_idxs"]:
            X[i, runes[ri]["r"]] += 1.0
        # dot proxy from end_type and word breaks inside line
        w_starts = sum(1 for ri in ln["rune_idxs"][1:] if runes[ri]["is_word_start"])
        X[i, ALPH] = float(w_starts + (1 if ln["end_type"] in ("-/", "./") else 0))
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    w = np.maximum(coef[:ALPH], 1e-6)
    return w / np.mean(w)


def expected_col0_width(p_all: np.ndarray, w_adv: np.ndarray) -> np.ndarray:
    """Analytical renewal-theory inspection paradox P_col0(r) ~ p_r * w(r)."""
    q = p_all * w_adv
    return q / np.sum(q)


def simulate_doublet_stream(n_runes: int, p_all: np.ndarray, dbl_ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a Markov rune stream matching LP2 marginals and doublet suppression ratio."""
    P = np.empty((ALPH, ALPH), dtype=np.float64)
    for r in range(ALPH):
        row = p_all.copy()
        row[r] *= dbl_ratio
        row /= np.sum(row)
        P[r] = row
    cdf = np.cumsum(P, axis=1)
    cdf[:, -1] = 1.0
    out = np.empty(n_runes, dtype=np.int16)
    cur = int(rng.choice(ALPH, p=p_all))
    out[0] = cur
    us = rng.random(n_runes - 1)
    for i in range(n_runes - 1):
        cur = int(np.searchsorted(cdf[cur], us[i], side="right"))
        if cur >= ALPH:
            cur = ALPH - 1
        out[i + 1] = cur
    return out


def greedy_wrap_indices(stream: np.ndarray, w_adv: np.ndarray, w_dot: float, w_max: float,
                        p_dot: float, rng: Optional[np.random.Generator] = None,
                        dot_after: Optional[np.ndarray] = None) -> List[Tuple[int, int]]:
    """Greedily wrap a rune stream (with optional dots) into (start, end) line index pairs."""
    n = len(stream)
    spans: List[Tuple[int, int]] = []
    if dot_after is None:
        assert rng is not None
        dot_after = rng.random(n) < p_dot
    line_start = 0
    cur_w = 0.0
    for i in range(n):
        rw = float(w_adv[int(stream[i])])
        if i > line_start and cur_w + rw > w_max:
            spans.append((line_start, i))
            line_start = i
            cur_w = rw
        else:
            cur_w += rw
        if dot_after[i]:
            if cur_w + w_dot > w_max:
                spans.append((line_start, i + 1))
                line_start = i + 1
                cur_w = 0.0
            else:
                cur_w += w_dot
    if line_start < n:
        spans.append((line_start, n))
    return spans


def measure_boundary_width(clean_lines: List[Dict], w_adv: np.ndarray) -> Dict:
    """Measure max fitted line width and min (line_width + next col0) across clean pairs."""
    lmap = {(ln["bp"], ln["rp"]): ln for ln in clean_lines}
    w_cur_mid, w_next_mid = [], []
    w_cur_dot, w_next_dot = [], []
    for (bp, rp), ln in lmap.items():
        nxt = lmap.get((bp, rp + 1))
        if nxt is None:
            continue
        r0 = nxt["runes"][0]
        if ln["end_type"] == "R/":
            w_cur_mid.append(ln["w_px"])
            w_next_mid.append(ln["w_px"] + float(w_adv[r0]))
        else:
            w_cur_dot.append(ln["w_px"])
            w_next_dot.append(ln["w_px"] + float(w_adv[r0]))
    wc = np.array(w_cur_mid, dtype=np.float64)
    wn = np.array(w_next_mid, dtype=np.float64)
    wd_c = np.array(w_cur_dot, dtype=np.float64)
    wd_n = np.array(w_next_dot, dtype=np.float64)
    # Optimal threshold maximizing (fit + overflow)
    all_c = np.concatenate([wc, wd_c])
    all_n = np.concatenate([wn, wd_n])
    grid = np.linspace(1185.0, 1205.0, 201)
    best_acc, best_t = -1.0, 1197.0
    for t in grid:
        acc = float(np.sum(all_c <= t) + np.sum(all_n > t)) / float(len(all_c) + len(all_n))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return {
        "n_mid_pairs": int(len(wc)),
        "n_dot_pairs": int(len(wd_c)),
        "w_cur_max": float(np.max(all_c)),
        "w_next_min": float(np.min(all_n)),
        "w_cur_med": float(np.median(all_c)),
        "w_next_med": float(np.median(all_n)),
        "w_max_opt": best_t,
        "sep_acc": best_acc,
        "fit_ok": int(np.sum(all_c <= best_t)),
        "overflow_ok": int(np.sum(all_n > best_t)),
    }


def _self_check() -> None:
    ext = extract_clean_lp2_lines()
    assert ext["n_matched_pages"] >= 35 and len(ext["clean_lines"]) >= 200
    fit = fit_advance_widths(ext["clean_lines"], excl_col0=True)
    assert fit["oof_r2"] > 0.99 and fit["resid_std"] < 3.0
    bnd = measure_boundary_width(ext["clean_lines"], fit["w_adv"])
    assert bnd["sep_acc"] > 0.95
    assert abs(chi2_sf(0.0, 28.0) - 1.0) < 1e-12
    assert 0.0 < chi2_sf(81.40, 28.0) < 1e-6
    print(
        f"OK pages={ext['n_matched_pages']} lines={fit['n_lines']} "
        f"oof_r2={fit['oof_r2']:.6f} resid_sd={fit['resid_std']:.2f} "
        f"w_max={bnd['w_max_opt']:.2f} sep_acc={bnd['sep_acc']:.4f}"
    )


if __name__ == "__main__":
    _self_check()

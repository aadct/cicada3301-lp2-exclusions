#!/usr/bin/env python3
"""Onion-skin ('shed our own circumferences') border stripping & core/border test on LP2."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = REPO_ROOT / "upstream"
sys.path.insert(0, str(UPSTREAM))
from tools.lpcore import gematria  # noqa: E402

RUNE_TO_IDX = {r: i for i, r in enumerate(gematria.RUNES)}
RUNE_SET = set(RUNE_TO_IDX.keys())


def chi2_sf(x: float, df: int) -> float:
    """Exact upper tail P(X >= x) for chi-square with integer df."""
    if x <= 0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        term = 1.0 / a
        total = term
        for n in range(1, 500):
            term *= z / (a + n)
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_low = math.exp(-z + a * math.log(z) - math.lgamma(a)) * total
        return max(0.0, min(1.0, 1.0 - p_low))
    b = z + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b if abs(b) > 1e-30 else 1e30
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h))


def load_lp2_pages() -> list[dict[str, Any]]:
    pages = []
    for pnum in range(17, 73):
        p = UPSTREAM / "pages" / f"page_{pnum:02d}" / "runes.txt"
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8")
        line_items = []
        for ln in [s.strip() for s in raw.splitlines() if s.strip()]:
            runes = [RUNE_TO_IDX[ch] for ch in ln if ch in RUNE_SET]
            words, cur = [], []
            for ch in ln:
                if ch in RUNE_SET:
                    cur.append(RUNE_TO_IDX[ch])
                elif cur:
                    words.append(cur)
                    cur = []
            if cur:
                words.append(cur)
            if runes:
                line_items.append({"raw": ln, "runes": runes, "words": words})
        if line_items:
            pages.append({"page": pnum, "lines": line_items})
    return pages


def stats_stream(seq: list[int], words: list[list[int]] | None = None) -> dict[str, Any]:
    n = len(seq)
    if n < 30:
        return {"n": n, "too_short": True}
    arr = np.array(seq, dtype=np.int32)
    counts = np.bincount(arr, minlength=29).astype(np.float64)
    exp = n / 29.0
    c2_uni = float(np.sum((counts - exp) ** 2 / exp))
    p_uni = float(chi2_sf(c2_uni, 28))
    probs = counts[counts > 0] / n
    H = float(-np.sum(probs * np.log2(probs)))
    ioc = float(np.sum(counts * (counts - 1)) / (n * (n - 1)))

    eq1 = int(np.sum(arr[:-1] == arr[1:]))
    dub_rate = eq1 / (n - 1)
    diffs = (arr[1:] - arr[:-1]) % 29
    nz = diffs[diffs != 0]
    dcounts = np.bincount(nz, minlength=29)[1:].astype(np.float64)
    c2_d = float(np.sum((dcounts - len(nz) / 28.0) ** 2 / (len(nz) / 28.0)))
    p_d = float(chi2_sf(c2_d, 27))

    p0 = 1.0 / 29.0
    best_p, best_ioc, best_z = 1, 0.0, 0.0
    for P in range(1, 41):
        sub_iocs, weights = [], []
        for r in range(P):
            sub = arr[r::P]
            m = len(sub)
            if m < 5:
                continue
            sc = np.bincount(sub, minlength=29)
            sub_iocs.append(float(np.sum(sc * (sc - 1)) / (m * (m - 1))))
            weights.append(m * (m - 1))
        if not sub_iocs:
            continue
        mean_ioc = float(np.average(sub_iocs, weights=weights))
        se = math.sqrt(p0 * (1.0 - p0) / (sum(weights) / 2.0))
        z = (mean_ioc - p0) / se
        if z > best_z:
            best_p, best_ioc, best_z = P, mean_ioc, z

    best_lag, best_lag_z, best_lag_rate = 1, 0.0, 0.0
    for lag in range(2, 21):
        m = n - lag
        rate = int(np.sum(arr[:-lag] == arr[lag:])) / m
        z = (rate - p0) / math.sqrt(p0 * (1.0 - p0) / m)
        if abs(z) > abs(best_lag_z):
            best_lag, best_lag_z, best_lag_rate = lag, z, rate

    res: dict[str, Any] = {
        "n": n, "H": round(H, 4), "ioc": round(ioc, 5), "ioc_chi2_28": round(c2_uni, 2),
        "p_uni": float(f"{p_uni:.3e}"), "dub_rate": round(dub_rate, 5), "dub_cnt": eq1,
        "delta_chi2_27": round(c2_d, 2), "p_delta": float(f"{p_d:.3e}"),
        "best_P": best_p, "best_P_ioc": round(best_ioc, 5), "best_P_z": round(best_z, 2),
        "best_lag": best_lag, "best_lag_rate": round(best_lag_rate, 5), "best_lag_z": round(best_lag_z, 2),
    }
    if words:
        ev_h = ev_t = od_h = od_t = 0
        for w in words:
            if len(w) >= 6:
                par = sum(w) % 2
                for i in range(len(w) - 5):
                    hit = 1 if w[i] == w[i + 5] else 0
                    if par == 0:
                        ev_t += 1; ev_h += hit
                    else:
                        od_t += 1; od_h += hit
        res["l5_even"] = f"{ev_h}/{ev_t} ({(ev_h/ev_t if ev_t else 0):.4f})"
        res["l5_odd"] = f"{od_h}/{od_t} ({(od_h/od_t if od_t else 0):.4f})"
    return res


def extract_variants(pages: list[dict[str, Any]]) -> dict[str, tuple[list[int], list[list[int]]]]:
    out: dict[str, tuple[list[int], list[list[int]]]] = {}
    out["raw_baseline"] = ([x for pg in pages for ln in pg["lines"] for x in ln["runes"]],
                           [w for pg in pages for ln in pg["lines"] for w in ln["words"]])

    for (k, r) in [(1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (2, 2), (3, 2)]:
        core_s, core_w, bord_s, bord_w = [], [], [], []
        for pg in pages:
            lines = pg["lines"]
            nl = len(lines)
            for li, ln in enumerate(lines):
                runes = ln["runes"]
                if (li < r) or (li >= nl - r) or len(runes) <= 2 * k:
                    bord_s.extend(runes); bord_w.extend(ln["words"])
                else:
                    if k > 0:
                        bord_s.extend(runes[:k]); bord_s.extend(runes[-k:])
                        core_s.extend(runes[k:-k])
                    else:
                        core_s.extend(runes)
                    core_w.extend(ln["words"])
        out[f"peel_core_c{k}_r{r}"] = (core_s, core_w)
        out[f"peel_border_c{k}_r{r}"] = (bord_s, bord_w)

    for tag in ("line_outer1_word", "page_outer1_word", "page_outer2_word"):
        core_s, core_w, bord_s, bord_w = [], [], [], []
        for pg in pages:
            if tag == "line_outer1_word":
                for ln in pg["lines"]:
                    ws = ln["words"]
                    if len(ws) <= 2:
                        for w in ws:
                            bord_s.extend(w); bord_w.append(w)
                    else:
                        bord_s.extend(ws[0]); bord_w.append(ws[0])
                        bord_s.extend(ws[-1]); bord_w.append(ws[-1])
                        for w in ws[1:-1]:
                            core_s.extend(w); core_w.append(w)
            else:
                k = 1 if tag == "page_outer1_word" else 2
                ws = [w for ln in pg["lines"] for w in ln["words"]]
                if len(ws) <= 2 * k:
                    for w in ws:
                        bord_s.extend(w); bord_w.append(w)
                else:
                    for w in ws[:k] + ws[-k:]:
                        bord_s.extend(w); bord_w.append(w)
                    for w in ws[k:-k]:
                        core_s.extend(w); core_w.append(w)
        out[f"{tag}_core"] = (core_s, core_w)
        out[f"{tag}_border"] = (bord_s, bord_w)

    for k in (1, 2):
        core_s, bord_s = [], []
        for pg in pages:
            pr = [x for ln in pg["lines"] for x in ln["runes"]]
            if len(pr) > 2 * k:
                bord_s.extend(pr[:k] + pr[-k:]); core_s.extend(pr[k:-k])
        out[f"flat_page_peel{k}_core"] = (core_s, [])
        out[f"flat_page_peel{k}_border"] = (bord_s, [])

    for op_name, fn in [("border_minus_core", lambda b, c: (c - b) % 29), ("border_plus_core", lambda b, c: (c + b) % 29)]:
        seq = []
        for pg in pages:
            lines = pg["lines"]
            if len(lines) < 3:
                continue
            border = lines[0]["runes"] + lines[-1]["runes"]
            core = [x for ln in lines[1:-1] for x in ln["runes"]]
            seq.extend(fn(border[i % len(border)], c) for i, c in enumerate(core))
        out[f"topbot_{op_name}"] = (seq, [])

    out["vertical_col0"] = ([ln["runes"][0] for pg in pages for ln in pg["lines"]], [])
    out["vertical_col_last"] = ([ln["runes"][-1] for pg in pages for ln in pg["lines"]], [])
    out["page_first_runes"] = ([pg["lines"][0]["runes"][0] for pg in pages], [])
    out["page_last_runes"] = ([pg["lines"][-1]["runes"][-1] for pg in pages], [])
    out["even_lines_only"] = ([x for pg in pages for i, ln in enumerate(pg["lines"]) if i % 2 == 0 for x in ln["runes"]], [])
    out["odd_lines_only"] = ([x for pg in pages for i, ln in enumerate(pg["lines"]) if i % 2 == 1 for x in ln["runes"]], [])

    w_mid_s, w_mid_w, w_edge_s = [], [], []
    for pg in pages:
        for ln in pg["lines"]:
            for w in ln["words"]:
                if len(w) >= 3:
                    w_edge_s.append(w[0]); w_edge_s.append(w[-1])
                    m = w[1:-1]
                    w_mid_s.extend(m); w_mid_w.append(m)
                else:
                    w_edge_s.extend(w)
    out["word_interior_stripped1"] = (w_mid_s, w_mid_w)
    out["word_edges_only"] = (w_edge_s, [])
    return out


def planted_control() -> dict[str, Any]:
    rng = random.Random(20261226)
    probs = [0.02, 0.015, 0.015, 0.08, 0.03, 0.02, 0.02, 0.015, 0.06, 0.07, 0.03, 0.01,
             0.01, 0.01, 0.01, 0.04, 0.04, 0.02, 0.07, 0.07, 0.03, 0.02, 0.01, 0.02,
             0.02, 0.015, 0.015, 0.015, 0.015]
    probs = [p / sum(probs) for p in probs]
    key = [3, 14, 15, 9, 26, 5, 11]
    fake_pages, ki = [], 0
    for pg in range(55):
        lines = []
        for li in range(11):
            if li == 0 or li == 10:
                runes = [rng.randrange(29) for _ in range(22)]
            else:
                core = []
                for _ in range(18):
                    p = rng.choices(range(29), weights=probs)[0]
                    core.append((p + key[ki % len(key)]) % 29)
                    ki += 1
                runes = [rng.randrange(29) for _ in range(2)] + core + [rng.randrange(29) for _ in range(2)]
            lines.append({"raw": "", "runes": runes, "words": [runes]})
        fake_pages.append({"page": pg, "lines": lines})
    raw_seq = [x for pg in fake_pages for ln in pg["lines"] for x in ln["runes"]]
    peeled_seq = [x for pg in fake_pages for ln in pg["lines"][1:-1] for x in ln["runes"][2:-2]]
    sr, sp = stats_stream(raw_seq), stats_stream(peeled_seq)
    passed = (sp["best_P"] == 7 and sp["best_P_z"] > 10.0 and sp["best_P_ioc"] > 0.05)
    return {"passed": passed, "raw_best_P": sr["best_P"], "raw_best_P_z": sr["best_P_z"],
            "peeled_best_P": sp["best_P"], "peeled_best_P_ioc": sp["best_P_ioc"], "peeled_best_P_z": sp["best_P_z"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "v2" / "onion_skin_results.json")
    args = ap.parse_args()
    pages = load_lp2_pages()
    ctrl = planted_control()
    results = {name: stats_stream(seq, words if words else None) for name, (seq, words) in extract_variants(pages).items()}
    out = {"n_pages": len(pages), "n_lines": sum(len(p["lines"]) for p in pages), "planted_control": ctrl, "variants": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Pages: {out['n_pages']}, Lines: {out['n_lines']}, Planted ctrl passed: {ctrl['passed']} (P={ctrl['peeled_best_P']}, z={ctrl['peeled_best_P_z']})")


if __name__ == "__main__":
    main()

"""Stage AO (75-scan visual overlay, M5 doublet alignment, Stage AK on visual sub-sections)
and Stage AP-2a (OutGuess 0.2 compilation verification and H-raw reproduction).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from lp2_attack import common

STAGE_ID = "stage_ao_ap_artifacts"
OUTGUESS_BIN = common.PROJECT_ROOT / "tools_bin" / "outguess"
SCAN_OVERLAY_PATH = common.RESULTS_DIR / "scan_overlay.json"

KEEP_DOUBLET = 0.19
NUM_RUNES = 29
AK_Z_THRESHOLD = 5.0
AK_MAX_PERIOD = 40
SEED = 3301


def _jpeg_markers_and_trailing(raw: bytes) -> tuple[dict[str, Any], int]:
    """Parse JPEG marker counts/comments and trailing bytes after the final EOI (0xFFD9)."""
    file_size = len(raw)
    eoi_pos = raw.rfind(b"\xff\xd9")
    trailing_bytes = max(0, file_size - (eoi_pos + 2)) if eoi_pos != -1 else 0

    markers: dict[str, int] = {}
    comments: list[str] = []
    pos = 0
    if len(raw) >= 2 and raw[:2] == b"\xff\xd8":
        pos = 2
        limit = eoi_pos if eoi_pos != -1 else len(raw)
        while pos + 1 < limit:
            if raw[pos] != 0xFF:
                pos += 1
                continue
            while pos < limit and raw[pos] == 0xFF:
                pos += 1
            if pos >= limit:
                break
            marker = raw[pos]
            pos += 1
            if marker == 0x00 or (0xD0 <= marker <= 0xD9):
                continue
            if marker == 0xDA:  # SOS starts entropy-coded scan data
                markers["SOS"] = markers.get("SOS", 0) + 1
                break
            if pos + 2 > limit:
                break
            seg_len = int.from_bytes(raw[pos : pos + 2], "big")
            name = f"0xFF{marker:02X}"
            if 0xE0 <= marker <= 0xEF:
                name = f"APP{marker - 0xE0}"
            elif marker == 0xFE:
                name = "COM"
                payload = raw[pos + 2 : min(limit, pos + seg_len)]
                comments.append(payload.decode("utf-8", errors="replace")[:120])
            elif marker in (0xC0, 0xC2):
                name = f"SOF{marker - 0xC0}"
            markers[name] = markers.get(name, 0) + 1
            if seg_len < 2:
                break
            pos += seg_len

    return {
        "file_size": file_size,
        "markers": markers,
        "comments": comments,
    }, int(trailing_bytes)


def _analyze_bgr_array(bgr: np.ndarray) -> tuple[float, list[dict[str, int | float]], list[dict[str, int | float]]]:
    """Detect red ink regions and compact dark dot blobs from a BGR image array."""
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)

    red_mask = ((r > 120) & ((r - np.maximum(g, b)) > 35)).astype(np.uint8)
    red_pixel_fraction = float(red_mask.mean())

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    dilated = cv2.dilate(red_mask, kernel)
    num_red, _, stats_red, cent_red = cv2.connectedComponentsWithStats(dilated)
    red_regions: list[dict[str, int | float]] = []
    for idx in range(1, num_red):
        x, y, w, h, area = (int(stats_red[idx, c]) for c in range(5))
        if area >= 400:
            red_regions.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "area": area,
                    "cx": round(float(cent_red[idx, 0]), 2),
                    "cy": round(float(cent_red[idx, 1]), 2),
                }
            )
    red_regions.sort(key=lambda d: (int(d["y"]), int(d["x"])))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark_mask = (gray < 70).astype(np.uint8)
    num_dark, _, stats_dark, cent_dark = cv2.connectedComponentsWithStats(dark_mask)
    dot_candidates: list[dict[str, int | float]] = []
    for idx in range(1, num_dark):
        x, y, w, h, area = (int(stats_dark[idx, c]) for c in range(5))
        if 600 <= area <= 15000 and w >= 25 and h >= 25:
            ar = max(w, h) / min(w, h)
            fill = area / (w * h)
            if ar <= 1.35 and fill >= 0.60:
                dot_candidates.append(
                    {
                        "cx": round(float(cent_dark[idx, 0]), 2),
                        "cy": round(float(cent_dark[idx, 1]), 2),
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "area": area,
                        "fill": round(float(fill), 3),
                    }
                )
    dot_candidates.sort(key=lambda d: (float(d["cy"]), float(d["cx"])))
    return red_pixel_fraction, red_regions, dot_candidates


def analyze_scan_image(path: Path | str) -> dict[str, Any]:
    """Analyze a single LP scan JPEG for red ink regions, black dots, metadata, and trailing bytes."""
    img_path = Path(path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Scan image not found: {img_path}")

    raw = img_path.read_bytes()
    jpeg_info, trailing_bytes = _jpeg_markers_and_trailing(raw)

    with Image.open(img_path) as im:
        width, height = im.size
        exif_count = len(im.getexif())
        dpi = im.info.get("dpi")
        jfif_ver = im.info.get("jfif_version")
        icc_bytes = len(im.info["icc_profile"]) if "icc_profile" in im.info else 0
        img_format = im.format

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"OpenCV failed to decode image: {img_path}")

    red_fraction, red_regions, dot_candidates = _analyze_bgr_array(bgr)

    jpeg_meta: dict[str, Any] = {
        "format": img_format,
        "file_size": jpeg_info["file_size"],
        "sha256_prefix": hashlib.sha256(raw).hexdigest()[:16],
        "exif_count": exif_count,
        "dpi": [float(dpi[0]), float(dpi[1])] if isinstance(dpi, tuple) and len(dpi) == 2 else None,
        "jfif_version": list(jfif_ver) if isinstance(jfif_ver, tuple) else jfif_ver,
        "icc_profile_bytes": icc_bytes,
        "markers": jpeg_info["markers"],
        "comments": jpeg_info["comments"],
    }

    return {
        "scan": img_path.stem,
        "image_size": [int(width), int(height)],
        "red_pixel_fraction": round(red_fraction, 6),
        "red_regions": red_regions,
        "dot_candidates": dot_candidates,
        "jpeg_meta": jpeg_meta,
        "trailing_bytes": trailing_bytes,
    }


def _scan_overlay_controls() -> dict[str, Any]:
    """Positive/negative controls for the visual detector using synthetic BGR canvases."""
    blank = np.full((200, 200, 3), 245, dtype=np.uint8)
    b_red, b_regs, b_dots = _analyze_bgr_array(blank)
    negative_passed = (b_red == 0.0 and len(b_regs) == 0 and len(b_dots) == 0)

    planted = blank.copy()
    cv2.rectangle(planted, (20, 20), (140, 50), (20, 20, 210), -1)  # BGR red bar
    cv2.circle(planted, (100, 130), 22, (15, 15, 15), -1)  # Black dot
    p_red, p_regs, p_dots = _analyze_bgr_array(planted)
    positive_passed = (p_red > 0.05 and len(p_regs) >= 1 and len(p_dots) == 1)

    return {
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "planted_red_fraction": round(p_red, 5),
        "planted_dots": len(p_dots),
        "blank_red_fraction": round(b_red, 5),
        "blank_dots": len(b_dots),
    }


def _inspect_alternate_scans() -> dict[str, dict[str, Any]]:
    """Inspect upstream/data/alternate_scans/diff/DIFF_*.png and enhanced/*.jpg."""
    alt_root = common.UPSTREAM_DIR / "data" / "alternate_scans"
    diff_info: dict[str, dict[str, Any]] = {}
    diff_dir = alt_root / "diff"
    if diff_dir.is_dir():
        for diff_path in sorted(diff_dir.glob("DIFF_*.png")):
            stem_num = diff_path.stem.split("_")[-1].zfill(2)
            img = cv2.imread(str(diff_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            nonzero_frac = float((img > 10).any(axis=2).mean())
            mean_abs = float(img.mean())
            diff_info[stem_num] = {
                "file": diff_path.name,
                "size": [int(img.shape[1]), int(img.shape[0])],
                "nonzero_fraction": round(nonzero_frac, 6),
                "mean_intensity": round(mean_abs, 3),
            }

    enhanced_files = sorted(p.name for p in (alt_root / "enhanced").glob("*")) if (alt_root / "enhanced").is_dir() else []
    return {"diff_by_scan": diff_info, "enhanced_files": enhanced_files}


def _build_overlay(alt_diffs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Run analyze_scan_image across all 75 scans (00.jpg..74.jpg)."""
    overlay: dict[str, dict[str, Any]] = {}
    for scan_num in range(75):
        key = f"{scan_num:02d}"
        img_path = common.UPSTREAM_DIR / "pages" / f"page_{key}" / "images" / f"{key}.jpg"
        entry = analyze_scan_image(img_path)
        if key in alt_diffs:
            entry["alternate_diff"] = alt_diffs[key]
        overlay[key] = entry
    return overlay


def _apply_anti_doublet(stream: np.ndarray, seg_sizes: Sequence[int], rng: random.Random) -> np.ndarray:
    """Apply Stage Z's anti-doublet re-key rule (keep=0.19) independently per segment."""
    out = stream.tolist()
    offset = 0
    for size in seg_sizes:
        for i in range(offset + 1, offset + size):
            if out[i] == out[i - 1] and rng.random() >= KEEP_DOUBLET:
                out[i] = (out[i] + rng.randrange(1, NUM_RUNES)) % NUM_RUNES
        offset += size
    return np.array(out, dtype=np.int64)


def _evaluate_m5_alignment(
    ctx: dict[str, Any],
    overlay: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Check M5 hypothesis: do LP2 doublet survivors align with visual marks (red ink / dots)?"""
    corpus = ctx["corpus"]
    units = corpus.rune_units()
    all_runes = np.array(units["rune"], dtype=np.int64)
    all_segs = np.array(units["segment"], dtype=np.int64)
    all_pages = np.array(units["page"], dtype=np.int64)

    lp2_mask = np.isin(all_segs, common.ALL_LP2_SEGMENTS)
    lp2_runes = all_runes[lp2_mask]
    lp2_segs = all_segs[lp2_mask]
    lp2_pages = all_pages[lp2_mask]

    same_seg = lp2_segs[1:] == lp2_segs[:-1]
    survivor_idx = np.flatnonzero(same_seg & (lp2_runes[1:] == lp2_runes[:-1])) + 1
    survivor_pages = lp2_pages[survivor_idx]

    red_scans = {
        int(k)
        for k, v in overlay.items()
        if 17 <= int(k) <= 72 and v["red_pixel_fraction"] >= 0.002 and len(v["red_regions"]) >= 1
    }
    dollar_scans = {p.scan for p in corpus.pages if 17 <= p.scan <= 72 and "$" in p.raw}
    subsection_only_scans = sorted(red_scans - dollar_scans)
    dot_scans = sorted(
        int(k) for k, v in overlay.items() if 17 <= int(k) <= 72 and len(v["dot_candidates"]) >= 3
    )

    n_adj = int(same_seg.sum())
    n_surv = int(len(survivor_idx))

    def _enrich_stats(mask_pages: set[int]) -> dict[str, Any]:
        in_set_adj = np.isin(lp2_pages[1:][same_seg], list(mask_pages))
        p_exp = float(in_set_adj.mean()) if len(in_set_adj) else 0.0
        obs = int(np.isin(survivor_pages, list(mask_pages)).sum())
        exp = p_exp * n_surv
        sd = math.sqrt(n_surv * p_exp * (1.0 - p_exp)) if 0.0 < p_exp < 1.0 else 0.0
        z = (obs - exp) / sd if sd > 0 else 0.0
        return {
            "scans": sorted(mask_pages),
            "observed_survivors": obs,
            "expected_survivors": round(exp, 2),
            "enrichment_ratio": round(obs / exp, 3) if exp > 0 else 0.0,
            "z_score": round(z, 3),
        }

    red_stats = _enrich_stats(red_scans)
    sub_stats = _enrich_stats(set(subsection_only_scans))
    dot_stats = _enrich_stats(set(dot_scans))

    # Controls for M5 alignment detector
    in_red_adj = np.isin(lp2_pages[1:][same_seg], list(red_scans))
    p_red = float(in_red_adj.mean())
    rng = np.random.default_rng(SEED + 1)
    # Positive control: 80% of survivors planted on red-marked scans
    pos_in_red = int(rng.binomial(n_surv, 0.80))
    sd_red = math.sqrt(n_surv * p_red * (1.0 - p_red))
    pos_z = (pos_in_red - n_surv * p_red) / sd_red
    # Negative control: uniform draw matching background fraction
    neg_in_red = int(rng.binomial(n_surv, p_red))
    neg_z = (neg_in_red - n_surv * p_red) / sd_red

    return {
        "total_adjacent_pairs": n_adj,
        "total_doublet_survivors": n_surv,
        "red_marked_scans": red_stats,
        "subsection_only_red_scans": sub_stats,
        "dot_scans": dot_stats,
        "m5_fires": abs(red_stats["z_score"]) >= 3.0 or abs(sub_stats["z_score"]) >= 3.0,
        "controls": {
            "positive_z": round(pos_z, 3),
            "positive_passed": pos_z >= 5.0,
            "negative_z": round(neg_z, 3),
            "negative_passed": abs(neg_z) < 4.0,
        },
    }


def _ak_coincidences(runes: np.ndarray, unit_ids: np.ndarray, max_period: int) -> np.ndarray:
    """Compute Stage AK K_u = sum C(n, 2) for unit_ids x (i mod L) across L = 1..max_period."""
    idx = np.arange(len(runes), dtype=np.int64)
    ks = np.empty(max_period, dtype=np.float64)
    for period in range(1, max_period + 1):
        codes = unit_ids * period + (idx % period)
        counts = np.bincount(codes * NUM_RUNES + runes)
        ks[period - 1] = float((counts * (counts - 1) // 2).sum())
    return ks


def _run_subsection_ak_test(
    ctx: dict[str, Any],
    overlay: dict[str, dict[str, Any]],
    quick: bool,
) -> dict[str, Any]:
    """Run Stage AK label coincidence test using visual red-ink sub-sections as unit labels."""
    corpus = ctx["corpus"]
    units = corpus.rune_units()
    all_runes = np.array(units["rune"], dtype=np.int64)
    all_segs = np.array(units["segment"], dtype=np.int64)
    all_pages = np.array(units["page"], dtype=np.int64)

    lp2_mask = np.isin(all_segs, common.TESTABLE_SEGMENTS)
    runes = all_runes[lp2_mask]
    segs = all_segs[lp2_mask]
    pages = all_pages[lp2_mask]

    red_scans = {
        int(k)
        for k, v in overlay.items()
        if 17 <= int(k) <= 72 and v["red_pixel_fraction"] >= 0.002 and len(v["red_regions"]) >= 1
    }

    # Build visual sub-section IDs: split at segment changes AND whenever entering a new red-marked scan
    sub_ids = np.zeros(len(runes), dtype=np.int64)
    cur_sub = 0
    for i in range(1, len(runes)):
        if segs[i] != segs[i - 1] or (pages[i] != pages[i - 1] and int(pages[i]) in red_scans):
            cur_sub += 1
        sub_ids[i] = cur_sub
    n_subsections = int(cur_sub + 1)

    seg_sizes: list[int] = []
    for seg in common.TESTABLE_SEGMENTS:
        seg_sizes.append(int((segs == seg).sum()))

    freq = np.bincount(runes, minlength=NUM_RUNES) / len(runes)
    n_null = 50 if quick else 200
    np_rng = np.random.default_rng(SEED + 2)
    py_rng = random.Random(SEED + 3)

    null_k = np.empty((n_null, AK_MAX_PERIOD), dtype=np.float64)
    for s in range(n_null):
        raw_null = np_rng.choice(NUM_RUNES, size=len(runes), p=freq)
        stream = _apply_anti_doublet(raw_null, seg_sizes, py_rng)
        null_k[s] = _ak_coincidences(stream, sub_ids, AK_MAX_PERIOD)

    mu = null_k.mean(axis=0)
    sd = null_k.std(axis=0, ddof=1)
    null_max = null_k.max(axis=0)

    # Planted positive control: LP1 plaintext words enciphered with a distinct period-7 key per visual subsection
    plain_pool = ctx["plain_words"]
    plain_runes: list[int] = []
    while len(plain_runes) < len(runes):
        plain_runes.extend(plain_pool[py_rng.randrange(len(plain_pool))])
    plain_arr = np.array(plain_runes[: len(runes)], dtype=np.int64)

    pos_keys = np_rng.integers(0, NUM_RUNES, size=(n_subsections, 7))
    pos_raw = (plain_arr + pos_keys[sub_ids, np.arange(len(runes)) % 7]) % NUM_RUNES
    pos_stream = _apply_anti_doublet(pos_raw, seg_sizes, py_rng)
    pos_k = _ak_coincidences(pos_stream, sub_ids, AK_MAX_PERIOD)
    pos_z = (pos_k - mu) / np.where(sd > 0, sd, 1.0)
    pos_l7_z = float(pos_z[6])
    pos_passed = bool(pos_l7_z >= AK_Z_THRESHOLD and pos_k[6] > null_max[6])

    # Negative control: synthetic English enciphered with flat OTP key + anti-doublet rule
    neg_raw = (plain_arr + np_rng.integers(0, NUM_RUNES, size=len(runes))) % NUM_RUNES
    neg_stream = _apply_anti_doublet(neg_raw, seg_sizes, py_rng)
    neg_k = _ak_coincidences(neg_stream, sub_ids, AK_MAX_PERIOD)
    neg_z = (neg_k - mu) / np.where(sd > 0, sd, 1.0)
    neg_max_z = float(np.max(neg_z))
    neg_passed = bool(not np.any((neg_z >= AK_Z_THRESHOLD) & (neg_k > null_max)))

    # Score real LP2
    lp2_k = _ak_coincidences(runes, sub_ids, AK_MAX_PERIOD)
    lp2_z = (lp2_k - mu) / np.where(sd > 0, sd, 1.0)
    fires_mask = (lp2_z >= AK_Z_THRESHOLD) & (lp2_k > null_max)
    best_idx = int(np.argmax(lp2_z))

    return {
        "subsection_count": n_subsections,
        "periods_tested": AK_MAX_PERIOD,
        "null_draws": n_null,
        "red_scans_used": sorted(red_scans),
        "best_period": best_idx + 1,
        "best_z": round(float(lp2_z[best_idx]), 3),
        "max_k": int(lp2_k[best_idx]),
        "firing_periods": [int(i + 1) for i in np.flatnonzero(fires_mask)],
        "controls": {
            "positive_passed": pos_passed,
            "positive_l7_z": round(pos_l7_z, 3),
            "negative_passed": neg_passed,
            "negative_max_z": round(neg_max_z, 3),
        },
    }


def _run_outguess_reproduction() -> dict[str, Any]:
    """Verify compiled OutGuess binary via round-trip control and run `outguess -r` on all 75 scans."""
    if not OUTGUESS_BIN.is_file() or not os.access(OUTGUESS_BIN, os.X_OK):
        raise RuntimeError(f"Compiled outguess binary missing or not executable: {OUTGUESS_BIN}")

    og_dir = common.UPSTREAM_DIR / "data" / "outguess"
    ref_files = {
        p.name: {
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(og_dir.iterdir())
        if p.is_file()
    }
    page_refs = {name: meta for name, meta in ref_files.items() if name.startswith("page_")}

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # Positive round-trip embed/extract control
        ctrl_payload = b"CICADA3301_STAGE_AP2A_ROUNDTRIP_CONTROL_VECTOR_2026"
        ctrl_in = tmp_dir / "ctrl_in.bin"
        ctrl_jpg = tmp_dir / "ctrl_stego.jpg"
        ctrl_out = tmp_dir / "ctrl_out.bin"
        ctrl_in.write_bytes(ctrl_payload)

        cover_jpg = common.UPSTREAM_DIR / "pages" / "page_00" / "images" / "00.jpg"
        r_embed = subprocess.run(
            [str(OUTGUESS_BIN), "-k", "lp2_control_key", "-d", str(ctrl_in), str(cover_jpg), str(ctrl_jpg)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        r_extract = subprocess.run(
            [str(OUTGUESS_BIN), "-k", "lp2_control_key", "-r", str(ctrl_jpg), str(ctrl_out)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        extracted_ctrl = ctrl_out.read_bytes() if ctrl_out.is_file() else b""
        control_match = (
            r_embed.returncode == 0
            and r_extract.returncode == 0
            and hashlib.sha256(extracted_ctrl).hexdigest() == hashlib.sha256(ctrl_payload).hexdigest()
        )

        # Negative control: default-key extraction on blank synthetic JPEG produces no valid match
        neg_jpg = tmp_dir / "neg_blank.jpg"
        Image.new("RGB", (128, 128), color=(240, 240, 240)).save(neg_jpg, format="JPEG", quality=92)
        neg_out = tmp_dir / "neg_out.bin"
        subprocess.run([str(OUTGUESS_BIN), "-r", str(neg_jpg), str(neg_out)], capture_output=True, timeout=15)
        neg_bytes = neg_out.read_bytes() if neg_out.is_file() else b""
        neg_sha = hashlib.sha256(neg_bytes).hexdigest() if neg_bytes else ""
        negative_passed = neg_sha not in {m["sha256"] for m in ref_files.values()}

        def _extract_one(scan_num: int) -> tuple[str, dict[str, Any]]:
            key = f"{scan_num:02d}"
            scan_jpg = common.UPSTREAM_DIR / "pages" / f"page_{key}" / "images" / f"{key}.jpg"
            out_bin = tmp_dir / f"ext_{key}.bin"
            proc = subprocess.run(
                [str(OUTGUESS_BIN), "-r", str(scan_jpg), str(out_bin)],
                capture_output=True,
                timeout=30,
            )
            data = out_bin.read_bytes() if out_bin.is_file() else b""
            sha = hashlib.sha256(data).hexdigest() if data else None
            matched_refs = [name for name, meta in ref_files.items() if sha and meta["sha256"] == sha]
            return key, {
                "returncode": proc.returncode,
                "extracted_bytes": len(data),
                "sha256": sha,
                "matched_refs": matched_refs,
            }

        per_scan: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for key, info in pool.map(_extract_one, range(75)):
                per_scan[key] = info

    matched_page_refs: dict[str, dict[str, Any]] = {}
    for scan_key, info in per_scan.items():
        for ref_name in info["matched_refs"]:
            if ref_name in page_refs:
                matched_page_refs[ref_name] = {
                    "scan": scan_key,
                    "bytes": info["extracted_bytes"],
                    "sha256": info["sha256"],
                }

    if len(matched_page_refs) == len(page_refs) and len(page_refs) > 0:
        h_raw_verdict = "CONFIRMED_H_RAW"
    elif len(matched_page_refs) > 0:
        h_raw_verdict = "PARTIAL_MATCH"
    else:
        h_raw_verdict = "NON_DEFAULT_OR_EMBEDDED"

    nonempty_scans = [k for k, v in per_scan.items() if v["extracted_bytes"] > 0]
    return {
        "binary_path": str(OUTGUESS_BIN.relative_to(common.PROJECT_ROOT)) if OUTGUESS_BIN.is_relative_to(common.PROJECT_ROOT) else str(OUTGUESS_BIN),
        "control_match": control_match,
        "negative_control_passed": negative_passed,
        "all_scans_checked": len(per_scan),
        "nonempty_extractions": len(nonempty_scans),
        "reference_page_count": len(page_refs),
        "matched_page_references": matched_page_refs,
        "h_raw_verdict": h_raw_verdict,
        "per_scan_summary": per_scan,
    }


def run(quick: bool = False) -> dict[str, Any]:
    """Run Stage AO (75-scan overlay, M5, subsection AK) and Stage AP-2a (OutGuess)."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()

    overlay_ctrl = _scan_overlay_controls()
    alt_info = _inspect_alternate_scans()
    overlay = _build_overlay(alt_info["diff_by_scan"])

    common.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SCAN_OVERLAY_PATH.write_text(
        json.dumps(overlay, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    m5_res = _evaluate_m5_alignment(ctx, overlay)
    ak_res = _run_subsection_ak_test(ctx, overlay, quick=quick)
    og_res = _run_outguess_reproduction()

    # Check scan 32 red & scans 40/50 dots on live scans as well
    live_ao_ok = (
        len(overlay) == 75
        and overlay["32"]["red_pixel_fraction"] > 0.0
        and len(overlay["32"]["red_regions"]) >= 1
        and len(overlay["40"]["dot_candidates"]) >= 1
        and len(overlay["50"]["dot_candidates"]) >= 1
    )

    positive_passed = bool(
        overlay_ctrl["positive_passed"]
        and live_ao_ok
        and m5_res["controls"]["positive_passed"]
        and ak_res["controls"]["positive_passed"]
        and og_res["control_match"]
    )
    negative_passed = bool(
        overlay_ctrl["negative_passed"]
        and m5_res["controls"]["negative_passed"]
        and ak_res["controls"]["negative_passed"]
        and og_res["negative_control_passed"]
    )
    controls_valid = positive_passed and negative_passed

    hits: list[dict[str, Any]] = []
    if ak_res["firing_periods"]:
        hits.append({"source": "subsection_ak_test", "periods": ak_res["firing_periods"], "best_z": ak_res["best_z"]})

    elapsed = round(time.perf_counter() - t0, 3)
    trials = len(overlay) + og_res["all_scans_checked"] + ak_res["periods_tested"] + 3

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "COMPLETED" if controls_valid else "FAILED",
        "controls": {
            "valid": controls_valid,
            "positive_passed": positive_passed,
            "negative_passed": negative_passed,
            "details": {
                "overlay_controls": overlay_ctrl,
                "live_scan_32_40_50_ok": live_ao_ok,
                "m5_controls": m5_res["controls"],
                "subsection_ak_controls": ak_res["controls"],
                "outguess_roundtrip_control": og_res["control_match"],
                "outguess_negative_control": og_res["negative_control_passed"],
            },
        },
        "trials": trials,
        "best_score": float(ak_res["best_z"]),
        "threshold": AK_Z_THRESHOLD,
        "hits": hits,
        "findings": {
            "overlay_scan_count": len(overlay),
            "scan_overlay_path": str(SCAN_OVERLAY_PATH.relative_to(common.PROJECT_ROOT)) if SCAN_OVERLAY_PATH.is_relative_to(common.PROJECT_ROOT) else str(SCAN_OVERLAY_PATH),
            "red_scans": [k for k, v in overlay.items() if v["red_pixel_fraction"] >= 0.002],
            "dot_scans": {k: len(v["dot_candidates"]) for k, v in overlay.items() if v["dot_candidates"]},
            "trailing_byte_scans": {k: v["trailing_bytes"] for k, v in overlay.items() if v["trailing_bytes"] > 0},
            "alternate_scan_diffs": {
                "diff_count": len(alt_info["diff_by_scan"]),
                "enhanced_count": len(alt_info["enhanced_files"]),
                "enhanced_files": alt_info["enhanced_files"],
            },
            "m5_alignment": m5_res,
            "subsection_ak_test": ak_res,
            "outguess_reproduction": og_res,
        },
        "elapsed_sec": elapsed,
    }

    common.write_report(STAGE_ID, report)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use fewer null draws for fast smoke testing")
    args = parser.parse_args()
    res = run(quick=args.quick)
    print(json.dumps({k: v for k, v in res.items() if k != "findings"}, indent=2))

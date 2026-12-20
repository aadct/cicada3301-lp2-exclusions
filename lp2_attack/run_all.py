"""Unified pipeline runner, cross-stage verifier, and summary aggregator (T8)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import common

if common.UPSTREAM_DIR.is_dir() and str(common.UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(common.UPSTREAM_DIR))

from tools.lpcore import gematria as lp_gematria  # noqa: E402

STAGE_IDS: tuple[str, ...] = (
    "stage_al_lfsr",
    "stage_am_an_stats",
    "stage_ao_ap_artifacts",
    "stage_as_grid_hash",
    "stage_aq_ar_streams",
    "stage_at_hints_prng",
)

_STAGE_ALIASES: dict[str, str] = {
    "al": "stage_al_lfsr",
    "stage_al": "stage_al_lfsr",
    "stage_al_lfsr": "stage_al_lfsr",
    "am": "stage_am_an_stats",
    "an": "stage_am_an_stats",
    "stage_am": "stage_am_an_stats",
    "stage_an": "stage_am_an_stats",
    "stage_am_an_stats": "stage_am_an_stats",
    "ao": "stage_ao_ap_artifacts",
    "ap": "stage_ao_ap_artifacts",
    "stage_ao": "stage_ao_ap_artifacts",
    "stage_ap": "stage_ao_ap_artifacts",
    "stage_ao_ap_artifacts": "stage_ao_ap_artifacts",
    "as": "stage_as_grid_hash",
    "stage_as": "stage_as_grid_hash",
    "stage_as_grid_hash": "stage_as_grid_hash",
    "aq": "stage_aq_ar_streams",
    "ar": "stage_aq_ar_streams",
    "stage_aq": "stage_aq_ar_streams",
    "stage_ar": "stage_aq_ar_streams",
    "stage_aq_ar_streams": "stage_aq_ar_streams",
    "at": "stage_at_hints_prng",
    "stage_at": "stage_at_hints_prng",
    "stage_at_hints_prng": "stage_at_hints_prng",
}


def _build_lp1_bigram_llr_table(plain_words: Sequence[Sequence[int]]) -> list[list[float]]:
    """Build Laplace-smoothed log(P_LP1(next|prev) / (1/29)) bigram matrix from solved LP1 words."""
    n = lp_gematria.N
    counts = [[0.5] * n for _ in range(n)]
    for word in plain_words:
        for i in range(len(word) - 1):
            a, b = word[i], word[i + 1]
            if 0 <= a < n and 0 <= b < n:
                counts[a][b] += 1.0

    log_uniform = math.log(1.0 / n)
    llr_table: list[list[float]] = []
    for row in counts:
        row_sum = sum(row)
        llr_table.append([math.log(c / row_sum) - log_uniform for c in row])
    return llr_table


def _score_rune_bigram_llr(runes: Sequence[int], llr_table: list[list[float]]) -> float | None:
    """Return mean per-transition bigram log-likelihood ratio against uniform 1/29."""
    if len(runes) < 2:
        return None
    n = lp_gematria.N
    total = 0.0
    pairs = 0
    for i in range(len(runes) - 1):
        a, b = runes[i], runes[i + 1]
        if 0 <= a < n and 0 <= b < n:
            total += llr_table[a][b]
            pairs += 1
    return (total / pairs) if pairs > 0 else None


def _build_lp1_latin_bigram_tables(
    plain_words: Sequence[Sequence[int]],
    alpha: float = 15.0,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build LP1-derived 26-letter Runeglish bigram LLR tables vs uniform (1/26) and LP1 unigrams."""
    stream = "".join(lp_gematria.indices_to_latin(w) for w in plain_words)
    uni = [1.0] * 26
    for ch in stream:
        idx = ord(ch) - 65
        if 0 <= idx < 26:
            uni[idx] += 1.0
    uni_tot = sum(uni)
    uni_p = [u / uni_tot for u in uni]

    counts = [[0.0] * 26 for _ in range(26)]
    for i in range(len(stream) - 1):
        a = ord(stream[i]) - 65
        b = ord(stream[i + 1]) - 65
        if 0 <= a < 26 and 0 <= b < 26:
            counts[a][b] += 1.0

    log_uniform = math.log(1.0 / 26.0)
    llr_uniform: list[list[float]] = []
    llr_unigram: list[list[float]] = []
    for a in range(26):
        row_tot = sum(counts[a])
        row_u26: list[float] = []
        row_uni: list[float] = []
        for b in range(26):
            p_laplace = (counts[a][b] + 0.5) / (row_tot + 13.0)
            row_u26.append(math.log(p_laplace) - log_uniform)
            p_dirichlet = (counts[a][b] + alpha * uni_p[b]) / (row_tot + alpha)
            row_uni.append(math.log(p_dirichlet / uni_p[b]))
        llr_uniform.append(row_u26)
        llr_unigram.append(row_uni)
    return llr_uniform, llr_unigram


def _normalize_runeglish_letters(text: str) -> list[int]:
    """Map uppercase Latin letters into the 26-letter Runeglish alphabet indices (0..25)."""
    letters = "".join(ch for ch in text.upper() if "A" <= ch <= "Z")
    letters = (
        letters.replace("QU", "CW")
        .replace("Q", "C")
        .replace("K", "C")
        .replace("V", "U")
        .replace("Z", "S")
    )
    return [ord(ch) - 65 for ch in letters]


def _score_latin_bigram_llr(
    text: str,
    llr_uniform: list[list[float]],
    llr_unigram: list[list[float]],
) -> tuple[float | None, float | None]:
    """Return mean per-transition (LLR vs 1/26, LLR vs LP1 unigrams) over Latin letters."""
    seq = _normalize_runeglish_letters(text)
    if len(seq) < 2:
        return None, None
    tot_26 = 0.0
    tot_uni = 0.0
    pairs = len(seq) - 1
    for i in range(pairs):
        a, b = seq[i], seq[i + 1]
        tot_26 += llr_uniform[a][b]
        tot_uni += llr_unigram[a][b]
    return tot_26 / pairs, tot_uni / pairs


_ALLOWED_TEXT_PUNCT = frozenset(" \t\n\r.,;:!?'\"()-/")


def _check_clean_text(text: str, raw_bytes: bytes | None = None) -> tuple[bool, dict[str, Any]]:
    """Verify that candidate text/bytes represent clean printable text rather than binary garbage."""
    if raw_bytes is not None:
        if not raw_bytes:
            return False, {"reason": "empty_bytes"}
        sample_b = raw_bytes[:2048]
        ctrl_bytes = sum(1 for b in sample_b if (b < 32 and b not in (9, 10, 13)) or b == 127)
        if ctrl_bytes > 0:
            return False, {"reason": "control_bytes", "control_bytes": ctrl_bytes}

    sample = text[:2048]
    if not sample:
        return False, {"reason": "empty_text"}
    replacement_chars = sample.count("\ufffd")
    if replacement_chars > 0:
        return False, {"reason": "invalid_utf8", "replacement_chars": replacement_chars}

    n = len(sample)
    printable_frac = sum(1 for ch in sample if ch.isprintable() or ch in "\t\n\r") / n
    alpha_count = sum(1 for ch in sample if "A" <= ch.upper() <= "Z")
    alpha_frac = alpha_count / n
    weird_count = sum(
        1
        for ch in sample
        if not ("A" <= ch.upper() <= "Z" or "0" <= ch <= "9" or ch in _ALLOWED_TEXT_PUNCT)
    )
    weird_frac = weird_count / n

    clean = (
        printable_frac >= 0.95
        and alpha_count >= 12
        and alpha_frac >= 0.55
        and weird_frac <= 0.05
    )
    return clean, {
        "printable_fraction": round(printable_frac, 4),
        "alpha_count": alpha_count,
        "alpha_fraction": round(alpha_frac, 4),
        "weird_fraction": round(weird_frac, 4),
    }


def _decode_runes_sequence(cipher: Sequence[int], key: Sequence[int], mode: str) -> list[int]:
    """Decode rune indices `cipher` using cyclic `key` in `mode` (`sub`, `add`, `beaufort`)."""
    n = lp_gematria.N
    klen = len(key)
    if mode == "sub":
        return [(int(c) - int(key[i % klen])) % n for i, c in enumerate(cipher)]
    if mode == "add":
        return [(int(c) + int(key[i % klen])) % n for i, c in enumerate(cipher)]
    if mode == "beaufort":
        return [(int(key[i % klen]) - int(c)) % n for i, c in enumerate(cipher)]
    raise ValueError(f"Unsupported decode mode: {mode!r}")


def _make_failed_hit_result(
    hit: dict[str, Any],
    stage_id: str,
    preview: str,
    error: str,
) -> dict[str, Any]:
    result = dict(hit)
    result["stage"] = stage_id
    result["preview"] = preview[:240]
    result["english_verification"] = {
        "word_count": 0,
        "matched_words": 0,
        "match_fraction": 0.0,
        "matched_chars": 0,
        "total_chars": 0,
        "char_fraction": 0.0,
        "matched_list": [],
    }
    result["verification_error"] = error
    result["verified"] = False
    return result


def verify_candidate_hit(
    hit: dict[str, Any],
    stage_id: str,
    ctx: dict[str, Any],
    bigram_table: list[list[float]] | None = None,
    latin_tables: tuple[list[list[float]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Independently decode a stage candidate hit and score it against wordlist.txt + LP1 bigrams."""
    if bigram_table is None:
        bigram_table = _build_lp1_bigram_llr_table(ctx["plain_words"])
    if latin_tables is None:
        latin_tables = _build_lp1_latin_bigram_tables(ctx["plain_words"])
    lat_llr_26, lat_llr_uni = latin_tables

    mode = str(hit.get("mode", "sub"))
    cipher = hit.get("cipher") if hit.get("cipher") is not None else hit.get("cipher_runes")
    key = hit.get("key") if hit.get("key") is not None else hit.get("key_runes")
    decoded_runes = hit.get("decoded_runes")

    preview = ""
    runes_for_bigram: list[int] | None = None
    raw_bytes: bytes | None = None

    if (
        isinstance(cipher, Sequence)
        and not isinstance(cipher, (str, bytes))
        and isinstance(key, Sequence)
        and not isinstance(key, (str, bytes))
        and len(cipher) > 0
        and len(key) > 0
    ):
        try:
            cipher_ints = [int(x) for x in cipher if not isinstance(x, bool)]
            key_ints = [int(x) for x in key if not isinstance(x, bool)]
            if len(cipher_ints) != len(cipher) or len(key_ints) != len(key):
                raise TypeError("cipher and key entries must be integers")
            preview = common.decode_preview(cipher_ints, key_ints, mode=mode)
            runes_for_bigram = _decode_runes_sequence(cipher_ints, key_ints, mode)
        except (ValueError, TypeError) as exc:
            return _make_failed_hit_result(hit, stage_id, "", f"Invalid cipher/key/mode: {exc}")
    elif isinstance(decoded_runes, Sequence) and not isinstance(decoded_runes, (str, bytes)) and len(decoded_runes) > 0:
        try:
            rune_ints = [int(r) for r in decoded_runes if not isinstance(r, bool)]
            if len(rune_ints) != len(decoded_runes):
                raise TypeError("decoded_runes entries must be integers")
            runes_for_bigram = [r % lp_gematria.N for r in rune_ints]
            preview = lp_gematria.indices_to_latin(runes_for_bigram)
        except (ValueError, TypeError) as exc:
            return _make_failed_hit_result(hit, stage_id, "", f"Invalid decoded_runes: {exc}")
    elif hit.get("raw_bytes_hex") is not None:
        raw_hex = hit["raw_bytes_hex"]
        if not isinstance(raw_hex, str):
            return _make_failed_hit_result(hit, stage_id, "", "raw_bytes_hex must be a hex string")
        try:
            raw_bytes = bytes.fromhex(raw_hex)
        except ValueError as exc:
            return _make_failed_hit_result(hit, stage_id, "", f"Invalid raw_bytes_hex: {exc}")
        preview = raw_bytes[:2048].decode("utf-8", errors="replace")
    else:
        raw_preview = hit.get("preview") or hit.get("latin") or hit.get("plaintext") or ""
        preview = raw_preview if isinstance(raw_preview, str) else str(raw_preview)

    text_clean_ok, text_quality = _check_clean_text(preview, raw_bytes=raw_bytes)
    word_score = common.score_english_words(preview, ctx["wordlist"])

    tokens = common._WORD_RE.findall(preview.upper())
    matched_ge3 = [w for w in tokens if len(w) >= 3 and common._in_wordlist(w, ctx["wordlist"])]
    matched_ge3_words = len(matched_ge3)
    matched_ge3_chars = sum(len(w) for w in matched_ge3)
    total_chars = int(word_score["total_chars"])
    ge3_char_fraction = (matched_ge3_chars / total_chars) if total_chars > 0 else 0.0

    word_score["matched_ge3_words"] = matched_ge3_words
    word_score["ge3_char_fraction"] = round(ge3_char_fraction, 4)

    dp4 = 0.0
    if word_score["word_count"] == 1 and len(tokens[0]) >= 12:
        dp4 = common._dp_unspaced_coverage(tokens[0], ctx["wordlist"], min_len=4)
        word_score["unspaced_min4_char_fraction"] = round(dp4, 4)

    rune_bigram_llr = _score_rune_bigram_llr(runes_for_bigram, bigram_table) if runes_for_bigram else None
    latin_llr_26, latin_llr_uni = _score_latin_bigram_llr(preview, lat_llr_26, lat_llr_uni)

    rune_bigram_ok = True if rune_bigram_llr is None else rune_bigram_llr > 0.0
    spaced_bigram_ok = (
        latin_llr_26 is not None
        and latin_llr_uni is not None
        and latin_llr_26 > 0.0
        and latin_llr_uni > 0.0
        and rune_bigram_ok
    )
    unspaced_bigram_ok = (
        latin_llr_26 is not None
        and latin_llr_uni is not None
        and latin_llr_26 > 0.0
        and latin_llr_uni >= 0.10
        and rune_bigram_ok
    )

    spaced_ok = (
        word_score["word_count"] >= 3
        and matched_ge3_words >= 3
        and ge3_char_fraction >= 0.45
        and word_score["match_fraction"] >= 0.40
        and word_score["char_fraction"] >= 0.40
    )
    unspaced_ok = (
        word_score["word_count"] == 1
        and total_chars >= 12
        and float(word_score.get("unspaced_char_fraction", 0.0)) >= 0.50
        and dp4 >= 0.45
    )

    verified = bool(
        preview.strip()
        and text_clean_ok
        and ((spaced_ok and spaced_bigram_ok) or (unspaced_ok and unspaced_bigram_ok))
    )

    result = dict(hit)
    result["stage"] = stage_id
    result["preview"] = preview[:240]
    result["english_verification"] = word_score
    result["text_quality"] = text_quality
    if rune_bigram_llr is not None:
        result["bigram_llr_per_rune"] = round(rune_bigram_llr, 4)
    if latin_llr_26 is not None:
        result["latin_bigram_llr"] = round(latin_llr_26, 4)
    if latin_llr_uni is not None:
        result["latin_unigram_adj_llr"] = round(latin_llr_uni, 4)
    result["verified"] = verified
    return result


def verify_stage_report(stage_id: str, report: dict[str, Any]) -> dict[str, Any]:
    """Validate stage report schema and control flags, returning normalized verification metadata."""
    common.validate_report_schema(report)
    if report["stage"] != stage_id:
        raise ValueError(f"Report stage mismatch: expected {stage_id!r}, got {report['stage']!r}")

    controls = report["controls"]
    controls_valid = bool(controls.get("valid", False))
    positive_passed = bool(controls.get("positive_passed", controls_valid))
    negative_passed = bool(controls.get("negative_passed", controls_valid))
    all_ok = controls_valid and positive_passed and negative_passed and report["status"] != "FAILED"

    return {
        "controls_valid": all_ok,
        "positive_passed": positive_passed,
        "negative_passed": negative_passed,
        "status": report["status"],
    }


def _summarize_stage_highlight(stage_id: str, report: dict[str, Any]) -> str:
    """Build a compact factual highlight string for one stage report."""
    f = report.get("findings") or {}
    if stage_id == "stage_al_lfsr":
        sections = f.get("sections_tested") or []
        return (
            f"orders 1-3 ({f.get('total_tap_vectors', 0)} taps x {len(sections)} sections), "
            f"fire={f.get('fire_count', 0)}, exclude={f.get('exclude_count', 0)}, "
            f"inconclusive={f.get('inconclusive_count', 0)}, best_max_log_lr={report.get('best_score')}"
        )
    if stage_id == "stage_am_an_stats":
        am = f.get("stage_am") or {}
        an = f.get("stage_an") or {}
        m4 = an.get("null_m4_simulation") or {}
        raw_min_p = am.get("min_p")
        min_p_str = round(float(raw_min_p), 4) if isinstance(raw_min_p, (int, float)) and not isinstance(raw_min_p, bool) else None
        return (
            f"AM max_z={am.get('max_z')} (min_p={min_p_str}), "
            f"AN LP2 mean_word_len={an.get('lp2_mean_word_len')} vs LP1 {an.get('lp1_mean_word_len')}, "
            f"M4 lag1_z={m4.get('observed_lag1_z_vs_m4')}, refrains=0 (koan={an.get('koan_control_refrains')})"
        )
    if stage_id == "stage_ao_ap_artifacts":
        og = f.get("outguess_reproduction") or {}
        ak = f.get("subsection_ak_test") or {}
        m5 = f.get("m5_alignment") or {}
        red_scans = f.get("red_scans") or []
        matched_refs = og.get("matched_page_references") or {}
        return (
            f"overlay={f.get('overlay_scan_count')} scans, red={len(red_scans)}, "
            f"M5 z={(m5.get('red_marked_scans') or {}).get('z_score')}, AK best_z={ak.get('best_z')}, "
            f"OutGuess={og.get('h_raw_verdict')} ({og.get('nonempty_extractions')}/75 non-empty, "
            f"{len(matched_refs)}/{og.get('reference_page_count')} refs)"
        )
    if stage_id == "stage_as_grid_hash":
        dc = f.get("digest_census", {})
        g2 = f.get("grid_2d", {})
        return (
            f"digests={dc.get('total_512bit_digests')} (512-bit) + {dc.get('grid_window_trials')} windows, "
            f"grid_readings={g2.get('reading_count')} ({g2.get('distinct_permutations')} distinct), "
            f"best_lp2_log_lr={g2.get('lp2_best_log_lr')}"
        )
    if stage_id == "stage_aq_ar_streams":
        aq = f.get("stage_aq", {})
        ar = f.get("stage_ar", {})
        return (
            f"AQ {aq.get('stream_count')} streams (best={aq.get('best_log_lr')}), "
            f"AR {ar.get('moduli_tested')} moduli ({ar.get('high_period_moduli_count')} high-period, "
            f"best={ar.get('best_log_lr')})"
        )
    if stage_id == "stage_at_hints_prng":
        cd = f.get("circumference_divinity", {})
        at = f.get("stage_at", {})
        return (
            f"LP1 hints={cd.get('total_trials')} trials (best={cd.get('best_log_lr')}), "
            f"AT {at.get('seed_count')} seeds x 6 hash/8 PRNG ({at.get('total_trials')} trials, best={report.get('best_score')})"
        )
    return f"status={report.get('status')}, best_score={report.get('best_score')}"


def _collect_notable_findings(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Extract key cross-stage structural and forensic observations (non-breakthrough)."""
    notable: dict[str, Any] = {}
    if "stage_al_lfsr" in reports:
        al_f = reports["stage_al_lfsr"].get("findings", {})
        notable["stage_al_exact_check_max_err"] = al_f.get("exact_check_max_err")
        notable["stage_al_inconclusive_count"] = al_f.get("inconclusive_count", 0)
    if "stage_am_an_stats" in reports:
        an = reports["stage_am_an_stats"].get("findings", {}).get("stage_an", {})
        m4 = an.get("null_m4_simulation", {})
        notable["lp2_m4_null_insertion_fit"] = {
            "rho": m4.get("rho"),
            "lp2_mean_word_len": an.get("lp2_mean_word_len"),
            "lp1_stretched_mean_word_len": m4.get("lp1_stretched", {}).get("mean_word_len"),
            "observed_lag1_rate": m4.get("observed_lp2_lag_rates", {}).get("lag_1"),
            "observed_lag1_z_vs_m4": m4.get("observed_lag1_z_vs_m4"),
        }
    if "stage_ao_ap_artifacts" in reports:
        ao_f = reports["stage_ao_ap_artifacts"].get("findings", {})
        og = ao_f.get("outguess_reproduction", {})
        notable["outguess_h_raw_verdict"] = og.get("h_raw_verdict")
        notable["outguess_nonempty_extractions"] = og.get("nonempty_extractions")
        notable["trailing_byte_scans"] = ao_f.get("trailing_byte_scans", {})
        notable["red_scans_count"] = len(ao_f.get("red_scans", []))
        notable["dot_scans"] = ao_f.get("dot_scans", {})
    if "stage_as_grid_hash" in reports:
        as_f = reports["stage_as_grid_hash"].get("findings", {})
        notable["grid_distinct_permutations"] = as_f.get("grid_2d", {}).get("distinct_permutations")
        notable["outguess_shared_structure"] = as_f.get("outguess_shared_structure", {})
    return notable


def aggregate_reports(
    reports: dict[str, dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    results_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate all 6 stage reports, verify hits independently, and write final_summary.json."""
    out_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    summary_path = Path(output_path) if output_path is not None else out_dir / "final_summary.json"

    if ctx is None:
        ctx = common.load_lp_context()
    bigram_table = _build_lp1_bigram_llr_table(ctx["plain_words"])
    latin_tables = _build_lp1_latin_bigram_tables(ctx["plain_words"])

    stages_summary: dict[str, Any] = {}
    verified_hits: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    all_controls_valid = True
    total_trials = 0
    total_elapsed = 0.0

    for stage_id in STAGE_IDS:
        report = reports.get(stage_id)
        if report is None:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "status": "MISSING",
                "controls_valid": False,
                "trials": 0,
                "best_score": None,
                "threshold": None,
                "hits_reported": 0,
                "verified_hits_count": 0,
                "elapsed_sec": 0.0,
                "report_path": str((out_dir / f"{stage_id}.json").relative_to(common.PROJECT_ROOT)) if (out_dir / f"{stage_id}.json").is_relative_to(common.PROJECT_ROOT) else str(out_dir / f"{stage_id}.json"),
            }
            anomalies.append({
                "stage": stage_id,
                "type": "MISSING_REPORT",
                "detail": f"Missing report for {stage_id}",
            })
            continue

        try:
            ver = verify_stage_report(stage_id, report)
        except ValueError as exc:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "status": "INVALID_SCHEMA",
                "controls_valid": False,
                "error": str(exc),
                "report_path": str((out_dir / f"{stage_id}.json").relative_to(common.PROJECT_ROOT)) if (out_dir / f"{stage_id}.json").is_relative_to(common.PROJECT_ROOT) else str(out_dir / f"{stage_id}.json"),
            }
            anomalies.append({
                "stage": stage_id,
                "type": "INVALID_REPORT",
                "detail": str(exc),
            })
            continue

        if not ver["controls_valid"]:
            all_controls_valid = False
            anomalies.append({
                "stage": stage_id,
                "type": "CONTROL_OR_STAGE_FAILURE",
                "detail": f"Stage {stage_id} failed controls or status={report['status']}",
            })

        total_trials += int(report["trials"])
        total_elapsed += float(report["elapsed_sec"])

        stage_verified = 0
        raw_hits = list(report.get("hits", []))
        for raw_hit in raw_hits:
            if not isinstance(raw_hit, dict):
                anomalies.append({
                    "stage": stage_id,
                    "type": "MALFORMED_HIT",
                    "detail": f"Non-dict hit entry: {raw_hit!r}",
                })
                continue
            checked = verify_candidate_hit(
                raw_hit,
                stage_id,
                ctx,
                bigram_table=bigram_table,
                latin_tables=latin_tables,
            )
            if checked["verified"]:
                verified_hits.append(checked)
                stage_verified += 1
            else:
                anomalies.append({
                    "stage": stage_id,
                    "type": "UNVERIFIED_HIT",
                    "detail": "Candidate crossed stage threshold but failed independent Runeglish/wordlist verification",
                    "candidate": checked,
                })

        if report["status"] == "HIT" and stage_verified == 0:
            anomalies.append({
                "stage": stage_id,
                "type": "STATUS_HIT_WITHOUT_VERIFIED_ENGLISH",
                "detail": f"Stage {stage_id} reported status=HIT but 0 candidates verified against wordlist.txt",
            })

        if stage_id == "stage_ao_ap_artifacts":
            h_raw = report.get("findings", {}).get("outguess_reproduction", {}).get("h_raw_verdict")
            if h_raw == "NON_DEFAULT_OR_EMBEDDED":
                anomalies.append({
                    "stage": stage_id,
                    "type": "OUTGUESS_NON_DEFAULT_H_RAW",
                    "detail": "OutGuess reproduction deviated from upstream reference hashes",
                })

        stages_summary[stage_id] = {
            "stage": stage_id,
            "status": report["status"],
            "controls_valid": ver["controls_valid"],
            "positive_passed": ver["positive_passed"],
            "negative_passed": ver["negative_passed"],
            "trials": int(report["trials"]),
            "best_score": report["best_score"],
            "threshold": report["threshold"],
            "hits_reported": len(raw_hits),
            "verified_hits_count": stage_verified,
            "elapsed_sec": round(float(report["elapsed_sec"]), 4),
            "report_path": str((out_dir / f"{stage_id}.json").relative_to(common.PROJECT_ROOT)) if (out_dir / f"{stage_id}.json").is_relative_to(common.PROJECT_ROOT) else str(out_dir / f"{stage_id}.json"),
            "highlight": _summarize_stage_highlight(stage_id, report),
        }

    if verified_hits:
        overall_verdict = "BREAKTHROUGH"
    elif anomalies:
        overall_verdict = "ANOMALIES_FOUND"
    else:
        overall_verdict = "EXCLUSIONS_ONLY"

    notable_findings = _collect_notable_findings(reports)
    ao_og = (
        (reports.get("stage_ao_ap_artifacts") or {})
        .get("findings", {})
        .get("outguess_reproduction")
        or {}
    )
    h_raw_verdict = ao_og.get("h_raw_verdict")
    matched_refs = ao_og.get("matched_page_references")
    ref_count = ao_og.get("reference_page_count")
    if h_raw_verdict is not None:
        if isinstance(matched_refs, dict) and isinstance(ref_count, int) and ref_count > 0:
            matched_n = len(matched_refs)
            if matched_n == ref_count:
                ref_note = f" (matching all {ref_count} upstream references)"
            else:
                ref_note = f" (matching {matched_n}/{ref_count} upstream references)"
        else:
            ref_note = ""
        outguess_phrase = f" OutGuess reproduction verdict is {h_raw_verdict}{ref_note}."
    else:
        outguess_phrase = ""

    controls_str = "all 6 stages passed positive and synthetic null controls" if all_controls_valid else "one or more stage controls failed"

    if overall_verdict == "BREAKTHROUGH":
        verdict_phrase = f"Verified {len(verified_hits)} English Runeglish breakthrough candidate(s) via independent decoding and wordlist.txt scoring."
    elif overall_verdict == "ANOMALIES_FOUND":
        verdict_phrase = f"No verified English decryption found; {len(anomalies)} unresolved anomaly/anomalies flagged for review."
    else:
        verdict_phrase = (
            "All tested deterministic key generators, LFSRs (orders 1-3), affine/positional tables, "
            "2D grid permutations, hash/PRNG chains, arithmetic streams, and LP1 hint transforms are excluded "
            "under calibrated sequential and Bonferroni bounds (0 verified hits, 0 unresolved anomalies)."
        )

    executive_summary = (
        f"Liber Primus LP2 cryptanalytic pipeline completed across {len(STAGE_IDS)} stages totaling "
        f"{total_trials:,} evaluated trials ({round(total_elapsed, 2)}s cumulative stage compute); "
        f"{controls_str}.{outguess_phrase} "
        f"Overall verdict: {overall_verdict}. {verdict_phrase}"
    )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_order": list(STAGE_IDS),
        "stages": stages_summary,
        "all_controls_valid": all_controls_valid,
        "total_trials": total_trials,
        "total_elapsed_sec": round(total_elapsed, 4),
        "verified_hits": verified_hits,
        "anomalies": anomalies,
        "notable_findings": notable_findings,
        "overall_verdict": overall_verdict,
        "executive_summary": executive_summary,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _resolve_stage_list(stage_args: Sequence[str] | None) -> list[str]:
    """Parse CLI stage arguments (supports full IDs, short aliases, and comma-separated lists)."""
    if not stage_args:
        return list(STAGE_IDS)
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in stage_args:
        for token in raw.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key not in _STAGE_ALIASES:
                raise ValueError(f"Unknown stage identifier {token!r}; valid stages: {', '.join(STAGE_IDS)}")
            sid = _STAGE_ALIASES[key]
            if sid not in seen:
                seen.add(sid)
                resolved.append(sid)
    return resolved or list(STAGE_IDS)


def run(
    report_only: bool = False,
    stages: Sequence[str] | None = None,
    quick: bool = False,
    results_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute selected stages (unless report_only=True), load all 6 reports, and write final_summary.json."""
    out_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    selected = _resolve_stage_list(stages)
    reports: dict[str, dict[str, Any]] = {}

    if not report_only:
        for stage_id in selected:
            mod = importlib.import_module(f"lp2_attack.{stage_id}")
            t0 = time.perf_counter()
            rep = mod.run(quick=quick)
            _ = time.perf_counter() - t0
            reports[stage_id] = rep

    for stage_id in STAGE_IDS:
        if stage_id in reports:
            continue
        rep_path = out_dir / f"{stage_id}.json"
        if rep_path.is_file():
            reports[stage_id] = json.loads(rep_path.read_text(encoding="utf-8"))

    return aggregate_reports(
        reports=reports,
        results_dir=out_dir,
        output_path=output_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python3 -m lp2_attack.run_all`."""
    parser = argparse.ArgumentParser(
        prog="python3 -m lp2_attack.run_all",
        description="Run or aggregate all 6 Liber Primus LP2 cryptanalysis stage reports.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip running stages; load existing stage JSON reports from results/ and regenerate final_summary.json.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Subset of stage IDs (or short names like al, am, ao, as, aq, at) to run when not --report-only.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Pass quick=True to executed stages.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for final_summary.json (defaults to results/final_summary.json).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run(
        report_only=args.report_only,
        stages=args.stages,
        quick=args.quick,
        output_path=args.output,
    )
    print(
        f"overall_verdict={summary['overall_verdict']} "
        f"all_controls_valid={summary['all_controls_valid']} "
        f"total_trials={summary['total_trials']} "
        f"verified_hits={len(summary['verified_hits'])} "
        f"anomalies={len(summary['anomalies'])}"
    )
    return 0 if summary["all_controls_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

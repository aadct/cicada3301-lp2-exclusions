"""Round 3 unified pipeline runner, fail-closed hit verifier, and grand ledger (T8)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import common, round2_common, run_all, run_round2, stage_c_common

ROUND3_STAGE_ORDER: tuple[str, ...] = (
    "stage_ca_word_parity",
    "stage_cb_c26_upgraded",
    "stage_cc_c23_multilang",
    "stage_cd_comm_targets",
    "stage_ce_t7_at",
    "stage_cf_ext_pads",
)

_STAGE_META: dict[str, dict[str, str]] = {
    "stage_ca_word_parity": {
        "code": "CA",
        "name": "Word-Parity Lag-5 Echo, 1st-Rune Avoidance & Parity-Gated Attacks",
    },
    "stage_cb_c26_upgraded": {
        "code": "CB",
        "name": "Upgraded C26 3-State Banded SW / Pair-HMM Depth Scanner",
    },
    "stage_cc_c23_multilang": {
        "code": "CC",
        "name": "Multilingual C23 Blind Running-Key Beam Decoder",
    },
    "stage_cd_comm_targets": {
        "code": "CD",
        "name": "Community Targets (Seed 1288211095, Enlarged Initials, Affine Lag-6)",
    },
    "stage_ce_t7_at": {
        "code": "CE",
        "name": "T7 Generator Models & Stage AT Drift-Tolerant Sweep",
    },
    "stage_cf_ext_pads": {
        "code": "CF",
        "name": "External Pad DATA/560.13 Uncovered Modes & C17 Families",
    },
}

_STAGE_ALIASES: dict[str, str] = {}
for _sid in ROUND3_STAGE_ORDER:
    _short = "_".join(_sid.split("_")[:2])  # stage_ca
    _code = _sid.split("_")[1]  # ca
    for _alias in (_code, _short, _sid):
        _STAGE_ALIASES[_alias] = _sid

_LANGUAGE_TO_REGISTER: dict[str, str] = {
    "ENGLISH": "EN_RUNEGLISH",
    "EN_RUNEGLISH": "EN_RUNEGLISH",
    "EN_MODERN": "EN_MODERN",
    "EN_REVERSED": "EN_REVERSED",
    "KJV": "EN_RUNEGLISH",
    "OLD_ENGLISH": "OLD_ENGLISH",
    "LATIN": "LATIN",
    "GERMAN": "GERMAN",
    "FRENCH": "FRENCH",
    "ABJAD": "ABJAD_CONSONANT",
    "ABJAD_CONSONANT": "ABJAD_CONSONANT",
}

_VALID_REGISTERS = frozenset(round2_common.REGISTER_NAMES)
_MIN_EN_RUNES = 12


def _failed_round3_hit(
    hit: Any,
    stage_id: str,
    register: str | None,
    error: str,
    preview: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = dict(hit) if isinstance(hit, dict) else {"raw_hit": repr(hit)}
    out["stage"] = stage_id
    if register is not None:
        out["register"] = register
    out["preview"] = preview[:240]
    out["error"] = error
    out["verified"] = False
    return out


def _has_non_finite_numeric(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    return False


def verify_round3_hit(
    hit: dict[str, Any],
    stage_id: str,
    ctx: dict[str, Any],
    bigram_table: list[list[float]] | None = None,
    latin_tables: tuple[list[list[float]], list[list[float]]] | None = None,
    lm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier for Round 3 candidate hits across English and non-English registers."""
    if not isinstance(hit, dict):
        return _failed_round3_hit(hit, stage_id, None, f"Non-dict hit entry: {type(hit).__name__}")
    if not hit:
        return _failed_round3_hit(hit, stage_id, None, "Empty hit dictionary")

    for num_key in ("score", "z_score", "llr", "best_score"):
        if num_key in hit and _has_non_finite_numeric(hit[num_key]):
            return _failed_round3_hit(hit, stage_id, None, f"Non-finite numeric field {num_key!r}")

    try:
        stage_c_common.assert_strict_finite(hit)
    except ValueError as exc:
        return _failed_round3_hit(hit, stage_id, None, f"Non-finite value in hit: {exc}")

    # Resolve optional register / language metadata fail-closed.
    raw_reg = hit.get("register")
    raw_lang = hit.get("language")
    reg_str = raw_reg.strip() if isinstance(raw_reg, str) else ("" if raw_reg is None else str(raw_reg).strip())
    lang_str = raw_lang.strip().upper() if isinstance(raw_lang, str) else ("" if raw_lang is None else str(raw_lang).strip().upper())

    if reg_str and reg_str not in _VALID_REGISTERS and reg_str != "OUTGUESS_REAL_PAYLOAD":
        return _failed_round3_hit(hit, stage_id, reg_str, f"Unknown register: {reg_str!r}")
    if lang_str and lang_str not in _LANGUAGE_TO_REGISTER:
        return _failed_round3_hit(hit, stage_id, reg_str or None, f"Unknown language: {lang_str!r}")

    effective_reg = reg_str or (_LANGUAGE_TO_REGISTER[lang_str] if lang_str else "")

    # Require paired cipher+key or explicit decoded payload/text.
    has_cipher = hit.get("cipher") is not None or hit.get("cipher_runes") is not None
    has_key = hit.get("key") is not None or hit.get("key_runes") is not None
    has_decoded = hit.get("decoded_runes") is not None
    has_raw_hex = hit.get("raw_bytes_hex") is not None
    has_text = any(isinstance(hit.get(k), str) and bool(hit.get(k).strip()) for k in ("preview", "latin", "plaintext"))

    if (has_cipher ^ has_key) and not (has_decoded or has_raw_hex):
        missing = "key" if has_cipher else "cipher"
        return _failed_round3_hit(hit, stage_id, effective_reg or None, f"Missing paired {missing} for candidate hit")

    if not ((has_cipher and has_key) or has_decoded or has_raw_hex or has_text):
        return _failed_round3_hit(
            hit,
            stage_id,
            effective_reg or None,
            "Missing cipher/key, decoded_runes, raw_bytes_hex, or plaintext preview",
        )

    # Guard minimum English sequence length before calling Round 2 verifier.
    if effective_reg in ("", "EN_RUNEGLISH", "EN_MODERN", "EN_REVERSED"):
        if has_cipher and has_key:
            c_seq = hit.get("cipher") if hit.get("cipher") is not None else hit.get("cipher_runes")
            k_seq = hit.get("key") if hit.get("key") is not None else hit.get("key_runes")
            if (
                not isinstance(c_seq, Sequence)
                or isinstance(c_seq, (str, bytes))
                or not isinstance(k_seq, Sequence)
                or isinstance(k_seq, (str, bytes))
                or len(c_seq) == 0
                or len(k_seq) == 0
            ):
                return _failed_round3_hit(hit, stage_id, effective_reg or "EN_RUNEGLISH", "Invalid or empty cipher/key sequence")
            if len(c_seq) < _MIN_EN_RUNES:
                return _failed_round3_hit(
                    hit,
                    stage_id,
                    effective_reg or "EN_RUNEGLISH",
                    f"Cipher sequence too short: len={len(c_seq)} < {_MIN_EN_RUNES}",
                )
        elif has_decoded:
            d_seq = hit.get("decoded_runes")
            if not isinstance(d_seq, Sequence) or isinstance(d_seq, (str, bytes)) or len(d_seq) < _MIN_EN_RUNES:
                dlen = len(d_seq) if isinstance(d_seq, Sequence) and not isinstance(d_seq, (str, bytes)) else -1
                return _failed_round3_hit(
                    hit,
                    stage_id,
                    effective_reg or "EN_RUNEGLISH",
                    f"decoded_runes too short or invalid: len={dlen} < {_MIN_EN_RUNES}",
                )

    hit_for_check = dict(hit)
    if effective_reg and not reg_str:
        hit_for_check["register"] = effective_reg

    res = run_round2.verify_round2_hit(
        hit_for_check,
        stage_id,
        ctx,
        bigram_table=bigram_table,
        latin_tables=latin_tables,
        lm=lm,
    )
    res["verifier"] = "round3_fail_closed"
    if lang_str:
        res["language"] = lang_str
    return res


def _compact_prior_summary(summary: dict[str, Any] | None, source_path: Path, round_num: int) -> dict[str, Any]:
    if summary is None:
        return {
            "round": round_num,
            "available": False,
            "source_path": str(source_path.relative_to(common.PROJECT_ROOT)) if source_path.is_relative_to(common.PROJECT_ROOT) else str(source_path),
            "total_trials": 0,
            "all_controls_valid": False,
            "overall_verdict": "MISSING",
        }
    out: dict[str, Any] = {
        "round": round_num,
        "available": True,
        "source_path": str(source_path.relative_to(common.PROJECT_ROOT)) if source_path.is_relative_to(common.PROJECT_ROOT) else str(source_path),
        "generated_at_utc": summary.get("generated_at_utc"),
        "stage_order": list(summary.get("stage_order", [])),
        "stage_count": len(summary.get("stage_order", [])),
        "all_controls_valid": bool(summary.get("all_controls_valid", False)),
        "total_trials": int(summary.get("total_trials", 0)),
        "total_elapsed_sec": float(summary.get("total_elapsed_sec", 0.0)),
        "verified_hits_count": len(summary.get("verified_hits", [])),
        "anomalies_count": len(summary.get("anomalies", [])),
        "overall_verdict": str(summary.get("overall_verdict", "UNKNOWN")),
    }
    if "combined_round1_round2_trials" in summary:
        out["combined_round1_round2_trials"] = int(summary["combined_round1_round2_trials"])
    return out


def _summarize_stage_highlight(stage_id: str, report: dict[str, Any]) -> str:
    f = report.get("findings") or {}
    if report.get("status") == "SKIPPED":
        return f"Skipped: {f.get('reason') or f.get('note') or 'optional input unavailable'}"

    if stage_id == "stage_ca_word_parity":
        eff = f.get("effects") or {}
        lag5 = eff.get("lag5_parity") or {}
        fr = (eff.get("first_rune_avoidance") or {}).get("within_segment") or {}
        rd24 = fr.get("rd_le_24") or {}
        nulls = f.get("strict_nulls") or {}
        return (
            f"lag5 even={lag5.get('even_equal')}/{lag5.get('even_total')} "
            f"vs odd={lag5.get('odd_equal')}/{lag5.get('odd_total')} "
            f"(z={round(float(lag5.get('z_stat', 0.0)), 2)}); "
            f"1st-rune rd<=24={rd24.get('matches')}/{rd24.get('total')} "
            f"(exp {round(float(rd24.get('expected', 0.0)), 2)}); "
            f"n_perms={nulls.get('n_perms')}; verdict={f.get('verdict')}"
        )

    if stage_id == "stage_cb_c26_upgraded":
        cal = f.get("calibration") or {}
        scan = f.get("lp2_scan") or {}
        return (
            f"keyskip_recall={cal.get('keyskip_recall')} (R2={cal.get('round2_baseline_keyskip_recall', 0.15)}), "
            f"v_delete_recall={cal.get('v_delete_recall')} (R2={cal.get('round2_baseline_v_delete_recall', 0.20)}), "
            f"none={cal.get('none_recall')}, rel1={cal.get('rel1_recall')}, rev={cal.get('rev_recall')}, "
            f"target_080_met={cal.get('target_recall_080_met')}, claims={scan.get('total_claims')}"
        )

    if stage_id == "stage_cc_c23_multilang":
        langs = f.get("languages") or []
        best = f.get("best_config") or {}
        return (
            f"languages={len(langs)} ({','.join(langs)}); "
            f"best_z={best.get('z_score')} ({best.get('language')}/{best.get('mode')}/{best.get('sign')}/seg{best.get('segment')})"
        )

    if stage_id == "stage_cd_comm_targets":
        seed_info = f.get("seed_1288211095") or {}
        init_info = f.get("enlarged_initials") or {}
        lag6 = (f.get("affine_rule_and_lags") or {}).get("rule_lag6_global") or {}
        return (
            f"seed_1288211095 best_z={round(float(seed_info.get('best_z', 0.0)), 3)}; "
            f"enlarged_initials={len(init_info.get('scan_verified_pages', []))} "
            f"(lp2_matched={init_info.get('lp2_positions_matched')}); "
            f"lag6={lag6.get('matches')}/{lag6.get('total')} (z={round(float(lag6.get('z', 0.0)), 2)})"
        )

    if stage_id == "stage_ce_t7_at":
        obs = f.get("t7_observed") or {}
        at = f.get("stage_at_drift") or {}
        return (
            f"T7 obs={obs.get('doublets')} doublets, gaps={obs.get('gaps')}, r1={round(float(obs.get('r1', 0.0)), 4)}; "
            f"best_model={f.get('best_t7_model')} (aic={f.get('best_t7_model_by_aic')}, "
            f"tail_p={f.get('best_t7_model_by_joint_tail_p')}); "
            f"AT_drift eps={at.get('epsilon')} trials={at.get('total_trials')}"
        )

    if stage_id == "stage_cf_ext_pads":
        pad = f.get("pad_info") or {}
        modes = f.get("modes_covered") or list((f.get("mode_results") or {}).keys())
        return (
            f"560.13 verified={pad.get('sha256_verified')} size={pad.get('size')}; "
            f"modes={len(modes)}; trials={report.get('trials')}; best_score={round(float(report.get('best_score', 0.0)), 3)}"
        )

    return f"status={report.get('status')} trials={report.get('trials')} best_score={report.get('best_score')}"


def _collect_round3_notable_findings(reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    notable: dict[str, Any] = {}

    ca = (reports.get("stage_ca_word_parity") or {}).get("findings")
    if isinstance(ca, dict):
        eff = ca.get("effects") or {}
        lag5 = eff.get("lag5_parity") or {}
        fr = (eff.get("first_rune_avoidance") or {}).get("within_segment") or {}
        notable["word_parity_ca"] = {
            "verdict": ca.get("verdict"),
            "word_count": ca.get("word_count"),
            "rune_count": ca.get("rune_count"),
            "n_perms": (ca.get("strict_nulls") or {}).get("n_perms"),
            "lag5_parity": {
                k: lag5.get(k)
                for k in ("even_equal", "even_total", "even_rate", "odd_equal", "odd_total", "odd_rate", "z_stat", "p_value")
                if k in lag5
            },
            "first_rune_rd_le_24": fr.get("rd_le_24"),
            "first_rune_dw_le_5": fr.get("dw_le_5"),
        }

    cb = (reports.get("stage_cb_c26_upgraded") or {}).get("findings")
    if isinstance(cb, dict):
        cal = cb.get("calibration") or {}
        scan = cb.get("lp2_scan") or {}
        notable["c26_upgraded_cb"] = {
            "n_null_books": cal.get("n_null_books"),
            "n_pos_keyskip": cal.get("n_pos_keyskip"),
            "n_pos_v_delete": cal.get("n_pos_v_delete"),
            "keyskip_recall": cal.get("keyskip_recall"),
            "v_delete_recall": cal.get("v_delete_recall"),
            "rel1_recall": cal.get("rel1_recall"),
            "rev_recall": cal.get("rev_recall"),
            "none_recall": cal.get("none_recall"),
            "fpr_keyskip": cal.get("fpr_keyskip"),
            "fpr_v_delete": cal.get("fpr_v_delete"),
            "fpr_none": cal.get("fpr_none"),
            "round2_baseline_keyskip_recall": cal.get("round2_baseline_keyskip_recall", 0.15),
            "round2_baseline_v_delete_recall": cal.get("round2_baseline_v_delete_recall", 0.20),
            "target_recall_080_met": cal.get("target_recall_080_met"),
            "honest_max_recall_summary": cal.get("honest_max_recall_summary"),
            "total_claims": scan.get("total_claims"),
        }

    cc = (reports.get("stage_cc_c23_multilang") or {}).get("findings")
    if isinstance(cc, dict):
        cstats = cc.get("corpora_stats") or {}
        notable["c23_multilang_cc"] = {
            "languages": cc.get("languages"),
            "best_config": cc.get("best_config"),
            "corpora_runes": {
                lang: {
                    "train_runes": st.get("train_runes"),
                    "holdout_runes": st.get("holdout_runes"),
                }
                for lang, st in cstats.items()
                if isinstance(st, dict)
            },
        }

    cd = (reports.get("stage_cd_comm_targets") or {}).get("findings")
    if isinstance(cd, dict):
        s_info = cd.get("seed_1288211095") or {}
        i_info = cd.get("enlarged_initials") or {}
        a_info = (cd.get("affine_rule_and_lags") or {}).get("rule_lag6_global") or {}
        notable["community_targets_cd"] = {
            "seed_1288211095": {
                "seed": s_info.get("seed"),
                "best_z": s_info.get("best_z"),
                "n_null_seeds": s_info.get("n_null_seeds"),
                "trials": s_info.get("trials"),
            },
            "enlarged_initials": {
                "scan_verified_pages": i_info.get("scan_verified_pages"),
                "lp2_positions_matched": i_info.get("lp2_positions_matched"),
                "runes": i_info.get("runes"),
            },
            "rule_lag6_global": a_info,
        }

    ce = (reports.get("stage_ce_t7_at") or {}).get("findings")
    if isinstance(ce, dict):
        at = ce.get("stage_at_drift") or {}
        notable["t7_and_at_drift_ce"] = {
            "t7_observed": ce.get("t7_observed"),
            "best_t7_model": ce.get("best_t7_model"),
            "best_t7_model_by_aic": ce.get("best_t7_model_by_aic"),
            "best_t7_model_by_joint_tail_p": ce.get("best_t7_model_by_joint_tail_p"),
            "stage_at_drift": {
                "epsilon": at.get("epsilon"),
                "sections_tested": at.get("sections_tested"),
                "modes_tested": at.get("modes_tested"),
                "n_seeds": at.get("n_seeds"),
                "total_trials": at.get("total_trials"),
                "best_by_mode": at.get("best_by_mode"),
            },
        }

    cf = (reports.get("stage_cf_ext_pads") or {}).get("findings")
    if isinstance(cf, dict):
        mres = cf.get("mode_results") or {}
        notable["ext_pad_560_13_cf"] = {
            "pad_info": cf.get("pad_info"),
            "modes_covered": cf.get("modes_covered"),
            "modes": {
                mk: {
                    "trials": mv.get("trials"),
                    "best_score": mv.get("best_score"),
                    "threshold": mv.get("threshold"),
                    "hits_count": len(mv.get("hits", [])),
                }
                for mk, mv in mres.items()
                if isinstance(mv, dict)
            },
        }

    return notable


def _load_optional_strict_json(path: Path, fallback_path: Path | None = None) -> tuple[dict[str, Any] | None, Path]:
    if path.is_file():
        return stage_c_common.load_strict_json(path), path
    if fallback_path is not None and fallback_path.is_file():
        return stage_c_common.load_strict_json(fallback_path), fallback_path
    return None, path


def _write_strict_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    stage_c_common.assert_strict_finite(obj)
    payload = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def aggregate_round3_reports(
    reports: dict[str, dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    results_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Fail-closed aggregation of all 6 Round 3 reports with Round 1 and Round 2 summaries."""
    out_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    summary_path = Path(output_path) if output_path is not None else out_dir / "round3_summary.json"

    if ctx is None:
        ctx = common.load_lp_context()
    bigram_table = run_all._build_lp1_bigram_llr_table(ctx["plain_words"])
    latin_tables = run_all._build_lp1_latin_bigram_tables(ctx["plain_words"])
    lm = round2_common.build_rune_lm(order=4)

    r1_raw, r1_path = _load_optional_strict_json(
        out_dir / "final_summary.json",
        common.RESULTS_DIR / "final_summary.json",
    )
    r2_raw, r2_path = _load_optional_strict_json(
        out_dir / "round2_summary.json",
        common.RESULTS_DIR / "round2_summary.json",
    )
    r1_summary = _compact_prior_summary(r1_raw, r1_path, 1)
    r2_summary = _compact_prior_summary(r2_raw, r2_path, 2)
    r1_trials = int(r1_summary["total_trials"])
    r2_trials = int(r2_summary["total_trials"])

    stages_summary: dict[str, Any] = {}
    verified_hits: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    all_controls_valid = True
    r3_total_trials = 0
    total_elapsed = 0.0

    for stage_id in ROUND3_STAGE_ORDER:
        meta = _STAGE_META[stage_id]
        report = reports.get(stage_id)
        if report is None:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "code": meta["code"],
                "name": meta["name"],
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
            stage_c_common.assert_strict_finite(report)
            ver = run_all.verify_stage_report(stage_id, report)
        except ValueError as exc:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "code": meta["code"],
                "name": meta["name"],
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

        trials = int(report["trials"])
        elapsed = float(report["elapsed_sec"])
        r3_total_trials += trials
        total_elapsed += elapsed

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
            checked = verify_round3_hit(
                raw_hit,
                stage_id,
                ctx,
                bigram_table=bigram_table,
                latin_tables=latin_tables,
                lm=lm,
            )
            if checked["verified"]:
                verified_hits.append(checked)
                stage_verified += 1
            else:
                anomalies.append({
                    "stage": stage_id,
                    "type": "UNVERIFIED_HIT",
                    "detail": "Candidate crossed stage threshold but failed independent Round 3 verification",
                    "candidate": checked,
                })

        if report["status"] == "HIT" and stage_verified == 0:
            anomalies.append({
                "stage": stage_id,
                "type": "STATUS_HIT_WITHOUT_VERIFIED_HIT",
                "detail": f"Stage {stage_id} reported status=HIT but 0 candidates passed verify_round3_hit",
            })

        stages_summary[stage_id] = {
            "stage": stage_id,
            "code": meta["code"],
            "name": meta["name"],
            "status": report["status"],
            "controls_valid": ver["controls_valid"],
            "positive_passed": ver["positive_passed"],
            "negative_passed": ver["negative_passed"],
            "trials": trials,
            "best_score": report["best_score"],
            "threshold": report["threshold"],
            "hits_reported": len(raw_hits),
            "verified_hits_count": stage_verified,
            "elapsed_sec": round(elapsed, 4),
            "report_path": str((out_dir / f"{stage_id}.json").relative_to(common.PROJECT_ROOT)) if (out_dir / f"{stage_id}.json").is_relative_to(common.PROJECT_ROOT) else str(out_dir / f"{stage_id}.json"),
            "highlight": _summarize_stage_highlight(stage_id, report),
        }

    # Strictly fail-closed verdict precedence per SPEC T8:
    # 1) CONTROL_FAILURE if any control/schema/report failed
    # 2) ANOMALIES_FOUND if any unverified hit or bogus status="HIT"
    # 3) HIT_VERIFIED if >= 1 verified hit
    # 4) EXCLUSIONS_ONLY otherwise
    if not all_controls_valid:
        overall_verdict = "CONTROL_FAILURE"
    elif anomalies:
        overall_verdict = "ANOMALIES_FOUND"
    elif verified_hits:
        overall_verdict = "HIT_VERIFIED"
    else:
        overall_verdict = "EXCLUSIONS_ONLY"

    combined_trials = r1_trials + r2_trials + r3_total_trials
    notable_findings = _collect_round3_notable_findings(reports)

    controls_str = (
        "all 6 Round 3 stages passed positive and synthetic null controls"
        if all_controls_valid
        else "one or more Round 3 stages failed controls or schema checks"
    )
    if overall_verdict == "CONTROL_FAILURE":
        verdict_phrase = f"Control or report validation failed ({len(anomalies)} anomaly/anomalies recorded)."
    elif overall_verdict == "ANOMALIES_FOUND":
        verdict_phrase = f"Fail-closed review flagged {len(anomalies)} unresolved anomaly/anomalies."
    elif overall_verdict == "HIT_VERIFIED":
        verdict_phrase = f"Verified {len(verified_hits)} candidate hit(s) under strict independent verification."
    else:
        verdict_phrase = (
            "All 6 Round 3 stages (CA-CF) completed with 0 verified decrypt hits and 0 unresolved anomalies."
        )

    executive_summary = (
        f"Liber Primus LP2 Round 3 pipeline completed across {len(ROUND3_STAGE_ORDER)} stages "
        f"(CA-CF) totaling {r3_total_trials:,} Round 3 trials "
        f"({combined_trials:,} combined R1+R2+R3 trials: "
        f"R1={r1_trials:,}, R2={r2_trials:,}, R3={r3_total_trials:,}; "
        f"{round(total_elapsed, 2)}s cumulative Round 3 stage compute); "
        f"{controls_str}. Overall verdict: {overall_verdict}. {verdict_phrase}"
    )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_order": list(ROUND3_STAGE_ORDER),
        "stages": stages_summary,
        "all_controls_valid": all_controls_valid,
        "round1_summary": r1_summary,
        "round2_summary": r2_summary,
        "round3_total_trials": r3_total_trials,
        "combined_round1_round2_round3_trials": combined_trials,
        "total_elapsed_sec": round(total_elapsed, 4),
        "verified_hits": verified_hits,
        "anomalies": anomalies,
        "notable_findings": notable_findings,
        "overall_verdict": overall_verdict,
        "executive_summary": executive_summary,
    }

    _write_strict_json_atomic(summary_path, summary)
    return summary


def _resolve_stage_list(stage_args: Sequence[str] | None) -> list[str]:
    if not stage_args:
        return list(ROUND3_STAGE_ORDER)
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in stage_args:
        for token in raw.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key not in _STAGE_ALIASES:
                valid = ", ".join(list(ROUND3_STAGE_ORDER))
                raise ValueError(f"Unknown stage identifier {token!r}; valid stages: {valid}")
            sid = _STAGE_ALIASES[key]
            if sid not in seen:
                seen.add(sid)
                resolved.append(sid)
    if not resolved:
        raise ValueError("Empty --stages specification")
    return resolved


def run(
    report_only: bool = False,
    stages: Sequence[str] | None = None,
    quick: bool = False,
    results_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute selected Round 3 stages (unless report_only=True), load all 6 reports, and write round3_summary.json."""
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

    for stage_id in ROUND3_STAGE_ORDER:
        if stage_id in reports:
            continue
        rep_path = out_dir / f"{stage_id}.json"
        if rep_path.is_file():
            reports[stage_id] = stage_c_common.load_strict_json(rep_path)

    return aggregate_round3_reports(
        reports=reports,
        results_dir=out_dir,
        output_path=output_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python3 -m lp2_attack.run_round3`."""
    parser = argparse.ArgumentParser(
        prog="python3 -m lp2_attack.run_round3",
        description="Run or aggregate all 6 Liber Primus LP2 Round 3 stage reports (CA-CF).",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip running stages; load existing stage_c*.json reports and regenerate round3_summary.json.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Subset of stage IDs, short prefixes (stage_ca..stage_cf), or codes (ca..cf).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Pass quick=True to executed stages.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for round3_summary.json (defaults to results/round3_summary.json).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        summary = run(
            report_only=args.report_only,
            stages=args.stages,
            quick=args.quick,
            output_path=args.output,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"overall_verdict={summary['overall_verdict']} "
        f"all_controls_valid={summary['all_controls_valid']} "
        f"round3_total_trials={summary['round3_total_trials']} "
        f"combined_round1_round2_round3_trials={summary['combined_round1_round2_round3_trials']} "
        f"verified_hits={len(summary['verified_hits'])} "
        f"anomalies={len(summary['anomalies'])}"
    )
    return 0 if summary["all_controls_valid"] and summary["overall_verdict"] in {"EXCLUSIONS_ONLY", "HIT_VERIFIED"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

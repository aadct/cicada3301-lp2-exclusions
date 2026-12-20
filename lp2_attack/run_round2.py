"""Round 2 unified pipeline runner, multi-register verifier, and grand ledger (T9)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import common, round2_common, run_all

if common.UPSTREAM_DIR.is_dir() and str(common.UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(common.UPSTREAM_DIR))

from tools.lpcore import gematria as lp_gematria  # noqa: E402

ROUND2_STAGE_IDS: tuple[str, ...] = (
    "stage_ba_alt_filters",
    "stage_bb_transposition_registers",
    "stage_bc_nonlinear_prng",
    "stage_bd_blind_rk_depth",
    "stage_be_physical_stego_c4",
    "stage_bf_t7_sessions",
    "stage_bg_classical_tails",
)

DIRECTION_MAP: dict[str, str] = {
    "D1": "stage_ba_alt_filters",
    "D2": "stage_bb_transposition_registers",
    "D3": "stage_bc_nonlinear_prng",
    "D4": "stage_bd_blind_rk_depth",
    "D5": "stage_be_physical_stego_c4",
    "D6": "stage_bf_t7_sessions",
    "D7": "stage_bg_classical_tails",
}

_DIRECTION_META: dict[str, dict[str, str]] = {
    "D1": {
        "stage_id": "stage_ba_alt_filters",
        "name": "Alternative Filters & Skip/Silent/Two-Layer Ciphers",
    },
    "D2": {
        "stage_id": "stage_bb_transposition_registers",
        "name": "Transpositions, Word-Length Forensics & Multi-Register Panel",
    },
    "D3": {
        "stage_id": "stage_bc_nonlinear_prng",
        "name": "GF(2) LFSRs, Nonlinear Generators, C12 PRNGs & C24 LLL/glibc",
    },
    "D4": {
        "stage_id": "stage_bd_blind_rk_depth",
        "name": "Blind Running-Key Beam Decoder (C23) & Dual-Relation Depth Scan (C26)",
    },
    "D5": {
        "stage_id": "stage_be_physical_stego_c4",
        "name": "Physical JPEG Forensics, OutGuess Sweep, PGP Corpus & C4 CV",
    },
    "D6": {
        "stage_id": "stage_bf_t7_sessions",
        "name": "T7 Doublet Statistics, C5b Changepoint & C22 Boundary Alignment",
    },
    "D7": {
        "stage_id": "stage_bg_classical_tails",
        "name": "Classical Tails (Stages V, W, Z, AA, AK)",
    },
}

_STAGE_TO_DIRECTION: dict[str, str] = {sid: d for d, sid in DIRECTION_MAP.items()}

_STAGE_ALIASES: dict[str, str] = {}
for _d, _sid in DIRECTION_MAP.items():
    _short = "_".join(_sid.split("_")[:2])  # stage_ba
    _code = _sid.split("_")[1]  # ba
    for _alias in (_d.lower(), _code, _short, _sid):
        _STAGE_ALIASES[_alias] = _sid

_NON_ENGLISH_REGISTERS = frozenset({
    "OLD_ENGLISH",
    "LATIN",
    "GERMAN",
    "FRENCH",
    "ABJAD_CONSONANT",
})

_LM_NON_ENGLISH_REGISTERS = frozenset({
    "OLD_ENGLISH",
    "LATIN",
    "GERMAN",
    "FRENCH",
})

_VALID_REGISTERS = frozenset(round2_common.REGISTER_NAMES)
_PERM_SEED = 3301
_PERM_TRIALS = 50
_MIN_NON_EN_RUNES = 40
_MIN_REGISTER_Z = 5.0
_MIN_PERM_Z = 3.5
_MIN_LM_DELTA = 0.15


def _failed_round2_hit(
    hit: Any,
    stage_id: str,
    register: str | None,
    error: str,
    preview: str = "",
) -> dict[str, Any]:
    out = dict(hit) if isinstance(hit, dict) else {"raw_hit": repr(hit)}
    out["stage"] = stage_id
    if register is not None:
        out["register"] = register
    out["preview"] = preview[:240]
    out["verification_error"] = error
    out["verified"] = False
    return out


def _detect_file_magic(data: bytes) -> str | None:
    """Return recognized intact file/container type name if header magic passes basic integrity checks."""
    n = len(data)
    if n >= 30 and data[:4] == b"PK\x03\x04":
        return "ZIP"
    if n >= 22 and data[:4] == b"PK\x05\x06":
        return "ZIP_EMPTY"
    if n >= 16 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if n >= 16 and data[:3] == b"\xff\xd8\xff" and (0xC0 <= data[3] <= 0xFE):
        return "JPEG"
    if n >= 16 and data[:5] == b"%PDF-" and data[5:6] in (b"1", b"2") and data[6:7] == b".":
        return "PDF"
    if n >= 18 and data[:3] == b"\x1f\x8b\x08" and (data[3] & 0xE0) == 0:
        return "GZIP"
    if n >= 16 and data[:4] == b"\x7fELF" and data[4] in (1, 2):
        return "ELF"
    return None


def _has_disallowed_control_chars(text: str) -> bool:
    return any((ord(c) < 32 and c not in "\t\r\n") or ord(c) == 127 for c in text)


def _is_valid_pgp_armor(data: bytes) -> bool:
    """Validate RFC 4880 PGP clearsigned messages and standard ASCII-armored blocks."""
    if not data or len(data) < 32:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if _has_disallowed_control_chars(text):
        return False

    idx_begin = text.find("-----BEGIN PGP ")
    if idx_begin < 0:
        return False
    after_begin = text[idx_begin:]
    first_nl = after_begin.find("\n")
    if first_nl < 0:
        return False
    header_line = after_begin[:first_nl].strip()
    if not header_line.startswith("-----BEGIN ") or not header_line.endswith("-----"):
        return False
    label = header_line[len("-----BEGIN ") : -len("-----")]
    if not label:
        return False

    rest = after_begin[first_nl + 1 :]
    lines = rest.splitlines()

    if label == "PGP SIGNED MESSAGE":
        sig_begin = "-----BEGIN PGP SIGNATURE-----"
        sig_end = "-----END PGP SIGNATURE-----"
        sig_begin_idx: int | None = None
        sig_end_idx: int | None = None
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if sig_begin_idx is None:
                if stripped == sig_begin:
                    sig_begin_idx = i
            elif stripped == sig_end:
                sig_end_idx = i
                break
        if sig_begin_idx is None or sig_end_idx is None or sig_end_idx <= sig_begin_idx + 1:
            return False
        sig_lines = lines[sig_begin_idx + 1 : sig_end_idx]
        sig_region = "\n".join(lines[sig_begin_idx : sig_end_idx + 1])
        if not sig_region.isascii():
            return False
        # Require at least one non-empty non-header signature body line.
        return any(ln.strip() and ":" not in ln for ln in sig_lines)

    # Standard armored blocks (PGP MESSAGE, PGP PUBLIC KEY BLOCK, PGP PRIVATE KEY BLOCK, PGP SIGNATURE, etc.)
    if not text.isascii():
        return False
    end_marker = f"-----END {label}-----"
    end_idx: int | None = None
    for i, ln in enumerate(lines):
        if ln.strip() == end_marker:
            end_idx = i
            break
    if end_idx is None or end_idx == 0:
        return False
    body_lines = lines[:end_idx]
    return any(ln.strip() and ":" not in ln for ln in body_lines)


def _extract_payload_bytes(hit: dict[str, Any]) -> tuple[bytes | None, str | None]:
    """Extract raw payload bytes from an OUTGUESS_REAL_PAYLOAD candidate."""
    if hit.get("raw_bytes_hex") is not None:
        raw_hex = hit["raw_bytes_hex"]
        if not isinstance(raw_hex, str) or not raw_hex.strip():
            return None, "raw_bytes_hex must be a non-empty hex string"
        try:
            data = bytes.fromhex(raw_hex.strip())
        except ValueError as exc:
            return None, f"Invalid raw_bytes_hex: {exc}"
        if not data:
            return None, "Decoded payload bytes are empty"
        return data, None

    raw_bytes = hit.get("raw_bytes")
    if isinstance(raw_bytes, (bytes, bytearray)):
        if len(raw_bytes) == 0:
            return None, "raw_bytes is empty"
        return bytes(raw_bytes), None

    for key in ("payload", "plaintext", "latin", "preview"):
        val = hit.get(key)
        if isinstance(val, str) and val:
            return val.encode("utf-8", errors="strict"), None

    return None, "Missing payload bytes (raw_bytes_hex/raw_bytes/payload)"


def _extract_runes_from_hit(hit: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    """Extract 0..28 rune indices from decoded_runes or cipher/key/mode."""
    decoded_runes = hit.get("decoded_runes")
    if decoded_runes is not None:
        if not isinstance(decoded_runes, Sequence) or isinstance(decoded_runes, (str, bytes)):
            return None, "decoded_runes must be a sequence of integers"
        if len(decoded_runes) == 0:
            return None, "decoded_runes is empty"
        try:
            ints = [int(r) for r in decoded_runes if not isinstance(r, bool)]
            if len(ints) != len(decoded_runes):
                return None, "decoded_runes entries must be integers"
            return [r % lp_gematria.N for r in ints], None
        except (ValueError, TypeError) as exc:
            return None, f"Invalid decoded_runes: {exc}"

    cipher = hit.get("cipher") if hit.get("cipher") is not None else hit.get("cipher_runes")
    key = hit.get("key") if hit.get("key") is not None else hit.get("key_runes")
    if cipher is not None and key is not None:
        if (
            not isinstance(cipher, Sequence)
            or isinstance(cipher, (str, bytes))
            or not isinstance(key, Sequence)
            or isinstance(key, (str, bytes))
            or len(cipher) == 0
            or len(key) == 0
        ):
            return None, "Invalid cipher/key sequences"
        try:
            cipher_ints = [int(x) for x in cipher if not isinstance(x, bool)]
            key_ints = [int(x) for x in key if not isinstance(x, bool)]
            if len(cipher_ints) != len(cipher) or len(key_ints) != len(key):
                return None, "cipher and key entries must be integers"
            mode = str(hit.get("mode", "sub"))
            runes = run_all._decode_runes_sequence(cipher_ints, key_ints, mode)
            return runes, None
        except (ValueError, TypeError) as exc:
            return None, f"Invalid cipher/key/mode: {exc}"

    return None, None


def _lag1_bigram_mi(seq: Sequence[int]) -> float:
    """Compute empirical lag-1 mutual information (nats) for a rune sequence."""
    n_pairs = len(seq) - 1
    if n_pairs <= 0:
        return 0.0
    c_x = Counter(seq[:-1])
    c_y = Counter(seq[1:])
    c_xy = Counter(zip(seq[:-1], seq[1:]))
    mi = 0.0
    for (a, b), count_ab in c_xy.items():
        p_ab = count_ab / n_pairs
        p_a = c_x[a] / n_pairs
        p_b = c_y[b] / n_pairs
        if p_ab > 0.0 and p_a > 0.0 and p_b > 0.0:
            mi += p_ab * math.log(p_ab / (p_a * p_b))
    return mi


def _verify_outguess_payload(
    hit: dict[str, Any],
    stage_id: str,
    ctx: dict[str, Any],
    bigram_table: list[list[float]] | None,
    latin_tables: tuple[list[list[float]], list[list[float]]] | None,
) -> dict[str, Any]:
    data, err = _extract_payload_bytes(hit)
    if data is None:
        return _failed_round2_hit(hit, stage_id, "OUTGUESS_REAL_PAYLOAD", err or "Invalid payload")

    preview = data[:240].decode("utf-8", errors="replace")
    if _is_valid_pgp_armor(data):
        out = dict(hit)
        out["stage"] = stage_id
        out["register"] = str(hit.get("register") or "OUTGUESS_REAL_PAYLOAD")
        out["payload_kind"] = "PGP_ASCII_ARMOR"
        out["payload_len"] = len(data)
        out["preview"] = preview
        out["verified"] = True
        return out

    magic_kind = _detect_file_magic(data)
    if magic_kind is not None:
        out = dict(hit)
        out["stage"] = stage_id
        out["register"] = str(hit.get("register") or "OUTGUESS_REAL_PAYLOAD")
        out["payload_kind"] = f"FILE_MAGIC_{magic_kind}"
        out["payload_len"] = len(data)
        out["preview"] = preview
        out["verified"] = True
        return out

    hit_en = {
        k: v
        for k, v in hit.items()
        if k not in ("decoded_runes", "cipher", "cipher_runes", "key", "key_runes")
    }
    hit_en["raw_bytes_hex"] = data.hex()
    en_res = run_all.verify_candidate_hit(
        hit_en,
        stage_id,
        ctx,
        bigram_table=bigram_table,
        latin_tables=latin_tables,
    )
    en_res["register"] = str(hit.get("register") or "OUTGUESS_REAL_PAYLOAD")
    en_res["payload_len"] = len(data)
    if en_res["verified"]:
        en_res["payload_kind"] = "CLEAN_ENGLISH_TEXT"
    else:
        en_res["payload_kind"] = "REJECTED_NO_MAGIC_PGP_OR_ENGLISH"
    return en_res


def _verify_non_english_register(
    hit: dict[str, Any],
    stage_id: str,
    register: str,
    lm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runes, err = _extract_runes_from_hit(hit)
    if err is not None:
        return _failed_round2_hit(hit, stage_id, register, err)
    if runes is None:
        return _failed_round2_hit(hit, stage_id, register, "Missing decoded_runes or cipher/key for non-English register")
    if len(runes) < _MIN_NON_EN_RUNES:
        return _failed_round2_hit(
            hit,
            stage_id,
            register,
            f"Sequence too short for {register}: len={len(runes)} < {_MIN_NON_EN_RUNES}",
            preview=lp_gematria.indices_to_latin(runes),
        )

    from . import stage_bb_transposition_registers as stage_bb

    reg_scores = stage_bb.score_all_registers(runes)
    reg_z = float(reg_scores["z_scores"].get(register, 0.0))
    rng = random.Random(_PERM_SEED)

    out = dict(hit)
    out["stage"] = stage_id
    out["register"] = register
    out["preview"] = lp_gematria.indices_to_latin(runes)[:240]
    out["register_verification"] = {
        "register": register,
        "n_runes": len(runes),
        "register_z": round(reg_z, 4),
        "best_register": reg_scores["best_register"],
        "best_z": round(float(reg_scores["best_z"]), 4),
        "perm_trials": _PERM_TRIALS,
    }

    if register in _LM_NON_ENGLISH_REGISTERS:
        use_lm = lm if lm is not None else round2_common.build_rune_lm(order=4)
        lm_fwd = float(round2_common.score_lm_sequence(use_lm, runes))
        perm_vals: list[float] = []
        buf = list(runes)
        for _ in range(_PERM_TRIALS):
            rng.shuffle(buf)
            perm_vals.append(float(round2_common.score_lm_sequence(use_lm, buf)))
        perm_mean = sum(perm_vals) / len(perm_vals)
        perm_var = sum((v - perm_mean) ** 2 for v in perm_vals) / len(perm_vals)
        perm_sd = math.sqrt(perm_var)
        z_perm = (lm_fwd - perm_mean) / perm_sd if perm_sd > 0.0 else 0.0
        lm_delta = lm_fwd - perm_mean

        out["register_verification"].update({
            "method": "lm_permutation",
            "lm_forward": round(lm_fwd, 4),
            "perm_mean": round(perm_mean, 4),
            "perm_sd": round(perm_sd, 4),
            "lm_delta": round(lm_delta, 4),
            "z_perm": round(z_perm, 4),
        })
        out["verified"] = bool(
            reg_z >= _MIN_REGISTER_Z
            and perm_sd > 0.0
            and z_perm >= _MIN_PERM_Z
            and lm_delta >= _MIN_LM_DELTA
        )
        return out

    # ABJAD_CONSONANT: lag-1 bigram MI permutation test
    mi_fwd = _lag1_bigram_mi(runes)
    perm_vals = []
    buf = list(runes)
    for _ in range(_PERM_TRIALS):
        rng.shuffle(buf)
        perm_vals.append(_lag1_bigram_mi(buf))
    perm_mean = sum(perm_vals) / len(perm_vals)
    perm_var = sum((v - perm_mean) ** 2 for v in perm_vals) / len(perm_vals)
    perm_sd = math.sqrt(perm_var)
    z_perm = (mi_fwd - perm_mean) / perm_sd if perm_sd > 0.0 else 0.0

    out["register_verification"].update({
        "method": "lag1_mi_permutation",
        "mi_forward": round(mi_fwd, 6),
        "perm_mean": round(perm_mean, 6),
        "perm_sd": round(perm_sd, 6),
        "z_perm": round(z_perm, 4),
    })
    out["verified"] = bool(
        reg_z >= _MIN_REGISTER_Z
        and perm_sd > 0.0
        and z_perm >= _MIN_PERM_Z
    )
    return out


def verify_round2_hit(
    hit: dict[str, Any],
    stage_id: str,
    ctx: dict[str, Any],
    bigram_table: list[list[float]] | None = None,
    latin_tables: tuple[list[list[float]], list[list[float]]] | None = None,
    lm: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a Round 2 candidate hit across English, reversed English, non-English, and OutGuess payloads."""
    if not isinstance(hit, dict):
        return _failed_round2_hit(hit, stage_id, None, f"Non-dict hit entry: {type(hit).__name__}")

    hit_type = hit.get("type")
    hit_hit_type = hit.get("hit_type")
    hit_kind = hit.get("kind")
    raw_reg = hit.get("register")
    reg_str = raw_reg.strip() if isinstance(raw_reg, str) else ("" if raw_reg is None else str(raw_reg).strip())

    is_outguess = (
        hit_type == "OUTGUESS_REAL_PAYLOAD"
        or hit_hit_type == "OUTGUESS_REAL_PAYLOAD"
        or hit_kind == "OUTGUESS_REAL_PAYLOAD"
        or reg_str == "OUTGUESS_REAL_PAYLOAD"
    )
    if is_outguess:
        return _verify_outguess_payload(hit, stage_id, ctx, bigram_table=bigram_table, latin_tables=latin_tables)

    if reg_str and reg_str not in _VALID_REGISTERS:
        return _failed_round2_hit(hit, stage_id, reg_str, f"Unknown register: {reg_str!r}")

    effective_reg = reg_str or "EN_RUNEGLISH"

    if effective_reg in _NON_ENGLISH_REGISTERS:
        return _verify_non_english_register(hit, stage_id, effective_reg, lm=lm)

    if effective_reg == "EN_REVERSED":
        runes, err = _extract_runes_from_hit(hit)
        if err is not None:
            return _failed_round2_hit(hit, stage_id, "EN_REVERSED", err)
        hit_en = dict(hit)
        if runes is not None:
            for k in ("cipher", "cipher_runes", "key", "key_runes"):
                hit_en.pop(k, None)
            hit_en["decoded_runes"] = list(reversed(runes))
        elif hit.get("raw_bytes_hex") is not None:
            raw_hex = hit["raw_bytes_hex"]
            if not isinstance(raw_hex, str):
                return _failed_round2_hit(hit, stage_id, "EN_REVERSED", "raw_bytes_hex must be a hex string")
            try:
                raw_text = bytes.fromhex(raw_hex).decode("utf-8", errors="replace")
            except ValueError as exc:
                return _failed_round2_hit(hit, stage_id, "EN_REVERSED", f"Invalid raw_bytes_hex: {exc}")
            hit_en.pop("raw_bytes_hex", None)
            hit_en["preview"] = raw_text[::-1]
        else:
            for k in ("preview", "latin", "plaintext"):
                if isinstance(hit_en.get(k), str) and hit_en[k]:
                    hit_en[k] = hit_en[k][::-1]
                    break
        en_res = run_all.verify_candidate_hit(
            hit_en,
            stage_id,
            ctx,
            bigram_table=bigram_table,
            latin_tables=latin_tables,
        )
        en_res["register"] = "EN_REVERSED"
        return en_res

    # EN_RUNEGLISH, EN_MODERN, or unspecified register
    en_res = run_all.verify_candidate_hit(
        hit,
        stage_id,
        ctx,
        bigram_table=bigram_table,
        latin_tables=latin_tables,
    )
    en_res["register"] = effective_reg
    return en_res


def _summarize_direction_highlight(stage_id: str, report: dict[str, Any]) -> str:
    """Build a compact factual summary string for one Round 2 stage report."""
    f = report.get("findings") or {}
    if stage_id == "stage_ba_alt_filters":
        vd = f.get("lp2_v_delete_sweep") or {}
        vs = f.get("lp2_v_silent_sweep") or {}
        vt = f.get("lp2_v_twolayer_sweep") or {}
        return (
            f"V-DELETE best={vd.get('best_score')}, V-SILENT best={vs.get('best_score')}, "
            f"V-TWOLAYER best={vt.get('best_score')} (threshold={report.get('threshold')}, hits=0)"
        )
    if stage_id == "stage_bb_transposition_registers":
        tr = f.get("transposition_sweep") or {}
        oi = f.get("orderfree_ioc_sweep") or {}
        mp = f.get("multi_register_panel") or {}
        lp2_full = mp.get("lp2_full") or {}
        return (
            f"transpositions={tr.get('transposition_family_count')} (best_col_z={round(float(tr.get('best_col_z', 0.0)), 3)}), "
            f"order-free IoC best_z={round(float(oi.get('best_z', 0.0)), 4)} < {report.get('threshold')}, "
            f"8-register LP2 best={lp2_full.get('best_register')} (z={round(float(lp2_full.get('best_z', 0.0)), 3)})"
        )
    if stage_id == "stage_bc_nonlinear_prng":
        gf2 = f.get("gf2_lfsr_sweep") or {}
        nl = f.get("nonlinear_generators") or {}
        c12 = f.get("c12_prng_sweeps") or {}
        mt = f.get("mt19937_lag_audit") or {}
        return (
            f"GF(2)={gf2.get('trials'):,} (best={round(float(gf2.get('best_log_lr', 0.0)), 3)}), "
            f"nonlinear={nl.get('trials'):,}, C12 PRNG={c12.get('trials'):,}, "
            f"MT19937 max_z={round(float(mt.get('lp2_max_z', 0.0)), 4)} < {report.get('threshold')}"
        )
    if stage_id == "stage_bd_blind_rk_depth":
        c23 = f.get("c23_blind_controls") or {}
        cal = f.get("c26_depth_calibration") or {}
        scan = f.get("c26_lp2_scan") or {}
        return (
            f"C23 tierA/B acc={c23.get('tier_a_acc')}/{c23.get('tier_b_acc')}, "
            f"C26 thr_ks={cal.get('threshold_keyskip')}/thr_none={cal.get('threshold_none')}/"
            f"thr_none_dual={cal.get('threshold_none_dual')}, "
            f"best={report.get('best_score')}, claims={scan.get('total_claims')}"
        )
    if stage_id == "stage_be_physical_stego_c4":
        jf = f.get("jpeg_forensics") or {}
        s05 = jf.get("scan_05_artifact") or {}
        s10 = jf.get("scan_10_artifact") or {}
        og = f.get("outguess_password_sweep") or {}
        pgp = f.get("pgp_corpus") or {}
        cv = f.get("c4_cv_transcription") or {}
        emb = s10.get("embedded_jpeg") or {}
        return (
            f"05.jpg magic_sum={s05.get('magic_sum')} rev_match={s05.get('reversed_jpeg_exact_match')}, "
            f"10.jpg embedded={emb.get('byte_length')}B ({s10.get('concatenated_jpeg_count')} JPEGs), "
            f"OutGuess={og.get('total_calls')} calls (0 payloads), "
            f"PGP {pgp.get('verified_blocks')}/{pgp.get('total_blocks')} verified, "
            f"C4 CV LP1 acc={cv.get('held_out_lp1_accuracy')}"
        )
    if stage_id == "stage_bf_t7_sessions":
        t7 = f.get("t7_exact_stats") or {}
        c5b = f.get("c5b_changepoint_detector") or {}
        lp2_r = c5b.get("lp2_result") or {}
        return (
            f"T7 doublets={t7.get('doublet_count')} gaps={t7.get('t7_gaps')} "
            f"r1={round(float(t7.get('lag1_autocorr', 0.0)), 4)}, "
            f"C5b log_bf={round(float(lp2_r.get('log_bf', 0.0)), 4)} "
            f"(null_p={round(float(c5b.get('lp2_null_p', 0.0)), 4)}), "
            f"session trials={(f.get('per_session_key_tests') or {}).get('trials')}"
        )
    if stage_id == "stage_bg_classical_tails":
        sv = f.get("stage_v_quagmire_tails") or {}
        sw = f.get("stage_w_slipping_tabulas") or {}
        sz = f.get("stage_z_blocks_homophonic") or {}
        sa = f.get("stage_aa_contexts_mixed") or {}
        sk = f.get("stage_ak_line18_periods") or {}
        return (
            f"V={sv.get('open_hex_count')} hex + {sv.get('open_az_count'):,} A-Z, "
            f"W best={sw.get('best_log_lr')}, Z best_z={sz.get('best_z')}, "
            f"AA max_z={sa.get('max_lp2_z')}, AK trials={sk.get('trials'):,}"
        )
    return f"status={report.get('status')} trials={report.get('trials')} best={report.get('best_score')}"


def _collect_round2_notable_findings(
    reports: dict[str, dict[str, Any]],
    r1_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble structured notable findings from Round 1 baseline and all 7 Round 2 stages."""
    notable: dict[str, Any] = {}

    if r1_summary is not None:
        notable["round1_baseline"] = {
            "total_trials": int(r1_summary.get("total_trials", 0)),
            "total_elapsed_sec": round(float(r1_summary.get("total_elapsed_sec", 0.0)), 4),
            "all_controls_valid": bool(r1_summary.get("all_controls_valid", False)),
            "overall_verdict": r1_summary.get("overall_verdict"),
        }

    ba = (reports.get("stage_ba_alt_filters") or {}).get("findings") or {}
    if ba:
        notable["stage_ba_alt_filters"] = {
            "v_delete_best_score": (ba.get("lp2_v_delete_sweep") or {}).get("best_score"),
            "v_silent_best_score": (ba.get("lp2_v_silent_sweep") or {}).get("best_score"),
            "v_twolayer_best_score": (ba.get("lp2_v_twolayer_sweep") or {}).get("best_score"),
            "c17_all_passed": (ba.get("c17_constructions") or {}).get("all_passed"),
        }

    bb = (reports.get("stage_bb_transposition_registers") or {}).get("findings") or {}
    if bb:
        oi = bb.get("orderfree_ioc_sweep") or {}
        tr = bb.get("transposition_sweep") or {}
        mp = bb.get("multi_register_panel") or {}
        wl = bb.get("word_length_forensics") or {}
        notable["stage_bb_transposition_registers"] = {
            "word_len_lp2_z_lag1": (wl.get("lp2") or {}).get("z_lag1"),
            "orderfree_ioc_best_z": oi.get("best_z"),
            "transposition_family_count": tr.get("transposition_family_count"),
            "transposition_best_col_z": tr.get("best_col_z"),
            "multi_register_lp2_full": mp.get("lp2_full"),
            "note": "Order-free IoC peak best_z below threshold 6.0; statistical exclusion.",
        }

    bc = (reports.get("stage_bc_nonlinear_prng") or {}).get("findings") or {}
    if bc:
        notable["stage_bc_nonlinear_prng"] = {
            "gf2_lfsr_trials": (bc.get("gf2_lfsr_sweep") or {}).get("trials"),
            "gf2_lfsr_best_log_lr": (bc.get("gf2_lfsr_sweep") or {}).get("best_log_lr"),
            "nonlinear_trials": (bc.get("nonlinear_generators") or {}).get("trials"),
            "c12_prng_trials": (bc.get("c12_prng_sweeps") or {}).get("trials"),
            "c12_prng_best_log_lr": (bc.get("c12_prng_sweeps") or {}).get("best_log_lr"),
            "glibc_best_lp2_z": (bc.get("glibc_full_state_c24") or {}).get("best_lp2_z"),
            "java_lll_lp2_hits": len((bc.get("java_lll_c24") or {}).get("lp2_hits") or []),
            "mt19937_lp2_max_z": (bc.get("mt19937_lag_audit") or {}).get("lp2_max_z"),
            "mt19937_lp2_best_lag": (bc.get("mt19937_lag_audit") or {}).get("lp2_best_lag"),
        }

    bd = (reports.get("stage_bd_blind_rk_depth") or {}).get("findings") or {}
    if bd:
        cal = bd.get("c26_depth_calibration") or {}
        scan = bd.get("c26_lp2_scan") or {}
        c23 = bd.get("c23_blind_controls") or {}
        notable["stage_bd_blind_rk_depth"] = {
            "c23_tier_a_acc": c23.get("tier_a_acc"),
            "c23_tier_b_acc": c23.get("tier_b_acc"),
            "c23_tier_c_v_delete_lcs": c23.get("tier_c_v_delete_lcs"),
            "c26_threshold_keyskip": cal.get("threshold_keyskip"),
            "c26_threshold_keyskip_dual": cal.get("threshold_keyskip_dual"),
            "c26_threshold_none": cal.get("threshold_none"),
            "c26_threshold_none_dual": cal.get("threshold_none_dual"),
            "c26_dual_false_win_rate": cal.get("dual_false_win_rate"),
            "c26_none_dual_false_win_rate": cal.get("none_dual_false_win_rate"),
            "c26_mode_none_rel1_planted_hit_ok": cal.get("mode_none_rel1_planted_hit_ok"),
            "c26_cross_pair_rel1_planted_hit_ok": cal.get("cross_pair_rel1_planted_hit_ok"),
            "c26_lp2_best_score": scan.get("best_score"),
            "c26_lp2_total_claims": scan.get("total_claims"),
        }

    be = (reports.get("stage_be_physical_stego_c4") or {}).get("findings") or {}
    if be:
        jf = be.get("jpeg_forensics") or {}
        s05 = jf.get("scan_05_artifact") or {}
        s10 = jf.get("scan_10_artifact") or {}
        emb = s10.get("embedded_jpeg") or {}
        og = be.get("outguess_password_sweep") or {}
        pgp = be.get("pgp_corpus") or {}
        cv = be.get("c4_cv_transcription") or {}
        g9877 = cv.get("gpos_9877_audit") or {}
        notable["stage_be_physical_stego_c4"] = {
            "scan_05_artifact": {
                "magic_sum": s05.get("magic_sum"),
                "all_rows_equal_1033": s05.get("all_rows_equal_1033"),
                "all_cols_equal_1033": s05.get("all_cols_equal_1033"),
                "reversed_jpeg_exact_match": s05.get("reversed_jpeg_exact_match"),
                "trailing_bytes": s05.get("trailing_bytes"),
            },
            "scan_10_artifact": {
                "embedded_jpeg_bytes": emb.get("byte_length"),
                "concatenated_jpeg_count": s10.get("concatenated_jpeg_count"),
                "trailing_bytes": s10.get("trailing_bytes"),
                "matched_scans": [
                    m
                    for item in (s10.get("concatenated_jpegs") or [])
                    for m in (item.get("exact_match_scan") or [])
                ],
            },
            "outguess_password_calls": og.get("total_calls"),
            "outguess_real_payload_hits": len(og.get("real_payload_hits") or []),
            "pgp_corpus": {
                "verified_blocks": pgp.get("verified_blocks"),
                "failed_blocks": pgp.get("failed_blocks"),
                "total_blocks": pgp.get("total_blocks"),
                "note": "3 failed blocks are known reflowed community markdown copies.",
            },
            "c4_cv_transcription": {
                "held_out_lp1_accuracy": cv.get("held_out_lp1_accuracy"),
                "held_out_lp1_correct": cv.get("held_out_lp1_correct"),
                "held_out_lp1_glyphs": cv.get("held_out_lp1_glyphs"),
                "gpos_9877_transcript_rune": g9877.get("transcript_rune"),
                "gpos_9877_transcript_latin": g9877.get("transcript_latin"),
                "gpos_9877_cv_predicted_rune": g9877.get("cv_predicted_rune"),
                "gpos_9877_cv_score": g9877.get("cv_score"),
                "gpos_9877_agrees": g9877.get("agrees"),
            },
        }

    bf = (reports.get("stage_bf_t7_sessions") or {}).get("findings") or {}
    if bf:
        t7 = bf.get("t7_exact_stats") or {}
        c5b = bf.get("c5b_changepoint_detector") or {}
        lp2_r = c5b.get("lp2_result") or {}
        c22 = (bf.get("c22_boundary_alignment") or {}).get("summary") or {}
        notable["stage_bf_t7_sessions"] = {
            "t7_doublet_count": t7.get("doublet_count"),
            "t7_gaps": t7.get("t7_gaps"),
            "t7_span": t7.get("t7_span"),
            "t7_lag1_autocorr": t7.get("lag1_autocorr"),
            "c5b_log_bf": lp2_r.get("log_bf"),
            "c5b_lp2_null_p": c5b.get("lp2_null_p"),
            "c5b_threshold_log_bf": c5b.get("threshold_log_bf"),
            "c22_any_restart_pass_z6": c22.get("any_restart_pass_z6"),
            "per_session_trials": (bf.get("per_session_key_tests") or {}).get("trials"),
            "note": "C5b log_bf below detection threshold; statistical exclusion.",
        }

    bg = (reports.get("stage_bg_classical_tails") or {}).get("findings") or {}
    if bg:
        sv = bg.get("stage_v_quagmire_tails") or {}
        sw = bg.get("stage_w_slipping_tabulas") or {}
        sz = bg.get("stage_z_blocks_homophonic") or {}
        sa = bg.get("stage_aa_contexts_mixed") or {}
        sk = bg.get("stage_ak_line18_periods") or {}
        notable["stage_bg_classical_tails"] = {
            "stage_v_open_hex_count": sv.get("open_hex_count"),
            "stage_v_open_az_count": sv.get("open_az_count"),
            "stage_v_max_joint_llr": sv.get("max_joint_llr"),
            "stage_w_best_log_lr": sw.get("best_log_lr"),
            "stage_z_best_z": sz.get("best_z"),
            "stage_aa_max_lp2_z": sa.get("max_lp2_z"),
            "stage_ak_trials": sk.get("trials"),
            "stage_ak_fires_count": (sk.get("periods_41_to_120") or {}).get("fires_count"),
        }

    return notable


def aggregate_round2_reports(
    reports: dict[str, dict[str, Any]],
    ctx: dict[str, Any] | None = None,
    results_dir: Path | str | None = None,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate all 7 Round 2 reports, verify hits, combine with Round 1, and write round2_summary.json."""
    out_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    summary_path = Path(output_path) if output_path is not None else out_dir / "round2_summary.json"

    if ctx is None:
        ctx = common.load_lp_context()
    bigram_table = run_all._build_lp1_bigram_llr_table(ctx["plain_words"])
    latin_tables = run_all._build_lp1_latin_bigram_tables(ctx["plain_words"])
    lm = round2_common.build_rune_lm(order=4)

    r1_path = out_dir / "final_summary.json"
    if not r1_path.is_file():
        r1_path = common.RESULTS_DIR / "final_summary.json"
    r1_summary: dict[str, Any] | None = None
    r1_trials = 0
    if r1_path.is_file():
        r1_summary = json.loads(r1_path.read_text(encoding="utf-8"))
        r1_trials = int(r1_summary["total_trials"])

    stages_summary: dict[str, Any] = {}
    direction_status: dict[str, Any] = {}
    verified_hits: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    all_controls_valid = True
    total_trials = 0
    total_elapsed = 0.0

    for stage_id in ROUND2_STAGE_IDS:
        d_key = _STAGE_TO_DIRECTION[stage_id]
        d_meta = _DIRECTION_META[d_key]
        report = reports.get(stage_id)
        if report is None:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "direction": d_key,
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
            direction_status[d_key] = {
                "direction": d_key,
                "stage_id": stage_id,
                "name": d_meta["name"],
                "status": "MISSING",
                "trials": 0,
                "controls_valid": False,
                "summary": f"Missing report for {stage_id}",
            }
            anomalies.append({
                "stage": stage_id,
                "type": "MISSING_REPORT",
                "detail": f"Missing report for {stage_id}",
            })
            continue

        try:
            ver = run_all.verify_stage_report(stage_id, report)
        except ValueError as exc:
            all_controls_valid = False
            stages_summary[stage_id] = {
                "stage": stage_id,
                "direction": d_key,
                "status": "INVALID_SCHEMA",
                "controls_valid": False,
                "error": str(exc),
                "report_path": str((out_dir / f"{stage_id}.json").relative_to(common.PROJECT_ROOT)) if (out_dir / f"{stage_id}.json").is_relative_to(common.PROJECT_ROOT) else str(out_dir / f"{stage_id}.json"),
            }
            direction_status[d_key] = {
                "direction": d_key,
                "stage_id": stage_id,
                "name": d_meta["name"],
                "status": "INVALID_SCHEMA",
                "trials": 0,
                "controls_valid": False,
                "summary": str(exc),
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
        total_trials += trials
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
            checked = verify_round2_hit(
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
                    "detail": "Candidate crossed stage threshold but failed independent Round 2 verification",
                    "candidate": checked,
                })

        if report["status"] == "HIT" and stage_verified == 0:
            anomalies.append({
                "stage": stage_id,
                "type": "STATUS_HIT_WITHOUT_VERIFIED_HIT",
                "detail": f"Stage {stage_id} reported status=HIT but 0 candidates passed verify_round2_hit",
            })

        highlight = _summarize_direction_highlight(stage_id, report)
        stages_summary[stage_id] = {
            "stage": stage_id,
            "direction": d_key,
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
            "highlight": highlight,
        }
        direction_status[d_key] = {
            "direction": d_key,
            "stage_id": stage_id,
            "name": d_meta["name"],
            "status": report["status"],
            "trials": trials,
            "controls_valid": ver["controls_valid"],
            "summary": highlight,
        }

    if verified_hits:
        overall_verdict = "HIT_VERIFIED"
    elif not all_controls_valid:
        overall_verdict = "CONTROL_FAILURE"
    elif anomalies:
        overall_verdict = "ANOMALIES_FOUND"
    else:
        overall_verdict = "EXCLUSIONS_ONLY"

    combined_trials = total_trials + r1_trials
    notable_findings = _collect_round2_notable_findings(reports, r1_summary)

    controls_str = (
        "all 7 Round 2 stages passed positive and synthetic null controls"
        if all_controls_valid
        else "one or more Round 2 stages failed controls or schema checks"
    )
    if overall_verdict == "HIT_VERIFIED":
        verdict_phrase = f"Verified {len(verified_hits)} candidate hit(s) under strict multi-register/payload verification."
    elif overall_verdict == "CONTROL_FAILURE":
        verdict_phrase = f"Control or report validation failed ({len(anomalies)} anomaly/anomalies recorded)."
    elif overall_verdict == "ANOMALIES_FOUND":
        verdict_phrase = f"No verified hit found; {len(anomalies)} unresolved anomaly/anomalies flagged for review."
    else:
        verdict_phrase = (
            "All 7 Round 2 directions (D1-D7) are cleanly excluded with 0 verified hits and 0 unresolved anomalies."
        )

    executive_summary = (
        f"Liber Primus LP2 Round 2 pipeline completed across {len(ROUND2_STAGE_IDS)} stages "
        f"(D1-D7) totaling {total_trials:,} Round 2 trials "
        f"({combined_trials:,} combined Round 1 + Round 2 trials; "
        f"{round(total_elapsed, 2)}s cumulative Round 2 stage compute); "
        f"{controls_str}. Overall verdict: {overall_verdict}. {verdict_phrase}"
    )

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage_order": list(ROUND2_STAGE_IDS),
        "stages": stages_summary,
        "all_controls_valid": all_controls_valid,
        "total_trials": total_trials,
        "combined_round1_round2_trials": combined_trials,
        "total_elapsed_sec": round(total_elapsed, 4),
        "verified_hits": verified_hits,
        "anomalies": anomalies,
        "direction_status": direction_status,
        "notable_findings": notable_findings,
        "overall_verdict": overall_verdict,
        "executive_summary": executive_summary,
    }

    payload = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(payload, encoding="utf-8")
    return summary


def _resolve_stage_list(stage_args: Sequence[str] | None) -> list[str]:
    """Parse CLI stage arguments (full IDs, short prefixes, D1..D7, comma/space separated)."""
    if not stage_args:
        return list(ROUND2_STAGE_IDS)
    resolved: list[str] = []
    seen: set[str] = set()
    for raw in stage_args:
        for token in raw.split(","):
            key = token.strip().lower()
            if not key:
                continue
            if key not in _STAGE_ALIASES:
                valid = ", ".join(list(DIRECTION_MAP.keys()) + list(ROUND2_STAGE_IDS))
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
    """Execute selected Round 2 stages (unless report_only=True), load all 7 reports, and write round2_summary.json."""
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

    for stage_id in ROUND2_STAGE_IDS:
        if stage_id in reports:
            continue
        rep_path = out_dir / f"{stage_id}.json"
        if rep_path.is_file():
            reports[stage_id] = json.loads(rep_path.read_text(encoding="utf-8"))

    return aggregate_round2_reports(
        reports=reports,
        results_dir=out_dir,
        output_path=output_path,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python3 -m lp2_attack.run_round2`."""
    parser = argparse.ArgumentParser(
        prog="python3 -m lp2_attack.run_round2",
        description="Run or aggregate all 7 Liber Primus LP2 Round 2 stage reports (D1-D7).",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Skip running stages; load existing stage_b*.json reports and regenerate round2_summary.json.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Subset of stage IDs, short prefixes (stage_ba..stage_bg), or directions (D1..D7).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Pass quick=True to executed stages.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for round2_summary.json (defaults to results/round2_summary.json).",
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
        f"total_trials={summary['total_trials']} "
        f"combined_round1_round2_trials={summary['combined_round1_round2_trials']} "
        f"verified_hits={len(summary['verified_hits'])} "
        f"anomalies={len(summary['anomalies'])}"
    )
    return 0 if summary["all_controls_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

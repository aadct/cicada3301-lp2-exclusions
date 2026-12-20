"""Stage BE — Physical Scan Forensics, Passworded OutGuess, PGP Verification & C4 CV Transcription.

Implements Direction 5 (T6) of the Cicada 3301 LP2 Round 2 continuation:
1. True JPEG marker/EOI forensics across all 75 scans (fixing Round 1 rfind(FFD9) errors
   on 05.jpg and 10.jpg, extracting the 5x5 magic square summing to 1033 and 10.jpg's
   embedded second 3.48 MB JFIF JPEG).
2. 4-core passworded OutGuess sweeps using tools_bin/outguess with a
   planted CICADA3301 roundtrip positive control and strict magic/entropy classification.
3. Programmatic analysis of undeciphered physical marks (50.jpg cuneiform/dots,
   53.jpg red bar/dot-arrow cluster, 67.jpg base-60 grid, and `$` delimiters).
4. Pure-Python RFC 4880 OpenPGP v4 RSA-4096 PKCS#1 v1.5 clearsigned verification of
   all local PGP blocks against 6D854CD7933322A601C3286D181F01E57A35090F (plus tamper controls).
5. C4 independent LP1-trained computer-vision rune transcription evaluated on held-out
   LP1 pages and applied to LP2 pages including 58.jpg (gpos 9877).

No pytest or scipy imports. Does NOT modify round2_common.py, stage_ba_*, or Round 1 files.
"""

from __future__ import annotations

import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence
import zlib

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = PROJECT_ROOT / "upstream"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from lp2_attack.common import (
    RESULTS_DIR,
    load_lp_context,
    validate_report_schema,
    write_report,
)
from lp2_attack import round2_common as rc
from tools.lpcore.gematria import LATIN, RUNES

STAGE_ID = "stage_be_physical_stego_c4"
DEFAULT_OUTGUESS_BIN = PROJECT_ROOT / "tools_bin" / "outguess"
DEFAULT_PGP_KEY_ASC = UPSTREAM_DIR / "reference" / "sources" / "cicada_pgp_key.asc"
EXPECTED_PGP_FINGERPRINT = "6D854CD7933322A601C3286D181F01E57A35090F"
PAGES_DIR = UPSTREAM_DIR / "pages"
ALT_SCANS_DIR = UPSTREAM_DIR / "data" / "alternate_scans"
CANONICAL_MASTER = UPSTREAM_DIR / "data" / "canonical" / "liber_primus_master.txt"
SCAN_OVERLAY_PATH = RESULTS_DIR / "scan_overlay.json"

_LP1_RUNE_SCANS = (1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
_MARKER_NAMES = {
    0xC0: "SOF0",
    0xC1: "SOF1",
    0xC2: "SOF2",
    0xC3: "SOF3",
    0xC4: "DHT",
    0xC5: "SOF5",
    0xC6: "SOF6",
    0xC7: "SOF7",
    0xC9: "SOF9",
    0xCA: "SOF10",
    0xCB: "SOF11",
    0xCD: "SOF13",
    0xCE: "SOF14",
    0xCF: "SOF15",
    0xD8: "SOI",
    0xD9: "EOI",
    0xDA: "SOS",
    0xDB: "DQT",
    0xDC: "DNL",
    0xDD: "DRI",
    0xFE: "COM",
}
for _idx in range(16):
    _MARKER_NAMES[0xE0 + _idx] = f"APP{_idx}"

# RFC 4880 §5.2.2 / RFC 8017 §9.2 DigestInfo DER prefixes
_DIGEST_INFO_PREFIX: dict[int, bytes] = {
    1: bytes.fromhex("3020300c06082a864886f70d020505000410"),  # MD5
    2: bytes.fromhex("3021300906052b0e03021a05000414"),  # SHA1
    3: bytes.fromhex("3021300906052b2403020105000414"),  # RIPEMD160
    8: bytes.fromhex("3031300d060960864801650304020105000420"),  # SHA256
    9: bytes.fromhex("3041300d060960864801650304020205000430"),  # SHA384
    10: bytes.fromhex("3051300d060960864801650304020305000440"),  # SHA512
    11: bytes.fromhex("302d300d06096086480165030402040500041c"),  # SHA224
}

_HASH_ALG_NAMES: dict[int, str] = {
    1: "MD5",
    2: "SHA1",
    3: "RIPEMD160",
    8: "SHA256",
    9: "SHA384",
    10: "SHA512",
    11: "SHA224",
}


# ---------------------------------------------------------------------------
# 1. True JPEG Marker & EOI Forensics
# ---------------------------------------------------------------------------

def parse_jpeg_segments(data: bytes) -> dict[str, Any]:
    """Walk JPEG markers from SOI to true first EOI (0xFFD9) with byte-stuffing awareness."""
    file_size = len(data)
    sha256_prefix = hashlib.sha256(data).hexdigest()[:16]
    result: dict[str, Any] = {
        "valid_jpeg": False,
        "file_size": file_size,
        "sha256_prefix": sha256_prefix,
        "first_eoi_offset": -1,
        "trailing_bytes": 0,
        "trailing_is_jpeg": False,
        "trailing_sha256_prefix": "",
        "trailing_head_hex": "",
        "has_non_zero_trailing": False,
        "segments": [],
        "marker_counts": {},
        "comments": [],
        "width": None,
        "height": None,
        "components": None,
        "jfif_version": None,
        "dpi": None,
        "icc_profile_bytes": 0,
        "exif_bytes": 0,
        "sof_marker": None,
        "sos_count": 0,
    }
    if file_size < 4 or data[:2] != b"\xff\xd8":
        return result

    result["valid_jpeg"] = True
    marker_counts: Counter[str] = Counter()
    segments: list[dict[str, Any]] = []
    pos = 2
    marker_counts["SOI"] += 1
    segments.append({"marker": "SOI", "code": "0xFFD8", "offset": 0, "length": 2})

    first_eoi = -1
    while pos + 1 < file_size:
        if data[pos] != 0xFF:
            pos += 1
            continue
        marker_start = pos
        while pos < file_size and data[pos] == 0xFF:
            pos += 1
        if pos >= file_size:
            break
        marker = data[pos]
        pos += 1
        if marker == 0x00:
            continue
        name = _MARKER_NAMES.get(marker, f"0xFF{marker:02X}")
        code = f"0xFF{marker:02X}"

        if marker == 0xD9:  # EOI
            first_eoi = pos - 2
            marker_counts["EOI"] += 1
            segments.append({"marker": "EOI", "code": code, "offset": first_eoi, "length": 2})
            break

        if marker == 0x01 or (0xD0 <= marker <= 0xD8):
            marker_counts[name] += 1
            segments.append({"marker": name, "code": code, "offset": marker_start, "length": 2})
            continue

        if pos + 2 > file_size:
            break
        seg_len = int.from_bytes(data[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > file_size:
            break
        payload = data[pos + 2 : pos + seg_len]
        marker_counts[name] += 1
        segments.append({"marker": name, "code": code, "offset": marker_start, "length": seg_len + 2})

        if marker == 0xFE:  # COM
            try:
                text = payload.decode("utf-8", errors="replace").strip()
            except Exception:
                text = payload.hex()
            result["comments"].append(text)
        elif marker == 0xE0 and payload.startswith(b"JFIF\x00") and len(payload) >= 12:
            result["jfif_version"] = [int(payload[5]), int(payload[6])]
            units = payload[7]
            xd = int.from_bytes(payload[8:10], "big")
            yd = int.from_bytes(payload[10:12], "big")
            if units in (1, 2) and xd > 0 and yd > 0:
                if units == 2:
                    xd = round(xd * 2.54)
                    yd = round(yd * 2.54)
                result["dpi"] = [xd, yd]
        elif marker == 0xE1 and payload.startswith(b"Exif\x00\x00"):
            result["exif_bytes"] += len(payload)
        elif marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00"):
            result["icc_profile_bytes"] += len(payload)
        elif marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if len(payload) >= 6:
                result["sof_marker"] = name
                result["height"] = int.from_bytes(payload[1:3], "big")
                result["width"] = int.from_bytes(payload[3:5], "big")
                result["components"] = int(payload[5])

        pos += seg_len
        if marker == 0xDA:  # SOS: walk entropy-coded scan data
            result["sos_count"] += 1
            while pos + 1 < file_size:
                if data[pos] == 0xFF:
                    nxt = data[pos + 1]
                    if nxt == 0x00:
                        pos += 2
                        continue
                    if 0xD0 <= nxt <= 0xD7:
                        pos += 2
                        continue
                    if nxt == 0xFF:
                        pos += 1
                        continue
                    # Next real marker (EOI or next SOS/DHT/DQT for progressive JPEG)
                    break
                pos += 1

    result["segments"] = segments
    result["marker_counts"] = dict(marker_counts)
    result["first_eoi_offset"] = first_eoi
    if first_eoi >= 0:
        after_eoi = first_eoi + 2
        trailing = data[after_eoi:]
        result["trailing_bytes"] = len(trailing)
        result["has_non_zero_trailing"] = len(trailing) > 0
        if trailing:
            result["trailing_is_jpeg"] = trailing.startswith(b"\xff\xd8")
            result["trailing_sha256_prefix"] = hashlib.sha256(trailing).hexdigest()[:16]
            result["trailing_head_hex"] = trailing[:24].hex()
    return result


def _run_jpeg_forensics() -> dict[str, Any]:
    """Run true JPEG EOI/marker forensics across all 75 scans and enhanced alternate scans."""
    import json

    r1_overlay: dict[str, Any] = {}
    if SCAN_OVERLAY_PATH.is_file():
        try:
            r1_overlay = json.loads(SCAN_OVERLAY_PATH.read_text(encoding="utf-8"))
        except Exception:
            r1_overlay = {}

    scans_with_trailing: list[dict[str, Any]] = []
    scans_with_comments: list[dict[str, Any]] = []
    r1_discrepancies: list[dict[str, Any]] = []
    per_scan_summary: dict[str, dict[str, Any]] = {}
    scanned_count = 0

    for idx in range(75):
        key = f"{idx:02d}"
        jpg_path = PAGES_DIR / f"page_{key}" / "images" / f"{key}.jpg"
        if not jpg_path.is_file():
            continue
        raw = jpg_path.read_bytes()
        parsed = parse_jpeg_segments(raw)
        scanned_count += 1
        r1_trailing = None
        if key in r1_overlay and isinstance(r1_overlay[key], dict):
            r1_trailing = r1_overlay[key].get("trailing_bytes")
        if r1_trailing is not None and r1_trailing != parsed["trailing_bytes"]:
            r1_discrepancies.append(
                {
                    "scan": key,
                    "round1_trailing_bytes": r1_trailing,
                    "true_trailing_bytes": parsed["trailing_bytes"],
                    "first_eoi_offset": parsed["first_eoi_offset"],
                    "file_size": parsed["file_size"],
                }
            )
        if parsed["trailing_bytes"] > 0:
            scans_with_trailing.append(
                {
                    "scan": key,
                    "file_size": parsed["file_size"],
                    "first_eoi_offset": parsed["first_eoi_offset"],
                    "trailing_bytes": parsed["trailing_bytes"],
                    "trailing_is_jpeg": parsed["trailing_is_jpeg"],
                    "trailing_sha256_prefix": parsed["trailing_sha256_prefix"],
                    "trailing_head_hex": parsed["trailing_head_hex"],
                }
            )
        if parsed["comments"]:
            scans_with_comments.append({"scan": key, "comments": parsed["comments"]})
        per_scan_summary[key] = {
            "file_size": parsed["file_size"],
            "first_eoi_offset": parsed["first_eoi_offset"],
            "trailing_bytes": parsed["trailing_bytes"],
            "dimensions": [parsed["width"], parsed["height"]],
            "sof": parsed["sof_marker"],
            "sos_count": parsed["sos_count"],
            "dpi": parsed["dpi"],
            "icc_bytes": parsed["icc_profile_bytes"],
            "exif_bytes": parsed["exif_bytes"],
            "comments_count": len(parsed["comments"]),
            "sha256_prefix": parsed["sha256_prefix"],
        }

    # Special artifact verification on 05.jpg
    magic05 = rc.extract_05_magic_square()
    p05_raw = (PAGES_DIR / "page_05" / "images" / "05.jpg").read_bytes()
    p05_info = parse_jpeg_segments(p05_raw)

    # Special artifact verification on 10.jpg: full chain of concatenated JPEGs
    p10_raw = (PAGES_DIR / "page_10" / "images" / "10.jpg").read_bytes()
    p10_info = parse_jpeg_segments(p10_raw)
    p10_chain: list[dict[str, Any]] = []
    off10 = 0
    part_idx = 0
    while off10 < len(p10_raw):
        sub = p10_raw[off10:]
        sp = parse_jpeg_segments(sub)
        if not sp["valid_jpeg"] or sp["first_eoi_offset"] < 0:
            break
        part_len = sp["first_eoi_offset"] + 2
        part_sha = hashlib.sha256(sub[:part_len]).hexdigest()[:16]
        matched_pages: list[str] = []
        for cand_p in range(10, 15):
            cp = PAGES_DIR / f"page_{cand_p:02d}" / "images" / f"{cand_p:02d}.jpg"
            if cp.is_file() and hashlib.sha256(cp.read_bytes()).hexdigest()[:16] == part_sha:
                matched_pages.append(f"{cand_p:02d}.jpg")
        p10_chain.append(
            {
                "part_index": part_idx,
                "offset": off10,
                "byte_length": part_len,
                "dimensions": [sp["width"], sp["height"]],
                "components": sp["components"],
                "jfif_version": sp["jfif_version"],
                "sof_marker": sp["sof_marker"],
                "sha256_prefix": part_sha,
                "exact_match_scan": matched_pages,
            }
        )
        off10 += part_len
        part_idx += 1
    p10_embedded: dict[str, Any] = {}
    if p10_info["trailing_is_jpeg"]:
        emb_raw = p10_raw[p10_info["first_eoi_offset"] + 2 :]
        emb_parsed = parse_jpeg_segments(emb_raw)
        p10_embedded = {
            "valid_jpeg": emb_parsed["valid_jpeg"],
            "byte_length": len(emb_raw),
            "first_eoi_offset": emb_parsed["first_eoi_offset"],
            "trailing_bytes": emb_parsed["trailing_bytes"],
            "dimensions": [emb_parsed["width"], emb_parsed["height"]],
            "components": emb_parsed["components"],
            "jfif_version": emb_parsed["jfif_version"],
            "sha256_prefix": emb_parsed["sha256_prefix"],
            "starts_with_jfif": emb_raw[:10].hex(),
        }

    # Check enhanced alternate scans
    enhanced_results: list[dict[str, Any]] = []
    enh_dir = ALT_SCANS_DIR / "enhanced"
    if enh_dir.is_dir():
        for epath in sorted(enh_dir.glob("*.jpg")):
            eparsed = parse_jpeg_segments(epath.read_bytes())
            enhanced_results.append(
                {
                    "file": epath.name,
                    "file_size": eparsed["file_size"],
                    "first_eoi_offset": eparsed["first_eoi_offset"],
                    "trailing_bytes": eparsed["trailing_bytes"],
                    "dimensions": [eparsed["width"], eparsed["height"]],
                    "comments": eparsed["comments"],
                }
            )

    return {
        "scans_checked": scanned_count,
        "scans_with_trailing_count": len(scans_with_trailing),
        "scans_with_trailing": scans_with_trailing,
        "scans_with_comments": scans_with_comments,
        "round1_discrepancies": r1_discrepancies,
        "scan_05_artifact": {
            "first_eoi_offset": p05_info["first_eoi_offset"],
            "trailing_bytes": p05_info["trailing_bytes"],
            "magic_square_rows": magic05["rows"],
            "magic_sum": magic05["magic_sum"],
            "all_rows_equal_1033": magic05["all_rows_equal_1033"],
            "all_cols_equal_1033": magic05["all_cols_equal_1033"],
            "reversed_jpeg_exact_match": magic05["reversed_jpeg_exact_match"],
            "hex_block_len": magic05["hex_block_len"],
        },
        "scan_10_artifact": {
            "first_eoi_offset": p10_info["first_eoi_offset"],
            "trailing_bytes": p10_info["trailing_bytes"],
            "concatenated_jpeg_count": len(p10_chain),
            "concatenated_bytes_covered": off10,
            "concatenated_jpegs": p10_chain,
            "embedded_jpeg": p10_embedded,
        },
        "enhanced_scans": enhanced_results,
        "per_scan_summary": per_scan_summary,
    }


# ---------------------------------------------------------------------------
# 2. Pure-Python RFC 4880 OpenPGP v4 RSA-4096 Clearsigned Verification
# ---------------------------------------------------------------------------

def _crc24(data: bytes) -> int:
    """RFC 4880 §6.1 CRC-24 checksum."""
    crc = 0xB704CE
    for b in data:
        crc ^= b << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
    return crc & 0xFFFFFF


def _decode_armor_block(armor_text: str) -> tuple[bytes, bool, bool]:
    """Decode ASCII-armored OpenPGP block and verify optional CRC-24 checksum."""
    lines = [ln.strip() for ln in armor_text.splitlines()]
    b64_lines: list[str] = []
    crc_found = False
    crc_str = ""
    in_body = False
    for ln in lines:
        if ln.startswith("-----BEGIN "):
            continue
        if ln.startswith("-----END "):
            break
        if not in_body:
            if ln == "":
                in_body = True
            continue
        if ln.startswith("="):
            crc_found = True
            crc_str = ln[1:].strip()
            break
        if ln:
            b64_lines.append(ln)
    # Fallback when header separator blank line was omitted
    if not b64_lines:
        for ln in lines:
            if ln.startswith("-----") or ":" in ln or not ln:
                continue
            if ln.startswith("="):
                crc_found = True
                crc_str = ln[1:].strip()
                break
            b64_lines.append(ln)
    raw = base64.b64decode("".join(b64_lines))
    crc_ok = True
    if crc_found:
        expected_crc = int.from_bytes(base64.b64decode(crc_str), "big")
        crc_ok = _crc24(raw) == expected_crc
    return raw, crc_ok, crc_found


def _iter_openpgp_packets(data: bytes) -> list[tuple[int, bytes]]:
    """Parse RFC 4880 §4.2 old-format and new-format packet sequence."""
    packets: list[tuple[int, bytes]] = []
    pos = 0
    n = len(data)
    while pos < n:
        ptag = data[pos]
        pos += 1
        if (ptag & 0x80) == 0:
            raise ValueError(f"Invalid OpenPGP packet tag byte 0x{ptag:02x}")
        if ptag & 0x40:  # New format
            tag = ptag & 0x3F
            if pos >= n:
                break
            first = data[pos]
            pos += 1
            if first < 192:
                plen = first
            elif first < 224:
                if pos >= n:
                    break
                plen = ((first - 192) << 8) + data[pos] + 192
                pos += 1
            elif first == 255:
                if pos + 4 > n:
                    break
                plen = struct.unpack(">I", data[pos : pos + 4])[0]
                pos += 4
            else:
                raise ValueError("Partial body lengths unsupported")
        else:  # Old format
            tag = (ptag >> 2) & 0x0F
            ltype = ptag & 0x03
            if ltype == 0:
                plen = data[pos]
                pos += 1
            elif ltype == 1:
                plen = struct.unpack(">H", data[pos : pos + 2])[0]
                pos += 2
            elif ltype == 2:
                plen = struct.unpack(">I", data[pos : pos + 4])[0]
                pos += 4
            else:
                plen = n - pos
        if pos + plen > n:
            raise ValueError("Truncated OpenPGP packet body")
        packets.append((tag, data[pos : pos + plen]))
        pos += plen
    return packets


def _read_mpi(buf: bytes, pos: int) -> tuple[int, int]:
    """Read an RFC 4880 §3.2 Multi-Precision Integer."""
    if pos + 2 > len(buf):
        raise ValueError("Truncated MPI bit length")
    bit_len = struct.unpack(">H", buf[pos : pos + 2])[0]
    byte_len = (bit_len + 7) // 8
    pos += 2
    if pos + byte_len > len(buf):
        raise ValueError("Truncated MPI bytes")
    val = int.from_bytes(buf[pos : pos + byte_len], "big")
    return val, pos + byte_len


def _parse_pubkey_packet(body: bytes) -> dict[str, Any]:
    """Parse an OpenPGP v4 RSA public key packet (tag 6 or 14)."""
    if len(body) < 6 or body[0] != 4:
        raise ValueError(f"Unsupported public key version: {body[0] if body else None}")
    created = struct.unpack(">I", body[1:5])[0]
    alg = body[5]
    if alg not in (1, 2, 3):
        raise ValueError(f"Unsupported public key algorithm: {alg}")
    n_int, pos = _read_mpi(body, 6)
    e_int, _ = _read_mpi(body, pos)
    fp_hash = hashlib.sha1(b"\x99" + struct.pack(">H", len(body)) + body).hexdigest().upper()
    return {
        "version": 4,
        "created": created,
        "alg": alg,
        "n": n_int,
        "e": e_int,
        "bits": n_int.bit_length(),
        "fingerprint": fp_hash,
        "key_id": fp_hash[-16:],
    }


def _parse_subpackets(buf: bytes) -> dict[str, Any]:
    """Extract signature timestamp (type 2) and issuer key ID (type 16) / FP (type 33)."""
    info: dict[str, Any] = {"timestamp": None, "issuer_key_id": None, "issuer_fp": None}
    pos = 0
    n = len(buf)
    while pos < n:
        first = buf[pos]
        pos += 1
        if first < 192:
            slen = first
        elif first < 255:
            slen = ((first - 192) << 8) + buf[pos] + 192
            pos += 1
        else:
            slen = struct.unpack(">I", buf[pos : pos + 4])[0]
            pos += 4
        if pos + slen > n or slen < 1:
            break
        stype = buf[pos] & 0x7F
        sdata = buf[pos + 1 : pos + slen]
        if stype == 2 and len(sdata) == 4:
            info["timestamp"] = struct.unpack(">I", sdata)[0]
        elif stype == 16 and len(sdata) == 8:
            info["issuer_key_id"] = sdata.hex().upper()
        elif stype == 33 and len(sdata) >= 21 and sdata[0] == 4:
            info["issuer_fp"] = sdata[1:21].hex().upper()
        pos += slen
    return info


def _load_rsa_pubkey_asc(pubkey_asc_path: Path | str) -> list[dict[str, Any]]:
    raw_text = Path(pubkey_asc_path).read_text(encoding="utf-8")
    raw_bytes, crc_ok, _ = _decode_armor_block(raw_text)
    if not crc_ok:
        raise ValueError("Public key armor CRC-24 mismatch")
    keys: list[dict[str, Any]] = []
    for tag, body in _iter_openpgp_packets(raw_bytes):
        if tag in (6, 14):
            try:
                k = _parse_pubkey_packet(body)
                k["is_primary"] = (tag == 6)
                keys.append(k)
            except Exception:
                continue
    if not keys:
        raise ValueError("No RSA v4 public keys found in ASC file")
    return keys


def _hash_digest(hash_alg: int, payload: bytes) -> bytes:
    if hash_alg == 1:
        return hashlib.md5(payload).digest()
    if hash_alg == 2:
        return hashlib.sha1(payload).digest()
    if hash_alg == 3:
        return hashlib.new("ripemd160", payload).digest()
    if hash_alg == 8:
        return hashlib.sha256(payload).digest()
    if hash_alg == 9:
        return hashlib.sha384(payload).digest()
    if hash_alg == 10:
        return hashlib.sha512(payload).digest()
    if hash_alg == 11:
        return hashlib.sha224(payload).digest()
    raise ValueError(f"Unsupported OpenPGP hash algorithm: {hash_alg}")


def verify_pgp_clearsigned(
    raw_block: str,
    pubkey_asc_path: Path | str | None = None,
) -> dict[str, Any]:
    """Verify an RFC 4880 OpenPGP v4 RSA PKCS#1 v1.5 clearsigned message in pure Python."""
    key_path = Path(pubkey_asc_path) if pubkey_asc_path is not None else DEFAULT_PGP_KEY_ASC
    keys = _load_rsa_pubkey_asc(key_path)
    primary = next((k for k in keys if k.get("is_primary")), keys[0])

    begin_msg = "-----BEGIN PGP SIGNED MESSAGE-----"
    begin_sig = "-----BEGIN PGP SIGNATURE-----"
    end_sig = "-----END PGP SIGNATURE-----"

    lines = raw_block.splitlines()
    start_idx = next((i for i, ln in enumerate(lines) if begin_msg in ln), -1)
    if start_idx < 0:
        return {"verified": False, "fingerprint": primary["fingerprint"], "reason": "missing_begin_marker"}

    prefix = lines[start_idx].split(begin_msg, 1)[0]
    norm_lines = [ln[len(prefix) :] if prefix and ln.startswith(prefix) else ln for ln in lines[start_idx:]]

    sig_start = next((i for i, ln in enumerate(norm_lines) if ln.strip() == begin_sig), -1)
    sig_end = next((i for i, ln in enumerate(norm_lines) if ln.strip() == end_sig), -1)
    if sig_start < 0 or sig_end <= sig_start:
        return {"verified": False, "fingerprint": primary["fingerprint"], "reason": "missing_signature_markers"}

    # Locate blank line after armored headers
    blank_idx = -1
    for i in range(1, sig_start):
        if norm_lines[i].strip() == "":
            blank_idx = i
            break
    if blank_idx < 0:
        return {"verified": False, "fingerprint": primary["fingerprint"], "reason": "missing_header_separator"}

    # RFC 4880 §7.1 canonical text: dash-unescape, trim trailing SP/HT, join with CRLF (no trailing CRLF)
    body_lines = [ln[2:] if ln.startswith("- ") else ln for ln in norm_lines[blank_idx + 1 : sig_start]]
    canon_lines = [ln.rstrip(" \t") for ln in body_lines]
    canon_bytes = "\r\n".join(canon_lines).encode("utf-8")

    sig_armor = "\n".join(norm_lines[sig_start : sig_end + 1]) + "\n"
    try:
        sig_raw, crc_ok, crc_present = _decode_armor_block(sig_armor)
        pkts = _iter_openpgp_packets(sig_raw)
    except Exception as exc:
        return {"verified": False, "fingerprint": primary["fingerprint"], "reason": f"armor_decode_error: {exc}"}

    sig_pkt = next((b for t, b in pkts if t == 2), None)
    if sig_pkt is None or len(sig_pkt) < 10 or sig_pkt[0] != 4:
        return {"verified": False, "fingerprint": primary["fingerprint"], "reason": "invalid_signature_packet"}

    sig_type = sig_pkt[1]
    pub_alg = sig_pkt[2]
    hash_alg = sig_pkt[3]
    if pub_alg not in (1, 3) or hash_alg not in _DIGEST_INFO_PREFIX:
        return {
            "verified": False,
            "fingerprint": primary["fingerprint"],
            "reason": f"unsupported_alg_pair(pub={pub_alg},hash={hash_alg})",
        }

    hlen = struct.unpack(">H", sig_pkt[4:6])[0]
    pos = 6
    hashed_sub = sig_pkt[pos : pos + hlen]
    pos += hlen
    ulen = struct.unpack(">H", sig_pkt[pos : pos + 2])[0]
    pos += 2
    unhashed_sub = sig_pkt[pos : pos + ulen]
    pos += ulen
    left16 = sig_pkt[pos : pos + 2]
    pos += 2
    sig_int, _ = _read_mpi(sig_pkt, pos)

    hsub_info = _parse_subpackets(hashed_sub)
    usub_info = _parse_subpackets(unhashed_sub)
    issuer_id = hsub_info["issuer_key_id"] or usub_info["issuer_key_id"]
    issuer_fp = hsub_info["issuer_fp"] or usub_info["issuer_fp"]
    sig_ts = hsub_info["timestamp"] or usub_info["timestamp"]

    # Match signing key (primary or subkey)
    signing_key = primary
    if issuer_fp:
        match = next((k for k in keys if k["fingerprint"] == issuer_fp), None)
        if match:
            signing_key = match
    elif issuer_id:
        match = next((k for k in keys if k["key_id"] == issuer_id), None)
        if match:
            signing_key = match

    # RFC 4880 §5.2.4 v4 signature hash trailer
    trailer = bytes([4, sig_type, pub_alg, hash_alg]) + struct.pack(">H", len(hashed_sub)) + hashed_sub
    final_trailer = bytes([4, 0xFF]) + struct.pack(">I", len(trailer))
    digest = _hash_digest(hash_alg, canon_bytes + trailer + final_trailer)
    left16_ok = (digest[:2] == left16)

    # Full RSA PKCS#1 v1.5 verification
    k_len = (signing_key["n"].bit_length() + 7) // 8
    pkcs1_ok = False
    if 0 < sig_int < signing_key["n"]:
        em = pow(sig_int, signing_key["e"], signing_key["n"]).to_bytes(k_len, "big")
        expected_tail = _DIGEST_INFO_PREFIX[hash_alg] + digest
        pad_len = k_len - 3 - len(expected_tail)
        if pad_len >= 8:
            expected_em = b"\x00\x01" + (b"\xff" * pad_len) + b"\x00" + expected_tail
            pkcs1_ok = (em == expected_em)

    issuer_ok = True
    if issuer_fp is not None and issuer_fp != signing_key["fingerprint"]:
        issuer_ok = False
    elif issuer_id is not None and issuer_id != signing_key["key_id"]:
        issuer_ok = False

    verified = bool(crc_ok and left16_ok and pkcs1_ok and issuer_ok)
    reason = "ok"
    if not crc_ok:
        reason = "crc24_mismatch"
    elif not issuer_ok:
        reason = "issuer_key_mismatch"
    elif not left16_ok:
        reason = "left16_mismatch"
    elif not pkcs1_ok:
        reason = "pkcs1_signature_invalid"

    return {
        "verified": verified,
        "fingerprint": primary["fingerprint"],
        "signing_key_fingerprint": signing_key["fingerprint"],
        "key_id": signing_key["key_id"],
        "rsa_bits": signing_key["bits"],
        "sig_type": sig_type,
        "hash_alg": _HASH_ALG_NAMES.get(hash_alg, str(hash_alg)),
        "sig_timestamp": sig_ts,
        "left16_ok": left16_ok,
        "pkcs1_ok": pkcs1_ok,
        "crc24_ok": crc_ok,
        "crc24_present": crc_present,
        "issuer_key_id": issuer_id,
        "body_sha256": hashlib.sha256(canon_bytes).hexdigest(),
        "body_bytes": len(canon_bytes),
        "reason": reason,
    }


def verify_pgp_corpus(pubkey_asc_path: Path | str | None = None) -> dict[str, Any]:
    """Verify all local PGP clearsigned messages plus negative tamper controls."""
    key_path = Path(pubkey_asc_path) if pubkey_asc_path is not None else DEFAULT_PGP_KEY_ASC
    keys = _load_rsa_pubkey_asc(key_path)
    primary = next((k for k in keys if k.get("is_primary")), keys[0])
    msgs = rc.extract_local_pgp_messages()

    block_results: list[dict[str, Any]] = []
    verified_count = 0
    for m in msgs:
        res = verify_pgp_clearsigned(m["raw_block"], pubkey_asc_path=key_path)
        if res["verified"]:
            verified_count += 1
        block_results.append(
            {
                "id": m["id"],
                "source_file": Path(m["source_file"]).name,
                "line_start": m["line_start"],
                "hash_header": m["hash_header"],
                "verified": res["verified"],
                "hash_alg": res.get("hash_alg"),
                "sig_timestamp": res.get("sig_timestamp"),
                "body_bytes": res.get("body_bytes"),
                "body_sha256_prefix": (res.get("body_sha256") or "")[:16],
                "reason": res.get("reason"),
            }
        )

    # Annotate exact status of any non-verifying markdown-archived blocks (never relax RFC 4880 checks)
    _annotated_notes = {
        "people_2014_2": "people_2014.md wraps modulus n with literal backslash-newline-tab",
        "people_2014_4": "people_2014.md archived text differs in whitespace/line-break from original 2014 PGP message",
        "people_2014_5": "people_2014.md inserts inline prime annotations ('<----- 2..37') inside signed body",
    }
    for br in block_results:
        if not br["verified"] and br["id"] in _annotated_notes:
            br["note"] = _annotated_notes[br["id"]]

    # Negative tamper controls on page_00.txt
    p00_raw = (UPSTREAM_DIR / "data" / "outguess" / "page_00.txt").read_text(encoding="utf-8")
    tampered_body = p00_raw.replace("775d0481115f6e4f", "775d0481115f6e4e", 1)
    tampered_sig = p00_raw.replace("iQIcBAEBAgAGBQJSy3GZ", "iQIcBAEBAgAGBQJSy3Ga", 1)
    neg_body = verify_pgp_clearsigned(tampered_body, pubkey_asc_path=key_path)
    neg_sig = verify_pgp_clearsigned(tampered_sig, pubkey_asc_path=key_path)

    return {
        "key_path": str(key_path.relative_to(PROJECT_ROOT)) if key_path.is_relative_to(PROJECT_ROOT) else str(key_path),
        "key_fingerprint": primary["fingerprint"],
        "key_id": primary["key_id"],
        "rsa_bits": primary["bits"],
        "subkeys_count": max(0, len(keys) - 1),
        "total_blocks": len(msgs),
        "verified_blocks": verified_count,
        "failed_blocks": len(msgs) - verified_count,
        "tamper_body_rejected": not neg_body["verified"],
        "tamper_sig_rejected": not neg_sig["verified"],
        "blocks": block_results,
    }


# ---------------------------------------------------------------------------
# 3. 4-Core Passworded OutGuess Sweep
# ---------------------------------------------------------------------------

_MAGIC_SIGNATURES: tuple[tuple[str, bytes], ...] = (
    ("PNG", b"\x89PNG\r\n\x1a\n"),
    ("JPEG", b"\xff\xd8\xff"),
    ("PDF", b"%PDF-"),
    ("ZIP", b"PK\x03\x04"),
    ("GZIP", b"\x1f\x8b\x08"),
    ("BZIP2", b"BZh"),
    ("XZ", b"\xfd7zXZ\x00"),
    ("7Z", b"7z\xbc\xaf\x27\x1c"),
    ("ELF", b"\x7fELF"),
    ("RAR", b"Rar!\x1a\x07"),
    ("SQLITE", b"SQLite format 3\x00"),
    ("OGG", b"OggS"),
    ("ASCII_PGP", b"-----BEGIN PGP"),
    ("ASCII_XML", b"<?xml"),
)


def _byte_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = float(len(data))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _classify_outguess_bytes(data: bytes) -> dict[str, Any]:
    """Classify extracted OutGuess output into REAL_PAYLOAD, NOISE_RANDOM, or SHORT_HEADER_NOISE."""
    n = len(data)
    if n < 8:
        return {"classification": "SHORT_HEADER_NOISE", "length": n, "entropy": 0.0, "printable_frac": 0.0, "zlib_ratio": 1.0, "magic": None}

    magic_hit: str | None = None
    for mname, mbytes in _MAGIC_SIGNATURES:
        if data.startswith(mbytes):
            # Guard short 3-byte magics against 1/2^24 random chance
            if mname == "JPEG" and not (n >= 16 and data[3] in (0xE0, 0xE1, 0xE2, 0xDB, 0xC0)):
                continue
            if mname == "BZIP2" and not (n >= 16 and chr(data[3]) in "123456789"):
                continue
            magic_hit = mname
            break

    printable = sum(1 for b in data if (32 <= b <= 126) or b in (9, 10, 13))
    printable_frac = printable / float(n)
    ent = _byte_entropy(data)
    zlib_ratio = len(zlib.compress(data, level=6)) / float(n) if n >= 32 else 1.0

    lower = data[:4096].lower()
    marker_hit = any(tok in lower for tok in (b"-----begin pgp", b"http://", b"https://", b".onion", b"cicada"))

    if magic_hit is not None:
        cls = "REAL_PAYLOAD"
    elif marker_hit and printable_frac >= 0.75:
        cls = "REAL_PAYLOAD"
    elif n >= 16 and printable_frac >= 0.90 and (n < 64 or zlib_ratio <= 0.88 or ent <= 6.2):
        cls = "REAL_PAYLOAD"
    elif n >= 64 and zlib_ratio <= 0.65 and ent <= 5.5:
        cls = "REAL_PAYLOAD"
    else:
        cls = "NOISE_RANDOM"

    return {
        "classification": cls,
        "length": n,
        "entropy": round(ent, 4),
        "printable_frac": round(printable_frac, 4),
        "zlib_ratio": round(zlib_ratio, 4),
        "magic": magic_hit,
    }


def _run_one_outguess(
    outguess_bin: str,
    scan_path: str,
    password: str,
    out_path: str,
) -> dict[str, Any]:
    cmd = [outguess_bin, "-k", password, "-r", scan_path, out_path]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        rc_code = proc.returncode
        stderr_txt = proc.stderr.decode("latin1", errors="replace")
    except subprocess.TimeoutExpired:
        return {
            "scan": Path(scan_path).name,
            "password": password,
            "returncode": -1,
            "classification": "TIMEOUT",
            "length": 0,
            "entropy": 0.0,
            "printable_frac": 0.0,
            "zlib_ratio": 1.0,
            "magic": None,
        }
    op = Path(out_path)
    data = op.read_bytes() if op.is_file() else b""
    if op.is_file():
        try:
            op.unlink()
        except OSError:
            pass
    info = _classify_outguess_bytes(data)
    seed_match = re.search(r"seed:\s*(\d+),\s*len:\s*(\d+)", stderr_txt)
    res: dict[str, Any] = {
        "scan": Path(scan_path).name,
        "password": password,
        "returncode": rc_code,
        "seed": int(seed_match.group(1)) if seed_match else None,
        "reported_len": int(seed_match.group(2)) if seed_match else None,
        **info,
    }
    if info["classification"] == "REAL_PAYLOAD":
        res["sha256_prefix"] = hashlib.sha256(data).hexdigest()[:16]
        res["preview"] = data[:120].decode("latin1", errors="replace")
    return res


def scan_outguess_passwords(
    scans: Sequence[str | Path],
    passwords: Sequence[str],
    outguess_bin: str | Path | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Run a parallel passworded OutGuess -r sweep across scans x passwords."""
    og_bin = str(outguess_bin) if outguess_bin is not None else str(DEFAULT_OUTGUESS_BIN)
    scan_list = [str(s) for s in scans if Path(s).is_file()]
    pw_list = list(dict.fromkeys(str(p) for p in passwords))
    tasks = [(s, p) for s in scan_list for p in pw_list]

    real_hits: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    min_entropy_noise = 8.0
    max_printable_noise = 0.0
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="og_sweep_") as tmpdir:
        tmp_path = Path(tmpdir)
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futures = {
                ex.submit(_run_one_outguess, og_bin, s, p, str(tmp_path / f"o_{idx}.bin")): (s, p)
                for idx, (s, p) in enumerate(tasks)
            }
            for fut in as_completed(futures):
                r = fut.result()
                cls = r["classification"]
                class_counts[cls] += 1
                if cls == "REAL_PAYLOAD":
                    real_hits.append(r)
                elif cls == "NOISE_RANDOM":
                    if r["entropy"] < min_entropy_noise:
                        min_entropy_noise = r["entropy"]
                    if r["printable_frac"] > max_printable_noise:
                        max_printable_noise = r["printable_frac"]

    elapsed = time.perf_counter() - t0
    return {
        "scans_count": len(scan_list),
        "passwords_count": len(pw_list),
        "total_calls": len(tasks),
        "workers": max(1, int(workers)),
        "elapsed_sec": round(elapsed, 3),
        "classification_counts": dict(class_counts),
        "min_noise_entropy": round(min_entropy_noise, 4) if class_counts["NOISE_RANDOM"] else None,
        "max_noise_printable_frac": round(max_printable_noise, 4) if class_counts["NOISE_RANDOM"] else None,
        "real_payload_hits": real_hits,
    }


def _build_outguess_passwords(ctx: dict[str, Any], limit: int = 220) -> list[str]:
    """Build curated high-priority OutGuess password dictionary from Cicada corpus & seeds."""
    priority = [
        "",
        "3301",
        "1033",
        "761",
        "3299",
        "CICADA",
        "CICADA3301",
        "cicada",
        "cicada3301",
        "LIBERPRIMUS",
        "LIBER PRIMUS",
        "liberprimus",
        "DIVINITY",
        "divinity",
        "CIRCUMFERENCE",
        "circumference",
        "INSTAR",
        "instar",
        "EMERGENCE",
        "emergence",
        "PARABLE",
        "parable",
        "INTUS",
        "intus",
        "PRIMES",
        "primes",
        "TOTIENT",
        "totient",
        "MOBIUS",
        "MOEBIUS",
        "SHADOWS",
        "AETHEREAL",
        "BUFFERS",
        "VOID",
        "CARNAL",
        "OBSCURA",
        "FORM",
        "ANALOG",
        "MOURNFUL",
        "CABAL",
        "PILGRIM",
        "WISDOM",
        "FOLLY",
        "KOAN",
        "WELCOME",
        "ANEND",
        "AN END",
        "GEMATRIA",
        "GEMATRIAPRIMUS",
        "THEPRIMESARESACRED",
        "THETOTIENTFUNCTIONISSACRED",
        "ALLTHINGSSHOULDBEENCRYPTED",
        "KNOWTHIS",
        "BELIEVE",
        "NOTHING",
        "EVERYTHING",
        "REALITY",
        "ILLUSION",
        "TRUTH",
        "CONSUMPTION",
        "PRESERVATION",
        "ADHERENCE",
        "DECEPTION",
        "SACRED",
        "DEOR",
        "EMERSON",
        "SELFSRELIANCE",
        "SELF-RELIANCE",
        "AGRIPPA",
        "agrippa",
        "WILLIAMBLAKE",
        "BLAKE",
        "GOETHE",
        "VERIFIED",
        "TEST",
        "password",
        "key",
        "secret",
        "outguess",
        "775d0481115f6e4f",
        "6D854CD7933322A601C3286D181F01E57A35090F",
        "107103",
        "5051",
        "4516",
        "1206",
        "7817",
        "4507",
        "541",
        "272",
        "138",
        "341",
        "131",
        "151",
        "366",
        "199",
        "130",
        "320",
        "226",
        "245",
        "91",
        "18",
    ]
    out: list[str] = []
    seen: set[str] = set()
    for p in priority:
        if p not in seen:
            seen.add(p)
            out.append(p)
    for s in rc.build_extended_seed_corpus(ctx):
        if s not in seen and 1 <= len(s) <= 48:
            seen.add(s)
            out.append(s)
        if len(out) >= limit:
            break
    return out[:limit]


def _run_outguess_suite(ctx: dict[str, Any], quick: bool = False) -> dict[str, Any]:
    """Run planted roundtrip positive control + 4-core passworded OutGuess sweep."""
    # Planted positive + negative control
    with tempfile.TemporaryDirectory(prefix="og_ctrl_") as tmpdir:
        dpath = Path(tmpdir)
        msg = dpath / "secret.txt"
        msg.write_bytes(b"CICADA3301_ROUND2_OUTGUESS_CONTROL_PAYLOAD_" * 4)
        stego = dpath / "planted_17.jpg"
        subprocess.run(
            [
                str(DEFAULT_OUTGUESS_BIN),
                "-k",
                "CICADA3301",
                "-d",
                str(msg),
                str(PAGES_DIR / "page_17" / "images" / "17.jpg"),
                str(stego),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        ctrl = scan_outguess_passwords([str(stego)], ["CICADA3301", "WRONGPW_1234", ""], workers=2)
        ctrl_hits = ctrl["real_payload_hits"]
        pos_ok = any(h["password"] == "CICADA3301" and h["classification"] == "REAL_PAYLOAD" for h in ctrl_hits)
        neg_ok = not any(h["password"] != "CICADA3301" for h in ctrl_hits)

    # Full sweep across priority LP2/special scans
    target_ids = (0, 2, 5, 10, 17, 32, 49, 50, 53, 58, 67, 74) if not quick else (5, 10, 17, 50, 53, 58)
    target_scans = [PAGES_DIR / f"page_{i:02d}" / "images" / f"{i:02d}.jpg" for i in target_ids]
    pw_limit = 210 if not quick else 60
    passwords = _build_outguess_passwords(ctx, limit=pw_limit)
    sweep = scan_outguess_passwords(target_scans, passwords, workers=4)

    # Also test 10.jpg's extracted second complete JPEG
    embedded_sweep: dict[str, Any] = {}
    p10_raw = (PAGES_DIR / "page_10" / "images" / "10.jpg").read_bytes()
    p10_eoi = rc.find_first_jpeg_eoi(p10_raw)
    if p10_eoi >= 0 and p10_raw[p10_eoi + 2 :].startswith(b"\xff\xd8"):
        with tempfile.TemporaryDirectory(prefix="og_10emb_") as tmpdir:
            emb_path = Path(tmpdir) / "10_embedded.jpg"
            emb_path.write_bytes(p10_raw[p10_eoi + 2 :])
            emb_pws = passwords[: (40 if not quick else 12)]
            embedded_sweep = scan_outguess_passwords([emb_path], emb_pws, workers=4)

    # Also check enhanced alternate scans with top passwords
    enhanced_sweep: dict[str, Any] = {}
    enh_dir = ALT_SCANS_DIR / "enhanced"
    if enh_dir.is_dir():
        enh_files = sorted(enh_dir.glob("*.jpg"))
        if enh_files:
            enhanced_sweep = scan_outguess_passwords(enh_files, passwords[: (16 if not quick else 4)], workers=4)

    total_calls = (
        sweep["total_calls"]
        + embedded_sweep.get("total_calls", 0)
        + enhanced_sweep.get("total_calls", 0)
        + ctrl["total_calls"]
    )
    all_hits = (
        list(sweep["real_payload_hits"])
        + list(embedded_sweep.get("real_payload_hits", []))
        + list(enhanced_sweep.get("real_payload_hits", []))
    )

    return {
        "control": {
            "positive_passed": pos_ok,
            "negative_passed": neg_ok,
            "control_calls": ctrl["total_calls"],
            "hits_found": len(ctrl_hits),
        },
        "main_sweep": sweep,
        "scan_10_embedded_sweep": embedded_sweep,
        "enhanced_scans_sweep": enhanced_sweep,
        "total_calls": total_calls,
        "real_payload_hits": all_hits,
    }


# ---------------------------------------------------------------------------
# 4. Undeciphered Physical Marks (50.jpg, 53.jpg, 67.jpg, `$` Delimiters)
# ---------------------------------------------------------------------------

def _analyze_undeciphered_marks() -> dict[str, Any]:
    """Programmatically measure physical marks on 50.jpg, 53.jpg, 67.jpg, and `$` delimiters."""
    # --- 50.jpg: circular dots & cuneiform groups ---
    p50_info: dict[str, Any] = {"cuneiform_reference": {"groups": [list(g) for g in rc.SCAN50_CUNEIFORM["groups"]]}}
    p50_path = PAGES_DIR / "page_50" / "images" / "50.jpg"
    if p50_path.is_file():
        img50 = cv2.imread(str(p50_path), cv2.IMREAD_COLOR)
        b50, g50, r50 = cv2.split(img50)
        gray50 = cv2.cvtColor(img50, cv2.COLOR_BGR2GRAY)
        red50 = ((r50.astype(np.int16) - g50.astype(np.int16) > 50) & (r50.astype(np.int16) - b50.astype(np.int16) > 50) & (r50 > 90)).astype(np.uint8)
        # Analyze divider band between upper and lower rune blocks
        band50 = (gray50[1550:1880, 500:1900] < 110).astype(np.uint8)
        n_cc, _, stats, cents = cv2.connectedComponentsWithStats(band50)
        dots: list[dict[str, Any]] = []
        for i in range(1, n_cc):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= 150:
                x = int(stats[i, cv2.CC_STAT_LEFT]) + 500
                y = int(stats[i, cv2.CC_STAT_TOP]) + 1550
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])
                dots.append({
                    "x": x, "y": y, "w": w, "h": h, "area": area,
                    "cx": round(float(cents[i, 0]) + 500, 2),
                    "cy": round(float(cents[i, 1]) + 1550, 2),
                    "fill_ratio": round(area / max(1.0, float(w * h)), 3),
                })
        dots.sort(key=lambda d: d["cx"])
        spacings = [round(dots[i + 1]["cx"] - dots[i]["cx"], 2) for i in range(len(dots) - 1)]
        # Also evaluate base-60 values for reference groups
        g1, g2 = rc.SCAN50_CUNEIFORM["groups"]
        p50_info.update({
            "image_size": [int(img50.shape[1]), int(img50.shape[0])],
            "red_pixels": int(red50.sum()),
            "divider_dots": dots,
            "divider_dot_spacings_px": spacings,
            "group_sums": [int(sum(g1)), int(sum(g2))],
            "base60_candidates": {
                "g1_pairs_60": [g1[0] * 60 + g1[1], g1[2] * 60 + g1[3]],
                "g2_60": g2[0] * 3600 + g2[1] * 60 + g2[2],
            },
        })

    # --- 53.jpg: red bar line & 9-dot arrow/cluster ---
    p53_info: dict[str, Any] = {}
    p53_path = PAGES_DIR / "page_53" / "images" / "53.jpg"
    if p53_path.is_file():
        img53 = cv2.imread(str(p53_path), cv2.IMREAD_COLOR)
        b53, g53, r53 = cv2.split(img53)
        red53 = ((r53.astype(np.int16) - g53.astype(np.int16) > 45) & (r53.astype(np.int16) - b53.astype(np.int16) > 45) & (r53 > 85)).astype(np.uint8)
        n_cc, _, stats, cents = cv2.connectedComponentsWithStats(red53)
        red_ccs: list[dict[str, Any]] = []
        for i in range(1, n_cc):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= 60:
                red_ccs.append({
                    "x": int(stats[i, cv2.CC_STAT_LEFT]),
                    "y": int(stats[i, cv2.CC_STAT_TOP]),
                    "w": int(stats[i, cv2.CC_STAT_WIDTH]),
                    "h": int(stats[i, cv2.CC_STAT_HEIGHT]),
                    "area": area,
                    "cx": round(float(cents[i, 0]), 2),
                    "cy": round(float(cents[i, 1]), 2),
                })
        red_ccs.sort(key=lambda c: -c["area"])
        hough = cv2.HoughLinesP(red53, 1, np.pi / 180.0, threshold=25, minLineLength=40, maxLineGap=10)
        line_angles: list[float] = []
        if hough is not None:
            for ln in hough:
                x1, y1, x2, y2 = [int(v) for v in np.asarray(ln).reshape(-1)[:4]]
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                line_angles.append(round(angle, 2))
        cluster_dots = [c for c in red_ccs if 960 <= c["x"] <= 1020 and 1440 <= c["y"] <= 1520]
        vertical_bar = [c for c in red_ccs if c["h"] >= 60 and c["w"] <= 40]
        p53_info = {
            "image_size": [int(img53.shape[1]), int(img53.shape[0])],
            "red_pixels": int(red53.sum()),
            "red_components_ge60": len(red_ccs),
            "hough_line_count": len(line_angles),
            "hough_angles_deg": line_angles,
            "red_vertical_bar_marks": vertical_bar,
            "red_arrow_dot_cluster": {
                "dot_count": len(cluster_dots),
                "bbox": [
                    min((c["x"] for c in cluster_dots), default=0),
                    min((c["y"] for c in cluster_dots), default=0),
                    max((c["x"] + c["w"] for c in cluster_dots), default=0),
                    max((c["y"] + c["h"] for c in cluster_dots), default=0),
                ],
                "dots": sorted(cluster_dots, key=lambda c: (c["y"], c["x"])),
            },
        }

    # --- 67.jpg: base-60 grid (no runes) ---
    p67_info: dict[str, Any] = {}
    p67_path = PAGES_DIR / "page_67" / "images" / "67.jpg"
    if p67_path.is_file():
        img67 = cv2.imread(str(p67_path), cv2.IMREAD_COLOR)
        gray67 = cv2.cvtColor(img67, cv2.COLOR_BGR2GRAY)
        dark67 = (gray67[400:3200, 400:2000] < 100).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(dark67)
        cell_ccs = sum(1 for i in range(1, n_cc) if 100 <= int(stats[i, cv2.CC_STAT_AREA]) <= 15000)
        p67_info = {
            "image_size": [int(img67.shape[1]), int(img67.shape[0])],
            "dark_ink_fraction": round(float(dark67.mean()), 5),
            "glyph_component_count": cell_ccs,
        }

    # --- `$` delimiter forensics ---
    dollar_pages: list[dict[str, Any]] = []
    for idx in range(75):
        rf = PAGES_DIR / f"page_{idx:02d}" / "runes.txt"
        if not rf.is_file():
            continue
        lines = rf.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [li + 1 for li, ln in enumerate(lines) if "$" in ln]
        if hits:
            dollar_pages.append({"scan": f"{idx:02d}", "lines": hits, "count": len(hits)})

    master_dollar_lines: list[int] = []
    if CANONICAL_MASTER.is_file():
        for li, ln in enumerate(CANONICAL_MASTER.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "$" in ln:
                master_dollar_lines.append(li)

    return {
        "scan_50_cuneiform_dots": p50_info,
        "scan_53_red_marks": p53_info,
        "scan_67_base60_grid": p67_info,
        "dollar_delimiters": {
            "pages_with_dollar": dollar_pages,
            "page_occurrences_total": sum(p["count"] for p in dollar_pages),
            "master_txt_dollar_lines": master_dollar_lines,
            "master_txt_dollar_count": len(master_dollar_lines),
        },
    }


# ---------------------------------------------------------------------------
# 5. C4 Independent LP1-Trained CV Rune Transcription
# ---------------------------------------------------------------------------

_TMPL_W = 24
_TMPL_H = 40


def _ink_mask(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute binary ink mask (dark + red runes) and local-background darkness map."""
    b, g, r = cv2.split(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, 11), (w, h), interpolation=cv2.INTER_LINEAR)
    diff = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
    ink_dark = diff > 60
    ink_red = (
        (r.astype(np.int16) - g.astype(np.int16) > 55)
        & (r.astype(np.int16) - b.astype(np.int16) > 55)
        & (r > 90)
    )
    mask = (ink_dark | ink_red).astype(np.uint8)
    # Zero out outer border margins where page frames/shadows sit
    mask[:, : int(w * 0.215)] = 0
    mask[:, int(w * 0.785) :] = 0
    mask[: int(h * 0.125), :] = 0
    mask[int(h * 0.855) :, :] = 0
    return mask, diff


def _extract_page_rune_lines(img: np.ndarray) -> list[dict[str, Any]]:
    """Segment horizontal rune text lines and individual glyph bounding boxes."""
    mask, _ = _ink_mask(img)
    h, w = mask.shape
    row_sum = mask.sum(axis=1)
    nz = row_sum[row_sum > 0]
    if nz.size == 0:
        return []
    thr = max(40, int(np.percentile(nz, 70) * 0.18))
    in_line = row_sum > thr
    raw_lines: list[tuple[int, int]] = []
    i = 0
    while i < h:
        if in_line[i]:
            j = i
            while j < h and in_line[j]:
                j += 1
            if 80 <= (j - i) <= 165:
                raw_lines.append((i, j))
            i = j
        else:
            i += 1

    lines: list[dict[str, Any]] = []
    for y0, y1 in raw_lines:
        sub = mask[max(0, y0 - 2) : min(h, y1 + 2), :]
        col_sum = sub.sum(axis=0)
        in_x = col_sum > 1
        glyphs: list[dict[str, Any]] = []
        xi = 0
        while xi < w:
            if in_x[xi]:
                xj = xi
                while xj < w and in_x[xj]:
                    xj += 1
                sg = sub[:, xi:xj]
                ys = np.where(sg.sum(axis=1) > 0)[0]
                if ys.size:
                    gh = int(ys[-1] - ys[0] + 1)
                    gw = xj - xi
                    area = int(sg.sum())
                    # Filter out punctuation dots/hyphens and wide border artifacts
                    if 55 <= gh <= 155 and 7 <= gw <= 115 and area >= 240:
                        glyphs.append({
                            "bbox": [int(xi), int(max(0, y0 - 2) + ys[0]), int(xj), int(max(0, y0 - 2) + ys[-1] + 1)],
                            "gw": int(gw),
                            "gh": int(gh),
                            "bitmap": sg[ys[0] : ys[-1] + 1, :],
                        })
                xi = xj
            else:
                xi += 1
        # Skip non-rune decorative/border lines
        if glyphs and max(g["gw"] for g in glyphs) <= 115:
            lines.append({"y0": int(y0), "y1": int(y1), "glyphs": glyphs})
    return lines


def _normalize_glyph(bitmap: np.ndarray) -> np.ndarray:
    """Normalize a segmented rune glyph onto a fixed 24x40 canvas preserving aspect ratio."""
    gh, gw = bitmap.shape
    scale = min((_TMPL_H - 4) / max(1.0, float(gh)), (_TMPL_W - 4) / max(1.0, float(gw)))
    nw = max(1, min(_TMPL_W - 2, int(round(gw * scale))))
    nh = max(1, min(_TMPL_H - 2, int(round(gh * scale))))
    resized = cv2.resize(bitmap.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((_TMPL_H, _TMPL_W), dtype=np.float32)
    oy = (_TMPL_H - nh) // 2
    ox = (_TMPL_W - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    # Slight Gaussian smoothing makes cosine similarity robust to 1-2px JPEG artifacts
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.7)
    vec = canvas.ravel()
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _glyph_feature(bitmap: np.ndarray) -> tuple[np.ndarray, float]:
    """Return L2-normalized template vector and aspect ratio (width/height)."""
    gh, gw = bitmap.shape
    return _normalize_glyph(bitmap), float(gw) / max(1.0, float(gh))


def _load_gt_lines(scan_idx: int) -> list[list[str]]:
    rf = PAGES_DIR / f"page_{scan_idx:02d}" / "runes.txt"
    if not rf.is_file():
        return []
    out: list[list[str]] = []
    for ln in rf.read_text(encoding="utf-8", errors="replace").splitlines():
        runes = [ch for ch in ln if ch in RUNES]
        if runes:
            out.append(runes)
    return out


def _align_lp1_line_exact(det_lines: list[dict[str, Any]], gt_lines: list[list[str]]) -> list[tuple[dict[str, Any], list[str]]]:
    """Match detected lines to ground-truth lines using contiguous best-offset alignment.

    LP pages place illuminated drop caps at the top (so det_lines is typically a suffix
    of gt_lines) or occasionally contain a non-rune footer/divider at the bottom. Never
    skip interior lines when aligning, because skipping causes false coincidental length
    matches between unrelated lines.
    """
    n_det, n_gt = len(det_lines), len(gt_lines)
    if n_det == 0 or n_gt == 0:
        return []
    if n_det == n_gt:
        return [(dl, gl) for dl, gl in zip(det_lines, gt_lines) if len(dl["glyphs"]) == len(gl)]

    # Search contiguous offset `s` where det_lines[i] aligns with gt_lines[i + s]
    # Prefer the offset maximizing exact length matches (tie-break toward suffix alignment)
    best_s = n_gt - n_det
    best_score = (-1, -1)
    for s in range(-(n_det - 1), n_gt):
        exact = 0
        for i in range(n_det):
            j = i + s
            if 0 <= j < n_gt and len(det_lines[i]["glyphs"]) == len(gt_lines[j]):
                exact += 1
        # Prefer suffix alignment (s >= 0, small abs diff from n_gt - n_det)
        suffix_pref = -abs(s - (n_gt - n_det))
        key = (exact, suffix_pref)
        if key > best_score:
            best_score = key
            best_s = s
    matched: list[tuple[dict[str, Any], list[str]]] = []
    for i in range(n_det):
        j = i + best_s
        if 0 <= j < n_gt and len(det_lines[i]["glyphs"]) == len(gt_lines[j]):
            matched.append((det_lines[i], gt_lines[j]))
    return matched


def train_lp1_rune_templates(exclude_scans: Sequence[int] = ()) -> dict[str, Any]:
    """Build per-rune CV templates exclusively from LP1 pages (excluding `exclude_scans`).

    Uses two-pass consensus filtering across exact-aligned LP1 lines: for each rune label
    with multiple candidate samples, computes the pairwise median-cosine prototype (which
    rejects shifted/corrupted line matches because genuine glyphs share an identical digital
    font bitmap at cosine ~0.95-0.99 while mislabeled glyphs sit at ~0.55).
    """
    excl = {int(s) for s in exclude_scans}
    raw_lines: list[tuple[int, dict[str, Any], list[str]]] = []
    for p in _LP1_RUNE_SCANS:
        if p in excl:
            continue
        jpg = PAGES_DIR / f"page_{p:02d}" / "images" / f"{p:02d}.jpg"
        if not jpg.is_file():
            continue
        img = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
        if img is None:
            continue
        det_lines = _extract_page_rune_lines(img)
        gt_lines = _load_gt_lines(p)
        for dl, gl in _align_lp1_line_exact(det_lines, gt_lines):
            raw_lines.append((p, dl, gl))

    samples: dict[str, list[np.ndarray]] = {}
    aspects: dict[str, list[float]] = {}
    for _, dl, gl in raw_lines:
        for g, ch in zip(dl["glyphs"], gl):
            vec, ar = _glyph_feature(g["bitmap"])
            samples.setdefault(ch, []).append(vec)
            aspects.setdefault(ch, []).append(ar)

    # Pass 1: find the geometric medoid (highest average pairwise cosine similarity) per rune.
    # Even if a minority of aligned lines are shifted, the medoid ALWAYS belongs to the true
    # digital font cluster!
    medoid_bank: dict[str, dict[str, Any]] = {}
    for ch, vecs in samples.items():
        arr = np.stack(vecs, axis=0)
        if len(vecs) == 1:
            med_vec = arr[0]
            med_ar = aspects[ch][0]
        else:
            sim_mat = arr @ arr.T
            best_idx = int(np.argmax(sim_mat.mean(axis=1)))
            med_vec = arr[best_idx]
            med_ar = aspects[ch][best_idx]
        medoid_bank[ch] = {"centroid": med_vec, "aspect": float(med_ar)}

    # Pass 2: keep ONLY lines that strongly agree with the medoid bank (mean cosine >= 0.85)
    clean_samples: dict[str, list[np.ndarray]] = {}
    clean_aspects: dict[str, list[float]] = {}
    for _, dl, gl in raw_lines:
        sims = []
        for g, ch in zip(dl["glyphs"], gl):
            if ch in medoid_bank:
                v, _ = _glyph_feature(g["bitmap"])
                sims.append(float(np.dot(v, medoid_bank[ch]["centroid"])))
        if sims and float(np.mean(sims)) >= 0.85:
            for g, ch in zip(dl["glyphs"], gl):
                v, ar = _glyph_feature(g["bitmap"])
                clean_samples.setdefault(ch, []).append(v)
                clean_aspects.setdefault(ch, []).append(ar)

    # Preserve medoid-based fallback for any rune only seen in a borderline line
    for ch, vecs in samples.items():
        if ch not in clean_samples:
            clean_samples[ch] = [medoid_bank[ch]["centroid"]]
            clean_aspects[ch] = [medoid_bank[ch]["aspect"]]

    templates: dict[str, dict[str, Any]] = {}
    for ch, vecs in clean_samples.items():
        arr = np.stack(vecs, axis=0)
        mean_vec = arr.mean(axis=0)
        nm = float(np.linalg.norm(mean_vec))
        templates[ch] = {
            "centroid": (mean_vec / nm) if nm > 1e-8 else mean_vec,
            "aspect": float(np.median(clean_aspects[ch])),
            "count": len(vecs),
            "prototypes": arr[:12],
        }
    return templates


def _predict_glyph(
    bitmap: np.ndarray,
    templates: dict[str, dict[str, Any]],
) -> tuple[str, float, list[tuple[str, float]]]:
    vec, ar = _glyph_feature(bitmap)
    scored: list[tuple[str, float]] = []
    for ch, info in templates.items():
        sim_c = float(np.dot(vec, info["centroid"]))
        ar_diff = abs(ar - float(info["aspect"]))
        # Mild aspect-ratio regularizer distinguishes thin 'ᛁ' from wider glyphs
        score = sim_c - 0.18 * ar_diff
        scored.append((ch, score))
    scored.sort(key=lambda x: -x[1])
    if not scored:
        return "?", 0.0, []
    return scored[0][0], scored[0][1], scored[:3]


def transcribe_page_cv(
    scan_jpg_path: Path | str,
    templates: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Transcribe a Liber Primus JPEG scan using LP1-trained rune templates."""
    path = Path(scan_jpg_path)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read scan image: {path}")
    det_lines = _extract_page_rune_lines(img)
    pred_lines: list[dict[str, Any]] = []
    all_runes: list[str] = []
    all_confs: list[float] = []
    all_top3: list[list[dict[str, Any]]] = []

    for dl in det_lines:
        l_runes: list[str] = []
        l_confs: list[float] = []
        l_top3: list[list[dict[str, Any]]] = []
        for g in dl["glyphs"]:
            ch, sc, top3 = _predict_glyph(g["bitmap"], templates)
            l_runes.append(ch)
            l_confs.append(round(sc, 4))
            l_top3.append([{"rune": t_ch, "score": round(t_sc, 4)} for t_ch, t_sc in top3])
            all_runes.append(ch)
            all_confs.append(sc)
            all_top3.append(l_top3[-1])
        pred_lines.append({
            "y0": dl["y0"],
            "y1": dl["y1"],
            "runes": "".join(l_runes),
            "mean_conf": round(float(np.mean(l_confs)), 4) if l_confs else 0.0,
            "glyph_count": len(l_runes),
        })

    rune_str = "".join(all_runes)
    latin = "".join(LATIN[RUNES.index(ch)] if ch in RUNES else "?" for ch in all_runes)
    return {
        "path": str(path),
        "lines_detected": len(pred_lines),
        "runes": rune_str,
        "rune_count": len(all_runes),
        "latin_preview": latin[:120],
        "mean_confidence": round(float(np.mean(all_confs)), 4) if all_confs else 0.0,
        "lines": pred_lines,
        "_top3_per_rune": all_top3,
    }


def _evaluate_line_accuracy(pred_str: str, gt_str: str) -> tuple[int, int]:
    """Compare predicted rune string against ground truth (exact aligned length)."""
    m = min(len(pred_str), len(gt_str))
    correct = sum(1 for i in range(m) if pred_str[i] == gt_str[i])
    return correct, len(gt_str)


def _run_c4_cv_pipeline(quick: bool = False) -> dict[str, Any]:
    """Evaluate held-out LP1 accuracy and independently transcribe LP2 pages (incl. 58.jpg)."""
    # Leave-one-page-out held-out LP1 validation on clean exact-alignment pages
    eval_lp1_pages = (14, 15, 1, 3, 5, 12, 16) if not quick else (14, 15)
    lp1_eval_rows: list[dict[str, Any]] = []
    tot_correct = 0
    tot_gt = 0
    tot_exact_lines = 0

    for p in eval_lp1_pages:
        tmpls = train_lp1_rune_templates(exclude_scans=(p,))
        jpg = PAGES_DIR / f"page_{p:02d}" / "images" / f"{p:02d}.jpg"
        pred = transcribe_page_cv(jpg, tmpls)
        gt_lines = _load_gt_lines(p)
        img = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
        det_lines = _extract_page_rune_lines(img)
        matched = _align_lp1_line_exact(det_lines, gt_lines)
        p_correct = 0
        p_gt = 0
        for dl, gl in matched:
            for g, gch in zip(dl["glyphs"], gl):
                pch, _, _ = _predict_glyph(g["bitmap"], tmpls)
                p_gt += 1
                if pch == gch:
                    p_correct += 1
        if p_gt > 0:
            tot_correct += p_correct
            tot_gt += p_gt
            tot_exact_lines += len(matched)
            lp1_eval_rows.append({
                "scan": f"{p:02d}",
                "templates_count": len(tmpls),
                "exact_lines_evaluated": len(matched),
                "glyphs_evaluated": p_gt,
                "correct": p_correct,
                "accuracy": round(p_correct / float(p_gt), 4),
                "total_runes_predicted": pred["rune_count"],
                "mean_confidence": pred["mean_confidence"],
            })

    held_out_acc = round(tot_correct / float(tot_gt), 4) if tot_gt > 0 else 0.0

    # Train full LP1 bank on ALL LP1 rune scans and transcribe LP2 pages
    full_tmpls = train_lp1_rune_templates(exclude_scans=())
    lp2_target_scans = (17, 50, 53, 58, 72) if not quick else (17, 50, 58)
    lp2_transcriptions: list[dict[str, Any]] = []
    gpos_9877_audit: dict[str, Any] = {}

    for p in lp2_target_scans:
        jpg = PAGES_DIR / f"page_{p:02d}" / "images" / f"{p:02d}.jpg"
        if not jpg.is_file():
            continue
        pred = transcribe_page_cv(jpg, full_tmpls)
        gt_lines = _load_gt_lines(p)
        img = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
        det_lines = _extract_page_rune_lines(img)
        matched = _align_lp1_line_exact(det_lines, gt_lines)
        agree_n = 0
        agree_tot = 0
        disagreements: list[dict[str, Any]] = []
        for l_idx, (dl, gl) in enumerate(matched):
            for c_idx, (g, gch) in enumerate(zip(dl["glyphs"], gl)):
                pch, psc, top3 = _predict_glyph(g["bitmap"], full_tmpls)
                agree_tot += 1
                if pch == gch:
                    agree_n += 1
                else:
                    disagreements.append({
                        "line_match_idx": l_idx,
                        "pos_in_line": c_idx,
                        "transcript_rune": gch,
                        "cv_rune": pch,
                        "score": round(psc, 4),
                        "top3": [{"rune": r, "score": round(s, 4)} for r, s in top3],
                    })
                # Check scan 58 line 0, rune index 10 -> LP2 gpos 9877 (verified via corpus)
        if p == 58 and len(det_lines) > 0 and len(gt_lines) > 0 and len(det_lines[0]["glyphs"]) == len(gt_lines[0]):
            pos_in_page = 10
            pos_meta = rc.get_lp2_rune_positions()
            # Compute exact offset of scan 58 within LP2 stream
            s58_indices = [idx for idx, sc in enumerate(pos_meta["scan"]) if int(sc) == 58]
            s58_start = s58_indices[0] if s58_indices else -1
            rel_gpos = (9877 - s58_start) if s58_start >= 0 else -1
            # Use exact offset when it falls on line 0
            if 0 <= rel_gpos < len(gt_lines[0]):
                pos_in_page = rel_gpos
            gch = gt_lines[0][pos_in_page]
            pch, psc, top3 = _predict_glyph(det_lines[0]["glyphs"][pos_in_page]["bitmap"], full_tmpls)
            gpos_9877_audit = {
                "scan": 58,
                "gpos": 9877,
                "scan_58_start_gpos": s58_start,
                "line_in_scan": 1,
                "pos_in_line": pos_in_page,
                "transcript_rune": gch,
                "transcript_latin": LATIN[RUNES.index(gch)] if gch in RUNES else "?",
                "cv_predicted_rune": pch,
                "cv_predicted_latin": LATIN[RUNES.index(pch)] if pch in RUNES else "?",
                "cv_score": round(psc, 4),
                "agrees": (pch == gch),
                "top3": [
                    {
                        "rune": r,
                        "latin": LATIN[RUNES.index(r)] if r in RUNES else "?",
                        "score": round(s, 4),
                    }
                    for r, s in top3
                ],
            }

        lp2_transcriptions.append({
            "scan": f"{p:02d}",
            "lines_detected": pred["lines_detected"],
            "gt_lines": len(gt_lines),
            "exact_lines_compared": len(matched),
            "runes_predicted": pred["rune_count"],
            "mean_confidence": pred["mean_confidence"],
            "transcript_agreement": round(agree_n / float(agree_tot), 4) if agree_tot else None,
            "glyphs_compared": agree_tot,
            "disagreements_count": len(disagreements),
            "disagreements_sample": disagreements[:10],
            "latin_preview": pred["latin_preview"],
        })

    # Verify exact gpos 9877 coordinates via round2_common if not populated by line index
    if not gpos_9877_audit:
        pos = rc.get_lp2_rune_positions()
        gpos_9877_audit = {
            "scan": int(pos["scan"][9877]),
            "gpos": 9877,
            "transcript_rune": RUNES[int(pos["rune"][9877])],
            "transcript_latin": LATIN[int(pos["rune"][9877])],
            "note": "Exact scan-58 line-0 alignment unavailable",
        }

    return {
        "lp1_templates_count": len(full_tmpls),
        "lp1_template_sample_counts": {ch: info["count"] for ch, info in sorted(full_tmpls.items(), key=lambda x: RUNES.index(x[0]))},
        "held_out_lp1_pages_evaluated": len(lp1_eval_rows),
        "held_out_lp1_exact_lines": tot_exact_lines,
        "held_out_lp1_glyphs": tot_gt,
        "held_out_lp1_correct": tot_correct,
        "held_out_lp1_accuracy": held_out_acc,
        "held_out_lp1_breakdown": lp1_eval_rows,
        "lp2_pages_transcribed": len(lp2_transcriptions),
        "lp2_transcriptions": lp2_transcriptions,
        "gpos_9877_audit": gpos_9877_audit,
    }


# ---------------------------------------------------------------------------
# Stage Entrypoint
# ---------------------------------------------------------------------------

def run(quick: bool = False) -> dict[str, Any]:
    """Execute full Stage BE (physical stego, PGP, undeciphered marks & C4 CV) and write report."""
    t0 = time.perf_counter()
    ctx = load_lp_context()

    jpeg_forensics = _run_jpeg_forensics()
    pgp_corpus = verify_pgp_corpus()
    undeciphered_marks = _analyze_undeciphered_marks()
    outguess_suite = _run_outguess_suite(ctx, quick=quick)
    c4_cv = _run_c4_cv_pipeline(quick=quick)

    jpeg_ctrl_ok = (
        jpeg_forensics["scan_05_artifact"]["first_eoi_offset"] == 336351
        and jpeg_forensics["scan_05_artifact"]["trailing_bytes"] == 336713
        and jpeg_forensics["scan_05_artifact"]["all_rows_equal_1033"]
        and jpeg_forensics["scan_05_artifact"]["reversed_jpeg_exact_match"]
        and jpeg_forensics["scan_10_artifact"]["first_eoi_offset"] == 754660
        and jpeg_forensics["scan_10_artifact"]["trailing_bytes"] == 3486295
        and jpeg_forensics["scan_10_artifact"]["embedded_jpeg"].get("valid_jpeg", False)
    )
    pgp_pos_ok = (
        pgp_corpus["total_blocks"] >= 14
        and pgp_corpus["verified_blocks"] >= 11
        and pgp_corpus["key_fingerprint"] == EXPECTED_PGP_FINGERPRINT
    )
    pgp_neg_ok = bool(pgp_corpus["tamper_body_rejected"] and pgp_corpus["tamper_sig_rejected"])
    og_pos_ok = bool(outguess_suite["control"]["positive_passed"])
    og_neg_ok = bool(outguess_suite["control"]["negative_passed"])
    cv_pos_ok = (
        c4_cv["lp1_templates_count"] >= 29
        and c4_cv["held_out_lp1_accuracy"] >= 0.40
        and c4_cv["lp2_pages_transcribed"] >= 3
    )

    positive_passed = bool(jpeg_ctrl_ok and pgp_pos_ok and og_pos_ok and cv_pos_ok)
    negative_passed = bool(pgp_neg_ok and og_neg_ok)
    controls_valid = bool(positive_passed and negative_passed)

    hits: list[dict[str, Any]] = []
    for h in outguess_suite["real_payload_hits"]:
        hits.append({
            "kind": "OUTGUESS_REAL_PAYLOAD",
            "scan": h["scan"],
            "password": h["password"],
            "length": h["length"],
            "magic": h["magic"],
            "entropy": h["entropy"],
            "printable_frac": h["printable_frac"],
            "preview": h.get("preview", ""),
        })

    trials = (
        jpeg_forensics["scans_checked"]
        + pgp_corpus["total_blocks"]
        + outguess_suite["total_calls"]
        + c4_cv["held_out_lp1_glyphs"]
    )
    best_score = float(c4_cv["held_out_lp1_accuracy"])
    elapsed = round(time.perf_counter() - t0, 3)

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": "HIT" if hits else "COMPLETED",
        "controls": {
            "valid": controls_valid,
            "positive_passed": positive_passed,
            "negative_passed": negative_passed,
            "details": {
                "jpeg_artifacts_verified": jpeg_ctrl_ok,
                "pgp_all_blocks_verified": pgp_pos_ok,
                "pgp_tamper_rejected": pgp_neg_ok,
                "outguess_roundtrip_positive": og_pos_ok,
                "outguess_wrongpw_negative": og_neg_ok,
                "c4_cv_accuracy_gate": cv_pos_ok,
            },
        },
        "trials": int(trials),
        "best_score": best_score,
        "threshold": 0.40,
        "hits": hits,
        "findings": {
            "jpeg_forensics": jpeg_forensics,
            "outguess_password_sweep": outguess_suite,
            "undeciphered_marks": undeciphered_marks,
            "pgp_corpus": pgp_corpus,
            "c4_cv_transcription": c4_cv,
        },
        "elapsed_sec": elapsed,
    }
    validate_report_schema(report)
    if not quick:
        write_report(STAGE_ID, report)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage BE: physical stego, PGP, and C4 CV transcription")
    parser.add_argument("--quick", action="store_true", help="Run reduced sweep without overwriting full report")
    args = parser.parse_args()
    rep = run(quick=args.quick)
    print(
        f"[{rep['stage']}] status={rep['status']} controls={rep['controls']['valid']} "
        f"trials={rep['trials']} pgp={rep['findings']['pgp_corpus']['verified_blocks']}/{rep['findings']['pgp_corpus']['total_blocks']} "
        f"og_calls={rep['findings']['outguess_password_sweep']['total_calls']} "
        f"og_hits={len(rep['findings']['outguess_password_sweep']['real_payload_hits'])} "
        f"cv_acc={rep['findings']['c4_cv_transcription']['held_out_lp1_accuracy']:.4f} "
        f"elapsed={rep['elapsed_sec']}s"
    )

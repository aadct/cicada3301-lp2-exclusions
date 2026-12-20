"""Shared constants, strict JSON I/O, OpenMP compiler, LP2 word metadata, and Py2.7 MT19937 for Round 3."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lp2_attack.common import (
    ALL_LP2_SEGMENTS,
    PROJECT_ROOT,
    RESULTS_DIR,
    TESTABLE_SEGMENTS,
    UPSTREAM_DIR,
    load_lp_context,
    validate_report_schema,
)
from tools.lpcore import corpus as lp_corpus
from tools.lpcore import gematria as lp_gematria

# Re-export canonical path and segment constants for Round 3 modules.
__all__ = [
    "ALL_LP2_SEGMENTS",
    "DATA_560_13_SHA256",
    "DATA_560_13_SIZE",
    "DATA_ROUND3_DIR",
    "DUKOTAH_13_LP2_DROPCAPS",
    "DUKOTAH_15_DROPCAP_INDICES",
    "DUKOTAH_15_DROPCAP_PAGES",
    "DUKOTAH_15_DROPCAP_RUNES",
    "LP2_CANONICAL_RUNE_COUNT",
    "LP2_CANONICAL_WORD_COUNT",
    "PROJECT_ROOT",
    "RESULTS_DIR",
    "STRICT_CXX_FLAGS",
    "TESTABLE_SEGMENTS",
    "UPSTREAM_DIR",
    "assert_strict_finite",
    "compile_round3_lib",
    "get_lp2_words",
    "load_strict_json",
    "py27_mt19937_genrand_int32",
    "py27_mt19937_stream",
    "write_round3_report",
]

DATA_ROUND3_DIR: Path = PROJECT_ROOT / "data_round3"

STRICT_CXX_FLAGS: tuple[str, ...] = (
    "-O3",
    "-std=c++17",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fopenmp",
    "-shared",
    "-fPIC",
)

LP2_CANONICAL_RUNE_COUNT: int = 12956
LP2_CANONICAL_WORD_COUNT: int = 2896

# Dukotah #64: 15 enlarged red initials across 13 book pages (0-based book pages 0..57 -> scans 17..74).
DUKOTAH_15_DROPCAP_PAGES: tuple[int, ...] = (
    0,
    3,
    3,
    6,
    8,
    15,
    23,
    27,
    33,
    33,
    39,
    40,
    54,
    56,
    57,
)
DUKOTAH_15_DROPCAP_RUNES: str = "ᛋᛚᛈᚪᛉᛚᚢᛗᛞᛝᛡᚠᚪᚫᛈ"
DUKOTAH_15_DROPCAP_INDICES: tuple[int, ...] = tuple(
    lp_gematria.RUNE_INDEX[ch] for ch in DUKOTAH_15_DROPCAP_RUNES
)
DUKOTAH_13_LP2_DROPCAPS: tuple[dict[str, Any], ...] = (
    {"pos": 0, "rune": "ᛋ", "img": "17.jpg"},
    {"pos": 729, "rune": "ᛚ", "img": "20.jpg"},
    {"pos": 848, "rune": "ᛈ", "img": "20.jpg"},
    {"pos": 1541, "rune": "ᚪ", "img": "23.jpg"},
    {"pos": 1874, "rune": "ᛉ", "img": "25.jpg"},
    {"pos": 3612, "rune": "ᛚ", "img": "32.jpg"},
    {"pos": 5506, "rune": "ᚢ", "img": "40.jpg"},
    {"pos": 6527, "rune": "ᛗ", "img": "44.jpg"},
    {"pos": 7960, "rune": "ᛞ", "img": "50.jpg"},
    {"pos": 8051, "rune": "ᛝ", "img": "50.jpg"},
    {"pos": 9519, "rune": "ᛡ", "img": "56.jpg"},
    {"pos": 9640, "rune": "ᚠ", "img": "57.jpg"},
    {"pos": 12648, "rune": "ᚪ", "img": "71.jpg"},
)

# External pad DATA/560.13 inside Archive.org 3301.iso.
DATA_560_13_SHA256: str = "db79072ce580efa54acf5f31f3ef0eb00aef867871a051d04e27ee5e7fbc112f"
DATA_560_13_SIZE: int = 118818811


def compile_round3_lib(
    cpp_path: Path | str,
    so_path: Path | str,
    extra_flags: Sequence[str] = (),
    force: bool = False,
) -> Path:
    """Atomically compile a Round 3 C++ engine with strict warnings-as-errors and OpenMP."""
    src = Path(cpp_path)
    out = Path(so_path)
    if not src.is_file():
        raise FileNotFoundError(f"C++ source not found: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not force and out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out

    fd, tmp_name = tempfile.mkstemp(
        dir=str(out.parent),
        prefix=f".{out.stem}.",
        suffix=".so.tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = ["g++", *STRICT_CXX_FLAGS, *extra_flags, str(src), "-o", str(tmp_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise RuntimeError(
                f"g++ failed ({proc.returncode}) compiling {src}:\n{detail}"
            )
        os.chmod(tmp_path, 0o755)
        os.replace(tmp_path, out)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out


def _check_finite_recursive(obj: Any, path: str) -> None:
    if obj is None or isinstance(obj, (bool, str, bytes)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {path}")
        return
    if isinstance(obj, int):
        return
    if isinstance(obj, complex):
        if not (math.isfinite(obj.real) and math.isfinite(obj.imag)):
            raise ValueError(f"Non-finite complex {obj!r} at {path}")
        return
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numpy float {obj!r} at {path}")
        return
    if isinstance(obj, (np.integer, np.bool_)):
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("f", "c") and not bool(np.all(np.isfinite(obj))):
            raise ValueError(f"Non-finite numpy array at {path}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite_recursive(k, f"{path}.<key:{k!r}>")
            _check_finite_recursive(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _check_finite_recursive(item, f"{path}[{i}]")
        return
    if isinstance(obj, (set, frozenset)):
        for item in obj:
            _check_finite_recursive(item, f"{path}{{elem}}")
        return


def assert_strict_finite(obj: Any) -> None:
    """Recursively verify that no NaN, Inf, or -Inf values exist anywhere in `obj`."""
    _check_finite_recursive(obj, "$")


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def load_strict_json(path: Path | str) -> Any:
    """Load JSON strictly, rejecting NaN, Infinity, and -Infinity constants."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_non_finite_constant)
    assert_strict_finite(data)
    return data


def write_round3_report(
    stage_id: str,
    report: dict[str, Any],
    results_dir: Path | str | None = None,
) -> Path:
    """Validate schema & strict finiteness and atomically write `<results_dir>/<stage_id>.json`."""
    if not isinstance(stage_id, str) or not stage_id.strip():
        raise ValueError("stage_id must be a non-empty string")
    validate_report_schema(report)
    assert_strict_finite(report)
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stage_id}.json"

    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_dir),
        prefix=f".{stage_id}.",
        suffix=".json.tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out_path


def _load_red_ink_scans(overlay_path: Path | None = None) -> set[int]:
    """Return the set of scan indices that contain red ink according to `results/scan_overlay.json`."""
    path = overlay_path if overlay_path is not None else (RESULTS_DIR / "scan_overlay.json")
    if not path.is_file():
        return set()
    overlay = load_strict_json(path)
    red_scans: set[int] = set()
    for key, entry in overlay.items():
        if not isinstance(entry, dict):
            continue
        frac = entry.get("red_pixel_fraction", 0.0)
        regions = entry.get("red_regions") or ()
        if (isinstance(frac, (int, float)) and frac > 0.0) or bool(regions):
            try:
                red_scans.add(int(key))
            except ValueError:
                continue
    return red_scans


def get_lp2_words(ctx: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Return the 2,896 canonical LP2 rune words with parity, position, red-ink, and line-wrap metadata."""
    if ctx is None:
        ctx = load_lp_context()
    corpus: lp_corpus.Corpus = ctx["corpus"]
    lp2_seg_set = set(ALL_LP2_SEGMENTS)

    lp2_words = [w for w in corpus.rune_words() if w.segment in lp2_seg_set]
    units = corpus.rune_units()
    lp2_unit_lines = [
        units["line"][i]
        for i, seg in enumerate(units["segment"])
        if seg in lp2_seg_set
    ]
    red_scans = _load_red_ink_scans()

    out: list[dict[str, Any]] = []
    pos = 0
    for idx, w in enumerate(lp2_words):
        runes = list(w.runes)
        length = len(runes)
        rune_sum = sum(runes)
        end_pos = pos + length
        word_lines = lp2_unit_lines[pos:end_pos]
        wraps_line = len(set(word_lines)) > 1
        scan = int(w.scan)
        out.append(
            {
                "word_idx": idx,
                "runes": runes,
                "length": length,
                "rune_sum": rune_sum,
                "parity": rune_sum % 2,
                "start_pos": pos,
                "end_pos": end_pos,
                "segment": int(w.segment),
                "scan": scan,
                "book_page": scan - lp_corpus.FIRST_LP2_SCAN,
                "paragraph": int(w.paragraph),
                "clause": int(w.clause),
                "line": int(w.line),
                "has_red_ink": scan in red_scans,
                "wraps_line": wraps_line,
            }
        )
        pos = end_pos

    if len(out) != LP2_CANONICAL_WORD_COUNT or pos != LP2_CANONICAL_RUNE_COUNT:
        raise RuntimeError(
            f"Canonical LP2 mismatch: got {len(out)} words / {pos} runes, "
            f"expected {LP2_CANONICAL_WORD_COUNT} / {LP2_CANONICAL_RUNE_COUNT}"
        )
    return out


# Exact CPython 2.7 Mersenne Twister (MT19937) matching Modules/_randommodule.c.
_MT_N = 624
_MT_M = 397
_MT_MATRIX_A = 0x9908B0DF
_MT_UPPER_MASK = 0x80000000
_MT_LOWER_MASK = 0x7FFFFFFF
_MT_MASK32 = 0xFFFFFFFF


class _Py27MT19937:
    """Pure-Python CPython 2.7 MT19937 initialized via init_by_array([seed & 0xFFFFFFFF])."""

    __slots__ = ("_mt", "_mti")

    def __init__(self, seed: int) -> None:
        mt = [0] * _MT_N
        mt[0] = 19650218 & _MT_MASK32
        for mti in range(1, _MT_N):
            mt[mti] = (
                1812433253 * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) + mti
            ) & _MT_MASK32

        init_key = (int(seed) & _MT_MASK32,)
        key_length = 1
        i = 1
        j = 0
        for _ in range(_MT_N):
            mt[i] = (
                (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525))
                + init_key[j]
                + j
            ) & _MT_MASK32
            i += 1
            j += 1
            if i >= _MT_N:
                mt[0] = mt[_MT_N - 1]
                i = 1
            if j >= key_length:
                j = 0
        for _ in range(_MT_N - 1):
            mt[i] = (
                (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i
            ) & _MT_MASK32
            i += 1
            if i >= _MT_N:
                mt[0] = mt[_MT_N - 1]
                i = 1
        mt[0] = 0x80000000
        self._mt = mt
        self._mti = _MT_N

    def _twist(self) -> None:
        mt = self._mt
        for kk in range(_MT_N - _MT_M):
            y = (mt[kk] & _MT_UPPER_MASK) | (mt[kk + 1] & _MT_LOWER_MASK)
            mt[kk] = mt[kk + _MT_M] ^ (y >> 1) ^ (_MT_MATRIX_A if (y & 1) else 0)
        for kk in range(_MT_N - _MT_M, _MT_N - 1):
            y = (mt[kk] & _MT_UPPER_MASK) | (mt[kk + 1] & _MT_LOWER_MASK)
            mt[kk] = mt[kk + (_MT_M - _MT_N)] ^ (y >> 1) ^ (_MT_MATRIX_A if (y & 1) else 0)
        y = (mt[_MT_N - 1] & _MT_UPPER_MASK) | (mt[0] & _MT_LOWER_MASK)
        mt[_MT_N - 1] = mt[_MT_M - 1] ^ (y >> 1) ^ (_MT_MATRIX_A if (y & 1) else 0)
        self._mti = 0

    def genrand_int32(self) -> int:
        if self._mti >= _MT_N:
            self._twist()
        y = self._mt[self._mti]
        self._mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & _MT_MASK32

    def genrand_res53(self) -> float:
        a = self.genrand_int32() >> 5
        b = self.genrand_int32() >> 6
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)

    def randbelow(self, n: int) -> int:
        # Matches CPython Random._randbelow using getrandbits(k) rejection sampling.
        k = n.bit_length()
        shift = 32 - k
        r = self.genrand_int32() >> shift
        while r >= n:
            r = self.genrand_int32() >> shift
        return r


def py27_mt19937_genrand_int32(seed: int, n: int) -> list[int]:
    """Return the first `n` 32-bit outputs from CPython 2.7 MT19937 seeded with `seed`."""
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    rng = _Py27MT19937(seed)
    return [rng.genrand_int32() for _ in range(n)]


def py27_mt19937_stream(
    seed: int,
    length: int,
    reducer: str = "random29",
) -> list[int]:
    """Generate a reduced stream from CPython 2.7 MT19937.

    Supported reducers:
      - "random29": int(genrand_res53() * 29.0)
      - "mod29": genrand_int32() % 29
      - "randrange29": _randbelow(29) via getrandbits(5) rejection sampling
      - "random36": int(genrand_res53() * 36.0)
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    rng = _Py27MT19937(seed)
    if reducer == "random29":
        return [int(rng.genrand_res53() * 29.0) for _ in range(length)]
    if reducer == "mod29":
        return [rng.genrand_int32() % 29 for _ in range(length)]
    if reducer == "randrange29":
        return [rng.randbelow(29) for _ in range(length)]
    if reducer == "random36":
        return [int(rng.genrand_res53() * 36.0) for _ in range(length)]
    raise ValueError(
        f"Unsupported reducer {reducer!r}; expected one of "
        "('random29', 'mod29', 'randrange29', 'random36')"
    )

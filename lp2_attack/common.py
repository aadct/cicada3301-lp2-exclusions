"""Shared context loading, schema validation, report writing, and Runeglish helpers."""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = PROJECT_ROOT / "upstream"
RESULTS_DIR = PROJECT_ROOT / "results"

if UPSTREAM_DIR.is_dir() and str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from tools.lpcore import corpus as lp_corpus  # noqa: E402
from tools.lpcore import detect as lp_detect  # noqa: E402
from tools.lpcore import gematria as lp_gematria  # noqa: E402
from tools.lpcore import keys as lp_keys  # noqa: E402
from tools.lpcore import verify as lp_verify  # noqa: E402

TESTABLE_SEGMENTS: tuple[int, ...] = (7, 8, 9, 11, 12, 13, 14, 15)
ALL_LP2_SEGMENTS: tuple[int, ...] = (7, 8, 9, 10, 11, 12, 13, 14, 15)

ALLOWED_STATUSES: frozenset[str] = frozenset({"COMPLETED", "HIT", "FAILED", "SKIPPED"})
REQUIRED_REPORT_KEYS: frozenset[str] = frozenset(
    {
        "stage",
        "status",
        "controls",
        "trials",
        "best_score",
        "threshold",
        "hits",
        "findings",
        "elapsed_sec",
    }
)

_WORD_RE = re.compile(r"[A-Za-z]+")


def load_lp_context() -> dict[str, Any]:
    """Load canonical Liber Primus corpus, LP1 unigrams, LP2 rune streams, grid, hash, and wordlist."""
    corpus = lp_corpus.load_corpus()
    translation = lp_verify.load_translation()
    plain_words = lp_keys.solved_plaintext_words(corpus, translation)
    plain_runes = [r for word in plain_words for r in word]
    q = lp_detect.unigram(plain_runes)

    lp2_segments = {seg: corpus.segment_runes(seg) for seg in ALL_LP2_SEGMENTS}
    lp2_all_runes = [r for seg in ALL_LP2_SEGMENTS for r in lp2_segments[seg]]
    grid_bytes = bytes(lp_keys.grid_bytes(corpus))
    an_end_hash = lp_keys.an_end_hash(corpus)

    wordlist_path = UPSTREAM_DIR / "data" / "corpora" / "wordlist.txt"
    wordlist = {
        line.strip().upper()
        for line in wordlist_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    return {
        "corpus": corpus,
        "translation": translation,
        "q": q,
        "plain_words": plain_words,
        "lp2_segments": lp2_segments,
        "lp2_all_runes": lp2_all_runes,
        "grid_bytes": grid_bytes,
        "an_end_hash": an_end_hash,
        "wordlist": wordlist,
    }


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isnan(val)


def validate_report_schema(report: dict[str, Any]) -> None:
    """Validate a stage report dictionary against the standard JSON report schema."""
    if not isinstance(report, dict):
        raise ValueError("Report must be a dictionary")

    missing = REQUIRED_REPORT_KEYS - set(report.keys())
    if missing:
        raise ValueError(f"Report missing required keys: {sorted(missing)}")

    stage = report["stage"]
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("Report 'stage' must be a non-empty string")

    status = report["status"]
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Invalid status {status!r}; allowed: {sorted(ALLOWED_STATUSES)}")

    controls = report["controls"]
    if not isinstance(controls, dict):
        raise ValueError("Report 'controls' must be a dictionary")
    if "valid" not in controls or not isinstance(controls["valid"], bool):
        raise ValueError("Report 'controls.valid' must be a boolean")
    for bool_key in ("positive_passed", "negative_passed"):
        if bool_key in controls and not isinstance(controls[bool_key], bool):
            raise ValueError(f"Report 'controls.{bool_key}' must be a boolean")
    if "details" in controls and not isinstance(controls["details"], dict):
        raise ValueError("Report 'controls.details' must be a dictionary")

    trials = report["trials"]
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 0:
        raise ValueError("Report 'trials' must be a non-negative integer")

    if not _is_real_number(report["best_score"]):
        raise ValueError("Report 'best_score' must be a valid number")
    if not _is_real_number(report["threshold"]):
        raise ValueError("Report 'threshold' must be a valid number")

    if not isinstance(report["hits"], list):
        raise ValueError("Report 'hits' must be a list")
    if not isinstance(report["findings"], dict):
        raise ValueError("Report 'findings' must be a dict")

    elapsed = report["elapsed_sec"]
    if not _is_real_number(elapsed) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Report 'elapsed_sec' must be a non-negative finite number")


def write_report(
    stage_id: str,
    report: dict[str, Any],
    results_dir: Path | str | None = None,
) -> Path:
    """Validate `report` and write it as UTF-8 JSON to `<results_dir>/<stage_id>.json`."""
    if not isinstance(stage_id, str) or not stage_id.strip():
        raise ValueError("stage_id must be a non-empty string")
    validate_report_schema(report)
    out_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{stage_id}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def decode_preview(
    cipher: Sequence[int],
    key: Sequence[int],
    mode: str = "sub",
) -> str:
    """Decode rune index sequence `cipher` with cyclic `key` in `mode` and return Runeglish text."""
    if mode not in lp_detect.MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {lp_detect.MODES}")
    if not key:
        raise ValueError("key must not be empty")
    if not cipher:
        return ""

    n = lp_gematria.N
    klen = len(key)
    if mode == "sub":
        plain = [(c - key[i % klen]) % n for i, c in enumerate(cipher)]
    elif mode == "add":
        plain = [(c + key[i % klen]) % n for i, c in enumerate(cipher)]
    else:
        plain = [(key[i % klen] - c) % n for i, c in enumerate(cipher)]
    return lp_gematria.indices_to_latin(plain)


def _in_wordlist(word: str, wordlist: set[str]) -> bool:
    return word in wordlist or word.lower() in wordlist


def _dp_unspaced_coverage(text: str, wordlist: set[str], min_len: int = 3, max_len: int = 16) -> float:
    """Compute fraction of characters in unspaced Runeglish covered by dictionary words >= min_len."""
    n = len(text)
    if n == 0:
        return 0.0
    dp = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        best = dp[i + 1]
        limit = min(n, i + max_len)
        for j in range(i + min_len, limit + 1):
            if _in_wordlist(text[i:j], wordlist):
                cand = (j - i) + dp[j]
                if cand > best:
                    best = cand
        dp[i] = best
    return dp[0] / n


def score_english_words(latin_text: str, wordlist: set[str]) -> dict[str, Any]:
    """Score decoded Latin/Runeglish text against an English wordlist."""
    tokens = _WORD_RE.findall(latin_text.upper())
    word_count = len(tokens)
    if word_count == 0:
        return {
            "word_count": 0,
            "matched_words": 0,
            "match_fraction": 0.0,
            "matched_chars": 0,
            "total_chars": 0,
            "char_fraction": 0.0,
            "matched_list": [],
        }

    matched_list = [w for w in tokens if _in_wordlist(w, wordlist)]
    matched_words = len(matched_list)
    total_chars = sum(len(w) for w in tokens)
    matched_chars = sum(len(w) for w in matched_list)
    match_fraction = matched_words / word_count
    char_fraction = matched_chars / total_chars if total_chars else 0.0

    result: dict[str, Any] = {
        "word_count": word_count,
        "matched_words": matched_words,
        "match_fraction": match_fraction,
        "matched_chars": matched_chars,
        "total_chars": total_chars,
        "char_fraction": char_fraction,
        "matched_list": matched_list[:20],
    }
    if word_count == 1 and len(tokens[0]) >= 12:
        result["unspaced_char_fraction"] = _dp_unspaced_coverage(tokens[0], wordlist)
    return result

"""LP2 cryptanalysis pipeline package."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_ROOT = PROJECT_ROOT / "upstream"

if UPSTREAM_ROOT.is_dir() and str(UPSTREAM_ROOT) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_ROOT))

from .common import (  # noqa: E402
    ALL_LP2_SEGMENTS,
    ALLOWED_STATUSES,
    PROJECT_ROOT as _PROJECT_ROOT,
    RESULTS_DIR,
    TESTABLE_SEGMENTS,
    UPSTREAM_DIR,
    decode_preview,
    load_lp_context,
    score_english_words,
    validate_report_schema,
    write_report,
)

__all__ = [
    "ALL_LP2_SEGMENTS",
    "ALLOWED_STATUSES",
    "PROJECT_ROOT",
    "RESULTS_DIR",
    "TESTABLE_SEGMENTS",
    "UPSTREAM_DIR",
    "UPSTREAM_ROOT",
    "decode_preview",
    "load_lp_context",
    "score_english_words",
    "validate_report_schema",
    "write_report",
]

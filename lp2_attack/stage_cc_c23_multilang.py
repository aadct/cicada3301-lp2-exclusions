"""Round 3 T4: Multilingual C23 Blind Running-Key Beam Decoder (V-DELETE & V-SILENT mod-36).

Supports six languages with strict 80/20 disjoint train/holdout splits cached under
`data_round3/corpora/`:
  - LATIN       : Gutenberg pg218.txt (Caesar) + pg227.txt (Vergil Aeneid)
  - OLD_ENGLISH : Gutenberg pg9701.txt (Beowulf poem body) + upstream deor_poem.txt (OE text)
  - KJV         : Gutenberg pg10.txt (King James Bible)
  - GERMAN      : Gutenberg pg2229.txt (Goethe Faust I)
  - FRENCH      : Gutenberg pg4650.txt (Voltaire Candide) + pg17489.txt (Hugo Les Miserables I)
  - ABJAD       : Consonantal skeleton (Runeglish vowels stripped) of upstream emerson_essays.txt
"""

from __future__ import annotations

import ctypes
import math
import random
import re
import time
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import common
from . import round2_common as rc
from .stage_c_common import (
    DATA_ROUND3_DIR,
    PROJECT_ROOT,
    TESTABLE_SEGMENTS,
    UPSTREAM_DIR,
    compile_round3_lib,
    write_round3_report,
)
from tools.lpcore import gematria as lp_gematria  # noqa: E402

STAGE_ID = "stage_cc_c23_multilang"
LANGUAGE_NAMES: tuple[str, ...] = (
    "LATIN",
    "OLD_ENGLISH",
    "KJV",
    "GERMAN",
    "FRENCH",
    "ABJAD",
)

CPP_PATH: Path = Path(__file__).resolve().with_name("stage_cc_engine.cpp")
SO_PATH: Path = Path(__file__).resolve().with_name("libstage_cc.so")
DEFAULT_CORPORA_DIR: Path = DATA_ROUND3_DIR / "corpora"

_N = rc.N_RUNES  # 29
_SPACE = rc.SPACE_TOKEN  # 29
_SP_VOCAB = rc.LM_VOCAB_SIZE  # 30
_MODE_MAP: dict[str, int] = {"none": 0, "v_delete": 1, "v_silent": 2}
_SIGN_MAP: dict[str, int] = {"sub": 0, "add": 1, "beaufort": 2}

_GUTENBERG_FILES: dict[str, tuple[str, ...]] = {
    "LATIN": ("pg218.txt", "pg227.txt"),
    "OLD_ENGLISH": ("pg9701.txt",),
    "KJV": ("pg10.txt",),
    "GERMAN": ("pg2229.txt",),
    "FRENCH": ("pg4650.txt", "pg17489.txt"),
    "ABJAD": (),
}

_GUTENBERG_IDS: dict[str, int] = {
    "pg218.txt": 218,
    "pg227.txt": 227,
    "pg9701.txt": 9701,
    "pg10.txt": 10,
    "pg2229.txt": 2229,
    "pg4650.txt": 4650,
    "pg17489.txt": 17489,
}

_LIB_CACHE: ctypes.CDLL | None = None
_CORPORA_CACHE: dict[Path, dict[str, Any]] = {}
_RES_CACHE: dict[tuple[Path, str], dict[str, Any]] = {}


def _ptr_f32(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ptr_i32(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_i8(arr: np.ndarray | None) -> Any:
    if arr is None or arr.size == 0:
        return None
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    so = compile_round3_lib(CPP_PATH, SO_PATH)
    lib = ctypes.CDLL(str(so))
    decode_args = [
        ctypes.POINTER(ctypes.c_int),      # cipher
        ctypes.c_int,                      # L
        ctypes.POINTER(ctypes.c_int),      # word_ends
        ctypes.c_int,                      # mode
        ctypes.c_int,                      # sign
        ctypes.c_int,                      # beam_width
        ctypes.c_double,                   # keep_prob
        ctypes.c_double,                   # silent_prob
        ctypes.c_double,                   # silent_key_pen
        ctypes.POINTER(ctypes.c_float),    # sp_lp1
        ctypes.POINTER(ctypes.c_float),    # sp_lp2
        ctypes.POINTER(ctypes.c_float),    # sp_lp3
        ctypes.POINTER(ctypes.c_float),    # sp_lp4
        ctypes.POINTER(ctypes.c_float),    # un_lp1
        ctypes.POINTER(ctypes.c_float),    # un_lp2
        ctypes.POINTER(ctypes.c_float),    # un_lp3
        ctypes.POINTER(ctypes.c_float),    # un_lp4
        ctypes.POINTER(ctypes.c_int32),    # un_p4_to_row
        ctypes.POINTER(ctypes.c_float),    # un_row_lp5
        ctypes.POINTER(ctypes.c_int32),    # trie_next
        ctypes.POINTER(ctypes.c_int8),     # trie_is_word
        ctypes.POINTER(ctypes.c_float),    # trie_bonus
        ctypes.POINTER(ctypes.c_int),      # out_plain
        ctypes.POINTER(ctypes.c_int),      # out_key
        ctypes.POINTER(ctypes.c_int),      # out_skips
        ctypes.POINTER(ctypes.c_double),   # out_scores
    ]
    lib.cc_c23_multilang_decode.argtypes = decode_args
    lib.cc_c23_multilang_decode.restype = ctypes.c_int

    batch_args = [
        ctypes.POINTER(ctypes.c_int),      # ciphers
        ctypes.c_int,                      # n_items
        ctypes.c_int,                      # L
        ctypes.POINTER(ctypes.c_int),      # word_ends_batch
        ctypes.c_int,                      # mode
        ctypes.c_int,                      # sign
        ctypes.c_int,                      # beam_width
        ctypes.c_double,                   # keep_prob
        ctypes.c_double,                   # silent_prob
        ctypes.c_double,                   # silent_key_pen
        ctypes.POINTER(ctypes.c_float),    # sp_lp1
        ctypes.POINTER(ctypes.c_float),    # sp_lp2
        ctypes.POINTER(ctypes.c_float),    # sp_lp3
        ctypes.POINTER(ctypes.c_float),    # sp_lp4
        ctypes.POINTER(ctypes.c_float),    # un_lp1
        ctypes.POINTER(ctypes.c_float),    # un_lp2
        ctypes.POINTER(ctypes.c_float),    # un_lp3
        ctypes.POINTER(ctypes.c_float),    # un_lp4
        ctypes.POINTER(ctypes.c_int32),    # un_p4_to_row
        ctypes.POINTER(ctypes.c_float),    # un_row_lp5
        ctypes.POINTER(ctypes.c_int32),    # trie_next
        ctypes.POINTER(ctypes.c_int8),     # trie_is_word
        ctypes.POINTER(ctypes.c_float),    # trie_bonus
        ctypes.POINTER(ctypes.c_int),      # out_plain_batch
        ctypes.POINTER(ctypes.c_int),      # out_key_batch
        ctypes.POINTER(ctypes.c_int),      # out_skips_batch
        ctypes.POINTER(ctypes.c_double),   # out_scores_batch
    ]
    lib.cc_c23_multilang_batch.argtypes = batch_args
    lib.cc_c23_multilang_batch.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def _extract_beowulf_body(text: str) -> str:
    body = rc._strip_gutenberg_boilerplate(text)
    m_start = re.search(r"hw[æǣ]t!?\s+w[ēe]", body, flags=re.IGNORECASE)
    if m_start is not None:
        body = body[m_start.start() :]
    m_end = re.search(
        r"\n\s*LIST OF NAMES;\s*NOTES;\s*AND\s*GLOSSARY\.?",
        body,
        flags=re.IGNORECASE,
    )
    if m_end is not None:
        body = body[: m_end.start()]
    # Strip Roman-numeral English section headings inside Beowulf.
    body = re.sub(r"(?m)^\s*[IVXLC]+\.\s+[A-Z0-9 \-,.'’]+\s*$", "", body)
    return body


def _extract_deor_oe(text: str) -> str:
    oe = text.split("DEOR POEM (MODERN ENGLISH")[0]
    oe = oe.replace("DEOR POEM (OLD ENGLISH)", "")
    return oe


def _normalize_language_text(text: str, language: str) -> str:
    lang = language.upper()
    if lang not in LANGUAGE_NAMES:
        raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGE_NAMES}")
    t = (
        text.replace("ß", "SS")
        .replace("ẞ", "SS")
        .replace("æ", "AE")
        .replace("Æ", "AE")
        .replace("ǣ", "AE")
        .replace("Ǣ", "AE")
        .replace("œ", "OE")
        .replace("Œ", "OE")
        .replace("þ", "TH")
        .replace("Þ", "TH")
        .replace("ð", "TH")
        .replace("Ð", "TH")
    )
    if lang == "GERMAN":
        t = (
            t.replace("ä", "AE")
            .replace("Ä", "AE")
            .replace("ö", "OE")
            .replace("Ö", "OE")
            .replace("ü", "UE")
            .replace("Ü", "UE")
        )
    # Strip combining diacritics (macrons, acute/grave/circumflex accents, cedillas, etc.).
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return t


def language_text_to_runes(
    text: str,
    language: str,
    include_spaces: bool = False,
) -> list[int]:
    """Convert raw text for `language` into Runeglish indices `0..28` (optional `29` space)."""
    lang = language.upper()
    if lang not in LANGUAGE_NAMES:
        raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGE_NAMES}")
    norm = _normalize_language_text(text, lang)
    tokens = rc.text_to_runeglish_tokens(norm, include_spaces=include_spaces)
    if lang != "ABJAD":
        return tokens
    out: list[int] = []
    for tok in tokens:
        if tok == _SPACE:
            if include_spaces and out and out[-1] != _SPACE:
                out.append(_SPACE)
        elif tok not in rc._VOWEL_RUNES:
            out.append(tok)
    if include_spaces and out and out[-1] == _SPACE:
        out.pop()
    return out


def _download_gutenberg_if_missing(filename: str, target_dir: Path) -> Path:
    path = target_dir / filename
    if path.is_file() and path.stat().st_size > 1000:
        return path
    pg_id = _GUTENBERG_IDS[filename]
    url = f"https://www.gutenberg.org/cache/epub/{pg_id}/pg{pg_id}.txt"
    target_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "cicada-lp2-round3/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    path.write_bytes(data)
    return path


def _split_disjoint_80_20(spaced_tokens: list[int]) -> tuple[list[int], list[int], list[int], list[int]]:
    """Split `spaced_tokens` strictly at a word boundary closest to 80/20."""
    n = len(spaced_tokens)
    target = int(0.80 * n)
    split_idx = target
    for delta in range(0, min(500, n)):
        hi = target + delta
        lo = target - delta
        if hi < n and spaced_tokens[hi] == _SPACE:
            split_idx = hi
            break
        if lo > 0 and spaced_tokens[lo] == _SPACE:
            split_idx = lo
            break
    train_sp = spaced_tokens[:split_idx]
    holdout_sp = spaced_tokens[split_idx + 1 :] if split_idx < n and spaced_tokens[split_idx] == _SPACE else spaced_tokens[split_idx:]
    train_un = [r for r in train_sp if 0 <= r < _N]
    holdout_un = [r for r in holdout_sp if 0 <= r < _N]
    return train_un, holdout_un, train_sp, holdout_sp


def ensure_multilang_corpora(corpora_dir: Path | str | None = None) -> dict[str, Any]:
    """Download/load and strictly 80/20 split all six multilingual corpora."""
    base = Path(corpora_dir) if corpora_dir is not None else DEFAULT_CORPORA_DIR
    resolved = base.resolve()
    if resolved in _CORPORA_CACHE:
        return _CORPORA_CACHE[resolved]

    base.mkdir(parents=True, exist_ok=True)
    corpora: dict[str, Any] = {}
    deor_path = UPSTREAM_DIR / "data" / "corpora" / "deor_poem.txt"
    emerson_path = UPSTREAM_DIR / "data" / "corpora" / "emerson_essays.txt"

    for lang in LANGUAGE_NAMES:
        spaced_all: list[int] = []
        sources: list[str] = []

        if lang == "ABJAD":
            if not emerson_path.is_file():
                raise FileNotFoundError(f"Missing ABJAD base corpus: {emerson_path}")
            raw = emerson_path.read_text(encoding="utf-8", errors="replace")
            spaced_all.extend(language_text_to_runes(raw, "ABJAD", include_spaces=True))
            sources.append(str(emerson_path))
        else:
            for fn in _GUTENBERG_FILES[lang]:
                fp = _download_gutenberg_if_missing(fn, base)
                raw = fp.read_text(encoding="utf-8", errors="replace")
                body = _extract_beowulf_body(raw) if fn == "pg9701.txt" else rc._strip_gutenberg_boilerplate(raw)
                toks = language_text_to_runes(body, lang, include_spaces=True)
                if spaced_all and toks:
                    spaced_all.append(_SPACE)
                spaced_all.extend(toks)
                sources.append(str(fp))
            if lang == "OLD_ENGLISH" and deor_path.is_file():
                raw_deor = deor_path.read_text(encoding="utf-8", errors="replace")
                toks_deor = language_text_to_runes(_extract_deor_oe(raw_deor), lang, include_spaces=True)
                if spaced_all and toks_deor:
                    spaced_all.append(_SPACE)
                spaced_all.extend(toks_deor)
                sources.append(str(deor_path))

        train_un, holdout_un, train_sp, holdout_sp = _split_disjoint_80_20(spaced_all)
        if len(train_un) < 5000 or len(holdout_un) < 500:
            raise RuntimeError(
                f"Corpus {lang} too small after split: train={len(train_un)}, holdout={len(holdout_un)}"
            )
        corpora[lang] = {
            "language": lang,
            "train_tokens": train_un,
            "holdout_tokens": holdout_un,
            "train_spaced": train_sp,
            "holdout_spaced": holdout_sp,
            "train_runes": len(train_un),
            "holdout_runes": len(holdout_un),
            "total_runes": len(train_un) + len(holdout_un),
            "vocab_active_runes": len(set(train_un)),
            "disjoint_split": "80/20_word_boundary",
            "sources": sources,
        }

    _CORPORA_CACHE[resolved] = corpora
    return corpora


def _build_flat_lm4_numpy(
    tokens: Sequence[int],
    vocab: int,
    weights: tuple[float, float, float, float] = (0.05, 0.15, 0.30, 0.50),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized 1..4-gram interpolated log-prob tables via `numpy.bincount`."""
    arr = np.asarray(tokens, dtype=np.int64)
    n = int(arr.size)
    v = int(vocab)
    w0, w1, w2, w3 = (float(x) / sum(weights) for x in weights)
    smooth1, smooth2, smooth3, smooth4 = 0.25, 0.10, 0.05, 0.02

    # Unigram
    c1 = np.bincount(arr, minlength=v).astype(np.float64) + smooth1
    p1 = c1 / float(np.sum(c1))
    lp1 = np.log(np.maximum(p1, 1e-12)).astype(np.float32)

    # Bigram
    w01 = max(1e-9, w0 + w1)
    c2 = np.zeros((v, v), dtype=np.float64)
    if n >= 2:
        idx2 = arr[:-1] * v + arr[1:]
        c2 = np.bincount(idx2, minlength=v * v).reshape(v, v).astype(np.float64)
    d2 = c2.sum(axis=1, keepdims=True)
    r2 = (c2 + smooth2) / (d2 + smooth2 * v)
    p2 = (w0 / w01) * p1[None, :] + (w1 / w01) * r2
    lp2 = np.log(np.maximum(p2, 1e-12)).astype(np.float32)

    # Trigram
    w012 = max(1e-9, w0 + w1 + w2)
    base3 = np.broadcast_to(w012 * p1[None, None, :], (v, v, v)).copy()
    has2 = (d2[:, 0] > 0)
    if np.any(has2):
        base3[:, has2, :] += w1 * (r2[has2, :] - p1[None, :])[None, :, :]
    if n >= 3:
        idx3 = (arr[:-2] * v + arr[1:-1]) * v + arr[2:]
        c3 = np.bincount(idx3, minlength=v * v * v).reshape(v, v, v).astype(np.float64)
        d3 = c3.sum(axis=2, keepdims=True)
        mask3 = d3[:, :, 0] > 0
        if np.any(mask3):
            r3 = (c3[mask3] + smooth3) / (d3[mask3] + smooth3 * v)
            base3[mask3] += w2 * (r3 - p1[None, :])
    lp3 = np.log(np.maximum(base3 / w012, 1e-12)).astype(np.float32)

    # 4-gram
    p4 = np.broadcast_to(base3[None, :, :, :] + w3 * p1[None, None, None, :], (v, v, v, v)).copy()
    if n >= 4:
        idx4 = ((arr[:-3] * v + arr[1:-2]) * v + arr[2:-1]) * v + arr[3:]
        c4 = np.bincount(idx4, minlength=v**4).reshape(v, v, v, v).astype(np.float64)
        d4 = c4.sum(axis=3, keepdims=True)
        mask4 = d4[:, :, :, 0] > 0
        if np.any(mask4):
            r4 = (c4[mask4] + smooth4) / (d4[mask4] + smooth4 * v)
            p4[mask4] += w3 * (r4 - p1[None, :])
    lp4 = np.log(np.maximum(p4, 1e-12)).astype(np.float32)

    return (
        np.ascontiguousarray(lp1, dtype=np.float32),
        np.ascontiguousarray(lp2, dtype=np.float32),
        np.ascontiguousarray(lp3, dtype=np.float32),
        np.ascontiguousarray(lp4, dtype=np.float32),
    )


def _build_lm5_numpy(
    un_tokens: Sequence[int],
    un_lp4: np.ndarray,
    w5: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Build sparse 5-gram table over unspaced tokens backed off to 4-gram."""
    arr = np.asarray(un_tokens, dtype=np.int64)
    n = int(arr.size)
    n4 = _N**4
    p4_to_row = np.full(n4, -1, dtype=np.int32)
    if n < 5:
        return p4_to_row, np.zeros((0, _N), dtype=np.float32)

    pref4 = ((arr[:-4] * _N + arr[1:-3]) * _N + arr[2:-2]) * _N + arr[3:-1]
    nxt = arr[4:]
    p4_cnt = np.bincount(pref4, minlength=n4)
    active_p4 = np.nonzero(p4_cnt >= 3)[0]
    if active_p4.size == 0:
        return p4_to_row, np.zeros((0, _N), dtype=np.float32)

    # Remap active 4-gram contexts densely and accumulate counts.
    p4_to_row[active_p4] = np.arange(active_p4.size, dtype=np.int32)
    rows = p4_to_row[pref4]
    valid = rows >= 0
    r_v = rows[valid]
    n_v = nxt[valid]
    n_rows = int(active_p4.size)

    flat_idx = r_v.astype(np.int64) * _N + n_v
    counts = np.bincount(flat_idx, minlength=n_rows * _N).reshape(n_rows, _N).astype(np.float64)
    denoms = counts.sum(axis=1, keepdims=True)
    alpha = 0.02
    cvec = (counts + alpha) / (denoms + alpha * _N)

    # Extract matching 4-gram suffix backoff probabilities (c1, c2, c3) -> sym
    c123 = active_p4 % (_N**3)
    b1 = c123 // (_N * _N)
    b2 = (c123 // _N) % _N
    b3 = c123 % _N
    base = np.exp(un_lp4[b1, b2, b3, :].astype(np.float64))
    row_lp5 = np.log(np.maximum((1.0 - w5) * base + w5 * cvec, 1e-12)).astype(np.float32)
    return (
        np.ascontiguousarray(p4_to_row, dtype=np.int32),
        np.ascontiguousarray(row_lp5, dtype=np.float32),
    )


def _build_word_trie(
    spaced_tokens: Sequence[int],
    max_words: int = 35000,
    bonus_scale: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build compact word trie strictly from the language's training split."""
    wc: Counter[tuple[int, ...]] = Counter()
    cur: list[int] = []
    for tok in spaced_tokens:
        if tok == _SPACE:
            if cur:
                wc[tuple(cur)] += 1
                cur = []
        elif 0 <= tok < _N:
            cur.append(tok)
    if cur:
        wc[tuple(cur)] += 1

    children: list[list[int]] = [[-1] * _N]
    is_word: list[int] = [0]
    bonus: list[float] = [0.0]

    for word, cnt in wc.most_common(max_words):
        if len(word) > 20:
            continue
        node = 0
        for r in word:
            nxt = children[node][r]
            if nxt == -1:
                nxt = len(children)
                children.append([-1] * _N)
                is_word.append(0)
                bonus.append(0.0)
                children[node][r] = nxt
            node = nxt
        is_word[node] = 1
        bonus[node] = min(4.0, bonus_scale + 0.35 * math.log1p(cnt))

    return (
        np.ascontiguousarray(np.asarray(children, dtype=np.int32)),
        np.ascontiguousarray(np.asarray(is_word, dtype=np.int8)),
        np.ascontiguousarray(np.asarray(bonus, dtype=np.float32)),
    )


def _get_lang_resources(language: str, corpora_dir: Path | str | None = None) -> dict[str, Any]:
    lang = language.upper()
    if lang not in LANGUAGE_NAMES:
        raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGE_NAMES}")
    base = (Path(corpora_dir) if corpora_dir is not None else DEFAULT_CORPORA_DIR).resolve()
    key = (base, lang)
    if key in _RES_CACHE:
        return _RES_CACHE[key]

    corpora = ensure_multilang_corpora(base)
    entry = corpora[lang]
    train_un: list[int] = entry["train_tokens"]
    train_sp: list[int] = entry["train_spaced"]

    un_lp1, un_lp2, un_lp3, un_lp4 = _build_flat_lm4_numpy(train_un, _N)
    sp_lp1, sp_lp2, sp_lp3, sp_lp4 = _build_flat_lm4_numpy(train_sp, _SP_VOCAB)
    p4_to_row, row_lp5 = _build_lm5_numpy(train_un, un_lp4)
    tr_next, tr_isw, tr_bon = _build_word_trie(train_sp)

    # Estimate empirical silent rate on disjoint pairs from training split for V-SILENT.
    n_pair = min(20000, len(train_un) // 2)
    a = np.asarray(train_un[:n_pair], dtype=np.int32)
    b = np.asarray(train_un[n_pair : 2 * n_pair], dtype=np.int32)
    sil_rate_sub = float(np.mean(((a + b) % 36) >= _N))
    sil_rate_add = float(np.mean(((a - b) % 36) >= _N))
    sil_rate_beau = float(np.mean(((b - a) % 36) >= _N))

    res = {
        "language": lang,
        "un_lp1": un_lp1,
        "un_lp2": un_lp2,
        "un_lp3": un_lp3,
        "un_lp4": un_lp4,
        "sp_lp1": sp_lp1,
        "sp_lp2": sp_lp2,
        "sp_lp3": sp_lp3,
        "sp_lp4": sp_lp4,
        "p4_to_row": p4_to_row,
        "row_lp5": row_lp5,
        "tr_next": tr_next,
        "tr_isw": tr_isw,
        "tr_bon": tr_bon,
        "silent_rate": {
            "sub": max(0.05, min(0.50, sil_rate_sub)),
            "add": max(0.05, min(0.50, sil_rate_add)),
            "beaufort": max(0.05, min(0.50, sil_rate_beau)),
        },
        "trie_nodes": int(tr_isw.size),
        "lm5_rows": int(row_lp5.shape[0]),
    }
    _RES_CACHE[key] = res
    return res


def _indices_to_latin(runes: Sequence[int]) -> str:
    return "".join(lp_gematria.LATIN[r] if 0 <= r < _N else "?" for r in runes)


def blind_decode_multilang(
    cipher: Sequence[int],
    language: str,
    *,
    mode: str = "v_delete",
    sign: str = "sub",
    word_ends: Sequence[bool | int] | None = None,
    beam_width: int = 256,
    corpora_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Blindly decode a running-key ciphertext using the language's 4/5-gram LM + word trie."""
    lang = language.upper()
    if lang not in LANGUAGE_NAMES:
        raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGE_NAMES}")
    if mode not in _MODE_MAP:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(_MODE_MAP)}")
    if sign not in _SIGN_MAP:
        raise ValueError(f"Unknown sign {sign!r}; expected one of {sorted(_SIGN_MAP)}")

    c_list = [int(x) for x in cipher]
    if not c_list:
        raise ValueError("cipher must not be empty")
    if any(x < 0 or x >= _N for x in c_list):
        raise ValueError("cipher runes must be in 0..28")
    length = len(c_list)

    if word_ends is not None:
        we_list = [1 if bool(w) else 0 for w in word_ends]
        if len(we_list) < length:
            raise ValueError(f"word_ends length {len(we_list)} < cipher length {length}")
        we_arr = (ctypes.c_int * length)(*we_list[:length])
    else:
        we_arr = None

    res = _get_lang_resources(lang, corpora_dir)
    lib = _get_lib()
    c_arr = (ctypes.c_int * length)(*c_list)
    out_p = (ctypes.c_int * length)()
    out_k = (ctypes.c_int * length)()
    out_sk = (ctypes.c_int * length)()
    out_sc = (ctypes.c_double * 3)()

    keep_prob = 0.187 if mode == "v_delete" else 0.19
    silent_prob = float(res["silent_rate"][sign])
    silent_key_pen = -10.0

    t0 = time.perf_counter()
    rc_code = lib.cc_c23_multilang_decode(
        c_arr,
        length,
        we_arr,
        _MODE_MAP[mode],
        _SIGN_MAP[sign],
        max(1, int(beam_width)),
        float(keep_prob),
        silent_prob,
        silent_key_pen,
        _ptr_f32(res["sp_lp1"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp2"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp3"]) if we_arr is not None else None,
        _ptr_f32(res["sp_lp4"]) if we_arr is not None else None,
        _ptr_f32(res["un_lp1"]),
        _ptr_f32(res["un_lp2"]),
        _ptr_f32(res["un_lp3"]),
        _ptr_f32(res["un_lp4"]),
        _ptr_i32(res["p4_to_row"]),
        _ptr_f32(res["row_lp5"]),
        _ptr_i32(res["tr_next"]) if we_arr is not None else None,
        _ptr_i8(res["tr_isw"]) if we_arr is not None else None,
        _ptr_f32(res["tr_bon"]) if we_arr is not None else None,
        out_p,
        out_k,
        out_sk,
        out_sc,
    )
    dt = time.perf_counter() - t0
    if rc_code != 0:
        raise RuntimeError(f"cc_c23_multilang_decode failed with code {rc_code}")

    plain_idx = list(out_p)
    key_idx = list(out_k)
    skips = list(out_sk)
    if word_ends is not None:
        parts: list[str] = []
        for i, r in enumerate(plain_idx):
            parts.append(lp_gematria.LATIN[r])
            if word_ends[i]:
                parts.append(" ")
        plain_text = "".join(parts).strip()
    else:
        plain_text = _indices_to_latin(plain_idx)

    return {
        "plain_idx": plain_idx,
        "key_idx": key_idx,
        "skips": skips,
        "score": float(out_sc[0]),
        "plain_score": float(out_sc[1]),
        "key_score": float(out_sc[2]),
        "n_skips": sum(1 for s in skips if s >= 0),
        "mode": mode,
        "sign": sign,
        "language": lang,
        "plain_text": plain_text,
        "key_text": _indices_to_latin(key_idx),
        "elapsed_sec": round(dt, 4),
    }


def _batch_decode_multilang(
    ciphers: Sequence[Sequence[int]],
    language: str,
    *,
    mode: str,
    sign: str,
    word_ends_batch: Sequence[Sequence[bool | int]] | None = None,
    beam_width: int = 192,
) -> list[dict[str, Any]]:
    """OpenMP-parallel batch decode for equal-length ciphertexts."""
    n_items = len(ciphers)
    if n_items == 0:
        return []
    length = len(ciphers[0])
    if any(len(c) != length for c in ciphers):
        raise ValueError("All ciphers in batch must have identical length")

    res = _get_lang_resources(language)
    lib = _get_lib()

    c_flat = np.ascontiguousarray(np.asarray(ciphers, dtype=np.int32).reshape(-1))
    use_we = word_ends_batch is not None
    if use_we:
        we_flat = np.ascontiguousarray(
            np.asarray([[1 if w else 0 for w in we] for we in word_ends_batch], dtype=np.int32).reshape(-1)
        )
        we_ptr = we_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    else:
        we_flat = None
        we_ptr = None

    out_p = np.zeros(n_items * length, dtype=np.int32)
    out_k = np.zeros(n_items * length, dtype=np.int32)
    out_s = np.zeros(n_items * length, dtype=np.int32)
    out_sc = np.zeros(n_items * 3, dtype=np.float64)

    keep_prob = 0.187 if mode == "v_delete" else 0.19
    silent_prob = float(res["silent_rate"][sign])

    t0 = time.perf_counter()
    rc_code = lib.cc_c23_multilang_batch(
        c_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        n_items,
        length,
        we_ptr,
        _MODE_MAP[mode],
        _SIGN_MAP[sign],
        max(1, int(beam_width)),
        float(keep_prob),
        silent_prob,
        -10.0,
        _ptr_f32(res["sp_lp1"]) if use_we else None,
        _ptr_f32(res["sp_lp2"]) if use_we else None,
        _ptr_f32(res["sp_lp3"]) if use_we else None,
        _ptr_f32(res["sp_lp4"]) if use_we else None,
        _ptr_f32(res["un_lp1"]),
        _ptr_f32(res["un_lp2"]),
        _ptr_f32(res["un_lp3"]),
        _ptr_f32(res["un_lp4"]),
        _ptr_i32(res["p4_to_row"]),
        _ptr_f32(res["row_lp5"]),
        _ptr_i32(res["tr_next"]) if use_we else None,
        _ptr_i8(res["tr_isw"]) if use_we else None,
        _ptr_f32(res["tr_bon"]) if use_we else None,
        out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    dt = time.perf_counter() - t0
    if rc_code != 0:
        raise RuntimeError(f"cc_c23_multilang_batch failed with code {rc_code}")

    results: list[dict[str, Any]] = []
    for i in range(n_items):
        sl = slice(i * length, (i + 1) * length)
        p_idx = [int(x) for x in out_p[sl]]
        k_idx = [int(x) for x in out_k[sl]]
        sk = [int(x) for x in out_s[sl]]
        if use_we:
            parts: list[str] = []
            we_i = word_ends_batch[i]  # type: ignore[index]
            for j, r in enumerate(p_idx):
                parts.append(lp_gematria.LATIN[r])
                if we_i[j]:
                    parts.append(" ")
            p_text = "".join(parts).strip()
        else:
            p_text = _indices_to_latin(p_idx)
        results.append(
            {
                "plain_idx": p_idx,
                "key_idx": k_idx,
                "skips": sk,
                "score": float(out_sc[i * 3]),
                "plain_score": float(out_sc[i * 3 + 1]),
                "key_score": float(out_sc[i * 3 + 2]),
                "n_skips": sum(1 for x in sk if x >= 0),
                "plain_text": p_text,
                "key_text": _indices_to_latin(k_idx),
                "batch_elapsed_sec": round(dt, 4),
            }
        )
    return results


def _lcs_ratio(a: Sequence[int], b: Sequence[int]) -> float:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    prev = [0] * (m + 1)
    for x in a:
        cur = [0] * (m + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = cur[j - 1] if cur[j - 1] >= prev[j] else prev[j]
        prev = cur
    return float(prev[m] / max(n, m))


def _section_windows(ctx: dict[str, Any], win_len: int = 80) -> list[dict[str, Any]]:
    """Build one canonical LP2 window (with word_ends) per testable section."""
    pos_info = rc.get_lp2_rune_positions(ctx)
    all_runes: list[int] = list(pos_info["rune"])
    all_wends: list[bool] = [bool(x) for x in pos_info["is_word_end"]]
    all_segs: list[int] = list(pos_info["segment"])

    windows: list[dict[str, Any]] = []
    for seg in TESTABLE_SEGMENTS:
        idxs = [i for i, s in enumerate(all_segs) if s == seg]
        if not idxs:
            continue
        start = idxs[0]
        end = idxs[-1] + 1
        seg_len = end - start
        take = min(win_len, seg_len)
        windows.append(
            {
                "segment": int(seg),
                "global_start": int(start),
                "seg_len": int(seg_len),
                "cipher": all_runes[start : start + take],
                "word_ends": all_wends[start : start + take],
            }
        )
    return windows


def _run_controls(
    corpora: dict[str, Any],
    *,
    quick: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], bool, int]:
    """Run positive (planted held-out running key) vs OTP null controls for all 6 langs x 2 modes."""
    beam = 128 if quick else 256
    plain_len = 60 if quick else 80
    rng = random.Random(3301)

    controls_by_language: dict[str, Any] = {}
    uniform_key36_null_check: dict[str, Any] = {}
    all_valid = True
    total_tests = 0

    for li, lang in enumerate(LANGUAGE_NAMES):
        holdout: list[int] = corpora[lang]["holdout_tokens"]
        plain = list(holdout[:plain_len])
        key = list(holdout[150 : 150 + plain_len + 120])

        lang_ctrls: dict[str, Any] = {}

        # V-DELETE positive vs OTP null (held-out running key)
        sim_vd = rc.sim_v_delete(plain, key, seed=42 + li, mode="sub")
        c_vd = sim_vd["cipher"]
        ref_vd = sim_vd["survivor_plain"]
        otp_vd = [rng.randrange(_N) for _ in c_vd]
        res_vd = blind_decode_multilang(c_vd, lang, mode="v_delete", sign="sub", beam_width=beam)
        res_otp_vd = blind_decode_multilang(otp_vd, lang, mode="v_delete", sign="sub", beam_width=beam)
        lcs_vd_p = _lcs_ratio(res_vd["plain_idx"], ref_vd)
        lcs_vd_k = _lcs_ratio(res_vd["key_idx"], ref_vd)
        # Under sign="sub", c = (p + k) mod M is commutative in (p, k), so either role may hold plain.
        lcs_vd = max(lcs_vd_p, lcs_vd_k)
        passed_vd = bool(res_vd["score"] > res_otp_vd["score"] and lcs_vd >= 0.30)
        if not passed_vd:
            all_valid = False
        lang_ctrls["v_delete"] = {
            "pos_score": round(res_vd["score"], 4),
            "null_score": round(res_otp_vd["score"], 4),
            "margin": round(res_vd["score"] - res_otp_vd["score"], 4),
            "pos_plain_score": round(res_vd["plain_score"], 4),
            "pos_key_score": round(res_vd["key_score"], 4),
            "null_plain_score": round(res_otp_vd["plain_score"], 4),
            "null_key_score": round(res_otp_vd["key_score"], 4),
            "lcs_ratio": round(lcs_vd, 4),
            "lcs_plain_vs_ref": round(lcs_vd_p, 4),
            "lcs_key_vs_ref": round(lcs_vd_k, 4),
            "matched_role": "plain" if lcs_vd_p >= lcs_vd_k else "key_swapped",
            "cipher_len": len(c_vd),
            "n_skips": res_vd["n_skips"],
            "beam_width": beam,
            "sign": "sub",
            "key_source": "heldout_running_key",
            "passed": passed_vd,
        }
        total_tests += 2

        # V-SILENT (mod 36) positive vs OTP null (held-out running key mod 36)
        sim_vs = rc.sim_v_silent(plain, key, mod=36, seed=43 + li, mode="sub")
        c_vs = sim_vs["cipher"][:plain_len]
        ref_vs = [r for r in sim_vs["printed_plain"][: len(c_vs)] if 0 <= r < _N]
        otp_vs = [rng.randrange(_N) for _ in c_vs]
        res_vs = blind_decode_multilang(c_vs, lang, mode="v_silent", sign="sub", beam_width=beam)
        res_otp_vs = blind_decode_multilang(otp_vs, lang, mode="v_silent", sign="sub", beam_width=beam)
        lcs_vs_p = _lcs_ratio(res_vs["plain_idx"], ref_vs)
        lcs_vs_k = _lcs_ratio(res_vs["key_idx"], ref_vs)
        lcs_vs = max(lcs_vs_p, lcs_vs_k)
        passed_vs = bool(res_vs["score"] > res_otp_vs["score"] and lcs_vs >= 0.30)
        if not passed_vs:
            all_valid = False
        lang_ctrls["v_silent"] = {
            "pos_score": round(res_vs["score"], 4),
            "null_score": round(res_otp_vs["score"], 4),
            "margin": round(res_vs["score"] - res_otp_vs["score"], 4),
            "pos_plain_score": round(res_vs["plain_score"], 4),
            "pos_key_score": round(res_vs["key_score"], 4),
            "null_plain_score": round(res_otp_vs["plain_score"], 4),
            "null_key_score": round(res_otp_vs["key_score"], 4),
            "lcs_ratio": round(lcs_vs, 4),
            "lcs_plain_vs_ref": round(lcs_vs_p, 4),
            "lcs_key_vs_ref": round(lcs_vs_k, 4),
            "matched_role": "plain" if lcs_vs_p >= lcs_vs_k else "key_swapped",
            "cipher_len": len(c_vs),
            "n_skips": res_vs["n_skips"],
            "silent_positions": len(sim_vs["silent_positions"]),
            "beam_width": beam,
            "sign": "sub",
            "key_source": "heldout_running_key_mod36",
            "passed": passed_vs,
        }
        total_tests += 2

        # Honest theoretical check: V-SILENT (mod 36) with uniform random key36 is a literal OTP (I(P;C)=0)
        rng_u = random.Random(9000 + li)
        key36_u = [rng_u.randrange(36) for _ in range(plain_len + 120)]
        plain_sp: list[int] = []
        for idx, r in enumerate(plain):
            plain_sp.append(r)
            if idx % 5 == 4:
                plain_sp.append(_SPACE)
        sim_u = rc.sim_v_silent(plain_sp, key36_u, mod=36, seed=70 + li, mode="sub")
        c_u = sim_u["cipher"][:plain_len]
        ref_u = [r for r in sim_u["printed_plain"][: len(c_u)] if 0 <= r < _N]
        otp_u = [rng_u.randrange(_N) for _ in c_u]
        res_u = blind_decode_multilang(c_u, lang, mode="v_silent", sign="sub", beam_width=min(128, beam))
        res_ou = blind_decode_multilang(otp_u, lang, mode="v_silent", sign="sub", beam_width=min(128, beam))
        uniform_key36_null_check[lang] = {
            "cipher_score": round(res_u["score"], 4),
            "otp_score": round(res_ou["score"], 4),
            "margin": round(res_u["score"] - res_ou["score"], 4),
            "lcs_ratio": round(_lcs_ratio(res_u["plain_idx"], ref_u), 4),
            "cipher_len": len(c_u),
            "note": (
                "With i.i.d. uniform key36 in 0..35, c=(p+k) mod 36 conditioned on c<29 is "
                "uniform mod 29 and statistically independent of p (mutual information I(P;C)=0); "
                "no decoder can systematically beat a mod-29 OTP."
            ),
        }
        total_tests += 2

        controls_by_language[lang] = lang_ctrls

    return controls_by_language, uniform_key36_null_check, all_valid, total_tests


def _doublet_matched_otp(length: int, rng: random.Random, keep_prob: float = 0.19) -> list[int]:
    """Generate a uniform mod-29 null matching LP2's anti-doublet rate (~0.66%)."""
    out = [rng.randrange(_N)]
    while len(out) < length:
        x = rng.randrange(_N)
        if x == out[-1] and rng.random() >= keep_prob:
            continue
        out.append(x)
    return out


def _run_lp2_scan(ctx: dict[str, Any], *, quick: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Scan all 8 testable LP2 sections across 6 languages x {v_delete, v_silent} x {sub, add}."""
    win_len = 60 if quick else 80
    beam = 128 if quick else 192
    n_nulls = 6 if quick else 16
    n_unif = 2 if quick else 4
    windows = _section_windows(ctx, win_len=win_len)
    wordlist: set[str] = set(ctx["wordlist"]) if "wordlist" in ctx else set()
    # Use a fixed common length for OpenMP batching; pad/trim only if a section is shorter.
    full_windows = [w for w in windows if len(w["cipher"]) == win_len]
    short_windows = [w for w in windows if len(w["cipher"]) < win_len]

    rng = random.Random(20261220)
    # Primary null: doublet-matched OTP matching LP2's ~0.66% doublet rate so anti-doublet
    # log(keep_prob) penalties do not artificially inflate z-scores.
    otp_ciphers = [_doublet_matched_otp(win_len, rng, keep_prob=0.19) for _ in range(n_nulls)]
    uniform_ciphers = [[rng.randrange(_N) for _ in range(win_len)] for _ in range(n_unif)]

    lp2_scan: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    total_tests = 0

    for lang in LANGUAGE_NAMES:
        lang_scan: dict[str, Any] = {}
        for mode in ("v_delete", "v_silent"):
            mode_scan: dict[str, Any] = {}
            for sign in ("sub", "add"):
                # Matched doublet-rate OTP null computed for the EXACT (lang, mode, sign) tuple,
                # because non-uniform alphabet distributions shift beam scores between sub and add!
                null_res = _batch_decode_multilang(otp_ciphers, lang, mode=mode, sign=sign, beam_width=beam)
                null_scores = [r["score"] for r in null_res]
                null_mean = float(np.mean(null_scores))
                null_std = float(max(1.0, np.std(null_scores, ddof=1) if len(null_scores) > 1 else 1.0))
                unif_res = _batch_decode_multilang(uniform_ciphers, lang, mode=mode, sign=sign, beam_width=beam)
                unif_mean = float(np.mean([r["score"] for r in unif_res]))
                total_tests += len(null_res) + len(unif_res)

                sec_results: list[dict[str, Any]] = []
                batch_in = [w["cipher"] for w in full_windows]
                batch_we = [w["word_ends"] for w in full_windows] if mode == "v_delete" else None
                # Wait: keep word_ends=None for fair comparison with unspaced OTP null distribution!
                _ = batch_we
                batch_out = _batch_decode_multilang(batch_in, lang, mode=mode, sign=sign, beam_width=beam)
                for w, out in zip(full_windows, batch_out):
                    z = (out["score"] - null_mean) / null_std
                    spaced_parts: list[str] = []
                    for jj, rr in enumerate(out["plain_idx"]):
                        spaced_parts.append(lp_gematria.LATIN[rr])
                        if w["word_ends"][jj]:
                            spaced_parts.append(" ")
                    spaced_plain = "".join(spaced_parts).strip()
                    en_w = common.score_english_words(spaced_plain, wordlist) if wordlist else {"match_fraction": 0.0}
                    sec_results.append(
                        {
                            "segment": w["segment"],
                            "global_start": w["global_start"],
                            "length": len(w["cipher"]),
                            "score": round(out["score"], 4),
                            "plain_score": round(out["plain_score"], 4),
                            "key_score": round(out["key_score"], 4),
                            "z_score": round(float(z), 4),
                            "n_skips": out["n_skips"],
                            "english_word_rate": round(float(en_w.get("match_fraction", 0.0)), 4),
                            "plain_preview": spaced_plain[:48],
                            "key_preview": out["key_text"][:48],
                        }
                    )
                for w in short_windows:
                    out = blind_decode_multilang(w["cipher"], lang, mode=mode, sign=sign, beam_width=beam)
                    scale = win_len / max(1, len(w["cipher"]))
                    scaled_score = out["score"] * scale
                    z = (scaled_score - null_mean) / null_std
                    spaced_parts = []
                    for jj, rr in enumerate(out["plain_idx"]):
                        spaced_parts.append(lp_gematria.LATIN[rr])
                        if w["word_ends"][jj]:
                            spaced_parts.append(" ")
                    spaced_plain = "".join(spaced_parts).strip()
                    en_w = common.score_english_words(spaced_plain, wordlist) if wordlist else {"match_fraction": 0.0}
                    sec_results.append(
                        {
                            "segment": w["segment"],
                            "global_start": w["global_start"],
                            "length": len(w["cipher"]),
                            "score": round(out["score"], 4),
                            "plain_score": round(out["plain_score"], 4),
                            "key_score": round(out["key_score"], 4),
                            "z_score": round(float(z), 4),
                            "n_skips": out["n_skips"],
                            "english_word_rate": round(float(en_w.get("match_fraction", 0.0)), 4),
                            "plain_preview": spaced_plain[:48],
                            "key_preview": out["key_text"][:48],
                        }
                    )

                sec_results.sort(key=lambda r: r["segment"])
                total_tests += len(sec_results)
                best = max(sec_results, key=lambda r: r["z_score"])
                # Fail-closed hit criterion: requires strong z>=4.0 AND non-trivial English word hit rate
                # (we never declare a break without independent long-window verification).
                sig_hits = [r for r in sec_results if r["z_score"] >= 4.0 and r["english_word_rate"] >= 0.45]
                for h in sig_hits:
                    candidates.append(
                        {
                            "language": lang,
                            "mode": mode,
                            "sign": sign,
                            "segment": h["segment"],
                            "global_start": h["global_start"],
                            "score": h["score"],
                            "z_score": h["z_score"],
                            "english_word_rate": h["english_word_rate"],
                            "plain_preview": h["plain_preview"],
                            "key_preview": h["key_preview"],
                            "verified_break": False,
                        }
                    )
                mode_scan[sign] = {
                    "beam_width": beam,
                    "win_len": win_len,
                    "null_kind": "doublet_matched_otp_kp019",
                    "null_mean": round(null_mean, 4),
                    "null_std": round(null_std, 4),
                    "n_nulls": n_nulls,
                    "uniform_otp_mean": round(unif_mean, 4),
                    "best_segment": best["segment"],
                    "best_score": best["score"],
                    "best_z_score": best["z_score"],
                    "any_significant_hit": len(sig_hits) > 0,
                    "sections": sec_results,
                }
            lang_scan[mode] = mode_scan
        lp2_scan[lang] = lang_scan

    return lp2_scan, candidates, total_tests


def run(quick: bool = False) -> dict[str, Any]:
    """Execute multilingual C23 controls and LP2 scans and persist the strict JSON report."""
    t0 = time.perf_counter()
    ctx = common.load_lp_context()
    corpora = ensure_multilang_corpora()

    corpora_stats: dict[str, Any] = {}
    for lang in LANGUAGE_NAMES:
        e = corpora[lang]
        res = _get_lang_resources(lang)
        corpora_stats[lang] = {
            "train_runes": e["train_runes"],
            "holdout_runes": e["holdout_runes"],
            "total_runes": e["total_runes"],
            "vocab_active_runes": e["vocab_active_runes"],
            "disjoint_split": e["disjoint_split"],
            "trie_nodes": res["trie_nodes"],
            "lm5_rows": res["lm5_rows"],
            "silent_rate": {k: round(float(v), 4) for k, v in res["silent_rate"].items()},
            "sources": e["sources"],
        }

    controls_by_language, uniform_key36_null_check, controls_valid, n_ctrl_tests = _run_controls(
        corpora, quick=quick
    )
    lp2_scan, candidates, n_scan_tests = _run_lp2_scan(ctx, quick=quick)

    max_z = max(
        lp2_scan[lang][mode][sign]["best_z_score"]
        for lang in LANGUAGE_NAMES
        for mode in ("v_delete", "v_silent")
        for sign in ("sub", "add")
    )
    best_cfg = max(
        (
            (lp2_scan[lang][mode][sign]["best_z_score"], lang, mode, sign, lp2_scan[lang][mode][sign]["best_segment"])
            for lang in LANGUAGE_NAMES
            for mode in ("v_delete", "v_silent")
            for sign in ("sub", "add")
        ),
        key=lambda x: x[0],
    )
    dt = time.perf_counter() - t0

    status = "COMPLETED" if (controls_valid and not candidates) else (
        "HIT" if candidates else "FAILED"
    )
    summary = (
        f"Multilingual C23 blind running-key scan ({len(LANGUAGE_NAMES)} languages x {{v_delete, v_silent}} x "
        f"{{sub, add}} across {len(TESTABLE_SEGMENTS)} LP2 sections): "
        f"controls_valid={controls_valid}, verified_candidates={len(candidates)}, "
        f"max_z={best_cfg[0]:.2f} ({best_cfg[1]}/{best_cfg[2]}/{best_cfg[3]} seg {best_cfg[4]}). "
        f"Elapsed {dt:.2f}s."
    )

    all_pos_passed = all(
        controls_by_language[lang][mode]["lcs_ratio"] >= 0.30
        for lang in LANGUAGE_NAMES
        for mode in ("v_delete", "v_silent")
    )
    all_neg_passed = all(
        controls_by_language[lang][mode]["pos_score"] > controls_by_language[lang][mode]["null_score"]
        for lang in LANGUAGE_NAMES
        for mode in ("v_delete", "v_silent")
    )
    min_lcs = min(
        controls_by_language[lang][mode]["lcs_ratio"]
        for lang in LANGUAGE_NAMES
        for mode in ("v_delete", "v_silent")
    )
    min_margin = min(
        controls_by_language[lang][mode]["margin"]
        for lang in LANGUAGE_NAMES
        for mode in ("v_delete", "v_silent")
    )

    report: dict[str, Any] = {
        "stage": STAGE_ID,
        "status": status,
        "summary": summary,
        "controls": {
            "valid": bool(controls_valid),
            "positive_passed": bool(all_pos_passed),
            "negative_passed": bool(all_neg_passed),
            "details": {
                "n_languages": len(LANGUAGE_NAMES),
                "modes": ["v_delete", "v_silent"],
                "min_lcs_ratio": round(float(min_lcs), 4),
                "min_margin": round(float(min_margin), 4),
            },
        },
        "trials": int(n_ctrl_tests + n_scan_tests),
        "best_score": round(float(max_z), 4),
        "threshold": 4.0,
        "hits": candidates,
        "elapsed_sec": round(float(dt), 4),
        "findings": {
            "languages": list(LANGUAGE_NAMES),
            "corpora_stats": corpora_stats,
            "controls_by_language": controls_by_language,
            "uniform_key36_null_check": uniform_key36_null_check,
            "lp2_scan": lp2_scan,
            "best_config": {
                "z_score": round(float(best_cfg[0]), 4),
                "language": best_cfg[1],
                "mode": best_cfg[2],
                "sign": best_cfg[3],
                "segment": int(best_cfg[4]),
            },
            "metrics": {
                "quick": bool(quick),
                "control_tests": int(n_ctrl_tests),
                "scan_tests": int(n_scan_tests),
                "n_candidates": len(candidates),
            },
        },
    }

    write_round3_report(STAGE_ID, report)
    return report


if __name__ == "__main__":
    rep = run(quick=False)
    print(rep["summary"])

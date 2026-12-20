"""Shared Round 2 infrastructure: artifacts, registers, 4-gram LM, filter simulators, and C++ build."""

from __future__ import annotations

import math
import random
import re
import subprocess
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import common
from .common import ALL_LP2_SEGMENTS, PROJECT_ROOT, UPSTREAM_DIR, load_lp_context

from tools.lpcore import corpus as lp_corpus  # noqa: E402
from tools.lpcore import gematria as lp_gematria  # noqa: E402

N_RUNES = lp_gematria.N  # 29
SPACE_TOKEN = 29
LM_VOCAB_SIZE = 30

# Scan 50 cuneiform numeral groups documented in upstream/reference/community/cuneiform.pdf
SCAN50_CUNEIFORM: dict[str, Any] = {
    "groups": ((10, 7, 10, 3), (50, 5, 1)),
    "top": (10, 7, 10, 3),
    "bottom": (50, 5, 1),
    "values": (10, 7, 10, 3, 50, 5, 1),
}

REGISTER_NAMES: tuple[str, ...] = (
    "EN_RUNEGLISH",
    "EN_MODERN",
    "EN_REVERSED",
    "OLD_ENGLISH",
    "LATIN",
    "GERMAN",
    "FRENCH",
    "ABJAD_CONSONANT",
)

_MODES = ("sub", "add", "beaufort")
_VOWEL_RUNES = frozenset({1, 3, 10, 12, 18, 22, 24, 25, 26, 27, 28})
_SINGLE_RUNE_MAP: dict[str, int] = {
    "F": 0, "U": 1, "V": 1, "O": 3, "R": 4, "C": 5, "K": 5, "Q": 5,
    "G": 6, "W": 7, "H": 8, "N": 9, "I": 10, "J": 11, "P": 13, "X": 14,
    "S": 15, "Z": 15, "T": 16, "B": 17, "E": 18, "M": 19, "L": 20,
    "D": 23, "A": 24, "Y": 26,
}
_DIGRAPH_RUNE_MAP: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("ING", (21,)),
    ("TH", (2,)),
    ("EO", (12,)),
    ("NG", (21,)),
    ("OE", (22,)),
    ("AE", (25,)),
    ("IA", (27,)),
    ("IO", (27,)),
    ("EA", (28,)),
    ("QU", (5, 7)),
)

# Published letter frequency tables (percentages) for non-English / modern registers
_EN_MODERN_PCT: dict[str, float] = {
    "E": 12.70, "T": 9.06, "A": 8.17, "O": 7.51, "I": 6.97, "N": 6.75, "S": 6.33,
    "H": 6.09, "R": 5.99, "D": 4.25, "L": 4.03, "C": 2.78, "U": 2.76, "M": 2.41,
    "W": 2.36, "F": 2.23, "G": 2.02, "Y": 1.97, "P": 1.93, "B": 1.49, "V": 0.98,
    "K": 0.77, "J": 0.15, "X": 0.15, "Q": 0.10, "Z": 0.07,
}
_LATIN_PCT: dict[str, float] = {
    "I": 11.4, "E": 11.4, "A": 8.9, "U": 8.5, "T": 8.0, "S": 7.6, "R": 6.7,
    "N": 6.3, "O": 5.4, "M": 5.4, "C": 4.1, "L": 3.2, "P": 3.0, "D": 2.9,
    "B": 1.5, "Q": 1.5, "G": 1.3, "F": 1.0, "H": 0.7, "X": 0.5, "V": 0.5,
}
_GERMAN_PCT: dict[str, float] = {
    "E": 16.40, "N": 9.78, "I": 7.55, "S": 7.27, "R": 7.00, "A": 6.51, "T": 6.15,
    "D": 5.08, "H": 4.76, "U": 4.35, "L": 3.44, "C": 2.73, "G": 3.01, "M": 2.53,
    "O": 2.51, "B": 1.89, "W": 1.89, "F": 1.66, "K": 1.42, "Z": 1.13, "P": 0.79,
    "V": 0.67, "J": 0.27, "Y": 0.04, "X": 0.03, "Q": 0.02,
}
_FRENCH_PCT: dict[str, float] = {
    "E": 14.72, "A": 7.64, "I": 7.53, "S": 7.95, "N": 7.10, "R": 6.69, "T": 7.24,
    "O": 5.80, "L": 5.46, "U": 6.31, "D": 3.67, "C": 3.26, "M": 2.97, "P": 2.52,
    "V": 1.83, "Q": 1.36, "F": 1.07, "B": 0.90, "G": 0.87, "H": 0.74, "J": 0.61,
    "X": 0.43, "Y": 0.31, "Z": 0.33, "K": 0.07, "W": 0.05,
}


def _strip_gutenberg_boilerplate(text: str) -> str:
    start_marker = "*** START OF"
    end_marker = "*** END OF"
    start_idx = text.find(start_marker)
    if start_idx != -1:
        nl = text.find("\n", start_idx)
        text = text[nl + 1 :] if nl != -1 else text[start_idx:]
    end_idx = text.find(end_marker)
    if end_idx != -1:
        text = text[:end_idx]
    return text


def text_to_runeglish_tokens(text: str, include_spaces: bool = False) -> list[int]:
    """Convert Latin/Old-English text to Runeglish indices (`0..28`, optional `29` for spaces)."""
    normalized = (
        text.upper()
        .replace("Þ", "TH")
        .replace("Ð", "TH")
        .replace("Æ", "AE")
        .replace("Œ", "OE")
    )
    out: list[int] = []
    i = 0
    n = len(normalized)
    in_word = False
    while i < n:
        ch = normalized[i]
        if "A" <= ch <= "Z":
            in_word = True
            matched = False
            for token, indices in _DIGRAPH_RUNE_MAP:
                if normalized.startswith(token, i):
                    out.extend(indices)
                    i += len(token)
                    matched = True
                    break
            if not matched:
                idx = _SINGLE_RUNE_MAP.get(ch)
                if idx is not None:
                    out.append(idx)
                i += 1
        else:
            if include_spaces and in_word:
                out.append(SPACE_TOKEN)
                in_word = False
            i += 1
    if include_spaces and out and out[-1] == SPACE_TOKEN:
        out.pop()
    return out


def _normalize_distribution(counts: Sequence[float], floor: float = 0.0) -> tuple[float, ...]:
    adjusted = [max(0.0, float(c)) + floor for c in counts]
    total = sum(adjusted)
    if total <= 0.0:
        return tuple(1.0 / N_RUNES for _ in range(N_RUNES))
    return tuple(v / total for v in adjusted)


def _pct_table_to_profile(pct_map: dict[str, float], digraph_boost: dict[int, float] | None = None) -> tuple[float, ...]:
    counts = [0.0] * N_RUNES
    for letter, pct in pct_map.items():
        if letter == "Q":
            counts[5] += pct * 0.5
            counts[7] += pct * 0.5
        elif letter in _SINGLE_RUNE_MAP:
            counts[_SINGLE_RUNE_MAP[letter]] += pct
    if digraph_boost:
        for r_idx, weight in digraph_boost.items():
            counts[r_idx] += weight
    return _normalize_distribution(counts, floor=0.05)


def _heldout_corpora_tokens(include_spaces: bool = False) -> list[int]:
    corpora_dir = UPSTREAM_DIR / "data" / "corpora"
    tokens: list[int] = []
    for fname in ("emerson_essays.txt", "self_reliance.txt", "liber_al_vel_legis.txt"):
        raw = (corpora_dir / fname).read_text(encoding="utf-8", errors="ignore")
        if fname == "emerson_essays.txt":
            raw = _strip_gutenberg_boilerplate(raw)
        if tokens and include_spaces and tokens[-1] != SPACE_TOKEN:
            tokens.append(SPACE_TOKEN)
        tokens.extend(text_to_runeglish_tokens(raw, include_spaces=include_spaces))
    return tokens


def _build_register_profiles() -> dict[str, tuple[float, ...]]:
    heldout = _heldout_corpora_tokens(include_spaces=False)
    en_counts = [0.0] * N_RUNES
    abjad_counts = [0.0] * N_RUNES
    for r in heldout:
        en_counts[r] += 1.0
        if r not in _VOWEL_RUNES:
            abjad_counts[r] += 1.0

    en_runeglish = _normalize_distribution(en_counts, floor=1.0)
    abjad = _normalize_distribution(abjad_counts, floor=0.5)

    deor_raw = (UPSTREAM_DIR / "data" / "corpora" / "deor_poem.txt").read_text(encoding="utf-8")
    deor_body = "\n".join(deor_raw.splitlines()[1:])
    oe_counts = [0.0] * N_RUNES
    for r in text_to_runeglish_tokens(deor_body, include_spaces=False):
        oe_counts[r] += 1.0
    old_english = _normalize_distribution(oe_counts, floor=0.5)

    return {
        "EN_RUNEGLISH": en_runeglish,
        "EN_MODERN": _pct_table_to_profile(_EN_MODERN_PCT),
        "EN_REVERSED": en_runeglish,
        "OLD_ENGLISH": old_english,
        "LATIN": _pct_table_to_profile(_LATIN_PCT, digraph_boost={25: 1.2, 22: 0.3}),
        "GERMAN": _pct_table_to_profile(_GERMAN_PCT, digraph_boost={25: 0.6, 22: 0.3}),
        "FRENCH": _pct_table_to_profile(_FRENCH_PCT),
        "ABJAD_CONSONANT": abjad,
    }


REGISTER_PROFILES: dict[str, tuple[float, ...]] = _build_register_profiles()


def score_register_llr(runes: Sequence[int], register_name: str) -> float:
    """Compute total unigram log-likelihood ratio (nats) vs uniform 1/29 for `register_name`."""
    if register_name not in REGISTER_PROFILES:
        raise ValueError(f"Unknown register {register_name!r}; expected one of {REGISTER_NAMES}")
    if not runes:
        return 0.0
    prof = REGISTER_PROFILES[register_name]
    log_uniform = math.log(1.0 / N_RUNES)
    return sum(math.log(prof[r % N_RUNES]) - log_uniform for r in runes if 0 <= r < N_RUNES)


def find_first_jpeg_eoi(data: bytes) -> int:
    """Locate the byte offset of the first true JPEG EOI (0xFFD9) by walking markers."""
    if len(data) < 2 or data[:2] != b"\xff\xd8":
        return data.find(b"\xff\xd9")
    pos = 2
    n = len(data)
    while pos + 1 < n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker == 0xD9:
            return pos - 2
        if marker == 0x00 or (0xD0 <= marker <= 0xD8):
            continue
        if marker == 0xDA:  # SOS: scan entropy-coded data with byte-stuffing awareness
            if pos + 2 > n:
                break
            seg_len = int.from_bytes(data[pos : pos + 2], "big")
            pos += max(2, seg_len)
            while pos + 1 < n:
                if data[pos] == 0xFF:
                    nxt = data[pos + 1]
                    if nxt == 0xD9:
                        return pos
                    if nxt == 0x00 or (0xD0 <= nxt <= 0xD7) or nxt == 0xFF:
                        pos += 2 if nxt != 0xFF else 1
                        continue
                    break
                pos += 1
            continue
        if pos + 2 > n:
            break
        seg_len = int.from_bytes(data[pos : pos + 2], "big")
        if seg_len < 2:
            break
        pos += seg_len
    return data.find(b"\xff\xd9")


def extract_05_magic_square(jpg_path: Path | str | None = None) -> dict[str, Any]:
    """Extract the reversed-hex 5x5 magic square (sum 1033) and reversed JPEG from 05.jpg."""
    path = Path(jpg_path) if jpg_path is not None else UPSTREAM_DIR / "pages" / "page_05" / "images" / "05.jpg"
    data = path.read_bytes()
    first_eoi = find_first_jpeg_eoi(data)
    if first_eoi < 0:
        raise ValueError(f"No JPEG EOI marker found in {path}")
    after_eoi = first_eoi + 2
    trailing_bytes = len(data) - after_eoi
    tail = data[after_eoi:]

    # 360-byte reversed ASCII hex block followed by exact reversed copy of [0:after_eoi]
    rev_jpeg_start = next(
        (i for i in range(len(tail)) if tail[i:].startswith(b"\xd9\xff") or i >= 360),
        360,
    )
    # Locate the exact boundary where the reversed ASCII hex ends and binary reversed JPEG begins
    hex_end = 0
    for idx, b in enumerate(tail):
        if b in b"0123456789abcdefABCDEF\r\n":
            hex_end = idx + 1
        else:
            break
    hex_slice = tail[:hex_end]
    rev_jpeg = tail[hex_end:]
    reversed_hex = hex_slice.decode("ascii")[::-1].strip()
    decoded_text = bytes.fromhex(reversed_hex).decode("ascii")

    rows: list[list[int]] = []
    for line in decoded_text.splitlines():
        nums = [int(tok) for tok in line.split()]
        if nums:
            rows.append(nums)

    magic_sum = sum(rows[0]) if rows else 0
    all_rows_equal_1033 = len(rows) == 5 and all(len(r) == 5 and sum(r) == 1033 for r in rows)
    all_cols_equal_1033 = len(rows) == 5 and all(
        sum(rows[r_i][c_i] for r_i in range(5)) == 1033 for c_i in range(5)
    )
    reversed_jpeg_exact_match = (
        len(rev_jpeg) == after_eoi and rev_jpeg[::-1] == data[:after_eoi]
    ) or (rev_jpeg_start == 360 and tail[360:][::-1] == data[:after_eoi])

    return {
        "path": str(path),
        "first_eoi_offset": first_eoi,
        "trailing_bytes": trailing_bytes,
        "hex_block_len": len(hex_slice),
        "rows": rows,
        "magic_sum": magic_sum,
        "all_rows_equal_1033": all_rows_equal_1033,
        "all_cols_equal_1033": all_cols_equal_1033,
        "reversed_jpeg_exact_match": reversed_jpeg_exact_match,
        "raw_text": decoded_text,
    }


def extract_local_pgp_messages() -> list[dict[str, Any]]:
    """Extract all PGP clearsigned message blocks from local upstream sources."""
    candidate_files = (
        UPSTREAM_DIR / "data" / "outguess" / "page_00.txt",
        UPSTREAM_DIR / "reference" / "sources" / "liber_primus_transcript.md",
        UPSTREAM_DIR / "reference" / "community" / "people_2014.md",
    )
    messages: list[dict[str, Any]] = []
    begin_marker = "-----BEGIN PGP SIGNED MESSAGE-----"
    sig_marker = "-----BEGIN PGP SIGNATURE-----"
    end_marker = "-----END PGP SIGNATURE-----"

    for fpath in candidate_files:
        if not fpath.is_file():
            continue
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        block_idx = 0
        while i < len(lines):
            if begin_marker not in lines[i]:
                i += 1
                continue
            prefix = lines[i].split(begin_marker, 1)[0]
            j = i + 1
            while j < len(lines) and end_marker not in lines[j]:
                j += 1
            if j >= len(lines):
                break
            block_lines = [
                ln[len(prefix) :] if prefix and ln.startswith(prefix) else ln
                for ln in lines[i : j + 1]
            ]
            raw_block = "\n".join(block_lines) + "\n"

            sig_idx = next(
                (k for k, ln in enumerate(block_lines) if ln.strip() == sig_marker),
                len(block_lines),
            )
            hash_header = ""
            blank_idx = 1
            for k in range(1, sig_idx):
                if block_lines[k].startswith("Hash:"):
                    hash_header = block_lines[k].split(":", 1)[1].strip()
                elif block_lines[k] == "":
                    blank_idx = k
                    break

            body_lines = [
                ln[2:] if ln.startswith("- ") else ln
                for ln in block_lines[blank_idx + 1 : sig_idx]
            ]
            body = "\n".join(body_lines)
            block_idx += 1
            messages.append(
                {
                    "id": f"{fpath.stem}_{block_idx}",
                    "source_file": str(fpath),
                    "line_start": i + 1,
                    "raw_block": raw_block,
                    "body": body,
                    "hash_header": hash_header,
                }
            )
            i = j + 1
    return messages


def build_extended_seed_corpus(ctx: dict[str, Any] | None = None) -> list[str]:
    """Build a deterministic, deduplicated corpus of >= 250 Cicada/LP1/PGP/artifact seeds."""
    if ctx is None:
        ctx = load_lp_context()

    seeds: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        cleaned = token.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            seeds.append(cleaned)

    # 1. Core Cicada / LP1 constants, titles, and artifact tokens
    core_tokens = (
        "3301", "1033", "761", "3299", "4516", "1206", "107103", "5051",
        "10 7 10 3", "50 5 1", "10", "7", "3", "50", "5", "1", "1729", "29", "36", "37",
        "DIVINITY", "FIRFUMFERENFE", "CIRCUMFERENCE", "INSTAR", "PILGRIM", "EMERGE",
        "CICADA", "CICADA3301", "LIBER PRIMUS", "LIBERPRIMUS", "GEMATRIA", "GEMATRIA PRIMUS",
        "A WARNING", "WELCOME", "WISDOM", "SOME WISDOM", "KNOW THIS", "A KOAN",
        "AN INSTRUCTION", "THE LOSS OF DIVINITY", "AN END", "PARABLE",
        "CONSUMPTION", "CONSUME", "BEHOLD", "SELF", "EGO", "DOUBT", "DEATH",
        "ENLIGHTENMENT", "EPIPHANY", "GOOD LUCK", "Good luck", "Good luck.",
        "THE PRIMES ARE SACRED", "THE TOTIENT FUNCTION IS SACRED",
        "EVERYTHING IS NUMBER", "THE SURFACE IS A LIE", "FIND THE DIVINITY WITHIN",
        "AN END WITHIN THE DEEP WEB", "OUTGUESS", "05.jpg", "10.jpg", "336351",
        "272", "138", "341", "131", "151", "366", "199", "130", "320", "18", "226", "245", "91",
    )
    for t in core_tokens:
        add(t)

    # 2. 05.jpg magic square rows
    sq = extract_05_magic_square()
    for row in sq["rows"]:
        add(" ".join(str(x) for x in row))
        add("".join(str(x) for x in row))
        for cell in row:
            add(str(cell))

    # 3. AN END hash and OutGuess hint files
    an_end_hex = ctx["an_end_hash"].hex()
    add(an_end_hex)
    add(an_end_hex.upper())
    page08 = UPSTREAM_DIR / "data" / "outguess" / "page_08.txt"
    if page08.is_file():
        for line in page08.read_text(encoding="utf-8", errors="ignore").splitlines():
            add(line)
            for tok in re.findall(r"[A-Za-z0-9]+", line):
                if len(tok) >= 2:
                    add(tok)

    # 4. PGP message lines and tokens
    for msg in extract_local_pgp_messages():
        for line in msg["body"].splitlines():
            s = line.strip()
            if 2 <= len(s) <= 120:
                add(s)
            for tok in re.findall(r"[A-Za-z0-9:/._-]{3,}", s):
                add(tok)

    # 5. Solved LP1 plaintext words & translation vocabulary
    for word_indices in ctx["plain_words"]:
        latin = lp_gematria.indices_to_latin(word_indices)
        if len(latin) >= 3:
            add(latin)
    translation = ctx.get("translation", {})
    for group_paras in translation.values():
        for para in group_paras:
            for clause in para:
                for tok in re.findall(r"[A-Za-z]+", clause.upper()):
                    if len(tok) >= 3:
                        add(tok)

    # 6. Scan 32 4x4 magic square cells and segment rune titles
    for val in (3299, 1073, 463, 198, 2249, 1185, 761, 868, 1298, 521, 1445, 764, 1206, 4516):
        add(str(val))

    return seeds


def get_lp2_rune_positions(ctx: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return exact 12,956-rune LP2 coordinates and 86 doublet indices (segments 7..15)."""
    if ctx is None:
        ctx = load_lp_context()
    corpus: lp_corpus.Corpus = ctx["corpus"]
    units = corpus.rune_units()
    all_words = corpus.rune_words()

    word_idx_all: list[int] = []
    pos_in_word_all: list[int] = []
    word_len_all: list[int] = []
    is_word_end_all: list[int] = []
    for w_i, w in enumerate(all_words):
        wlen = len(w.runes)
        for p_i in range(wlen):
            word_idx_all.append(w_i)
            pos_in_word_all.append(p_i)
            word_len_all.append(wlen)
            is_word_end_all.append(1 if p_i == wlen - 1 else 0)

    lp2_seg_set = set(ALL_LP2_SEGMENTS)
    out: dict[str, list[int]] = {
        "rune": [],
        "scan": [],
        "book_page": [],
        "segment": [],
        "paragraph": [],
        "clause": [],
        "line": [],
        "word_idx": [],
        "pos_in_word": [],
        "word_len": [],
        "is_word_end": [],
    }
    for i, seg in enumerate(units["segment"]):
        if seg not in lp2_seg_set:
            continue
        scan = units["page"][i]
        out["rune"].append(units["rune"][i])
        out["scan"].append(scan)
        out["book_page"].append(scan - lp_corpus.FIRST_LP2_SCAN)
        out["segment"].append(seg)
        out["paragraph"].append(units["paragraph"][i])
        out["clause"].append(units["clause"][i])
        out["line"].append(units["line"][i])
        out["word_idx"].append(word_idx_all[i])
        out["pos_in_word"].append(pos_in_word_all[i])
        out["word_len"].append(word_len_all[i])
        out["is_word_end"].append(is_word_end_all[i])

    runes = out["rune"]
    out["doublet_positions"] = [i for i in range(len(runes) - 1) if runes[i] == runes[i + 1]]
    return out


def _build_ngram_tables(tokens: Sequence[int], order: int, vocab_size: int) -> dict[str, Any]:
    counts: dict[int, Counter[tuple[int, ...]]] = {k: Counter() for k in range(1, order + 1)}
    prefix_totals: dict[int, Counter[tuple[int, ...]]] = {k: Counter() for k in range(2, order + 1)}

    n = len(tokens)
    for idx in range(n):
        counts[1][(tokens[idx],)] += 1
        for k in range(2, order + 1):
            if idx + 1 >= k:
                gram = tuple(tokens[idx - k + 1 : idx + 1])
                counts[k][gram] += 1
                prefix_totals[k][gram[:-1]] += 1

    total_tokens = max(1, n)
    unigram_probs = [
        (counts[1].get((sym,), 0) + 0.5) / (total_tokens + 0.5 * vocab_size)
        for sym in range(vocab_size)
    ]
    unigram_log_probs = [math.log(p) for p in unigram_probs]

    return {
        "vocab_size": vocab_size,
        "total_tokens": total_tokens,
        "counts": counts,
        "prefix_totals": prefix_totals,
        "unigram_probs": unigram_probs,
        "unigram_log_probs": unigram_log_probs,
    }


@lru_cache(maxsize=4)
def build_rune_lm(order: int = 4) -> dict[str, Any]:
    """Build an interpolated 1..order Runeglish LM strictly from held-out corpora."""
    if not 1 <= order <= 4:
        raise ValueError("LM order must be in 1..4")
    spaced_tokens = _heldout_corpora_tokens(include_spaces=True)
    unspaced_tokens = [t for t in spaced_tokens if t != SPACE_TOKEN]

    spaced = _build_ngram_tables(spaced_tokens, order=order, vocab_size=LM_VOCAB_SIZE)
    unspaced = _build_ngram_tables(unspaced_tokens, order=order, vocab_size=N_RUNES)

    base_weights = (0.05, 0.15, 0.30, 0.50)[:order]
    w_sum = sum(base_weights)
    weights = tuple(w / w_sum for w in base_weights)

    return {
        "order": order,
        "vocab_size": LM_VOCAB_SIZE,
        "space_token": SPACE_TOKEN,
        "weights": weights,
        "spaced": spaced,
        "unspaced": unspaced,
        "unigram_log_probs": spaced["unigram_log_probs"],
    }


def _score_token_prob(table: dict[str, Any], ctx: tuple[int, ...], sym: int, order: int, weights: tuple[float, ...]) -> float:
    vocab = table["vocab_size"]
    counts = table["counts"]
    prefix_totals = table["prefix_totals"]
    p1 = table["unigram_probs"][sym]
    prob = weights[0] * p1
    smooth = (0.0, 0.10, 0.05, 0.02)
    for k in range(2, order + 1):
        w = weights[k - 1]
        if len(ctx) >= k - 1:
            pref = ctx[-(k - 1) :]
            denom = prefix_totals[k].get(pref, 0)
            if denom > 0:
                num = counts[k].get(pref + (sym,), 0)
                alpha = smooth[k - 1]
                pk = (num + alpha) / (denom + alpha * vocab)
                prob += w * pk
                continue
        prob += w * p1
    return prob


def score_lm_sequence(lm: dict[str, Any], runes: Sequence[int]) -> float:
    """Return mean per-token log-probability (nats) under `lm` (handles spaced 0..29 and unspaced 0..28)."""
    if not runes:
        return 0.0
    order = int(lm["order"])
    weights = tuple(lm["weights"])
    has_spaces = any(r == SPACE_TOKEN for r in runes)
    table = lm["spaced"] if has_spaces else lm["unspaced"]
    vocab = table["vocab_size"]

    total_lp = 0.0
    count = 0
    history: list[int] = []
    for r in runes:
        if not (0 <= r < vocab):
            continue
        ctx = tuple(history[-(order - 1) :]) if order > 1 else ()
        total_lp += math.log(_score_token_prob(table, ctx, r, order, weights))
        history.append(r)
        count += 1
    return total_lp / max(1, count)


def _encrypt_step(p: int, k: int, mode: str, mod: int = N_RUNES) -> int:
    if mode == "sub":
        return (p + k) % mod
    if mode == "add":
        return (p - k) % mod
    if mode == "beaufort":
        return (k - p) % mod
    raise ValueError(f"Unknown mode {mode!r}; expected one of {_MODES}")


def sim_keyskip(
    plain: Sequence[int],
    key: Sequence[int],
    keep_prob: float = 0.193,
    seed: int = 3301,
    mode: str = "sub",
) -> dict[str, Any]:
    """Simulate key-skip anti-doublet encryption (re-key by advancing key index on doublets)."""
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    cipher: list[int] = []
    key_positions: list[int] = []
    skips = 0
    j = 0
    klen = len(key)
    for p in plain:
        k_idx = j % klen
        c = _encrypt_step(p, key[k_idx], mode, N_RUNES)
        used_idx = j
        j += 1
        if cipher and c == cipher[-1] and rng.random() >= keep_prob:
            used_idx = j
            c = _encrypt_step(p, key[j % klen], mode, N_RUNES)
            j += 1
            skips += 1
        cipher.append(c)
        key_positions.append(used_idx)
    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    key_to_cipher_pos = {k_pos: c_pos for c_pos, k_pos in enumerate(key_positions)}
    return {
        "cipher": cipher,
        "key_positions": key_positions,
        "key_to_cipher_pos": key_to_cipher_pos,
        "skips": skips,
        "doublets": doublets,
        "mode": mode,
    }


def sim_v_delete(
    plain: Sequence[int],
    key: Sequence[int],
    delete_prob: float = 0.187,
    seed: int = 3301,
    mode: str = "sub",
) -> dict[str, Any]:
    """Simulate V-DELETE encryption: keep key synced to `plain` and drop ~81.3% of doublets.

    Note: `delete_prob` (default 0.187) follows the LP2 ~18.7% doublet-leak parameterization
    (matching `keep_prob=0.193` and `jump_prob=0.20`), so a would-be doublet is kept with
    probability `delete_prob` and deleted from the emitted ciphertext with probability `1 - delete_prob`.
    """
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    cipher: list[int] = []
    deleted_positions: list[int] = []
    kept_plain_indices: list[int] = []
    klen = len(key)
    for i, p in enumerate(plain):
        c = _encrypt_step(p, key[i % klen], mode, N_RUNES)
        if cipher and c == cipher[-1] and rng.random() >= delete_prob:
            deleted_positions.append(i)
            continue
        cipher.append(c)
        kept_plain_indices.append(i)
    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    survivor_plain = [plain[i] for i in kept_plain_indices]
    return {
        "cipher": cipher,
        "deleted_positions": deleted_positions,
        "kept_plain_indices": kept_plain_indices,
        "survivor_plain": survivor_plain,
        "key_positions": list(kept_plain_indices),
        "doublets": doublets,
        "mode": mode,
    }


def sim_v_silent(
    plain_with_spaces: Sequence[int],
    key36: Sequence[int],
    mod: int = 36,
    seed: int = 3301,
    mode: str = "sub",
) -> dict[str, Any]:
    """Simulate V-SILENT encryption over `mod` symbols (29..mod-1 silent, 0..28 printed)."""
    if not key36:
        raise ValueError("key36 must not be empty")
    if mod < N_RUNES:
        raise ValueError(f"mod must be >= {N_RUNES}, got {mod}")
    rng = random.Random(seed)
    cipher: list[int] = []
    silent_positions: list[int] = []
    kept_plain_indices: list[int] = []
    key_positions: list[int] = []
    klen = len(key36)
    j = 0
    for i, p in enumerate(plain_with_spaces):
        used_idx = j
        c = _encrypt_step(p, key36[j % klen], mode, mod)
        j += 1
        if c < N_RUNES and cipher and c == cipher[-1] and rng.random() >= 0.19:
            used_idx = j
            c = _encrypt_step(p, key36[j % klen], mode, mod)
            j += 1
        if c >= N_RUNES:
            silent_positions.append(i)
            continue
        cipher.append(c)
        kept_plain_indices.append(i)
        key_positions.append(used_idx)
    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    printed_plain = [plain_with_spaces[i] for i in kept_plain_indices]
    return {
        "cipher": cipher,
        "silent_positions": silent_positions,
        "kept_plain_indices": kept_plain_indices,
        "printed_plain": printed_plain,
        "key_positions": key_positions,
        "doublets": doublets,
        "mod": mod,
        "mode": mode,
    }


def sim_v_twolayer(
    plain: Sequence[int],
    key: Sequence[int],
    jump_prob: float = 0.20,
    seed: int = 3301,
    mode: str = "sub",
) -> dict[str, Any]:
    """Simulate V-TWOLAYER encryption: key advances by 1, jumping on would-be doublets."""
    if not key:
        raise ValueError("key must not be empty")
    rng = random.Random(seed)
    cipher: list[int] = []
    key_positions: list[int] = []
    jumps = 0
    j = 0
    klen = len(key)
    for p in plain:
        used_idx = j
        c = _encrypt_step(p, key[j % klen], mode, N_RUNES)
        j += 1
        if cipher and c == cipher[-1] and rng.random() >= jump_prob:
            step = rng.randint(1, 2)
            j += step
            used_idx = j
            c = _encrypt_step(p, key[j % klen], mode, N_RUNES)
            j += 1
            jumps += 1
        cipher.append(c)
        key_positions.append(used_idx)
    doublets = sum(1 for i in range(len(cipher) - 1) if cipher[i] == cipher[i + 1])
    return {
        "cipher": cipher,
        "key_positions": key_positions,
        "jumps": jumps,
        "doublets": doublets,
        "mode": mode,
    }


def compile_shared_lib(
    cpp_path: Path | str,
    so_path: Path | str,
    extra_flags: Sequence[str] = (),
) -> Path:
    """Compile a C++ engine into a shared library (`-O3 -fopenmp -shared -fPIC`) if needed."""
    src = Path(cpp_path)
    out = Path(so_path)
    if not src.is_file():
        raise FileNotFoundError(f"C++ source not found: {src}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-fopenmp",
        "-shared",
        "-fPIC",
        *extra_flags,
        str(src),
        "-o",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"g++ failed ({proc.returncode}) compiling {src}:\n{proc.stderr.strip()}"
        )
    return out


__all__ = [
    "PROJECT_ROOT",
    "UPSTREAM_DIR",
    "N_RUNES",
    "SPACE_TOKEN",
    "LM_VOCAB_SIZE",
    "SCAN50_CUNEIFORM",
    "REGISTER_NAMES",
    "REGISTER_PROFILES",
    "text_to_runeglish_tokens",
    "find_first_jpeg_eoi",
    "extract_05_magic_square",
    "extract_local_pgp_messages",
    "build_extended_seed_corpus",
    "get_lp2_rune_positions",
    "build_rune_lm",
    "score_lm_sequence",
    "score_register_llr",
    "sim_keyskip",
    "sim_v_delete",
    "sim_v_silent",
    "sim_v_twolayer",
    "compile_shared_lib",
]

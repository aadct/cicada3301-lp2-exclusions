#!/usr/bin/env python3
"""Reusable 2D printed-page & delimiter-preserving LP2 raw loader (page_17..72/runes.txt)."""
import pathlib
from typing import Dict, List, Tuple

RUNES = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
RMAP = {c: i for i, c in enumerate(RUNES)}
ALPH = 29
PAGES_DIR = pathlib.Path(__file__).resolve().parents[2] / "upstream" / "pages"


def load_lp2_layout(pages_dir=PAGES_DIR) -> Dict:
    """Parse scan pages 17..72 (book_page 0..55) preserving 2D (row, col) and exact delimiters.

    Matches canonical Wulfic / lp2_raw_loader 2,896 words / 12,956 runes while recording:
      - runes: list of dicts (r, bp, block_id, row_page, row_block, row_global, col_rune, col_char,
        sep_prev, w_idx, w_pos)
      - words: canonical 2,896 word dicts with start/end coords, sep_prev (inter-word delimiter),
        intra_wraps, line_pos ('first'|'mid'|'last'|'only'|'wrap'), clause_pos, line_end_type,
        pos_since_dot, pos_since_line, pos_since_block
      - lines: 594 rune-bearing printed lines with block_id, bp, row_page, row_block, row_global,
        n_runes, n_chars, end_type ('R/'|'-/'|'./'), word_idxs, rune_idxs
      - counts: file/line/delimiter totals for raw_repro verification.
    """
    p = pathlib.Path(pages_dir)
    n_nonempty = n_slash = n_dot = n_hyph_slash = n_nonrune = 0
    raw_stream: List[Tuple] = []
    lines: List[Dict] = []
    block_id = -1
    row_global = 0
    for sp in range(17, 73):
        bp = sp - 17
        txt = (p / f"page_{sp:02d}" / "runes.txt").read_text(encoding="utf-8")
        n_slash += txt.count("/")
        n_dot += txt.count(".")
        n_hyph_slash += txt.count("-/")
        in_blk = False
        row_page = 0
        row_block = 0
        for ln in txt.splitlines():
            if not ln.strip():
                continue
            n_nonempty += 1
            has_r = any(c in RMAP for c in ln)
            if not has_r:
                n_nonrune += 1
                in_blk = False
                for c in ln:
                    raw_stream.append(("D", c, bp, block_id, row_page, row_block, row_global, 0, 0))
                raw_stream.append(("D", "\n", bp, block_id, row_page, row_block, row_global, 0, 0))
                continue
            if not in_blk:
                block_id += 1
                row_block = 0
                in_blk = True
            end_type = "-/" if ln.endswith("-/") else ("./" if ln.endswith("./") else "R/")
            col_r = col_c = 0
            line_idx = len(lines)
            for c in ln:
                if c in RMAP:
                    raw_stream.append(("R", RMAP[c], bp, block_id, row_page, row_block, row_global, col_r, col_c, line_idx, end_type))
                    col_r += 1
                    col_c += 1
                else:
                    raw_stream.append(("D", c, bp, block_id, row_page, row_block, row_global, col_r, col_c))
                    col_c += 1
            raw_stream.append(("D", "\n", bp, block_id, row_page, row_block, row_global, col_r, col_c))
            lines.append({
                "line_idx": line_idx, "bp": bp, "block_id": block_id,
                "row_page": row_page, "row_block": row_block, "row_global": row_global,
                "n_runes": col_r, "n_chars": col_c, "end_type": end_type,
                "rune_idxs": [], "word_idxs": [],
            })
            row_page += 1
            row_block += 1
            row_global += 1
        raw_stream.append(("D", "P", bp, block_id, row_page, row_block, row_global, 0, 0))

    runes: List[Dict] = []
    words: List[Dict] = []
    cur_r: List[Dict] = []
    cur_sep = ""
    sep_acc = ""
    dsec = 0
    for tok in raw_stream:
        if tok[0] == "R":
            _, val, bp, blk, rp, rb, rg, cr, cc, li, et = tok
            r_obj = {
                "r_idx": len(runes), "r": val, "bp": bp, "block_id": blk,
                "row_page": rp, "row_block": rb, "row_global": rg,
                "col_rune": cr, "col_char": cc, "line_idx": li, "line_end_type": et,
                "sep_prev": sep_acc, "w_idx": len(words), "w_pos": len(cur_r),
            }
            if not cur_r:
                cur_sep = sep_acc
                r_obj["is_word_start"] = True
            else:
                r_obj["is_word_start"] = False
            runes.append(r_obj)
            lines[li]["rune_idxs"].append(r_obj["r_idx"])
            cur_r.append(r_obj)
            sep_acc = ""
        else:
            ch = tok[1]
            if ch in "\n\r":
                continue
            if ch == "/":
                sep_acc += "/"
                continue
            if ch == "P":
                sep_acc += "P"
                continue
            if cur_r:
                rs = [x["r"] for x in cur_r]
                bps = [x["bp"] for x in cur_r]
                s = sum(rs)
                w_idx = len(words)
                intra_seps = [x["sep_prev"] for x in cur_r[1:]]
                w_obj = {
                    "idx": w_idx, "runes": rs, "len": len(rs),
                    "r0_idx": cur_r[0]["r_idx"], "r_last_idx": cur_r[-1]["r_idx"],
                    "bp_start": bps[0], "bp_end": bps[-1], "bp_pure": len(set(bps)) == 1,
                    "block_start": cur_r[0]["block_id"], "block_end": cur_r[-1]["block_id"],
                    "line_start": cur_r[0]["line_idx"], "line_end": cur_r[-1]["line_idx"],
                    "row_page": cur_r[0]["row_page"], "row_global": cur_r[0]["row_global"],
                    "col_rune": cur_r[0]["col_rune"], "col_char": cur_r[0]["col_char"],
                    "sep_prev": cur_sep, "sep_next": "",
                    "intra_seps": intra_seps,
                    "wraps_slash": any("/" in z for z in intra_seps),
                    "wraps_page": any("P" in z for z in intra_seps),
                    "dol_sec": dsec, "seg8": dsec if dsec <= 2 else (2 if dsec == 3 else dsec - 1),
                    "sum0": s, "par0": s & 1, "s4": s & 3,
                }
                words.append(w_obj)
                lines[w_obj["line_start"]]["word_idxs"].append(w_idx)
                cur_r = []
            if ch == "$":
                dsec += 1
            sep_acc += ch
    if cur_r:
        rs = [x["r"] for x in cur_r]
        bps = [x["bp"] for x in cur_r]
        s = sum(rs)
        w_idx = len(words)
        intra_seps = [x["sep_prev"] for x in cur_r[1:]]
        w_obj = {
            "idx": w_idx, "runes": rs, "len": len(rs),
            "r0_idx": cur_r[0]["r_idx"], "r_last_idx": cur_r[-1]["r_idx"],
            "bp_start": bps[0], "bp_end": bps[-1], "bp_pure": len(set(bps)) == 1,
            "block_start": cur_r[0]["block_id"], "block_end": cur_r[-1]["block_id"],
            "line_start": cur_r[0]["line_idx"], "line_end": cur_r[-1]["line_idx"],
            "row_page": cur_r[0]["row_page"], "row_global": cur_r[0]["row_global"],
            "col_rune": cur_r[0]["col_rune"], "col_char": cur_r[0]["col_char"],
            "sep_prev": cur_sep, "sep_next": sep_acc,
            "intra_seps": intra_seps,
            "wraps_slash": any("/" in z for z in intra_seps),
            "wraps_page": any("P" in z for z in intra_seps),
            "dol_sec": dsec, "seg8": dsec if dsec <= 2 else (2 if dsec == 3 else dsec - 1),
            "sum0": s, "par0": s & 1, "s4": s & 3,
        }
        words.append(w_obj)
        lines[w_obj["line_start"]]["word_idxs"].append(w_idx)

    for i in range(len(words) - 1):
        words[i]["sep_next"] = words[i + 1]["sep_prev"]
    # Annotate cumulative positions since dot / line / block
    p_dot = p_line = p_blk = 0
    for i, w in enumerate(words):
        sp = w["sep_prev"]
        sn = w["sep_next"]
        if i == 0 or "." in sp:
            p_dot = 0
        if i == 0 or w["line_start"] != words[i - 1]["line_start"]:
            p_line = 0
        if i == 0 or w["block_start"] != words[i - 1]["block_start"]:
            p_blk = 0
        w["wpos_dot"] = p_dot
        w["wpos_line"] = p_line
        w["wpos_blk"] = p_blk
        w["after_dot"] = (i > 0 and "." in sp)
        w["before_dot"] = ("." in sn)
        w["after_slash"] = (i > 0 and "/" in sp)
        w["before_slash"] = ("/" in sn)
        w["after_hyph_slash"] = (i > 0 and "-/" in sp)
        w["before_hyph_slash"] = ("-/" in sn)
        w["after_lead_dash"] = (i > 0 and ("/-" in sp or "/P-" in sp))
        w["after_sec"] = (i > 0 and ("&" in sp or "$" in sp))
        w["before_sec"] = ("&" in sn or "$" in sn)
        w["starts_line"] = (p_line == 0)
        w["ends_line"] = (i == len(words) - 1 or words[i + 1]["line_start"] != w["line_start"])
        p_dot += 1
        p_line += 1
        p_blk += 1

    # Prefix sums of delimiter flags between words (for O(1) pair classification)
    n_w = len(words)
    pref = {k: [0] * (n_w + 1) for k in ("slash", "hyph_slash", "lead_dash", "dot", "sec", "page", "intra_slash")}
    for i, w in enumerate(words):
        sp = w["sep_prev"] if i > 0 else ""
        pref["slash"][i + 1] = pref["slash"][i] + int("/" in sp)
        pref["hyph_slash"][i + 1] = pref["hyph_slash"][i] + int("-/" in sp)
        pref["lead_dash"][i + 1] = pref["lead_dash"][i] + int("/-" in sp or "/P-" in sp)
        pref["dot"][i + 1] = pref["dot"][i] + int("." in sp)
        pref["sec"][i + 1] = pref["sec"][i] + int("&" in sp or "$" in sp)
        pref["page"][i + 1] = pref["page"][i] + int("P" in sp)
        pref["intra_slash"][i + 1] = pref["intra_slash"][i] + int(w["wraps_slash"])

    counts = {
        "n_pages": 56, "n_nonempty_lines": n_nonempty, "n_rune_lines": len(lines),
        "n_nonrune_lines": n_nonrune, "n_blocks": block_id + 1,
        "n_slash": n_slash, "n_dot": n_dot, "n_hyph_slash": n_hyph_slash,
        "n_words": len(words), "n_runes": len(runes),
        "d_in": sum(1 for w in words for k in range(w["len"] - 1) if w["runes"][k] == w["runes"][k + 1]),
        "d_cross": sum(1 for i in range(n_w - 1) if words[i]["runes"][-1] == words[i + 1]["runes"][0]),
    }
    counts["d_all"] = counts["d_in"] + counts["d_cross"]
    assert len(words) == 2896 and len(runes) == 12956, counts
    assert (counts["n_nonempty_lines"], counts["n_slash"], counts["n_dot"], counts["n_hyph_slash"]) == (655, 630, 168, 110), counts
    assert (counts["d_in"], counts["d_cross"], counts["d_all"]) == (63, 23, 86), counts
    return {"runes": runes, "words": words, "lines": lines, "pref": pref, "counts": counts}


def pair_crosses(pref: Dict, key: str, i: int, j: int, include_intra: bool = False) -> bool:
    """Return True if delimiter `key` occurs strictly between start of word i and start of word j."""
    if include_intra and key == "slash":
        return (pref["slash"][j + 1] - pref["slash"][i + 1]) > 0 or (pref["intra_slash"][j] - pref["intra_slash"][i]) > 0
    return (pref[key][j + 1] - pref[key][i + 1]) > 0


if __name__ == "__main__":
    data = load_lp2_layout()
    c = data["counts"]
    ws = data["words"]
    assert sum(1 for w in ws if w["par0"] == 0) == 1446
    assert sum(1 for w in ws if w["wraps_slash"]) > 300
    print(f"OK lp2_layout_loader: {c['n_words']}w/{c['n_runes']}r lines={c['n_rune_lines']}+{c['n_nonrune_lines']}={c['n_nonempty_lines']} /={c['n_slash']} .={c['n_dot']} -/={c['n_hyph_slash']} blks={c['n_blocks']} dbl={c['d_in']}+{c['d_cross']}={c['d_all']}")

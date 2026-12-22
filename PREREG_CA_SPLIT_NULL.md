# PREREG — Stage CA Split-Aware Null Suite (2026-12-22)

**Status:** Pre-registered BEFORE writing or running `lp2_attack/stage_ca_split_null.py` and generating `results/stage_ca_split_null.json`.

**Context & transparency (Rule 2):**
- The original Round 1–3 commits (`67a9cf4`, `e1ad57d`) did NOT have a separate public pre-run threshold commit; all numbers in `results/stage_ca_word_parity.json`, `results/stage_cc_c23_multilang.json`, and `results/stage_cf_ext_pads.json` carry a **post-hoc** flag relative to public git history.
- Moreover, the Hemiize word-parity split (`sum(word_runes_0idx) % 2`, `even` vs `odd`) and the cutoffs (`lag = 5`, `rd <= 24`, `dw <= 5`, equal-length same-segment words, `1st-rune` equality) were chosen **after the fact** on the same 12,956 LP2 runes.
- This file pre-registers a **new, split-aware null suite** designed specifically to measure how often the observed effects arise under nulls constructed **on that parity split** (and under max-over-family selection across lags, moduli, residues, parities, and cutoffs).

## Data & Definitions (pinned)
- Corpus: `Wulfic/Cicada3301-Liber_Primus@521cb08a` via `get_lp2_words(load_lp_context())` — asserted `2,896` words, `12,956` runes, 0-indexed Gematria alphabet (`F=0..EA=28`, `ALPH=29`).
- Parity split: `parity(w) = sum(w.runes) % 2` (`0 = even`, `1 = odd`).
- Segments: `segment = 7..15` (LP2 unsolved pages; all `< 50`, so segment index equals book page number).
- Observed targets (recomputed directly, not hardcoded):
  1. `T1_lag5_diff`: within-word `lag=5` rune equality rate `p(even) - p(odd)` and two-proportion `z` (`z_lag5`).
  2. `T2_fr_rd24`: within-segment equal-length `odd`-parity word pairs at rune-distance `1 <= rd <= 24` with equal 1st rune (`matches`, `total`, `rate`).
  3. `T3_fr_dw5`: within-segment equal-length `odd`-parity word pairs at word-distance `1 <= dw <= 5` with equal 1st rune (`matches`, `total`, `rate`).
  4. `T4_fr_even_control`: identical `rd <= 24` and `dw <= 5` metrics evaluated on `even`-parity words (negative/control contrast) and `odd - even` rate difference.
  5. `T5_lag_mod_max_z`: **two-proportion** `|z|` (`r` vs `not-r`) maximized over `lag in 1..8`, `mod in 2..29`, `residue in 0..mod-1`, filtering cells where expected counts `min(n_r*p, n_r*(1-p), n_other*p, n_other*(1-p)) >= 5`.
  6. `T6_fr_max_deficit_z`: one-sided deficit `-z` (binomial `p0 = 1/29` normal-approx `z` with continuity? Specifically exact one-sided `p_binom_le` minimized, reported as `-log10(p_binom_le)`) maximized over `parity in {even, odd}`, `rd_max in 5..40` (and separately `dw_max in 2..10`).

## Null Models (`N = 20,000` draws each, base seed `20261222`)
1. **N1 — `split_fixed_within_word_shuffle`** (`seed = 20261222 + 1000`):
   Independently shuffle runes within each word. Preserves exact word length, exact word rune-sum (hence exact `even`/`odd` parity split), and exact per-word multiset/doublet-content distribution. Evaluates `T1`, `T2`, `T3`, `T4`, `T5`, `T6`.
2. **N2 — `split_fixed_within_word_antidoublet`** (`seed = 20261222 + 2000`):
   Same as N1, with anti-doublet rejection sampling (up to 64 attempts per word) for words that originally have 0 internal doublets. Preserves exact parity split AND suppresses internal doublets. Evaluates `T1`, `T2`, `T3`, `T4`, `T5`, `T6`.
3. **N3 — `split_conditioned_word_slot_shuffle`** (`seed = 20261222 + 3000`):
   Keep every word slot's `(segment, length, parity)` **strictly fixed** and randomly permute entire words within each `(length, parity)` equivalence class (across all segments). Directly tests whether the `odd`-parity 1st-rune avoidance (`T2`, `T3`, `T4`, `T6`) is spatial/positional or merely a marginal frequency artifact conditional on the exact `(length, parity)` split.
4. **N4 — `synthetic_filtered_stream_resplit`** (`seed = 20261222 + 4000`):
   Generate fresh i.i.d. uniform mod-29 rune streams with LP2's exact segment boundaries and word-length sequence, applying an anti-doublet suppression filter (`q = 0.8075` matching LP2's observed global doublet suppression relative to `1/29`), then **re-apply** the identical `sum(word) % 2` parity split rule. Evaluates `T1`, `T2`, `T3`, `T4`, `T5`, `T6`. This directly measures the **baseline distribution of a parity-split artifact** on filtered rune streams without LP2's rune identities.
5. **N5 — `random_binary_word_split_on_lp2`** (`seed = 20261222 + 5000`):
   Keep LP2's exact runes, word order, lengths, and segments untouched; assign each word a random balanced binary label `b in {0,1}` (preserving exact count `n_even = 1446`, `n_odd = 1450`, or permuted parity vector). Evaluates `T1`, `T2`, `T3`, `T4` — tests whether the split itself (vs an arbitrary balanced split of the same runes) explains the separation.
6. **N6 — `stratified_alphabet_relabel_split`** (`seed = 20261222 + 6000`):
   Keep LP2's exact runes and equality graph untouched; draw a uniform random bijection `pi in S_29` on rune values and recompute `sum(pi(w)) % 2`. Evaluates `T1`, `T2`, `T3`, `T4`, `T5`, `T6`.

## Diagnostic Breakdowns (descriptive, reported alongside nulls)
- **D1 — Word-length stratification** for `T1` (`lag=5`, for `L = 6, 7, 8, 9, 10, 11+`, plus Mantel-Haenszel pooled odds ratio & z).
- **D2 — First-rune marginal bias check** for `odd` vs `even` words (chi-squared uniformity, collision rate `sum(p_i^2)` vs `1/29`).
- **D3 — Split-half stability** (first half of LP2 words `0..1447` vs second half `1448..2895`) for `T1`, `T2`, `T3`, `T4`.
- **D4 — Exact `even` vs `odd` contrast** for `first_rune` avoidance at `rd <= 24`, `rd in 25..40`, and `dw <= 5`.
- **D5 — Indexing sensitivity check**: verify `sum(r + 1) % 2` (1-indexed Gematria) and `sum(prime[r]) % 2` (Gematria prime-sum parity) against `sum(r) % 2` (0-indexed).

## Decision Rules & Thresholds (fixed BEFORE running)
- Empirical p-value: `p = (count_extreme + 1) / (N + 1)` with `N = 20,000` (resolution `5e-5`).
- **Survives split-aware null** (for each target `T1`, `T2`, `T3`): requires `p < 0.005` under **all applicable** split-fixed/conditioned nulls (`N1`, `N2`, `N4`, `N5`, `N6`, plus `N3` for spatial targets `T2`, `T3`).
- **Survives look-elsewhere correction** (separately flagged):
  - For `T1` (`lag=5, mod=2`): requires `p_max_family(T5) < 0.01` under `N1`, `N4`, and `N6` when evaluated at `z_lag5`.
  - For `T2` / `T3` (`odd, rd<=24` / `dw<=5`): requires `p_max_family(T6) < 0.01` under `N1`, `N3`, and `N4`.
- **Overall classification:**
  - `ANOMALY_SURVIVES_SPLIT_NULL_AND_LE`: survives all applicable split-aware nulls AND both look-elsewhere tests.
  - `ANOMALY_SURVIVES_SPLIT_NULL_ONLY_POST_HOC_LE`: survives all applicable split-aware nulls at fixed `(lag=5, rd<=24, dw<=5)` (`p < 0.005`), **but fails** look-elsewhere (`>= 0.01`) — must be labeled **exploratory / post-hoc split; requires fresh out-of-sample data or generator hypothesis**.
  - `EXPLAINED_BY_SPLIT_OR_MARGINALS`: fails (`p >= 0.005`) at least one applicable split-aware null.

## Planted Positive Controls (must all pass before accepting results)
1. **Plant P1 (lag=5 parity excess):** Synthetic stream with `even`-parity words forced to copy `r[i+5] = r[i]` with extra prob `+0.10`, `odd`-parity null → must trigger `p < 0.001` on `T1` under `N1` & `N4`.
2. **Plant P2 (odd 1st-rune avoidance):** Synthetic stream where equal-length `odd` words within `rd <= 24` reject matching 1st runes → must trigger `p < 0.001` on `T2` under `N3` & `N4`.
3. **Negative control C0 (pure filtered random stream):** Single fixed draw (`seed = 20261222 + 9999`) of `q = 0.8075` anti-doublet random stream with LP2 layout → must NOT falsely trigger `ANOMALY_SURVIVES_SPLIT_NULL_AND_LE`.

## Reproduce (after commit of implementation & JSON)
```bash
python3 -m lp2_attack.stage_ca_split_null
```

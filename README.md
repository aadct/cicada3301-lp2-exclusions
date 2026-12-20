# Cicada 3301 — Liber Primus (LP2) Reproducible Exclusion Sweep

An **AI-assisted, reproducible cryptanalysis exclusion pipeline** targeting the remaining **12,956 unsolved runes** of Cicada 3301's *Liber Primus* (LP2).

> **Headline result:** **`EXCLUSIONS_ONLY`** — **0 verified decryptions, 0 unresolved anomalies** across **300,089,269 evaluated hypotheses** (`1,346,026` Round 1 + `298,743,243` Round 2) in **13 stages** (`1,735.69 s` cumulative CPU compute). All stages pass positive (planted-signal) and synthetic null controls.

This repository **does not claim LP2 is "unsolvable"**. It publishes calibrated, reproducible negative results with explicit detection-power caveats so other researchers and agents can avoid duplicating these exact sweeps.

---

## Summary of Results

### Round 1 — Backlog Stages `AL–AT` & LP1 Hint Transforms (`results/final_summary.json`)

| Stage | Scope | Trials | Best / Threshold | Hits | Elapsed (s) | Key Result |
|---|---|---:|---:|---:|---:|---|
| `stage_al_lfsr` | C++/OpenMP forward-HMM ($\varepsilon = 0.03$) for LFSR mod 29, orders 1–3 (`24,388` taps × 8 sections × `sub`/`beaufort`) | 390,208 | `12.5572 / 30.0` | 0 | 227.11 | `exclude=390,207`, `fire=0`, `inconclusive=1` (final `best_log_lr = -9.0643`, exact check err `1.37e-14`) |
| `stage_am_an_stats` | Multiplicative/affine Vigenère & M4 null-insertion word-length stats | 8,853 | `3.0037 / 5.0` | 0 | 5.06 | `AM min_p = 0.1716`; LP2 mean word len `4.4738` vs LP1 `3.9959`, M4 `lag1_z = 0.324`, refrains `0` (koan control: `7`) |
| `stage_ao_ap_artifacts` | 75-scan overlay (`27` red, `10` dot scans) & default-key `outguess -r` reproduction | 193 | `2.914 / 5.0` | 0 | 23.45 | `CONFIRMED_H_RAW`: `29/75` non-empty extractions, `5/5` upstream SHA-256 matches |
| `stage_as_grid_hash` | 512-bit hashes vs `AN END`, `593,226` grid windows, `42` distinct 2D grid permutations, RC4/AES/ChaCha | 596,232 | `-363.5426 / 30.0` | 0 | 114.79 | All candidates strongly below noise |
| `stage_aq_ar_streams` | `62` numeric lag-1 difference/sum streams + `48` scan-32 square moduli (`30` with $M > 1963$) | 344,520 | `-40.0005 / 30.0` | 0 | 136.26 | All candidates excluded |
| `stage_at_hints_prng` | 2-layer LP1 hint peels + `24` seeds × `6` hash chains / `8` PRNGs on `seg7[:400]` & `seg15[:400]` | 6,020 | `-23.6604 / 30.0` | 0 | 63.26 | Drift-free / in-step exclusions only |
| **Round 1 Total** | | **1,346,026** | | **0** | **569.94** | **`EXCLUSIONS_ONLY` (`all_controls_valid=true`)** |

### Round 2 — Directions `D1–D7` (`results/round2_summary.json`)

| Dir | Stage | Scope | Trials | Best / Threshold | Hits | Elapsed (s) | Key Result |
|---|---|---|---:|---:|---:|---:|---|
| **D1** | `stage_ba_alt_filters` | `V-DELETE`, `V-SILENT`, `V-TWOLAYER` beam decoders & C17 constructions | 21,240 | `-0.4767 / 0.25` | 0 | 127.50 | Mean planted LCS: `0.9961` / `0.9664` / `1.0` |
| **D2** | `stage_bb_transposition_registers` | `118` transposition families, order-free IoC sweep (`127,992`), 8-register panel | 133,659 | `5.3112 / 6.0` | 0 | 33.11 | Transp. best col `z = 4.238`; LP2 word-len `z_lag1 = -0.292`; best register `EN_REVERSED (z = -0.035)` |
| **D3** | `stage_bc_nonlinear_prng` | GF(2) LFSRs (`39.77M`), nonlinear generators (`398.7K`), C12 PRNGs (`255.99M`), C24 glibc/Java LLL, MT19937 lag audit | 296,176,610 | `8.3628 / 25.0` | 0 | 232.21 | GF(2) best `2.0`; C12 best `-3.9993`; Java LLL hits `0`; MT19937 max `z = 8.3628` |
| **D4** | `stage_bd_blind_rk_depth` | C23 blind running-key beam decoder & C26 dual-relation depth finder (20-book calibrated) | 957,279 | `10.1375 / 10.4149` | 0 | 525.85 | C23 tier A/B acc `0.7833 / 0.7722`, V-DELETE LCS `0.7042`; C26 `claims=0` (`forward_none` best `12.829 < 13.79`) |
| **D5** | `stage_be_physical_stego_c4` | JPEG tail forensics (`05.jpg`, `10.jpg`), passworded `outguess` (`2,659` calls), PGP corpus (`11/14`), C4 CV template check | 3,248 | `0.774 / 0.4`\* | 0 | 181.18 | `05.jpg` magic sum `1033`; `10.jpg` embeds `4` JPEGs (`3,486,295 B`); `0` OutGuess payloads |
| **D6** | `stage_bf_t7_sessions` | T7 doublet stats, C5b changepoint detector, C22 boundary alignment, per-session keys (`30,588`) | 34,238 | `-980.5185 / 30.0` | 0 | 6.73 | `86` doublets, gaps `[400, 712, 537]`, `r1 = 0.38`; C5b `log_bf = -0.3755` (`null_p = 0.1329`) |
| **D7** | `stage_bg_classical_tails` | Stages `V` (`431` hex + `210,568` A–Z), `W`, `Z`, `AA`, `AK` (`1,203,400`) | 1,416,969 | `6.3966 / 10.0` | 0 | 59.17 | `W best = -14.288`; `Z best_z = 0.4066`; `AA max_z = 1.3067`; `AK fires = 0` |
| **Round 2 Total** | | | **298,743,243** | | **0** | **1,165.75** | **`EXCLUSIONS_ONLY` (`all_controls_valid=true`)** |
| **Grand Total** | **R1 + R2** | **13 stages** | **300,089,269** | | **0** | **1,735.69** | **`EXCLUSIONS_ONLY`** |

*\*Note: `stage_be_physical_stego_c4`'s `best_score = 0.774` is the held-out LP1 CV rune-recognition accuracy (`387/500`), not an LP2 decryption score.*

---

## Limitations, Power Caveats & Transparency

These negatives are **powered exclusions of the tested parameterizations only**, not a proof of impossibility:

1. **C26 (`stage_bd_blind_rk_depth`) recall caveat:** At the 5% FPR calibrated thresholds (`keyskip = 10.4149`, `none = 13.79`, `none_dual = 14.2015`), the drift-tolerant `keyskip` depth detector caught **3/20 (15%)** planted signals (`c26_keyskip_detection_rate = 0.15`, `off_target_fp = 1`). Strong un-drifted and opposite-sign (`relation == 1`) controls pass cleanly (`19.02`, `16.11`), but a zero-hit LP2 result does **not** definitively rule out drifted key reuse.
2. **D2 (`orderfree_ioc_sweep`) peak `z = 5.3112`:** The top candidate (`primes_mod29@off1768`, `no_skip`) has `IoC = 0.03459` (indistinguishable from uniform `1/29 = 0.03448`, vs English positive controls `~0.060–0.065`, `z ≈ 36–43`). Its `chi2_28 = 67.74` ($p = 3.82 \times 10^{-5}$) yields an expected `~4.89` random spikes across `127,992` trials.
3. **Stage AL `1` `INCONCLUSIVE` tuple:** Out of `390,208` trials, `1` tuple did not hit the `-10.0` sequential exclusion cutoff on a short section (final `best_log_lr = -9.0643`, still ~8,600× worse than noise).
4. **OutGuess passworded sweep scope (`D5`):** Covered `210` passwords across `12` scans (`2,520` calls) plus `40` passwords on `scan_10` embedded JPEGs (`2,659` total calls incl. controls), not all `75` scans or large wordlists.
5. **Stage AT drift-free boundary:** `seg7[:400]` and `seg15[:400]` were tested with `starts=(0,)` (in-step, no skip/drift tolerance).
6. **C23 (`stage_bd`) language dependence:** The blind running-key beam decoder relies on English runeglish n-gram models trained on `self_reliance.txt` + `liber_al_vel_legis.txt` (plus `emerson_essays.txt` held out for disjoint control: `acc_keyskip = 0.6083`).
7. **Compute vs. engineering scope:** Total CPU compute was `1,735.69 s` (~29 min) on 4 vCPU. The value of this repo lies in the calibrated, tested, reproducible codebase and negative-result ledger.
8. **AI disclosure:** Pipeline design, implementation, C++ engines, contract tests, and judge verification were built using an **AI-assisted autonomous engineering workflow** (Gemini-family planner/worker/verifier agents directed by `@aadct`). All JSON results in `results/` are verbatim outputs from the verified run (only local absolute path prefixes were stripped to relative paths for publication).

---

## Reproduction

### Requirements
- Linux/macOS with `g++` (C++17 + OpenMP), `python3` (3.10+; tested on 3.14), `numpy` (no `pytest` or `scipy` required).
- Optional: `outguess` binary at `tools_bin/outguess` (for `stage_ao_ap` and `stage_be` tests).

### Setup & Verification

```bash
# 1. Fetch pinned upstream corpus (NOT redistributed here due to missing upstream LICENSE)
./scripts/fetch_upstream.sh

# 2. Build all 6 C++/OpenMP shared libraries (-O3 -std=c++17 -Wall -Wextra -Werror -fopenmp)
make

# 3. Run Round 2 (36/36) and Round 1 contract test suites
make test-r2
make test-r1

# 4. Deterministically rebuild and verify Round 2 grand ledger JSON
python3 -m lp2_attack.run_round2 --report-only --output /tmp/round2_summary_check.json
```

---

## Repository Layout

```text
lp2_attack/     Python modules and 6 C++/OpenMP engines (stage_al, ba, bb, bc, bd, bg)
results/        Verbatim JSON reports for Round 1 (6 stages + summary) and Round 2 (7 stages + summary)
tests/round1/   Contract test suite for Round 1 (AL–AT)
tests/round2/   Contract test suite for Round 2 (36 tests across contract_t1..t9)
scripts/        fetch_upstream.sh (pins Wulfic/Cicada3301-Liber_Primus@521cb08a)
Makefile        Build and test targets
```

---

## References & Attribution

- Corpus reference: [Wulfic/Cicada3301-Liber_Primus](https://github.com/Wulfic/Cicada3301-Liber_Primus) @ `521cb08a689d2159cf54e3c569fd59588601f875` (no upstream license — fetched separately, not redistributed).
- Community negative-result ledger: [Dukotah/cicada3301](https://github.com/Dukotah/cicada3301) (`docs/CROSS-LEDGER.md`, `liber-primus/LEDGER.json`).
- License for code/tests/reports in this repository: **MIT** ([LICENSE](LICENSE)).

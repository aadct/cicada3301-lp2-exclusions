# Cicada 3301 — Liber Primus (LP2) Reproducible Exclusion Sweep

An **AI-assisted, reproducible cryptanalysis exclusion pipeline** targeting the remaining **12,956 unsolved runes** of Cicada 3301's *Liber Primus* (LP2).

> **Headline result:** **`EXCLUSIONS_ONLY`** — **0 verified decryptions** across **10,876,399,300 evaluated hypotheses** (`1,346,026` Round 1 + `298,743,243` Round 2 + `10,576,310,031` Round 3) in **19 stages** (`5,753.75 s` cumulative CPU compute). All 19 stages pass positive (planted-signal) and synthetic null controls.
>
> **Confirmed structural anomaly (no decryption):** Stage `CA` (`stage_ca_word_parity`) independently confirms the `Hemiize/cicada3301` word-parity anomaly across `10,000`-permutation strict nulls (`lag=5` in-word echo: even `73/1054 = 6.93%` vs odd `31/1051 = 2.95%`, `p < 1e-4`; odd equal-length 1st-rune avoidance `rd <= 24`: `2/541` vs `18.66` exp, cliff at `rd = 25`, `p < 1e-4`).

This repository **does not claim LP2 is "unsolvable"**. It publishes calibrated, reproducible negative results with explicit detection-power caveats so other researchers and agents can avoid duplicating these exact sweeps.

---

## Summary of Results

### Round 3 — Word-Parity Anomaly, Upgraded C26, Multilingual C23, Community Targets & `560.13` (`results/round3_summary.json`)

| Code | Stage | Scope | Trials | Best / Threshold | Hits | Elapsed (s) | Key Result |
|---|---|---|---:|---:|---:|---:|---|
| **CA** | `stage_ca_word_parity` | Independent replication & 10k-perm nulls of `Hemiize/cicada3301` word-parity `lag=5` echo & 1st-rune avoidance + 5-alphabet attacks | 420,092 | `-0.5839 / 0.25` | 0 | 7.21 | **`STRUCTURAL_ANOMALY_CONFIRMED_NO_DECRYPT_HIT`**: even `73/1054` vs odd `31/1051` ($z=4.21$), `rd<=24`: `2/541` (exp `18.66`), all 10k-perm nulls `0/10,000` ($p < 10^{-4}$); space shift `±1` destroys effect |
| **CB** | `stage_cb_c26_upgraded` | 3-state banded Smith-Waterman / Pair-HMM + symmetric anti-doublet Joint Pair-LM5 forward beam (strictly OOS) | 703,500 | `5.672 / 6.9772` | 0 | 2,918.46 | **Recall tripled vs R2:** `keyskip 0.15 → 0.50 (10/20)`, `v_delete 0.20 → 0.60 (12/20)`, `none/rel1/rev = 1.0` at `FPR=0.05`. `target_080_met=false`; `claims=0` |
| **CC** | `stage_cc_c23_multilang` | Blind C23 beam decoder across 6 disjoint corpora (`LATIN`, `OLD_ENGLISH`, `KJV`, `GERMAN`, `FRENCH`, `ABJAD`) × `{v_delete, v_silent}` | 708 | `2.7912 / 4.0` | 0 | 40.46 | All 6×2 controls passed (`min_lcs=0.3846`, `min_margin=6.1218`); best LP2 `LATIN/v_delete/add/seg7` |
| **CD** | `stage_cd_comm_targets` | `S2-010` seed `1288211095` (full LP2, 8 registers, drift), 15 enlarged dropcap initials (`#64`), affine `lag-6` rule (`§92`) | 198,193 | `5.3583 / 5.5` | 0 | 55.54 | `1288211095` noise (`best_z=3.006`); 15 initials (`13/13` LP2 matched, `0` hits); `lag-6`: `482/12,950` ($z=1.71$, 10k-perm $p=0.0882$) |
| **CE** | `stage_ce_t7_at` | T7 5-class generator MC (`50,000` runs) + drift-tolerant `Stage AT` (`ε=0.03`, `v_delete`, `v_silent`, all 8 LP2 sections) | 124,880 | `-80.3509 / 25.0` | 0 | 10.82 | T7: best AIC `M1_state_reset`, best joint tail `p` `M2_two_mode_slip`; `AT_drift` (`74,880` trials) `0` hits |
| **CF** | `stage_cf_ext_pads` | `DATA/560.13` (`118,818,811 B`, SHA-256 verified): compositions (`Atbash`/`Beaufort`/`rev`/`NOT`), `F-interrupters`, `V-DELETE`, `C17` (`V-PRODUCT`/`PREFIX`/`INTERVAL`) | 10,574,862,658 | `3.7580 / 18.0` | 0 | 985.56 | All 6 modes passed planted/null controls; `0` hits |
| **Round 3 Total** | | | **10,576,310,031** | | **0** | **4,018.06** | **`EXCLUSIONS_ONLY` (`all_controls_valid=true`)** |
| **Combined Total** | **R1 + R2 + R3** | **19 stages** | **10,876,399,300** | | **0** | **5,753.75** | **`EXCLUSIONS_ONLY` (`0` decrypts, `1` confirmed structural anomaly: `CA`)** |

### Stage CA Deep Audit — Red-Team Follow-Up (`results/stage_ca_deep_audit.json`)

Standalone read-only audit (`python3 -m lp2_attack.stage_ca_deep_audit`, `15.75 s`, deterministic seed `20261220`, `5/5` tests in `tests/round3/test_ca_deep_audit.py`):

| Finding | Exact Result | Significance / Control |
|---|---|---|
| **Exact `0..28` alphabet lock-in** | Identity `(1, 0)` (and parity-equivalent Atbash `(28, 28)`) ranks **`1/812`** affine maps `f(r)=(ar+b) mod 29` on `lag=5` (`z=+4.21`), `0→0 dw=2..5` (`+4.90`), `1→1 eq dw=1..5` (`−3.83`), and combined `S = 56.41` vs runner-up `(1, 2)` `S = 17.90` (**`3.15×` cliff**) | Flipping the parity of **any single rune (`29/29`)** decreases `S` (median drops `−46%` to `30.48`, min `20.13` at `r=27`, max `52.68` at `r=16`) |
| **`0→0` `w1[0]==w2[0]` attraction (`dw_all=2..5`)** | `141/2,733 = 5.16%` (`z=+4.90`, `L≥2`, **`8/8` segments**); drops at `dw=1` (`2.63%`) and `dw≥6` (`3.50%–3.83%`), persists at `rd>24` (`5.14%`). Excl. `w[1940..1948]`: **`135/2,703 = 4.99%` (`z=+4.41`)** | `10,000`-perm look-elsewhere across `1,728` cells: **`p=0.0071`** (`0→0` 432 cells: `p=0.0003`); `1→1 eq_len dw=1..5` (`2/520 = 0.38%`): **`p=0.0024`** |
| **Residual `cnt_odd(w) mod 4` sharing** | Cross-refs `Hemiize` `agm_sumclass_sharing.txt`. Controlling for binomial truncation (`a[q]%2 == b[q]%2`, excl. `pg 35`): `minL≥4` gives **`zd=+3.32`**; **even excl. `\|dcodd\|==0`**, `dw=1..6` gives **`9.12% vs 6.89%` (`zd=+2.21`)** | Zero-truncation `M0` null (`100` trials, `minL≥4`): `mean zd = +0.03 ± 0.92`; `dw=7..12` control excl. `\|dcodd\|==0`: **`zd=−0.96`** |
| **`M4a` residual #1: `k=5, 0→0, d=+2`** | `(w[i][0]−w[i−5][0]) mod 29 == +2`: **`47/691 = 6.80%`** (`z=+4.83`, `7/8` segments, `#1` of `4,872` affine recurrences; `\|dcodd\|` `0: 9.06%`, `4: 9.18%` vs `2: 4.18%`) | `10,000`-perm across `1,160` cells: **`p=0.0096`**; `M4a` sim (`30` runs): **`z=+5.79`** |
| **`M4a` residual #2: directional `w1[0]==w2[5]`** | `42/785 = 5.35%` (`z=+2.92`; `37/686 = 5.39%` when `w2[0]≠w2[5], w1[0]`; `5/39 = 12.82%` when `w2[0]==w1[0]`; reverse `w1[5]==w2[0]`: `24/779 = 3.08%`) | `M4a` sim (`30` runs): **`z=+2.59`** |
| **Page 35 / scan 52 burst (`w[1940..1948]`)** | **Visually verified on `52.jpg`** (not OCR): even-sum prefix cluster `IAELSNGJJIA / IR / RTEA / IAELM / IRGTEA / IRG` (`1/1,000` MC in 10-word window) | Explains `0→0` bigram continuation (`16/279 → 11/267, z=+0.60` excl. burst); does **not** explain `0→0 dw=2..5` (`z=+4.41`) |
| **Retracted / excluded leads** | `sum(r)%20==4` (`1,496/10,000` even-only perms, **`p=0.1497`**), `0→0` bigram continuation (`z=+0.60` excl. `pg 35`), `r=16` (`χ²=29.4, df=28`), flat/word running sums & off-diag bigram `χ²` (`IoC=0.0344–0.0346`), `L≥4` exact dup words (`0`), `Q1..Q4` non-stationarity (all 4 effects present in all 4 quarters) | **`STRUCTURAL_SYSTEM_REFINED_NO_DECRYPT_HIT`** — not a fixed cipher; no key recovered |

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
| **R1+R2 Subtotal** | **R1 + R2** | **13 stages** | **300,089,269** | | **0** | **1,735.69** | **`EXCLUSIONS_ONLY`** |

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
7. **Compute vs. engineering scope:** Total CPU compute across R1 + R2 + R3 was `5,753.75 s` (~96 min) on 4 vCPU. The value of this repo lies in the calibrated, tested, reproducible codebase and negative-result ledger.
8. **Round 3 `CB` (`C26`) recall ceiling & `CA` (`Hemiize`) caveat:** The upgraded 3-state banded SW / Pair-HMM raised strictly OOS detection recall from `0.15 / 0.20` (Round 2) to **`0.50` (`keyskip`) / `0.60` (`v_delete`)** at `FPR = 0.05` (`target_080_met = false`, limited by Stage 1/2a 2-gram funnel filtering weak-bigram planted lags). A borderline `lag = 4130` candidate seen during Attempt 1 vanished under the stricter Attempt 2 engine (`best = 5.672 < 6.9772`, `claims = 0`). Stage `CA` confirms the `Hemiize` word-parity structure under `10,000`-permutation nulls (`p < 1e-4`), though project-wide multiple-testing / look-elsewhere context still applies and no plaintext key was recovered.
9. **AI disclosure:** Pipeline design, implementation, C++ engines, contract tests, and judge verification were built using an **AI-assisted autonomous engineering workflow** (Gemini-family planner/worker/verifier agents directed by `@aadct`). All JSON results in `results/` are verbatim outputs from the verified runs (only local absolute path prefixes were stripped to relative paths for publication).

---

## Reproduction

### Requirements
- Linux/macOS with `g++` (C++17 + OpenMP), `python3` (3.10+; tested on 3.14), `numpy` (no `pytest` or `scipy` required).
- Optional: `outguess` binary at `tools_bin/outguess` (for `stage_ao_ap` and `stage_be` tests).
- Optional (for Round 3 `stage_cf` and `stage_cc`): `DATA/560.13` (`118,818,811 B`, SHA-256 `db79072ce580efa54acf5f31f3ef0eb00aef867871a051d04e27ee5e7fbc112f`) placed at `data_round3/560.13`, and public-domain Gutenberg corpora in `data_round3/corpora/`.

### Setup & Verification

```bash
# 1. Fetch pinned upstream corpus (NOT redistributed here due to missing upstream LICENSE)
./scripts/fetch_upstream.sh

# 2. Build all 12 C++/OpenMP shared libraries (-O3 -std=c++17 -Wall -Wextra -Werror -fopenmp)
make

# 3. Run Round 3, Round 2 (36/36), and Round 1 (25/25) contract test suites
make test-r3
make test-r2
make test-r1

# 4. Deterministically rebuild and verify grand ledger JSONs
python3 -m lp2_attack.run_round2 --report-only --output /tmp/round2_summary_check.json
python3 -m lp2_attack.run_round3 --report-only --output /tmp/round3_summary_check.json

# 5. Reproduce Stage CA Deep Audit (no C++ rebuild needed; ~16s)
python3 -m lp2_attack.stage_ca_deep_audit
python3 -m unittest tests/round3/test_ca_deep_audit.py -v
```

---

## Repository Layout

```text
lp2_attack/     Python modules and 12 C++/OpenMP engines (R1: al; R2: ba–bd, bg; R3: ca–cf)
results/        Verbatim JSON reports for R1 (6+summary), R2 (7+summary), R3 (6+summary), and CA deep audit
tests/round1/   Contract test suite for Round 1 (AL–AT, 25 tests)
tests/round2/   Contract test suite for Round 2 (D1–D7, 36 tests)
tests/round3/   Contract test suite for Round 3 (CA–CF + CA deep audit, 35 tests)
scripts/        fetch_upstream.sh (pins Wulfic/Cicada3301-Liber_Primus@521cb08a)
Makefile        Build and test targets
```

---

## References & Attribution

- Corpus reference: [Wulfic/Cicada3301-Liber_Primus](https://github.com/Wulfic/Cicada3301-Liber_Primus) @ `521cb08a689d2159cf54e3c569fd59588601f875` (no upstream license — fetched separately, not redistributed).
- Community negative-result ledger: [Dukotah/cicada3301](https://github.com/Dukotah/cicada3301) (`docs/CROSS-LEDGER.md`, `liber-primus/LEDGER.json`, submission [Issue #68](https://github.com/Dukotah/cicada3301/issues/68)).
- Word-parity anomaly lead: [Hemiize/cicada3301](https://github.com/Hemiize/cicada3301).
- License for code/tests/reports in this repository: **MIT** ([LICENSE](LICENSE)).

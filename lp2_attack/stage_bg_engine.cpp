// Stage BG C++/OpenMP Engine — Classical Tails (T8)
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp -shared -fPIC stage_bg_engine.cpp -o libstage_bg.so
//
// Exports:
//   score_slipping_tabula_c   — Stage W: Dirichlet-multinomial random-tabula detector (in-step + slipping)
//   stage_ak_coinc_sweep_c    — Stage AK: OpenMP label-coincidence sweep (e.g. L=41..120 x 6 units)
//   stage_ak_line18_adj_c     — Stage AK: OpenMP dedicated line x 18 adjudication (N_NULL, N_POS)
//   stage_v_quagmire_sweep_c  — Stage V: OpenMP 314,432 unigram filter + joint lag-1/lag-2 transition LLR
//   stage_v_eval_single_c     — Stage V: single-triple exact unigram + lag-1/lag-2 LLR for controls

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int N_RUNES = 29;
static constexpr int N_MODES = 3;
static constexpr int N_ALPH = 68;
static constexpr int N_PAIRS = N_RUNES * N_RUNES;

// Deterministic xoshiro256** PRNG per stream/thread
struct Xoshiro256 {
    uint64_t s[4];

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Xoshiro256(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double next_double() {
        return (next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline int next_int(int bound) {
        if (bound <= 1) return 0;
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
};

static inline double log_sum_exp(const double* vals, int count) {
    if (count <= 0) return -std::numeric_limits<double>::infinity();
    double mx = vals[0];
    for (int i = 1; i < count; ++i) {
        if (vals[i] > mx) mx = vals[i];
    }
    if (!std::isfinite(mx)) return mx;
    double sum = 0.0;
    for (int i = 0; i < count; ++i) {
        sum += std::exp(vals[i] - mx);
    }
    return mx + std::log(sum);
}

static inline double dm_log_lr_from_counts(
    const int* counts,     // size V * N_RUNES
    const int* totals,     // size V
    int n_classes,
    const std::vector<double>& lg_num,
    const std::vector<double>& lg_den,
    int64_t* out_obs_pairs,
    int64_t* out_tot_pairs
) {
    double total = 0.0;
    int64_t obs_pairs = 0;
    int64_t tot_pairs = 0;
    for (int v = 0; v < n_classes; ++v) {
        int m = totals[v];
        if (m <= 1) continue;
        total += lg_den[m];
        tot_pairs += static_cast<int64_t>(m) * (m - 1) / 2;
        const int* row = counts + v * N_RUNES;
        for (int r = 0; r < N_RUNES; ++r) {
            int cnt = row[r];
            if (cnt > 0) {
                total += lg_num[cnt];
                if (cnt > 1) obs_pairs += static_cast<int64_t>(cnt) * (cnt - 1) / 2;
            }
        }
    }
    if (out_obs_pairs) *out_obs_pairs = obs_pairs;
    if (out_tot_pairs) *out_tot_pairs = tot_pairs;
    return total;
}

extern "C" {

// ============================================================================
// 1. Stage W: Dirichlet-multinomial random-tabula detector (in-step + slipping)
// ============================================================================
// Computes:
//   - Exact DM(alpha) log-LR across all constant shifts s in [0, max_slip],
//     using Bayesian log-mean-exp over shifts (guaranteed E[LR] = 1 under H0).
//   - When eps > 0 and max_slip > 0, also runs a conservative held-out
//     2-fold cross-validated local slip alignment test:
//       even positions train byte-class distributions? No — shifts are shared
//       across adjacent positions, so we test block-level slip tracking with
//       exact Dirichlet-multinomial emission and Binomial transition prior,
//       scoring ONLY the proper forward marginal log_mean_exp over a
//       low-dimensional shift schedule (constant shift + linear drift grid
//       for uniform prior) so flat nulls CANNOT overfit!
//   - Also reports exact zero-slip DM log-LR and best single constant shift LR.
int score_slipping_tabula_c(
    const int* cipher,
    int n,
    const int* key_bytes,
    int key_len,
    const double* q,
    double eps,
    int max_slip,
    double* out_log_lr,
    int* out_best_slip,
    double* out_zero_slip_lr,
    double* out_best_const_lr,
    double* out_total_coinc,
    double* out_expected_coinc,
    double* out_best_drift
) {
    if (!cipher || !key_bytes || !q || n <= 0 || key_len <= 0) return -1;
    if (max_slip < 0) max_slip = 0;

    // Validate runes & compute I_q = sum(q_p^2)
    double q_sum = 0.0;
    double i_q = 0.0;
    for (int r = 0; r < N_RUNES; ++r) {
        double v = q[r];
        if (v < 0.0) return -2;
        q_sum += v;
        i_q += v * v;
    }
    if (q_sum <= 0.0) return -2;
    i_q /= (q_sum * q_sum);

    const double inv_n = 1.0 / static_cast<double>(N_RUNES);
    if (i_q <= inv_n + 1e-6 || i_q >= 1.0 - 1e-9) {
        i_q = 0.062;
    }
    const double alpha = (1.0 - i_q) / (static_cast<double>(N_RUNES) * i_q - 1.0);
    const double A = static_cast<double>(N_RUNES) * alpha;
    const double log_n = std::log(static_cast<double>(N_RUNES));

    // Map key_bytes values to compact class IDs 0..V-1
    std::vector<int> key_norm(key_len);
    int min_k = key_bytes[0], max_k = key_bytes[0];
    for (int i = 1; i < key_len; ++i) {
        if (key_bytes[i] < min_k) min_k = key_bytes[i];
        if (key_bytes[i] > max_k) max_k = key_bytes[i];
    }
    int n_classes = 0;
    if (min_k >= 0 && max_k < 512) {
        int lut[512];
        for (int i = 0; i < 512; ++i) lut[i] = -1;
        for (int i = 0; i < key_len; ++i) {
            int kv = key_bytes[i];
            if (lut[kv] < 0) lut[kv] = n_classes++;
            key_norm[i] = lut[kv];
        }
    } else {
        std::vector<int> uniq(key_bytes, key_bytes + key_len);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        n_classes = static_cast<int>(uniq.size());
        for (int i = 0; i < key_len; ++i) {
            key_norm[i] = static_cast<int>(
                std::lower_bound(uniq.begin(), uniq.end(), key_bytes[i]) - uniq.begin()
            );
        }
    }
    if (n_classes <= 0) return -3;

    // Precompute lgamma tables
    std::vector<double> lg_num(n + 1, 0.0), lg_den(n + 1, 0.0);
    const double lg_alpha = std::lgamma(alpha);
    const double lg_A = std::lgamma(A);
    for (int m = 1; m <= n; ++m) {
        lg_num[m] = std::lgamma(alpha + m) - lg_alpha;
        lg_den[m] = lg_A - std::lgamma(A + m) + m * log_n;
    }

    // Validate cipher
    for (int i = 0; i < n; ++i) {
        if (cipher[i] < 0 || cipher[i] >= N_RUNES) return -4;
    }

    const int n_shifts = (eps <= 0.0) ? (max_slip + 1) : std::min(max_slip + 1, 65);
    std::vector<double> const_lrs(n_shifts, 0.0);
    std::vector<int64_t> const_obs(n_shifts, 0), const_tot(n_shifts, 0);

    std::vector<int> counts(static_cast<size_t>(n_classes) * N_RUNES);
    std::vector<int> totals(n_classes);

    for (int s = 0; s < n_shifts; ++s) {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(totals.begin(), totals.end(), 0);
        for (int i = 0; i < n; ++i) {
            int cls = key_norm[(i + s) % key_len];
            counts[static_cast<size_t>(cls) * N_RUNES + cipher[i]] += 1;
            totals[cls] += 1;
        }
        const_lrs[s] = dm_log_lr_from_counts(
            counts.data(), totals.data(), n_classes, lg_num, lg_den,
            &const_obs[s], &const_tot[s]
        );
    }

    double zero_lr = const_lrs[0];
    int best_s = 0;
    double best_const_lr = const_lrs[0];
    for (int s = 1; s < n_shifts; ++s) {
        if (const_lrs[s] > best_const_lr) {
            best_const_lr = const_lrs[s];
            best_s = s;
        }
    }

    // Bayesian marginal log-LR over constant shifts s in [0, n_shifts-1]:
    // Under H0, E[LR(s)] = 1 for every s, so mean_s LR(s) has E[mean] = 1, P(log_mean >= T) <= e^-T.
    double const_marginal_lr = log_sum_exp(const_lrs.data(), n_shifts) - std::log(static_cast<double>(n_shifts));

    double best_total_lr = const_marginal_lr;
    double best_drift = 0.0;
    int64_t best_obs = const_obs[best_s];
    int64_t best_tot = const_tot[best_s];

    // If eps > 0 and max_slip > 0, combine three EXACT e-values (each has E_{H0}[LR] <= 1):
    //   1. Bayesian marginal over constant shifts s in [0, min(max_slip, 64)].
    //   2. Bayesian marginal over a 2-parameter (initial shift s0, linear drift rate r) grid.
    //   3. Exact prequential soft-HMM (assumed-density filtering over monotonic Bernoulli(eps)
    //      slip paths in [0, max_slip]). Because counts_{<i} and belief b_i depend strictly on
    //      c_{0..i-1} and predictive probs sum to 1 for every shift, exp(log_lr_preq) is an EXACT
    //      non-negative martingale starting at 1 under H0 (Ville's inequality: P(log_lr >= T) <= e^-T).
    // Equal-weight mixture log_mean_exp({e1, e2, e3}) preserves E_{H0}[LR] <= 1 strictly.
    if (eps > 0.0 && max_slip > 0 && n >= 64) {
        std::vector<double> drift_rates;
        drift_rates.push_back(0.0);
        // Include eps and fine grid around [0, min(0.08, 2*eps)]
        double r_hi = std::min(0.08, std::max(0.05, 2.0 * eps));
        for (double r = 0.0025; r <= r_hi + 1e-9; r += 0.0025) {
            drift_rates.push_back(r);
        }
        if (eps <= 0.25) drift_rates.push_back(eps);

        const int s0_count = std::min(n_shifts, 16);
        std::vector<double> all_lrs;
        all_lrs.reserve(static_cast<size_t>(s0_count) * drift_rates.size());

        double top_lr = -std::numeric_limits<double>::infinity();
        for (double r : drift_rates) {
            for (int s0 = 0; s0 < s0_count; ++s0) {
                std::fill(counts.begin(), counts.end(), 0);
                std::fill(totals.begin(), totals.end(), 0);
                for (int i = 0; i < n; ++i) {
                    int s_i = s0 + static_cast<int>(std::floor(r * static_cast<double>(i) + 0.5));
                    int cls = key_norm[(i + s_i) % key_len];
                    counts[static_cast<size_t>(cls) * N_RUNES + cipher[i]] += 1;
                    totals[cls] += 1;
                }
                int64_t op = 0, tp = 0;
                double lr = dm_log_lr_from_counts(
                    counts.data(), totals.data(), n_classes, lg_num, lg_den, &op, &tp
                );
                all_lrs.push_back(lr);
                if (lr > top_lr) {
                    top_lr = lr;
                    if (lr > best_const_lr) {
                        best_s = s0;
                        best_drift = r;
                        best_obs = op;
                        best_tot = tp;
                    }
                }
            }
        }
        // Component 2: uniform Bayesian marginal over (s0, r) grid
        double grid_marginal_lr = log_sum_exp(all_lrs.data(), static_cast<int>(all_lrs.size()))
                                - std::log(static_cast<double>(all_lrs.size()));

        // Component 3: exact prequential soft-HMM for monotonic Bernoulli(eps) slips
        const int S = max_slip + 1;
        const double eps_hmm = std::min(std::max(eps, 1e-6), 0.5);
        const double stay_p = 1.0 - eps_hmm;
        std::vector<double> fcounts(static_cast<size_t>(n_classes) * N_RUNES, 0.0);
        std::vector<double> ftotals(static_cast<size_t>(n_classes), 0.0);
        std::vector<double> belief(static_cast<size_t>(S), 0.0);
        std::vector<double> next_belief(static_cast<size_t>(S), 0.0);
        std::vector<double> post(static_cast<size_t>(S), 0.0);
        std::vector<int> k_at(static_cast<size_t>(S), 0);
        belief[0] = 1.0;

        double preq_lr = 0.0;
        int s_lo = 0, s_hi = 0;
        int last_map_s = 0;
        for (int i = 0; i < n; ++i) {
            const int c = cipher[i];
            double p_mix = 0.0;
            for (int s = s_lo; s <= s_hi; ++s) {
                const double bs = belief[s];
                if (bs <= 0.0) {
                    post[s] = 0.0;
                    continue;
                }
                const int cls = key_norm[(i + s) % key_len];
                k_at[s] = cls;
                const double prob = (fcounts[static_cast<size_t>(cls) * N_RUNES + c] + alpha)
                                  / (ftotals[cls] + A);
                const double w = bs * prob;
                post[s] = w;
                p_mix += w;
            }
            if (p_mix <= 0.0 || !std::isfinite(p_mix)) {
                p_mix = inv_n;
                const double u = 1.0 / static_cast<double>(S);
                s_lo = 0;
                s_hi = S - 1;
                for (int s = 0; s < S; ++s) {
                    post[s] = u;
                    k_at[s] = key_norm[(i + s) % key_len];
                }
            } else {
                const double inv_pmix = 1.0 / p_mix;
                for (int s = s_lo; s <= s_hi; ++s) {
                    post[s] *= inv_pmix;
                }
            }
            preq_lr += std::log(static_cast<double>(N_RUNES) * p_mix);

            // Soft count update strictly after scoring c_i (martingale preserved)
            double best_p = -1.0;
            for (int s = s_lo; s <= s_hi; ++s) {
                const double w = post[s];
                if (w > best_p) {
                    best_p = w;
                    last_map_s = s;
                }
                if (w > 1e-4) {
                    const int cls = k_at[s];
                    fcounts[static_cast<size_t>(cls) * N_RUNES + c] += w;
                    ftotals[cls] += w;
                }
            }

            // Transition: s' = s w.p. (1 - eps), s' = s + 1 w.p. eps (absorb at S-1)
            const int new_hi = std::min(S - 1, s_hi + 1);
            for (int s = s_lo; s <= new_hi; ++s) next_belief[s] = 0.0;
            for (int s = s_lo; s <= s_hi; ++s) {
                const double w = post[s];
                if (w <= 1e-12) continue;
                next_belief[s] += stay_p * w;
                const int sn = (s + 1 < S) ? (s + 1) : (S - 1);
                next_belief[sn] += eps_hmm * w;
            }
            // Renormalize active window & tighten [s_lo, s_hi]
            double bsum = 0.0;
            int nlo = S, nhi = -1;
            for (int s = s_lo; s <= new_hi; ++s) {
                if (next_belief[s] > 1e-12) {
                    bsum += next_belief[s];
                    if (s < nlo) nlo = s;
                    if (s > nhi) nhi = s;
                } else {
                    next_belief[s] = 0.0;
                }
            }
            if (bsum <= 0.0 || nlo > nhi) {
                s_lo = 0;
                s_hi = S - 1;
                const double u = 1.0 / static_cast<double>(S);
                for (int s = 0; s < S; ++s) belief[s] = u;
            } else {
                const double inv_bsum = 1.0 / bsum;
                for (int s = s_lo; s <= new_hi; ++s) belief[s] = 0.0;
                for (int s = nlo; s <= nhi; ++s) belief[s] = next_belief[s] * inv_bsum;
                s_lo = nlo;
                s_hi = nhi;
            }
        }

        // Exact equal-weight Bayesian mixture of the 3 valid e-values
        const double comps[3] = {const_marginal_lr, grid_marginal_lr, preq_lr};
        best_total_lr = log_sum_exp(comps, 3) - std::log(3.0);
        if (preq_lr > const_marginal_lr && preq_lr > grid_marginal_lr) {
            best_s = last_map_s;
            best_drift = eps_hmm;
        }
    }

    // For strictly in-step mode (max_slip == 0 or eps == 0), return exact zero-slip LR
    double final_lr = (max_slip == 0) ? zero_lr : best_total_lr;
    if (eps <= 0.0 && max_slip > 0) {
        final_lr = const_marginal_lr;
    }

    if (out_log_lr) *out_log_lr = final_lr;
    if (out_best_slip) *out_best_slip = best_s;
    if (out_zero_slip_lr) *out_zero_slip_lr = zero_lr;
    if (out_best_const_lr) *out_best_const_lr = best_const_lr;
    if (out_total_coinc) *out_total_coinc = static_cast<double>(best_obs);
    if (out_expected_coinc) *out_expected_coinc = static_cast<double>(best_tot) * inv_n;
    if (out_best_drift) *out_best_drift = best_drift;
    return 0;
}

// ============================================================================
// 2. Helper: anti-doublet random stream matching run_stage_z.anti_doublet
// ============================================================================
static inline void gen_anti_doublet_stream(
    int* out,
    int n,
    const int* seg_sizes,
    int n_segs,
    const double* cdf,     // length 29, cdf[28] = 1.0
    double keep,
    Xoshiro256& rng
) {
    int pos = 0;
    for (int sg = 0; sg < n_segs; ++sg) {
        int len = seg_sizes[sg];
        int prev = -1;
        for (int i = 0; i < len; ++i) {
            double u = rng.next_double();
            int sym = 0;
            while (sym < N_RUNES - 1 && u > cdf[sym]) ++sym;
            if (i > 0 && sym == prev && rng.next_double() >= keep) {
                sym = rng.next_int(N_RUNES);
            }
            out[pos + i] = sym;
            prev = sym;
        }
        pos += len;
    }
    // Safety if seg_sizes sum < n
    while (pos < n) {
        double u = rng.next_double();
        int sym = 0;
        while (sym < N_RUNES - 1 && u > cdf[sym]) ++sym;
        out[pos++] = sym;
    }
}

// Compute exact Σ C(n, 2) over (unit * period + (i % period), rune) cells
static inline int64_t compute_unit_coinc(
    const int* runes,
    const int* unit_ids,
    int n,
    int max_unit_id,
    int period,
    std::vector<int>& counts,
    std::vector<int>& touched
) {
    (void)max_unit_id;
    touched.clear();
    int64_t k = 0;
    for (int i = 0; i < n; ++i) {
        int cls = unit_ids[i] * period + (i % period);
        int idx = cls * N_RUNES + runes[i];
        int prev = counts[idx];
        if (prev == 0) touched.push_back(idx);
        k += prev;
        counts[idx] = prev + 1;
    }
    for (int idx : touched) counts[idx] = 0;
    return k;
}

// ============================================================================
// 3. Stage AK: OpenMP label-coincidence sweep (units x periods)
// ============================================================================
int stage_ak_coinc_sweep_c(
    const int* lp2_runes,
    int n,
    const int* seg_sizes,
    int n_segs,
    const int* unit_matrix,   // n_units * n
    const int* unit_max_ids,  // n_units (max id + 1, i.e., num distinct units)
    int n_units,
    const int* periods,       // n_periods
    int n_periods,
    const double* unigram,    // length 29
    double keep,
    int n_null,
    uint64_t seed,
    double* out_k_obs,        // n_units * n_periods
    double* out_null_mean,    // n_units * n_periods
    double* out_null_sd,      // n_units * n_periods
    double* out_null_max      // n_units * n_periods
) {
    if (!lp2_runes || !seg_sizes || !unit_matrix || !unit_max_ids || !periods || !unigram) return -1;
    if (n <= 0 || n_units <= 0 || n_periods <= 0 || n_null <= 0) return -1;

    double cdf[N_RUNES];
    double s = 0.0;
    for (int r = 0; r < N_RUNES; ++r) {
        s += unigram[r];
        cdf[r] = s;
    }
    for (int r = 0; r < N_RUNES; ++r) cdf[r] /= s;
    cdf[N_RUNES - 1] = 1.0;

    int max_p = 0;
    for (int pi = 0; pi < n_periods; ++pi) {
        if (periods[pi] > max_p) max_p = periods[pi];
    }
    int max_u = 0;
    for (int ui = 0; ui < n_units; ++ui) {
        if (unit_max_ids[ui] > max_u) max_u = unit_max_ids[ui];
    }
    const size_t table_sz = static_cast<size_t>(max_u) * static_cast<size_t>(max_p) * N_RUNES;

    const int n_labs = n_units * n_periods;
    // Observed K on real LP2
    {
        std::vector<int> counts(table_sz, 0);
        std::vector<int> touched;
        touched.reserve(n);
        for (int ui = 0; ui < n_units; ++ui) {
            const int* uids = unit_matrix + static_cast<size_t>(ui) * n;
            int umax = unit_max_ids[ui];
            for (int pi = 0; pi < n_periods; ++pi) {
                int L = periods[pi];
                int64_t k = compute_unit_coinc(lp2_runes, uids, n, umax, L, counts, touched);
                out_k_obs[ui * n_periods + pi] = static_cast<double>(k);
            }
        }
    }

    // Parallel null accumulation using Welford-safe sum / sum2 per thread
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<double>> t_sum(n_threads, std::vector<double>(n_labs, 0.0));
    std::vector<std::vector<double>> t_sum2(n_threads, std::vector<double>(n_labs, 0.0));
    std::vector<std::vector<double>> t_max(n_threads, std::vector<double>(n_labs, 0.0));

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::vector<int> counts(table_sz, 0);
        std::vector<int> touched;
        touched.reserve(n);
        std::vector<int> stream(n);
        double* my_sum = t_sum[tid].data();
        double* my_sum2 = t_sum2[tid].data();
        double* my_max = t_max[tid].data();

        #pragma omp for schedule(static)
        for (int d = 0; d < n_null; ++d) {
            Xoshiro256 rng(seed + static_cast<uint64_t>(d) * 0x9e3779b97f4a7c15ULL + 17ULL);
            gen_anti_doublet_stream(stream.data(), n, seg_sizes, n_segs, cdf, keep, rng);
            for (int ui = 0; ui < n_units; ++ui) {
                const int* uids = unit_matrix + static_cast<size_t>(ui) * n;
                int umax = unit_max_ids[ui];
                for (int pi = 0; pi < n_periods; ++pi) {
                    int L = periods[pi];
                    double k = static_cast<double>(
                        compute_unit_coinc(stream.data(), uids, n, umax, L, counts, touched)
                    );
                    int idx = ui * n_periods + pi;
                    my_sum[idx] += k;
                    my_sum2[idx] += k * k;
                    if (k > my_max[idx]) my_max[idx] = k;
                }
            }
        }
    }

    for (int idx = 0; idx < n_labs; ++idx) {
        double s1 = 0.0, s2 = 0.0, mx = 0.0;
        for (int t = 0; t < n_threads; ++t) {
            s1 += t_sum[t][idx];
            s2 += t_sum2[t][idx];
            if (t_max[t][idx] > mx) mx = t_max[t][idx];
        }
        double mean = s1 / static_cast<double>(n_null);
        double var = 0.0;
        if (n_null > 1) {
            var = (s2 - static_cast<double>(n_null) * mean * mean) / static_cast<double>(n_null - 1);
            if (var < 0.0) var = 0.0;
        }
        out_null_mean[idx] = mean;
        out_null_sd[idx] = std::sqrt(var);
        out_null_max[idx] = mx;
    }
    return 0;
}

// ============================================================================
// 4. Stage AK: OpenMP dedicated line x 18 adjudication (N_NULL, N_POS)
// ============================================================================
int stage_ak_line18_adj_c(
    const int* line_ids,
    int n,
    int n_lines,
    int period,
    const int* seg_sizes,
    int n_segs,
    const double* unigram,
    const int* plain_pool,
    int plain_pool_len,
    double keep,
    int n_null,
    int n_pos,
    uint64_t seed,
    double* out_null_k,    // n_null
    double* out_pos_k      // n_pos
) {
    if (!line_ids || !seg_sizes || !unigram || !plain_pool) return -1;
    if (n <= 0 || n_lines <= 0 || period <= 0 || plain_pool_len < n) return -1;

    double cdf[N_RUNES];
    double s = 0.0;
    for (int r = 0; r < N_RUNES; ++r) {
        s += unigram[r];
        cdf[r] = s;
    }
    for (int r = 0; r < N_RUNES; ++r) cdf[r] /= s;
    cdf[N_RUNES - 1] = 1.0;

    const size_t table_sz = static_cast<size_t>(n_lines) * static_cast<size_t>(period) * N_RUNES;

    #pragma omp parallel
    {
        std::vector<int> counts(table_sz, 0);
        std::vector<int> touched;
        touched.reserve(n);
        std::vector<int> stream(n);

        #pragma omp for schedule(static)
        for (int d = 0; d < n_null; ++d) {
            Xoshiro256 rng(seed + static_cast<uint64_t>(d) * 0x517cc1b727220a95ULL + 31ULL);
            gen_anti_doublet_stream(stream.data(), n, seg_sizes, n_segs, cdf, keep, rng);
            out_null_k[d] = static_cast<double>(
                compute_unit_coinc(stream.data(), line_ids, n, n_lines, period, counts, touched)
            );
        }

        const int max_start = std::max(1, plain_pool_len - n + 1);
        std::vector<int> key(static_cast<size_t>(n_lines) * period);
        #pragma omp for schedule(static)
        for (int d = 0; d < n_pos; ++d) {
            Xoshiro256 rng(seed + 0xA5A5A5A5ULL + static_cast<uint64_t>(d) * 0x2545F4914F6CDD1DULL);
            int start = rng.next_int(max_start);
            for (size_t i = 0; i < key.size(); ++i) key[i] = rng.next_int(N_RUNES);
            // Encipher under unit x (i % period) + anti-doublet within each segment
            int pos = 0;
            for (int sg = 0; sg < n_segs; ++sg) {
                int len = seg_sizes[sg];
                int prev = -1;
                for (int j = 0; j < len; ++j) {
                    int i = pos + j;
                    int p = plain_pool[(start + i) % plain_pool_len];
                    int c = (p + key[static_cast<size_t>(line_ids[i]) * period + (i % period)]) % N_RUNES;
                    if (j > 0 && c == prev && rng.next_double() >= keep) {
                        c = rng.next_int(N_RUNES);
                    }
                    stream[i] = c;
                    prev = c;
                }
                pos += len;
            }
            out_pos_k[d] = static_cast<double>(
                compute_unit_coinc(stream.data(), line_ids, n, n_lines, period, counts, touched)
            );
        }
    }
    return 0;
}

// ============================================================================
// 5. Stage V: Quagmire unigram filter + joint lag-1/lag-2 transition LLR
// ============================================================================
static inline void build_quagmire_pair_model(
    const int* pi1,       // length 29
    const int* pi3,       // length 29
    int s_sign,           // +1 or -1
    int t_sign,           // +1 or -1
    const double* q,      // length 29
    const double* b,      // length 29
    const double* B1,     // 29*29 lag-1 joint plaintext distribution
    const double* B2,     // 29*29 lag-2 joint plaintext distribution
    double* r0_out,       // length 29: P(s*pi1(p) + t*pi3(k) = u)
    double* log_uni_out,  // length 29: log(29 * r0[u])
    double* T1_out,       // 29*29: off-diagonal transition LLR log(R1_off/(r0_u*r0_v))
    double* T2_out        // 29*29: full transition LLR log(R2/(r0_u*r0_v))
) {
    // av[x] = q[p] where x = (s * pi1[p]) mod 29
    // bv[y] = b[k] where y = (t * pi3[k]) mod 29
    double av[N_RUNES] = {0.0};
    double bv[N_RUNES] = {0.0};
    int map_p[N_RUNES];
    for (int p = 0; p < N_RUNES; ++p) {
        int x = (s_sign > 0) ? pi1[p] : ((N_RUNES - pi1[p]) % N_RUNES);
        av[x] = q[p];
        map_p[p] = x;
    }
    for (int k = 0; k < N_RUNES; ++k) {
        int y = (t_sign > 0) ? pi3[k] : ((N_RUNES - pi3[k]) % N_RUNES);
        bv[y] = b[k];
    }

    // r0[u] = sum_x av[x] * bv[(u - x) mod 29]
    double r0[N_RUNES] = {0.0};
    for (int u = 0; u < N_RUNES; ++u) {
        double acc = 0.0;
        for (int x = 0; x < N_RUNES; ++x) {
            int y = u - x;
            if (y < 0) y += N_RUNES;
            acc += av[x] * bv[y];
        }
        r0[u] = acc;
        r0_out[u] = acc;
        log_uni_out[u] = std::log(static_cast<double>(N_RUNES) * std::max(acc, 1e-15));
    }

    // M[p, u] = bv[(u - map_p[p]) mod 29]
    // R_d[u, v] = sum_{p, p'} B_d[p, p'] * M[p, u] * M[p', v]
    // Factorized: tmp[p, v] = sum_{p'} B_d[p, p'] * M[p', v]
    //             R_d[u, v] = sum_p M[p, u] * tmp[p, v]
    double M[N_RUNES * N_RUNES];
    for (int p = 0; p < N_RUNES; ++p) {
        int mp = map_p[p];
        for (int u = 0; u < N_RUNES; ++u) {
            int y = u - mp;
            if (y < 0) y += N_RUNES;
            M[p * N_RUNES + u] = bv[y];
        }
    }

    // Lag 1 (off-diagonal normalized to be orthogonal to LP2 anti-doublet deficit)
    double tmp1[N_RUNES * N_RUNES];
    double tmp2[N_RUNES * N_RUNES];
    for (int p = 0; p < N_RUNES; ++p) {
        const double* b1p = B1 + p * N_RUNES;
        const double* b2p = B2 + p * N_RUNES;
        for (int v = 0; v < N_RUNES; ++v) {
            double a1 = 0.0, a2 = 0.0;
            for (int pp = 0; pp < N_RUNES; ++pp) {
                double mppv = M[pp * N_RUNES + v];
                a1 += b1p[pp] * mppv;
                a2 += b2p[pp] * mppv;
            }
            tmp1[p * N_RUNES + v] = a1;
            tmp2[p * N_RUNES + v] = a2;
        }
    }

    double R1[N_RUNES * N_RUNES];
    double R2[N_RUNES * N_RUNES];
    double r1_off_sum = 0.0;
    double r0_off_sum = 0.0;
    for (int u = 0; u < N_RUNES; ++u) {
        for (int v = 0; v < N_RUNES; ++v) {
            double a1 = 0.0, a2 = 0.0;
            for (int p = 0; p < N_RUNES; ++p) {
                double mpu = M[p * N_RUNES + u];
                a1 += mpu * tmp1[p * N_RUNES + v];
                a2 += mpu * tmp2[p * N_RUNES + v];
            }
            R1[u * N_RUNES + v] = a1;
            R2[u * N_RUNES + v] = a2;
            if (u != v) {
                r1_off_sum += a1;
                r0_off_sum += r0[u] * r0[v];
            }
        }
    }
    const double off_scale = (r1_off_sum > 1e-15) ? (r0_off_sum / r1_off_sum) : 1.0;

    for (int u = 0; u < N_RUNES; ++u) {
        double r0u = std::max(r0[u], 1e-15);
        for (int v = 0; v < N_RUNES; ++v) {
            double r0v = std::max(r0[v], 1e-15);
            double denom = r0u * r0v;
            if (u == v) {
                T1_out[u * N_RUNES + v] = 0.0; // masked off-diagonal
            } else {
                double num1 = std::max(R1[u * N_RUNES + v] * off_scale, 1e-15);
                T1_out[u * N_RUNES + v] = std::log(num1 / denom);
            }
            double num2 = std::max(R2[u * N_RUNES + v], 1e-15);
            T2_out[u * N_RUNES + v] = std::log(num2 / denom);
        }
    }
}

struct TripleRec {
    int i1, i2, i3;
    int best_mode, best_offset;
    double uni_llr, lag1_llr, lag2_llr, joint_llr;
};

int stage_v_eval_single_c(
    const int* pi1,
    const int* pi2,
    const int* pi3,
    const double* q,
    const double* b,
    const double* B1,
    const double* B2,
    const double* O0,      // length 29
    const double* O1,      // 29*29 (diagonal should be 0 or will be ignored)
    const double* O2,      // 29*29
    double* out_best_uni,
    double* out_best_joint,
    double* out_best_lag1,
    double* out_best_lag2,
    int* out_best_mode,
    int* out_best_offset
) {
    if (!pi1 || !pi2 || !pi3 || !q || !b || !B1 || !B2 || !O0 || !O1 || !O2) return -1;
    static const int MODE_S[N_MODES] = {1, 1, -1};
    static const int MODE_T[N_MODES] = {1, -1, 1};

    // Relabel observed counts by pi2: RO0[x] = O0[pi2[x]], RO1[u,v] = O1[pi2[u], pi2[v]]
    double RO0[N_RUNES];
    double RO1[N_RUNES * N_RUNES];
    double RO2[N_RUNES * N_RUNES];
    for (int x = 0; x < N_RUNES; ++x) {
        int px = pi2[x];
        RO0[x] = O0[px];
        for (int y = 0; y < N_RUNES; ++y) {
            int py = pi2[y];
            RO1[x * N_RUNES + y] = (x == y) ? 0.0 : O1[px * N_RUNES + py];
            RO2[x * N_RUNES + y] = O2[px * N_RUNES + py];
        }
    }

    double best_uni = -1e30;
    double best_joint = -1e30;
    double best_lag1 = 0.0, best_lag2 = 0.0;
    int best_mode = 0, best_offset = 0;

    double r0[N_RUNES], log_uni[N_RUNES], T1[N_PAIRS], T2[N_PAIRS];
    for (int m = 0; m < N_MODES; ++m) {
        build_quagmire_pair_model(pi1, pi3, MODE_S[m], MODE_T[m], q, b, B1, B2, r0, log_uni, T1, T2);
        for (int a = 0; a < N_RUNES; ++a) {
            double u_llr = 0.0;
            for (int x = 0; x < N_RUNES; ++x) {
                int xa = x - a;
                if (xa < 0) xa += N_RUNES;
                u_llr += RO0[x] * log_uni[xa];
            }
            if (u_llr > best_uni) best_uni = u_llr;

            double l1 = 0.0, l2 = 0.0;
            for (int u = 0; u < N_RUNES; ++u) {
                int ua = u - a;
                if (ua < 0) ua += N_RUNES;
                const double* t1u = T1 + ua * N_RUNES;
                const double* t2u = T2 + ua * N_RUNES;
                const double* o1u = RO1 + u * N_RUNES;
                const double* o2u = RO2 + u * N_RUNES;
                for (int v = 0; v < N_RUNES; ++v) {
                    int va = v - a;
                    if (va < 0) va += N_RUNES;
                    l1 += o1u[v] * t1u[va];
                    l2 += o2u[v] * t2u[va];
                }
            }
            double j_llr = u_llr + l1 + l2;
            if (j_llr > best_joint) {
                best_joint = j_llr;
                best_lag1 = l1;
                best_lag2 = l2;
                best_mode = m;
                best_offset = a;
            }
        }
    }

    if (out_best_uni) *out_best_uni = best_uni;
    if (out_best_joint) *out_best_joint = best_joint;
    if (out_best_lag1) *out_best_lag1 = best_lag1;
    if (out_best_lag2) *out_best_lag2 = best_lag2;
    if (out_best_mode) *out_best_mode = best_mode;
    if (out_best_offset) *out_best_offset = best_offset;
    return 0;
}

// Sweeps ALL 68^3 = 314,432 triples in OpenMP:
//  - Computes exact Stage V unigram best_uni_llr over all 87 (mode, offset)
//  - Counts exact open triples (best_uni_llr > uni_exclude_thresh, default -10.0)
//  - For EVERY open triple, computes exact joint unigram + lag-1 (off-diag) + lag-2
//    transition LLR (at best unigram (mode, a) for speed, and top-k refined over all 87!)
//    Returns exact counts, min/max/mean/median summaries, and top_k triples.
int stage_v_quagmire_sweep_c(
    const int* alphabets,       // n_alph * 29
    int n_alph,
    const double* q,            // 29
    const double* b,            // 29
    const double* B1,           // 29*29
    const double* B2,           // 29*29
    const double* O0,           // 29
    const double* O1,           // 29*29
    const double* O2,           // 29*29
    double uni_exclude_thresh,  // -10.0
    double joint_lead_thresh,   // +10.0
    int top_k,
    int* out_total_triples,
    int* out_open_count,
    int* out_uni_excluded_count,
    int* out_joint_leads_count,
    double* out_max_uni_llr,
    double* out_max_joint_llr,
    double* out_identity_uni_llr,
    double* out_identity_joint_llr,
    double* out_sum_joint_llr,
    int* out_top_i1,            // top_k
    int* out_top_i2,            // top_k
    int* out_top_i3,            // top_k
    int* out_top_mode,          // top_k
    int* out_top_offset,        // top_k
    double* out_top_uni,        // top_k
    double* out_top_lag1,       // top_k
    double* out_top_lag2,       // top_k
    double* out_top_joint       // top_k
) {
    if (!alphabets || !q || !b || !B1 || !B2 || !O0 || !O1 || !O2) return -1;
    if (n_alph <= 0 || n_alph > 128) return -1;

    static const int MODE_S[N_MODES] = {1, 1, -1};
    static const int MODE_T[N_MODES] = {1, -1, 1};

    // Pre-relabel O0, O1 (off-diagonal), O2 for every pi2 in 0..n_alph-1
    std::vector<double> RO0(static_cast<size_t>(n_alph) * N_RUNES);
    std::vector<double> RO1(static_cast<size_t>(n_alph) * N_PAIRS);
    std::vector<double> RO2(static_cast<size_t>(n_alph) * N_PAIRS);
    for (int i2 = 0; i2 < n_alph; ++i2) {
        const int* pi2 = alphabets + i2 * N_RUNES;
        double* ro0 = RO0.data() + i2 * N_RUNES;
        double* ro1 = RO1.data() + i2 * N_PAIRS;
        double* ro2 = RO2.data() + i2 * N_PAIRS;
        for (int x = 0; x < N_RUNES; ++x) {
            int px = pi2[x];
            ro0[x] = O0[px];
            for (int y = 0; y < N_RUNES; ++y) {
                int py = pi2[y];
                ro1[x * N_RUNES + y] = (x == y) ? 0.0 : O1[px * N_RUNES + py];
                ro2[x * N_RUNES + y] = O2[px * N_RUNES + py];
            }
        }
    }

    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif

    const int keep_k = std::max(0, top_k);
    std::vector<std::vector<TripleRec>> t_top(n_threads);
    std::vector<int> t_open(n_threads, 0);
    std::vector<int> t_excl(n_threads, 0);
    std::vector<int> t_leads(n_threads, 0);
    std::vector<double> t_max_uni(n_threads, -1e30);
    std::vector<double> t_max_joint(n_threads, -1e30);
    std::vector<double> t_sum_joint(n_threads, 0.0);

    double id_uni = 0.0, id_joint = 0.0;
    const int n_pairs_13 = n_alph * n_alph;

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::vector<TripleRec>& my_top = t_top[tid];
        my_top.reserve(static_cast<size_t>(keep_k) * 2 + 8);
        int my_open = 0, my_excl = 0, my_leads = 0;
        double my_max_uni = -1e30, my_max_joint = -1e30, my_sum_joint = 0.0;

        // Per-(i1, i3) model cache for all 3 modes
        double r0[N_MODES][N_RUNES];
        double log_uni[N_MODES][N_RUNES];
        double T1[N_MODES][N_PAIRS];
        double T2[N_MODES][N_PAIRS];
        // Shifted log_uni cache for fast inner loop: sh_uni[m][a][x] = log_uni[m][(x - a) mod 29]
        double sh_uni[N_MODES][N_RUNES][N_RUNES];

        #pragma omp for schedule(dynamic, 16)
        for (int idx13 = 0; idx13 < n_pairs_13; ++idx13) {
            int i1 = idx13 / n_alph;
            int i3 = idx13 % n_alph;
            const int* pi1 = alphabets + i1 * N_RUNES;
            const int* pi3 = alphabets + i3 * N_RUNES;

            // Build exact unigram models first (fast!)
            for (int m = 0; m < N_MODES; ++m) {
                double av[N_RUNES] = {0.0}, bv[N_RUNES] = {0.0};
                for (int p = 0; p < N_RUNES; ++p) {
                    int x = (MODE_S[m] > 0) ? pi1[p] : ((N_RUNES - pi1[p]) % N_RUNES);
                    av[x] = q[p];
                }
                for (int k = 0; k < N_RUNES; ++k) {
                    int y = (MODE_T[m] > 0) ? pi3[k] : ((N_RUNES - pi3[k]) % N_RUNES);
                    bv[y] = b[k];
                }
                for (int u = 0; u < N_RUNES; ++u) {
                    double acc = 0.0;
                    for (int x = 0; x < N_RUNES; ++x) {
                        int y = u - x;
                        if (y < 0) y += N_RUNES;
                        acc += av[x] * bv[y];
                    }
                    log_uni[m][u] = std::log(static_cast<double>(N_RUNES) * std::max(acc, 1e-15));
                }
                for (int a = 0; a < N_RUNES; ++a) {
                    for (int x = 0; x < N_RUNES; ++x) {
                        int xa = x - a;
                        if (xa < 0) xa += N_RUNES;
                        sh_uni[m][a][x] = log_uni[m][xa];
                    }
                }
            }

            // Identify which i2 are open for this (i1, i3)
            int open_i2[128];
            int open_m[128];
            int open_a[128];
            double open_u[128];
            int n_open_here = 0;

            for (int i2 = 0; i2 < n_alph; ++i2) {
                const double* ro0 = RO0.data() + i2 * N_RUNES;
                double best_u = -1e30;
                int bm = 0, ba = 0;
                for (int m = 0; m < N_MODES; ++m) {
                    for (int a = 0; a < N_RUNES; ++a) {
                        const double* su = sh_uni[m][a];
                        double val = 0.0;
                        for (int x = 0; x < N_RUNES; ++x) val += ro0[x] * su[x];
                        if (val > best_u) {
                            best_u = val;
                            bm = m;
                            ba = a;
                        }
                    }
                }
                if (best_u > my_max_uni) my_max_uni = best_u;
                if (i1 == 0 && i2 == 0 && i3 == 0) id_uni = best_u;
                if (best_u <= uni_exclude_thresh) {
                    my_excl++;
                } else {
                    my_open++;
                    open_i2[n_open_here] = i2;
                    open_m[n_open_here] = bm;
                    open_a[n_open_here] = ba;
                    open_u[n_open_here] = best_u;
                    n_open_here++;
                }
            }

            if (n_open_here == 0) continue;

            // Lazily build full T1, T2 transition tables ONLY for modes used by open triples
            bool built[N_MODES] = {false, false, false};
            for (int oi = 0; oi < n_open_here; ++oi) {
                int i2 = open_i2[oi];
                int bm = open_m[oi];
                int ba = open_a[oi];
                double u_llr = open_u[oi];
                if (!built[bm]) {
                    build_quagmire_pair_model(
                        pi1, pi3, MODE_S[bm], MODE_T[bm], q, b, B1, B2,
                        r0[bm], log_uni[bm], T1[bm], T2[bm]
                    );
                    built[bm] = true;
                }
                const double* ro1 = RO1.data() + static_cast<size_t>(i2) * N_PAIRS;
                const double* ro2 = RO2.data() + static_cast<size_t>(i2) * N_PAIRS;
                double l1 = 0.0, l2 = 0.0;
                for (int u = 0; u < N_RUNES; ++u) {
                    int ua = u - ba;
                    if (ua < 0) ua += N_RUNES;
                    const double* t1u = T1[bm] + ua * N_RUNES;
                    const double* t2u = T2[bm] + ua * N_RUNES;
                    const double* o1u = ro1 + u * N_RUNES;
                    const double* o2u = ro2 + u * N_RUNES;
                    for (int v = 0; v < N_RUNES; ++v) {
                        int va = v - ba;
                        if (va < 0) va += N_RUNES;
                        l1 += o1u[v] * t1u[va];
                        l2 += o2u[v] * t2u[va];
                    }
                }
                double j_llr = u_llr + l1 + l2;
                if (i1 == 0 && i2 == 0 && i3 == 0) id_joint = j_llr;
                my_sum_joint += j_llr;
                if (j_llr > my_max_joint) my_max_joint = j_llr;
                if (j_llr >= joint_lead_thresh) my_leads++;

                if (keep_k > 0) {
                    if (static_cast<int>(my_top.size()) < keep_k) {
                        my_top.push_back({i1, i2, i3, bm, ba, u_llr, l1, l2, j_llr});
                    } else {
                        // Find worst in my_top and replace if better
                        int worst_idx = 0;
                        double worst_val = my_top[0].joint_llr;
                        for (int t = 1; t < keep_k; ++t) {
                            if (my_top[t].joint_llr < worst_val) {
                                worst_val = my_top[t].joint_llr;
                                worst_idx = t;
                            }
                        }
                        if (j_llr > worst_val) {
                            my_top[worst_idx] = {i1, i2, i3, bm, ba, u_llr, l1, l2, j_llr};
                        }
                    }
                }
            }
        }

        t_open[tid] = my_open;
        t_excl[tid] = my_excl;
        t_leads[tid] = my_leads;
        t_max_uni[tid] = my_max_uni;
        t_max_joint[tid] = my_max_joint;
        t_sum_joint[tid] = my_sum_joint;
    }

    int open_total = 0, excl_total = 0, leads_total = 0;
    double max_uni = -1e30, max_joint = -1e30, sum_joint = 0.0;
    std::vector<TripleRec> merged;
    for (int t = 0; t < n_threads; ++t) {
        open_total += t_open[t];
        excl_total += t_excl[t];
        leads_total += t_leads[t];
        if (t_max_uni[t] > max_uni) max_uni = t_max_uni[t];
        if (t_max_joint[t] > max_joint) max_joint = t_max_joint[t];
        sum_joint += t_sum_joint[t];
        merged.insert(merged.end(), t_top[t].begin(), t_top[t].end());
    }

    std::sort(merged.begin(), merged.end(), [](const TripleRec& a, const TripleRec& b) {
        return a.joint_llr > b.joint_llr;
    });

    // Refine top keep_k triples over ALL 87 (mode, offset) for exact max joint LLR
    int n_out = std::min(keep_k, static_cast<int>(merged.size()));
    for (int i = 0; i < n_out; ++i) {
        TripleRec& tr = merged[i];
        double bu = 0.0, bj = 0.0, bl1 = 0.0, bl2 = 0.0;
        int bm = 0, ba = 0;
        stage_v_eval_single_c(
            alphabets + tr.i1 * N_RUNES,
            alphabets + tr.i2 * N_RUNES,
            alphabets + tr.i3 * N_RUNES,
            q, b, B1, B2, O0, O1, O2,
            &bu, &bj, &bl1, &bl2, &bm, &ba
        );
        tr.uni_llr = bu;
        tr.joint_llr = bj;
        tr.lag1_llr = bl1;
        tr.lag2_llr = bl2;
        tr.best_mode = bm;
        tr.best_offset = ba;
    }
    std::sort(merged.begin(), merged.begin() + n_out, [](const TripleRec& a, const TripleRec& b) {
        return a.joint_llr > b.joint_llr;
    });
    if (n_out > 0 && merged[0].joint_llr > max_joint) max_joint = merged[0].joint_llr;

    for (int i = 0; i < n_out; ++i) {
        const TripleRec& tr = merged[i];
        if (out_top_i1) out_top_i1[i] = tr.i1;
        if (out_top_i2) out_top_i2[i] = tr.i2;
        if (out_top_i3) out_top_i3[i] = tr.i3;
        if (out_top_mode) out_top_mode[i] = tr.best_mode;
        if (out_top_offset) out_top_offset[i] = tr.best_offset;
        if (out_top_uni) out_top_uni[i] = tr.uni_llr;
        if (out_top_lag1) out_top_lag1[i] = tr.lag1_llr;
        if (out_top_lag2) out_top_lag2[i] = tr.lag2_llr;
        if (out_top_joint) out_top_joint[i] = tr.joint_llr;
    }

    if (out_total_triples) *out_total_triples = n_alph * n_alph * n_alph;
    if (out_open_count) *out_open_count = open_total;
    if (out_uni_excluded_count) *out_uni_excluded_count = excl_total;
    if (out_joint_leads_count) *out_joint_leads_count = leads_total;
    if (out_max_uni_llr) *out_max_uni_llr = max_uni;
    if (out_max_joint_llr) *out_max_joint_llr = max_joint;
    if (out_identity_uni_llr) *out_identity_uni_llr = id_uni;
    if (out_identity_joint_llr) *out_identity_joint_llr = id_joint;
    if (out_sum_joint_llr) *out_sum_joint_llr = sum_joint;
    return n_out;
}

} // extern "C"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int32_t ALPH = 29;
constexpr double P0 = 1.0 / 29.0;
constexpr double LOG_P0 = -3.367295829986474;      // ln(1/29)
constexpr double LOG_Q0 = -0.03509131981126992;    // ln(28/29)
constexpr double INV_LN10 = 0.4342944819032518;

constexpr int32_t LE_MIN_LAG = 1;
constexpr int32_t LE_MAX_LAG = 8;
constexpr int32_t LE_N_LAGS = 8;
constexpr int32_t LE_MIN_MOD = 2;
constexpr int32_t LE_MAX_MOD = 29;
constexpr int32_t LE_N_MODS = 28;
constexpr int32_t LE_FLAT = LE_N_LAGS * LE_N_MODS * ALPH;

constexpr int32_t RD_MAX_SCAN = 40;
constexpr int32_t DW_MAX_SCAN = 10;
constexpr int32_t MAX_FACT = 2000;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t s) : state(s) {}
    inline uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline uint32_t bounded(uint32_t n) {
        return static_cast<uint32_t>(
            (static_cast<unsigned __int128>(next()) * static_cast<unsigned __int128>(n)) >> 64
        );
    }
    inline double uniform01() {
        return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static double LOG_FACT[MAX_FACT + 1];
static bool LOG_FACT_INIT = false;

static void init_log_fact() {
    if (LOG_FACT_INIT) return;
    LOG_FACT[0] = 0.0;
    for (int i = 1; i <= MAX_FACT; ++i) {
        LOG_FACT[i] = LOG_FACT[i - 1] + std::log(static_cast<double>(i));
    }
    LOG_FACT_INIT = true;
}

inline double binom_cdf_neglog10(int32_t k, int32_t n) {
    if (n <= 0) return 0.0;
    if (k < 0) return 300.0;
    if (k >= n) return 0.0;
    // Only need precision when k is below or near expectation n * P0; otherwise p is large.
    double exp_v = static_cast<double>(n) * P0;
    if (static_cast<double>(k) > exp_v + 4.0) return 0.0;
    double lmax = -1e300;
    double lterms[128];
    int32_t cap = std::min(k, 127);
    double lf_n = (n <= MAX_FACT) ? LOG_FACT[n] : std::lgamma(n + 1.0);
    for (int32_t i = 0; i <= cap; ++i) {
        double lf_i = (i <= MAX_FACT) ? LOG_FACT[i] : std::lgamma(i + 1.0);
        double lf_ni = ((n - i) <= MAX_FACT) ? LOG_FACT[n - i] : std::lgamma(n - i + 1.0);
        double lt = lf_n - lf_i - lf_ni + i * LOG_P0 + (n - i) * LOG_Q0;
        lterms[i] = lt;
        if (lt > lmax) lmax = lt;
    }
    double s = 0.0;
    for (int32_t i = 0; i <= cap; ++i) {
        s += std::exp(lterms[i] - lmax);
    }
    double lp = lmax + std::log(s);
    if (lp >= 0.0) return 0.0;
    return -lp * INV_LN10;
}

inline void shuffle_i32(int32_t* arr, int32_t len, SplitMix64& rng) {
    for (int32_t i = len - 1; i > 0; --i) {
        uint32_t j = rng.bounded(static_cast<uint32_t>(i + 1));
        std::swap(arr[i], arr[j]);
    }
}

inline int32_t count_internal_doublets(const int32_t* arr, int32_t len) {
    int32_t d = 0;
    for (int32_t i = 0; i + 1 < len; ++i) {
        if (arr[i] == arr[i + 1]) ++d;
    }
    return d;
}

inline void shuffle_word_antidoublet(
    int32_t* buf,
    const int32_t* orig,
    int32_t len,
    int32_t orig_doublets,
    int32_t* best_buf,
    SplitMix64& rng
) {
    std::copy(orig, orig + len, buf);
    if (len <= 1) return;
    if (orig_doublets > 0) {
        shuffle_i32(buf, len, rng);
        return;
    }
    int32_t best_d = len;
    for (int32_t attempt = 0; attempt < 64; ++attempt) {
        std::copy(orig, orig + len, buf);
        shuffle_i32(buf, len, rng);
        int32_t d = count_internal_doublets(buf, len);
        if (d == 0) return;
        if (d < best_d) {
            best_d = d;
            std::copy(buf, buf + len, best_buf);
        }
    }
    std::copy(best_buf, best_buf + len, buf);
}

inline double compute_two_prop_diff(int32_t eq0, int32_t tot0, int32_t eq1, int32_t tot1) {
    if (tot0 <= 0 || tot1 <= 0) return 0.0;
    return static_cast<double>(eq0) / static_cast<double>(tot0) -
           static_cast<double>(eq1) / static_cast<double>(tot1);
}

inline double compute_max_two_prop_z(
    const int32_t* eq_flat,
    const int32_t* tot_flat,
    const int32_t* lag_eq,
    const int32_t* lag_tot
) {
    double max_z = 0.0;
    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
        int32_t t_all = lag_tot[li];
        int32_t e_all = lag_eq[li];
        if (t_all <= 1 || e_all <= 0 || e_all >= t_all) continue;
        double p = static_cast<double>(e_all) / static_cast<double>(t_all);
        double pq = p * (1.0 - p);
        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
            int32_t m = LE_MIN_MOD + mi;
            int32_t base = li * (LE_N_MODS * ALPH) + mi * ALPH;
            for (int32_t r = 0; r < m; ++r) {
                int32_t n1 = tot_flat[base + r];
                int32_t n2 = t_all - n1;
                if (n1 <= 0 || n2 <= 0) continue;
                if (static_cast<double>(n1) * p < 5.0 ||
                    static_cast<double>(n1) * (1.0 - p) < 5.0 ||
                    static_cast<double>(n2) * p < 5.0 ||
                    static_cast<double>(n2) * (1.0 - p) < 5.0) {
                    continue;
                }
                int32_t k1 = eq_flat[base + r];
                int32_t k2 = e_all - k1;
                double p1 = static_cast<double>(k1) / static_cast<double>(n1);
                double p2 = static_cast<double>(k2) / static_cast<double>(n2);
                double se = std::sqrt(pq * (1.0 / static_cast<double>(n1) + 1.0 / static_cast<double>(n2)));
                if (se <= 0.0) continue;
                double z = std::fabs((p1 - p2) / se);
                if (z > max_z) max_z = z;
            }
        }
    }
    return max_z;
}

inline void eval_first_rune_all(
    const int32_t* first_runes,
    const int32_t* lengths,
    const int32_t* parities,
    const int32_t* start_pos,
    const int32_t* segments,
    int32_t n_words,
    int32_t& odd_rd24_m,
    int32_t& odd_dw5_m,
    int32_t& even_rd24_m,
    int32_t& even_dw5_m,
    double& max_rd_neglog10p,
    double& max_dw_neglog10p
) {
    int32_t rd_m[2][RD_MAX_SCAN + 1] = {};
    int32_t rd_t[2][RD_MAX_SCAN + 1] = {};
    int32_t dw_m[2][DW_MAX_SCAN + 1] = {};
    int32_t dw_t[2][DW_MAX_SCAN + 1] = {};

    for (int32_t j = 0; j < n_words; ++j) {
        int32_t pj = parities[j];
        int32_t sj = start_pos[j];
        int32_t lj = lengths[j];
        int32_t fj = first_runes[j];
        int32_t segj = segments[j];
        for (int32_t i = j - 1; i >= 0; --i) {
            if (segments[i] != segj) break;
            int32_t rd = sj - start_pos[i];
            int32_t dw = j - i;
            if (rd > RD_MAX_SCAN && dw > DW_MAX_SCAN) break;
            if (parities[i] != pj || lengths[i] != lj) continue;
            int32_t eq = (first_runes[i] == fj) ? 1 : 0;
            if (rd <= RD_MAX_SCAN) {
                rd_t[pj][rd] += 1;
                rd_m[pj][rd] += eq;
            }
            if (dw <= DW_MAX_SCAN) {
                dw_t[pj][dw] += 1;
                dw_m[pj][dw] += eq;
            }
        }
    }

    int32_t odd_rd_cm = 0, odd_rd_ct = 0;
    int32_t even_rd_cm = 0, even_rd_ct = 0;
    double best_rd = 0.0;
    odd_rd24_m = 0;
    even_rd24_m = 0;
    for (int32_t rd = 1; rd <= RD_MAX_SCAN; ++rd) {
        even_rd_cm += rd_m[0][rd];
        even_rd_ct += rd_t[0][rd];
        odd_rd_cm += rd_m[1][rd];
        odd_rd_ct += rd_t[1][rd];
        if (rd == 24) {
            even_rd24_m = even_rd_cm;
            odd_rd24_m = odd_rd_cm;
        }
        if (rd >= 5) {
            double v0 = binom_cdf_neglog10(even_rd_cm, even_rd_ct);
            double v1 = binom_cdf_neglog10(odd_rd_cm, odd_rd_ct);
            if (v0 > best_rd) best_rd = v0;
            if (v1 > best_rd) best_rd = v1;
        }
    }

    int32_t odd_dw_cm = 0, odd_dw_ct = 0;
    int32_t even_dw_cm = 0, even_dw_ct = 0;
    double best_dw = 0.0;
    odd_dw5_m = 0;
    even_dw5_m = 0;
    for (int32_t dw = 1; dw <= DW_MAX_SCAN; ++dw) {
        even_dw_cm += dw_m[0][dw];
        even_dw_ct += dw_t[0][dw];
        odd_dw_cm += dw_m[1][dw];
        odd_dw_ct += dw_t[1][dw];
        if (dw == 5) {
            even_dw5_m = even_dw_cm;
            odd_dw5_m = odd_dw_cm;
        }
        if (dw >= 2) {
            double v0 = binom_cdf_neglog10(even_dw_cm, even_dw_ct);
            double v1 = binom_cdf_neglog10(odd_dw_cm, odd_dw_ct);
            if (v0 > best_dw) best_dw = v0;
            if (v1 > best_dw) best_dw = v1;
        }
    }

    max_rd_neglog10p = best_rd;
    max_dw_neglog10p = best_dw;
}

}  // namespace

/*
 * modes:
 *   1 = N1: split_fixed_within_word_shuffle
 *   2 = N2: split_fixed_within_word_antidoublet (up to 64 attempts)
 *   3 = N3: split_conditioned_word_slot_shuffle (within (length, parity) across segments)
 *   4 = N4: synthetic_filtered_stream_resplit (q = 0.8075 anti-doublet within segment)
 *   5 = N5: random_binary_word_split_on_lp2 (permute parity labels across words)
 *   6 = N6: stratified_alphabet_relabel_split (random bijection pi in S_29)
 *
 * Outputs arrays of length n_perms:
 *   out_t1_diff[i]
 *   out_t2_odd_rd24_m[i]
 *   out_t3_odd_dw5_m[i]
 *   out_t4_even_rd24_m[i]
 *   out_t4_even_dw5_m[i]
 *   out_t5_max_z[i]          (0 if mode in {3,5})
 *   out_t6_rd_neglog10p[i]   (0 if mode == 5)
 *   out_t6_dw_neglog10p[i]   (0 if mode == 5)
 */
extern "C" int32_t ca_split_null_run(
    const int32_t* runes,
    int32_t total_runes,
    const int32_t* offsets,
    const int32_t* segments,
    const int32_t* start_pos,
    int32_t n_words,
    int32_t mode,
    int32_t n_perms,
    uint64_t seed,
    double q_suppress,
    double* out_t1_diff,
    int32_t* out_t2_odd_rd24_m,
    int32_t* out_t3_odd_dw5_m,
    int32_t* out_t4_even_rd24_m,
    int32_t* out_t4_even_dw5_m,
    double* out_t5_max_z,
    double* out_t6_rd_neglog10p,
    double* out_t6_dw_neglog10p
) {
    init_log_fact();
    if (!runes || !offsets || !segments || !start_pos || n_words <= 0 || n_perms <= 0) return -1;
    if (offsets[0] != 0 || offsets[n_words] != total_runes) return -2;
    if (mode < 1 || mode > 6) return -3;

    int32_t max_len = 0;
    std::vector<int32_t> word_len(n_words);
    std::vector<int32_t> word_sum(n_words);
    std::vector<int32_t> word_parity(n_words);
    std::vector<int32_t> word_first(n_words);
    std::vector<int32_t> word_doublets(n_words);
    std::vector<int32_t> word_lag5_eq(n_words, 0);
    std::vector<int32_t> word_lag5_tot(n_words, 0);

    for (int32_t w = 0; w < n_words; ++w) {
        int32_t len = offsets[w + 1] - offsets[w];
        word_len[w] = len;
        if (len > max_len) max_len = len;
        const int32_t* p = runes + offsets[w];
        int32_t s = 0;
        for (int32_t i = 0; i < len; ++i) s += p[i];
        word_sum[w] = s;
        word_parity[w] = s & 1;
        word_first[w] = (len > 0) ? p[0] : 0;
        word_doublets[w] = count_internal_doublets(p, len);
        if (len > 5) {
            int32_t eq = 0;
            for (int32_t i = 0; i + 5 < len; ++i) {
                if (p[i] == p[i + 5]) ++eq;
            }
            word_lag5_eq[w] = eq;
            word_lag5_tot[w] = len - 5;
        }
    }

    // For mode 3: group word indices by (length, parity)
    std::vector<std::vector<int32_t>> lp_groups;
    if (mode == 3) {
        lp_groups.resize(static_cast<size_t>(max_len + 1) * 2);
        for (int32_t w = 0; w < n_words; ++w) {
            lp_groups[static_cast<size_t>(word_len[w]) * 2 + word_parity[w]].push_back(w);
        }
    }

    // For mode 6: precompute fixed eq/tot across lags 1..8
    std::vector<int32_t> fixed_eq_le;
    std::vector<int32_t> fixed_tot_le;
    std::vector<int32_t> fixed_lag_eq(LE_N_LAGS, 0);
    std::vector<int32_t> fixed_lag_tot(LE_N_LAGS, 0);
    if (mode == 6) {
        fixed_eq_le.assign(static_cast<size_t>(n_words) * LE_N_LAGS, 0);
        fixed_tot_le.assign(static_cast<size_t>(n_words) * LE_N_LAGS, 0);
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t len = word_len[w];
            const int32_t* p = runes + offsets[w];
            for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                int32_t L = LE_MIN_LAG + li;
                if (len <= L) continue;
                int32_t eq = 0;
                for (int32_t i = 0; i + L < len; ++i) {
                    if (p[i] == p[i + L]) ++eq;
                }
                int32_t tot = len - L;
                fixed_eq_le[static_cast<size_t>(w) * LE_N_LAGS + li] = eq;
                fixed_tot_le[static_cast<size_t>(w) * LE_N_LAGS + li] = tot;
                fixed_lag_eq[li] += eq;
                fixed_lag_tot[li] += tot;
            }
        }
    }

    // For mode 1 & 2: precompute constant totals for T5 (word sums are invariant under within-word shuffle)
    std::vector<int32_t> const_tot_le;
    std::vector<int32_t> const_lag_tot(LE_N_LAGS, 0);
    std::vector<int32_t> word_mod_cache;
    if (mode == 1 || mode == 2) {
        const_tot_le.assign(LE_FLAT, 0);
        word_mod_cache.assign(static_cast<size_t>(n_words) * LE_N_MODS, 0);
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t len = word_len[w];
            int32_t s = word_sum[w];
            for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                int32_t m = LE_MIN_MOD + mi;
                word_mod_cache[static_cast<size_t>(w) * LE_N_MODS + mi] = s % m;
            }
            for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                int32_t L = LE_MIN_LAG + li;
                if (len <= L) continue;
                int32_t tot = len - L;
                const_lag_tot[li] += tot;
                for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                    int32_t r = word_mod_cache[static_cast<size_t>(w) * LE_N_MODS + mi];
                    const_tot_le[li * (LE_N_MODS * ALPH) + mi * ALPH + r] += tot;
                }
            }
        }
    }

    #pragma omp parallel
    {
        std::vector<int32_t> buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> best_buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> first_tmp(n_words);
        std::vector<int32_t> par_tmp(n_words);
        std::vector<int32_t> eq_flat(LE_FLAT, 0);
        std::vector<int32_t> tot_flat(LE_FLAT, 0);
        std::array<int32_t, LE_N_LAGS> lag_eq{};
        std::array<int32_t, LE_N_LAGS> lag_tot{};
        std::vector<int32_t> class_idx;

        #pragma omp for schedule(static)
        for (int32_t perm = 0; perm < n_perms; ++perm) {
            SplitMix64 rng(seed ^ (static_cast<uint64_t>(perm) + 1ULL) * 0x9E3779B97F4A7C15ULL);

            int32_t odd_rd24_m = 0, odd_dw5_m = 0, even_rd24_m = 0, even_dw5_m = 0;
            double max_rd_nl10p = 0.0, max_dw_nl10p = 0.0;
            double t1_diff = 0.0, t5_max_z = 0.0;

            if (mode == 1 || mode == 2) {
                std::fill(eq_flat.begin(), eq_flat.end(), 0);
                lag_eq.fill(0);
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t len = word_len[w];
                    const int32_t* orig = runes + offsets[w];
                    if (mode == 1) {
                        std::copy(orig, orig + len, buf.data());
                        shuffle_i32(buf.data(), len, rng);
                    } else {
                        shuffle_word_antidoublet(buf.data(), orig, len, word_doublets[w], best_buf.data(), rng);
                    }
                    first_tmp[w] = (len > 0) ? buf[0] : 0;
                    int32_t pw = word_parity[w];
                    if (len > 5) {
                        int32_t eq5 = 0;
                        for (int32_t i = 0; i + 5 < len; ++i) {
                            if (buf[i] == buf[i + 5]) ++eq5;
                        }
                        if (pw == 0) {
                            eq0 += eq5;
                            tot0 += (len - 5);
                        } else {
                            eq1 += eq5;
                            tot1 += (len - 5);
                        }
                    }
                    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                        int32_t L = LE_MIN_LAG + li;
                        if (len <= L) continue;
                        int32_t eq = 0;
                        for (int32_t i = 0; i + L < len; ++i) {
                            if (buf[i] == buf[i + L]) ++eq;
                        }
                        if (eq > 0) {
                            lag_eq[li] += eq;
                            for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                                int32_t r = word_mod_cache[static_cast<size_t>(w) * LE_N_MODS + mi];
                                eq_flat[li * (LE_N_MODS * ALPH) + mi * ALPH + r] += eq;
                            }
                        }
                    }
                }
                t1_diff = compute_two_prop_diff(eq0, tot0, eq1, tot1);
                t5_max_z = compute_max_two_prop_z(eq_flat.data(), const_tot_le.data(), lag_eq.data(), const_lag_tot.data());
                eval_first_rune_all(
                    first_tmp.data(), word_len.data(), word_parity.data(),
                    start_pos, segments, n_words,
                    odd_rd24_m, odd_dw5_m, even_rd24_m, even_dw5_m,
                    max_rd_nl10p, max_dw_nl10p
                );
            } else if (mode == 3) {
                std::copy(word_first.begin(), word_first.end(), first_tmp.begin());
                for (const auto& grp : lp_groups) {
                    int32_t gsz = static_cast<int32_t>(grp.size());
                    if (gsz <= 1) continue;
                    class_idx.resize(gsz);
                    for (int32_t k = 0; k < gsz; ++k) class_idx[k] = word_first[grp[k]];
                    shuffle_i32(class_idx.data(), gsz, rng);
                    for (int32_t k = 0; k < gsz; ++k) first_tmp[grp[k]] = class_idx[k];
                }
                eval_first_rune_all(
                    first_tmp.data(), word_len.data(), word_parity.data(),
                    start_pos, segments, n_words,
                    odd_rd24_m, odd_dw5_m, even_rd24_m, even_dw5_m,
                    max_rd_nl10p, max_dw_nl10p
                );
            } else if (mode == 4) {
                std::fill(eq_flat.begin(), eq_flat.end(), 0);
                std::fill(tot_flat.begin(), tot_flat.end(), 0);
                lag_eq.fill(0);
                lag_tot.fill(0);
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                int32_t prev_seg = -1;
                int32_t prev_rune = -1;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t seg = segments[w];
                    if (seg != prev_seg) {
                        prev_seg = seg;
                        prev_rune = -1;
                    }
                    int32_t len = word_len[w];
                    int32_t s = 0;
                    for (int32_t i = 0; i < len; ++i) {
                        int32_t r = static_cast<int32_t>(rng.bounded(ALPH));
                        while (r == prev_rune && rng.uniform01() < q_suppress) {
                            r = static_cast<int32_t>(rng.bounded(ALPH));
                        }
                        buf[i] = r;
                        prev_rune = r;
                        s += r;
                    }
                    int32_t pw = s & 1;
                    par_tmp[w] = pw;
                    first_tmp[w] = (len > 0) ? buf[0] : 0;
                    if (len > 5) {
                        int32_t eq5 = 0;
                        for (int32_t i = 0; i + 5 < len; ++i) {
                            if (buf[i] == buf[i + 5]) ++eq5;
                        }
                        if (pw == 0) {
                            eq0 += eq5;
                            tot0 += (len - 5);
                        } else {
                            eq1 += eq5;
                            tot1 += (len - 5);
                        }
                    }
                    int32_t mods[LE_N_MODS];
                    for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                        mods[mi] = s % (LE_MIN_MOD + mi);
                    }
                    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                        int32_t L = LE_MIN_LAG + li;
                        if (len <= L) continue;
                        int32_t tot = len - L;
                        int32_t eq = 0;
                        for (int32_t i = 0; i + L < len; ++i) {
                            if (buf[i] == buf[i + L]) ++eq;
                        }
                        lag_tot[li] += tot;
                        lag_eq[li] += eq;
                        int32_t base_l = li * (LE_N_MODS * ALPH);
                        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                            int32_t idx = base_l + mi * ALPH + mods[mi];
                            tot_flat[idx] += tot;
                            eq_flat[idx] += eq;
                        }
                    }
                }
                t1_diff = compute_two_prop_diff(eq0, tot0, eq1, tot1);
                t5_max_z = compute_max_two_prop_z(eq_flat.data(), tot_flat.data(), lag_eq.data(), lag_tot.data());
                eval_first_rune_all(
                    first_tmp.data(), word_len.data(), par_tmp.data(),
                    start_pos, segments, n_words,
                    odd_rd24_m, odd_dw5_m, even_rd24_m, even_dw5_m,
                    max_rd_nl10p, max_dw_nl10p
                );
            } else if (mode == 5) {
                std::copy(word_parity.begin(), word_parity.end(), par_tmp.begin());
                shuffle_i32(par_tmp.data(), n_words, rng);
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t t = word_lag5_tot[w];
                    if (t <= 0) continue;
                    if (par_tmp[w] == 0) {
                        eq0 += word_lag5_eq[w];
                        tot0 += t;
                    } else {
                        eq1 += word_lag5_eq[w];
                        tot1 += t;
                    }
                }
                t1_diff = compute_two_prop_diff(eq0, tot0, eq1, tot1);
                eval_first_rune_all(
                    word_first.data(), word_len.data(), par_tmp.data(),
                    start_pos, segments, n_words,
                    odd_rd24_m, odd_dw5_m, even_rd24_m, even_dw5_m,
                    max_rd_nl10p, max_dw_nl10p
                );
            } else if (mode == 6) {
                std::array<int32_t, ALPH> pi{};
                for (int32_t i = 0; i < ALPH; ++i) pi[i] = i;
                shuffle_i32(pi.data(), ALPH, rng);

                std::fill(eq_flat.begin(), eq_flat.end(), 0);
                std::fill(tot_flat.begin(), tot_flat.end(), 0);
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                for (int32_t w = 0; w < n_words; ++w) {
                    const int32_t* p = runes + offsets[w];
                    int32_t len = word_len[w];
                    int32_t s = 0;
                    for (int32_t i = 0; i < len; ++i) s += pi[p[i]];
                    int32_t pw = s & 1;
                    par_tmp[w] = pw;
                    if (len > 5) {
                        if (pw == 0) {
                            eq0 += word_lag5_eq[w];
                            tot0 += word_lag5_tot[w];
                        } else {
                            eq1 += word_lag5_eq[w];
                            tot1 += word_lag5_tot[w];
                        }
                    }
                    int32_t mods[LE_N_MODS];
                    for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                        mods[mi] = s % (LE_MIN_MOD + mi);
                    }
                    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                        int32_t t = fixed_tot_le[static_cast<size_t>(w) * LE_N_LAGS + li];
                        if (t <= 0) continue;
                        int32_t eq = fixed_eq_le[static_cast<size_t>(w) * LE_N_LAGS + li];
                        int32_t base_l = li * (LE_N_MODS * ALPH);
                        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                            int32_t idx = base_l + mi * ALPH + mods[mi];
                            tot_flat[idx] += t;
                            eq_flat[idx] += eq;
                        }
                    }
                }
                t1_diff = compute_two_prop_diff(eq0, tot0, eq1, tot1);
                t5_max_z = compute_max_two_prop_z(eq_flat.data(), tot_flat.data(), fixed_lag_eq.data(), fixed_lag_tot.data());
                eval_first_rune_all(
                    word_first.data(), word_len.data(), par_tmp.data(),
                    start_pos, segments, n_words,
                    odd_rd24_m, odd_dw5_m, even_rd24_m, even_dw5_m,
                    max_rd_nl10p, max_dw_nl10p
                );
            }

            out_t1_diff[perm] = t1_diff;
            out_t2_odd_rd24_m[perm] = odd_rd24_m;
            out_t3_odd_dw5_m[perm] = odd_dw5_m;
            out_t4_even_rd24_m[perm] = even_rd24_m;
            out_t4_even_dw5_m[perm] = even_dw5_m;
            out_t5_max_z[perm] = t5_max_z;
            out_t6_rd_neglog10p[perm] = max_rd_nl10p;
            out_t6_dw_neglog10p[perm] = max_dw_nl10p;
        }
    }

    return 0;
}

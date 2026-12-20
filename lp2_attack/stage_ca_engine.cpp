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
constexpr int32_t LE_MIN_LAG = 1;
constexpr int32_t LE_MAX_LAG = 8;
constexpr int32_t LE_N_LAGS = LE_MAX_LAG - LE_MIN_LAG + 1;  // 8
constexpr int32_t LE_MIN_MOD = 2;
constexpr int32_t LE_MAX_MOD = 29;
constexpr int32_t LE_N_MODS = LE_MAX_MOD - LE_MIN_MOD + 1;  // 28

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
    for (int32_t attempt = 0; attempt < 32; ++attempt) {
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

inline void random_perm29(std::array<int32_t, ALPH>& pi, SplitMix64& rng) {
    for (int32_t i = 0; i < ALPH; ++i) pi[i] = i;
    shuffle_i32(pi.data(), ALPH, rng);
}

inline double compute_two_prop_diff(
    int32_t eq0, int32_t tot0, int32_t eq1, int32_t tot1
) {
    if (tot0 <= 0 || tot1 <= 0) return 0.0;
    return static_cast<double>(eq0) / static_cast<double>(tot0) -
           static_cast<double>(eq1) / static_cast<double>(tot1);
}

inline double compute_max_le_z(
    const int32_t* eq_flat,   // [LE_N_LAGS][LE_N_MODS][ALPH]
    const int32_t* tot_flat,  // [LE_N_LAGS][LE_N_MODS][ALPH]
    const int32_t* lag_eq,    // [LE_N_LAGS]
    const int32_t* lag_tot    // [LE_N_LAGS]
) {
    constexpr int32_t STRIDE_M = ALPH;
    constexpr int32_t STRIDE_L = LE_N_MODS * ALPH;
    double max_z = 0.0;
    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
        int32_t t_all = lag_tot[li];
        int32_t e_all = lag_eq[li];
        if (t_all <= 0 || e_all <= 0 || e_all >= t_all) continue;
        double p = static_cast<double>(e_all) / static_cast<double>(t_all);
        double pq = p * (1.0 - p);
        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
            int32_t m = LE_MIN_MOD + mi;
            int32_t base = li * STRIDE_L + mi * STRIDE_M;
            for (int32_t r = 0; r < m; ++r) {
                int32_t n_r = tot_flat[base + r];
                if (n_r <= 0) continue;
                double exp_r = static_cast<double>(n_r) * p;
                if (exp_r < 5.0 || static_cast<double>(n_r) * (1.0 - p) < 5.0) continue;
                double eq_r = static_cast<double>(eq_flat[base + r]);
                double denom = std::sqrt(static_cast<double>(n_r) * pq);
                double z = std::fabs((eq_r - exp_r) / denom);
                if (z > max_z) max_z = z;
            }
        }
    }
    return max_z;
}

inline void eval_first_rune_counts(
    const int32_t* first_runes,
    const int32_t* lengths,
    const int32_t* parities,
    const int32_t* start_pos,
    const int32_t* segments,
    int32_t n_words,
    int32_t max_rd,
    int32_t max_dw,
    int32_t target_parity,
    int32_t same_seg,
    int32_t& out_rd_m,
    int32_t& out_dw_m
) {
    int32_t rd_m = 0;
    int32_t dw_m = 0;
    for (int32_t j = 0; j < n_words; ++j) {
        if (parities[j] != target_parity) continue;
        int32_t sj = start_pos[j];
        int32_t lj = lengths[j];
        int32_t fj = first_runes[j];
        int32_t segj = segments[j];
        for (int32_t i = j - 1; i >= 0; --i) {
            if (same_seg && segments[i] != segj) break;
            int32_t rd = sj - start_pos[i];
            int32_t dw = j - i;
            if (rd > max_rd && dw > max_dw) break;
            if (parities[i] != target_parity || lengths[i] != lj) continue;
            if (first_runes[i] == fj) {
                if (rd <= max_rd) ++rd_m;
                if (dw <= max_dw) ++dw_m;
            }
        }
    }
    out_rd_m = rd_m;
    out_dw_m = dw_m;
}

inline int32_t mod29(int32_t x) {
    int32_t r = x % ALPH;
    return (r < 0) ? (r + ALPH) : r;
}

}  // namespace

extern "C" int32_t ca_eval_lag_parity_perms(
    const int32_t* runes,
    int32_t total_runes,
    const int32_t* offsets,
    int32_t n_words,
    int32_t lag,
    int32_t mod_m,
    int32_t mode,
    int32_t n_perms,
    uint64_t seed,
    double obs_stat,
    int32_t* out_ge_count,
    int32_t* out_abs_ge_count,
    double* out_stats
) {
    if (!runes || !offsets || total_runes < 0 || n_words <= 0 || lag <= 0 || mod_m < 2 || n_perms <= 0) {
        return -1;
    }
    if (offsets[0] != 0 || offsets[n_words] != total_runes) {
        return -2;
    }
    if (mode < 0 || mode > 4) {
        return -3;
    }

    int32_t max_len = 0;
    std::vector<int32_t> word_len(n_words);
    std::vector<int32_t> word_sum(n_words);
    std::vector<int32_t> word_doublets(n_words);
    for (int32_t w = 0; w < n_words; ++w) {
        int32_t len = offsets[w + 1] - offsets[w];
        if (len < 0) return -4;
        word_len[w] = len;
        if (len > max_len) max_len = len;
        int32_t s = 0;
        for (int32_t i = offsets[w]; i < offsets[w + 1]; ++i) s += runes[i];
        word_sum[w] = s;
        word_doublets[w] = count_internal_doublets(runes + offsets[w], len);
    }

    // Precompute per-word invariant lag equality counts for relabel modes (2 and 4).
    std::vector<int32_t> fixed_eq_single;
    std::vector<int32_t> fixed_tot_single;
    std::vector<int32_t> fixed_eq_le;
    std::vector<int32_t> fixed_tot_le;
    std::vector<int32_t> lag_tot_le(LE_N_LAGS, 0);

    if (mode == 2) {
        fixed_eq_single.assign(n_words, 0);
        fixed_tot_single.assign(n_words, 0);
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t len = word_len[w];
            if (len <= lag) continue;
            const int32_t* p = runes + offsets[w];
            int32_t eq = 0;
            for (int32_t i = 0; i + lag < len; ++i) {
                if (p[i] == p[i + lag]) ++eq;
            }
            fixed_eq_single[w] = eq;
            fixed_tot_single[w] = len - lag;
        }
    } else if (mode == 3 || mode == 4) {
        fixed_eq_le.assign(static_cast<size_t>(n_words) * LE_N_LAGS, 0);
        fixed_tot_le.assign(static_cast<size_t>(n_words) * LE_N_LAGS, 0);
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t len = word_len[w];
            const int32_t* p = runes + offsets[w];
            for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                int32_t L = LE_MIN_LAG + li;
                if (len <= L) continue;
                int32_t tot = len - L;
                fixed_tot_le[static_cast<size_t>(w) * LE_N_LAGS + li] = tot;
                lag_tot_le[li] += tot;
                if (mode == 4) {
                    int32_t eq = 0;
                    for (int32_t i = 0; i + L < len; ++i) {
                        if (p[i] == p[i + L]) ++eq;
                    }
                    fixed_eq_le[static_cast<size_t>(w) * LE_N_LAGS + li] = eq;
                }
            }
        }
    }

    // Precompute constant totals for mode 3 (within-word shuffle preserves word sums).
    constexpr int32_t LE_FLAT_SIZE = LE_N_LAGS * LE_N_MODS * ALPH;
    std::vector<int32_t> const_tot_le;
    std::vector<int32_t> word_mod_cache;
    if (mode == 3) {
        const_tot_le.assign(LE_FLAT_SIZE, 0);
        word_mod_cache.assign(static_cast<size_t>(n_words) * LE_N_MODS, 0);
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t s = word_sum[w];
            for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                int32_t m = LE_MIN_MOD + mi;
                int32_t r = s % m;
                word_mod_cache[static_cast<size_t>(w) * LE_N_MODS + mi] = r;
                for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                    int32_t t = fixed_tot_le[static_cast<size_t>(w) * LE_N_LAGS + li];
                    if (t > 0) {
                        const_tot_le[li * (LE_N_MODS * ALPH) + mi * ALPH + r] += t;
                    }
                }
            }
        }
    }

    int32_t ge_count = 0;
    int32_t abs_ge_count = 0;
    double abs_obs = std::fabs(obs_stat);

    #pragma omp parallel reduction(+:ge_count,abs_ge_count)
    {
        std::vector<int32_t> buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> best_buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> eq_flat;
        std::vector<int32_t> tot_flat;
        std::array<int32_t, LE_N_LAGS> lag_eq{};
        if (mode == 3 || mode == 4) {
            eq_flat.assign(LE_FLAT_SIZE, 0);
            if (mode == 4) tot_flat.assign(LE_FLAT_SIZE, 0);
        }

        #pragma omp for schedule(static)
        for (int32_t perm = 0; perm < n_perms; ++perm) {
            SplitMix64 rng(seed ^ (static_cast<uint64_t>(perm) + 1ULL) * 0x9E3779B97F4A7C15ULL);
            double stat = 0.0;

            if (mode == 0 || mode == 1) {
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t len = word_len[w];
                    if (len <= lag) continue;
                    const int32_t* orig = runes + offsets[w];
                    if (mode == 0) {
                        std::copy(orig, orig + len, buf.data());
                        shuffle_i32(buf.data(), len, rng);
                    } else {
                        shuffle_word_antidoublet(buf.data(), orig, len, word_doublets[w], best_buf.data(), rng);
                    }
                    int32_t eq = 0;
                    for (int32_t i = 0; i + lag < len; ++i) {
                        if (buf[i] == buf[i + lag]) ++eq;
                    }
                    int32_t p = word_sum[w] % mod_m;
                    if (p == 0) {
                        eq0 += eq;
                        tot0 += (len - lag);
                    } else if (p == 1) {
                        eq1 += eq;
                        tot1 += (len - lag);
                    }
                }
                stat = compute_two_prop_diff(eq0, tot0, eq1, tot1);
            } else if (mode == 2) {
                std::array<int32_t, ALPH> pi{};
                random_perm29(pi, rng);
                int32_t eq0 = 0, tot0 = 0, eq1 = 0, tot1 = 0;
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t tot = fixed_tot_single[w];
                    if (tot <= 0) continue;
                    int32_t s = 0;
                    for (int32_t i = offsets[w]; i < offsets[w + 1]; ++i) s += pi[runes[i]];
                    int32_t p = s % mod_m;
                    if (p == 0) {
                        eq0 += fixed_eq_single[w];
                        tot0 += tot;
                    } else if (p == 1) {
                        eq1 += fixed_eq_single[w];
                        tot1 += tot;
                    }
                }
                stat = compute_two_prop_diff(eq0, tot0, eq1, tot1);
            } else if (mode == 3) {
                std::fill(eq_flat.begin(), eq_flat.end(), 0);
                lag_eq.fill(0);
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t len = word_len[w];
                    if (len <= LE_MIN_LAG) continue;
                    const int32_t* orig = runes + offsets[w];
                    std::copy(orig, orig + len, buf.data());
                    shuffle_i32(buf.data(), len, rng);
                    const int32_t* mods = word_mod_cache.data() + static_cast<size_t>(w) * LE_N_MODS;
                    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                        int32_t L = LE_MIN_LAG + li;
                        if (len <= L) break;
                        int32_t eq = 0;
                        for (int32_t i = 0; i + L < len; ++i) {
                            if (buf[i] == buf[i + L]) ++eq;
                        }
                        if (eq == 0) continue;
                        lag_eq[li] += eq;
                        int32_t l_base = li * (LE_N_MODS * ALPH);
                        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                            eq_flat[l_base + mi * ALPH + mods[mi]] += eq;
                        }
                    }
                }
                stat = compute_max_le_z(eq_flat.data(), const_tot_le.data(), lag_eq.data(), lag_tot_le.data());
            } else {
                // mode == 4: look_elsewhere_relabel
                std::array<int32_t, ALPH> pi{};
                random_perm29(pi, rng);
                std::fill(eq_flat.begin(), eq_flat.end(), 0);
                std::fill(tot_flat.begin(), tot_flat.end(), 0);
                lag_eq.fill(0);
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t len = word_len[w];
                    if (len <= LE_MIN_LAG) continue;
                    int32_t s = 0;
                    for (int32_t i = offsets[w]; i < offsets[w + 1]; ++i) s += pi[runes[i]];
                    std::array<int32_t, LE_N_MODS> mods{};
                    for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                        mods[mi] = s % (LE_MIN_MOD + mi);
                    }
                    const int32_t* weq = fixed_eq_le.data() + static_cast<size_t>(w) * LE_N_LAGS;
                    const int32_t* wtot = fixed_tot_le.data() + static_cast<size_t>(w) * LE_N_LAGS;
                    for (int32_t li = 0; li < LE_N_LAGS; ++li) {
                        int32_t t = wtot[li];
                        if (t <= 0) break;
                        int32_t e = weq[li];
                        lag_eq[li] += e;
                        int32_t l_base = li * (LE_N_MODS * ALPH);
                        for (int32_t mi = 0; mi < LE_N_MODS; ++mi) {
                            int32_t idx = l_base + mi * ALPH + mods[mi];
                            tot_flat[idx] += t;
                            eq_flat[idx] += e;
                        }
                    }
                }
                stat = compute_max_le_z(eq_flat.data(), tot_flat.data(), lag_eq.data(), lag_tot_le.data());
            }

            if (stat >= obs_stat - 1e-12) ++ge_count;
            if (std::fabs(stat) >= abs_obs - 1e-12) ++abs_ge_count;
            if (out_stats) out_stats[perm] = stat;
        }
    }

    if (out_ge_count) *out_ge_count = ge_count;
    if (out_abs_ge_count) *out_abs_ge_count = abs_ge_count;
    return 0;
}

extern "C" int32_t ca_eval_first_rune_perms(
    const int32_t* runes,
    int32_t total_runes,
    const int32_t* offsets,
    const int32_t* segments,
    int32_t n_words,
    int32_t max_rd,
    int32_t max_dw,
    int32_t target_parity,
    int32_t same_seg,
    int32_t mode,
    int32_t n_perms,
    uint64_t seed,
    int32_t obs_rd_matches,
    int32_t obs_dw_matches,
    int32_t* out_rd_le_count,
    int32_t* out_dw_le_count,
    double* out_rd_rates,
    double* out_dw_rates
) {
    if (!runes || !offsets || !segments || total_runes < 0 || n_words <= 0 || n_perms <= 0) {
        return -1;
    }
    if (offsets[0] != 0 || offsets[n_words] != total_runes) {
        return -2;
    }
    if (mode < 0 || mode > 4) {
        return -3;
    }

    int32_t max_len = 0;
    std::vector<int32_t> word_len(n_words);
    std::vector<int32_t> word_par(n_words);
    std::vector<int32_t> word_first(n_words);
    std::vector<int32_t> word_start(n_words);
    std::vector<int32_t> word_doublets(n_words);
    for (int32_t w = 0; w < n_words; ++w) {
        int32_t len = offsets[w + 1] - offsets[w];
        if (len <= 0) return -4;
        word_len[w] = len;
        if (len > max_len) max_len = len;
        word_start[w] = offsets[w];
        word_first[w] = runes[offsets[w]];
        int32_t s = 0;
        for (int32_t i = offsets[w]; i < offsets[w + 1]; ++i) s += runes[i];
        word_par[w] = s % 2;
        word_doublets[w] = count_internal_doublets(runes + offsets[w], len);
    }

    // Segment ranges for mode 3 when same_seg == 1.
    std::vector<std::pair<int32_t, int32_t>> seg_ranges;
    if (mode == 3) {
        if (same_seg) {
            int32_t start = 0;
            while (start < n_words) {
                int32_t end = start + 1;
                while (end < n_words && segments[end] == segments[start]) ++end;
                seg_ranges.emplace_back(start, end);
                start = end;
            }
        } else {
            seg_ranges.emplace_back(0, n_words);
        }
    }

    // Groups by (length, parity) for mode 4 (first-rune shuffle within len & parity).
    std::vector<std::vector<int32_t>> len_par_groups;
    if (mode == 4) {
        int32_t n_groups = (max_len + 1) * 2;
        len_par_groups.resize(static_cast<size_t>(n_groups));
        for (int32_t w = 0; w < n_words; ++w) {
            int32_t gid = word_len[w] * 2 + word_par[w];
            len_par_groups[static_cast<size_t>(gid)].push_back(w);
        }
    }

    // Compute baseline denominator for rate reporting when requested.
    int32_t obs_rd_tot = 0, obs_dw_tot = 0;
    for (int32_t j = 0; j < n_words; ++j) {
        if (word_par[j] != target_parity) continue;
        for (int32_t i = j - 1; i >= 0; --i) {
            if (same_seg && segments[i] != segments[j]) break;
            int32_t rd = word_start[j] - word_start[i];
            int32_t dw = j - i;
            if (rd > max_rd && dw > max_dw) break;
            if (word_par[i] != target_parity || word_len[i] != word_len[j]) continue;
            if (rd <= max_rd) ++obs_rd_tot;
            if (dw <= max_dw) ++obs_dw_tot;
        }
    }

    int32_t rd_le_count = 0;
    int32_t dw_le_count = 0;

    #pragma omp parallel reduction(+:rd_le_count,dw_le_count)
    {
        std::vector<int32_t> first_p(n_words);
        std::vector<int32_t> len_p(n_words);
        std::vector<int32_t> par_p(n_words);
        std::vector<int32_t> start_p(n_words);
        std::vector<int32_t> seg_p(n_words);
        std::vector<int32_t> order(n_words);
        std::vector<int32_t> buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> best_buf(static_cast<size_t>(std::max(1, max_len)));
        std::vector<int32_t> grp_runes;

        #pragma omp for schedule(static)
        for (int32_t perm = 0; perm < n_perms; ++perm) {
            SplitMix64 rng(seed ^ (static_cast<uint64_t>(perm) + 1ULL) * 0xD1B54A32D192ED03ULL);
            int32_t rd_m = 0;
            int32_t dw_m = 0;

            if (mode == 0 || mode == 1) {
                for (int32_t w = 0; w < n_words; ++w) {
                    if (word_par[w] != target_parity) {
                        first_p[w] = word_first[w];
                        continue;
                    }
                    int32_t len = word_len[w];
                    if (mode == 0 || word_doublets[w] > 0 || len <= 1) {
                        // Uniform random rune from the word is identical to first element after Fisher-Yates.
                        uint32_t idx = rng.bounded(static_cast<uint32_t>(len));
                        first_p[w] = runes[offsets[w] + static_cast<int32_t>(idx)];
                    } else {
                        shuffle_word_antidoublet(
                            buf.data(), runes + offsets[w], len, word_doublets[w], best_buf.data(), rng
                        );
                        first_p[w] = buf[0];
                    }
                }
                eval_first_rune_counts(
                    first_p.data(), word_len.data(), word_par.data(), word_start.data(), segments,
                    n_words, max_rd, max_dw, target_parity, same_seg, rd_m, dw_m
                );
            } else if (mode == 2) {
                std::array<int32_t, ALPH> pi{};
                random_perm29(pi, rng);
                for (int32_t w = 0; w < n_words; ++w) {
                    int32_t s = 0;
                    for (int32_t i = offsets[w]; i < offsets[w + 1]; ++i) s += pi[runes[i]];
                    par_p[w] = s % 2;
                }
                eval_first_rune_counts(
                    word_first.data(), word_len.data(), par_p.data(), word_start.data(), segments,
                    n_words, max_rd, max_dw, target_parity, same_seg, rd_m, dw_m
                );
            } else if (mode == 3) {
                std::iota(order.begin(), order.end(), 0);
                for (const auto& rg : seg_ranges) {
                    int32_t cnt = rg.second - rg.first;
                    if (cnt > 1) shuffle_i32(order.data() + rg.first, cnt, rng);
                }
                int32_t cur = 0;
                for (int32_t k = 0; k < n_words; ++k) {
                    int32_t w = order[k];
                    first_p[k] = word_first[w];
                    len_p[k] = word_len[w];
                    par_p[k] = word_par[w];
                    seg_p[k] = segments[w];
                    start_p[k] = cur;
                    cur += word_len[w];
                }
                eval_first_rune_counts(
                    first_p.data(), len_p.data(), par_p.data(), start_p.data(), seg_p.data(),
                    n_words, max_rd, max_dw, target_parity, same_seg, rd_m, dw_m
                );
            } else {
                // mode == 4: first_rune_shuffle_within_len_parity
                std::copy(word_first.begin(), word_first.end(), first_p.begin());
                for (const auto& grp : len_par_groups) {
                    int32_t gn = static_cast<int32_t>(grp.size());
                    if (gn <= 1) continue;
                    grp_runes.resize(static_cast<size_t>(gn));
                    for (int32_t i = 0; i < gn; ++i) grp_runes[i] = word_first[grp[i]];
                    shuffle_i32(grp_runes.data(), gn, rng);
                    for (int32_t i = 0; i < gn; ++i) first_p[grp[i]] = grp_runes[i];
                }
                eval_first_rune_counts(
                    first_p.data(), word_len.data(), word_par.data(), word_start.data(), segments,
                    n_words, max_rd, max_dw, target_parity, same_seg, rd_m, dw_m
                );
            }

            if (rd_m <= obs_rd_matches) ++rd_le_count;
            if (dw_m <= obs_dw_matches) ++dw_le_count;
            if (out_rd_rates) {
                out_rd_rates[perm] = (obs_rd_tot > 0)
                    ? static_cast<double>(rd_m) / static_cast<double>(obs_rd_tot)
                    : 0.0;
            }
            if (out_dw_rates) {
                out_dw_rates[perm] = (obs_dw_tot > 0)
                    ? static_cast<double>(dw_m) / static_cast<double>(obs_dw_tot)
                    : 0.0;
            }
        }
    }

    if (out_rd_le_count) *out_rd_le_count = rd_le_count;
    if (out_dw_le_count) *out_dw_le_count = dw_le_count;
    return 0;
}

extern "C" int32_t ca_attack_even_period5(
    const int32_t* runes,
    int32_t total_runes,
    const int32_t* offsets,
    const int32_t* parities,
    int32_t n_words,
    const double* log_lr_uni,
    const double* log_lr_bi,
    int32_t attack_kind,
    int32_t pos_mode,
    int32_t sa_restarts,
    int32_t sa_steps,
    uint64_t seed,
    int32_t* out_key_a,
    int32_t* out_key_b,
    int32_t* out_alpha,
    double* out_best_score,
    double* out_score_per_rune,
    int32_t* out_n_runes
) {
    if (!runes || !offsets || !parities || !log_lr_uni || total_runes < 0 || n_words <= 0) {
        return -1;
    }
    if (attack_kind < 0 || attack_kind > 4 || pos_mode < 0 || pos_mode > 2) {
        return -2;
    }

    // Collect counts per period-5 slot and optional word-internal bigram counts.
    std::array<std::array<int32_t, ALPH>, 5> slot_counts{};
    std::vector<int32_t> ev_c;
    std::vector<int32_t> ev_slot;
    std::vector<int32_t> ev_word_break;  // 1 if previous rune is NOT contiguous in same word
    int32_t n_even_runes = 0;
    int32_t stream_pos = 0;

    for (int32_t w = 0; w < n_words; ++w) {
        if (parities[w] != 0) continue;
        int32_t start = offsets[w];
        int32_t len = offsets[w + 1] - start;
        for (int32_t j = 0; j < len; ++j) {
            int32_t c = runes[start + j];
            if (c < 0 || c >= ALPH) return -3;
            int32_t slot = 0;
            if (pos_mode == 0) slot = j % 5;
            else if (pos_mode == 1) slot = stream_pos % 5;
            else slot = (start + j) % 5;
            slot_counts[slot][c] += 1;
            ev_c.push_back(c);
            ev_slot.push_back(slot);
            ev_word_break.push_back((j == 0) ? 1 : 0);
            ++stream_pos;
            ++n_even_runes;
        }
    }

    if (out_n_runes) *out_n_runes = n_even_runes;
    if (out_alpha) {
        for (int32_t i = 0; i < ALPH; ++i) out_alpha[i] = i;
    }
    if (n_even_runes == 0) {
        if (out_key_a) std::fill(out_key_a, out_key_a + 5, 0);
        if (out_key_b) std::fill(out_key_b, out_key_b + 5, 0);
        if (out_best_score) *out_best_score = 0.0;
        if (out_score_per_rune) *out_score_per_rune = 0.0;
        return 0;
    }

    if (attack_kind <= 2) {
        double total_best = 0.0;
        for (int32_t slot = 0; slot < 5; ++slot) {
            double best_s = -std::numeric_limits<double>::infinity();
            int32_t best_k = 0;
            for (int32_t k = 0; k < ALPH; ++k) {
                double sc = 0.0;
                for (int32_t c = 0; c < ALPH; ++c) {
                    int32_t cnt = slot_counts[slot][c];
                    if (cnt == 0) continue;
                    int32_t p = (attack_kind == 0) ? mod29(c - k)
                              : (attack_kind == 1) ? mod29(c + k)
                                                   : mod29(k - c);
                    sc += static_cast<double>(cnt) * log_lr_uni[p];
                }
                if (sc > best_s) {
                    best_s = sc;
                    best_k = k;
                }
            }
            if (out_key_a) out_key_a[slot] = best_k;
            if (out_key_b) out_key_b[slot] = 0;
            total_best += best_s;
        }
        if (out_best_score) *out_best_score = total_best;
        if (out_score_per_rune) *out_score_per_rune = total_best / static_cast<double>(n_even_runes);
        return 0;
    }

    if (attack_kind == 3) {
        // Affine per position: p = (a * c + b) mod 29, a in 1..28, b in 0..28
        double total_best = 0.0;
        for (int32_t slot = 0; slot < 5; ++slot) {
            double best_s = -std::numeric_limits<double>::infinity();
            int32_t best_a = 1;
            int32_t best_b = 0;
            for (int32_t a = 1; a < ALPH; ++a) {
                for (int32_t b = 0; b < ALPH; ++b) {
                    double sc = 0.0;
                    for (int32_t c = 0; c < ALPH; ++c) {
                        int32_t cnt = slot_counts[slot][c];
                        if (cnt == 0) continue;
                        int32_t p = (a * c + b) % ALPH;
                        sc += static_cast<double>(cnt) * log_lr_uni[p];
                    }
                    if (sc > best_s) {
                        best_s = sc;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            if (out_key_a) out_key_a[slot] = best_a;
            if (out_key_b) out_key_b[slot] = best_b;
            total_best += best_s;
        }
        if (out_best_score) *out_best_score = total_best;
        if (out_score_per_rune) *out_score_per_rune = total_best / static_cast<double>(n_even_runes);
        return 0;
    }

    // attack_kind == 4: Quagmire III/IV simulated annealing over perm[0..28] + shifts[0..4].
    // Score = unigram log-LR + 0.5 * word-internal bigram log-LR (if log_lr_bi provided).
    int32_t restarts = std::max(1, sa_restarts);
    int32_t steps = std::max(100, sa_steps);

    // Precompute pair counts (s1, c1, s2, c2) for fast SA bigram scoring.
    struct PairKey {
        uint8_t s1, c1, s2, c2;
        int32_t count;
    };
    std::array<std::array<int32_t, ALPH * ALPH>, 5> bi_counts{};
    bool use_bi = (log_lr_bi != nullptr);
    if (use_bi) {
        for (int32_t i = 1; i < n_even_runes; ++i) {
            if (ev_word_break[i]) continue;
            int32_t s1 = ev_slot[i - 1];
            int32_t c1 = ev_c[i - 1];
            int32_t c2 = ev_c[i];
            bi_counts[s1][c1 * ALPH + c2] += 1;
        }
    }

    // Build slot-transition table: next_slot[s] for in-word step.
    std::array<int32_t, 5> next_slot{};
    for (int32_t s = 0; s < 5; ++s) next_slot[s] = (s + 1) % 5;

    auto score_quag = [&](const std::array<int32_t, ALPH>& alpha, const std::array<int32_t, 5>& shifts) -> double {
        double sc = 0.0;
        for (int32_t s = 0; s < 5; ++s) {
            int32_t k = shifts[s];
            for (int32_t c = 0; c < ALPH; ++c) {
                int32_t cnt = slot_counts[s][c];
                if (cnt == 0) continue;
                int32_t p = mod29(alpha[c] - k);
                sc += static_cast<double>(cnt) * log_lr_uni[p];
            }
        }
        if (use_bi) {
            double bsc = 0.0;
            for (int32_t s = 0; s < 5; ++s) {
                int32_t k1 = shifts[s];
                int32_t k2 = shifts[next_slot[s]];
                const auto& tbl = bi_counts[s];
                for (int32_t c1 = 0; c1 < ALPH; ++c1) {
                    int32_t p1 = mod29(alpha[c1] - k1);
                    int32_t row = c1 * ALPH;
                    int32_t bi_row = p1 * ALPH;
                    for (int32_t c2 = 0; c2 < ALPH; ++c2) {
                        int32_t cnt = tbl[row + c2];
                        if (cnt == 0) continue;
                        int32_t p2 = mod29(alpha[c2] - k2);
                        bsc += static_cast<double>(cnt) * log_lr_bi[bi_row + p2];
                    }
                }
            }
            sc += 0.5 * bsc;
        }
        return sc;
    };

    double global_best = -std::numeric_limits<double>::infinity();
    std::array<int32_t, ALPH> global_alpha{};
    std::array<int32_t, 5> global_shifts{};
    std::iota(global_alpha.begin(), global_alpha.end(), 0);

    #pragma omp parallel
    {
        double local_best = -std::numeric_limits<double>::infinity();
        std::array<int32_t, ALPH> local_alpha{};
        std::array<int32_t, 5> local_shifts{};

        #pragma omp for schedule(static)
        for (int32_t r = 0; r < restarts; ++r) {
            SplitMix64 rng(seed ^ (static_cast<uint64_t>(r) + 1ULL) * 0xBF58476D1CE4E5B9ULL);
            std::array<int32_t, ALPH> cur_alpha{};
            if (r == 0) {
                std::iota(cur_alpha.begin(), cur_alpha.end(), 0);
            } else {
                random_perm29(cur_alpha, rng);
            }
            std::array<int32_t, 5> cur_shifts{};
            for (int32_t s = 0; s < 5; ++s) cur_shifts[s] = static_cast<int32_t>(rng.bounded(ALPH));

            double cur_score = score_quag(cur_alpha, cur_shifts);
            double best_r = cur_score;
            auto best_alpha_r = cur_alpha;
            auto best_shifts_r = cur_shifts;

            double t_start = 8.0;
            double t_end = 0.05;
            double log_ratio = std::log(t_end / t_start);

            for (int32_t st = 0; st < steps; ++st) {
                double frac = static_cast<double>(st) / static_cast<double>(steps);
                double temp = t_start * std::exp(log_ratio * frac);
                if (rng.uniform01() < 0.7) {
                    int32_t i = static_cast<int32_t>(rng.bounded(ALPH));
                    int32_t j = static_cast<int32_t>(rng.bounded(ALPH));
                    if (i == j) continue;
                    std::swap(cur_alpha[i], cur_alpha[j]);
                    double ns = score_quag(cur_alpha, cur_shifts);
                    double delta = ns - cur_score;
                    if (delta >= 0.0 || rng.uniform01() < std::exp(delta / temp)) {
                        cur_score = ns;
                        if (ns > best_r) {
                            best_r = ns;
                            best_alpha_r = cur_alpha;
                            best_shifts_r = cur_shifts;
                        }
                    } else {
                        std::swap(cur_alpha[i], cur_alpha[j]);
                    }
                } else {
                    int32_t s = static_cast<int32_t>(rng.bounded(5));
                    int32_t old_k = cur_shifts[s];
                    int32_t new_k = static_cast<int32_t>(rng.bounded(ALPH));
                    if (new_k == old_k) continue;
                    cur_shifts[s] = new_k;
                    double ns = score_quag(cur_alpha, cur_shifts);
                    double delta = ns - cur_score;
                    if (delta >= 0.0 || rng.uniform01() < std::exp(delta / temp)) {
                        cur_score = ns;
                        if (ns > best_r) {
                            best_r = ns;
                            best_alpha_r = cur_alpha;
                            best_shifts_r = cur_shifts;
                        }
                    } else {
                        cur_shifts[s] = old_k;
                    }
                }
            }

            if (best_r > local_best) {
                local_best = best_r;
                local_alpha = best_alpha_r;
                local_shifts = best_shifts_r;
            }
        }

        #pragma omp critical
        {
            if (local_best > global_best) {
                global_best = local_best;
                global_alpha = local_alpha;
                global_shifts = local_shifts;
            }
        }
    }

    if (out_key_a) {
        for (int32_t s = 0; s < 5; ++s) out_key_a[s] = global_shifts[s];
    }
    if (out_key_b) {
        for (int32_t s = 0; s < 5; ++s) out_key_b[s] = 0;
    }
    if (out_alpha) {
        for (int32_t i = 0; i < ALPH; ++i) out_alpha[i] = global_alpha[i];
    }
    if (out_best_score) *out_best_score = global_best;
    if (out_score_per_rune) *out_score_per_rune = global_best / static_cast<double>(n_even_runes);
    return 0;
}

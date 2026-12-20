#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace {

constexpr int N_RUNES = 29;
constexpr int MOD36 = 36;
constexpr int SPACE_TOK = 29;
constexpr double NEG_INF = -1e30;
constexpr double INVALID_EMIT = -1e6;

// Deterministic per-trial PRNG: SplitMix64 seeding xoshiro256**.
struct Rng {
    uint64_t s[4];

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    explicit Rng(uint64_t seed) {
        uint64_t x = seed;
        s[0] = splitmix64(x);
        s[1] = splitmix64(x);
        s[2] = splitmix64(x);
        s[3] = splitmix64(x);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    inline uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Unbiased uniform integer in [0, bound).
    inline int rand_int(int bound) {
        const uint64_t ub = static_cast<uint64_t>(bound);
        const uint64_t threshold = (0ULL - ub) % ub;
        uint64_t r;
        do {
            r = next_u64();
        } while (r < threshold);
        return static_cast<int>(r % ub);
    }

    inline int draw_rune_except(int prev) {
        if (prev < 0 || prev >= N_RUNES) {
            return rand_int(N_RUNES);
        }
        int r = rand_int(N_RUNES - 1);
        return (r >= prev) ? (r + 1) : r;
    }
};

inline double get_param(const double* params, int n_params, int idx, double def_val) {
    if (params != nullptr && idx >= 0 && idx < n_params) {
        return params[idx];
    }
    return def_val;
}

inline double clamp01(double x) {
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

inline void summarize_doublets(
    const std::vector<int>& dpos,
    int& out_doublets,
    double& out_r1,
    int& out_top3_min,
    int& out_top3_sum,
    double& out_cv_gap
) {
    const int k = static_cast<int>(dpos.size());
    out_doublets = k;
    out_r1 = 0.0;
    out_top3_min = 0;
    out_top3_sum = 0;
    out_cv_gap = 0.0;
    if (k < 4) {
        return;
    }

    const int n_gaps = k - 1;
    std::vector<int> gaps(static_cast<size_t>(n_gaps));
    double sum_g = 0.0;
    for (int i = 0; i < n_gaps; ++i) {
        const int g = dpos[static_cast<size_t>(i + 1)] - dpos[static_cast<size_t>(i)];
        gaps[static_cast<size_t>(i)] = g;
        sum_g += static_cast<double>(g);
    }

    const double mean_g = sum_g / static_cast<double>(n_gaps);
    if (n_gaps >= 2 && mean_g > 0.0) {
        double var_sum = 0.0;
        for (int i = 0; i < n_gaps; ++i) {
            const double d = static_cast<double>(gaps[static_cast<size_t>(i)]) - mean_g;
            var_sum += d * d;
        }
        const double sd = std::sqrt(var_sum / static_cast<double>(n_gaps - 1));
        out_cv_gap = sd / mean_g;
    }

    // Pearson lag-1 autocorrelation matching stage_bf_t7_sessions._pearson_corr.
    const int m = n_gaps - 1;
    if (m >= 2) {
        double mx = 0.0;
        double my = 0.0;
        for (int i = 0; i < m; ++i) {
            mx += static_cast<double>(gaps[static_cast<size_t>(i)]);
            my += static_cast<double>(gaps[static_cast<size_t>(i + 1)]);
        }
        mx /= static_cast<double>(m);
        my /= static_cast<double>(m);
        double num = 0.0;
        double dx = 0.0;
        double dy = 0.0;
        for (int i = 0; i < m; ++i) {
            const double a = static_cast<double>(gaps[static_cast<size_t>(i)]) - mx;
            const double b = static_cast<double>(gaps[static_cast<size_t>(i + 1)]) - my;
            num += a * b;
            dx += a * a;
            dy += b * b;
        }
        const double denom = std::sqrt(dx * dy);
        if (denom > 0.0) {
            out_r1 = num / denom;
        }
    }

    // Max-sum consecutive 3-gap window matching stage_bf_t7_sessions._max_gap_window(k=3).
    int best_i = 0;
    int best_sum = gaps[0] + gaps[1] + gaps[2];
    int cur_sum = best_sum;
    for (int i = 1; i <= n_gaps - 3; ++i) {
        cur_sum += gaps[static_cast<size_t>(i + 2)] - gaps[static_cast<size_t>(i - 1)];
        if (cur_sum > best_sum) {
            best_sum = cur_sum;
            best_i = i;
        }
    }
    const int g0 = gaps[static_cast<size_t>(best_i)];
    const int g1 = gaps[static_cast<size_t>(best_i + 1)];
    const int g2 = gaps[static_cast<size_t>(best_i + 2)];
    out_top3_sum = best_sum;
    out_top3_min = std::min(g0, std::min(g1, g2));
}

inline int emit_with_keep_prob(Rng& rng, int prev, double keep_prob) {
    if (prev < 0) {
        return rng.rand_int(N_RUNES);
    }
    const double p_doublet = clamp01(keep_prob) / static_cast<double>(N_RUNES);
    if (rng.uniform01() < p_doublet) {
        return prev;
    }
    return rng.draw_rune_except(prev);
}

inline void sim_m0_flat_iid(
    Rng& rng,
    int stream_len,
    const double* params,
    int n_params,
    std::vector<int>& dpos
) {
    // params: [keep_prob]
    const double keep_prob = clamp01(get_param(params, n_params, 0, 0.1925));
    dpos.clear();
    int prev = -1;
    for (int i = 0; i < stream_len; ++i) {
        const int c = emit_with_keep_prob(rng, prev, keep_prob);
        if (i > 0 && c == prev) {
            dpos.push_back(i - 1);
        }
        prev = c;
    }
}

inline void sim_m1_state_reset(
    Rng& rng,
    int stream_len,
    const double* params,
    int n_params,
    std::vector<int>& dpos
) {
    // Shot-noise / exponential-relaxation state-reset renewal process:
    // Independent reset events occur with probability p_reset per rune,
    // resetting age t -> 0 (keep_prob drops immediately to keep_strict).
    // Between resets, keep_prob relaxes continuously toward keep_norm:
    //   keep(t) = keep_norm - (keep_norm - keep_strict) * exp(-t / tau)
    // This is mathematically distinct from the memoryless 2-state Markov
    // switching (constant-rate geometric dwell MMPP) in M2_two_mode_slip.
    // params: [keep_strict, keep_norm, p_reset, tau]
    const double keep_strict = clamp01(get_param(params, n_params, 0, 0.01));
    const double keep_norm = clamp01(get_param(params, n_params, 1, 0.30));
    const double p_reset = std::min(0.999, std::max(1e-7, get_param(params, n_params, 2, 0.0005)));
    const double tau = std::max(1.0, get_param(params, n_params, 3, 600.0));
    const double decay = std::exp(-1.0 / tau);

    // Initialize age since last reset from stationary Geometric(p_reset) distribution (no burn-in bias).
    const double u0 = std::max(1e-12, 1.0 - rng.uniform01());
    const int init_age = static_cast<int>(std::floor(std::log(u0) / std::log(1.0 - p_reset)));
    double relax = std::pow(decay, static_cast<double>(std::min(init_age, 100000)));

    dpos.clear();
    int prev = -1;
    for (int i = 0; i < stream_len; ++i) {
        if (rng.uniform01() < p_reset) {
            relax = 1.0; // t = 0 => keep = keep_strict
        } else {
            relax *= decay; // t -> t + 1 => exponential relaxation toward keep_norm
        }
        const double kp = clamp01(keep_norm - (keep_norm - keep_strict) * relax);
        const int c = emit_with_keep_prob(rng, prev, kp);
        if (i > 0 && c == prev) {
            dpos.push_back(i - 1);
        }
        prev = c;
    }
}

inline void sim_m2_two_mode_slip(
    Rng& rng,
    int stream_len,
    const double* params,
    int n_params,
    std::vector<int>& dpos
) {
    // Two-mode Markov slip process (MMPP):
    // Mode 0 (slip/leaky): keep_A
    // Mode 1 (locked/strict): keep_B
    // params: [keep_A, keep_B, p_01, p_10]
    const double keep_a = clamp01(get_param(params, n_params, 0, 0.34));
    const double keep_b = clamp01(get_param(params, n_params, 1, 0.03));
    const double p_01 = clamp01(get_param(params, n_params, 2, 0.00045));
    const double p_10 = clamp01(get_param(params, n_params, 3, 0.00050));
    const double pi_1 = (p_01 + p_10 > 0.0) ? (p_01 / (p_01 + p_10)) : 0.5;

    int mode = (rng.uniform01() < pi_1) ? 1 : 0;
    dpos.clear();
    int prev = -1;
    for (int i = 0; i < stream_len; ++i) {
        if (mode == 0) {
            if (rng.uniform01() < p_01) mode = 1;
        } else {
            if (rng.uniform01() < p_10) mode = 0;
        }
        const double kp = (mode == 1) ? keep_b : keep_a;
        const int c = emit_with_keep_prob(rng, prev, kp);
        if (i > 0 && c == prev) {
            dpos.push_back(i - 1);
        }
        prev = c;
    }
}

inline void sim_m3_parity_gated(
    Rng& rng,
    int stream_len,
    const double* params,
    int n_params,
    const int* word_lengths,
    const int* word_parities,
    int n_words,
    std::vector<int>& dpos
) {
    // Parity-gated generator over actual LP2 word structure:
    //   - distinct anti-doublet leak rate for even vs odd words
    //   - optional lag-5 in-word echo bias (even words: ~6.93%, odd: ~2.95%)
    //   - optional odd equal-length 1st-rune avoidance in window <= 24 runes
    // params: [keep_even, keep_odd, keep_boundary, p_echo_even, p_avoid_odd_first]
    const double keep_even = clamp01(get_param(params, n_params, 0, 0.20));
    const double keep_odd = clamp01(get_param(params, n_params, 1, 0.185));
    const double keep_boundary = clamp01(get_param(params, n_params, 2, 0.1925));
    const double p_echo_even = clamp01(get_param(params, n_params, 3, 0.0693));
    const double p_avoid_odd = clamp01(get_param(params, n_params, 4, 0.90));

    dpos.clear();
    if (word_lengths == nullptr || word_parities == nullptr || n_words <= 0) {
        // Fallback to alternating 4-rune pseudo-words if caller omitted metadata.
        int prev = -1;
        for (int i = 0; i < stream_len; ++i) {
            const int par = (i / 4) & 1;
            const double kp = (i % 4 == 0) ? keep_boundary : (par == 0 ? keep_even : keep_odd);
            const int c = emit_with_keep_prob(rng, prev, kp);
            if (i > 0 && c == prev) dpos.push_back(i - 1);
            prev = c;
        }
        return;
    }

    // Convert target total lag-5 match rate (e.g. 0.06926) into excess echo probability
    // above the 1/29 chance match rate so total rate is not inflated by +1/29.
    const double p_chance = 1.0 / static_cast<double>(N_RUNES);
    const double p_echo_excess = (p_echo_even > p_chance)
        ? clamp01((p_echo_even - p_chance) / (1.0 - p_chance))
        : 0.0;

    // Track recent odd words for 1st-rune avoidance within rd <= 24.
    std::vector<int> stream(static_cast<size_t>(stream_len), 0);
    struct OddFirst {
        int pos;
        int len;
        int first_rune;
    };
    std::vector<OddFirst> odd_hist;
    odd_hist.reserve(16);

    int pos = 0;
    int prev = -1;
    for (int w = 0; w < n_words && pos < stream_len; ++w) {
        const int wlen = std::max(1, word_lengths[w]);
        const int par = word_parities[w] & 1;
        const int wstart = pos;

        // Collect forbidden 1st runes if odd word & avoidance enabled.
        uint32_t forbid_mask = 0;
        int n_forbid = 0;
        if (par == 1 && p_avoid_odd > 0.0) {
            for (const auto& h : odd_hist) {
                if (wstart - h.pos <= 24 && h.len == wlen) {
                    const uint32_t bit = 1U << h.first_rune;
                    if ((forbid_mask & bit) == 0U) {
                        forbid_mask |= bit;
                        ++n_forbid;
                    }
                }
            }
        }

        for (int t = 0; t < wlen && pos < stream_len; ++t) {
            const double kp = (t == 0) ? keep_boundary : ((par == 0) ? keep_even : keep_odd);
            int c = 0;
            if (par == 0 && t >= 5 && rng.uniform01() < p_echo_excess) {
                // Lag-5 in-word echo on even words, still gated by anti-doublet.
                const int echo = stream[static_cast<size_t>(pos - 5)];
                if (pos > 0 && echo == prev) {
                    const double p_keep = clamp01(kp);
                    c = (rng.uniform01() < p_keep) ? echo : rng.draw_rune_except(prev);
                } else {
                    c = echo;
                }
            } else {
                c = emit_with_keep_prob(rng, prev, kp);
            }

            // Apply odd equal-length 1st-rune rejection filter (within rd <= 24).
            if (t == 0 && par == 1 && n_forbid > 0 && n_forbid < N_RUNES - 1) {
                if (((forbid_mask >> c) & 1U) != 0U && rng.uniform01() < p_avoid_odd) {
                    for (int retry = 0; retry < 12; ++retry) {
                        const int cand = emit_with_keep_prob(rng, prev, kp);
                        if (((forbid_mask >> cand) & 1U) == 0U) {
                            c = cand;
                            break;
                        }
                    }
                }
            }

            stream[static_cast<size_t>(pos)] = c;
            if (pos > 0 && c == prev) {
                dpos.push_back(pos - 1);
            }
            prev = c;
            ++pos;
        }

        if (par == 1) {
            odd_hist.push_back({wstart, wlen, stream[static_cast<size_t>(wstart)]});
            // Prune entries older than 24 runes.
            size_t keep_from = 0;
            while (keep_from < odd_hist.size() && wstart - odd_hist[keep_from].pos > 24) {
                ++keep_from;
            }
            if (keep_from > 0) {
                odd_hist.erase(odd_hist.begin(), odd_hist.begin() + static_cast<ptrdiff_t>(keep_from));
            }
        }
    }
    while (pos < stream_len) {
        const int c = emit_with_keep_prob(rng, prev, keep_boundary);
        if (pos > 0 && c == prev) dpos.push_back(pos - 1);
        prev = c;
        ++pos;
    }
}

inline void sim_m4_vdelete_vsilent_f(
    Rng& rng,
    int stream_len,
    const double* params,
    int n_params,
    std::vector<int>& dpos
) {
    // Composite physical mechanism:
    //   - V-SILENT: mod-36 keystream drops symbols >= 29 (silent prob p_silent ~ 7/36)
    //   - V-DELETE: would-be emitted doublet is dropped with prob (1 - keep_del)
    //   - F-interrupter: plaintext rune 0 (prob p_f) triggers a cooldown window of
    //     length f_cool_len where anti-doublet strictness switches to f_cool_keep.
    // params: [keep_del, p_silent, p_f, f_cool_keep, f_cool_len]
    const double keep_del = clamp01(get_param(params, n_params, 0, 0.22));
    const double p_silent = clamp01(get_param(params, n_params, 1, 7.0 / 36.0));
    const double p_f = clamp01(get_param(params, n_params, 2, 0.035));
    const double f_cool_keep = clamp01(get_param(params, n_params, 3, 0.05));
    const int f_cool_len = std::max(0, static_cast<int>(std::llround(get_param(params, n_params, 4, 16.0))));

    dpos.clear();
    int emitted = 0;
    int prev = -1;
    int cool = 0;
    const int max_raw_steps = stream_len * 4 + 1024;
    for (int step = 0; step < max_raw_steps && emitted < stream_len; ++step) {
        const bool is_f = (rng.uniform01() < p_f);
        // V-SILENT drop check (except F-interrupters bypass if unencrypted? Model silent drop first).
        if (rng.uniform01() < p_silent) {
            if (is_f && f_cool_len > 0) {
                cool = f_cool_len;
            }
            continue;
        }
        const int c = rng.rand_int(N_RUNES);
        const double kp = (cool > 0) ? f_cool_keep : keep_del;
        if (emitted > 0 && c == prev) {
            // V-DELETE: drop doublet with probability (1 - kp).
            if (rng.uniform01() >= kp) {
                if (is_f && f_cool_len > 0) {
                    cool = f_cool_len;
                }
                continue;
            }
            dpos.push_back(emitted - 1);
        }
        prev = c;
        ++emitted;
        if (cool > 0) {
            --cool;
        }
        if (is_f && f_cool_len > 0) {
            cool = f_cool_len;
        }
    }
}

inline int decrypt_mod(int c, int k, int cipher_mode, int mod) {
    int p = 0;
    if (cipher_mode == 0) { // sub: p = (c - k) mod m
        p = c - k;
        if (p < 0) p += mod;
    } else if (cipher_mode == 1) { // beaufort: p = (k - c) mod m
        p = k - c;
        if (p < 0) p += mod;
    } else { // add: p = (c + k) mod m
        p = c + k;
        if (p >= mod) p -= mod;
    }
    return p;
}

inline double score_keyskip_dp(
    const int* cipher,
    int L,
    const int* key,
    int key_len,
    int cipher_mode,
    const double* log_q_llr,
    double log_eps,
    double log_stay,
    int max_drift,
    std::vector<double>& dp_prev,
    std::vector<double>& dp_curr,
    std::vector<double>& S_arr,
    int& out_end_drift
) {
    const int D = std::min(max_drift, std::max(0, key_len - L));
    const int W = D + 1;
    for (int d = 0; d < W; ++d) {
        dp_prev[static_cast<size_t>(d)] = (d == 0) ? 0.0 : NEG_INF;
    }
    for (int i = 0; i < L; ++i) {
        const int ci = cipher[i];
        // S[d] = max_{0 <= d' <= d} (dp_prev[d'] + (d - d') * log_eps)
        S_arr[0] = dp_prev[0];
        for (int d = 1; d < W; ++d) {
            const double from_prev = S_arr[static_cast<size_t>(d - 1)] + log_eps;
            S_arr[static_cast<size_t>(d)] = std::max(dp_prev[static_cast<size_t>(d)], from_prev);
        }
        for (int d = 0; d < W; ++d) {
            const int j = i + d;
            if (j >= key_len) {
                dp_curr[static_cast<size_t>(d)] = NEG_INF;
                continue;
            }
            const int p = decrypt_mod(ci, key[j], cipher_mode, N_RUNES);
            dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + log_stay + log_q_llr[p];
        }
        dp_prev.swap(dp_curr);
    }
    double best = NEG_INF;
    int best_d = 0;
    for (int d = 0; d < W; ++d) {
        if (dp_prev[static_cast<size_t>(d)] > best) {
            best = dp_prev[static_cast<size_t>(d)];
            best_d = d;
        }
    }
    out_end_drift = best_d;
    return best;
}

inline double score_vdelete_dp(
    const int* cipher,
    int L,
    const int* key,
    int key_len,
    int cipher_mode,
    const double* log_q_llr,
    const double* log_q_prob,
    double log_del_rate,
    double log_stay,
    int max_drift,
    std::vector<double>& dp_prev,
    std::vector<double>& dp_curr,
    std::vector<double>& S_arr,
    int& out_end_drift
) {
    // V-DELETE exact HMM:
    // When key index j_skip = i + t is skipped between emitting c[i-1] and c[i],
    // the deleted plaintext rune satisfied enc(p_del, k[j_skip]) == c[i-1],
    // so skip weight is log(1 - keep_prob) + log(q[dec(c[i-1], k[j_skip])]).
    const int D = std::min(max_drift, std::max(0, key_len - L));
    const int W = D + 1;
    for (int d = 0; d < W; ++d) {
        dp_prev[static_cast<size_t>(d)] = (d == 0) ? 0.0 : NEG_INF;
    }
    for (int i = 0; i < L; ++i) {
        const int ci = cipher[i];
        const int prev_c = (i > 0) ? cipher[i - 1] : -1;
        S_arr[0] = dp_prev[0];
        for (int d = 1; d < W; ++d) {
            double skip_w = log_del_rate - std::log(static_cast<double>(N_RUNES));
            if (prev_c >= 0) {
                const int j_skip = i + d - 1;
                if (j_skip < key_len) {
                    const int p_del = decrypt_mod(prev_c, key[j_skip], cipher_mode, N_RUNES);
                    skip_w = log_del_rate + log_q_prob[p_del];
                } else {
                    skip_w = INVALID_EMIT;
                }
            } else {
                // No preceding ciphertext rune before index 0 -> forbid leading skip.
                skip_w = INVALID_EMIT;
            }
            const double from_prev = S_arr[static_cast<size_t>(d - 1)] + skip_w;
            S_arr[static_cast<size_t>(d)] = std::max(dp_prev[static_cast<size_t>(d)], from_prev);
        }
        for (int d = 0; d < W; ++d) {
            const int j = i + d;
            if (j >= key_len) {
                dp_curr[static_cast<size_t>(d)] = NEG_INF;
                continue;
            }
            const int p = decrypt_mod(ci, key[j], cipher_mode, N_RUNES);
            dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + log_stay + log_q_llr[p];
        }
        dp_prev.swap(dp_curr);
    }
    double best = NEG_INF;
    int best_d = 0;
    for (int d = 0; d < W; ++d) {
        if (dp_prev[static_cast<size_t>(d)] > best) {
            best = dp_prev[static_cast<size_t>(d)];
            best_d = d;
        }
    }
    out_end_drift = best_d;
    return best;
}

inline double score_vsilent_dp(
    const int* cipher,
    int L,
    const int* key36,
    int key_len,
    int cipher_mode,
    const double* log_q30_llr,
    const double* silent_logp,
    int max_drift,
    std::vector<double>& dp_prev,
    std::vector<double>& dp_curr,
    std::vector<double>& S_arr,
    int& out_end_drift
) {
    // V-SILENT exact generative HMM over mod-36:
    // Visible outputs are 0..28, plaintext is 0..29 (29 = space).
    // If p = dec_mod36(c, k, mode) >= 30, emission is impossible (INVALID_EMIT).
    // Silent skip at key index j has exact log-prob silent_logp[k[j] % 36] = log(1 - Z(k[j])).
    const int D = std::min(max_drift, std::max(0, key_len - L));
    const int W = D + 1;
    for (int d = 0; d < W; ++d) {
        dp_prev[static_cast<size_t>(d)] = (d == 0) ? 0.0 : NEG_INF;
    }
    for (int i = 0; i < L; ++i) {
        const int ci = cipher[i];
        S_arr[0] = dp_prev[0];
        for (int d = 1; d < W; ++d) {
            const int j_skip = i + d - 1;
            const double sk = (j_skip < key_len) ? silent_logp[key36[j_skip] % MOD36] : INVALID_EMIT;
            const double from_prev = S_arr[static_cast<size_t>(d - 1)] + sk;
            S_arr[static_cast<size_t>(d)] = std::max(dp_prev[static_cast<size_t>(d)], from_prev);
        }
        for (int d = 0; d < W; ++d) {
            const int j = i + d;
            if (j >= key_len) {
                dp_curr[static_cast<size_t>(d)] = NEG_INF;
                continue;
            }
            const int p = decrypt_mod(ci, key36[j], cipher_mode, MOD36);
            const double emit = (p <= SPACE_TOK) ? log_q30_llr[p] : INVALID_EMIT;
            dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + emit;
        }
        dp_prev.swap(dp_curr);
    }
    double best = NEG_INF;
    int best_d = 0;
    for (int d = 0; d < W; ++d) {
        if (dp_prev[static_cast<size_t>(d)] > best) {
            best = dp_prev[static_cast<size_t>(d)];
            best_d = d;
        }
    }
    out_end_drift = best_d;
    return best;
}

struct DriftTables {
    double log_eps;
    double log_stay;
    double log_del_rate;
    double log_stay_vdel;
    double log_q_prob[N_RUNES];
    double log_q_llr[N_RUNES];
    double log_q30_llr[30];
    double silent_logp[3][MOD36];
};

inline void init_drift_tables(DriftTables& dt, const double* q_probs, double p_space, double epsilon) {
    const double eps = std::min(0.49, std::max(1e-6, epsilon));
    dt.log_eps = std::log(eps);
    dt.log_stay = std::log(1.0 - eps);
    // For V-DELETE: doublet leak keep_prob ~ 0.187 => drop prob ~ 0.813 when a doublet occurs.
    dt.log_del_rate = std::log(0.813);
    dt.log_stay_vdel = std::log(1.0 - 0.02803);

    double q_norm_sum = 0.0;
    for (int r = 0; r < N_RUNES; ++r) {
        q_norm_sum += std::max(1e-12, q_probs[r]);
    }
    double q_norm[N_RUNES];
    for (int r = 0; r < N_RUNES; ++r) {
        q_norm[r] = std::max(1e-12, q_probs[r]) / q_norm_sum;
        dt.log_q_prob[r] = std::log(q_norm[r]);
        dt.log_q_llr[r] = std::log(q_norm[r] * static_cast<double>(N_RUNES));
    }

    const double ps = std::min(0.45, std::max(0.01, p_space));
    double p_eng30[30];
    for (int r = 0; r < N_RUNES; ++r) {
        p_eng30[r] = (1.0 - ps) * q_norm[r];
        dt.log_q30_llr[r] = std::log(p_eng30[r] * static_cast<double>(N_RUNES));
    }
    p_eng30[SPACE_TOK] = ps;
    dt.log_q30_llr[SPACE_TOK] = std::log(ps * static_cast<double>(N_RUNES));

    for (int cm = 0; cm < 3; ++cm) {
        for (int k = 0; k < MOD36; ++k) {
            double z = 0.0;
            for (int c = 0; c < N_RUNES; ++c) {
                const int p = decrypt_mod(c, k, cm, MOD36);
                if (p <= SPACE_TOK) {
                    z += p_eng30[p];
                }
            }
            const double p_sil = std::min(0.999999, std::max(1e-6, 1.0 - z));
            dt.silent_logp[cm][k] = std::log(p_sil);
        }
    }
}

} // namespace

extern "C" {

// Monte Carlo simulator for the 5 T7 doublet generator models:
//   0: M0_flat_iid
//   1: M1_state_reset
//   2: M2_two_mode_slip
//   3: M3_parity_gated
//   4: M4_vdelete_vsilent_f
void ce_sim_t7_models(
    int model_id,
    int stream_len,
    int n_mc,
    uint64_t seed,
    const double* params,
    int n_params,
    const int* word_lengths,
    const int* word_parities,
    int n_words,
    int* out_doublets,
    double* out_r1,
    int* out_top3_min,
    int* out_top3_sum,
    double* out_cv_gap
) {
    if (stream_len <= 0 || n_mc <= 0) {
        return;
    }
    if (out_doublets == nullptr || out_r1 == nullptr || out_top3_min == nullptr ||
        out_top3_sum == nullptr || out_cv_gap == nullptr) {
        return;
    }

    #pragma omp parallel for schedule(static)
    for (int t = 0; t < n_mc; ++t) {
        const uint64_t trial_seed =
            seed ^ (static_cast<uint64_t>(model_id + 1) * 0x9E3779B97F4A7C15ULL) ^
            (static_cast<uint64_t>(t + 1) * 0xBF58476D1CE4E5B9ULL);
        Rng rng(trial_seed);
        std::vector<int> dpos;
        dpos.reserve(160);

        switch (model_id) {
            case 0:
                sim_m0_flat_iid(rng, stream_len, params, n_params, dpos);
                break;
            case 1:
                sim_m1_state_reset(rng, stream_len, params, n_params, dpos);
                break;
            case 2:
                sim_m2_two_mode_slip(rng, stream_len, params, n_params, dpos);
                break;
            case 3:
                sim_m3_parity_gated(rng, stream_len, params, n_params, word_lengths, word_parities, n_words, dpos);
                break;
            case 4:
                sim_m4_vdelete_vsilent_f(rng, stream_len, params, n_params, dpos);
                break;
            default:
                sim_m0_flat_iid(rng, stream_len, params, n_params, dpos);
                break;
        }

        int d_cnt = 0;
        double r1 = 0.0;
        int t3_min = 0;
        int t3_sum = 0;
        double cv = 0.0;
        summarize_doublets(dpos, d_cnt, r1, t3_min, t3_sum, cv);
        out_doublets[t] = d_cnt;
        out_r1[t] = r1;
        out_top3_min[t] = t3_min;
        out_top3_sum[t] = t3_sum;
        out_cv_gap[t] = cv;
    }
}

// Batch drift-tolerant HMM scorer across (keystreams x cipher probes x cipher modes).
// mode_kind:
//   0: keyskip_eps003 (mod 29, skip prob = epsilon)
//   1: v_delete       (mod 29, exact doublet-triggered deletion prob using prev cipher rune)
//   2: v_silent       (mod 36, exact silent-symbol skip prob 1 - Z(k[j]), space = 29)
// Outputs written in row-major order [key_idx * (n_ciphers * n_cmodes) + c_idx * n_cmodes + m_idx].
void ce_score_drift_batch(
    const int* keys,           // [n_keys * key_len]
    int n_keys,
    int key_len,
    const int* ciphers,        // [n_ciphers * max_cipher_len]
    const int* cipher_lens,    // [n_ciphers]
    int n_ciphers,
    int max_cipher_len,
    const int* cipher_modes,   // [n_cmodes] values in {0:sub, 1:beaufort, 2:add}
    int n_cmodes,
    const double* q_probs,     // [29] LP1 rune unigram probs
    double p_space,            // space prob for v_silent (e.g. 0.183)
    int mode_kind,             // 0: keyskip_eps003, 1: v_delete, 2: v_silent
    double epsilon,            // drift rate (0.03 for keyskip/v_delete)
    int max_drift,             // max key-cipher offset D
    double* out_scores,        // [n_keys * n_ciphers * n_cmodes]
    int* out_end_drifts        // [n_keys * n_ciphers * n_cmodes] (nullable)
) {
    if (n_keys <= 0 || n_ciphers <= 0 || n_cmodes <= 0 || key_len <= 0 || max_cipher_len <= 0) {
        return;
    }
    if (keys == nullptr || ciphers == nullptr || cipher_lens == nullptr ||
        cipher_modes == nullptr || q_probs == nullptr || out_scores == nullptr) {
        return;
    }

    DriftTables dt;
    init_drift_tables(dt, q_probs, p_space, epsilon);

    const int W = std::max(1, max_drift + 1);

    #pragma omp parallel
    {
        std::vector<double> dp_prev(static_cast<size_t>(W));
        std::vector<double> dp_curr(static_cast<size_t>(W));
        std::vector<double> S_arr(static_cast<size_t>(W));

        #pragma omp for schedule(dynamic, 4)
        for (int ki = 0; ki < n_keys; ++ki) {
            const int* key_ptr = keys + static_cast<size_t>(ki) * static_cast<size_t>(key_len);
            const size_t key_base = static_cast<size_t>(ki) * static_cast<size_t>(n_ciphers) * static_cast<size_t>(n_cmodes);
            for (int ci = 0; ci < n_ciphers; ++ci) {
                const int L = cipher_lens[ci];
                const int* c_ptr = ciphers + static_cast<size_t>(ci) * static_cast<size_t>(max_cipher_len);
                const size_t c_base = key_base + static_cast<size_t>(ci) * static_cast<size_t>(n_cmodes);
                for (int mi = 0; mi < n_cmodes; ++mi) {
                    const int cm = cipher_modes[mi];
                    double score = NEG_INF;
                    int end_d = 0;
                    if (L > 0 && L <= key_len) {
                        if (mode_kind == 0) {
                            score = score_keyskip_dp(
                                c_ptr, L, key_ptr, key_len, cm, dt.log_q_llr,
                                dt.log_eps, dt.log_stay, max_drift, dp_prev, dp_curr, S_arr, end_d
                            );
                        } else if (mode_kind == 1) {
                            score = score_vdelete_dp(
                                c_ptr, L, key_ptr, key_len, cm, dt.log_q_llr, dt.log_q_prob,
                                dt.log_del_rate, dt.log_stay_vdel, max_drift, dp_prev, dp_curr, S_arr, end_d
                            );
                        } else {
                            score = score_vsilent_dp(
                                c_ptr, L, key_ptr, key_len, cm, dt.log_q30_llr,
                                dt.silent_logp[cm % 3], max_drift, dp_prev, dp_curr, S_arr, end_d
                            );
                        }
                    }
                    out_scores[c_base + static_cast<size_t>(mi)] = score;
                    if (out_end_drifts != nullptr) {
                        out_end_drifts[c_base + static_cast<size_t>(mi)] = end_d;
                    }
                }
            }
        }
    }
}

// Single-pair Viterbi backtracking matching ce_score_drift_batch exactly.
// Outputs out_key_idx[i] = i + d_i aligned to cipher[i], plus score and end_drift.
void ce_backtrack_drift(
    const int* key,
    int key_len,
    const int* cipher,
    int L,
    int cipher_mode,
    const double* q_probs,
    double p_space,
    int mode_kind,
    double epsilon,
    int max_drift,
    int* out_key_idx,
    double* out_score,
    int* out_end_drift
) {
    if (key == nullptr || cipher == nullptr || q_probs == nullptr || out_key_idx == nullptr ||
        L <= 0 || key_len < L) {
        if (out_score != nullptr) *out_score = NEG_INF;
        if (out_end_drift != nullptr) *out_end_drift = 0;
        return;
    }

    DriftTables dt;
    init_drift_tables(dt, q_probs, p_space, epsilon);

    const int D = std::min(max_drift, std::max(0, key_len - L));
    const int W = D + 1;
    const int cm = cipher_mode % 3;
    std::vector<double> dp_prev(static_cast<size_t>(W), NEG_INF);
    std::vector<double> dp_curr(static_cast<size_t>(W), NEG_INF);
    std::vector<double> S_arr(static_cast<size_t>(W), NEG_INF);
    std::vector<uint8_t> back_skip(static_cast<size_t>(L) * static_cast<size_t>(W), 0);

    dp_prev[0] = 0.0;
    for (int i = 0; i < L; ++i) {
        const int ci = cipher[i];
        const int prev_c = (i > 0) ? cipher[i - 1] : -1;
        uint8_t* brow = back_skip.data() + static_cast<size_t>(i) * static_cast<size_t>(W);
        S_arr[0] = dp_prev[0];
        brow[0] = 0;

        for (int d = 1; d < W; ++d) {
            double skip_w = INVALID_EMIT;
            if (mode_kind == 0) {
                skip_w = dt.log_eps;
            } else if (mode_kind == 1) {
                if (prev_c >= 0) {
                    const int j_skip = i + d - 1;
                    if (j_skip < key_len) {
                        const int p_del = decrypt_mod(prev_c, key[j_skip], cm, N_RUNES);
                        skip_w = dt.log_del_rate + dt.log_q_prob[p_del];
                    }
                }
            } else {
                const int j_skip = i + d - 1;
                if (j_skip < key_len) {
                    skip_w = dt.silent_logp[cm][key[j_skip] % MOD36];
                }
            }
            const double from_prev = S_arr[static_cast<size_t>(d - 1)] + skip_w;
            if (from_prev > dp_prev[static_cast<size_t>(d)]) {
                S_arr[static_cast<size_t>(d)] = from_prev;
                brow[d] = 1;
            } else {
                S_arr[static_cast<size_t>(d)] = dp_prev[static_cast<size_t>(d)];
                brow[d] = 0;
            }
        }

        for (int d = 0; d < W; ++d) {
            const int j = i + d;
            if (j >= key_len) {
                dp_curr[static_cast<size_t>(d)] = NEG_INF;
                continue;
            }
            if (mode_kind == 0) {
                const int p = decrypt_mod(ci, key[j], cm, N_RUNES);
                dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + dt.log_stay + dt.log_q_llr[p];
            } else if (mode_kind == 1) {
                const int p = decrypt_mod(ci, key[j], cm, N_RUNES);
                dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + dt.log_stay_vdel + dt.log_q_llr[p];
            } else {
                const int p = decrypt_mod(ci, key[j], cm, MOD36);
                const double emit = (p <= SPACE_TOK) ? dt.log_q30_llr[p] : INVALID_EMIT;
                dp_curr[static_cast<size_t>(d)] = S_arr[static_cast<size_t>(d)] + emit;
            }
        }
        dp_prev.swap(dp_curr);
    }

    double best = NEG_INF;
    int best_d = 0;
    for (int d = 0; d < W; ++d) {
        if (dp_prev[static_cast<size_t>(d)] > best) {
            best = dp_prev[static_cast<size_t>(d)];
            best_d = d;
        }
    }
    if (out_score != nullptr) *out_score = best;
    if (out_end_drift != nullptr) *out_end_drift = best_d;

    int d = best_d;
    for (int i = L - 1; i >= 0; --i) {
        out_key_idx[i] = i + d;
        const uint8_t* brow = back_skip.data() + static_cast<size_t>(i) * static_cast<size_t>(W);
        while (d > 0 && brow[d] == 1) {
            --d;
        }
    }
}

} // extern "C"

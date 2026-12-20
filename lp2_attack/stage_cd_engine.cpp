// Stage CD C++/OpenMP engine:
//   - Exact CPython 2.7 MT19937 (init_by_array([seed & 0xFFFFFFFF]))
//   - Banded sliding-drift DP scorer for exact / keyskip1 / keyskip2 / v_delete / v_silent
//   - OpenMP permutation engine for affine lag rules and lag coincidences
//
// Exports:
//   cd_mt19937_generate
//   cd_mt19937_drift_score
//   cd_affine_lag_perms

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int kMtN = 624;
constexpr int kMtM = 397;
constexpr uint32_t kMtMatrixA = 0x9908B0DFU;
constexpr uint32_t kMtUpperMask = 0x80000000U;
constexpr uint32_t kMtLowerMask = 0x7FFFFFFFU;

class Py27MT19937 {
public:
    explicit Py27MT19937(uint32_t seed) {
        mt_[0] = 19650218U;
        for (int mti = 1; mti < kMtN; ++mti) {
            mt_[mti] = 1812433253U * (mt_[mti - 1] ^ (mt_[mti - 1] >> 30)) + static_cast<uint32_t>(mti);
        }
        uint32_t init_key[1] = {seed};
        int i = 1;
        int j = 0;
        for (int k = kMtN; k > 0; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525U)) + init_key[j] + static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= kMtN) {
                mt_[0] = mt_[kMtN - 1];
                i = 1;
            }
            if (j >= 1) {
                j = 0;
            }
        }
        for (int k = kMtN - 1; k > 0; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
            ++i;
            if (i >= kMtN) {
                mt_[0] = mt_[kMtN - 1];
                i = 1;
            }
        }
        mt_[0] = 0x80000000U;
        mti_ = kMtN;
    }

    uint32_t genrand_int32() {
        if (mti_ >= kMtN) {
            twist();
        }
        uint32_t y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680U;
        y ^= (y << 15) & 0xEFC60000U;
        y ^= (y >> 18);
        return y;
    }

    double genrand_res53() {
        uint32_t a = genrand_int32() >> 5;
        uint32_t b = genrand_int32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
    }

    int32_t randbelow(int32_t n) {
        int bits = 0;
        uint32_t tmp = static_cast<uint32_t>(n);
        while (tmp > 0) {
            ++bits;
            tmp >>= 1;
        }
        int shift = 32 - bits;
        uint32_t r = genrand_int32() >> shift;
        while (r >= static_cast<uint32_t>(n)) {
            r = genrand_int32() >> shift;
        }
        return static_cast<int32_t>(r);
    }

    int32_t next_reduced(int32_t reducer) {
        switch (reducer) {
            case 0: return static_cast<int32_t>(genrand_res53() * 29.0);
            case 1: return static_cast<int32_t>(genrand_int32() % 29U);
            case 2: return randbelow(29);
            case 3: return static_cast<int32_t>(genrand_res53() * 36.0);
            default: return static_cast<int32_t>(genrand_res53() * 29.0);
        }
    }

private:
    void twist() {
        for (int kk = 0; kk < kMtN - kMtM; ++kk) {
            uint32_t y = (mt_[kk] & kMtUpperMask) | (mt_[kk + 1] & kMtLowerMask);
            mt_[kk] = mt_[kk + kMtM] ^ (y >> 1) ^ ((y & 1U) ? kMtMatrixA : 0U);
        }
        for (int kk = kMtN - kMtM; kk < kMtN - 1; ++kk) {
            uint32_t y = (mt_[kk] & kMtUpperMask) | (mt_[kk + 1] & kMtLowerMask);
            mt_[kk] = mt_[kk + (kMtM - kMtN)] ^ (y >> 1) ^ ((y & 1U) ? kMtMatrixA : 0U);
        }
        uint32_t y = (mt_[kMtN - 1] & kMtUpperMask) | (mt_[0] & kMtLowerMask);
        mt_[kMtN - 1] = mt_[kMtM - 1] ^ (y >> 1) ^ ((y & 1U) ? kMtMatrixA : 0U);
        mti_ = 0;
    }

    uint32_t mt_[kMtN];
    int mti_;
};

inline int32_t decrypt_step(int32_t c, int32_t k, int32_t sign_mode, int32_t mod_val) {
    int32_t p = 0;
    if (sign_mode == 0) {
        // Encryption: c = (p + k) % mod => Decryption: p = (c - k) % mod
        p = c - k;
    } else if (sign_mode == 1) {
        // Encryption: c = (p - k) % mod => Decryption: p = (c + k) % mod
        p = c + k;
    } else {
        // Beaufort: c = (k - p) % mod => Decryption: p = (k - c) % mod
        p = k - c;
    }
    p %= mod_val;
    if (p < 0) {
        p += mod_val;
    }
    return p;
}

inline double emit_llr(
    int32_t c,
    int32_t k,
    int32_t sign_mode,
    int32_t mod_val,
    const double* log_prof,
    double invalid_penalty
) {
    int32_t p = decrypt_step(c, k, sign_mode, mod_val);
    if (p < 29) {
        return log_prof[p];
    }
    if (p == 29 && mod_val > 29) {
        return log_prof[29];
    }
    return invalid_penalty;
}

inline int32_t max_step_for_mode(int32_t drift_mode) {
    switch (drift_mode) {
        case 0: return 0; // exact
        case 1: return 1; // keyskip1
        case 2: return 2; // keyskip2
        case 3: return 3; // v_delete
        case 4: return 6; // v_silent
        default: return 0;
    }
}

struct LazyKeyStream {
    bool use_mt;
    Py27MT19937 rng;
    int32_t reducer;
    const int32_t* explicit_key;
    int32_t key_len;
    std::vector<int32_t> cache;

    LazyKeyStream(uint32_t seed, int32_t red)
        : use_mt(true), rng(seed), reducer(red), explicit_key(nullptr), key_len(0) {
        cache.reserve(4096);
    }

    LazyKeyStream(const int32_t* key_ptr, int32_t klen)
        : use_mt(false), rng(0U), reducer(0), explicit_key(key_ptr), key_len(klen) {}

    inline int32_t at(int64_t idx) {
        if (!use_mt) {
            int64_t m = idx % key_len;
            if (m < 0) {
                m += key_len;
            }
            return explicit_key[m];
        }
        if (idx < 0) {
            return 0;
        }
        size_t uidx = static_cast<size_t>(idx);
        if (uidx >= cache.size()) {
            size_t old_sz = cache.size();
            size_t target = uidx + 1;
            if (target < old_sz + 256) {
                target = old_sz + 256;
            }
            cache.resize(target);
            for (size_t t = old_sz; t < target; ++t) {
                cache[t] = rng.next_reduced(reducer);
            }
        }
        return cache[uidx];
    }
};

// Simple fast SplitMix64 + xoshiro256** PRNG for thread-local permutations.
struct FastRng {
    uint64_t s[4];

    static inline uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    explicit FastRng(uint64_t seed) {
        uint64_t x = seed;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(x);
        }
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

    inline uint32_t next_bounded(uint32_t bound) {
        // Lemire fast range reduction (unbiased enough for large permutation counts).
        return static_cast<uint32_t>((static_cast<unsigned __int128>(next_u64()) * bound) >> 64);
    }
};

} // namespace

extern "C" {

int cd_mt19937_generate(
    uint32_t seed,
    int32_t length,
    int32_t reducer,
    int32_t* out_stream
) {
    if (length < 0 || (length > 0 && !out_stream)) {
        return -1;
    }
    if (reducer < 0 || reducer > 3) {
        return -2;
    }
    Py27MT19937 rng(seed);
    for (int32_t i = 0; i < length; ++i) {
        out_stream[i] = rng.next_reduced(reducer);
    }
    return 0;
}

int cd_mt19937_drift_score(
    const int32_t* cipher,
    int32_t cipher_len,
    const double* log_prof,
    const int32_t* keys_flat,
    const uint32_t* seeds,
    int32_t n_keys,
    int32_t key_len,
    int32_t use_mt,
    int32_t reducer,
    int32_t sign_mode,
    int32_t drift_mode,
    int32_t mod_val,
    int32_t start_offset,
    int32_t band_half,
    double skip_penalty,
    double invalid_penalty,
    double* out_scores,
    double* out_mean_scores,
    int32_t* out_final_drift,
    int32_t* out_skips
) {
    if (!cipher || cipher_len <= 0 || !log_prof || n_keys <= 0) {
        return -1;
    }
    if (!out_scores || !out_mean_scores || !out_final_drift || !out_skips) {
        return -2;
    }
    if (use_mt) {
        if (!seeds || reducer < 0 || reducer > 3) {
            return -3;
        }
    } else {
        if (!keys_flat || key_len <= 0) {
            return -4;
        }
    }
    if (sign_mode < 0 || sign_mode > 2 || drift_mode < 0 || drift_mode > 4) {
        return -5;
    }
    if (mod_val != 29 && mod_val != 36) {
        return -6;
    }

    const int32_t max_step = max_step_for_mode(drift_mode);
    const int32_t eff_half = (drift_mode == 0) ? 0 : std::max(8, band_half);
    const int32_t width = 2 * eff_half + 1;
    const int32_t init_max_d = (drift_mode == 4) ? std::min(width - 1, 8) : 0;
    const double neg_inf = -1e300;
    const int64_t off64 = static_cast<int64_t>(start_offset);

    #pragma omp parallel for schedule(dynamic, 1) if (n_keys > 1)
    for (int32_t ki = 0; ki < n_keys; ++ki) {
        LazyKeyStream ks = use_mt
            ? LazyKeyStream(seeds[ki], reducer)
            : LazyKeyStream(keys_flat + static_cast<int64_t>(ki) * key_len, key_len);

        if (drift_mode == 0) {
            double total = 0.0;
            for (int32_t i = 0; i < cipher_len; ++i) {
                int32_t k = ks.at(off64 + i);
                total += emit_llr(cipher[i], k, sign_mode, mod_val, log_prof, invalid_penalty);
            }
            out_scores[ki] = total;
            out_mean_scores[ki] = total / static_cast<double>(cipher_len);
            out_final_drift[ki] = 0;
            out_skips[ki] = 0;
            continue;
        }

        std::vector<double> dp_prev(width, neg_inf);
        std::vector<double> dp_cur(width, neg_inf);
        std::vector<int32_t> sk_prev(width, 0);
        std::vector<int32_t> sk_cur(width, 0);

        int64_t base_prev = 0;
        for (int32_t d = 0; d <= init_max_d; ++d) {
            int32_t k = ks.at(off64 + d);
            dp_prev[d] = -static_cast<double>(d) * skip_penalty
                       + emit_llr(cipher[0], k, sign_mode, mod_val, log_prof, invalid_penalty);
            sk_prev[d] = d;
        }

        for (int32_t i = 1; i < cipher_len; ++i) {
            int32_t best_rel = 0;
            double best_val = dp_prev[0];
            for (int32_t r = 1; r < width; ++r) {
                if (dp_prev[r] > best_val) {
                    best_val = dp_prev[r];
                    best_rel = r;
                }
            }
            int64_t best_d = base_prev + best_rel;
            int64_t base_cur = std::max(base_prev, best_d - eff_half);
            const int32_t ci = cipher[i];

            for (int32_t r_cur = 0; r_cur < width; ++r_cur) {
                int64_t d_cur = base_cur + r_cur;
                int64_t d_lo = std::max(base_prev, d_cur - max_step);
                int64_t d_hi = std::min(base_prev + width - 1, d_cur);
                if (d_lo > d_hi) {
                    dp_cur[r_cur] = neg_inf;
                    sk_cur[r_cur] = 0;
                    continue;
                }
                double best_pred = neg_inf;
                int32_t best_sk = 0;
                for (int64_t d_p = d_lo; d_p <= d_hi; ++d_p) {
                    int32_t r_p = static_cast<int32_t>(d_p - base_prev);
                    double prev_v = dp_prev[r_p];
                    if (prev_v <= neg_inf * 0.5) {
                        continue;
                    }
                    int32_t step = static_cast<int32_t>(d_cur - d_p);
                    double cand = prev_v - static_cast<double>(step) * skip_penalty;
                    if (cand > best_pred) {
                        best_pred = cand;
                        best_sk = sk_prev[r_p] + step;
                    }
                }
                if (best_pred <= neg_inf * 0.5) {
                    dp_cur[r_cur] = neg_inf;
                    sk_cur[r_cur] = 0;
                } else {
                    int32_t k = ks.at(off64 + static_cast<int64_t>(i) + d_cur);
                    dp_cur[r_cur] = best_pred + emit_llr(ci, k, sign_mode, mod_val, log_prof, invalid_penalty);
                    sk_cur[r_cur] = best_sk;
                }
            }

            dp_prev.swap(dp_cur);
            sk_prev.swap(sk_cur);
            base_prev = base_cur;
        }

        int32_t final_rel = 0;
        double final_best = dp_prev[0];
        for (int32_t r = 1; r < width; ++r) {
            if (dp_prev[r] > final_best) {
                final_best = dp_prev[r];
                final_rel = r;
            }
        }
        out_scores[ki] = final_best;
        out_mean_scores[ki] = final_best / static_cast<double>(cipher_len);
        out_final_drift[ki] = static_cast<int32_t>(base_prev + final_rel);
        out_skips[ki] = sk_prev[final_rel];
    }

    return 0;
}

int cd_affine_lag_perms(
    const int32_t* runes,
    const int32_t* pair_valid,
    int32_t n_runes,
    int32_t lag,
    int32_t affine_a,
    int32_t affine_b,
    int32_t test_kind,
    int32_t n_perms,
    uint64_t rng_seed,
    int32_t* out_obs_matches,
    int32_t* out_obs_total,
    double* out_perm_mean,
    double* out_perm_std,
    int32_t* out_ge_count,
    int32_t* out_le_count,
    int32_t* out_two_sided_count
) {
    if (!runes || n_runes <= 0 || lag <= 0 || lag >= n_runes || n_perms < 0) {
        return -1;
    }
    if (test_kind != 0 && test_kind != 1) {
        return -2;
    }
    if (!out_obs_matches || !out_obs_total || !out_perm_mean || !out_perm_std ||
        !out_ge_count || !out_le_count || !out_two_sided_count) {
        return -3;
    }

    const int32_t n_pairs = n_runes - lag;
    int32_t target_lut[29];
    int32_t a_mod = ((affine_a % 29) + 29) % 29;
    int32_t b_mod = ((affine_b % 29) + 29) % 29;
    for (int32_t r = 0; r < 29; ++r) {
        if (test_kind == 0) {
            target_lut[r] = (a_mod + b_mod * r) % 29;
        } else {
            target_lut[r] = r;
        }
    }

    int32_t obs_matches = 0;
    int32_t obs_total = 0;
    std::vector<int32_t> valid_indices;
    if (pair_valid) {
        valid_indices.reserve(n_pairs);
        for (int32_t i = 0; i < n_pairs; ++i) {
            if (pair_valid[i]) {
                valid_indices.push_back(i);
                ++obs_total;
                int32_t r0 = runes[i];
                if (r0 >= 0 && r0 < 29 && runes[i + lag] == target_lut[r0]) {
                    ++obs_matches;
                }
            }
        }
    } else {
        obs_total = n_pairs;
        for (int32_t i = 0; i < n_pairs; ++i) {
            int32_t r0 = runes[i];
            if (r0 >= 0 && r0 < 29 && runes[i + lag] == target_lut[r0]) {
                ++obs_matches;
            }
        }
    }

    *out_obs_matches = obs_matches;
    *out_obs_total = obs_total;

    if (n_perms == 0 || obs_total == 0) {
        *out_perm_mean = 0.0;
        *out_perm_std = 0.0;
        *out_ge_count = 0;
        *out_le_count = 0;
        *out_two_sided_count = 0;
        return 0;
    }

    std::vector<int32_t> perm_counts(n_perms, 0);
    int32_t ge_count = 0;
    int32_t le_count = 0;

    #pragma omp parallel reduction(+:ge_count,le_count)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        FastRng rng(rng_seed ^ (static_cast<uint64_t>(tid + 1) * 0xD1B54A32D192ED03ULL));
        std::vector<int32_t> buf(runes, runes + n_runes);

        #pragma omp for schedule(static)
        for (int32_t p = 0; p < n_perms; ++p) {
            // Re-shuffle buf in place (uniform random permutation of the exact multiset).
            for (int32_t i = n_runes - 1; i > 0; --i) {
                uint32_t j = rng.next_bounded(static_cast<uint32_t>(i + 1));
                std::swap(buf[i], buf[j]);
            }
            int32_t cnt = 0;
            if (pair_valid) {
                for (int32_t idx : valid_indices) {
                    int32_t r0 = buf[idx];
                    if (r0 >= 0 && r0 < 29 && buf[idx + lag] == target_lut[r0]) {
                        ++cnt;
                    }
                }
            } else {
                for (int32_t i = 0; i < n_pairs; ++i) {
                    int32_t r0 = buf[i];
                    if (r0 >= 0 && r0 < 29 && buf[i + lag] == target_lut[r0]) {
                        ++cnt;
                    }
                }
            }
            perm_counts[p] = cnt;
            if (cnt >= obs_matches) {
                ++ge_count;
            }
            if (cnt <= obs_matches) {
                ++le_count;
            }
        }
    }

    double sum = 0.0;
    for (int32_t p = 0; p < n_perms; ++p) {
        sum += static_cast<double>(perm_counts[p]);
    }
    double mean = sum / static_cast<double>(n_perms);
    double var_sum = 0.0;
    int32_t two_sided = 0;
    const double obs_dev = std::fabs(static_cast<double>(obs_matches) - mean);
    for (int32_t p = 0; p < n_perms; ++p) {
        double d = static_cast<double>(perm_counts[p]) - mean;
        var_sum += d * d;
        if (std::fabs(d) >= obs_dev - 1e-12) {
            ++two_sided;
        }
    }
    double std_dev = (n_perms > 1) ? std::sqrt(var_sum / static_cast<double>(n_perms - 1)) : 0.0;

    *out_perm_mean = mean;
    *out_perm_std = std_dev;
    *out_ge_count = ge_count;
    *out_le_count = le_count;
    *out_two_sided_count = two_sided;
    return 0;
}

} // extern "C"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace {

constexpr int N_RUNES = 29;
constexpr uint64_t JAVA_A = 0x5DEECE66DULL;
constexpr uint64_t JAVA_C = 0xBULL;
constexpr uint64_t MASK48 = (1ULL << 48) - 1ULL;

using i128 = __int128_t;
using u128 = __uint128_t;

inline int decrypt_step(int c, int k, int mode) {
    int p;
    if (mode == 0) { // sub: p = (c - k) mod 29
        p = c - k;
        if (p < 0) p += N_RUNES;
    } else if (mode == 1) { // beaufort: p = (k - c) mod 29
        p = k - c;
        if (p < 0) p += N_RUNES;
    } else { // add: p = (c + k) mod 29
        p = c + k;
        if (p >= N_RUNES) p -= N_RUNES;
    }
    return p;
}

inline void build_emit_table(const double* q, double eps, int mode, double* emit) {
    const double one_m_eps = 1.0 - eps;
    for (int c = 0; c < N_RUNES; ++c) {
        for (int k = 0; k < N_RUNES; ++k) {
            int p = decrypt_step(c, k, mode);
            emit[c * N_RUNES + k] = one_m_eps * (29.0 * q[p]) + eps;
        }
    }
}

// Fast drift-tolerant Forward HMM over drift d = j - i in [0 .. max_drift - 1].
// Uses dj in {0 (stay, prob p_stay), 1 (normal, prob p_adv), 2 (skip, prob p_skip)}.
double score_drift_hmm(
    const int* cipher,
    int len,
    const int* key,
    int key_len,
    const double* emit,
    int max_drift,
    double p_stay = 0.005,
    double p_adv = 0.965,
    double p_skip = 0.030
) {
    if (len <= 0 || key_len <= 0) return 0.0;
    if (max_drift > 512) max_drift = 512;
    double cur[512];
    double nxt[512];
    std::memset(cur, 0, static_cast<size_t>(max_drift) * sizeof(double));

    // Step i = 0, d = 0 (j = 0)
    double em0 = emit[cipher[0] * N_RUNES + key[0]];
    if (em0 <= 0.0) em0 = 1e-12;
    double total_ll = std::log(em0);
    cur[0] = 1.0;

    int active_min = 0;
    int active_max = 1;
    for (int i = 1; i < len; ++i) {
        const int c = cipher[i];
        const double* em_row = emit + c * N_RUNES;
        const int nmin = std::max(0, active_min - 1);
        const int nmax = std::min(max_drift, active_max + 2);
        std::memset(nxt + nmin, 0, static_cast<size_t>(nmax - nmin) * sizeof(double));

        for (int d = active_min; d < active_max; ++d) {
            double v = cur[d];
            if (v < 1e-300) continue;
            nxt[d] += v * p_adv;
            if (d + 1 < max_drift) nxt[d + 1] += v * p_skip;
            else nxt[d] += v * p_skip;
            if (d > 0) nxt[d - 1] += v * p_stay;
            else nxt[0] += v * p_stay;
        }

        double sum = 0.0;
        for (int d = nmin; d < nmax; ++d) {
            int j = i + d;
            if (j < key_len) {
                nxt[d] *= em_row[key[j]];
            }
            sum += nxt[d];
        }
        if (sum <= 0.0) return -1e9;
        total_ll += std::log(sum);
        double inv = 1.0 / sum;
        int new_min = nmax;
        int new_max = nmin + 1;
        for (int d = nmin; d < nmax; ++d) {
            double val = nxt[d] * inv;
            cur[d] = val;
            if (val > 1e-15) {
                if (d < new_min) new_min = d;
                new_max = d + 1;
            }
        }
        if (new_min >= new_max) {
            new_min = nmin;
            new_max = std::min(max_drift, nmin + 1);
        }
        active_min = new_min;
        active_max = new_max;
    }
    return total_ll;
}

double score_raw_ll(const int* cipher, int len, const int* key, int key_len, const double* emit) {
    int n = std::min(len, key_len);
    double ll = 0.0;
    for (int i = 0; i < n; ++i) {
        ll += std::log(emit[cipher[i] * N_RUNES + key[i]]);
    }
    return ll;
}

// Log-free fast prefix Forward HMM for len <= 64 (avoids per-step std::log and divisions)
double score_drift_hmm_fast(
    const int* cipher,
    int len,
    const int* key,
    int key_len,
    const double* emit,
    int max_drift = 8,
    double p_stay = 0.005,
    double p_adv = 0.965,
    double p_skip = 0.030
) {
    if (len <= 0 || key_len <= 0) return 0.0;
    double cur[16] = {0.0};
    double nxt[16] = {0.0};
    cur[0] = emit[cipher[0] * N_RUNES + key[0]];
    if (cur[0] <= 0.0) cur[0] = 1e-12;
    int active_max = 1;
    for (int i = 1; i < len; ++i) {
        const double* em_row = emit + cipher[i] * N_RUNES;
        const int nmax = std::min(max_drift, active_max + 2);
        std::memset(nxt, 0, static_cast<size_t>(nmax) * sizeof(double));
        for (int d = 0; d < active_max; ++d) {
            double v = cur[d];
            nxt[d] += v * p_adv;
            nxt[d + 1 < max_drift ? d + 1 : d] += v * p_skip;
            nxt[d > 0 ? d - 1 : 0] += v * p_stay;
        }
        for (int d = 0; d < nmax; ++d) {
            int j = i + d;
            cur[d] = (j < key_len) ? (nxt[d] * em_row[key[j]]) : nxt[d];
        }
        active_max = nmax;
    }
    double sum = 0.0;
    for (int d = 0; d < active_max; ++d) sum += cur[d];
    return (sum > 0.0) ? std::log(sum) : -1e9;
}

// 3-stage cascade scorer: L1=64 -> L2=256 -> L3=full
inline double score_cascade_hmm(
    const int* cipher,
    int cipher_len,
    const int* key,
    int key_len,
    const double* emit,
    double& out_raw_ll
) {
    const int l1 = std::min(cipher_len, 64);
    double r1 = score_raw_ll(cipher, l1, key, key_len, emit);
    double h1 = score_drift_hmm(cipher, l1, key, key_len, emit, 12);
    double m1 = std::max(r1, h1);
    if (cipher_len <= 64) {
        out_raw_ll = r1;
        return m1;
    }
    if (m1 < 1.0) {
        out_raw_ll = r1;
        return m1;
    }
    const int l2 = std::min(cipher_len, 256);
    if (l2 > l1) {
        double r2 = score_raw_ll(cipher, l2, key, key_len, emit);
        double h2 = score_drift_hmm(cipher, l2, key, key_len, emit, 24);
        double m2 = std::max(r2, h2);
        if (cipher_len <= 256) {
            out_raw_ll = r2;
            return m2;
        }
        if (m2 < 10.0) {
            out_raw_ll = r2;
            return m2;
        }
    }
    double r3 = score_raw_ll(cipher, cipher_len, key, key_len, emit);
    double h3 = score_drift_hmm(cipher, cipher_len, key, key_len, emit, 512);
    out_raw_ll = r3;
    return std::max(r3, h3);
}

// =========================================================================
// PRNG Generators
// =========================================================================

// 1. glibc random() TYPE_3
inline void glibc_srandom(uint32_t seed, uint32_t st[31], int& fptr, int& rptr) {
    int32_t word = static_cast<int32_t>(seed);
    if (word == 0) word = 1;
    st[0] = static_cast<uint32_t>(word);
    for (int i = 1; i < 31; ++i) {
        int32_t hi = word / 127773;
        int32_t lo = word % 127773;
        word = 16807 * lo - 2836 * hi;
        if (word < 0) word += 2147483647;
        st[i] = static_cast<uint32_t>(word);
    }
    fptr = 3;
    rptr = 0;
    for (int i = 0; i < 310; ++i) {
        st[fptr] += st[rptr];
        if (++fptr >= 31) fptr = 0;
        if (++rptr >= 31) rptr = 0;
    }
}

inline uint32_t glibc_next(uint32_t st[31], int& fptr, int& rptr) {
    st[fptr] += st[rptr];
    uint32_t res = (st[fptr] >> 1) & 0x7FFFFFFFU;
    if (++fptr >= 31) fptr = 0;
    if (++rptr >= 31) rptr = 0;
    return res;
}

// 2. Java Random.nextInt(29)
inline int java_next_int29_step(uint64_t& st) {
    while (true) {
        st = (st * JAVA_A + JAVA_C) & MASK48;
        uint64_t u = st >> 17;
        uint64_t r = u % 29ULL;
        if (u - r + 28ULL < (1ULL << 31)) {
            return static_cast<int>(r);
        }
    }
}

// 3. MT19937 helpers (standard + PHP legacy bug + partial twist)
inline void mt_init_genrand(uint32_t seed, uint32_t mt[624], int limit = 624) {
    mt[0] = seed;
    for (int i = 1; i < limit; ++i) {
        mt[i] = 1812433253U * (mt[i - 1] ^ (mt[i - 1] >> 30)) + static_cast<uint32_t>(i);
    }
}

inline void mt_init_by_array_u32(uint32_t key_val, uint32_t mt[624]) {
    mt_init_genrand(19650218U, mt, 624);
    int i = 1;
    for (int k = 0; k < 624; ++k) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525U)) + key_val;
        ++i;
        if (i >= 624) {
            mt[0] = mt[623];
            i = 1;
        }
    }
    for (int k = 0; k < 623; ++k) {
        mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941U)) - static_cast<uint32_t>(i);
        ++i;
        if (i >= 624) {
            mt[0] = mt[623];
            i = 1;
        }
    }
    mt[0] = 0x80000000U;
}

inline void mt_twist(uint32_t mt[624], bool php_bug, int count = 624) {
    for (int i = 0; i < count; ++i) {
        int i1 = (i + 1 < 624) ? (i + 1) : 0;
        int im = (i + 397 < 624) ? (i + 397) : (i + 397 - 624);
        uint32_t y = (mt[i] & 0x80000000U) | (mt[i1] & 0x7FFFFFFFU);
        uint32_t lsb = php_bug ? (mt[i] & 1U) : (mt[i1] & 1U);
        mt[i] = mt[im] ^ (y >> 1) ^ (lsb ? 0x9908B0DFU : 0U);
    }
}

inline uint32_t mt_temper(uint32_t y) {
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9D2C5680U;
    y ^= (y << 15) & 0xEFC60000U;
    y ^= (y >> 18);
    return y;
}

// Fast partial-prefix generator for C12 sweep (generates first `len` runes)
void gen_c12_stream(int family, uint32_t seed, int variant, int len, int* out) {
    if (family == 0 || family == 1) {
        // 0: PHP mt_rand legacy (php_bug=true), 1: PHP mt_rand modern (php_bug=false)
        bool bug = (family == 0);
        uint32_t mt[624];
        if (len <= 200) {
            int need = len;
            mt_init_genrand(seed, mt, std::min(624, need + 398));
            mt_twist(mt, bug, need);
            for (int i = 0; i < len; ++i) {
                uint32_t s1 = mt_temper(mt[i]) >> 1;
                if (variant == 0) out[i] = static_cast<int>(s1 % 29U);
                else if (variant == 1) out[i] = static_cast<int>((29.0 * static_cast<double>(s1)) / 2147483648.0);
                else out[i] = static_cast<int>((s1 + 1U) % 29U);
            }
        } else {
            mt_init_genrand(seed, mt, 624);
            int idx = 624;
            for (int i = 0; i < len; ++i) {
                if (idx >= 624) {
                    mt_twist(mt, bug, 624);
                    idx = 0;
                }
                uint32_t s1 = mt_temper(mt[idx++]) >> 1;
                if (variant == 0) out[i] = static_cast<int>(s1 % 29U);
                else if (variant == 1) out[i] = static_cast<int>((29.0 * static_cast<double>(s1)) / 2147483648.0);
                else out[i] = static_cast<int>((s1 + 1U) % 29U);
            }
        }
    } else if (family == 2) {
        // Python 2.7 MT19937: variant 0 = res53 * 29, variant 1 = getrandbits(5) reject
        uint32_t mt[624];
        mt_init_by_array_u32(seed, mt);
        if (len <= 90 && variant == 0) {
            mt_twist(mt, false, 2 * len);
            for (int i = 0; i < len; ++i) {
                uint32_t a = mt_temper(mt[2 * i]) >> 5;
                uint32_t b = mt_temper(mt[2 * i + 1]) >> 6;
                double r = (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
                out[i] = static_cast<int>(r * 29.0);
            }
        } else {
            int idx = 624;
            int count = 0;
            while (count < len) {
                if (variant == 0) {
                    if (idx >= 624) { mt_twist(mt, false, 624); idx = 0; }
                    uint32_t a = mt_temper(mt[idx++]) >> 5;
                    if (idx >= 624) { mt_twist(mt, false, 624); idx = 0; }
                    uint32_t b = mt_temper(mt[idx++]) >> 6;
                    double r = (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
                    out[count++] = static_cast<int>(r * 29.0);
                } else {
                    if (idx >= 624) { mt_twist(mt, false, 624); idx = 0; }
                    uint32_t v = mt_temper(mt[idx++]) >> 27;
                    if (v < 29U) out[count++] = static_cast<int>(v);
                }
            }
        }
    } else if (family == 3) {
        // C++ std::mt19937: variant 0 = uniform_int_distribution(0,28) (libstdc++), variant 1 = w % 29
        uint32_t mt[624];
        if (len <= 180 && variant == 1) {
            mt_init_genrand(seed, mt, std::min(624, len + 398));
            mt_twist(mt, false, len);
            for (int i = 0; i < len; ++i) {
                out[i] = static_cast<int>(mt_temper(mt[i]) % 29U);
            }
        } else {
            mt_init_genrand(seed, mt, 624);
            int idx = 624;
            int count = 0;
            const uint32_t scaling = 0xFFFFFFFFU / 29U; // 148102320
            const uint32_t past = 29U * scaling;
            while (count < len) {
                if (idx >= 624) { mt_twist(mt, false, 624); idx = 0; }
                uint32_t w = mt_temper(mt[idx++]);
                if (variant == 1) {
                    out[count++] = static_cast<int>(w % 29U);
                } else {
                    if (w < past) {
                        out[count++] = static_cast<int>(w / scaling);
                    }
                }
            }
        }
    } else if (family == 4) {
        // Java Random: variant 0 = nextInt(29), variant 1 = next(31) % 29
        uint64_t st = (static_cast<uint64_t>(seed) ^ JAVA_A) & MASK48;
        for (int i = 0; i < len; ++i) {
            if (variant == 0) {
                out[i] = java_next_int29_step(st);
            } else {
                st = (st * JAVA_A + JAVA_C) & MASK48;
                out[i] = static_cast<int>((st >> 17) % 29ULL);
            }
        }
    } else if (family == 5) {
        // TeX pgf (Schrage a=16807, m=2147483647): variant 0 = floor(29 * z / m), variant 1 = z % 29
        int64_t z = static_cast<int64_t>(seed) % 2147483647LL;
        if (z <= 0) z = 1;
        for (int i = 0; i < len; ++i) {
            z = (16807LL * z) % 2147483647LL;
            if (variant == 0) {
                out[i] = static_cast<int>((29LL * z) / 2147483647LL);
            } else {
                out[i] = static_cast<int>(z % 29LL);
            }
        }
    } else {
        // family == 6: glibc random()
        uint32_t st[31];
        int fptr, rptr;
        glibc_srandom(seed, st, fptr, rptr);
        for (int i = 0; i < len; ++i) {
            out[i] = static_cast<int>(glibc_next(st, fptr, rptr) % 29U);
        }
    }
}

// GF(2) LFSR stream generator
// mapping: 0=mod29_5bit, 1=mod29_8bit, 2=rejection_5bit, 3=rejection_8bit
bool gen_gf2_lfsr_stream(int degree, uint32_t tap_mask, uint32_t init_state, int mapping, int len, int* out) {
    uint32_t deg_mask = (degree == 32) ? 0xFFFFFFFFU : ((1U << degree) - 1U);
    uint32_t st = init_state & deg_mask;
    uint32_t taps = tap_mask & deg_mask;
    if (st == 0 || taps == 0) return false;

    int bits_per_sym = (mapping == 0 || mapping == 2) ? 5 : 8;
    bool reject = (mapping == 2 || mapping == 3);
    uint32_t limit = (mapping == 2) ? 29U : 232U;

    int count = 0;
    int max_steps = len * 20 + 512;
    int steps = 0;
    while (count < len && steps < max_steps) {
        uint32_t val = 0;
        for (int b = 0; b < bits_per_sym; ++b) {
            uint32_t bit = st & 1U;
            uint32_t fb = static_cast<uint32_t>(__builtin_popcount(st & taps) & 1);
            st = (st >> 1) | (fb << (degree - 1));
            val = (val << 1) | bit;
            ++steps;
        }
        if (!reject || val < limit) {
            out[count++] = static_cast<int>(val % 29U);
        }
    }
    return count == len;
}

} // namespace

extern "C" {

struct SweepCandidate {
    int id1;
    int id2;
    int id3;
    int mode;
    double log_lr;
    double raw_ll;
};

// 1. glibc lag-3/31 6-state Forward HMM distinguisher
double glibc_hmm_score_c(const int* cipher, int len, const double* em_hit) {
    if (len <= 32) return 0.0;
    constexpr int MAX_S = 5;
    constexpr double p_change = 0.028;
    constexpr double p_stay = 1.0 - 2.0 * p_change;
    double probs[MAX_S + 1] = {0.415, 0.371, 0.160, 0.044, 0.008, 0.002};
    double nxt[MAX_S + 1];
    double total_ll = 0.0;

    for (int i = 31; i < len; ++i) {
        for (int s = 0; s <= MAX_S; ++s) nxt[s] = probs[s] * p_stay;
        for (int s = 0; s <= MAX_S; ++s) {
            double pc = probs[s] * p_change;
            nxt[s > 0 ? s - 1 : 0] += pc;
            nxt[s < MAX_S ? s + 1 : MAX_S] += pc;
        }
        int ci = cipher[i];
        int c3 = cipher[i - 3];
        double tot = 0.0;
        for (int s = 0; s < MAX_S; ++s) {
            int d = ci - c3 - cipher[i - (31 - s)];
            d %= N_RUNES;
            if (d < 0) d += N_RUNES;
            nxt[s] *= em_hit[d];
            tot += nxt[s];
        }
        tot += nxt[MAX_S];
        if (tot <= 0.0) tot = 1e-300;
        total_ll += std::log(tot);
        double inv = 1.0 / tot;
        for (int s = 0; s <= MAX_S; ++s) probs[s] = nxt[s] * inv;
    }
    return total_ll;
}

// Calibrate null mean and sd for glibc HMM using keyskip-matched synthetic streams
void glibc_hmm_calibrate_null_c(
    int len,
    const double* q,
    const double* em_hit,
    int n_null,
    uint64_t seed,
    double* out_mean,
    double* out_sd
) {
    double cdf[N_RUNES];
    double acc = 0.0;
    for (int i = 0; i < N_RUNES; ++i) {
        acc += q[i];
        cdf[i] = acc;
    }
    cdf[N_RUNES - 1] = 1.0;

    std::vector<double> scores(n_null, 0.0);

    #pragma omp parallel for schedule(dynamic, 4)
    for (int t = 0; t < n_null; ++t) {
        uint64_t rng = seed + static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL + 1ULL;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };
        std::vector<int> buf(len);
        int prev = -1;
        for (int i = 0; i < len; ++i) {
            double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
            int p = 0;
            while (p < N_RUNES - 1 && u > cdf[p]) ++p;
            int k = static_cast<int>((next_u64() >> 32) % N_RUNES);
            int c = (p + k) % N_RUNES;
            if (c == prev) {
                double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                if (u2 >= 0.193) {
                    k = static_cast<int>((next_u64() >> 32) % N_RUNES);
                    c = (p + k) % N_RUNES;
                }
            }
            buf[i] = c;
            prev = c;
        }
        scores[t] = glibc_hmm_score_c(buf.data(), len, em_hit);
    }

    double sum = 0.0;
    for (double x : scores) sum += x;
    double mean = sum / static_cast<double>(n_null);
    double var = 0.0;
    for (double x : scores) var += (x - mean) * (x - mean);
    double sd = std::sqrt(var / static_cast<double>(n_null));
    *out_mean = mean;
    *out_sd = sd;
}

// 2. Java 48-bit LLL state recovery
int recover_java_lll_c(const int* outputs, int n_out, int max_low_bits, uint64_t* out_state48) {
    if (n_out < 12 || max_low_bits < 1 || max_low_bits > 32) return 0;

    auto verify_state = [&](uint64_t st0) -> bool {
        uint64_t st = st0 & MASK48;
        for (int i = 0; i < n_out; ++i) {
            int y = -1;
            while (true) {
                st = (st * JAVA_A + JAVA_C) & MASK48;
                uint64_t u = st >> max_low_bits;
                uint64_t r = u % 29ULL;
                if (u - r + 28ULL < (1ULL << (48 - max_low_bits))) {
                    y = static_cast<int>(r);
                    break;
                }
            }
            if (y != outputs[i]) return false;
        }
        return true;
    };

    const int m_candidates[3] = {std::min(n_out, 14), std::min(n_out, 16), std::min(n_out, 18)};
    const int n_tries = (n_out >= 18) ? 3 : ((n_out >= 16) ? 2 : 1);

    for (int try_idx = 0; try_idx < n_tries; ++try_idx) {
        int m = m_candidates[try_idx];
        int dim = 2 * m + 2;

        std::vector<uint64_t> Ai(m), Bi(m);
        uint64_t a_cur = 1, b_cur = 0;
        for (int i = 0; i < m; ++i) {
            a_cur = static_cast<uint64_t>((static_cast<u128>(a_cur) * JAVA_A) & MASK48);
            b_cur = static_cast<uint64_t>((static_cast<u128>(b_cur) * JAVA_A + JAVA_C) & MASK48);
            Ai[i] = a_cur;
            Bi[i] = b_cur;
        }

        const i128 M = static_cast<i128>(1) << 48;
        const i128 K = (static_cast<i128>(1) << max_low_bits) * 29;
        const i128 q_mid = (static_cast<i128>(1) << (48 - max_low_bits)) / 58;
        const i128 W_s = 1;
        const i128 W_q = K;
        const i128 W_l = static_cast<i128>(1) << (48 - max_low_bits);
        const i128 W_t = static_cast<i128>(1) << 47;

        std::vector<std::vector<i128>> B(dim, std::vector<i128>(dim, 0));
        B[0][0] = W_s;
        for (int i = 0; i < m; ++i) B[0][1 + m + i] = W_l * static_cast<i128>(Ai[i]);
        for (int i = 0; i < m; ++i) {
            B[1 + i][1 + i] = W_q;
            B[1 + i][1 + m + i] = -W_l * K;
        }
        for (int i = 0; i < m; ++i) {
            B[1 + m + i][1 + m + i] = W_l * M;
        }
        B[2 * m + 1][dim - 1] = W_t;
        const i128 low_half = static_cast<i128>(1) << (max_low_bits - 1);
        for (int i = 0; i < m; ++i) {
            i128 rhs = (static_cast<i128>(Ai[i]) * (static_cast<i128>(1) << 47) +
                        static_cast<i128>(Bi[i]) -
                        (static_cast<i128>(1) << max_low_bits) * outputs[i] -
                        K * q_mid - low_half) % M;
            if (rhs < 0) rhs += M;
            B[2 * m + 1][1 + m + i] = W_l * rhs;
        }

        std::vector<std::vector<long double>> mu(dim, std::vector<long double>(dim, 0.0L));
        std::vector<long double> Bnorm(dim, 0.0L);
        std::vector<std::vector<long double>> ortho(dim, std::vector<long double>(dim, 0.0L));

        auto recompute_gs = [&](int from_row) {
            for (int i = from_row; i < dim; ++i) {
                for (int c = 0; c < dim; ++c) ortho[i][c] = static_cast<long double>(B[i][c]);
                for (int j = 0; j < i; ++j) {
                    long double dot = 0.0L;
                    for (int c = 0; c < dim; ++c) dot += static_cast<long double>(B[i][c]) * ortho[j][c];
                    long double m_ij = (Bnorm[j] > 0.0L) ? (dot / Bnorm[j]) : 0.0L;
                    mu[i][j] = m_ij;
                    for (int c = 0; c < dim; ++c) ortho[i][c] -= m_ij * ortho[j][c];
                }
                long double n2 = 0.0L;
                for (int c = 0; c < dim; ++c) n2 += ortho[i][c] * ortho[i][c];
                Bnorm[i] = n2;
            }
        };

        auto recompute_row = [&](int k) {
            for (int c = 0; c < dim; ++c) ortho[k][c] = static_cast<long double>(B[k][c]);
            for (int j = 0; j < k; ++j) {
                long double dot = 0.0L;
                for (int c = 0; c < dim; ++c) dot += static_cast<long double>(B[k][c]) * ortho[j][c];
                long double m_kj = (Bnorm[j] > 0.0L) ? (dot / Bnorm[j]) : 0.0L;
                mu[k][j] = m_kj;
                for (int c = 0; c < dim; ++c) ortho[k][c] -= m_kj * ortho[j][c];
            }
            long double n2 = 0.0L;
            for (int c = 0; c < dim; ++c) n2 += ortho[k][c] * ortho[k][c];
            Bnorm[k] = n2;
        };

        recompute_gs(0);
        int k = 1;
        const long double delta = 0.99L;
        int swaps = 0;
        int iters = 0;

        while (k < dim && iters < 250000) {
            ++iters;
            for (int j = k - 1; j >= 0; --j) {
                long double m_kj = mu[k][j];
                if (std::fabsl(m_kj) > 0.5L) {
                    i128 q = static_cast<i128>(std::llroundl(m_kj));
                    if (q != 0) {
                        for (int c = 0; c < dim; ++c) B[k][c] -= q * B[j][c];
                        recompute_row(k);
                    }
                }
            }
            if (Bnorm[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]) {
                ++k;
            } else {
                std::swap(B[k], B[k - 1]);
                ++swaps;
                if ((swaps & 255) == 0) {
                    recompute_gs(0);
                } else {
                    // Incremental O(dim) Gram-Schmidt swap update
                    long double mu_k_k1 = mu[k][k - 1];
                    long double B_old_k1 = Bnorm[k - 1];
                    long double B_old_k = Bnorm[k];
                    long double B_new_k1 = B_old_k + mu_k_k1 * mu_k_k1 * B_old_k1;
                    if (B_new_k1 <= 0.0L) {
                        recompute_gs(k - 1);
                    } else {
                        long double mu_new = mu_k_k1 * B_old_k1 / B_new_k1;
                        long double B_new_k = B_old_k * B_old_k1 / B_new_k1;
                        std::swap(mu[k], mu[k - 1]);
                        mu[k][k - 1] = mu_new;
                        Bnorm[k - 1] = B_new_k1;
                        Bnorm[k] = B_new_k;
                        for (int c = 0; c < dim; ++c) {
                            long double o_k1 = ortho[k - 1][c];
                            long double o_k = ortho[k][c];
                            long double new_o_k1 = o_k + mu_k_k1 * o_k1;
                            ortho[k - 1][c] = new_o_k1;
                            ortho[k][c] = o_k1 - mu_new * new_o_k1;
                        }
                        for (int i = k + 1; i < dim; ++i) {
                            long double t = mu[i][k];
                            mu[i][k] = mu[i][k - 1] - mu_k_k1 * t;
                            mu[i][k - 1] = t + mu_new * mu[i][k];
                        }
                    }
                }
                k = std::max(k - 1, 1);
            }
        }

        for (int i = 0; i < dim; ++i) {
            if (B[i][dim - 1] == W_t || B[i][dim - 1] == -W_t) {
                i128 sign = (B[i][dim - 1] > 0) ? 1 : -1;
                i128 ds = sign * B[i][0] / W_s;
                uint64_t s0 = static_cast<uint64_t>(((static_cast<i128>(1) << 47) + ds) & MASK48);
                if (verify_state(s0)) {
                    *out_state48 = s0;
                    return 1;
                }
            }
        }
    }
    return 0;
}

// 3. Batch stream HMM scorer (for ChaCha20, RC4, SHA-256/512, HMAC, PBKDF2, etc.)
void score_keystreams_batch_c(
    const int* cipher,
    int cipher_len,
    const int* keys_flat,
    int n_keys,
    int key_stride,
    const double* q,
    double eps,
    double* out_best_ll,
    int* out_best_mode,
    double* out_best_raw_ll
) {
    double emits[3][N_RUNES * N_RUNES];
    for (int m = 0; m < 3; ++m) {
        build_emit_table(q, eps, m, emits[m]);
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (int idx = 0; idx < n_keys; ++idx) {
        const int* kptr = keys_flat + static_cast<size_t>(idx) * key_stride;
        double best_ll = -1e9;
        double best_raw = -1e9;
        int best_m = 0;
        for (int m = 0; m < 3; ++m) {
            double raw = -1e9;
            double comb = score_cascade_hmm(cipher, cipher_len, kptr, key_stride, emits[m], raw);
            if (comb > best_ll) {
                best_ll = comb;
                best_m = m;
                best_raw = raw;
            }
        }
        out_best_ll[idx] = best_ll;
        out_best_mode[idx] = best_m;
        out_best_raw_ll[idx] = best_raw;
    }
}

// 4. GF(2) LFSR C++/OpenMP sweep
int sweep_gf2_lfsr_c(
    const int* cipher,
    int cipher_len,
    const double* q,
    double eps,
    int min_deg,
    int max_deg,
    const uint32_t* extra_seeds,
    int n_extra_seeds,
    double fire_thresh,
    SweepCandidate* out_cands,
    int max_cands,
    long long* out_trials,
    double* out_best_ll
) {
    double emits[3][N_RUNES * N_RUNES];
    for (int m = 0; m < 3; ++m) build_emit_table(q, eps, m, emits[m]);

    struct Task {
        int deg;
        uint32_t taps;
        uint32_t init_state;
        int mapping;
    };
    std::vector<Task> tasks;

    for (int d = min_deg; d <= max_deg; ++d) {
        uint32_t deg_mask = (1U << d) - 1U;
        std::vector<uint32_t> tap_list;
        if (d <= 10) {
            // All odd tap masks (bit 0 set)
            for (uint32_t tm = 1; tm <= deg_mask; tm += 2) {
                if (__builtin_popcount(tm) >= 2) tap_list.push_back(tm);
            }
        } else {
            // All 2-tap and 4-tap odd polynomials + bit-0+top-bit + Fibonacci/Galois dense sample
            for (int i = 1; i < d; ++i) {
                tap_list.push_back(1U | (1U << i));
            }
            for (int i = 1; i < d; ++i) {
                for (int j = i + 1; j < d; ++j) {
                    for (int k = j + 1; k < d; ++k) {
                        tap_list.push_back(1U | (1U << i) | (1U << j) | (1U << k));
                    }
                }
            }
            // Add standard primitive polynomial taps for d=11..15
            if (d == 11) tap_list.push_back(1U | (1U << 2));
            if (d == 12) tap_list.push_back(1U | (1U << 1) | (1U << 4) | (1U << 6));
            if (d == 13) tap_list.push_back(1U | (1U << 1) | (1U << 3) | (1U << 4));
            if (d == 14) tap_list.push_back(1U | (1U << 1) | (1U << 6) | (1U << 10));
            if (d == 15) tap_list.push_back(1U | (1U << 1));
            std::sort(tap_list.begin(), tap_list.end());
            tap_list.erase(std::unique(tap_list.begin(), tap_list.end()), tap_list.end());
        }

        std::vector<uint32_t> states;
        if (d <= 7) {
            for (uint32_t s = 1; s <= deg_mask; ++s) states.push_back(s);
        } else {
            for (uint32_t s = 1; s <= 7; ++s) states.push_back(s);
            for (int e = 0; e < n_extra_seeds; ++e) {
                uint32_t s = extra_seeds[e] & deg_mask;
                if (s != 0) states.push_back(s);
            }
            std::sort(states.begin(), states.end());
            states.erase(std::unique(states.begin(), states.end()), states.end());
        }

        for (uint32_t tm : tap_list) {
            for (uint32_t st : states) {
                for (int mp = 0; mp < 4; ++mp) {
                    tasks.push_back({d, tm, st, mp});
                }
            }
        }
    }

    const int n_tasks = static_cast<int>(tasks.size());
    const int pre_len = std::min(cipher_len, 48);
    const int full_key_len = std::min(cipher_len + 512, 13600);

    std::vector<SweepCandidate> hits;
    double global_best = -1e9;
    long long total_trials = 0;

    #pragma omp parallel
    {
        std::vector<int> kbuf(full_key_len);
        std::vector<SweepCandidate> local_hits;
        double local_best = -1e9;
        long long local_trials = 0;

        #pragma omp for schedule(dynamic, 64)
        for (int ti = 0; ti < n_tasks; ++ti) {
            const auto& tk = tasks[ti];
            int first_len = std::min(pre_len + 16, full_key_len);
            if (!gen_gf2_lfsr_stream(tk.deg, tk.taps, tk.init_state, tk.mapping, first_len, kbuf.data())) {
                continue;
            }
            local_trials += 3; // 3 modes
            bool need_med = (cipher_len <= 128);
            int l1 = std::min(cipher_len, 48);
            double pre_best = -1e9;
            for (int m = 0; m < 3; ++m) {
                double pre_ll = score_drift_hmm_fast(cipher, l1, kbuf.data(), first_len, emits[m], 8);
                if (pre_ll > pre_best) pre_best = pre_ll;
                if (pre_ll >= 2.0) need_med = true;
            }
            if (!need_med && pre_best > local_best) local_best = pre_best;
            if (need_med) {
                if (gen_gf2_lfsr_stream(tk.deg, tk.taps, tk.init_state, tk.mapping, full_key_len, kbuf.data())) {
                    for (int m = 0; m < 3; ++m) {
                        double raw_f = -1e9;
                        double mx = score_cascade_hmm(cipher, cipher_len, kbuf.data(), full_key_len, emits[m], raw_f);
                        if (mx > local_best) local_best = mx;
                        if (mx >= fire_thresh) {
                            local_hits.push_back({tk.deg, static_cast<int>(tk.taps), (tk.mapping << 20) | static_cast<int>(tk.init_state & 0xFFFFF), m, mx, raw_f});
                        }
                    }
                }
            }
        }

        #pragma omp critical
        {
            if (local_best > global_best) global_best = local_best;
            total_trials += local_trials;
            hits.insert(hits.end(), local_hits.begin(), local_hits.end());
        }
    }

    std::sort(hits.begin(), hits.end(), [](const SweepCandidate& a, const SweepCandidate& b) {
        return a.log_lr > b.log_lr;
    });
    int n_ret = std::min(static_cast<int>(hits.size()), max_cands);
    for (int i = 0; i < n_ret; ++i) out_cands[i] = hits[i];
    *out_trials = total_trials;
    *out_best_ll = global_best;
    return n_ret;
}

// 5. C12 PRNG seed sweep across PHP mt_rand, Python 2.7 MT, C++ std::mt19937, Java Random, TeX pgf, glibc
struct C12CascadeDiag {
    long long stage1_passed;
    long long stage2_passed;
    double best_stage1_ll;
    double best_stage2_ll;
    double best_stage3_ll;
};

int sweep_c12_prng_diag_c(
    const int* cipher,
    int cipher_len,
    const double* q,
    double eps,
    int family,
    int variant,
    const uint32_t* seeds,
    int n_seeds,
    uint32_t range_start,
    uint32_t range_count,
    double fire_thresh,
    SweepCandidate* out_cands,
    int max_cands,
    long long* out_trials,
    double* out_best_ll,
    C12CascadeDiag* out_diag
) {
    double emits[3][N_RUNES * N_RUNES];
    for (int m = 0; m < 3; ++m) build_emit_table(q, eps, m, emits[m]);

    const int pre_len = std::min(cipher_len, 48);
    const int pre_klen = pre_len + 12;
    const int full_klen = std::min(cipher_len + 512, 13600);
    const int total_items = n_seeds + static_cast<int>(range_count);

    std::vector<SweepCandidate> hits;
    long long total_trials = 0;
    long long total_s1_passed = 0;
    long long total_s2_passed = 0;
    double best_s1_all = -1e9;
    double best_s2_all = -1e9;
    double best_s3_all = -1e9;

    #pragma omp parallel
    {
        std::vector<int> kpre(pre_klen);
        std::vector<int> kfull(full_klen);
        std::vector<SweepCandidate> local_hits;
        long long local_trials = 0;
        long long local_s1_passed = 0;
        long long local_s2_passed = 0;
        double local_best_s1 = -1e9;
        double local_best_s2 = -1e9;
        double local_best_s3 = -1e9;

        #pragma omp for schedule(dynamic, 1024)
        for (int idx = 0; idx < total_items; ++idx) {
            uint32_t sd = (idx < n_seeds) ? seeds[idx] : (range_start + static_cast<uint32_t>(idx - n_seeds));
            gen_c12_stream(family, sd, variant, pre_klen, kpre.data());
            local_trials += 3;

            bool check_med = (cipher_len <= 128);
            double pre_best = -1e9;
            for (int m = 0; m < 3; ++m) {
                double pre_ll = score_drift_hmm_fast(cipher, pre_len, kpre.data(), pre_klen, emits[m], 8);
                if (pre_ll > pre_best) pre_best = pre_ll;
                if (pre_ll >= 2.0) check_med = true;
            }
            if (pre_best > local_best_s1) local_best_s1 = pre_best;

            if (check_med) {
                local_s1_passed++;
                int l2 = std::min(cipher_len, 256);
                int k2 = l2 + 28;
                gen_c12_stream(family, sd, variant, k2, kfull.data());
                bool check_full = (cipher_len <= 256);
                double s2_best = -1e9;
                for (int m = 0; m < 3; ++m) {
                    double r2 = score_raw_ll(cipher, l2, kfull.data(), k2, emits[m]);
                    double h2 = score_drift_hmm(cipher, l2, kfull.data(), k2, emits[m], 24);
                    double mx2 = std::max(r2, h2);
                    if (mx2 > s2_best) s2_best = mx2;
                    if (mx2 >= 10.0) check_full = true;
                }
                if (s2_best > local_best_s2) local_best_s2 = s2_best;

                if (check_full) {
                    local_s2_passed++;
                    gen_c12_stream(family, sd, variant, full_klen, kfull.data());
                    for (int m = 0; m < 3; ++m) {
                        double raw_f = score_raw_ll(cipher, cipher_len, kfull.data(), full_klen, emits[m]);
                        double full_ll = score_drift_hmm(cipher, cipher_len, kfull.data(), full_klen, emits[m], 512);
                        double mx = std::max(raw_f, full_ll);
                        if (mx > local_best_s3) local_best_s3 = mx;
                        if (mx >= fire_thresh) {
                            local_hits.push_back({family, variant, static_cast<int>(sd), m, mx, raw_f});
                        }
                    }
                }
            }
        }

        #pragma omp critical
        {
            total_trials += local_trials;
            total_s1_passed += local_s1_passed;
            total_s2_passed += local_s2_passed;
            if (local_best_s1 > best_s1_all) best_s1_all = local_best_s1;
            if (local_best_s2 > best_s2_all) best_s2_all = local_best_s2;
            if (local_best_s3 > best_s3_all) best_s3_all = local_best_s3;
            hits.insert(hits.end(), local_hits.begin(), local_hits.end());
        }
    }

    std::sort(hits.begin(), hits.end(), [](const SweepCandidate& a, const SweepCandidate& b) {
        return a.log_lr > b.log_lr;
    });
    int n_ret = std::min(static_cast<int>(hits.size()), max_cands);
    for (int i = 0; i < n_ret; ++i) out_cands[i] = hits[i];
    *out_trials = total_trials;
    // Report the furthest-stage uncapped maximum (avoiding misleading 2.0^- rejected-prefix clamping)
    if (total_s2_passed > 0) {
        *out_best_ll = best_s3_all;
    } else if (total_s1_passed > 0) {
        *out_best_ll = best_s2_all;
    } else {
        *out_best_ll = best_s1_all;
    }
    if (out_diag != nullptr) {
        out_diag->stage1_passed = total_s1_passed;
        out_diag->stage2_passed = total_s2_passed;
        out_diag->best_stage1_ll = best_s1_all;
        out_diag->best_stage2_ll = best_s2_all;
        out_diag->best_stage3_ll = best_s3_all;
    }
    return n_ret;
}

int sweep_c12_prng_c(
    const int* cipher,
    int cipher_len,
    const double* q,
    double eps,
    int family,
    int variant,
    const uint32_t* seeds,
    int n_seeds,
    uint32_t range_start,
    uint32_t range_count,
    double fire_thresh,
    SweepCandidate* out_cands,
    int max_cands,
    long long* out_trials,
    double* out_best_ll
) {
    return sweep_c12_prng_diag_c(
        cipher, cipher_len, q, eps, family, variant, seeds, n_seeds,
        range_start, range_count, fire_thresh, out_cands, max_cands,
        out_trials, out_best_ll, nullptr
    );
}

// 6. Fast C++/OpenMP xorshift32/64, xoshiro256**, NLFSR, BBS sweep
int sweep_nonlinear_c(
    const int* cipher,
    int cipher_len,
    const double* q,
    double eps,
    const uint64_t* seeds,
    int n_seeds,
    double fire_thresh,
    SweepCandidate* out_cands,
    int max_cands,
    long long* out_trials,
    double* out_best_ll
) {
    double emits[3][N_RUNES * N_RUNES];
    for (int m = 0; m < 3; ++m) build_emit_table(q, eps, m, emits[m]);

    // Generators: 0=xorshift32, 1=xorshift64, 2=xoshiro256**, 3=nlfsr32
    const int n_gens = 4;
    const int total = n_seeds * n_gens;
    const int pre_len = std::min(cipher_len, 48);
    const int full_klen = std::min(cipher_len + 512, 13600);

    auto gen_nl = [](int gen, uint64_t seed, int len, int* out) {
        if (gen == 0) {
            uint32_t st = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
            if (st == 0) st = 0x6D2B79F5U;
            for (int i = 0; i < len; ++i) {
                st ^= st << 13;
                st ^= st >> 17;
                st ^= st << 5;
                out[i] = static_cast<int>(st % 29U);
            }
        } else if (gen == 1) {
            uint64_t st = seed;
            if (st == 0) st = 0x9E3779B97F4A7C15ULL;
            for (int i = 0; i < len; ++i) {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                out[i] = static_cast<int>(st % 29ULL);
            }
        } else if (gen == 2) {
            // splitmix64 -> xoshiro256**
            uint64_t sm = seed;
            auto next_sm = [&]() -> uint64_t {
                uint64_t z = (sm += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            uint64_t s[4] = {next_sm(), next_sm(), next_sm(), next_sm()};
            auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
            for (int i = 0; i < len; ++i) {
                uint64_t result = rotl(s[1] * 5ULL, 7) * 9ULL;
                uint64_t t = s[1] << 17;
                s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
                s[2] ^= t;
                s[3] = rotl(s[3], 45);
                out[i] = static_cast<int>(result % 29ULL);
            }
        } else {
            // 32-bit quadratic NLFSR (Grain-inspired nonlinear feedback)
            uint32_t st = static_cast<uint32_t>(seed & 0xFFFFFFFFULL);
            if (st == 0) st = 0xACE13301U;
            for (int i = 0; i < len; ++i) {
                uint32_t val = 0;
                for (int b = 0; b < 5; ++b) {
                    uint32_t bit = st & 1U;
                    uint32_t fb = ((st >> 0) ^ (st >> 2) ^ (st >> 7) ^ (st >> 13) ^
                                   ((st >> 3) & (st >> 11)) ^ ((st >> 5) & (st >> 17)) ^
                                   ((st >> 9) & (st >> 19) & (st >> 23))) & 1U;
                    st = (st >> 1) | (fb << 31);
                    val = (val << 1) | bit;
                }
                out[i] = static_cast<int>(val % 29U);
            }
        }
    };

    std::vector<SweepCandidate> hits;
    double global_best = -1e9;
    long long total_trials = 0;

    #pragma omp parallel
    {
        std::vector<int> kpre(pre_len + 16);
        std::vector<int> kfull(full_klen);
        std::vector<SweepCandidate> local_hits;
        double local_best = -1e9;
        long long local_trials = 0;

        #pragma omp for schedule(dynamic, 128)
        for (int idx = 0; idx < total; ++idx) {
            int gen = idx % n_gens;
            int si = idx / n_gens;
            uint64_t sd = seeds[si];
            gen_nl(gen, sd, pre_len + 16, kpre.data());
            local_trials += 3;

            bool check_med = (cipher_len <= 128);
            int l1 = std::min(cipher_len, 48);
            double pre_best = -1e9;
            for (int m = 0; m < 3; ++m) {
                double pre_ll = score_drift_hmm_fast(cipher, l1, kpre.data(), pre_len + 16, emits[m], 8);
                if (pre_ll > pre_best) pre_best = pre_ll;
                if (pre_ll >= 2.0) check_med = true;
            }
            if (!check_med && pre_best > local_best) local_best = pre_best;
            if (check_med) {
                gen_nl(gen, sd, full_klen, kfull.data());
                for (int m = 0; m < 3; ++m) {
                    double raw_f = -1e9;
                    double mx = score_cascade_hmm(cipher, cipher_len, kfull.data(), full_klen, emits[m], raw_f);
                    if (mx > local_best) local_best = mx;
                    if (mx >= fire_thresh) {
                        local_hits.push_back({gen, si, static_cast<int>(sd & 0xFFFFFFFFULL), m, mx, raw_f});
                    }
                }
            }
        }

        #pragma omp critical
        {
            if (local_best > global_best) global_best = local_best;
            total_trials += local_trials;
            hits.insert(hits.end(), local_hits.begin(), local_hits.end());
        }
    }

    std::sort(hits.begin(), hits.end(), [](const SweepCandidate& a, const SweepCandidate& b) {
        return a.log_lr > b.log_lr;
    });
    int n_ret = std::min(static_cast<int>(hits.size()), max_cands);
    for (int i = 0; i < n_ret; ++i) out_cands[i] = hits[i];
    *out_trials = total_trials;
    *out_best_ll = global_best;
    return n_ret;
}

// 7. C24 Tier 4 MT19937 lag-227/397/624 audit:
// Tests contingency chi2 across lags [1..1000] + fine drift windows around 227, 397, 624
void mt19937_lag_audit_c(
    const int* stream,
    int len,
    int max_lag,
    double* out_chi2_by_lag,
    double* out_max_z,
    int* out_best_lag,
    double* out_lag227_z,
    double* out_lag397_z,
    double* out_lag624_z
) {
    const double df = 28.0 * 28.0; // 784
    const double sd_chi2 = std::sqrt(2.0 * df);
    double best_z = -1e9;
    int best_lag = 1;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int lag = 1; lag <= max_lag; ++lag) {
        int n = len - lag;
        if (n < 100) {
            out_chi2_by_lag[lag] = 0.0;
            continue;
        }
        int counts[29][29];
        int row[29];
        int col[29];
        std::memset(counts, 0, sizeof(counts));
        std::memset(row, 0, sizeof(row));
        std::memset(col, 0, sizeof(col));

        for (int i = lag; i < len; ++i) {
            int a = stream[i - lag];
            int b = stream[i];
            counts[a][b]++;
            row[a]++;
            col[b]++;
        }

        double chi2 = 0.0;
        double inv_n = 1.0 / static_cast<double>(n);
        for (int a = 0; a < 29; ++a) {
            if (row[a] == 0) continue;
            for (int b = 0; b < 29; ++b) {
                double exp_ab = static_cast<double>(row[a]) * static_cast<double>(col[b]) * inv_n;
                if (exp_ab > 0.0) {
                    double diff = static_cast<double>(counts[a][b]) - exp_ab;
                    chi2 += (diff * diff) / exp_ab;
                }
            }
        }
        double z = (chi2 - df) / sd_chi2;
        out_chi2_by_lag[lag] = z;
    }

    for (int lag = 1; lag <= max_lag; ++lag) {
        if (out_chi2_by_lag[lag] > best_z) {
            best_z = out_chi2_by_lag[lag];
            best_lag = lag;
        }
    }
    *out_max_z = best_z;
    *out_best_lag = best_lag;
    *out_lag227_z = (max_lag >= 227) ? out_chi2_by_lag[227] : 0.0;
    *out_lag397_z = (max_lag >= 397) ? out_chi2_by_lag[397] : 0.0;
    *out_lag624_z = (max_lag >= 624) ? out_chi2_by_lag[624] : 0.0;
}

} // extern "C"

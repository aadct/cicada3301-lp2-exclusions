#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace {

constexpr int N = 29;
constexpr int N2 = N * N;      // 841
constexpr int N3 = N * N * N;  // 24389

constexpr int DECISION_INCONCLUSIVE = 0;
constexpr int DECISION_FIRE = 1;
constexpr int DECISION_EXCLUDE = -1;

// Multiplicative inverses modulo 29 (29 is prime).
constexpr int INV29[29] = {
    0,  1, 15, 10, 22,  6,  5, 25, 11, 13,
    3,  8, 17,  9, 27,  2, 20, 12, 21, 26,
    16, 18,  4, 24, 23,  7, 19, 14, 28
};

struct EvalResult {
    double log_lr;
    double max_log_lr;
    int decision;
    int runes_used;
};

template <typename Real>
inline void build_emit_table(const double* q, int mode, Real* emit) {
    for (int c = 0; c < N; ++c) {
        Real* row = emit + c * N;
        for (int k = 0; k < N; ++k) {
            int p;
            if (mode == 0) {
                p = c - k;
                if (p < 0) p += N;
            } else if (mode == 1) {
                p = k - c;
                if (p < 0) p += N;
            } else {
                p = c + k;
                if (p >= N) p -= N;
            }
            row[k] = static_cast<Real>(29.0 * q[p]);
        }
    }
}

template <typename Real>
EvalResult score_short_prefix(
    const int* cipher,
    int len,
    const Real* emit,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop
) {
    double log_lr = 0.0;
    double max_log_lr = 0.0;
    int decision = DECISION_INCONCLUSIVE;
    int runes_used = len;

    for (int t = 0; t < len; ++t) {
        const Real* em = emit + cipher[t] * N;
        double sum = 0.0;
        for (int k = 0; k < N; ++k) {
            sum += static_cast<double>(em[k]);
        }
        log_lr += std::log(sum / 29.0);
        if (log_lr > max_log_lr) max_log_lr = log_lr;
        if (early_stop && ((t + 1) & 7) == 0) {
            if (log_lr >= fire_thresh) {
                decision = DECISION_FIRE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
            if (log_lr <= exclude_thresh) {
                decision = DECISION_EXCLUDE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
        }
    }
    if (max_log_lr >= fire_thresh) {
        decision = DECISION_FIRE;
    } else if (log_lr <= exclude_thresh) {
        decision = DECISION_EXCLUDE;
    }
    return {log_lr, max_log_lr, decision, runes_used};
}

template <typename Real>
EvalResult score_order1(
    const int* cipher,
    int len,
    int a1,
    const Real* emit,
    double eps_d,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop
) {
    if (len < 1) {
        return {0.0, 0.0, DECISION_INCONCLUSIVE, 0};
    }

    const int inv_a1 = INV29[a1];
    int step_y[N];
    for (int z = 0; z < N; ++z) {
        step_y[z] = (inv_a1 * z) % N;
    }

    const Real one_minus_eps = static_cast<Real>(1.0 - eps_d);
    const Real eps_29 = static_cast<Real>(eps_d / 29.0);

    Real alpha[N];
    Real next_alpha[N];

    double norm = 0.0;
    const Real* em0 = emit + cipher[0] * N;
    constexpr Real inv_29 = static_cast<Real>(1.0 / 29.0);
    for (int y = 0; y < N; ++y) {
        Real v = em0[y] * inv_29;
        alpha[y] = v;
        norm += static_cast<double>(v);
    }

    double log_lr = std::log(norm);
    double max_log_lr = std::max(0.0, log_lr);
    Real inv_norm = static_cast<Real>(1.0 / norm);
    for (int y = 0; y < N; ++y) {
        alpha[y] *= inv_norm;
    }

    int runes_used = len;
    int decision = DECISION_INCONCLUSIVE;

    for (int t = 1; t < len; ++t) {
        Real sum_a = 0;
        for (int y = 0; y < N; ++y) {
            sum_a += alpha[y];
        }
        const Real r = eps_29 * sum_a;
        const Real* em = emit + cipher[t] * N;
        double step_norm = 0.0;
        for (int z = 0; z < N; ++z) {
            Real v = (one_minus_eps * alpha[step_y[z]] + r) * em[z];
            next_alpha[z] = v;
            step_norm += static_cast<double>(v);
        }
        log_lr += std::log(step_norm);
        if (log_lr > max_log_lr) max_log_lr = log_lr;

        Real s_inv = static_cast<Real>(1.0 / step_norm);
        for (int z = 0; z < N; ++z) {
            alpha[z] = next_alpha[z] * s_inv;
        }

        if (early_stop && ((t + 1) & 7) == 0) {
            if (log_lr >= fire_thresh) {
                decision = DECISION_FIRE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
            if (log_lr <= exclude_thresh) {
                decision = DECISION_EXCLUDE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
        }
    }

    if (max_log_lr >= fire_thresh) {
        decision = DECISION_FIRE;
    } else if (log_lr <= exclude_thresh) {
        decision = DECISION_EXCLUDE;
    }
    return {log_lr, max_log_lr, decision, runes_used};
}

template <typename Real>
EvalResult score_order2(
    const int* cipher,
    int len,
    int a1,
    int a2,
    const Real* emit,
    double eps_d,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop,
    Real* alpha,
    Real* next_alpha
) {
    if (len < 2) {
        return score_short_prefix(cipher, len, emit, fire_thresh, exclude_thresh, early_stop);
    }

    const int inv_a2 = INV29[a2];
    int step_x[N];
    int base_y[N];
    for (int z = 0; z < N; ++z) {
        step_x[z] = (inv_a2 * z) % N;
    }
    for (int y = 0; y < N; ++y) {
        int tmp = (inv_a2 * a1 * y) % N;
        base_y[y] = (N - tmp) % N;
    }

    const Real one_minus_eps = static_cast<Real>(1.0 - eps_d);
    const Real eps_29 = static_cast<Real>(eps_d / 29.0);

    double norm = 0.0;
    const Real* em0 = emit + cipher[0] * N;
    const Real* em1 = emit + cipher[1] * N;
    constexpr Real inv_841 = static_cast<Real>(1.0 / 841.0);
    for (int y = 0; y < N; ++y) {
        Real ey = em1[y] * inv_841;
        Real* dst = alpha + y * N;
        for (int x = 0; x < N; ++x) {
            Real v = em0[x] * ey;
            dst[x] = v;
            norm += static_cast<double>(v);
        }
    }

    double log_lr = std::log(norm);
    double max_log_lr = std::max(0.0, log_lr);
    Real inv_norm = static_cast<Real>(1.0 / norm);
    for (int i = 0; i < N2; ++i) {
        alpha[i] *= inv_norm;
    }

    int runes_used = len;
    int decision = DECISION_INCONCLUSIVE;

    for (int t = 2; t < len; ++t) {
        const Real* em = emit + cipher[t] * N;
        double step_norm = 0.0;
        for (int y = 0; y < N; ++y) {
            const Real* row = alpha + y * N;
            Real buf[58];
            Real sum_x = 0;
            for (int x = 0; x < N; ++x) {
                Real v = row[x];
                buf[x] = v;
                buf[x + N] = v;
                sum_x += v;
            }
            const Real r = eps_29 * sum_x;
            const Real* bptr = buf + base_y[y];
            Real y_sum = 0;
            for (int z = 0; z < N; ++z) {
                Real v = (one_minus_eps * bptr[step_x[z]] + r) * em[z];
                next_alpha[z * N + y] = v;
                y_sum += v;
            }
            step_norm += static_cast<double>(y_sum);
        }
        log_lr += std::log(step_norm);
        if (log_lr > max_log_lr) max_log_lr = log_lr;

        Real s_inv = static_cast<Real>(1.0 / step_norm);
        for (int i = 0; i < N2; ++i) {
            alpha[i] = next_alpha[i] * s_inv;
        }

        if (early_stop && ((t + 1) & 7) == 0) {
            if (log_lr >= fire_thresh) {
                decision = DECISION_FIRE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
            if (log_lr <= exclude_thresh) {
                decision = DECISION_EXCLUDE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
        }
    }

    if (max_log_lr >= fire_thresh) {
        decision = DECISION_FIRE;
    } else if (log_lr <= exclude_thresh) {
        decision = DECISION_EXCLUDE;
    }
    return {log_lr, max_log_lr, decision, runes_used};
}

template <typename Real>
EvalResult score_order3(
    const int* cipher,
    int len,
    int a1,
    int a2,
    int a3,
    const Real* emit,
    double eps_d,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop,
    Real* alpha,
    Real* next_alpha
) {
    if (len < 3) {
        return score_short_prefix(cipher, len, emit, fire_thresh, exclude_thresh, early_stop);
    }

    const int inv_a3 = INV29[a3];
    int step_w[N];
    for (int z = 0; z < N; ++z) {
        step_w[z] = (inv_a3 * z) % N;
    }
    int base_xy[N2];
    for (int x = 0; x < N; ++x) {
        int a2x = a2 * x;
        for (int y = 0; y < N; ++y) {
            int tmp = (inv_a3 * (a1 * y + a2x)) % N;
            base_xy[x * N + y] = (N - tmp) % N;
        }
    }

    const Real one_minus_eps = static_cast<Real>(1.0 - eps_d);
    const Real eps_29 = static_cast<Real>(eps_d / 29.0);

    double norm = 0.0;
    const Real* em0 = emit + cipher[0] * N;
    const Real* em1 = emit + cipher[1] * N;
    const Real* em2 = emit + cipher[2] * N;
    constexpr Real inv_24389 = static_cast<Real>(1.0 / 24389.0);

    for (int x = 0; x < N; ++x) {
        Real ex = em1[x] * inv_24389;
        for (int y = 0; y < N; ++y) {
            Real exy = ex * em2[y];
            Real* dst = alpha + (x * N + y) * N;
            Real row_sum = 0;
            for (int w = 0; w < N; ++w) {
                Real v = exy * em0[w];
                dst[w] = v;
                row_sum += v;
            }
            norm += static_cast<double>(row_sum);
        }
    }

    double log_lr = std::log(norm);
    double max_log_lr = std::max(0.0, log_lr);
    Real inv_norm = static_cast<Real>(1.0 / norm);
    for (int i = 0; i < N3; ++i) {
        alpha[i] *= inv_norm;
    }

    int runes_used = len;
    int decision = DECISION_INCONCLUSIVE;

    for (int t = 3; t < len; ++t) {
        const Real* em = emit + cipher[t] * N;
        double step_norm = 0.0;

        for (int y = 0; y < N; ++y) {
            Real* next_y = next_alpha + y * N2;
            for (int x = 0; x < N; ++x) {
                const Real* row = alpha + (x * N + y) * N;
                Real buf[58];
                Real sum_w = 0;
                for (int w = 0; w < N; ++w) {
                    Real v = row[w];
                    buf[w] = v;
                    buf[w + N] = v;
                    sum_w += v;
                }
                const Real r = eps_29 * sum_w;
                const Real* bptr = buf + base_xy[x * N + y];
                for (int z = 0; z < N; ++z) {
                    next_y[z * N + x] = (one_minus_eps * bptr[step_w[z]] + r) * em[z];
                }
            }
            Real y_sum = 0;
            for (int i = 0; i < N2; ++i) {
                y_sum += next_y[i];
            }
            step_norm += static_cast<double>(y_sum);
        }

        log_lr += std::log(step_norm);
        if (log_lr > max_log_lr) max_log_lr = log_lr;

        Real s_inv = static_cast<Real>(1.0 / step_norm);
        for (int i = 0; i < N3; ++i) {
            alpha[i] = next_alpha[i] * s_inv;
        }

        if (early_stop && ((t + 1) & 7) == 0) {
            if (log_lr >= fire_thresh) {
                decision = DECISION_FIRE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
            if (log_lr <= exclude_thresh) {
                decision = DECISION_EXCLUDE;
                runes_used = t + 1;
                return {log_lr, max_log_lr, decision, runes_used};
            }
        }
    }

    if (max_log_lr >= fire_thresh) {
        decision = DECISION_FIRE;
    } else if (log_lr <= exclude_thresh) {
        decision = DECISION_EXCLUDE;
    }
    return {log_lr, max_log_lr, decision, runes_used};
}

#ifdef __AVX512F__
inline void transpose_8x8_store(
    const float* __restrict__ src,
    int src_stride,
    float* __restrict__ dst,
    int dst_stride,
    int valid_rows,
    __m256i col_mask,
    bool use_mask
) {
    __m256 r0 = _mm256_load_ps(src + 0 * src_stride);
    __m256 r1 = _mm256_load_ps(src + 1 * src_stride);
    __m256 r2 = _mm256_load_ps(src + 2 * src_stride);
    __m256 r3 = _mm256_load_ps(src + 3 * src_stride);
    __m256 r4 = _mm256_load_ps(src + 4 * src_stride);
    __m256 r5 = _mm256_load_ps(src + 5 * src_stride);
    __m256 r6 = _mm256_load_ps(src + 6 * src_stride);
    __m256 r7 = _mm256_load_ps(src + 7 * src_stride);

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 tt0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 tt1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 tt2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 tt3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 tt4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 tt5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 tt6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 tt7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    __m256 out[8] = {
        _mm256_permute2f128_ps(tt0, tt4, 0x20),
        _mm256_permute2f128_ps(tt1, tt5, 0x20),
        _mm256_permute2f128_ps(tt2, tt6, 0x20),
        _mm256_permute2f128_ps(tt3, tt7, 0x20),
        _mm256_permute2f128_ps(tt0, tt4, 0x31),
        _mm256_permute2f128_ps(tt1, tt5, 0x31),
        _mm256_permute2f128_ps(tt2, tt6, 0x31),
        _mm256_permute2f128_ps(tt3, tt7, 0x31)
    };

    if (!use_mask) {
        for (int k = 0; k < valid_rows; ++k) {
            _mm256_storeu_ps(dst + k * dst_stride, out[k]);
        }
    } else {
        for (int k = 0; k < valid_rows; ++k) {
            _mm256_maskstore_ps(dst + k * dst_stride, col_mask, out[k]);
        }
    }
}

EvalResult score_order3_float_avx512(
    const int* __restrict__ cipher,
    int len,
    int a1,
    int a2,
    int a3,
    const float* __restrict__ emit,
    double eps_d,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop,
    float* __restrict__ alpha,
    float* __restrict__ next_alpha
) {
    if (len < 3) {
        return score_short_prefix(cipher, len, emit, fire_thresh, exclude_thresh, early_stop);
    }

    const int inv_a3 = INV29[a3];
    int step_w[N];
    for (int z = 0; z < N; ++z) {
        step_w[z] = (inv_a3 * z) % N;
    }

    // Precompute the 29 permutation vectors (2 ZMM indices per base shift 0..28).
    __m512i idx0[N];
    __m512i idx1[N];
    alignas(64) int32_t pbuf0[16];
    alignas(64) int32_t pbuf1[16];
    for (int b = 0; b < N; ++b) {
        for (int z = 0; z < 16; ++z) {
            int w = b + step_w[z];
            if (w >= N) w -= N;
            pbuf0[z] = w;
        }
        for (int z = 16; z < N; ++z) {
            int w = b + step_w[z];
            if (w >= N) w -= N;
            pbuf1[z - 16] = w;
        }
        pbuf1[13] = 0;
        pbuf1[14] = 0;
        pbuf1[15] = 0;
        idx0[b] = _mm512_load_si512(pbuf0);
        idx1[b] = _mm512_load_si512(pbuf1);
    }

    uint8_t base_xy[N2];
    for (int x = 0; x < N; ++x) {
        int a2x = a2 * x;
        for (int y = 0; y < N; ++y) {
            int tmp = (inv_a3 * (a1 * y + a2x)) % N;
            base_xy[x * N + y] = static_cast<uint8_t>((N - tmp) % N);
        }
    }

    const float one_minus_eps = static_cast<float>(1.0 - eps_d);
    const float eps_29 = static_cast<float>(eps_d / 29.0);
    const __m512 v_ome = _mm512_set1_ps(one_minus_eps);
    const __m512 v_eps29 = _mm512_set1_ps(eps_29);

    double norm = 0.0;
    const float* em0 = emit + cipher[0] * N;
    const float* em1 = emit + cipher[1] * N;
    const float* em2 = emit + cipher[2] * N;
    constexpr float inv_24389 = 1.0f / 24389.0f;

    for (int x = 0; x < N; ++x) {
        float ex = em1[x] * inv_24389;
        for (int y = 0; y < N; ++y) {
            float exy = ex * em2[y];
            float* dst = alpha + (x * N + y) * N;
            float row_sum = 0.0f;
            for (int w = 0; w < N; ++w) {
                float v = exy * em0[w];
                dst[w] = v;
                row_sum += v;
            }
            norm += static_cast<double>(row_sum);
        }
    }

    double log_lr = std::log(norm);
    double max_log_lr = std::max(0.0, log_lr);
    float inv_norm = static_cast<float>(1.0 / norm);
    const __m512 v_inv0 = _mm512_set1_ps(inv_norm);
    int i = 0;
    for (; i + 16 <= N3; i += 16) {
        _mm512_storeu_ps(alpha + i, _mm512_mul_ps(_mm512_loadu_ps(alpha + i), v_inv0));
    }
    for (; i < N3; ++i) {
        alpha[i] *= inv_norm;
    }

    int runes_used = len;
    int decision = DECISION_INCONCLUSIVE;

    float* __restrict__ a_ptr = alpha;
    float* __restrict__ na_ptr = next_alpha;
    alignas(64) float tile[32 * 32] = {};
    const __m256i mask5 = _mm256_set_epi32(0, 0, 0, -1, -1, -1, -1, -1);

    for (int t = 3; t < len; ++t) {
        const float* em = emit + cipher[t] * N;
        const __m512 v_em0 = _mm512_loadu_ps(em);
        const __m512 v_em1 = _mm512_maskz_loadu_ps(0x1FFF, em + 16);

        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const float* row = a_ptr + (x * N + y) * N;
                const __m512 v0 = _mm512_loadu_ps(row);
                const __m512 v1 = _mm512_maskz_loadu_ps(0x1FFF, row + 16);
                const float sum_w = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
                const __m512 v_r = _mm512_mul_ps(v_eps29, _mm512_set1_ps(sum_w));

                const int b = base_xy[x * N + y];
                const __m512 p0 = _mm512_permutex2var_ps(v0, idx0[b], v1);
                const __m512 p1 = _mm512_permutex2var_ps(v0, idx1[b], v1);

                const __m512 out0 = _mm512_mul_ps(_mm512_fmadd_ps(v_ome, p0, v_r), v_em0);
                const __m512 out1 = _mm512_mul_ps(_mm512_fmadd_ps(v_ome, p1, v_r), v_em1);

                _mm512_store_ps(tile + x * 32, out0);
                _mm512_store_ps(tile + x * 32 + 16, out1);
            }

            float* __restrict__ next_y = na_ptr + y * N2;
            for (int bx = 0; bx < 24; bx += 8) {
                transpose_8x8_store(tile + bx * 32 + 0,  32, next_y + 0 * N + bx,  N, 8, mask5, false);
                transpose_8x8_store(tile + bx * 32 + 8,  32, next_y + 8 * N + bx,  N, 8, mask5, false);
                transpose_8x8_store(tile + bx * 32 + 16, 32, next_y + 16 * N + bx, N, 8, mask5, false);
                transpose_8x8_store(tile + bx * 32 + 24, 32, next_y + 24 * N + bx, N, 5, mask5, false);
            }
            transpose_8x8_store(tile + 24 * 32 + 0,  32, next_y + 0 * N + 24,  N, 8, mask5, true);
            transpose_8x8_store(tile + 24 * 32 + 8,  32, next_y + 8 * N + 24,  N, 8, mask5, true);
            transpose_8x8_store(tile + 24 * 32 + 16, 32, next_y + 16 * N + 24, N, 8, mask5, true);
            transpose_8x8_store(tile + 24 * 32 + 24, 32, next_y + 24 * N + 24, N, 5, mask5, true);
        }

        std::swap(a_ptr, na_ptr);

        const bool is_check = ((t + 1) & 7) == 0 || (t == len - 1);
        if (!early_stop || is_check) {
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= N3; k += 16) {
                acc = _mm512_add_ps(acc, _mm512_loadu_ps(a_ptr + k));
            }
            double step_norm = static_cast<double>(_mm512_reduce_add_ps(acc));
            for (; k < N3; ++k) {
                step_norm += static_cast<double>(a_ptr[k]);
            }

            log_lr += std::log(step_norm);
            if (log_lr > max_log_lr) max_log_lr = log_lr;

            const float s_inv = static_cast<float>(1.0 / step_norm);
            const __m512 v_sinv = _mm512_set1_ps(s_inv);
            int m = 0;
            for (; m + 16 <= N3; m += 16) {
                _mm512_storeu_ps(a_ptr + m, _mm512_mul_ps(_mm512_loadu_ps(a_ptr + m), v_sinv));
            }
            for (; m < N3; ++m) {
                a_ptr[m] *= s_inv;
            }

            if (early_stop && ((t + 1) & 7) == 0) {
                if (log_lr >= fire_thresh) {
                    decision = DECISION_FIRE;
                    runes_used = t + 1;
                    return {log_lr, max_log_lr, decision, runes_used};
                }
                if (log_lr <= exclude_thresh) {
                    decision = DECISION_EXCLUDE;
                    runes_used = t + 1;
                    return {log_lr, max_log_lr, decision, runes_used};
                }
            }
        }
    }

    if (max_log_lr >= fire_thresh) {
        decision = DECISION_FIRE;
    } else if (log_lr <= exclude_thresh) {
        decision = DECISION_EXCLUDE;
    }
    return {log_lr, max_log_lr, decision, runes_used};
}
#endif

template <typename Real>
EvalResult dispatch_score(
    const int* cipher,
    int len,
    const int* taps,
    int order,
    const Real* emit,
    double eps,
    double fire_thresh,
    double exclude_thresh,
    bool early_stop,
    Real* alpha,
    Real* next_alpha
) {
    if (order == 1) {
        return score_order1<Real>(
            cipher, len, taps[0], emit, eps, fire_thresh, exclude_thresh, early_stop
        );
    } else if (order == 2) {
        return score_order2<Real>(
            cipher, len, taps[0], taps[1], emit, eps, fire_thresh, exclude_thresh, early_stop,
            alpha, next_alpha
        );
    } else {
#ifdef __AVX512F__
        if constexpr (std::is_same_v<Real, float>) {
            return score_order3_float_avx512(
                cipher, len, taps[0], taps[1], taps[2], emit, eps, fire_thresh, exclude_thresh, early_stop,
                alpha, next_alpha
            );
        }
#endif
        return score_order3<Real>(
            cipher, len, taps[0], taps[1], taps[2], emit, eps, fire_thresh, exclude_thresh, early_stop,
            alpha, next_alpha
        );
    }
}

} // namespace

extern "C" {

struct CandidateResult {
    int section_idx;
    int order;
    int a1;
    int a2;
    int a3;
    int mode;
    int decision;
    int runes_used;
    int reverified;
    double log_lr;
    double max_log_lr;
};

struct SweepSummary {
    int total_trials;
    int fire_count;
    int exclude_count;
    int inconclusive_count;
    int double_rechecked_count;
    double best_log_lr;
    double best_max_log_lr;
    long long runes_used_by_order[4];
    long long total_runes_by_order[4];
    int n_candidates_returned;
};

int score_recurrence_c(
    const int* cipher,
    int len,
    const int* taps,
    int order,
    const double* q,
    int mode,
    double eps,
    int early_stop,
    int use_double,
    double fire_thresh,
    double exclude_thresh,
    double* out_log_lr,
    double* out_max_log_lr,
    int* out_decision,
    int* out_runes_used
) {
    if (!cipher && len > 0) return -1;
    if (!taps || order < 1 || order > 3 || !q) return -1;
    if (taps[order - 1] <= 0 || taps[order - 1] >= N) return -2;

    EvalResult res{};
    if (use_double) {
        double emit[N2];
        build_emit_table<double>(q, mode, emit);
        std::vector<double> alpha(order == 3 ? N3 : (order == 2 ? N2 : N));
        std::vector<double> next_alpha(order == 3 ? N3 : (order == 2 ? N2 : N));
        res = dispatch_score<double>(
            cipher, len, taps, order, emit, eps, fire_thresh, exclude_thresh, early_stop != 0,
            alpha.data(), next_alpha.data()
        );
    } else {
        float emit_f[N2];
        build_emit_table<float>(q, mode, emit_f);
        std::vector<float> alpha_f((order == 3 ? N3 : (order == 2 ? N2 : N)) + 32);
        std::vector<float> next_alpha_f((order == 3 ? N3 : (order == 2 ? N2 : N)) + 32);
        res = dispatch_score<float>(
            cipher, len, taps, order, emit_f, eps, fire_thresh, exclude_thresh, early_stop != 0,
            alpha_f.data(), next_alpha_f.data()
        );
        if (res.max_log_lr > 5.0 || res.log_lr > 5.0) {
            double emit_d[N2];
            build_emit_table<double>(q, mode, emit_d);
            std::vector<double> alpha_d(order == 3 ? N3 : (order == 2 ? N2 : N));
            std::vector<double> next_alpha_d(order == 3 ? N3 : (order == 2 ? N2 : N));
            res = dispatch_score<double>(
                cipher, len, taps, order, emit_d, eps, fire_thresh, exclude_thresh, early_stop != 0,
                alpha_d.data(), next_alpha_d.data()
            );
        }
    }

    *out_log_lr = res.log_lr;
    *out_max_log_lr = res.max_log_lr;
    *out_decision = res.decision;
    *out_runes_used = res.runes_used;
    return 0;
}

int sweep_recurrences_c(
    int n_sections,
    const int* const* sections,
    const int* section_lens,
    const int* orders,
    const int* taps_flat,   // 3 ints per tap vector
    int n_taps,
    const int* modes,
    int n_modes,
    const double* q,
    double eps,
    double fire_thresh,
    double exclude_thresh,
    double double_recheck_thresh,
    int early_stop,
    CandidateResult* out_candidates,
    int max_candidates,
    SweepSummary* out_summary
) {
    if (n_sections <= 0 || !sections || !section_lens || !orders || !taps_flat || n_taps <= 0 || !modes || n_modes <= 0 || !q || !out_summary) {
        return -1;
    }

    // Precompute emission tables for each mode in float and double.
    std::vector<float> emit_f_all(n_modes * N2);
    std::vector<double> emit_d_all(n_modes * N2);
    for (int m_idx = 0; m_idx < n_modes; ++m_idx) {
        build_emit_table<float>(q, modes[m_idx], emit_f_all.data() + m_idx * N2);
        build_emit_table<double>(q, modes[m_idx], emit_d_all.data() + m_idx * N2);
    }

    const int n_threads = omp_get_max_threads();
    std::vector<SweepSummary> thread_sums(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        std::memset(&thread_sums[t], 0, sizeof(SweepSummary));
        thread_sums[t].best_log_lr = -1e30;
        thread_sums[t].best_max_log_lr = -1e30;
    }
    std::vector<std::vector<CandidateResult>> thread_cands(n_threads);

    // Flatten work items by (section_idx, mode_idx, tap_idx) for fine-grained dynamic load balancing.
    const long long total_jobs = static_cast<long long>(n_sections) * n_modes * n_taps;

    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        SweepSummary& ts = thread_sums[tid];
        std::vector<CandidateResult>& tc = thread_cands[tid];

        std::vector<float> alpha_f(N3 + 32);
        std::vector<float> next_alpha_f(N3 + 32);
        std::vector<double> alpha_d(N3 + 32);
        std::vector<double> next_alpha_d(N3 + 32);

        std::vector<CandidateResult> top_local;
        top_local.reserve(64);
        double min_top = -1e30;

        #pragma omp for schedule(dynamic, 32)
        for (long long job = 0; job < total_jobs; ++job) {
            const int tap_idx = static_cast<int>(job % n_taps);
            const long long rem = job / n_taps;
            const int m_idx = static_cast<int>(rem % n_modes);
            const int sec_idx = static_cast<int>(rem / n_modes);

            const int order = orders[tap_idx];
            const int* tap = taps_flat + tap_idx * 3;
            const int mode = modes[m_idx];
            const int* cipher = sections[sec_idx];
            const int clen = section_lens[sec_idx];

            EvalResult res = dispatch_score<float>(
                cipher, clen, tap, order,
                emit_f_all.data() + m_idx * N2,
                eps, fire_thresh, exclude_thresh, early_stop != 0,
                alpha_f.data(), next_alpha_f.data()
            );

            int reverified = 0;
            if (res.max_log_lr > double_recheck_thresh || res.log_lr > double_recheck_thresh) {
                res = dispatch_score<double>(
                    cipher, clen, tap, order,
                    emit_d_all.data() + m_idx * N2,
                    eps, fire_thresh, exclude_thresh, early_stop != 0,
                    alpha_d.data(), next_alpha_d.data()
                );
                reverified = 1;
                ts.double_rechecked_count += 1;
            }

            ts.total_trials += 1;
            if (res.decision == DECISION_FIRE) {
                ts.fire_count += 1;
            } else if (res.decision == DECISION_EXCLUDE) {
                ts.exclude_count += 1;
            } else {
                ts.inconclusive_count += 1;
            }
            if (res.log_lr > ts.best_log_lr) ts.best_log_lr = res.log_lr;
            if (res.max_log_lr > ts.best_max_log_lr) ts.best_max_log_lr = res.max_log_lr;
            ts.runes_used_by_order[order] += res.runes_used;
            ts.total_runes_by_order[order] += clen;

            const bool interesting = (res.decision == DECISION_FIRE) || (res.max_log_lr > double_recheck_thresh);
            if (interesting || static_cast<int>(top_local.size()) < 32 || res.max_log_lr > min_top) {
                CandidateResult cr{
                    sec_idx,
                    order,
                    tap[0],
                    order >= 2 ? tap[1] : 0,
                    order >= 3 ? tap[2] : 0,
                    mode,
                    res.decision,
                    res.runes_used,
                    reverified,
                    res.log_lr,
                    res.max_log_lr
                };
                if (interesting) {
                    tc.push_back(cr);
                } else {
                    top_local.push_back(cr);
                    if (top_local.size() > 32) {
                        auto min_it = std::min_element(
                            top_local.begin(), top_local.end(),
                            [](const CandidateResult& a, const CandidateResult& b) {
                                return a.max_log_lr < b.max_log_lr;
                            }
                        );
                        *min_it = top_local.back();
                        top_local.pop_back();
                        min_top = std::min_element(
                            top_local.begin(), top_local.end(),
                            [](const CandidateResult& a, const CandidateResult& b) {
                                return a.max_log_lr < b.max_log_lr;
                            }
                        )->max_log_lr;
                    }
                }
            }
        }

        for (const auto& cr : top_local) {
            tc.push_back(cr);
        }
    }

    // Merge thread summaries and candidates
    SweepSummary merged{};
    merged.best_log_lr = -1e30;
    merged.best_max_log_lr = -1e30;
    std::vector<CandidateResult> all_cands;
    for (int t = 0; t < n_threads; ++t) {
        const SweepSummary& ts = thread_sums[t];
        merged.total_trials += ts.total_trials;
        merged.fire_count += ts.fire_count;
        merged.exclude_count += ts.exclude_count;
        merged.inconclusive_count += ts.inconclusive_count;
        merged.double_rechecked_count += ts.double_rechecked_count;
        if (ts.best_log_lr > merged.best_log_lr) merged.best_log_lr = ts.best_log_lr;
        if (ts.best_max_log_lr > merged.best_max_log_lr) merged.best_max_log_lr = ts.best_max_log_lr;
        for (int o = 1; o <= 3; ++o) {
            merged.runes_used_by_order[o] += ts.runes_used_by_order[o];
            merged.total_runes_by_order[o] += ts.total_runes_by_order[o];
        }
        all_cands.insert(all_cands.end(), thread_cands[t].begin(), thread_cands[t].end());
    }

    std::sort(all_cands.begin(), all_cands.end(), [](const CandidateResult& a, const CandidateResult& b) {
        if (a.max_log_lr != b.max_log_lr) return a.max_log_lr > b.max_log_lr;
        return a.log_lr > b.log_lr;
    });

    int to_copy = std::min(max_candidates, static_cast<int>(all_cands.size()));
    if (out_candidates && to_copy > 0) {
        std::memcpy(out_candidates, all_cands.data(), to_copy * sizeof(CandidateResult));
    }
    merged.n_candidates_returned = to_copy;
    *out_summary = merged;
    return 0;
}

} // extern "C"

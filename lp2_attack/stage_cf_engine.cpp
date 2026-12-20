#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <omp.h>

namespace {

constexpr int N_RUNES = 29;
constexpr double NEG_INF = -1e300;
constexpr double EPS_PROB = 1e-12;

struct Hit {
    double score;
    uint64_t offset;
    int32_t variant;
};

struct TopK {
    int k;
    std::vector<Hit> items;

    explicit TopK(int top_k) : k(std::max(1, top_k)) {
        items.reserve(static_cast<size_t>(k) + 1);
    }

    inline double min_score() const {
        if (static_cast<int>(items.size()) < k) return NEG_INF;
        return items.back().score;
    }

    inline void push(double score, uint64_t offset, int32_t variant) {
        if (!std::isfinite(score)) return;
        if (static_cast<int>(items.size()) >= k && score <= items.back().score) {
            return;
        }
        Hit h{score, offset, variant};
        auto it = items.begin();
        while (it != items.end() && it->score > h.score) ++it;
        items.insert(it, h);
        if (static_cast<int>(items.size()) > k) {
            items.pop_back();
        }
    }

    void merge_from(const TopK& other) {
        for (const auto& h : other.items) {
            push(h.score, h.offset, h.variant);
        }
    }
};

inline int mod29(int x) {
    int r = x % N_RUNES;
    return r < 0 ? r + N_RUNES : r;
}

inline int mod53(int x) {
    int r = x % 53;
    return r < 0 ? r + 53 : r;
}

// Fast lookup table for fixed-alignment variants:
//   lut[v * cipher_len * 29 + j * 29 + b_mod] -> int16 scaled unigram LLR (x 256)
//   decode_lut[v * cipher_len * 29 + j * 29 + b_mod] -> plaintext rune in [0, 28]
constexpr int COMP_VARIANTS = 16;
// 0: sub_fwd            p = (c - k) % 29
// 1: add_fwd            p = (c + k) % 29
// 2: beaufort_fwd       p = (k - c) % 29
// 3: atbash_beau_fwd    p = (c - k - 1) % 29   [c = (k - (28 - p)) % 29]
// 4: atbash_sub_fwd     p = (28 + k - c) % 29  [c = ((28 - p) + k) % 29]
// 5: atbash_add_fwd     p = (28 - k - c) % 29  [c = ((28 - p) - k) % 29]
// 6: sub_rev
// 7: add_rev
// 8: beaufort_rev
// 9: atbash_beau_rev
// 10: not_sub_fwd       kn = (~b & 0xFF) % 29
// 11: not_add_fwd
// 12: not_beaufort_fwd
// 13: not_atbash_beau_fwd
// 14: not_sub_rev
// 15: not_beaufort_rev

inline int comp_decode_rune(int v, int c_fwd, int c_rev, int k_norm, int k_not) {
    switch (v) {
        case 0: return mod29(c_fwd - k_norm);
        case 1: return mod29(c_fwd + k_norm);
        case 2: return mod29(k_norm - c_fwd);
        case 3: return mod29(c_fwd - k_norm - 1);
        case 4: return mod29(28 + k_norm - c_fwd);
        case 5: return mod29(28 - k_norm - c_fwd);
        case 6: return mod29(c_rev - k_norm);
        case 7: return mod29(c_rev + k_norm);
        case 8: return mod29(k_norm - c_rev);
        case 9: return mod29(c_rev - k_norm - 1);
        case 10: return mod29(c_fwd - k_not);
        case 11: return mod29(c_fwd + k_not);
        case 12: return mod29(k_not - c_fwd);
        case 13: return mod29(c_fwd - k_not - 1);
        case 14: return mod29(c_rev - k_not);
        case 15: return mod29(k_not - c_rev);
        default: return 0;
    }
}

inline bool comp_uses_not(int v) {
    return v >= 10;
}

inline bool comp_is_rev(int v) {
    return (v >= 6 && v <= 9) || v == 14 || v == 15;
}

inline double score_full_fixed(
    const uint8_t* pbuf,
    int len,
    const double* log_ratio,
    const double* bigram_llr,
    bool check_rev_bigram
) {
    double s = 0.0;
    for (int i = 0; i < len; ++i) {
        s += log_ratio[pbuf[i]];
    }
    if (bigram_llr != nullptr && len >= 2) {
        double bi_fwd = 0.0;
        for (int i = 1; i < len; ++i) {
            bi_fwd += bigram_llr[static_cast<size_t>(pbuf[i - 1]) * N_RUNES + pbuf[i]];
        }
        if (check_rev_bigram) {
            double bi_rev = 0.0;
            for (int i = len - 2; i >= 0; --i) {
                bi_rev += bigram_llr[static_cast<size_t>(pbuf[i + 1]) * N_RUNES + pbuf[i]];
            }
            s += 0.7 * std::max(bi_fwd, bi_rev);
        } else {
            s += 0.7 * bi_fwd;
        }
    }
    return s;
}

// Fast mod-29 lookup table for uint8_t bytes.
inline void init_mod_luts(uint8_t mod_lut[256], uint8_t not_mod_lut[256]) {
    for (int b = 0; b < 256; ++b) {
        mod_lut[b] = static_cast<uint8_t>(b % N_RUNES);
        not_mod_lut[b] = static_cast<uint8_t>((255 - b) % N_RUNES);
    }
}

inline int decrypt_mode3(int c, int k, int mode) {
    // 0: sub  c = (p + k) % 29 => p = (c - k) % 29
    // 1: add  c = (p - k) % 29 => p = (c + k) % 29
    // 2: beau c = (k - p) % 29 => p = (k - c) % 29
    if (mode == 0) return mod29(c - k);
    if (mode == 1) return mod29(c + k);
    return mod29(k - c);
}

// Exact banded Viterbi DP for V-DELETE starting strictly at pad offset `off`.
// c[0] is aligned to key[off] (first cipher rune is never deleted).
// Match transition: (t-1, j_prev) -> (t, j) emits c[t] decoded with k[j].
// Delete transition: (t, j-1) -> (t, j) deletes a doublet matching c[t],
//   contributing log(drop_prob * q[dec(c[t], k[j])]) (no 29x factor since nothing emitted).
double vdelete_viterbi_score(
    const uint8_t* cipher,
    int L,
    const uint8_t* kbuf, // length >= L + max_del
    const double* q_probs,
    const double* log_ratio,
    const double* bigram_llr,
    double keep_doublet_prob,
    int max_del,
    int mode,
    int* out_best_del
) {
    const double drop_prob = std::max(EPS_PROB, 1.0 - keep_doublet_prob);
    const double log_keep_dup = std::log(std::max(EPS_PROB, keep_doublet_prob));

    double log_del_q[N_RUNES];
    for (int p = 0; p < N_RUNES; ++p) {
        log_del_q[p] = std::log(std::max(EPS_PROB, drop_prob * q_probs[p]));
    }

    const int W = max_del + 1;
    // dp[d] = best score after emitting cipher[t] with cumulative deletions d (key idx j = t + d).
    // Track backpointer only if bigram_llr != nullptr.
    std::vector<double> dp(static_cast<size_t>(W), NEG_INF);
    std::vector<double> prev_dp(static_cast<size_t>(W), NEG_INF);
    std::vector<int8_t> bp;
    if (bigram_llr != nullptr) {
        bp.assign(static_cast<size_t>(L) * W, -1);
    }

    // t = 0: d = 0 is forced (first rune emitted before any doublet check).
    dp[0] = log_ratio[decrypt_mode3(cipher[0], kbuf[0], mode)];
    // Deletions right after c[0] (matching c[0]):
    for (int d = 1; d <= max_del; ++d) {
        const int p_del = decrypt_mode3(cipher[0], kbuf[d], mode);
        dp[d] = dp[d - 1] + log_del_q[p_del];
        if (bigram_llr != nullptr) bp[d] = static_cast<int8_t>(d - 1);
    }

    for (int t = 1; t < L; ++t) {
        prev_dp.swap(dp);
        const uint8_t ct = cipher[t];
        const double dup_pen = (ct == cipher[t - 1]) ? log_keep_dup : 0.0;
        const size_t row = static_cast<size_t>(t) * W;

        // Match step: (t-1, d) -> (t, d) uses key index t + d
        for (int d = 0; d <= max_del; ++d) {
            const int p_t = decrypt_mode3(ct, kbuf[t + d], mode);
            dp[d] = prev_dp[d] + log_ratio[p_t] + dup_pen;
            if (bigram_llr != nullptr) bp[row + d] = static_cast<int8_t>(d);
        }
        // Delete steps after emitting c[t] (must match c[t]):
        for (int d = 1; d <= max_del; ++d) {
            const int p_del = decrypt_mode3(ct, kbuf[t + d], mode);
            const double cand = dp[d - 1] + log_del_q[p_del];
            if (cand > dp[d]) {
                dp[d] = cand;
                if (bigram_llr != nullptr) bp[row + d] = static_cast<int8_t>(-1); // came from same t, d-1
            }
        }
    }

    int best_d = 0;
    double best = dp[0];
    for (int d = 1; d <= max_del; ++d) {
        if (dp[d] > best) {
            best = dp[d];
            best_d = d;
        }
    }
    if (out_best_del != nullptr) *out_best_del = best_d;

    if (bigram_llr != nullptr && L >= 2 && std::isfinite(best)) {
        // Reconstruct matched key indices (skipping deletion arcs) to add bigram LLR.
        std::vector<uint8_t> pseq(static_cast<size_t>(L), 0);
        int cur_d = best_d;
        for (int t = L - 1; t >= 0; --t) {
            const size_t row = static_cast<size_t>(t) * W;
            while (t == 0 ? (cur_d > 0) : (bp[row + cur_d] == -1)) {
                cur_d--;
            }
            pseq[t] = static_cast<uint8_t>(decrypt_mode3(cipher[t], kbuf[t + cur_d], mode));
        }
        double bi = 0.0;
        for (int t = 1; t < L; ++t) {
            bi += bigram_llr[static_cast<size_t>(pseq[t - 1]) * N_RUNES + pseq[t]];
        }
        best += 0.65 * bi;
    }

    return best;
}

// Exact banded Viterbi DP for F-interrupters starting at pad offset `off`.
// Whenever cipher[i] != 0: MUST consume key[j] and decode p = dec(cipher[i], key[j]).
// Whenever cipher[i] == 0: binary choice:
//   (a) real plaintext F (p = 0): key index j does NOT advance, score += log_ratio[0].
//   (b) accidental c == 0 (encrypted non-F): key index j DOES advance (+1), score += log_ratio[p] (if p != 0).
double finterrupter_viterbi_score(
    const uint8_t* cipher,
    int L,
    const uint8_t* kbuf,   // mod-29 key bytes; length >= L
    const double* log_ratio,
    const double* bigram_llr,
    int variant,           // 0:sub 1:add 2:beau 3:atbash_beau 4:sub_rev 5:beau_rev 6:not_sub 7:not_beau
    bool is_rev,
    const int* zero_prefix // zero_prefix[i] = count of cipher[0..i] == 0 (size L)
) {
    auto dec = [&](int c, int k) -> int {
        switch (variant) {
            case 0: return mod29(c - k);
            case 1: return mod29(c + k);
            case 2: return mod29(k - c);
            case 3: return mod29(c - k - 1);
            case 4: return mod29(c - k);
            case 5: return mod29(k - c);
            case 6: return mod29(c - k);
            case 7: return mod29(k - c);
            default: return 0;
        }
    };

    const int max_d = zero_prefix[L - 1];
    const int W = max_d + 1;
    std::vector<double> dp(static_cast<size_t>(W), NEG_INF);
    std::vector<double> prev_dp(static_cast<size_t>(W), NEG_INF);
    std::vector<int8_t> bp;
    if (bigram_llr != nullptr) {
        bp.assign(static_cast<size_t>(L) * W, -1); // 0 = same d (key advanced), 1 = d-1 (F hold)
    }

    // d = number of unencrypted F interrupters seen so far; key index consumed by step i is (i - d).
    const int c0 = is_rev ? (cipher[L - 1] % N_RUNES) : (cipher[0] % N_RUNES);
    if (c0 == 0) {
        // Option 0: accidental c == 0, key advances (j=0, d=0)
        const int p0 = dec(0, kbuf[0]);
        if (p0 != 0) {
            dp[0] = log_ratio[p0];
            if (bigram_llr != nullptr) bp[0] = 0;
        }
        // Option 1: real plaintext F, key holds (d=1)
        dp[1] = log_ratio[0];
        if (bigram_llr != nullptr) bp[1] = 1;
    } else {
        dp[0] = log_ratio[dec(c0, kbuf[0])];
        if (bigram_llr != nullptr) bp[0] = 0;
    }

    for (int i = 1; i < L; ++i) {
        prev_dp.swap(dp);
        std::fill(dp.begin(), dp.end(), NEG_INF);
        const int ci = is_rev ? (cipher[L - 1 - i] % N_RUNES) : (cipher[i] % N_RUNES);
        const int hi = zero_prefix[i];
        const size_t row = static_cast<size_t>(i) * W;

        if (ci != 0) {
            for (int d = 0; d <= hi; ++d) {
                if (prev_dp[d] <= NEG_INF * 0.5) continue;
                const int j = i - d;
                if (j < 0) continue;
                dp[d] = prev_dp[d] + log_ratio[dec(ci, kbuf[j])];
                if (bigram_llr != nullptr) bp[row + d] = 0;
            }
        } else {
            for (int d = 0; d <= hi; ++d) {
                // Option A: accidental c == 0 (consume key index j = i - d, came from d)
                if (prev_dp[d] > NEG_INF * 0.5) {
                    const int j = i - d;
                    if (j >= 0) {
                        const int p_acc = dec(0, kbuf[j]);
                        if (p_acc != 0) {
                            const double cand = prev_dp[d] + log_ratio[p_acc];
                            if (cand > dp[d]) {
                                dp[d] = cand;
                                if (bigram_llr != nullptr) bp[row + d] = 0;
                            }
                        }
                    }
                }
                // Option B: real plaintext F (hold key, came from d - 1)
                if (d >= 1 && prev_dp[d - 1] > NEG_INF * 0.5) {
                    const double cand = prev_dp[d - 1] + log_ratio[0];
                    if (cand > dp[d]) {
                        dp[d] = cand;
                        if (bigram_llr != nullptr) bp[row + d] = 1;
                    }
                }
            }
        }
    }

    int best_d = -1;
    double best = NEG_INF;
    for (int d = 0; d <= max_d; ++d) {
        if (dp[d] > best) {
            best = dp[d];
            best_d = d;
        }
    }
    if (best_d < 0 || !std::isfinite(best)) return NEG_INF;

    if (bigram_llr != nullptr && L >= 2) {
        std::vector<uint8_t> pseq(static_cast<size_t>(L), 0);
        int cur_d = best_d;
        for (int i = L - 1; i >= 0; --i) {
            const int ci = is_rev ? (cipher[L - 1 - i] % N_RUNES) : (cipher[i] % N_RUNES);
            const int8_t action = bp[static_cast<size_t>(i) * W + cur_d];
            if (action == 1) {
                pseq[i] = 0;
                cur_d--;
            } else {
                pseq[i] = static_cast<uint8_t>(dec(ci, kbuf[i - cur_d]));
            }
        }
        double bi_fwd = 0.0;
        for (int i = 1; i < L; ++i) {
            bi_fwd += bigram_llr[static_cast<size_t>(pseq[i - 1]) * N_RUNES + pseq[i]];
        }
        if (is_rev) {
            double bi_rev = 0.0;
            for (int i = L - 2; i >= 0; --i) {
                bi_rev += bigram_llr[static_cast<size_t>(pseq[i + 1]) * N_RUNES + pseq[i]];
            }
            best += 0.7 * std::max(bi_fwd, bi_rev);
        } else {
            best += 0.7 * bi_fwd;
        }
    }
    return best;
}

// Precomputed probabilities for exact Markov Bigram Forward LLR (log P_H1 - log P_H0) in C17.
struct C17Tables {
    double q_probs[N_RUNES];
    double p_bi_T[N_RUNES][N_RUNES]; // p_bi_T[p_curr][p_prev] = P(p_curr | p_prev)
    bool has_bigram;
    double inv_29;
    double keep_doublet_prob;
    double keep_rekey_prob;
    double sil_prod_h1[53];
    double sil_prod_h0[53];
    double sil_prefix_h1[N_RUNES][N_RUNES];
    double sil_prefix_h0[N_RUNES][N_RUNES];
    double sil_interval_h1[N_RUNES][N_RUNES];
    double sil_interval_h0[N_RUNES][N_RUNES];
};

void build_c17_tables(
    C17Tables& tbl,
    int c17_kind,
    const double* q_probs,
    const double* bigram_prob_row_major, // P(curr | prev) at [prev * 29 + curr], or nullptr
    double keep_doublet_prob
) {
    (void)c17_kind;
    tbl.inv_29 = 1.0 / static_cast<double>(N_RUNES);
    tbl.keep_doublet_prob = std::max(EPS_PROB, keep_doublet_prob);
    tbl.keep_rekey_prob = std::max(0.0, 1.0 - keep_doublet_prob);
    tbl.has_bigram = (bigram_prob_row_major != nullptr);

    for (int p = 0; p < N_RUNES; ++p) {
        tbl.q_probs[p] = q_probs[p];
        for (int prev = 0; prev < N_RUNES; ++prev) {
            tbl.p_bi_T[p][prev] = tbl.has_bigram
                ? bigram_prob_row_major[prev * N_RUNES + p]
                : q_probs[p];
        }
    }

    for (int kp = 0; kp < 53; ++kp) {
        double sp1 = 0.0;
        double sp0 = 0.0;
        for (int p = 0; p < N_RUNES; ++p) {
            if (((p + kp) % 53) >= N_RUNES) {
                sp1 += q_probs[p];
                sp0 += tbl.inv_29;
            }
        }
        tbl.sil_prod_h1[kp] = sp1;
        tbl.sil_prod_h0[kp] = sp0;
    }

    for (int k0 = 0; k0 < N_RUNES; ++k0) {
        for (int k1 = 0; k1 < N_RUNES; ++k1) {
            double sp_pre1 = 0.0, sp_pre0 = 0.0;
            double sp_int1 = 0.0, sp_int0 = 0.0;
            for (int p = 0; p < N_RUNES; ++p) {
                const int c = (p + k0) % N_RUNES;
                if (((c + k1) % 7) >= 4) {
                    sp_pre1 += q_probs[p];
                    sp_pre0 += tbl.inv_29;
                }
                if (mod29(k1 - c) >= 16) {
                    sp_int1 += q_probs[p];
                    sp_int0 += tbl.inv_29;
                }
            }
            tbl.sil_prefix_h1[k0][k1] = sp_pre1;
            tbl.sil_prefix_h0[k0][k1] = sp_pre0;
            tbl.sil_interval_h1[k0][k1] = sp_int1;
            tbl.sil_interval_h0[k0][k1] = sp_int0;
        }
    }
}

// Fast unigram-only Forward LLR screen (scalar state) for C17.
double c17_forward_unigram_fast(
    const uint8_t* cipher,
    int L,
    const uint8_t* kbuf,
    const C17Tables& tbl,
    int c17_kind,
    int max_span,
    double* f1_prev,
    double* f1_curr,
    double* f0_prev,
    double* f0_curr,
    const uint8_t* kprod_buf
) {
    if (L <= 0 || max_span <= L) return NEG_INF;
    const int c0 = cipher[0];
    double e1_0 = 0.0;
    if (c17_kind == 0) {
        const int p0 = mod53(c0 - kprod_buf[0]);
        if (p0 >= N_RUNES) return NEG_INF;
        e1_0 = tbl.q_probs[p0];
    } else if (c17_kind == 1) {
        if (((c0 + kbuf[1]) % 7) >= 4) return NEG_INF;
        e1_0 = tbl.q_probs[mod29(c0 - kbuf[0])];
    } else {
        if (mod29(kbuf[1] - c0) >= 16) return NEG_INF;
        e1_0 = tbl.q_probs[mod29(c0 - kbuf[0])];
    }

    double llr = std::log(std::max(EPS_PROB, e1_0) / tbl.inv_29);
    f1_prev[0] = 1.0;
    f0_prev[0] = 1.0;
    int prev_lo = 0;
    int prev_hi = 0;

    for (int t = 1; t < L; ++t) {
        const int ct = cipher[t];
        const int cprev = cipher[t - 1];
        const double dup_mul = (ct == cprev) ? tbl.keep_doublet_prob : 1.0;
        const int u_start = t;
        const int max_jump = (t == 1) ? 4 : ((t <= 3) ? 5 : 14);
        int u_end = std::min(max_span - 1, prev_hi + max_jump);
        if (t <= 4) {
            u_end = std::min(u_end, t * 2 + 3);
        }
        if (u_start > u_end) return NEG_INF;

        double s1 = 0.0, s0 = 0.0;
        const int seed_from = std::max(prev_lo, t - 1);
        for (int u = seed_from; u < u_start; ++u) {
            const double pv1 = (u <= prev_hi) ? f1_prev[u] : 0.0;
            const double pv0 = (u <= prev_hi) ? f0_prev[u] : 0.0;
            double sk1 = 0.0, sk0 = 0.0;
            if (c17_kind == 0) {
                const int kp = kprod_buf[u];
                sk1 = tbl.sil_prod_h1[kp];
                sk0 = tbl.sil_prod_h0[kp];
                const int pd = mod53(cprev - kp);
                if (pd < N_RUNES) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[pd]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
            } else if (c17_kind == 1) {
                const int k0 = kbuf[u], k1 = kbuf[u + 1];
                sk1 = tbl.sil_prefix_h1[k0][k1];
                sk0 = tbl.sil_prefix_h0[k0][k1];
                if (((cprev + k1) % 7) < 4) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
            } else {
                const int k0 = kbuf[u], k1 = kbuf[u + 1];
                sk1 = tbl.sil_interval_h1[k0][k1];
                sk0 = tbl.sil_interval_h0[k0][k1];
                if (mod29(k1 - cprev) < 16) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
            }
            s1 = pv1 + s1 * sk1;
            s0 = pv0 + s0 * sk0;
        }

        double sum1 = 0.0, sum0 = 0.0;
        int cur_lo = -1, cur_hi = -1;
        for (int u = u_start; u <= u_end; ++u) {
            bool valid = false;
            double e1 = 0.0;
            if (c17_kind == 0) {
                const int p = mod53(ct - kprod_buf[u]);
                if (p < N_RUNES) { valid = true; e1 = tbl.q_probs[p] * dup_mul; }
            } else if (c17_kind == 1) {
                if (((ct + kbuf[u + 1]) % 7) < 4) { valid = true; e1 = tbl.q_probs[mod29(ct - kbuf[u])] * dup_mul; }
            } else {
                if (mod29(kbuf[u + 1] - ct) < 16) { valid = true; e1 = tbl.q_probs[mod29(ct - kbuf[u])] * dup_mul; }
            }
            if (valid && (s1 > 0.0 || s0 > 0.0)) {
                const double v1 = s1 * e1;
                const double v0 = s0 * (tbl.inv_29 * dup_mul);
                f1_curr[u] = v1;
                f0_curr[u] = v0;
                sum1 += v1;
                sum0 += v0;
                if (cur_lo < 0) cur_lo = u;
                cur_hi = u;
            } else {
                f1_curr[u] = 0.0;
                f0_curr[u] = 0.0;
            }
            if (u < u_end) {
                const double pv1 = (u >= prev_lo && u <= prev_hi) ? f1_prev[u] : 0.0;
                const double pv0 = (u >= prev_lo && u <= prev_hi) ? f0_prev[u] : 0.0;
                if (s1 > 0.0 || s0 > 0.0) {
                    double sk1 = 0.0, sk0 = 0.0;
                    if (c17_kind == 0) {
                        const int kp = kprod_buf[u];
                        sk1 = tbl.sil_prod_h1[kp];
                        sk0 = tbl.sil_prod_h0[kp];
                        const int pd = mod53(cprev - kp);
                        if (pd < N_RUNES) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[pd]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                    } else if (c17_kind == 1) {
                        const int k0 = kbuf[u], k1 = kbuf[u + 1];
                        sk1 = tbl.sil_prefix_h1[k0][k1];
                        sk0 = tbl.sil_prefix_h0[k0][k1];
                        if (((cprev + k1) % 7) < 4) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                    } else {
                        const int k0 = kbuf[u], k1 = kbuf[u + 1];
                        sk1 = tbl.sil_interval_h1[k0][k1];
                        sk0 = tbl.sil_interval_h0[k0][k1];
                        if (mod29(k1 - cprev) < 16) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                    }
                    s1 = pv1 + s1 * sk1;
                    s0 = pv0 + s0 * sk0;
                } else {
                    s1 = pv1;
                    s0 = pv0;
                }
            }
        }
        if (cur_lo < 0 || sum1 <= 0.0 || sum0 <= 0.0) return NEG_INF;
        llr += std::log(sum1 / sum0);
        const double inv1 = 1.0 / sum1;
        const double inv0 = 1.0 / sum0;
        int new_lo = -1, new_hi = -1;
        for (int u = cur_lo; u <= cur_hi; ++u) {
            const double n1 = f1_curr[u] * inv1;
            const double n0 = f0_curr[u] * inv0;
            if (n1 < 1e-7 && n0 < 1e-7) {
                f1_curr[u] = 0.0;
                f0_curr[u] = 0.0;
            } else {
                f1_curr[u] = n1;
                f0_curr[u] = n0;
                if (new_lo < 0) new_lo = u;
                new_hi = u;
            }
        }
        if (new_lo < 0) return NEG_INF;
        prev_lo = new_lo;
        prev_hi = new_hi;
        std::swap(f1_prev, f1_curr);
        std::swap(f0_prev, f0_curr);
        if (t == 6 && llr < -8.0) return NEG_INF;
        if (t == 12 && llr < -9.0) return NEG_INF;
        if (t == 18 && llr < -8.0) return NEG_INF;
    }
    return llr;
}

// Exact Markov Bigram Forward LLR = log P_H1_bigram(c | k) - log P_H0(c | k)
// for C17 constructions anchored with cipher[0] emitting at key index u = 0.
// Caps initial jump u_1 - u_0 <= 7 so phantom shifted offsets cannot jump across
// unrelated noise to merge onto a later alignment.
double c17_forward_llr_anchored(
    const uint8_t* cipher,
    int L,
    const uint8_t* kbuf,
    const C17Tables& tbl,
    int c17_kind,
    int max_span,
    double* f1_prev,
    double* f1_curr,
    double* f0_prev,
    double* f0_curr,
    int8_t* p_prev,        // scratch size >= max_span
    int8_t* p_curr,        // scratch size >= max_span
    const uint8_t* kprod_buf,
    bool early_exit
) {
    if (L <= 0 || max_span <= L) return NEG_INF;

    // t = 0 anchored strictly at u = 0.
    const int c0 = cipher[0];
    int p0 = -1;
    if (c17_kind == 0) {
        p0 = mod53(c0 - kprod_buf[0]);
        if (p0 >= N_RUNES) return NEG_INF;
    } else if (c17_kind == 1) {
        if (((c0 + kbuf[1]) % 7) >= 4) return NEG_INF;
        p0 = mod29(c0 - kbuf[0]);
    } else {
        if (mod29(kbuf[1] - c0) >= 16) return NEG_INF;
        p0 = mod29(c0 - kbuf[0]);
    }

    double llr = std::log(std::max(EPS_PROB, tbl.q_probs[p0]) / tbl.inv_29);
    f1_prev[0] = 1.0;
    f0_prev[0] = 1.0;
    p_prev[0] = static_cast<int8_t>(p0);
    int prev_lo = 0;
    int prev_hi = 0;

    double s1_p[N_RUNES];

    for (int t = 1; t < L; ++t) {
        const int ct = cipher[t];
        const int cprev = cipher[t - 1];
        const double dup_mul = (ct == cprev) ? tbl.keep_doublet_prob : 1.0;

        const int u_start = t;
        // Restrict t=1..4 jumps to avoid phantom shifted offsets jumping across noise into alignment.
        const int max_jump = (t == 1) ? 4 : ((t <= 3) ? 5 : 18);
        int u_end = std::min(max_span - 1, prev_hi + max_jump);
        if (t <= 4) {
            u_end = std::min(u_end, t * 2 + 3);
        }
        if (u_start > u_end) return NEG_INF;

        std::fill(s1_p, s1_p + N_RUNES, 0.0);
        double s0 = 0.0;
        double s1_tot = 0.0;
        // For c17_kind == 0 (V-PRODUCT), silent steps drop plaintext runes (~45.3%),
        // so P_bi(p_cur | p_prev) applies ONLY to adjacent u_{t-1} == u - 1.
        // Skipped paths u_{t-1} <= u - 2 emit with unigram probability q[p_cur].
        double s1_skip = 0.0;
        double adj_prev = 0.0;

        const int seed_from = std::max(prev_lo, t - 1);
        for (int u = seed_from; u < u_start; ++u) {
            const double pv1 = (u <= prev_hi) ? f1_prev[u] : 0.0;
            const double pv0 = (u <= prev_hi) ? f0_prev[u] : 0.0;
            double sk1 = 0.0, sk0 = 0.0;
            if (c17_kind == 0) {
                const int kp = kprod_buf[u];
                sk1 = tbl.sil_prod_h1[kp];
                sk0 = tbl.sil_prod_h0[kp];
                const int pd = mod53(cprev - kp);
                if (pd < N_RUNES) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[pd]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                s1_skip = (s1_skip + adj_prev) * sk1;
                adj_prev = pv1;
                s0 = pv0 + s0 * sk0;
            } else {
                if (c17_kind == 1) {
                    const int k0 = kbuf[u], k1 = kbuf[u + 1];
                    sk1 = tbl.sil_prefix_h1[k0][k1];
                    sk0 = tbl.sil_prefix_h0[k0][k1];
                    if (((cprev + k1) % 7) < 4) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                } else {
                    const int k0 = kbuf[u], k1 = kbuf[u + 1];
                    sk1 = tbl.sil_interval_h1[k0][k1];
                    sk0 = tbl.sil_interval_h0[k0][k1];
                    if (mod29(k1 - cprev) < 16) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                }
                if (s1_tot > 0.0) {
                    for (int r = 0; r < N_RUNES; ++r) s1_p[r] *= sk1;
                    s1_tot *= sk1;
                }
                if (pv1 > 0.0 && p_prev[u] >= 0) {
                    s1_p[p_prev[u]] += pv1;
                    s1_tot += pv1;
                }
                s0 = pv0 + s0 * sk0;
            }
        }

        double sum1 = 0.0;
        double sum0 = 0.0;
        int cur_lo = -1;
        int cur_hi = -1;

        for (int u = u_start; u <= u_end; ++u) {
            int p_cur = -1;
            if (c17_kind == 0) {
                const int p = mod53(ct - kprod_buf[u]);
                if (p < N_RUNES) p_cur = p;
            } else if (c17_kind == 1) {
                if (((ct + kbuf[u + 1]) % 7) < 4) p_cur = mod29(ct - kbuf[u]);
            } else {
                if (mod29(kbuf[u + 1] - ct) < 16) p_cur = mod29(ct - kbuf[u]);
            }

            const bool has_h1 = (c17_kind == 0) ? (adj_prev > 0.0 || s1_skip > 0.0) : (s1_tot > 0.0);
            if (p_cur >= 0 && (has_h1 || s0 > 0.0)) {
                double e1 = 0.0;
                if (c17_kind == 0) {
                    if (adj_prev > 0.0 && p_prev[u - 1] >= 0) {
                        e1 += adj_prev * tbl.p_bi_T[p_cur][p_prev[u - 1]];
                    }
                    if (s1_skip > 0.0) {
                        e1 += s1_skip * tbl.q_probs[p_cur];
                    }
                } else if (s1_tot > 0.0) {
                    const double* prow = tbl.p_bi_T[p_cur];
                    for (int r = 0; r < N_RUNES; ++r) e1 += s1_p[r] * prow[r];
                }
                const double v1 = e1 * dup_mul;
                const double v0 = s0 * (tbl.inv_29 * dup_mul);
                f1_curr[u] = v1;
                f0_curr[u] = v0;
                p_curr[u] = static_cast<int8_t>(p_cur);
                sum1 += v1;
                sum0 += v0;
                if (cur_lo < 0) cur_lo = u;
                cur_hi = u;
            } else {
                f1_curr[u] = 0.0;
                f0_curr[u] = 0.0;
                p_curr[u] = -1;
            }

            if (u < u_end) {
                const double pv1 = (u >= prev_lo && u <= prev_hi) ? f1_prev[u] : 0.0;
                const double pv0 = (u >= prev_lo && u <= prev_hi) ? f0_prev[u] : 0.0;
                if (c17_kind == 0) {
                    if (s1_skip > 0.0 || adj_prev > 0.0 || s0 > 0.0) {
                        const int kp = kprod_buf[u];
                        double sk1 = tbl.sil_prod_h1[kp];
                        double sk0 = tbl.sil_prod_h0[kp];
                        const int pd = mod53(cprev - kp);
                        if (pd < N_RUNES) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[pd]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                        s1_skip = (s1_skip + adj_prev) * sk1;
                        s0 = pv0 + s0 * sk0;
                    } else {
                        s0 = pv0;
                    }
                    adj_prev = pv1;
                } else {
                    if (s1_tot > 0.0 || s0 > 0.0) {
                        double sk1 = 0.0, sk0 = 0.0;
                        if (c17_kind == 1) {
                            const int k0 = kbuf[u], k1 = kbuf[u + 1];
                            sk1 = tbl.sil_prefix_h1[k0][k1];
                            sk0 = tbl.sil_prefix_h0[k0][k1];
                            if (((cprev + k1) % 7) < 4) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                        } else {
                            const int k0 = kbuf[u], k1 = kbuf[u + 1];
                            sk1 = tbl.sil_interval_h1[k0][k1];
                            sk0 = tbl.sil_interval_h0[k0][k1];
                            if (mod29(k1 - cprev) < 16) { sk1 += tbl.keep_rekey_prob * tbl.q_probs[mod29(cprev - k0)]; sk0 += tbl.keep_rekey_prob * tbl.inv_29; }
                        }
                        if (s1_tot > 0.0) {
                            for (int r = 0; r < N_RUNES; ++r) s1_p[r] *= sk1;
                            s1_tot *= sk1;
                        }
                        s0 = pv0 + s0 * sk0;
                    } else {
                        s0 = pv0;
                    }
                    if (pv1 > 0.0 && p_prev[u] >= 0) {
                        s1_p[p_prev[u]] += pv1;
                        s1_tot += pv1;
                    }
                }
            }
        }

        if (cur_lo < 0 || sum1 <= 0.0 || sum0 <= 0.0) return NEG_INF;
        llr += std::log(sum1 / sum0);

        const double inv1 = 1.0 / sum1;
        const double inv0 = 1.0 / sum0;
        int new_lo = -1;
        int new_hi = -1;
        for (int u = cur_lo; u <= cur_hi; ++u) {
            const double n1 = f1_curr[u] * inv1;
            const double n0 = f0_curr[u] * inv0;
            if (n1 < 1e-8 && n0 < 1e-8) {
                f1_curr[u] = 0.0;
                f0_curr[u] = 0.0;
                p_curr[u] = -1;
            } else {
                f1_curr[u] = n1;
                f0_curr[u] = n0;
                if (new_lo < 0) new_lo = u;
                new_hi = u;
            }
        }
        if (new_lo < 0) return NEG_INF;
        prev_lo = new_lo;
        prev_hi = new_hi;
        std::swap(f1_prev, f1_curr);
        std::swap(f0_prev, f0_curr);
        std::swap(p_prev, p_curr);

        // Smooth geometric excess-span penalty (relative to E[u_t] ≈ t / p_keep) at t=5,10,20,30:
        // gently favors the tightest genuine start u_0 over early shifted phantom starts.
        if (t == 5 || t == 10 || t == 20 || t == 30) {
            double eu = 0.0;
            for (int u = prev_lo; u <= prev_hi; ++u) eu += static_cast<double>(u) * f1_prev[u];
            const double expected_u = static_cast<double>(t) * 1.81;
            if (eu > expected_u) {
                llr -= 0.22 * (eu - expected_u);
            }
        }
        // Safe bigram LLR early exit on huge pads (measured against planted LP1 windows).
        if (early_exit) {
            if (c17_kind == 0) {
                if (t == 6 && llr < -6.5) return NEG_INF;
                if (t == 12 && llr < -6.5) return NEG_INF;
                if (t == 18 && llr < -5.0) return NEG_INF;
                if (t == 24 && llr < -4.0) return NEG_INF;
                if (t == 31 && llr < -3.0) return NEG_INF;
            } else {
                if (t == 6 && llr < -6.0) return NEG_INF;
                if (t == 12 && llr < -5.5) return NEG_INF;
                if (t == 18 && llr < -5.0) return NEG_INF;
                if (t == 24 && llr < -4.5) return NEG_INF;
                if (t == 31 && llr < -4.5) return NEG_INF;
            }
        }
    }

    return llr;
}

int write_topk_out(
    const TopK& tk,
    int top_k,
    uint64_t* out_offsets,
    double* out_scores,
    int32_t* out_variants
) {
    const int n = std::min(top_k, static_cast<int>(tk.items.size()));
    for (int i = 0; i < n; ++i) {
        out_offsets[i] = tk.items[i].offset;
        out_scores[i] = tk.items[i].score;
        out_variants[i] = tk.items[i].variant;
    }
    return n;
}

}  // namespace

extern "C" {

int cf_scan_pad_compositions(
    const uint8_t* cipher,
    int cipher_len,
    const uint8_t* pad,
    uint64_t pad_len,
    const double* log_ratio,
    const double* bigram_llr,
    int top_k,
    uint32_t variant_mask,
    uint64_t* out_offsets,
    double* out_scores,
    int32_t* out_variants,
    uint64_t* out_trials
) {
    if (!cipher || !pad || !log_ratio || cipher_len <= 0 || pad_len < static_cast<uint64_t>(cipher_len) || top_k <= 0) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    if (variant_mask == 0) variant_mask = (1u << COMP_VARIANTS) - 1u;
    std::vector<int> variants;
    for (int v = 0; v < COMP_VARIANTS; ++v) {
        if (variant_mask & (1u << v)) variants.push_back(v);
    }
    if (variants.empty()) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    uint8_t mod_lut[256];
    uint8_t not_mod_lut[256];
    init_mod_luts(mod_lut, not_mod_lut);

    const int L = cipher_len;
    const int gate_len = std::min(L, 24);
    const int num_v = static_cast<int>(variants.size());

    // Precompute int16 scaled unigram LLR tables for the prefix gate (scale = 256).
    std::vector<int16_t> gate_lut(static_cast<size_t>(num_v) * gate_len * N_RUNES);
    for (int vi = 0; vi < num_v; ++vi) {
        const int v = variants[vi];
        for (int j = 0; j < gate_len; ++j) {
            const int cf = cipher[j] % N_RUNES;
            const int cr = cipher[L - 1 - j] % N_RUNES;
            int16_t* row = &gate_lut[(static_cast<size_t>(vi) * gate_len + j) * N_RUNES];
            for (int k = 0; k < N_RUNES; ++k) {
                const int p = comp_decode_rune(v, cf, cr, k, k);
                const double val = log_ratio[p] * 256.0;
                row[k] = static_cast<int16_t>(std::lrint(std::max(-32000.0, std::min(32000.0, val))));
            }
        }
    }

    // Gate threshold: English 24-rune prefix averages ~+10.8 nats (std ~4.5), so +1.5 nats
    // preserves ~98% of genuine hits while rejecting >97% of random offsets.
    // On small pads (<= 200K), disable gate entirely so top_k is exact.
    const bool use_gate = (pad_len > 200000ULL && L >= 24);
    const int32_t gate_thr = static_cast<int32_t>(std::lrint(1.5 * 256.0));
    const uint64_t n_offsets = pad_len - static_cast<uint64_t>(L) + 1ULL;
    constexpr uint64_t TILE = 65536ULL;

    TopK global_tk(top_k);
    uint64_t total_trials = 0;

    #pragma omp parallel
    {
        TopK local_tk(top_k);
        std::vector<uint8_t> k_norm(TILE + static_cast<size_t>(L));
        std::vector<uint8_t> k_not(TILE + static_cast<size_t>(L));
        std::vector<uint8_t> pbuf(static_cast<size_t>(L));
        bool need_norm = false;
        bool need_not = false;
        for (int v : variants) {
            if (comp_uses_not(v)) need_not = true;
            else need_norm = true;
        }
        uint64_t local_trials = 0;

        #pragma omp for schedule(static)
        for (uint64_t base = 0; base < n_offsets; base += TILE) {
            const uint64_t count = std::min(TILE, n_offsets - base);
            const uint64_t span = count + static_cast<uint64_t>(L) - 1ULL;
            if (need_norm) {
                for (uint64_t i = 0; i < span; ++i) k_norm[i] = mod_lut[pad[base + i]];
            }
            if (need_not) {
                for (uint64_t i = 0; i < span; ++i) k_not[i] = not_mod_lut[pad[base + i]];
            }

            for (int vi = 0; vi < num_v; ++vi) {
                const int v = variants[vi];
                const uint8_t* ks = comp_uses_not(v) ? k_not.data() : k_norm.data();
                const int16_t* g_base = &gate_lut[static_cast<size_t>(vi) * gate_len * N_RUNES];
                const bool is_rev = comp_is_rev(v);

                for (uint64_t t = 0; t < count; ++t) {
                    const uint8_t* kptr = ks + t;
                    if (use_gate) {
                        int32_t gs = 0;
                        for (int j = 0; j < gate_len; ++j) {
                            gs += g_base[static_cast<size_t>(j) * N_RUNES + kptr[j]];
                        }
                        if (gs < gate_thr) {
                            continue;
                        }
                    }
                    // Full L-rune decode and exact unigram + bigram score.
                    for (int j = 0; j < L; ++j) {
                        const int cf = cipher[j] % N_RUNES;
                        const int cr = cipher[L - 1 - j] % N_RUNES;
                        pbuf[j] = static_cast<uint8_t>(comp_decode_rune(v, cf, cr, kptr[j], kptr[j]));
                    }
                    const double sc = score_full_fixed(pbuf.data(), L, log_ratio, bigram_llr, is_rev);
                    local_tk.push(sc, base + t, static_cast<int32_t>(v));
                }
                local_trials += count;
            }
        }

        #pragma omp critical
        {
            global_tk.merge_from(local_tk);
            total_trials += local_trials;
        }
    }

    if (out_trials) *out_trials = total_trials;
    return write_topk_out(global_tk, top_k, out_offsets, out_scores, out_variants);
}

int cf_scan_pad_f_interrupter(
    const uint8_t* cipher,
    int cipher_len,
    const uint8_t* pad,
    uint64_t pad_len,
    const double* log_ratio,
    const double* bigram_llr,
    int top_k,
    uint32_t variant_mask,
    uint64_t* out_offsets,
    double* out_scores,
    int32_t* out_variants,
    uint64_t* out_trials
) {
    // Variant bits:
    //   0: f_sub_fwd          (skip c==0, sub)
    //   1: f_add_fwd          (skip c==0, add)
    //   2: f_beaufort_fwd     (skip c==0, beaufort)
    //   3: f_atbash_beau_fwd  (skip c==0, atbash+beaufort)
    //   4: f_sub_rev          (reverse cipher, skip c==0, sub)
    //   5: f_beaufort_rev     (reverse cipher, skip c==0, beaufort)
    //   6: f_not_sub_fwd      (skip c==0, ~b%29, sub)
    //   7: f_not_beaufort_fwd (skip c==0, ~b%29, beaufort)
    constexpr int F_VARIANTS = 8;
    if (!cipher || !pad || !log_ratio || cipher_len <= 0 || top_k <= 0) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    if (variant_mask == 0) variant_mask = (1u << F_VARIANTS) - 1u;
    std::vector<int> variants;
    for (int v = 0; v < F_VARIANTS; ++v) {
        if (variant_mask & (1u << v)) variants.push_back(v);
    }
    if (variants.empty()) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    const int L = cipher_len;
    if (pad_len < static_cast<uint64_t>(L)) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    uint8_t mod_lut[256];
    uint8_t not_mod_lut[256];
    init_mod_luts(mod_lut, not_mod_lut);

    auto is_rev_fv = [](int v) -> bool { return v == 4 || v == 5; };
    auto is_not_fv = [](int v) -> bool { return v == 6 || v == 7; };
    auto decode_fv = [](int v, int c, int k) -> int {
        switch (v) {
            case 0: return mod29(c - k);
            case 1: return mod29(c + k);
            case 2: return mod29(k - c);
            case 3: return mod29(c - k - 1);
            case 4: return mod29(c - k);
            case 5: return mod29(k - c);
            case 6: return mod29(c - k);
            case 7: return mod29(k - c);
            default: return 0;
        }
    };

    // Prefix counts of cipher == 0 for both forward and reversed cipher.
    std::vector<int> zpref_fwd(static_cast<size_t>(L), 0);
    std::vector<int> zpref_rev(static_cast<size_t>(L), 0);
    int run_f = 0, run_r = 0;
    for (int i = 0; i < L; ++i) {
        if ((cipher[i] % N_RUNES) == 0) run_f++;
        zpref_fwd[i] = run_f;
        if ((cipher[L - 1 - i] % N_RUNES) == 0) run_r++;
        zpref_rev[i] = run_r;
    }

    // Find the longest zero-free run in fwd and rev for fast screening on large pads.
    auto find_best_nz_run = [&](bool rev, int& out_start, int& out_len, int& out_max_d) {
        int cur_s = 0, cur_l = 0;
        out_start = 0;
        out_len = 0;
        for (int i = 0; i < L; ++i) {
            const int c = rev ? (cipher[L - 1 - i] % N_RUNES) : (cipher[i] % N_RUNES);
            if (c != 0) {
                if (cur_l == 0) cur_s = i;
                cur_l++;
                if (cur_l > out_len) {
                    out_len = cur_l;
                    out_start = cur_s;
                }
            } else {
                cur_l = 0;
            }
        }
        out_len = std::min(out_len, 24);
        out_max_d = (out_start > 0) ? (rev ? zpref_rev[out_start - 1] : zpref_fwd[out_start - 1]) : 0;
    };

    int nz_s_fwd = 0, nz_l_fwd = 0, nz_d_fwd = 0;
    int nz_s_rev = 0, nz_l_rev = 0, nz_d_rev = 0;
    find_best_nz_run(false, nz_s_fwd, nz_l_fwd, nz_d_fwd);
    find_best_nz_run(true, nz_s_rev, nz_l_rev, nz_d_rev);

    const bool use_screen = (pad_len > 200000ULL && nz_l_fwd >= 14);
    const int num_v = static_cast<int>(variants.size());

    // Precompute anchor LUTs for the zero-free run.
    std::vector<int16_t> nz_lut(static_cast<size_t>(num_v) * 24 * N_RUNES, 0);
    for (int vi = 0; vi < num_v; ++vi) {
        const int v = variants[vi];
        const bool rev = is_rev_fv(v);
        const int s0 = rev ? nz_s_rev : nz_s_fwd;
        const int alen = rev ? nz_l_rev : nz_l_fwd;
        for (int j = 0; j < alen; ++j) {
            const int c = rev ? (cipher[L - 1 - (s0 + j)] % N_RUNES) : (cipher[s0 + j] % N_RUNES);
            int16_t* row = &nz_lut[(static_cast<size_t>(vi) * 24 + j) * N_RUNES];
            for (int k = 0; k < N_RUNES; ++k) {
                const double val = log_ratio[decode_fv(v, c, k)] * 256.0;
                row[k] = static_cast<int16_t>(std::lrint(std::max(-32000.0, std::min(32000.0, val))));
            }
        }
    }
    const int32_t anchor_thr = static_cast<int32_t>(std::lrint(3.2 * 256.0));
    const uint64_t n_offsets = pad_len - static_cast<uint64_t>(L) + 1ULL;
    constexpr uint64_t TILE = 65536ULL;

    TopK global_tk(top_k);
    uint64_t total_trials = 0;

    #pragma omp parallel
    {
        TopK local_tk(top_k);
        std::vector<uint8_t> k_norm(TILE + static_cast<size_t>(L));
        std::vector<uint8_t> k_not(TILE + static_cast<size_t>(L));
        bool need_norm = false;
        bool need_not = false;
        for (int v : variants) {
            if (is_not_fv(v)) need_not = true;
            else need_norm = true;
        }
        uint64_t local_trials = 0;

        #pragma omp for schedule(static)
        for (uint64_t base = 0; base < n_offsets; base += TILE) {
            const uint64_t count = std::min(TILE, n_offsets - base);
            const uint64_t span = count + static_cast<uint64_t>(L) - 1ULL;
            if (need_norm) {
                for (uint64_t i = 0; i < span; ++i) k_norm[i] = mod_lut[pad[base + i]];
            }
            if (need_not) {
                for (uint64_t i = 0; i < span; ++i) k_not[i] = not_mod_lut[pad[base + i]];
            }

            for (int vi = 0; vi < num_v; ++vi) {
                const int v = variants[vi];
                const bool rev = is_rev_fv(v);
                const uint8_t* ks = is_not_fv(v) ? k_not.data() : k_norm.data();
                const int16_t* alut = &nz_lut[static_cast<size_t>(vi) * 24 * N_RUNES];
                const int s0 = rev ? nz_s_rev : nz_s_fwd;
                const int alen = rev ? nz_l_rev : nz_l_fwd;
                const int max_d = rev ? nz_d_rev : nz_d_fwd;
                const int* zpref = rev ? zpref_rev.data() : zpref_fwd.data();

                for (uint64_t t = 0; t < count; ++t) {
                    const uint8_t* kptr = ks + t;
                    if (use_screen && alen >= 12) {
                        bool pass = false;
                        for (int d = 0; d <= max_d && !pass; ++d) {
                            const int j0 = s0 - d;
                            if (j0 < 0) continue;
                            int32_t s = 0;
                            for (int j = 0; j < alen; ++j) {
                                s += alut[static_cast<size_t>(j) * N_RUNES + kptr[j0 + j]];
                            }
                            if (s >= anchor_thr) pass = true;
                        }
                        if (!pass) continue;
                    }
                    const double sc = finterrupter_viterbi_score(
                        cipher, L, kptr, log_ratio, bigram_llr, v, rev, zpref
                    );
                    local_tk.push(sc, base + t, static_cast<int32_t>(v));
                }
                local_trials += count;
            }
        }

        #pragma omp critical
        {
            global_tk.merge_from(local_tk);
            total_trials += local_trials;
        }
    }

    if (out_trials) *out_trials = total_trials;
    return write_topk_out(global_tk, top_k, out_offsets, out_scores, out_variants);
}

int cf_scan_pad_v_delete(
    const uint8_t* cipher,
    int cipher_len,
    const uint8_t* pad,
    uint64_t pad_len,
    const double* q_probs,
    const double* log_ratio,
    const double* bigram_llr,
    double keep_doublet_prob,
    int max_del,
    int top_k,
    uint32_t mode_mask,
    int fast_screen,
    uint64_t* out_offsets,
    double* out_scores,
    int32_t* out_variants,
    uint64_t* out_trials
) {
    if (!cipher || !pad || !q_probs || !log_ratio || cipher_len <= 0 || top_k <= 0) {
        if (out_trials) *out_trials = 0;
        return 0;
    }
    max_del = std::max(1, std::min(max_del, 32));
    const int L = cipher_len;
    const int need = L + max_del;
    if (pad_len < static_cast<uint64_t>(need)) {
        if (out_trials) *out_trials = 0;
        return 0;
    }
    if (mode_mask == 0) mode_mask = 0x7u; // sub, add, beaufort
    std::vector<int> modes;
    for (int m = 0; m < 3; ++m) {
        if (mode_mask & (1u << m)) modes.push_back(m);
    }
    if (modes.empty()) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    uint8_t mod_lut[256];
    uint8_t not_mod_lut[256];
    init_mod_luts(mod_lut, not_mod_lut);

    const bool use_screen = (fast_screen != 0 && L >= 48 && pad_len > 200000ULL);
    // 3 deletion-free anchor windows covering c[0..15], c[16..31], c[32..47]
    // Allows drift 0 on A0, {0,1} on A1, {0,1,2} on A2.
    constexpr int A_LEN = 16;
    std::vector<int16_t> a_lut[3]; // indexed by mode
    for (int m = 0; m < 3; ++m) {
        a_lut[m].resize(static_cast<size_t>(3 * A_LEN) * N_RUNES);
        for (int j = 0; j < 3 * A_LEN; ++j) {
            const int c = cipher[j] % N_RUNES;
            for (int k = 0; k < N_RUNES; ++k) {
                const double val = log_ratio[decrypt_mode3(c, k, m)] * 256.0;
                a_lut[m][static_cast<size_t>(j) * N_RUNES + k] =
                    static_cast<int16_t>(std::lrint(std::max(-32000.0, std::min(32000.0, val))));
            }
        }
    }
    // Threshold ~ +5.5 nats on a 16-rune deletion-free window (passes ~0.15% random, >98% genuine via 3 anchors).
    const int32_t anchor_thr = static_cast<int32_t>(std::lrint(5.2 * 256.0));
    const uint64_t n_offsets = pad_len - static_cast<uint64_t>(need) + 1ULL;
    constexpr uint64_t TILE = 65536ULL;

    TopK global_tk(top_k);
    uint64_t total_trials = 0;

    #pragma omp parallel
    {
        TopK local_tk(top_k);
        std::vector<uint8_t> ktile(TILE + static_cast<size_t>(need));
        uint64_t local_trials = 0;

        #pragma omp for schedule(static)
        for (uint64_t base = 0; base < n_offsets; base += TILE) {
            const uint64_t count = std::min(TILE, n_offsets - base);
            const uint64_t span = count + static_cast<uint64_t>(need) - 1ULL;
            for (uint64_t i = 0; i < span; ++i) {
                ktile[i] = mod_lut[pad[base + i]];
            }

            for (int m : modes) {
                const int16_t* lut = a_lut[m].data();
                for (uint64_t t = 0; t < count; ++t) {
                    const uint8_t* kp = ktile.data() + t;
                    if (use_screen) {
                        bool pass = false;
                        // Anchor 0: c[0..15] at drift 0
                        int32_t s = 0;
                        for (int j = 0; j < A_LEN; ++j) s += lut[static_cast<size_t>(j) * N_RUNES + kp[j]];
                        if (s >= anchor_thr) {
                            pass = true;
                        } else {
                            // Anchor 1: c[16..31] at drift 0 or 1
                            for (int d = 0; d <= 1 && !pass; ++d) {
                                s = 0;
                                for (int j = 0; j < A_LEN; ++j) {
                                    s += lut[static_cast<size_t>(A_LEN + j) * N_RUNES + kp[A_LEN + j + d]];
                                }
                                if (s >= anchor_thr) pass = true;
                            }
                            // Anchor 2: c[32..47] at drift 0, 1, or 2
                            for (int d = 0; d <= 2 && !pass; ++d) {
                                s = 0;
                                for (int j = 0; j < A_LEN; ++j) {
                                    s += lut[static_cast<size_t>(2 * A_LEN + j) * N_RUNES + kp[2 * A_LEN + j + d]];
                                }
                                if (s >= anchor_thr) pass = true;
                            }
                        }
                        if (!pass) continue;
                    }
                    const double sc = vdelete_viterbi_score(
                        cipher, L, kp, q_probs, log_ratio, bigram_llr,
                        keep_doublet_prob, max_del, m, nullptr
                    );
                    local_tk.push(sc, base + t, static_cast<int32_t>(m));
                }
                local_trials += count;
            }
        }

        #pragma omp critical
        {
            global_tk.merge_from(local_tk);
            total_trials += local_trials;
        }
    }

    if (out_trials) *out_trials = total_trials;
    return write_topk_out(global_tk, top_k, out_offsets, out_scores, out_variants);
}

int cf_scan_pad_c17(
    const uint8_t* cipher,
    int cipher_len,
    const uint8_t* pad,
    uint64_t pad_len,
    const double* q_probs,
    const double* bigram_prob,
    int c17_kind,
    double keep_doublet_prob,
    int max_span_extra,
    int top_k,
    int fast_screen,
    uint64_t* out_offsets,
    double* out_scores,
    int32_t* out_variants,
    uint64_t* out_trials
) {
    if (!cipher || !pad || !q_probs || cipher_len <= 0 || top_k <= 0) {
        if (out_trials) *out_trials = 0;
        return 0;
    }
    if (c17_kind < 0 || c17_kind > 2) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    const int L = cipher_len;
    const int extra = (max_span_extra > 0) ? max_span_extra : (L * 2 + 32);
    const int max_span = L + extra;
    const int pad_guard = (c17_kind == 0) ? 14 : 2;
    const int need = max_span + pad_guard;
    if (pad_len < static_cast<uint64_t>(need)) {
        if (out_trials) *out_trials = 0;
        return 0;
    }

    C17Tables tbl;
    build_c17_tables(tbl, c17_kind, q_probs, bigram_prob, keep_doublet_prob);

    uint8_t mod_lut[256];
    uint8_t not_mod_lut[256];
    init_mod_luts(mod_lut, not_mod_lut);

    // Use progressive bigram early-exit directly on huge pads (> 200K) and loose unigram
    // pre-screen (-6.0 / -2.5 matching the documented threshold). Avoiding the tight +2.5
    // unigram cutoff prevents false-negative drops of genuine hits with noisy unigram prefixes.
    const bool use_fast = (fast_screen != 0 && L >= 24 && pad_len <= 200000ULL);
    const bool use_bi_early = (fast_screen != 0 && L >= 24 && pad_len > 200000ULL);
    const int L_fast = use_fast ? std::min(L, 24) : L;
    const int fast_span = std::min(max_span, L_fast * 3 + 12);
    const double fast_thr = (pad_len > 200000ULL) ? -2.5 : -6.0;

    const uint64_t n_offsets = pad_len - static_cast<uint64_t>(need) + 1ULL;
    constexpr uint64_t TILE = 65536ULL;

    TopK global_tk(top_k);
    uint64_t total_trials = 0;

    #pragma omp parallel
    {
        TopK local_tk(top_k);
        std::vector<uint8_t> ktile(TILE + static_cast<size_t>(need));
        std::vector<uint8_t> kprod_tile((c17_kind == 0) ? (TILE + static_cast<size_t>(max_span)) : 1);
        std::vector<double> f1_prev(static_cast<size_t>(max_span), 0.0);
        std::vector<double> f1_curr(static_cast<size_t>(max_span), 0.0);
        std::vector<double> f0_prev(static_cast<size_t>(max_span), 0.0);
        std::vector<double> f0_curr(static_cast<size_t>(max_span), 0.0);
        std::vector<int8_t> p_prev(static_cast<size_t>(max_span), -1);
        std::vector<int8_t> p_curr(static_cast<size_t>(max_span), -1);
        uint64_t local_trials = 0;

        #pragma omp for schedule(static)
        for (uint64_t base = 0; base < n_offsets; base += TILE) {
            const uint64_t count = std::min(TILE, n_offsets - base);
            const uint64_t span = count + static_cast<uint64_t>(need) - 1ULL;
            for (uint64_t i = 0; i < span; ++i) {
                ktile[i] = mod_lut[pad[base + i]];
            }
            if (c17_kind == 0) {
                const uint64_t kp_span = count + static_cast<uint64_t>(max_span) - 1ULL;
                for (uint64_t i = 0; i < kp_span; ++i) {
                    kprod_tile[i] = static_cast<uint8_t>((29 * ktile[i] + ktile[i + 13]) % 53);
                }
            }

            for (uint64_t t = 0; t < count; ++t) {
                const uint8_t* kp = ktile.data() + t;
                const uint8_t* kpp = (c17_kind == 0) ? (kprod_tile.data() + t) : nullptr;
                // Quick t=0 hard filter check before entering Forward DP.
                const int c0 = cipher[0];
                if (c17_kind == 0) {
                    if (mod53(c0 - kpp[0]) >= N_RUNES) continue;
                } else if (c17_kind == 1) {
                    if (((c0 + kp[1]) % 7) >= 4) continue;
                } else {
                    if (mod29(kp[1] - c0) >= 16) continue;
                }

                if (use_fast) {
                    const double sc_fast = c17_forward_unigram_fast(
                        cipher, L_fast, kp, tbl, c17_kind, fast_span,
                        f1_prev.data(), f1_curr.data(), f0_prev.data(), f0_curr.data(),
                        kpp
                    );
                    if (sc_fast < fast_thr) continue;
                }

                const double sc = c17_forward_llr_anchored(
                    cipher, L, kp, tbl, c17_kind, max_span,
                    f1_prev.data(), f1_curr.data(), f0_prev.data(), f0_curr.data(),
                    p_prev.data(), p_curr.data(), kpp, use_bi_early
                );
                if (std::isfinite(sc) && sc > NEG_INF * 0.5) {
                    local_tk.push(sc, base + t, static_cast<int32_t>(c17_kind));
                }
            }
            local_trials += count;
        }

        #pragma omp critical
        {
            global_tk.merge_from(local_tk);
            total_trials += local_trials;
        }
    }

    if (out_trials) *out_trials = total_trials;
    return write_topk_out(global_tk, top_k, out_offsets, out_scores, out_variants);
}

}  // extern "C"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

namespace {

constexpr int N_RUNES = 29;
constexpr int SPACE_TOKEN = 29;

inline int decrypt_step(int c, int k, int mode, int mod) {
    int p;
    if (mode == 0) {
        // sub: c = (p + k) % mod => p = (c - k) % mod
        p = c - k;
    } else if (mode == 1) {
        // beaufort: c = (k - p) % mod => p = (k - c) % mod
        p = k - c;
    } else {
        // add: c = (p - k) % mod => p = (c + k) % mod
        p = c + k;
    }
    p %= mod;
    if (p < 0) p += mod;
    return p;
}

inline int encrypt_step(int p, int k, int mode, int mod) {
    int c;
    if (mode == 0) {
        c = p + k;
    } else if (mode == 1) {
        c = k - p;
    } else {
        c = p - k;
    }
    c %= mod;
    if (c < 0) c += mod;
    return c;
}

inline double eval_lm(
    uint8_t h0, uint8_t h1, uint8_t h2, uint8_t hlen, uint8_t sym,
    int V,
    const float* logp1,
    const float* logp2,
    const float* logp3,
    const float* logp4
) {
    if (hlen == 0) return static_cast<double>(logp1[sym]);
    if (hlen == 1) return static_cast<double>(logp2[static_cast<size_t>(h2) * V + sym]);
    if (hlen == 2) return static_cast<double>(logp3[(static_cast<size_t>(h1) * V + h2) * V + sym]);
    return static_cast<double>(
        logp4[((static_cast<size_t>(h0) * V + h1) * V + h2) * V + sym]
    );
}

inline void push_hist(uint8_t& h0, uint8_t& h1, uint8_t& h2, uint8_t& hlen, uint8_t sym) {
    if (hlen == 0) {
        h2 = sym;
        hlen = 1;
    } else if (hlen == 1) {
        h1 = h2;
        h2 = sym;
        hlen = 2;
    } else {
        h0 = h1;
        h1 = h2;
        h2 = sym;
        hlen = 3;
    }
}

struct BeamNode {
    int parent;
    int j_pos;
    int next_j;
    int plain_sym;
    int extra_cnt;
    uint8_t h0;
    uint8_t h1;
    uint8_t h2;
    uint8_t hlen;
    double score;

    uint64_t state_key() const {
        return (static_cast<uint64_t>(static_cast<uint32_t>(next_j)) << 32) |
               (static_cast<uint64_t>(hlen) << 24) |
               (static_cast<uint64_t>(h0) << 16) |
               (static_cast<uint64_t>(h1) << 8) |
               static_cast<uint64_t>(h2);
    }
};

inline void prune_beam(std::vector<BeamNode>& cands, int beam_width, std::vector<BeamNode>& out) {
    out.clear();
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const BeamNode& a, const BeamNode& b) {
        const uint64_t ka = a.state_key();
        const uint64_t kb = b.state_key();
        if (ka != kb) return ka < kb;
        return a.score > b.score;
    });
    size_t write_idx = 0;
    uint64_t prev_k = cands[0].state_key();
    cands[write_idx++] = cands[0];
    for (size_t i = 1; i < cands.size(); ++i) {
        const uint64_t k = cands[i].state_key();
        if (k != prev_k) {
            cands[write_idx++] = cands[i];
            prev_k = k;
        }
    }
    cands.resize(write_idx);
    const size_t keep = std::min(cands.size(), static_cast<size_t>(beam_width));
    if (cands.size() > keep) {
        std::nth_element(
            cands.begin(),
            cands.begin() + static_cast<ptrdiff_t>(keep),
            cands.end(),
            [](const BeamNode& a, const BeamNode& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.state_key() < b.state_key();
            }
        );
        cands.resize(keep);
    }
    std::sort(cands.begin(), cands.end(), [](const BeamNode& a, const BeamNode& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.state_key() < b.state_key();
    });
    out.swap(cands);
}

int decode_v_delete_core(
    const int* cipher,
    int c_len,
    const int* key,
    int k_len,
    int mode,
    double delete_prob,
    int beam_width,
    int max_del,
    const float* logp1,
    const float* logp2,
    const float* logp3,
    const float* logp4,
    int* out_plain,
    int* out_key_pos,
    int* out_del_count,
    double* out_score,
    bool need_path
) {
    if (c_len <= 0 || k_len <= 0 || beam_width <= 0) return -1;
    const int V = N_RUNES;
    const double log_del_event = std::log(std::max(1e-9, 1.0 - delete_prob));
    const double log_keep_dbl = std::log(std::max(1e-9, delete_prob));

    std::vector<BeamNode> arena;
    if (need_path) {
        arena.reserve(static_cast<size_t>(c_len) * static_cast<size_t>(std::min(beam_width, 64)));
    }
    std::vector<BeamNode> cur_beam;
    std::vector<BeamNode> next_cands;
    std::vector<BeamNode> next_beam;
    cur_beam.reserve(beam_width);
    next_cands.reserve(static_cast<size_t>(beam_width) * static_cast<size_t>(max_del + 1));

    // t = 0: cipher[0] is never deleted because cipher is initially empty.
    {
        const int p0 = decrypt_step(cipher[0], key[0], mode, N_RUNES);
        const double sc0 = eval_lm(255, 255, 255, 0, static_cast<uint8_t>(p0), V, logp1, logp2, logp3, logp4);
        BeamNode n0{-1, 0, 1, p0, 0, 255, 255, static_cast<uint8_t>(p0), 1, sc0};
        if (need_path) {
            arena.push_back(n0);
            n0.parent = 0;  // temporary index for next step
        }
        cur_beam.push_back(n0);
    }

    for (int t = 1; t < c_len; ++t) {
        next_cands.clear();
        const int c_cur = cipher[t];
        const int c_prev = cipher[t - 1];
        const bool is_dbl = (c_cur == c_prev);

        for (size_t b = 0; b < cur_beam.size(); ++b) {
            const BeamNode& st = cur_beam[b];
            const int parent_idx = st.parent;

            uint8_t h0 = st.h0, h1 = st.h1, h2 = st.h2, hlen = st.hlen;
            double sc = st.score;

            for (int d = 0; d <= max_del; ++d) {
                if (d > 0) {
                    const int u = st.next_j + d - 1;
                    const int p_del = decrypt_step(c_prev, key[u % k_len], mode, N_RUNES);
                    sc += eval_lm(h0, h1, h2, hlen, static_cast<uint8_t>(p_del), V, logp1, logp2, logp3, logp4);
                    sc += log_del_event;
                    push_hist(h0, h1, h2, hlen, static_cast<uint8_t>(p_del));
                }

                const int j_cur = st.next_j + d;
                const int p_cur = decrypt_step(c_cur, key[j_cur % k_len], mode, N_RUNES);
                uint8_t nh0 = h0, nh1 = h1, nh2 = h2, nhlen = hlen;
                double nsc = sc + eval_lm(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur), V, logp1, logp2, logp3, logp4);
                if (is_dbl) nsc += log_keep_dbl;
                push_hist(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur));

                next_cands.push_back(BeamNode{
                    parent_idx,
                    j_cur,
                    j_cur + 1,
                    p_cur,
                    st.extra_cnt + d,
                    nh0, nh1, nh2, nhlen,
                    nsc
                });
            }
        }

        prune_beam(next_cands, beam_width, next_beam);
        if (next_beam.empty()) return -2;

        if (need_path) {
            for (size_t b = 0; b < next_beam.size(); ++b) {
                const int arena_idx = static_cast<int>(arena.size());
                arena.push_back(next_beam[b]);
                next_beam[b].parent = arena_idx;
            }
        }
        cur_beam.swap(next_beam);
    }

    const BeamNode& best = cur_beam[0];
    *out_score = (best.score / static_cast<double>(c_len)) + std::log(29.0);
    if (out_del_count) *out_del_count = best.extra_cnt;

    if (need_path && out_plain && out_key_pos) {
        int idx = best.parent;
        for (int t = c_len - 1; t >= 0; --t) {
            const BeamNode& node = arena[static_cast<size_t>(idx)];
            out_plain[t] = node.plain_sym;
            out_key_pos[t] = node.j_pos;
            idx = node.parent;
        }
    }
    return 0;
}

int decode_v_silent_core(
    const int* cipher,
    int c_len,
    const int* key36,
    int k_len,
    int mode,
    int mod,
    double keep_prob,
    int beam_width,
    int max_silent,
    const float* logp1,
    const float* logp2,
    const float* logp3,
    const float* logp4,
    int* out_plain,
    int* out_key_pos,
    int* out_silent_count,
    double* out_score,
    bool need_path
) {
    if (c_len <= 0 || k_len <= 0 || beam_width <= 0 || mod < N_RUNES) return -1;
    const int V = SPACE_TOKEN + 1;  // 30
    const double log_keep_dbl = std::log(std::max(1e-9, keep_prob));
    const double log_rekey_dbl = std::log(std::max(1e-9, 1.0 - keep_prob));

    std::vector<BeamNode> arena;
    if (need_path) {
        arena.reserve(static_cast<size_t>(c_len) * static_cast<size_t>(std::min(beam_width, 64)));
    }
    std::vector<BeamNode> cur_beam;
    std::vector<BeamNode> next_cands;
    std::vector<BeamNode> next_beam;

    // Seed dummy state before t = 0
    cur_beam.push_back(BeamNode{-1, -1, 0, 0, 0, 255, 255, 255, 0, 0.0});

    for (int t = 0; t < c_len; ++t) {
        next_cands.clear();
        const int c_cur = cipher[t];
        const int c_prev = (t > 0) ? cipher[t - 1] : -1;
        const bool is_dbl = (t > 0 && c_cur == c_prev);

        for (size_t b = 0; b < cur_beam.size(); ++b) {
            const BeamNode& st = cur_beam[b];
            const int parent_idx = st.parent;

            uint8_t h0 = st.h0, h1 = st.h1, h2 = st.h2, hlen = st.hlen;
            double sc = st.score;
            bool silent_ok = true;

            for (int s = 0; s <= max_silent; ++s) {
                if (s > 0) {
                    const int u = st.next_j + s - 1;
                    const int ku = key36[u % k_len];
                    double prob_sil = 0.0;
                    double best_lp = -1e18;
                    int best_p = -1;
                    for (int c_sil = N_RUNES; c_sil < mod; ++c_sil) {
                        const int p_sil = decrypt_step(c_sil, ku, mode, mod);
                        if (p_sil >= 0 && p_sil <= SPACE_TOKEN) {
                            const double lp = eval_lm(h0, h1, h2, hlen, static_cast<uint8_t>(p_sil), V, logp1, logp2, logp3, logp4);
                            prob_sil += std::exp(lp);
                            if (lp > best_lp) {
                                best_lp = lp;
                                best_p = p_sil;
                            }
                        }
                    }
                    if (prob_sil <= 1e-18 || best_p < 0) {
                        silent_ok = false;
                        break;
                    }
                    sc += std::log(prob_sil);
                    push_hist(h0, h1, h2, hlen, static_cast<uint8_t>(best_p));
                }

                const int j_base = st.next_j + s;
                // Option 1: Direct emit at j_base
                {
                    const int p_cur = decrypt_step(c_cur, key36[j_base % k_len], mode, mod);
                    if (p_cur >= 0 && p_cur <= SPACE_TOKEN) {
                        uint8_t nh0 = h0, nh1 = h1, nh2 = h2, nhlen = hlen;
                        double nsc = sc + eval_lm(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur), V, logp1, logp2, logp3, logp4);
                        if (is_dbl) nsc += log_keep_dbl;
                        push_hist(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur));
                        next_cands.push_back(BeamNode{
                            parent_idx,
                            j_base,
                            j_base + 1,
                            p_cur,
                            st.extra_cnt + s,
                            nh0, nh1, nh2, nhlen,
                            nsc
                        });
                    }
                }

                // Option 2: Re-key emit at j_base + 1 (if c1 == c_prev)
                if (t > 0) {
                    const int j_rk = j_base + 1;
                    const int p_cur = decrypt_step(c_cur, key36[j_rk % k_len], mode, mod);
                    if (p_cur >= 0 && p_cur <= SPACE_TOKEN) {
                        const int c1 = encrypt_step(p_cur, key36[j_base % k_len], mode, mod);
                        if (c1 == c_prev) {
                            uint8_t nh0 = h0, nh1 = h1, nh2 = h2, nhlen = hlen;
                            double nsc = sc + eval_lm(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur), V, logp1, logp2, logp3, logp4) + log_rekey_dbl;
                            push_hist(nh0, nh1, nh2, nhlen, static_cast<uint8_t>(p_cur));
                            next_cands.push_back(BeamNode{
                                parent_idx,
                                j_rk,
                                j_rk + 1,
                                p_cur,
                                st.extra_cnt + s,
                                nh0, nh1, nh2, nhlen,
                                nsc
                            });
                        }
                    }
                }
            }
            (void)silent_ok;
        }

        prune_beam(next_cands, beam_width, next_beam);
        if (next_beam.empty()) {
            // Impossible key under mod>29 (all decodes fell >= 30); return strongly negative score
            *out_score = -10.0;
            if (out_silent_count) *out_silent_count = 0;
            return -2;
        }

        if (need_path) {
            for (size_t b = 0; b < next_beam.size(); ++b) {
                const int arena_idx = static_cast<int>(arena.size());
                arena.push_back(next_beam[b]);
                next_beam[b].parent = arena_idx;
            }
        }
        cur_beam.swap(next_beam);
    }

    const BeamNode& best = cur_beam[0];
    *out_score = (best.score / static_cast<double>(c_len)) + std::log(29.0);
    if (out_silent_count) *out_silent_count = best.extra_cnt;

    if (need_path && out_plain && out_key_pos) {
        int idx = best.parent;
        for (int t = c_len - 1; t >= 0; --t) {
            const BeamNode& node = arena[static_cast<size_t>(idx)];
            out_plain[t] = node.plain_sym;
            out_key_pos[t] = node.j_pos;
            idx = node.parent;
        }
    }
    return 0;
}

int decode_v_twolayer_core(
    const int* cipher,
    int c_len,
    const int* key,
    int k_len,
    int mode,
    double jump_prob,
    double jump_penalty,
    int beam_width,
    const float* logp1,
    const float* logp2,
    const float* logp3,
    const float* logp4,
    int* out_plain,
    int* out_key_pos,
    int* out_jump_count,
    double* out_score,
    bool need_path
) {
    if (c_len <= 0 || k_len <= 0 || beam_width <= 0) return -1;
    const int V = N_RUNES;
    const double log_keep_dbl = std::log(std::max(1e-9, jump_prob));

    std::vector<BeamNode> arena;
    if (need_path) {
        arena.reserve(static_cast<size_t>(c_len) * static_cast<size_t>(std::min(beam_width, 64)));
    }
    std::vector<BeamNode> cur_beam;
    std::vector<BeamNode> next_cands;
    std::vector<BeamNode> next_beam;
    cur_beam.reserve(beam_width);
    next_cands.reserve(static_cast<size_t>(beam_width) * 3);

    {
        const int p0 = decrypt_step(cipher[0], key[0], mode, N_RUNES);
        const double sc0 = eval_lm(255, 255, 255, 0, static_cast<uint8_t>(p0), V, logp1, logp2, logp3, logp4);
        BeamNode n0{-1, 0, 1, p0, 0, 255, 255, static_cast<uint8_t>(p0), 1, sc0};
        if (need_path) {
            arena.push_back(n0);
            n0.parent = 0;
        }
        cur_beam.push_back(n0);
    }

    for (int t = 1; t < c_len; ++t) {
        next_cands.clear();
        const int c_cur = cipher[t];
        const int c_prev = cipher[t - 1];
        const bool is_dbl = (c_cur == c_prev);

        for (size_t b = 0; b < cur_beam.size(); ++b) {
            const BeamNode& st = cur_beam[b];
            const int parent_idx = st.parent;

            // Step = 0 (no jump)
            {
                const int j_cur = st.next_j;
                const int p_cur = decrypt_step(c_cur, key[j_cur % k_len], mode, N_RUNES);
                uint8_t h0 = st.h0, h1 = st.h1, h2 = st.h2, hlen = st.hlen;
                double nsc = st.score + eval_lm(h0, h1, h2, hlen, static_cast<uint8_t>(p_cur), V, logp1, logp2, logp3, logp4);
                if (is_dbl) nsc += log_keep_dbl;
                push_hist(h0, h1, h2, hlen, static_cast<uint8_t>(p_cur));
                next_cands.push_back(BeamNode{
                    parent_idx,
                    j_cur,
                    j_cur + 1,
                    p_cur,
                    st.extra_cnt,
                    h0, h1, h2, hlen,
                    nsc
                });
            }

            // Step = 1 or 2 (jump when initial cipher == c_prev: initial trial used st.next_j, then +step)
            for (int step = 1; step <= 2; ++step) {
                const int j_cur = st.next_j + 1 + step;
                const int p_cur = decrypt_step(c_cur, key[j_cur % k_len], mode, N_RUNES);
                const int c1 = encrypt_step(p_cur, key[st.next_j % k_len], mode, N_RUNES);
                if (c1 == c_prev) {
                    uint8_t h0 = st.h0, h1 = st.h1, h2 = st.h2, hlen = st.hlen;
                    double nsc = st.score + eval_lm(h0, h1, h2, hlen, static_cast<uint8_t>(p_cur), V, logp1, logp2, logp3, logp4) - jump_penalty;
                    push_hist(h0, h1, h2, hlen, static_cast<uint8_t>(p_cur));
                    next_cands.push_back(BeamNode{
                        parent_idx,
                        j_cur,
                        j_cur + 1,
                        p_cur,
                        st.extra_cnt + 1,
                        h0, h1, h2, hlen,
                        nsc
                    });
                }
            }
        }

        prune_beam(next_cands, beam_width, next_beam);
        if (next_beam.empty()) return -2;

        if (need_path) {
            for (size_t b = 0; b < next_beam.size(); ++b) {
                const int arena_idx = static_cast<int>(arena.size());
                arena.push_back(next_beam[b]);
                next_beam[b].parent = arena_idx;
            }
        }
        cur_beam.swap(next_beam);
    }

    const BeamNode& best = cur_beam[0];
    *out_score = (best.score / static_cast<double>(c_len)) + std::log(29.0);
    if (out_jump_count) *out_jump_count = best.extra_cnt;

    if (need_path && out_plain && out_key_pos) {
        int idx = best.parent;
        for (int t = c_len - 1; t >= 0; --t) {
            const BeamNode& node = arena[static_cast<size_t>(idx)];
            out_plain[t] = node.plain_sym;
            out_key_pos[t] = node.j_pos;
            idx = node.parent;
        }
    }
    return 0;
}

}  // namespace

extern "C" {

int lcs_length_c(const int* a, int len_a, const int* b, int len_b) {
    if (!a || !b || len_a <= 0 || len_b <= 0) return 0;
    if (len_a < len_b) {
        std::swap(a, b);
        std::swap(len_a, len_b);
    }
    std::vector<int> dp(static_cast<size_t>(len_b + 1), 0);
    for (int i = 0; i < len_a; ++i) {
        const int ai = a[i];
        int prev = 0;
        for (int j = 0; j < len_b; ++j) {
            const int cur = dp[static_cast<size_t>(j + 1)];
            if (ai == b[j]) {
                dp[static_cast<size_t>(j + 1)] = prev + 1;
            } else if (dp[static_cast<size_t>(j)] > cur) {
                dp[static_cast<size_t>(j + 1)] = dp[static_cast<size_t>(j)];
            }
            prev = cur;
        }
    }
    return dp[static_cast<size_t>(len_b)];
}

int decode_v_delete_c(
    const int* cipher, int c_len,
    const int* key, int k_len,
    int mode, double delete_prob, int beam_width, int max_del,
    const float* logp1, const float* logp2, const float* logp3, const float* logp4,
    int* out_plain, int* out_key_pos, int* out_del_count, double* out_score
) {
    return decode_v_delete_core(
        cipher, c_len, key, k_len, mode, delete_prob, beam_width, max_del,
        logp1, logp2, logp3, logp4,
        out_plain, out_key_pos, out_del_count, out_score, true
    );
}

int decode_v_silent_c(
    const int* cipher, int c_len,
    const int* key36, int k_len,
    int mode, int mod, double keep_prob, int beam_width, int max_silent,
    const float* logp1, const float* logp2, const float* logp3, const float* logp4,
    int* out_plain, int* out_key_pos, int* out_silent_count, double* out_score
) {
    return decode_v_silent_core(
        cipher, c_len, key36, k_len, mode, mod, keep_prob, beam_width, max_silent,
        logp1, logp2, logp3, logp4,
        out_plain, out_key_pos, out_silent_count, out_score, true
    );
}

int decode_v_twolayer_c(
    const int* cipher, int c_len,
    const int* key, int k_len,
    int mode, double jump_prob, double jump_penalty, int beam_width,
    const float* logp1, const float* logp2, const float* logp3, const float* logp4,
    int* out_plain, int* out_key_pos, int* out_jump_count, double* out_score
) {
    return decode_v_twolayer_core(
        cipher, c_len, key, k_len, mode, jump_prob, jump_penalty, beam_width,
        logp1, logp2, logp3, logp4,
        out_plain, out_key_pos, out_jump_count, out_score, true
    );
}

int sweep_alt_filters_c(
    int model_type,  // 0=V-DELETE, 1=V-SILENT, 2=V-TWOLAYER
    int n_ciphers,
    const int* ciphers_flat,
    const int* cipher_offsets,
    const int* cipher_lens,
    int n_keys,
    const int* keys_flat,
    const int* key_offsets,
    const int* key_lens,
    const int* modes,
    int n_modes,
    int mod,
    double param1,   // delete_prob / keep_prob / jump_prob
    double param2,   // max_del / max_silent / jump_penalty
    int beam_width,
    const float* logp1,
    const float* logp2,
    const float* logp3,
    const float* logp4,
    double* out_scores
) {
    const int total = n_ciphers * n_keys * n_modes;
    if (total <= 0) return 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int idx = 0; idx < total; ++idx) {
        const int m_idx = idx % n_modes;
        const int tmp = idx / n_modes;
        const int k_idx = tmp % n_keys;
        const int c_idx = tmp / n_keys;

        const int* c_ptr = ciphers_flat + cipher_offsets[c_idx];
        const int c_len = cipher_lens[c_idx];
        const int* k_ptr = keys_flat + key_offsets[k_idx];
        const int k_len = key_lens[k_idx];
        const int mode = modes[m_idx];

        double sc = -10.0;
        if (model_type == 0) {
            decode_v_delete_core(
                c_ptr, c_len, k_ptr, k_len, mode, param1, beam_width, static_cast<int>(param2),
                logp1, logp2, logp3, logp4,
                nullptr, nullptr, nullptr, &sc, false
            );
        } else if (model_type == 1) {
            decode_v_silent_core(
                c_ptr, c_len, k_ptr, k_len, mode, mod, param1, beam_width, static_cast<int>(param2),
                logp1, logp2, logp3, logp4,
                nullptr, nullptr, nullptr, &sc, false
            );
        } else {
            decode_v_twolayer_core(
                c_ptr, c_len, k_ptr, k_len, mode, param1, param2, beam_width,
                logp1, logp2, logp3, logp4,
                nullptr, nullptr, nullptr, &sc, false
            );
        }
        out_scores[idx] = sc;
    }
    return total;
}

}  // extern "C"

// stage_bd_engine.cpp — C++/OpenMP engines for T5 (C23 Pair-LM Beam Decoder & C26 Depth Finder)
// Compiled to libstage_bd.so with -O3 -std=c++17 -fopenmp -shared -fPIC

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int N_RUNES = 29;
constexpr int SPACE_TOKEN = 29;
constexpr int SP_VOCAB = 30;
constexpr int N_4GRAM_UNSP = 29 * 29 * 29 * 29; // 707,281

inline int decrypt_key_rune(int c, int p, int sign) {
    if (sign == 0) {
        int d = c - p;
        return d < 0 ? d + N_RUNES : d;
    }
    if (sign == 1) {
        int d = p - c;
        return d < 0 ? d + N_RUNES : d;
    }
    int d = c + p;
    return d >= N_RUNES ? d - N_RUNES : d;
}

struct LMContext {
    uint8_t c0 = 0;
    uint8_t c1 = 0;
    uint8_t c2 = 0;
    uint8_t c3 = 0;
    uint8_t len = 0;

    inline void push(uint8_t sym) {
        c0 = c1;
        c1 = c2;
        c2 = c3;
        c3 = sym;
        if (len < 4) {
            ++len;
        }
    }

    inline uint32_t pack4() const {
        // Pack last 3 tokens + len (up to 3) for 4-gram deduplication (17 bits)
        uint8_t l3 = len < 3 ? len : 3;
        return (static_cast<uint32_t>(l3) << 15) |
               (static_cast<uint32_t>(c1 & 31) << 10) |
               (static_cast<uint32_t>(c2 & 31) << 5) |
               static_cast<uint32_t>(c3 & 31);
    }

    inline uint32_t pack5() const {
        // Pack last 4 tokens + len (23 bits)
        return (static_cast<uint32_t>(len) << 20) |
               (static_cast<uint32_t>(c0 & 31) << 15) |
               (static_cast<uint32_t>(c1 & 31) << 10) |
               (static_cast<uint32_t>(c2 & 31) << 5) |
               static_cast<uint32_t>(c3 & 31);
    }
};

struct FlatLM4 {
    int vocab = 29;
    const float* lp1 = nullptr;
    const float* lp2 = nullptr;
    const float* lp3 = nullptr;
    const float* lp4 = nullptr;

    inline float score(const LMContext& ctx, int sym) const {
        const int V = vocab;
        switch (ctx.len) {
            case 0:
                return lp1[sym];
            case 1:
                return lp2[static_cast<size_t>(ctx.c3) * V + sym];
            case 2:
                return lp3[(static_cast<size_t>(ctx.c2) * V + ctx.c3) * V + sym];
            default:
                return lp4[((static_cast<size_t>(ctx.c1) * V + ctx.c2) * V + ctx.c3) * V + sym];
        }
    }
};

struct FlatLM5 {
    FlatLM4 lm4;
    const int32_t* p4_to_row = nullptr; // length N_4GRAM_UNSP, -1 if absent
    const float* row_lp5 = nullptr;     // [n_rows * 29]

    inline float score(const LMContext& ctx, int sym) const {
        if (ctx.len >= 4 && p4_to_row && row_lp5) {
            int idx4 = ((static_cast<int>(ctx.c0) * N_RUNES + ctx.c1) * N_RUNES + ctx.c2) * N_RUNES + ctx.c3;
            int row = p4_to_row[idx4];
            if (row >= 0) {
                return row_lp5[static_cast<size_t>(row) * N_RUNES + sym];
            }
        }
        return lm4.score(ctx, sym);
    }
};

struct BeamState {
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t node_idx = -1;
};

struct CandState {
    uint64_t key = 0;
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t parent_node = -1;
    uint8_t p_rune = 0;
    uint8_t k_rune = 0;
    int8_t skip_rune = -1;
};

struct BackNode {
    int32_t parent = -1;
    uint8_t p_rune = 0;
    uint8_t k_rune = 0;
    int8_t skip_rune = -1;
};

inline uint64_t make_beam_key(const LMContext& cp, const LMContext& ck, int32_t trie_node, bool plain_order4 = false) {
    uint32_t pk = plain_order4 ? cp.pack4() : cp.pack5();
    uint64_t h = (static_cast<uint64_t>(pk) << 24) ^ static_cast<uint64_t>(ck.pack5());
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(trie_node)) * 0x9e3779b97f4a7c15ULL;
    return h;
}

void prune_candidates(std::vector<CandState>& cands, int beam_width, std::vector<BeamState>& next_beam,
                      std::vector<BackNode>& arena) {
    next_beam.clear();
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const CandState& a, const CandState& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.total_score > b.total_score;
    });
    size_t unique_cnt = 0;
    for (size_t idx = 0; idx < cands.size(); ++idx) {
        if (idx == 0 || cands[idx].key != cands[idx - 1].key) {
            cands[unique_cnt++] = cands[idx];
        }
    }
    cands.resize(unique_cnt);

    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), cands.size());
    if (cands.size() > keep) {
        std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                         [](const CandState& a, const CandState& b) {
                             return a.total_score > b.total_score;
                         });
        cands.resize(keep);
    }
    std::sort(cands.begin(), cands.end(), [](const CandState& a, const CandState& b) {
        return a.total_score > b.total_score;
    });

    next_beam.reserve(cands.size());
    for (const auto& c : cands) {
        int32_t nidx = static_cast<int32_t>(arena.size());
        arena.push_back(BackNode{c.parent_node, c.p_rune, c.k_rune, c.skip_rune});
        next_beam.push_back(BeamState{c.total_score, c.plain_score, c.key_score, c.ctx_p, c.ctx_k, c.trie_node, nidx});
    }
}

struct SubCand {
    uint64_t key = 0;
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t node_idx = -1;
    uint8_t did_delete = 0;
};

struct DelBeamState {
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t node_idx = -1;
    uint8_t did_delete = 0;
};

void prune_sub_candidates(std::vector<SubCand>& cands, int beam_width, std::vector<DelBeamState>& out) {
    out.clear();
    if (cands.empty()) return;
    std::sort(cands.begin(), cands.end(), [](const SubCand& a, const SubCand& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.total_score > b.total_score;
    });
    size_t u = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i == 0 || cands[i].key != cands[i - 1].key) {
            cands[u++] = cands[i];
        }
    }
    cands.resize(u);
    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), cands.size());
    if (cands.size() > keep) {
        std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                         [](const SubCand& a, const SubCand& b) {
                             return a.total_score > b.total_score;
                         });
        cands.resize(keep);
    }
    out.reserve(cands.size());
    for (const auto& c : cands) {
        out.push_back(DelBeamState{c.total_score, c.plain_score, c.key_score, c.ctx_p, c.ctx_k, c.trie_node, c.node_idx, c.did_delete});
    }
}

}  // namespace

extern "C" {

int c23_beam_decode(
    const int* cipher,
    int L,
    const int* word_ends,
    int mode,       // 0=none, 1=keyskip, 2=v_delete
    int sign,       // 0=sub, 1=add, 2=beaufort
    int beam_width,
    double keep_prob,
    const float* sp_lp1,
    const float* sp_lp2,
    const float* sp_lp3,
    const float* sp_lp4,
    const float* un_lp1,
    const float* un_lp2,
    const float* un_lp3,
    const float* un_lp4,
    const int32_t* un_p4_to_row,
    const float* un_row_lp5,
    const int32_t* trie_next,   // [n_trie * 29] or nullptr
    const int8_t* trie_is_word, // [n_trie] or nullptr
    const float* trie_bonus,    // [n_trie] or nullptr
    int* out_plain,
    int* out_key,
    int* out_skips,
    double* out_scores
) {
    if (!cipher || L <= 0 || !un_lp1 || !un_lp2 || !un_lp3 || !un_lp4 || !out_plain || !out_key || !out_skips || !out_scores) {
        return -1;
    }
    if (beam_width < 1) beam_width = 1;
    const bool use_spaces = (word_ends != nullptr && sp_lp1 != nullptr && sp_lp2 != nullptr && sp_lp3 != nullptr && sp_lp4 != nullptr);
    const bool use_trie = (use_spaces && trie_next != nullptr && trie_is_word != nullptr && trie_bonus != nullptr);

    FlatLM4 lm_sp{SP_VOCAB, sp_lp1, sp_lp2, sp_lp3, sp_lp4};
    FlatLM5 lm_un{{N_RUNES, un_lp1, un_lp2, un_lp3, un_lp4}, un_p4_to_row, un_row_lp5};

    const double log_leak = std::log(std::max(1e-6, std::min(0.999999, keep_prob)));
    const double log_skip = std::log(std::max(1e-6, std::min(0.999999, 1.0 - keep_prob)));

    std::vector<BackNode> arena;
    arena.reserve(static_cast<size_t>(L) * static_cast<size_t>(beam_width));

    std::vector<BeamState> beam(1);
    std::vector<BeamState> next_beam;
    std::vector<CandState> cands;
    cands.reserve(static_cast<size_t>(beam_width) * 60);

    std::vector<SubCand> del_cands;
    std::vector<DelBeamState> del_beam;
    if (mode == 2) {
        del_cands.reserve(static_cast<size_t>(beam_width) * 30);
        del_beam.reserve(static_cast<size_t>(beam_width));
    }

    auto score_plain_step = [&](const LMContext& ctx_p, int32_t tnode, int p, bool is_wend,
                                LMContext& out_ctx, int32_t& out_tnode) -> double {
        out_ctx = ctx_p;
        double dp = use_spaces ? lm_sp.score(out_ctx, p) : lm_un.score(out_ctx, p);
        out_ctx.push(static_cast<uint8_t>(p));
        out_tnode = -1;
        if (use_trie) {
            if (tnode >= 0) {
                out_tnode = trie_next[static_cast<size_t>(tnode) * N_RUNES + p];
                if (out_tnode < 0) {
                    dp -= 3.5; // left valid English word prefix
                }
            }
            if (is_wend) {
                if (out_tnode >= 0 && trie_is_word[out_tnode]) {
                    dp += static_cast<double>(trie_bonus[out_tnode]);
                } else if (out_tnode >= 0) {
                    dp -= 3.5; // incomplete prefix at word end
                } else {
                    dp -= 1.5; // invalid word penalty at end
                }
                out_tnode = 0; // reset for next word
            }
        }
        if (is_wend) {
            dp += lm_sp.score(out_ctx, SPACE_TOKEN);
            out_ctx.push(SPACE_TOKEN);
        }
        return dp;
    };

    for (int i = 0; i < L; ++i) {
        const int c_cur = cipher[i];
        if (c_cur < 0 || c_cur >= N_RUNES) return -2;
        const bool is_wend = (use_spaces && word_ends[i] != 0);
        const bool is_doublet = (i > 0 && c_cur == cipher[i - 1]);

        cands.clear();

        if (mode == 2 && i > 0) {
            const int c_prev = cipher[i - 1];
            del_cands.clear();
            for (const auto& st : beam) {
                del_cands.push_back(SubCand{
                    (make_beam_key(st.ctx_p, st.ctx_k, st.trie_node, use_spaces) << 1) | 0ULL,
                    st.total_score,
                    st.plain_score,
                    st.key_score,
                    st.ctx_p,
                    st.ctx_k,
                    st.trie_node,
                    st.node_idx,
                    0
                });
                for (int p_del = 0; p_del < N_RUNES; ++p_del) {
                    const int k_del = decrypt_key_rune(c_prev, p_del, sign);
                    LMContext np;
                    int32_t nt = -1;
                    double dp = score_plain_step(st.ctx_p, st.trie_node, p_del, false, np, nt);
                    double dk = lm_un.score(st.ctx_k, k_del);
                    LMContext nk = st.ctx_k;
                    nk.push(static_cast<uint8_t>(k_del));
                    double ns = st.total_score + dp + dk + log_skip;
                    del_cands.push_back(SubCand{
                        (make_beam_key(np, nk, nt, use_spaces) << 1) | 1ULL,
                        ns,
                        st.plain_score + dp,
                        st.key_score + dk,
                        np,
                        nk,
                        nt,
                        st.node_idx,
                        1
                    });
                }
            }
            prune_sub_candidates(del_cands, beam_width, del_beam);

            for (const auto& st : del_beam) {
                for (int p = 0; p < N_RUNES; ++p) {
                    const int k = decrypt_key_rune(c_cur, p, sign);
                    LMContext np;
                    int32_t nt = -1;
                    double dp = score_plain_step(st.ctx_p, st.trie_node, p, is_wend, np, nt);
                    LMContext nk = st.ctx_k;
                    double dk = lm_un.score(nk, k);
                    nk.push(static_cast<uint8_t>(k));
                    double leak_pen = is_doublet ? log_leak : 0.0;
                    double ns = st.total_score + dp + dk + leak_pen;
                    cands.push_back(CandState{
                        make_beam_key(np, nk, nt, use_spaces),
                        ns,
                        st.plain_score + dp,
                        st.key_score + dk,
                        np,
                        nk,
                        nt,
                        st.node_idx,
                        static_cast<uint8_t>(p),
                        static_cast<uint8_t>(k),
                        static_cast<int8_t>(st.did_delete ? 1 : -1)
                    });
                }
            }
        } else {
            const int c_prev = (i > 0) ? cipher[i - 1] : -1;
            for (const auto& st : beam) {
                for (int p = 0; p < N_RUNES; ++p) {
                    LMContext np;
                    int32_t nt = -1;
                    double dp = score_plain_step(st.ctx_p, st.trie_node, p, is_wend, np, nt);
                    const double new_p_score = st.plain_score + dp;

                    // Transition 1: No skip
                    {
                        const int k = decrypt_key_rune(c_cur, p, sign);
                        LMContext nk = st.ctx_k;
                        const double dk = lm_un.score(nk, k);
                        nk.push(static_cast<uint8_t>(k));
                        double trans = (mode == 1 && is_doublet) ? log_leak : 0.0;
                        cands.push_back(CandState{
                            make_beam_key(np, nk, nt, use_spaces),
                            st.total_score + dp + dk + trans,
                            new_p_score,
                            st.key_score + dk,
                            np,
                            nk,
                            nt,
                            st.node_idx,
                            static_cast<uint8_t>(p),
                            static_cast<uint8_t>(k),
                            -1
                        });
                    }

                    // Transition 2: Keyskip
                    if (mode == 1 && i > 0) {
                        const int k_skip = decrypt_key_rune(c_prev, p, sign);
                        const int k_emit = decrypt_key_rune(c_cur, p, sign);
                        LMContext nk = st.ctx_k;
                        const double dk1 = lm_un.score(nk, k_skip);
                        nk.push(static_cast<uint8_t>(k_skip));
                        const double dk2 = lm_un.score(nk, k_emit);
                        nk.push(static_cast<uint8_t>(k_emit));
                        const double dk = dk1 + dk2;
                        cands.push_back(CandState{
                            make_beam_key(np, nk, nt, use_spaces),
                            st.total_score + dp + dk + log_skip,
                            new_p_score,
                            st.key_score + dk,
                            np,
                            nk,
                            nt,
                            st.node_idx,
                            static_cast<uint8_t>(p),
                            static_cast<uint8_t>(k_emit),
                            static_cast<int8_t>(k_skip)
                        });
                    }
                }
            }
        }

        prune_candidates(cands, beam_width, next_beam, arena);
        beam.swap(next_beam);
        if (beam.empty()) return -3;
    }

    const BeamState& best = beam[0];
    out_scores[0] = best.total_score;
    out_scores[1] = best.plain_score;
    out_scores[2] = best.key_score;

    int32_t cur = best.node_idx;
    for (int i = L - 1; i >= 0; --i) {
        if (cur < 0 || cur >= static_cast<int32_t>(arena.size())) return -4;
        const BackNode& bn = arena[cur];
        out_plain[i] = bn.p_rune;
        out_key[i] = bn.k_rune;
        out_skips[i] = bn.skip_rune;
        cur = bn.parent;
    }
    return 0;
}

// ============================================================================
// C26 Two-Stage Drift-Tolerant Depth Finder (Stage 1 Banded Block + Stage 2 5-gram Pair-LM)
// ============================================================================

struct DepthCand {
    int i_start = 0;
    int j_start = 0;
    int length = 0;
    double s1_score = -1e9;
    double s2_score = -1e9;
    int relation = 0;
};

namespace {

struct D2State {
    double score = 0.0;
    LMContext cp1;
    LMContext cp2;
    int8_t off = 0;
    int32_t node_idx = -1;
};

struct D2Cand {
    uint64_t key = 0;
    double score = 0.0;
    double step_gain = 0.0;
    LMContext cp1;
    LMContext cp2;
    int8_t off = 0;
    int32_t parent_node = -1;
    int32_t i_pos = 0;
    int32_t j_pos = 0;
};

struct D2Node {
    int32_t parent = -1;
    int32_t i_pos = 0;
    int32_t j_pos = 0;
    double step_gain = 0.0;
};

// Stage 2a: Exact (zero-pruning!) Pair-Bigram Forward HMM Bayes Factor over (p1 in 0..28, off in -half..+half)
// Returns exact marginal log BF = log P(D|H1) - log P(D|H0).
double exact_fwd_pair_bigram(
    const int* c1,
    int len1,
    const int* c2,
    int len2,
    int i_base,
    int base_lag,
    int W,
    int relation,
    int half,
    double p_skip,
    const double* p_u,    // [29] unigram probs
    const double* bg_mat  // [29 * 29] bigram transition probs P(next | prev)
) {
    if (i_base < 0 || i_base >= len1) return -1e9;
    W = std::min(W, len1 - i_base);
    if (W < 2) return -1e9;
    const int M = 2 * half + 1;
    const int S = N_RUNES * M;
    const double w_stay = 1.0 - 2.0 * p_skip;
    const double w_step = p_skip;
    const double kLogU = -std::log(static_cast<double>(N_RUNES));
    const double invU = 1.0 / static_cast<double>(N_RUNES);

    std::vector<double> p_cur(S, 0.0), p_nxt(S, 0.0);
    for (int m = 0; m < M; ++m) {
        int off = m - half;
        int j = i_base + base_lag + off;
        bool ok = (j >= 0 && j < len2);
        int d = ok ? ((relation == 0) ? ((c1[i_base] - c2[j] + N_RUNES) % N_RUNES)
                                      : ((c1[i_base] + c2[j]) % N_RUNES)) : 0;
        for (int p1 = 0; p1 < N_RUNES; ++p1) {
            if (ok) {
                int p2 = (relation == 0) ? ((p1 - d + N_RUNES) % N_RUNES)
                                         : ((d - p1 + N_RUNES) % N_RUNES);
                p_cur[m * N_RUNES + p1] = (p_u[p1] * p_u[p2]) / static_cast<double>(M);
            } else {
                p_cur[m * N_RUNES + p1] = (p_u[p1] * invU) / static_cast<double>(M);
            }
        }
    }
    double sum0 = 0.0;
    for (double v : p_cur) sum0 += v;
    if (sum0 <= 1e-300) return -1e9;
    double inv0 = 1.0 / sum0;
    for (double& v : p_cur) v *= inv0;
    double total = std::log(sum0) - kLogU;

    for (int t = 1; t < W; ++t) {
        const int i = i_base + t;
        std::fill(p_nxt.begin(), p_nxt.end(), 0.0);
        for (int m = 0; m < M; ++m) {
            const int off = m - half;
            const int j = i + base_lag + off;
            const bool j_ok = (j >= 0 && j < len2);
            const int d_cur = j_ok ? ((relation == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                                      : ((c1[i] + c2[j]) % N_RUNES)) : 0;
            const int jp = (i - 1) + base_lag + off;
            const bool dp_ok = (jp >= 0 && jp < len2);
            const int d_prev = dp_ok ? ((relation == 0) ? ((c1[i - 1] - c2[jp] + N_RUNES) % N_RUNES)
                                                        : ((c1[i - 1] + c2[jp]) % N_RUNES)) : 0;

            if (j_ok && dp_ok) {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double prev = p_cur[m * N_RUNES + p1] * w_stay;
                    if (prev < 1e-30) continue;
                    int p2p = (relation == 0) ? ((p1 - d_prev + N_RUNES) % N_RUNES)
                                              : ((d_prev - p1 + N_RUNES) % N_RUNES);
                    const double* b1 = bg_mat + p1 * N_RUNES;
                    const double* b2 = bg_mat + p2p * N_RUNES;
                    for (int n1 = 0; n1 < N_RUNES; ++n1) {
                        int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                 : ((d_cur - n1 + N_RUNES) % N_RUNES);
                        p_nxt[m * N_RUNES + n1] += prev * b1[n1] * b2[n2];
                    }
                }
            }
            if (m > 0 && j_ok && p_skip > 0.0) {
                const int jp1 = (i - 1) + base_lag + (off - 1);
                const bool okp = (jp1 >= 0 && jp1 < len2);
                const int dp = okp ? ((relation == 0) ? ((c1[i - 1] - c2[jp1] + N_RUNES) % N_RUNES)
                                                      : ((c1[i - 1] + c2[jp1]) % N_RUNES)) : 0;
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double prev = p_cur[(m - 1) * N_RUNES + p1] * w_step;
                    if (prev < 1e-30) continue;
                    int p2p = okp ? ((relation == 0) ? ((p1 - dp + N_RUNES) % N_RUNES)
                                                     : ((dp - p1 + N_RUNES) % N_RUNES)) : 0;
                    const double* b1 = bg_mat + p1 * N_RUNES;
                    const double* b2 = bg_mat + p2p * N_RUNES;
                    for (int n1 = 0; n1 < N_RUNES; ++n1) {
                        int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                 : ((d_cur - n1 + N_RUNES) % N_RUNES);
                        p_nxt[m * N_RUNES + n1] += prev * b1[n1] * (okp ? b2[n2] : invU);
                    }
                }
            }
            if (m + 1 < M && p_skip > 0.0) {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double prev = p_cur[(m + 1) * N_RUNES + p1] * w_step * invU;
                    if (prev < 1e-30) continue;
                    const double* b1 = bg_mat + p1 * N_RUNES;
                    for (int n1 = 0; n1 < N_RUNES; ++n1) {
                        p_nxt[m * N_RUNES + n1] += prev * b1[n1];
                    }
                }
            }
        }
        double sum = 0.0;
        for (double v : p_nxt) sum += v;
        if (sum <= 1e-300) return -1e9;
        total += (std::log(sum) - kLogU);
        double inv = 1.0 / sum;
        for (int k = 0; k < S; ++k) p_cur[k] = p_nxt[k] * inv;
    }
    return total;
}

// Stage 2b: Exact Pair-Bigram Forward-Backward alignment -> non-overfitting Pair-LM5 exact-path scorer
DepthCand refine_candidate_lm5(
    const int* c1,
    int len1,
    const int* c2,
    int len2,
    int i_center,
    int j_center,
    int win_len,
    int min_len_req,
    int relation,
    bool allow_drift,
    const FlatLM5& lm5,
    const double* p_u,
    const double* bg_mat,
    int beam_width,
    double null_baseline_per_step
) {
    DepthCand res;
    res.relation = relation;

    const int pad_left = allow_drift ? 80 : 60;
    const int pad_right = allow_drift ? 80 : 60;
    const int i_base = std::max(0, i_center - pad_left);
    const int i_end = std::min(len1, i_center + win_len + pad_right);
    const int base_lag = j_center - i_center;
    const int W = i_end - i_base;
    if (W < 60) return res;

    const int half = allow_drift ? 14 : 0;
    if (i_base < 0 || i_base >= len1) return res;
    if (W < 2) return res;
    const int M = 2 * half + 1;
    const int S = N_RUNES * M;
    const double p_skip = allow_drift ? 0.033 : 0.0;
    const double w_stay = 1.0 - 2.0 * p_skip;
    const double w_step = p_skip;
    const double kLogU = -std::log(static_cast<double>(N_RUNES));
    const double invU = 1.0 / static_cast<double>(N_RUNES);

    std::vector<int> off_path(W, 0);
    std::vector<double> pb_inc(W, 0.0);
    double bf_pb = 0.0;

    if (!allow_drift) {
        double p_cur[N_RUNES], p_nxt[N_RUNES];
        const int j0 = i_base + base_lag;
        const bool ok0 = (j0 >= 0 && j0 < len2);
        const int d0 = ok0 ? ((relation == 0) ? ((c1[i_base] - c2[j0] + N_RUNES) % N_RUNES)
                                              : ((c1[i_base] + c2[j0]) % N_RUNES)) : 0;
        double sum0 = 0.0;
        for (int p1 = 0; p1 < N_RUNES; ++p1) {
            if (ok0) {
                int p2 = (relation == 0) ? ((p1 - d0 + N_RUNES) % N_RUNES)
                                         : ((d0 - p1 + N_RUNES) % N_RUNES);
                p_cur[p1] = p_u[p1] * p_u[p2];
            } else {
                p_cur[p1] = p_u[p1] * invU;
            }
            sum0 += p_cur[p1];
        }
        if (sum0 <= 1e-300) return res;
        const double inv0 = 1.0 / sum0;
        for (int p1 = 0; p1 < N_RUNES; ++p1) p_cur[p1] *= inv0;
        pb_inc[0] = std::log(sum0) - kLogU;
        bf_pb = pb_inc[0];

        for (int t = 1; t < W; ++t) {
            const int i = i_base + t;
            const int j = i + base_lag;
            const bool j_ok = (j >= 0 && j < len2);
            const int d_cur = j_ok ? ((relation == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                                      : ((c1[i] + c2[j]) % N_RUNES)) : 0;
            const int jp = (i - 1) + base_lag;
            const bool dp_ok = (jp >= 0 && jp < len2);
            const int d_prev = dp_ok ? ((relation == 0) ? ((c1[i - 1] - c2[jp] + N_RUNES) % N_RUNES)
                                                        : ((c1[i - 1] + c2[jp]) % N_RUNES)) : 0;
            std::fill(p_nxt, p_nxt + N_RUNES, 0.0);
            if (j_ok && dp_ok) {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double prev = p_cur[p1];
                    if (prev < 1e-30) continue;
                    int p2p = (relation == 0) ? ((p1 - d_prev + N_RUNES) % N_RUNES)
                                              : ((d_prev - p1 + N_RUNES) % N_RUNES);
                    const double* b1 = bg_mat + p1 * N_RUNES;
                    const double* b2 = bg_mat + p2p * N_RUNES;
                    for (int n1 = 0; n1 < N_RUNES; ++n1) {
                        int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                 : ((d_cur - n1 + N_RUNES) % N_RUNES);
                        p_nxt[n1] += prev * b1[n1] * b2[n2];
                    }
                }
            } else {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double prev = p_cur[p1];
                    if (prev < 1e-30) continue;
                    const double* b1 = bg_mat + p1 * N_RUNES;
                    for (int n1 = 0; n1 < N_RUNES; ++n1) {
                        p_nxt[n1] += prev * b1[n1] * invU;
                    }
                }
            }
            double sum = 0.0;
            for (int n1 = 0; n1 < N_RUNES; ++n1) sum += p_nxt[n1];
            if (sum <= 1e-300) return res;
            pb_inc[t] = std::log(sum) - kLogU;
            bf_pb += pb_inc[t];
            const double inv = 1.0 / sum;
            for (int n1 = 0; n1 < N_RUNES; ++n1) p_cur[n1] = p_nxt[n1] * inv;
        }
    } else {
        std::vector<float> alpha(static_cast<size_t>(W) * S, 0.0f);
        std::vector<double> p_cur(S, 0.0), p_nxt(S, 0.0);
        for (int m = 0; m < M; ++m) {
            int off = m - half;
            int j = i_base + base_lag + off;
            bool ok = (j >= 0 && j < len2);
            int d = ok ? ((relation == 0) ? ((c1[i_base] - c2[j] + N_RUNES) % N_RUNES)
                                          : ((c1[i_base] + c2[j]) % N_RUNES)) : 0;
            for (int p1 = 0; p1 < N_RUNES; ++p1) {
                if (ok) {
                    int p2 = (relation == 0) ? ((p1 - d + N_RUNES) % N_RUNES)
                                             : ((d - p1 + N_RUNES) % N_RUNES);
                    p_cur[m * N_RUNES + p1] = (p_u[p1] * p_u[p2]) / static_cast<double>(M);
                } else {
                    p_cur[m * N_RUNES + p1] = (p_u[p1] * invU) / static_cast<double>(M);
                }
            }
        }
        double sum0 = 0.0;
        for (double v : p_cur) sum0 += v;
        if (sum0 <= 1e-300) return res;
        double inv0 = 1.0 / sum0;
        for (int k = 0; k < S; ++k) {
            p_cur[k] *= inv0;
            alpha[k] = static_cast<float>(p_cur[k]);
        }
        bf_pb = std::log(sum0) - kLogU;
        pb_inc[0] = bf_pb;

        for (int t = 1; t < W; ++t) {
            const int i = i_base + t;
            std::fill(p_nxt.begin(), p_nxt.end(), 0.0);
            for (int m = 0; m < M; ++m) {
                const int off = m - half;
                const int j = i + base_lag + off;
                const bool j_ok = (j >= 0 && j < len2);
                const int d_cur = j_ok ? ((relation == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                                          : ((c1[i] + c2[j]) % N_RUNES)) : 0;
                const int jp = (i - 1) + base_lag + off;
                const bool dp_ok = (jp >= 0 && jp < len2);
                const int d_prev = dp_ok ? ((relation == 0) ? ((c1[i - 1] - c2[jp] + N_RUNES) % N_RUNES)
                                                            : ((c1[i - 1] + c2[jp]) % N_RUNES)) : 0;
                if (j_ok && dp_ok) {
                    for (int p1 = 0; p1 < N_RUNES; ++p1) {
                        double prev = p_cur[m * N_RUNES + p1] * w_stay;
                        if (prev < 1e-30) continue;
                        int p2p = (relation == 0) ? ((p1 - d_prev + N_RUNES) % N_RUNES)
                                                  : ((d_prev - p1 + N_RUNES) % N_RUNES);
                        const double* b1 = bg_mat + p1 * N_RUNES;
                        const double* b2 = bg_mat + p2p * N_RUNES;
                        for (int n1 = 0; n1 < N_RUNES; ++n1) {
                            int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                     : ((d_cur - n1 + N_RUNES) % N_RUNES);
                            p_nxt[m * N_RUNES + n1] += prev * b1[n1] * b2[n2];
                        }
                    }
                }
                if (m > 0 && j_ok) {
                    const int jp1 = (i - 1) + base_lag + (off - 1);
                    const bool okp = (jp1 >= 0 && jp1 < len2);
                    const int dp = okp ? ((relation == 0) ? ((c1[i - 1] - c2[jp1] + N_RUNES) % N_RUNES)
                                                          : ((c1[i - 1] + c2[jp1]) % N_RUNES)) : 0;
                    for (int p1 = 0; p1 < N_RUNES; ++p1) {
                        double prev = p_cur[(m - 1) * N_RUNES + p1] * w_step;
                        if (prev < 1e-30) continue;
                        int p2p = okp ? ((relation == 0) ? ((p1 - dp + N_RUNES) % N_RUNES)
                                                         : ((dp - p1 + N_RUNES) % N_RUNES)) : 0;
                        const double* b1 = bg_mat + p1 * N_RUNES;
                        const double* b2 = bg_mat + p2p * N_RUNES;
                        for (int n1 = 0; n1 < N_RUNES; ++n1) {
                            int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                     : ((d_cur - n1 + N_RUNES) % N_RUNES);
                            p_nxt[m * N_RUNES + n1] += prev * b1[n1] * (okp ? b2[n2] : invU);
                        }
                    }
                }
                if (m + 1 < M) {
                    for (int p1 = 0; p1 < N_RUNES; ++p1) {
                        double prev = p_cur[(m + 1) * N_RUNES + p1] * w_step * invU;
                        if (prev < 1e-30) continue;
                        const double* b1 = bg_mat + p1 * N_RUNES;
                        for (int n1 = 0; n1 < N_RUNES; ++n1) {
                            p_nxt[m * N_RUNES + n1] += prev * b1[n1];
                        }
                    }
                }
            }
            double sum = 0.0;
            for (double v : p_nxt) sum += v;
            if (sum <= 1e-300) return res;
            double inc_t = std::log(sum) - kLogU;
            bf_pb += inc_t;
            pb_inc[t] = inc_t;
            double inv = 1.0 / sum;
            for (int k = 0; k < S; ++k) {
                p_cur[k] = p_nxt[k] * inv;
                alpha[static_cast<size_t>(t) * S + k] = static_cast<float>(p_cur[k]);
            }
        }

        // Backward pass -> exact posterior marginals over offsets
        std::vector<double> b_cur(S, 1.0), b_prev(S, 0.0);
        std::vector<float> post(static_cast<size_t>(W) * M, 0.0f);
        for (int t = W - 1; t >= 0; --t) {
            double psum = 0.0;
            for (int m = 0; m < M; ++m) {
                double s = 0.0;
                const float* ap = alpha.data() + static_cast<size_t>(t) * S + m * N_RUNES;
                for (int p = 0; p < N_RUNES; ++p) s += static_cast<double>(ap[p]) * b_cur[m * N_RUNES + p];
                post[t * M + m] = static_cast<float>(s);
                psum += s;
            }
            if (psum > 1e-300) {
                float invp = static_cast<float>(1.0 / psum);
                for (int m = 0; m < M; ++m) post[t * M + m] *= invp;
            }
            if (t == 0) break;
            const int i = i_base + t;
            std::fill(b_prev.begin(), b_prev.end(), 0.0);
            for (int m = 0; m < M; ++m) {
                const int off = m - half;
                const int j = i + base_lag + off;
                const bool j_ok = (j >= 0 && j < len2);
                const int d_cur = j_ok ? ((relation == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                                          : ((c1[i] + c2[j]) % N_RUNES)) : 0;
                if (j_ok) {
                    const int jp = (i - 1) + base_lag + off;
                    const bool dp_ok = (jp >= 0 && jp < len2);
                    const int d_prev = dp_ok ? ((relation == 0) ? ((c1[i - 1] - c2[jp] + N_RUNES) % N_RUNES)
                                                                : ((c1[i - 1] + c2[jp]) % N_RUNES)) : 0;
                    if (dp_ok) {
                        for (int p1 = 0; p1 < N_RUNES; ++p1) {
                            int p2p = (relation == 0) ? ((p1 - d_prev + N_RUNES) % N_RUNES)
                                                      : ((d_prev - p1 + N_RUNES) % N_RUNES);
                            const double* b1 = bg_mat + p1 * N_RUNES;
                            const double* b2 = bg_mat + p2p * N_RUNES;
                            double acc = 0.0;
                            for (int n1 = 0; n1 < N_RUNES; ++n1) {
                                int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                         : ((d_cur - n1 + N_RUNES) % N_RUNES);
                                acc += b1[n1] * b2[n2] * b_cur[m * N_RUNES + n1];
                            }
                            b_prev[m * N_RUNES + p1] += w_stay * acc;
                        }
                    }
                }
                if (m > 0 && j_ok) {
                    const int jp1 = (i - 1) + base_lag + (off - 1);
                    const bool okp = (jp1 >= 0 && jp1 < len2);
                    const int dp = okp ? ((relation == 0) ? ((c1[i - 1] - c2[jp1] + N_RUNES) % N_RUNES)
                                                          : ((c1[i - 1] + c2[jp1]) % N_RUNES)) : 0;
                    for (int p1 = 0; p1 < N_RUNES; ++p1) {
                        int p2p = okp ? ((relation == 0) ? ((p1 - dp + N_RUNES) % N_RUNES)
                                                         : ((dp - p1 + N_RUNES) % N_RUNES)) : 0;
                        const double* b1 = bg_mat + p1 * N_RUNES;
                        const double* b2 = bg_mat + p2p * N_RUNES;
                        double acc = 0.0;
                        for (int n1 = 0; n1 < N_RUNES; ++n1) {
                            int n2 = (relation == 0) ? ((n1 - d_cur + N_RUNES) % N_RUNES)
                                                     : ((d_cur - n1 + N_RUNES) % N_RUNES);
                            acc += b1[n1] * (okp ? b2[n2] : invU) * b_cur[m * N_RUNES + n1];
                        }
                        b_prev[(m - 1) * N_RUNES + p1] += w_step * acc;
                    }
                }
                if (m + 1 < M) {
                    for (int p1 = 0; p1 < N_RUNES; ++p1) {
                        const double* b1 = bg_mat + p1 * N_RUNES;
                        double acc = 0.0;
                        for (int n1 = 0; n1 < N_RUNES; ++n1) {
                            acc += b1[n1] * b_cur[m * N_RUNES + n1];
                        }
                        b_prev[(m + 1) * N_RUNES + p1] += w_step * invU * acc;
                    }
                }
            }
            double bsum = 0.0;
            for (double v : b_prev) bsum += v;
            if (bsum > 1e-300) {
                double invb = 1.0 / bsum;
                for (int k = 0; k < S; ++k) b_cur[k] = b_prev[k] * invb;
            } else {
                std::fill(b_cur.begin(), b_cur.end(), 1.0);
            }
        }

        // Smooth MAP offset path via log-posterior DP
        std::vector<float> dp(M, 0.0f), nxt(M, -1e30f);
        std::vector<int8_t> bp(static_cast<size_t>(W) * M, 0);
        for (int m = 0; m < M; ++m) dp[m] = std::log(std::max(1e-9f, post[m]));
        for (int t = 1; t < W; ++t) {
            for (int m = 0; m < M; ++m) {
                float best = dp[m];
                int8_t bd = 0;
                if (m > 0 && dp[m - 1] - 2.6f > best) { best = dp[m - 1] - 2.6f; bd = -1; }
                if (m + 1 < M && dp[m + 1] - 2.6f > best) { best = dp[m + 1] - 2.6f; bd = 1; }
                nxt[m] = best + std::log(std::max(1e-9f, post[t * M + m]));
                bp[t * M + m] = bd;
            }
            dp.swap(nxt);
        }
        int bm = static_cast<int>(std::max_element(dp.begin(), dp.end()) - dp.begin());
        for (int t = W - 1; t >= 0; --t) {
            off_path[t] = bm - half;
            bm += bp[t * M + bm];
            if (bm < 0) bm = 0;
            if (bm >= M) bm = M - 1;
        }
    }

    // Score exact Pair-LM5 along the single non-overfitting offset path (ZERO free skips!)
    std::vector<D2Node> arena;
    arena.reserve(static_cast<size_t>(W) * beam_width);
    std::vector<D2State> beam(1);
    std::vector<D2State> next_beam;
    std::vector<D2Cand> cands;
    cands.reserve(static_cast<size_t>(beam_width) * N_RUNES);

    for (int t = 0; t < W; ++t) {
        const int i = i_base + t;
        const int j = i + base_lag + off_path[t];
        cands.clear();
        if (j < 0 || j >= len2) {
            for (const auto& st : beam) {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    double gain = lm5.score(st.cp1, p1) + kLogU;
                    LMContext n1 = st.cp1; n1.push(static_cast<uint8_t>(p1));
                    uint64_t key = (static_cast<uint64_t>(n1.pack5()) << 24) | static_cast<uint64_t>(st.cp2.pack5());
                    cands.push_back(D2Cand{key, st.score + gain, gain, n1, st.cp2, 0, st.node_idx, i, std::max(0, std::min(len2 - 1, j))});
                }
            }
        } else {
            const int d = (relation == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                          : ((c1[i] + c2[j]) % N_RUNES);
            for (const auto& st : beam) {
                for (int p1 = 0; p1 < N_RUNES; ++p1) {
                    int p2 = (relation == 0) ? ((p1 - d + N_RUNES) % N_RUNES)
                                             : ((d - p1 + N_RUNES) % N_RUNES);
                    double gain = lm5.score(st.cp1, p1) + lm5.score(st.cp2, p2);
                    LMContext n1 = st.cp1; n1.push(static_cast<uint8_t>(p1));
                    LMContext n2 = st.cp2; n2.push(static_cast<uint8_t>(p2));
                    uint64_t key = (static_cast<uint64_t>(n1.pack5()) << 24) | static_cast<uint64_t>(n2.pack5());
                    cands.push_back(D2Cand{key, st.score + gain, gain, n1, n2, 0, st.node_idx, i, j});
                }
            }
        }
        if (cands.empty()) return res;
        std::sort(cands.begin(), cands.end(), [](const D2Cand& a, const D2Cand& b) {
            if (a.key != b.key) return a.key < b.key;
            return a.score > b.score;
        });
        size_t u = 0;
        for (size_t k = 0; k < cands.size(); ++k) {
            if (k == 0 || cands[k].key != cands[k - 1].key) cands[u++] = cands[k];
        }
        cands.resize(u);
        size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), cands.size());
        if (cands.size() > keep) {
            std::nth_element(cands.begin(), cands.begin() + keep, cands.end(),
                             [](const D2Cand& a, const D2Cand& b) { return a.score > b.score; });
            cands.resize(keep);
        }
        next_beam.clear();
        next_beam.reserve(cands.size());
        for (const auto& c : cands) {
            int32_t nidx = static_cast<int32_t>(arena.size());
            arena.push_back(D2Node{c.parent_node, c.i_pos, c.j_pos, c.step_gain});
            next_beam.push_back(D2State{c.score, c.cp1, c.cp2, 0, nidx});
        }
        beam.swap(next_beam);
    }

    auto best_it = std::max_element(beam.begin(), beam.end(),
                                    [](const D2State& a, const D2State& b) { return a.score < b.score; });
    if (best_it == beam.end()) return res;

    std::vector<D2Node> path;
    path.reserve(W);
    int32_t cur = best_it->node_idx;
    while (cur >= 0) {
        path.push_back(arena[cur]);
        cur = arena[cur].parent;
    }
    std::reverse(path.begin(), path.end());
    if (static_cast<int>(path.size()) < 60) return res;

    // Multi-scale joint localization with length-scaled null normalization:
    // evaluates {max(min_len_req, 200), 360, 580} capped to P_len so shorter
    // reuse stretches (150..450 runes) are scored and localized accurately.
    (void)bf_pb;
    const int P_len = static_cast<int>(path.size());
    std::vector<double> pref_j(P_len + 1, 0.0);
    std::vector<double> pref_lm(P_len + 1, 0.0);
    std::vector<double> pref_pb(P_len + 1, 0.0);
    for (int t = 0; t < P_len; ++t) {
        const double joint_t = pb_inc[t] + 0.8 * (path[t].step_gain - null_baseline_per_step);
        pref_j[t + 1] = pref_j[t] + joint_t;
        pref_lm[t + 1] = pref_lm[t] + path[t].step_gain;
        pref_pb[t + 1] = pref_pb[t] + pb_inc[t];
    }

    int eval_raw[4];
    int n_eval = 0;
    const int base_short = std::max(min_len_req, 200);
    for (int cand_l : {base_short, 360, 580}) {
        int l = std::min(P_len, cand_l);
        if (l < std::min(P_len, std::max(60, min_len_req))) continue;
        bool seen = false;
        for (int k = 0; k < n_eval; ++k) {
            if (eval_raw[k] == l) { seen = true; break; }
        }
        if (!seen) eval_raw[n_eval++] = l;
    }
    if (n_eval == 0) {
        eval_raw[n_eval++] = P_len;
    }

    const double pb_mean0 = allow_drift ? -3.40 : -12.60;
    const double pb_std0 = allow_drift ? 2.55 : 3.51;
    double best_combo = -1e18;
    int best_s = 0;
    int best_len = eval_raw[0];
    double best_pb_eff = 0.0;

    for (int ei = 0; ei < n_eval; ++ei) {
        const int wl = eval_raw[ei];
        int s_loc = 0;
        double best_wj = pref_j[wl] - pref_j[0];
        for (int t = wl; t < P_len; ++t) {
            double wj = pref_j[t + 1] - pref_j[t + 1 - wl];
            if (wj > best_wj) {
                best_wj = wj;
                s_loc = t + 1 - wl;
            }
        }
        const double win_lm5_sum = pref_lm[s_loc + wl] - pref_lm[s_loc];
        const double win_pb_sum = pref_pb[s_loc + wl] - pref_pb[s_loc];
        const double lm5_mean = win_lm5_sum / static_cast<double>(wl);

        // Length-scaled null mean/std relative to L0 = 580:
        //   std_lm5(L)     = 0.012 * sqrt(580 / L)
        //   pb_null_mean(L) = pb_mean0 * (L / 580)
        //   pb_null_std(L)  = pb_std0 * sqrt(L / 580)
        const double scale = static_cast<double>(wl) / 580.0;
        const double sqrt_scale = std::sqrt(std::max(1e-6, scale));
        const double std_lm5 = 0.012 / sqrt_scale;
        const double pb_null_mean = pb_mean0 * scale;
        const double pb_null_std = pb_std0 * sqrt_scale;

        const double z_lm5 = (lm5_mean - null_baseline_per_step) / std_lm5;
        const double z_pb = (win_pb_sum - pb_null_mean) / pb_null_std;
        const double combo = z_pb + z_lm5;
        if (combo > best_combo) {
            best_combo = combo;
            best_s = s_loc;
            best_len = wl;
            best_pb_eff = win_pb_sum;
        }
    }

    res.i_start = path[best_s].i_pos;
    res.j_start = path[best_s].j_pos;
    res.length = best_len;
    res.s1_score = best_pb_eff;
    res.s2_score = best_combo;
    return res;
}

}  // namespace

int c26_depth_scan(
    const int* c1,
    int len1,
    const int* c2,
    int len2,
    int self_scan,
    int min_len,
    int mode, // 0=none, 1=keyskip, 2=v_delete
    int check_both_relations,
    const float* ll_cond,
    const float* ll_uni,
    const float* un_lp1,
    const float* un_lp2,
    const float* un_lp3,
    const float* un_lp4,
    const int32_t* un_p4_to_row,
    const float* un_row_lp5,
    int max_out,
    int* out_i,
    int* out_j,
    int* out_len,
    double* out_s1,
    double* out_s2,
    int* out_rel
) {
    if (!c1 || !c2 || len1 < min_len || len2 < min_len || !ll_cond || !ll_uni || !un_lp1 || !un_lp4) {
        return -1;
    }
    const bool allow_drift = (mode != 0);
    const int lag_step = allow_drift ? 12 : 1;
    const int half = allow_drift ? 14 : 0;
    const int M1 = 2 * half + 1;
    const float p_drift = 0.033f;
    const float w_stay = 1.0f - 2.0f * p_drift;
    const float w_step = p_drift;

    // Reconstruct exact unigram & bigram probability matrices from un_lp1 & un_lp2
    double p_u[N_RUNES];
    double pu_sum = 0.0;
    for (int i = 0; i < N_RUNES; ++i) {
        p_u[i] = std::exp(static_cast<double>(un_lp1[i]));
        pu_sum += p_u[i];
    }
    for (int i = 0; i < N_RUNES; ++i) p_u[i] /= pu_sum;

    double bg_mat[N_RUNES * N_RUNES];
    for (int a = 0; a < N_RUNES; ++a) {
        double rsum = 0.0;
        for (int b = 0; b < N_RUNES; ++b) {
            double v = std::exp(static_cast<double>(un_lp2 ? un_lp2[a * N_RUNES + b] : un_lp1[b]));
            bg_mat[a * N_RUNES + b] = v;
            rsum += v;
        }
        for (int b = 0; b < N_RUNES; ++b) bg_mat[a * N_RUNES + b] /= rsum;
    }

    float exp_ll1[N_RUNES * N_RUNES];
    for (int idx = 0; idx < N_RUNES * N_RUNES; ++idx) {
        exp_ll1[idx] = std::exp(ll_cond[idx]);
    }
    double ll_mean_null = 0.0;
    for (int idx = 0; idx < N_RUNES * N_RUNES; ++idx) {
        ll_mean_null += static_cast<double>(ll_cond[idx]);
    }
    ll_mean_null /= static_cast<double>(N_RUNES * N_RUNES);

    // Exact analytical unigram & 1st-order Markov LLR tables for s = (p1 + p2) mod 29 (relation == 1)
    float ll_uni_sum[N_RUNES] = {};
    float ll_cond_sum[N_RUNES * N_RUNES] = {};
    float exp_ll1_sum[N_RUNES * N_RUNES] = {};
    double ll_mean_null_sum = 0.0;
    if (check_both_relations != 0) {
        for (int s0 = 0; s0 < N_RUNES; ++s0) {
            double p_s0 = 0.0;
            for (int a = 0; a < N_RUNES; ++a) {
                int b = s0 - a;
                if (b < 0) b += N_RUNES;
                p_s0 += p_u[a] * p_u[b];
            }
            ll_uni_sum[s0] = static_cast<float>(std::log(std::max(p_s0 * static_cast<double>(N_RUNES), 1e-12)));
        }

        double p_pair_sum[N_RUNES * N_RUNES] = {};
        for (int a = 0; a < N_RUNES; ++a) {
            const double* ra = &bg_mat[a * N_RUNES];
            for (int b = 0; b < N_RUNES; ++b) {
                int s0 = a + b;
                if (s0 >= N_RUNES) s0 -= N_RUNES;
                const double w = p_u[a] * p_u[b];
                const double* rb = &bg_mat[b * N_RUNES];
                double* dst = &p_pair_sum[s0 * N_RUNES];
                for (int q1 = 0; q1 < N_RUNES; ++q1) {
                    const double wa = w * ra[q1];
                    for (int q2 = 0; q2 < N_RUNES; ++q2) {
                        int s1 = q1 + q2;
                        if (s1 >= N_RUNES) s1 -= N_RUNES;
                        dst[s1] += wa * rb[q2];
                    }
                }
            }
        }
        for (int s0 = 0; s0 < N_RUNES; ++s0) {
            double rsum = 0.0;
            for (int s1 = 0; s1 < N_RUNES; ++s1) rsum += p_pair_sum[s0 * N_RUNES + s1];
            const double inv_r = (rsum > 1e-12) ? (1.0 / rsum) : 0.0;
            for (int s1 = 0; s1 < N_RUNES; ++s1) {
                const double cond = (rsum > 1e-12) ? (p_pair_sum[s0 * N_RUNES + s1] * inv_r)
                                                   : (1.0 / static_cast<double>(N_RUNES));
                const float lval = static_cast<float>(std::log(std::max(cond * static_cast<double>(N_RUNES), 1e-12)));
                ll_cond_sum[s0 * N_RUNES + s1] = lval;
                exp_ll1_sum[s0 * N_RUNES + s1] = std::exp(lval);
                ll_mean_null_sum += static_cast<double>(lval);
            }
        }
        ll_mean_null_sum /= static_cast<double>(N_RUNES * N_RUNES);
    }

    // Multi-scale sliding window lengths for Stage 1 (covers ~200, ~360, and ~560 rune stretches)
    const int win_short = std::max(128, std::max(min_len, 200));
    const int win_mid = 360;
    const int win_long = 560;
    const bool use_mid = (win_mid > win_short + 40);
    const bool use_long = (win_long > (use_mid ? win_mid : win_short) + 40);

    const int min_lag = self_scan ? min_len : -(len1 - min_len);
    const int max_lag = len2 - min_len;
    std::vector<int> lags;
    for (int L = min_lag; L <= max_lag; L += lag_step) {
        lags.push_back(L);
    }

    const int n_rel = check_both_relations ? 2 : 1;
    const int n_tasks = static_cast<int>(lags.size()) * n_rel;
    std::vector<DepthCand> task_best_long(n_tasks);
    std::vector<DepthCand> task_best_mid(n_tasks);
    std::vector<DepthCand> task_best_short(n_tasks);

    // Stage 1: Exact per-rune banded Forward HMM (drift modes) or exact Markov LLR (no-drift mode)
    #pragma omp parallel for schedule(dynamic, 8)
    for (int tid = 0; tid < n_tasks; ++tid) {
        const int rel = tid % n_rel;
        const int L0 = lags[tid / n_rel];

        const int i_min = std::max(0, -L0 + half);
        const int i_max = std::min(len1, len2 - L0 - half);
        const int n = i_max - i_min;
        if (n < std::min(min_len, win_short)) continue;

        std::vector<float> inc(n, 0.0f);
        std::vector<int8_t> peak_m(n, static_cast<int8_t>(half));

        const float* cur_ll_uni = (rel == 0) ? ll_uni : ll_uni_sum;
        const float* cur_ll_cond = (rel == 0) ? ll_cond : ll_cond_sum;
        const float* cur_exp_ll1 = (rel == 0) ? exp_ll1 : exp_ll1_sum;
        const double cur_ll_mean_null = (rel == 0) ? ll_mean_null : ll_mean_null_sum;

        if (!allow_drift) {
            int d_prev = (rel == 0) ? ((c1[i_min] - c2[i_min + L0] + N_RUNES) % N_RUNES)
                                    : ((c1[i_min] + c2[i_min + L0]) % N_RUNES);
            inc[0] = static_cast<float>(cur_ll_uni[d_prev]);
            for (int t = 1; t < n; ++t) {
                int i = i_min + t;
                int j = i + L0;
                int d = (rel == 0) ? ((c1[i] - c2[j] + N_RUNES) % N_RUNES)
                                   : ((c1[i] + c2[j]) % N_RUNES);
                inc[t] = static_cast<float>(cur_ll_cond[d_prev * N_RUNES + d] - cur_ll_mean_null);
                d_prev = d;
            }
        } else {
            float dp[64], nxt[64];
            int dprev[64];
            const float invM = 1.0f / static_cast<float>(M1);
            for (int m = 0; m < M1; ++m) {
                dp[m] = invM;
                int j = i_min + L0 + (m - half);
                int d = (rel == 0) ? ((c1[i_min] - c2[j] + N_RUNES) % N_RUNES)
                                   : ((c1[i_min] + c2[j]) % N_RUNES);
                dprev[m] = d;
            }
            for (int t = 1; t < n; ++t) {
                const int i = i_min + t;
                const int ci = c1[i];
                float sum = 0.0f;
                float mx = -1.0f;
                int pm = half;
                for (int m = 0; m < M1; ++m) {
                    int j = i + L0 + (m - half);
                    int d = (rel == 0) ? (ci - c2[j]) : (ci + c2[j]);
                    if (d < 0) d += N_RUNES;
                    else if (d >= N_RUNES) d -= N_RUNES;
                    float em = cur_exp_ll1[dprev[m] * N_RUNES + d];
                    dprev[m] = d;

                    float s = dp[m] * w_stay;
                    if (m > 0) s += dp[m - 1] * w_step;
                    if (m + 1 < M1) s += dp[m + 1] * w_step;
                    float v = s * em;
                    nxt[m] = v;
                    sum += v;
                    if (v > mx) { mx = v; pm = m; }
                }
                const float inv = (sum > 1e-30f) ? (1.0f / sum) : invM;
                for (int m = 0; m < M1; ++m) dp[m] = nxt[m] * inv;
                inc[t] = (sum > 1e-30f) ? std::log(sum) : 0.0f;
                peak_m[t] = static_cast<int8_t>(pm);
            }
        }

        auto best_win = [&](int W_req, DepthCand& dst) {
            const int W_eff = std::min(W_req, n);
            if (W_eff < std::min(min_len, 128)) return;
            double cur = 0.0;
            for (int t = 0; t < W_eff; ++t) cur += inc[t];
            double best = cur;
            int best_s = 0;
            for (int t = W_eff; t < n; ++t) {
                cur += inc[t] - inc[t - W_eff];
                if (cur > best) {
                    best = cur;
                    best_s = t - W_eff + 1;
                }
            }
            int i_s = i_min + best_s;
            int off_mid = allow_drift ? (static_cast<int>(peak_m[best_s + W_eff / 2]) - half) : 0;
            int j_s = i_s + L0 + off_mid;
            if (!self_scan || j_s - i_s >= min_len) {
                dst = DepthCand{i_s, j_s, W_eff, best, -1e9, rel};
            }
        };

        best_win(win_short, task_best_short[tid]);
        if (use_mid && n >= win_mid) {
            best_win(win_mid, task_best_mid[tid]);
        }
        if (use_long && n >= win_short) {
            best_win(win_long, task_best_long[tid]);
        }
    }

    auto collect_top = [](std::vector<DepthCand>& pool, std::vector<DepthCand>& out, int cap) {
        std::sort(pool.begin(), pool.end(), [](const DepthCand& a, const DepthCand& b) {
            return a.s1_score > b.s1_score;
        });
        int added = 0;
        for (const auto& c : pool) {
            if (c.s1_score <= -1e8 || c.length < 60) continue;
            bool overlap = false;
            for (const auto& kept : out) {
                if (c.relation == kept.relation &&
                    std::abs(c.i_start - kept.i_start) < 80 &&
                    std::abs(c.j_start - kept.j_start) < 80) {
                    overlap = true;
                    break;
                }
            }
            if (!overlap) {
                out.push_back(c);
                ++added;
                if (added >= cap) break;
            }
        }
    };

    // Collect separately per scale so long-window noise never suppresses short-window candidates.
    const int cap_long = allow_drift ? 200 : 500;
    const int cap_mid = allow_drift ? 100 : 500;
    const int cap_short = allow_drift ? 150 : 1200;
    std::vector<DepthCand> top_long, top_mid, top_short;
    top_long.reserve(cap_long);
    top_mid.reserve(cap_mid);
    top_short.reserve(cap_short);
    collect_top(task_best_long, top_long, cap_long);
    collect_top(task_best_mid, top_mid, cap_mid);
    collect_top(task_best_short, top_short, cap_short);

    // Stage 2a: Exact zero-pruning Pair-Bigram Forward HMM re-ranking preserving each candidate's scale
    struct ScoredCand {
        double bf_pb;
        DepthCand src;
    };
    const int pb_half = allow_drift ? 14 : 0;
    const double pb_pskip = allow_drift ? 0.033 : 0.0;

    auto rank_pool = [&](const std::vector<DepthCand>& pool, int quota) -> std::vector<DepthCand> {
        if (pool.empty() || quota <= 0) return {};
        std::vector<ScoredCand> ranked(pool.size());
        #pragma omp parallel for schedule(dynamic, 1)
        for (int idx = 0; idx < static_cast<int>(pool.size()); ++idx) {
            const auto& c = pool[idx];
            int i_b = std::max(0, c.i_start - (allow_drift ? 20 : 0));
            int W = std::min(len1 - i_b, c.length + (allow_drift ? 40 : 0));
            double bf = exact_fwd_pair_bigram(
                c1, len1, c2, len2,
                i_b, c.j_start - c.i_start, W, c.relation,
                pb_half, pb_pskip, p_u, bg_mat
            );
            ranked[idx] = ScoredCand{bf, c};
        }
        std::sort(ranked.begin(), ranked.end(), [](const ScoredCand& a, const ScoredCand& b) {
            return a.bf_pb > b.bf_pb;
        });
        std::vector<DepthCand> keep;
        const int n_take = std::min<int>(quota, static_cast<int>(ranked.size()));
        keep.reserve(n_take);
        for (int i = 0; i < n_take; ++i) keep.push_back(ranked[i].src);
        return keep;
    };

    const int q_long = allow_drift ? 24 : 32;
    const int q_mid = allow_drift ? 16 : 32;
    const int q_short = allow_drift ? 20 : 64;
    std::vector<DepthCand> to_refine;
    auto keep_long = rank_pool(top_long, q_long);
    auto keep_mid = rank_pool(top_mid, q_mid);
    auto keep_short = rank_pool(top_short, q_short);
    to_refine.reserve(keep_long.size() + keep_mid.size() + keep_short.size());
    for (const auto& c : keep_long) to_refine.push_back(c);
    for (const auto& c : keep_mid) to_refine.push_back(c);
    for (const auto& c : keep_short) to_refine.push_back(c);

    // Stage 2b: Exact Pair-Bigram Forward-Backward alignment -> multi-scale Pair-LM5 exact-path scorer
    FlatLM5 lm5{{N_RUNES, un_lp1, un_lp2, un_lp3, un_lp4}, un_p4_to_row, un_row_lp5};
    const int n_refine = static_cast<int>(to_refine.size());
    const int s2b_beam = 96;
    const double kNullStepBaseline = allow_drift ? -3.642 : -3.688;

    std::vector<DepthCand> refined(n_refine);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int idx = 0; idx < n_refine; ++idx) {
        const auto& c = to_refine[idx];
        DepthCand r = refine_candidate_lm5(
            c1, len1, c2, len2,
            c.i_start, c.j_start, c.length, min_len,
            c.relation, allow_drift, lm5, p_u, bg_mat, s2b_beam, kNullStepBaseline
        );
        refined[idx] = r;
    }

    std::sort(refined.begin(), refined.end(), [](const DepthCand& a, const DepthCand& b) {
        return a.s2_score > b.s2_score;
    });

    int written = 0;
    for (const auto& r : refined) {
        if (r.length < std::min(min_len, 80) || r.s2_score <= -1e8) continue;
        if (self_scan && r.j_start - r.i_start < min_len) continue;
        bool dup = false;
        for (int k = 0; k < written; ++k) {
            if (std::abs(r.i_start - out_i[k]) < 60 && std::abs(r.j_start - out_j[k]) < 60) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        out_i[written] = r.i_start;
        out_j[written] = r.j_start;
        out_len[written] = r.length;
        out_s1[written] = r.s1_score;
        out_s2[written] = r.s2_score;
        out_rel[written] = r.relation;
        ++written;
        if (written >= max_out) break;
    }
    return written;
}

}  // extern "C"

// stage_cc_engine.cpp — Multilingual C23 Blind Running-Key Beam Decoder (Round 3 T4)
// Compiled to libstage_cc.so with -O3 -std=c++17 -Wall -Wextra -Werror -fopenmp -shared -fPIC
//
// Exports:
//   cc_c23_multilang_decode  — single-sequence beam decoder (mode=0 none, 1 v_delete, 2 v_silent mod-36)
//   cc_c23_multilang_batch   — OpenMP-parallel batch wrapper over multiple ciphertexts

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
constexpr int SILENT_MOD = 36;

// Encrypt step matching round2_common._encrypt_step:
//   sign=0 (sub):      (p + k) % mod
//   sign=1 (add):      (p - k) % mod
//   sign=2 (beaufort): (k - p) % mod
inline int encrypt_step_mod(int p, int k, int sign, int mod) {
    int r = 0;
    if (sign == 0) {
        r = p + k;
    } else if (sign == 1) {
        r = p - k;
    } else {
        r = k - p;
    }
    r %= mod;
    return r < 0 ? r + mod : r;
}

// Recover key rune k in 0..mod-1 from cipher c, plain p, and sign mode.
inline int decrypt_key_rune_mod(int c, int p, int sign, int mod) {
    int d = 0;
    if (sign == 0) {
        d = c - p;
    } else if (sign == 1) {
        d = p - c;
    } else {
        d = c + p;
    }
    d %= mod;
    return d < 0 ? d + mod : d;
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
        const uint8_t l3 = len < 3 ? len : 3;
        return (static_cast<uint32_t>(l3) << 15) |
               (static_cast<uint32_t>(c1 & 31U) << 10) |
               (static_cast<uint32_t>(c2 & 31U) << 5) |
               static_cast<uint32_t>(c3 & 31U);
    }

    inline uint32_t pack5() const {
        return (static_cast<uint32_t>(len) << 20) |
               (static_cast<uint32_t>(c0 & 31U) << 15) |
               (static_cast<uint32_t>(c1 & 31U) << 10) |
               (static_cast<uint32_t>(c2 & 31U) << 5) |
               static_cast<uint32_t>(c3 & 31U);
    }
};

struct FlatLM4 {
    int vocab = N_RUNES;
    const float* lp1 = nullptr;
    const float* lp2 = nullptr;
    const float* lp3 = nullptr;
    const float* lp4 = nullptr;

    inline float score(const LMContext& ctx, int sym) const {
        const size_t V = static_cast<size_t>(vocab);
        switch (ctx.len) {
            case 0:
                return lp1[sym];
            case 1:
                return lp2[static_cast<size_t>(ctx.c3) * V + static_cast<size_t>(sym)];
            case 2:
                return lp3[(static_cast<size_t>(ctx.c2) * V + static_cast<size_t>(ctx.c3)) * V +
                           static_cast<size_t>(sym)];
            default:
                return lp4[((static_cast<size_t>(ctx.c1) * V + static_cast<size_t>(ctx.c2)) * V +
                            static_cast<size_t>(ctx.c3)) * V + static_cast<size_t>(sym)];
        }
    }
};

struct FlatLM5 {
    FlatLM4 lm4;
    const int32_t* p4_to_row = nullptr;  // length 29^4, -1 if absent
    const float* row_lp5 = nullptr;      // [n_rows * 29]

    inline float score(const LMContext& ctx, int sym) const {
        if (ctx.len >= 4 && p4_to_row != nullptr && row_lp5 != nullptr) {
            const int idx4 =
                ((static_cast<int>(ctx.c0) * N_RUNES + static_cast<int>(ctx.c1)) * N_RUNES +
                 static_cast<int>(ctx.c2)) * N_RUNES + static_cast<int>(ctx.c3);
            const int row = p4_to_row[idx4];
            if (row >= 0) {
                return row_lp5[static_cast<size_t>(row) * N_RUNES + static_cast<size_t>(sym)];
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
    int8_t event_flag = -1;
};

struct BackNode {
    int32_t parent = -1;
    uint8_t p_rune = 0;
    uint8_t k_rune = 0;
    int8_t event_flag = -1;
};

struct SubCand {
    uint64_t key = 0;
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t node_idx = -1;
    int8_t did_event = 0;
};

struct SubBeamState {
    double total_score = 0.0;
    double plain_score = 0.0;
    double key_score = 0.0;
    LMContext ctx_p;
    LMContext ctx_k;
    int32_t trie_node = 0;
    int32_t node_idx = -1;
    int8_t did_event = 0;
};

inline uint64_t make_beam_key(
    const LMContext& cp,
    const LMContext& ck,
    int32_t trie_node,
    bool plain_order4
) {
    const uint32_t pk = plain_order4 ? cp.pack4() : cp.pack5();
    uint64_t h = (static_cast<uint64_t>(pk) << 24) ^ static_cast<uint64_t>(ck.pack5());
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(trie_node)) * 0x9e3779b97f4a7c15ULL;
    return h;
}

void prune_candidates(
    std::vector<CandState>& cands,
    int beam_width,
    std::vector<BeamState>& next_beam,
    std::vector<BackNode>& arena
) {
    next_beam.clear();
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const CandState& a, const CandState& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.total_score > b.total_score;
    });
    size_t unique_cnt = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i == 0 || cands[i].key != cands[i - 1].key) {
            cands[unique_cnt++] = cands[i];
        }
    }
    cands.resize(unique_cnt);

    const size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), cands.size());
    if (cands.size() > keep) {
        std::nth_element(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(keep),
            cands.end(),
            [](const CandState& a, const CandState& b) { return a.total_score > b.total_score; }
        );
        cands.resize(keep);
    }
    std::sort(cands.begin(), cands.end(), [](const CandState& a, const CandState& b) {
        return a.total_score > b.total_score;
    });

    next_beam.reserve(cands.size());
    for (const auto& c : cands) {
        const int32_t nidx = static_cast<int32_t>(arena.size());
        arena.push_back(BackNode{c.parent_node, c.p_rune, c.k_rune, c.event_flag});
        next_beam.push_back(BeamState{
            c.total_score,
            c.plain_score,
            c.key_score,
            c.ctx_p,
            c.ctx_k,
            c.trie_node,
            nidx,
        });
    }
}

void prune_sub_candidates(
    std::vector<SubCand>& cands,
    int beam_width,
    std::vector<SubBeamState>& out
) {
    out.clear();
    if (cands.empty()) return;

    std::sort(cands.begin(), cands.end(), [](const SubCand& a, const SubCand& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.total_score > b.total_score;
    });
    size_t unique_cnt = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        if (i == 0 || cands[i].key != cands[i - 1].key) {
            cands[unique_cnt++] = cands[i];
        }
    }
    cands.resize(unique_cnt);

    const size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), cands.size());
    if (cands.size() > keep) {
        std::nth_element(
            cands.begin(),
            cands.begin() + static_cast<std::ptrdiff_t>(keep),
            cands.end(),
            [](const SubCand& a, const SubCand& b) { return a.total_score > b.total_score; }
        );
        cands.resize(keep);
    }
    std::sort(cands.begin(), cands.end(), [](const SubCand& a, const SubCand& b) {
        return a.total_score > b.total_score;
    });

    out.reserve(cands.size());
    for (const auto& c : cands) {
        out.push_back(SubBeamState{
            c.total_score,
            c.plain_score,
            c.key_score,
            c.ctx_p,
            c.ctx_k,
            c.trie_node,
            c.node_idx,
            c.did_event,
        });
    }
}

inline int decode_impl(
    const int* cipher,
    int L,
    const int* word_ends,
    int mode,            // 0=none, 1=v_delete, 2=v_silent (mod 36)
    int sign,            // 0=sub, 1=add, 2=beaufort
    int beam_width,
    double keep_prob,
    double silent_prob,
    double silent_key_pen,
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
    const int32_t* trie_next,
    const int8_t* trie_is_word,
    const float* trie_bonus,
    int* out_plain,
    int* out_key,
    int* out_skips,
    double* out_scores
) {
    if (!cipher || L <= 0 || !un_lp1 || !un_lp2 || !un_lp3 || !un_lp4 ||
        !out_plain || !out_key || !out_skips || !out_scores) {
        return -1;
    }
    if (mode < 0 || mode > 2) return -5;
    if (sign < 0 || sign > 2) return -6;
    if (beam_width < 1) beam_width = 1;

    const bool use_spaces = (word_ends != nullptr && sp_lp1 != nullptr &&
                             sp_lp2 != nullptr && sp_lp3 != nullptr && sp_lp4 != nullptr);
    const bool use_trie = (use_spaces && trie_next != nullptr &&
                           trie_is_word != nullptr && trie_bonus != nullptr);

    FlatLM4 lm_sp{SP_VOCAB, sp_lp1, sp_lp2, sp_lp3, sp_lp4};
    FlatLM5 lm_un{{N_RUNES, un_lp1, un_lp2, un_lp3, un_lp4}, un_p4_to_row, un_row_lp5};

    const double clamped_keep = std::max(1e-6, std::min(0.999999, keep_prob));
    const double log_leak = std::log(clamped_keep);
    const double log_del = std::log(1.0 - clamped_keep);

    const double clamped_sil = std::max(1e-6, std::min(0.95, silent_prob));
    const double log_sil_step = std::log(clamped_sil);
    const double log_no_sil = std::log(1.0 - clamped_sil);

    // Precompute valid (p_sil, k_sil) pairs where enc(p_sil, k_sil, sign, 36) >= 29
    // Indexed by p_sil for fast top-K silent-step expansion.
    uint8_t sil_k_valid[N_RUNES][N_RUNES];
    std::memset(sil_k_valid, 0, sizeof(sil_k_valid));
    if (mode == 2) {
        for (int p = 0; p < N_RUNES; ++p) {
            for (int k = 0; k < N_RUNES; ++k) {
                if (encrypt_step_mod(p, k, sign, SILENT_MOD) >= N_RUNES) {
                    sil_k_valid[p][k] = 1;
                }
            }
        }
    }

    auto score_plain_step = [&](const LMContext& ctx_p, int32_t tnode, int p, bool is_wend,
                                LMContext& out_ctx, int32_t& out_tnode) -> double {
        out_ctx = ctx_p;
        double dp = use_spaces ? lm_sp.score(out_ctx, p) : lm_un.score(out_ctx, p);
        out_ctx.push(static_cast<uint8_t>(p));
        out_tnode = -1;
        if (use_trie) {
            if (tnode >= 0) {
                out_tnode = trie_next[static_cast<size_t>(tnode) * N_RUNES + static_cast<size_t>(p)];
                if (out_tnode < 0) {
                    dp -= 3.5;
                }
            }
            if (is_wend) {
                if (out_tnode >= 0 && trie_is_word[out_tnode]) {
                    dp += static_cast<double>(trie_bonus[out_tnode]);
                } else if (out_tnode >= 0) {
                    dp -= 3.5;
                } else {
                    dp -= 1.5;
                }
                out_tnode = 0;
            }
        }
        if (is_wend) {
            dp += lm_sp.score(out_ctx, SPACE_TOKEN);
            out_ctx.push(SPACE_TOKEN);
        }
        return dp;
    };

    std::vector<BackNode> arena;
    arena.reserve(static_cast<size_t>(L) * static_cast<size_t>(beam_width));

    std::vector<BeamState> beam(1);
    std::vector<BeamState> next_beam;
    std::vector<CandState> cands;
    cands.reserve(static_cast<size_t>(beam_width) * 32);

    std::vector<SubCand> sub_cands;
    std::vector<SubBeamState> sub_beam;
    if (mode == 1 || mode == 2) {
        sub_cands.reserve(static_cast<size_t>(beam_width) * 32);
        sub_beam.reserve(static_cast<size_t>(beam_width));
    }

    for (int i = 0; i < L; ++i) {
        const int c_cur = cipher[i];
        if (c_cur < 0 || c_cur >= N_RUNES) return -2;
        const bool is_wend = (use_spaces && word_ends[i] != 0);
        const bool is_doublet = (i > 0 && c_cur == cipher[i - 1]);

        cands.clear();

        if (mode == 0) {
            // Standard running-key mod 29 (no anti-doublet filter)
            for (const auto& st : beam) {
                for (int p = 0; p < N_RUNES; ++p) {
                    LMContext np;
                    int32_t nt = -1;
                    const double dp = score_plain_step(st.ctx_p, st.trie_node, p, is_wend, np, nt);
                    const int k = decrypt_key_rune_mod(c_cur, p, sign, N_RUNES);
                    LMContext nk = st.ctx_k;
                    const double dk = lm_un.score(nk, k);
                    nk.push(static_cast<uint8_t>(k));
                    cands.push_back(CandState{
                        make_beam_key(np, nk, nt, use_spaces),
                        st.total_score + dp + dk,
                        st.plain_score + dp,
                        st.key_score + dk,
                        np,
                        nk,
                        nt,
                        st.node_idx,
                        static_cast<uint8_t>(p),
                        static_cast<uint8_t>(k),
                        -1,
                    });
                }
            }
        } else if (mode == 1) {
            // V-DELETE (mod 29): optional deleted (p_del, k_del) producing c_prev
            if (i > 0) {
                const int c_prev = cipher[i - 1];
                sub_cands.clear();
                for (const auto& st : beam) {
                    sub_cands.push_back(SubCand{
                        (make_beam_key(st.ctx_p, st.ctx_k, st.trie_node, use_spaces) << 1) | 0ULL,
                        st.total_score,
                        st.plain_score,
                        st.key_score,
                        st.ctx_p,
                        st.ctx_k,
                        st.trie_node,
                        st.node_idx,
                        0,
                    });
                    for (int p_del = 0; p_del < N_RUNES; ++p_del) {
                        const int k_del = decrypt_key_rune_mod(c_prev, p_del, sign, N_RUNES);
                        LMContext np;
                        int32_t nt = -1;
                        const double dp = score_plain_step(st.ctx_p, st.trie_node, p_del, false, np, nt);
                        LMContext nk = st.ctx_k;
                        const double dk = lm_un.score(nk, k_del);
                        nk.push(static_cast<uint8_t>(k_del));
                        sub_cands.push_back(SubCand{
                            (make_beam_key(np, nk, nt, use_spaces) << 1) | 1ULL,
                            st.total_score + dp + dk + log_del,
                            st.plain_score + dp,
                            st.key_score + dk,
                            np,
                            nk,
                            nt,
                            st.node_idx,
                            1,
                        });
                    }
                }
                prune_sub_candidates(sub_cands, beam_width, sub_beam);
            } else {
                sub_beam.clear();
                for (const auto& st : beam) {
                    sub_beam.push_back(SubBeamState{
                        st.total_score, st.plain_score, st.key_score,
                        st.ctx_p, st.ctx_k, st.trie_node, st.node_idx, 0,
                    });
                }
            }

            const double leak_pen = is_doublet ? log_leak : 0.0;
            for (const auto& st : sub_beam) {
                for (int p = 0; p < N_RUNES; ++p) {
                    const int k = decrypt_key_rune_mod(c_cur, p, sign, N_RUNES);
                    LMContext np;
                    int32_t nt = -1;
                    const double dp = score_plain_step(st.ctx_p, st.trie_node, p, is_wend, np, nt);
                    LMContext nk = st.ctx_k;
                    const double dk = lm_un.score(nk, k);
                    nk.push(static_cast<uint8_t>(k));
                    cands.push_back(CandState{
                        make_beam_key(np, nk, nt, use_spaces),
                        st.total_score + dp + dk + leak_pen,
                        st.plain_score + dp,
                        st.key_score + dk,
                        np,
                        nk,
                        nt,
                        st.node_idx,
                        static_cast<uint8_t>(p),
                        static_cast<uint8_t>(k),
                        static_cast<int8_t>(st.did_event ? 1 : -1),
                    });
                }
            }
        } else {
            // V-SILENT (mod 36): c = enc(p, k, sign, 36); values 29..35 are silent.
            // Allow 0 or 1 silent (p_sil, k_sil) pair between consecutive emitted runes
            // (and handle key-advance on suppressed doublets cleanly).
            if (i > 0) {
                sub_cands.clear();
                const size_t sil_expand_limit = std::min<size_t>(beam.size(), static_cast<size_t>(std::max(32, beam_width / 2)));
                // Pre-rank top-K p_sil and k_sil per expanded state to keep latency tight.
                constexpr int TOP_P = 8;
                constexpr int TOP_K = 6;

                for (size_t bi = 0; bi < beam.size(); ++bi) {
                    const auto& st = beam[bi];
                    // Path 0: no silent step
                    sub_cands.push_back(SubCand{
                        (make_beam_key(st.ctx_p, st.ctx_k, st.trie_node, use_spaces) << 1) | 0ULL,
                        st.total_score + log_no_sil,
                        st.plain_score,
                        st.key_score,
                        st.ctx_p,
                        st.ctx_k,
                        st.trie_node,
                        st.node_idx,
                        0,
                    });

                    if (bi >= sil_expand_limit) continue;

                    // Rank p_sil by plain LM score
                    struct ScoredSym { float sc; int sym; };
                    ScoredSym p_rank[N_RUNES];
                    ScoredSym k_rank[N_RUNES];
                    for (int s = 0; s < N_RUNES; ++s) {
                        const float sp = use_spaces ? lm_sp.score(st.ctx_p, s) : lm_un.score(st.ctx_p, s);
                        p_rank[s] = ScoredSym{sp, s};
                        k_rank[s] = ScoredSym{lm_un.score(st.ctx_k, s), s};
                    }
                    std::partial_sort(
                        p_rank, p_rank + TOP_P, p_rank + N_RUNES,
                        [](const ScoredSym& a, const ScoredSym& b) { return a.sc > b.sc; }
                    );
                    std::sort(
                        k_rank, k_rank + N_RUNES,
                        [](const ScoredSym& a, const ScoredSym& b) { return a.sc > b.sc; }
                    );

                    for (int pi = 0; pi < TOP_P; ++pi) {
                        const int p_sil = p_rank[pi].sym;
                        LMContext np;
                        int32_t nt = -1;
                        const double dp = score_plain_step(st.ctx_p, st.trie_node, p_sil, false, np, nt);
                        int k_added = 0;
                        for (int ki = 0; ki < N_RUNES && k_added < TOP_K; ++ki) {
                            const int k_sil = k_rank[ki].sym;
                            if (!sil_k_valid[p_sil][k_sil]) continue;
                            LMContext nk = st.ctx_k;
                            const double dk = static_cast<double>(k_rank[ki].sc);
                            nk.push(static_cast<uint8_t>(k_sil));
                            sub_cands.push_back(SubCand{
                                (make_beam_key(np, nk, nt, use_spaces) << 1) | 1ULL,
                                st.total_score + dp + dk + log_sil_step,
                                st.plain_score + dp,
                                st.key_score + dk,
                                np,
                                nk,
                                nt,
                                st.node_idx,
                                1,
                            });
                            ++k_added;
                        }
                    }
                }
                prune_sub_candidates(sub_cands, beam_width, sub_beam);
            } else {
                sub_beam.clear();
                for (const auto& st : beam) {
                    sub_beam.push_back(SubBeamState{
                        st.total_score, st.plain_score, st.key_score,
                        st.ctx_p, st.ctx_k, st.trie_node, st.node_idx, 0,
                    });
                }
            }

            const double leak_pen = is_doublet ? log_leak : 0.0;
            for (const auto& st : sub_beam) {
                for (int p = 0; p < N_RUNES; ++p) {
                    const int k36 = decrypt_key_rune_mod(c_cur, p, sign, SILENT_MOD);
                    LMContext np;
                    int32_t nt = -1;
                    const double dp = score_plain_step(st.ctx_p, st.trie_node, p, is_wend, np, nt);
                    LMContext nk = st.ctx_k;
                    double dk = 0.0;
                    uint8_t k_store = 0;
                    if (k36 < N_RUNES) {
                        dk = static_cast<double>(lm_un.score(nk, k36));
                        nk.push(static_cast<uint8_t>(k36));
                        k_store = static_cast<uint8_t>(k36);
                    } else {
                        // k36 in 29..35 is outside the 29-rune natural-language alphabet.
                        dk = silent_key_pen;
                        k_store = static_cast<uint8_t>(k36);
                    }
                    cands.push_back(CandState{
                        make_beam_key(np, nk, nt, use_spaces),
                        st.total_score + dp + dk + leak_pen,
                        st.plain_score + dp,
                        st.key_score + dk,
                        np,
                        nk,
                        nt,
                        st.node_idx,
                        static_cast<uint8_t>(p),
                        k_store,
                        static_cast<int8_t>(st.did_event ? 2 : (k36 >= N_RUNES ? 3 : -1)),
                    });
                }
            }
        }

        prune_candidates(cands, beam_width, next_beam, arena);
        beam.swap(next_beam);
        if (beam.empty()) return -3;
    }

    const BeamState& best = beam[0];
    if (!std::isfinite(best.total_score) || !std::isfinite(best.plain_score) || !std::isfinite(best.key_score)) {
        return -7;
    }
    out_scores[0] = best.total_score;
    out_scores[1] = best.plain_score;
    out_scores[2] = best.key_score;

    int32_t cur = best.node_idx;
    for (int i = L - 1; i >= 0; --i) {
        if (cur < 0 || cur >= static_cast<int32_t>(arena.size())) return -4;
        const BackNode& bn = arena[cur];
        out_plain[i] = static_cast<int>(bn.p_rune);
        out_key[i] = static_cast<int>(bn.k_rune);
        out_skips[i] = static_cast<int>(bn.event_flag);
        cur = bn.parent;
    }
    return 0;
}

}  // namespace

extern "C" {

int cc_c23_multilang_decode(
    const int* cipher,
    int L,
    const int* word_ends,
    int mode,            // 0=none, 1=v_delete, 2=v_silent (mod 36)
    int sign,            // 0=sub, 1=add, 2=beaufort
    int beam_width,
    double keep_prob,
    double silent_prob,
    double silent_key_pen,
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
    const int32_t* trie_next,
    const int8_t* trie_is_word,
    const float* trie_bonus,
    int* out_plain,
    int* out_key,
    int* out_skips,
    double* out_scores
) {
    return decode_impl(
        cipher, L, word_ends, mode, sign, beam_width,
        keep_prob, silent_prob, silent_key_pen,
        sp_lp1, sp_lp2, sp_lp3, sp_lp4,
        un_lp1, un_lp2, un_lp3, un_lp4,
        un_p4_to_row, un_row_lp5,
        trie_next, trie_is_word, trie_bonus,
        out_plain, out_key, out_skips, out_scores
    );
}

int cc_c23_multilang_batch(
    const int* ciphers,    // packed [n_items * L]
    int n_items,
    int L,
    const int* word_ends_batch,  // packed [n_items * L] or nullptr
    int mode,
    int sign,
    int beam_width,
    double keep_prob,
    double silent_prob,
    double silent_key_pen,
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
    const int32_t* trie_next,
    const int8_t* trie_is_word,
    const float* trie_bonus,
    int* out_plain_batch,  // [n_items * L]
    int* out_key_batch,    // [n_items * L]
    int* out_skips_batch,  // [n_items * L]
    double* out_scores_batch // [n_items * 3]
) {
    if (!ciphers || n_items <= 0 || L <= 0 || !out_plain_batch || !out_key_batch ||
        !out_skips_batch || !out_scores_batch) {
        return -1;
    }
    int first_err = 0;
#pragma omp parallel for schedule(dynamic) if(n_items >= 2)
    for (int idx = 0; idx < n_items; ++idx) {
        const int* c_ptr = ciphers + static_cast<size_t>(idx) * static_cast<size_t>(L);
        const int* w_ptr = word_ends_batch
                               ? (word_ends_batch + static_cast<size_t>(idx) * static_cast<size_t>(L))
                               : nullptr;
        int* p_ptr = out_plain_batch + static_cast<size_t>(idx) * static_cast<size_t>(L);
        int* k_ptr = out_key_batch + static_cast<size_t>(idx) * static_cast<size_t>(L);
        int* s_ptr = out_skips_batch + static_cast<size_t>(idx) * static_cast<size_t>(L);
        double* sc_ptr = out_scores_batch + static_cast<size_t>(idx) * 3U;
        const int rc = decode_impl(
            c_ptr, L, w_ptr, mode, sign, beam_width,
            keep_prob, silent_prob, silent_key_pen,
            sp_lp1, sp_lp2, sp_lp3, sp_lp4,
            un_lp1, un_lp2, un_lp3, un_lp4,
            un_p4_to_row, un_row_lp5,
            trie_next, trie_is_word, trie_bonus,
            p_ptr, k_ptr, s_ptr, sc_ptr
        );
        if (rc != 0) {
#pragma omp critical
            {
                if (first_err == 0) first_err = rc;
            }
        }
    }
    return first_err;
}

}  // extern "C"

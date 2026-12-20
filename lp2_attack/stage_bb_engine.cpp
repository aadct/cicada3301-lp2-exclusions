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
constexpr double INV_29 = 1.0 / 29.0;

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int decrypt_rune(int c, int k, int mode) {
    if (mode == 0) { // sub: p = (c - k) mod 29
        int d = c - k;
        return d < 0 ? d + N_RUNES : d;
    } else if (mode == 1) { // add: p = (c + k) mod 29
        int s = c + k;
        return s >= N_RUNES ? s - N_RUNES : s;
    } else { // beaufort: p = (k - c) mod 29
        int d = k - c;
        return d < 0 ? d + N_RUNES : d;
    }
}

double compute_mi_lag(const int* arr, int n, int U, int lag,
                      std::vector<int>& joint,
                      std::vector<int>& marg_x,
                      std::vector<int>& marg_y) {
    if (n <= lag || U <= 0) return 0.0;
    const int pairs = n - lag;
    std::fill(joint.begin(), joint.end(), 0);
    std::fill(marg_x.begin(), marg_x.end(), 0);
    std::fill(marg_y.begin(), marg_y.end(), 0);
    for (int i = 0; i < pairs; ++i) {
        int x = arr[i];
        int y = arr[i + lag];
        joint[x * U + y] += 1;
        marg_x[x] += 1;
        marg_y[y] += 1;
    }
    const double inv_p = 1.0 / static_cast<double>(pairs);
    double mi = 0.0;
    for (int x = 0; x < U; ++x) {
        int cx = marg_x[x];
        if (cx == 0) continue;
        double px = cx * inv_p;
        const int* row = &joint[x * U];
        for (int y = 0; y < U; ++y) {
            int cxy = row[y];
            if (cxy == 0) continue;
            double pxy = cxy * inv_p;
            double py = marg_y[y] * inv_p;
            mi += pxy * std::log(pxy / (px * py));
        }
    }
    return mi;
}

struct BeamNode {
    double score;
    int s;
    uint16_t cnt[N_RUNES];
};

struct Cand {
    double score;
    int s;
    int parent_idx;
    int p;
};

struct BackPtr {
    int prev_idx;
    int s;
    int p;
};

struct BeamScratch {
    std::vector<double> log_cnt;
    std::vector<BeamNode> cur_beam;
    std::vector<BeamNode> nxt_beam;
    std::vector<Cand> cands;
    std::vector<BackPtr> bp;

    void ensure_log_cnt(int max_n, double alpha) {
        int needed = max_n + 8;
        if (static_cast<int>(log_cnt.size()) < needed) {
            int old_sz = static_cast<int>(log_cnt.size());
            log_cnt.resize(needed);
            for (int i = old_sz; i < needed; ++i) {
                log_cnt[i] = std::log(static_cast<double>(i) + alpha);
            }
        }
    }
};

void compute_hist_stats(const uint16_t* cnt, int n, double& out_ioc, double& out_chi2, double& out_z_raw) {
    if (n <= 1) {
        out_ioc = 0.0;
        out_chi2 = 0.0;
        out_z_raw = 0.0;
        return;
    }
    double e = static_cast<double>(n) / static_cast<double>(N_RUNES);
    double sum_pairs = 0.0;
    double chi2 = 0.0;
    for (int r = 0; r < N_RUNES; ++r) {
        double c = static_cast<double>(cnt[r]);
        sum_pairs += c * (c - 1.0);
        double diff = c - e;
        chi2 += (diff * diff) / e;
    }
    double denom_pairs = static_cast<double>(n) * static_cast<double>(n - 1);
    double ioc = sum_pairs / denom_pairs;
    double sd_ioc = std::sqrt(56.0 / (841.0 * denom_pairs));
    out_ioc = ioc;
    out_chi2 = chi2;
    out_z_raw = sd_ioc > 0.0 ? (ioc - INV_29) / sd_ioc : 0.0;
}

void run_orderfree_single(const int* cipher, int n, const int* key, int klen,
                          int mode, int max_step, int f_interrupter, int beam_w,
                          BeamScratch& scratch,
                          double& out_ioc, double& out_chi2, double& out_z_raw,
                          int& out_skips, int* out_decoded) {
    if (n <= 0 || klen <= 0) {
        out_ioc = 0.0;
        out_chi2 = 0.0;
        out_z_raw = 0.0;
        out_skips = 0;
        return;
    }
    if (max_step <= 1 && !f_interrupter) {
        uint16_t cnt[N_RUNES];
        std::memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < n; ++i) {
            int c = cipher[i] % N_RUNES;
            if (c < 0) c += N_RUNES;
            int k = key[i % klen] % N_RUNES;
            if (k < 0) k += N_RUNES;
            int p = decrypt_rune(c, k, mode);
            cnt[p] += 1;
            if (out_decoded) out_decoded[i] = p;
        }
        compute_hist_stats(cnt, n, out_ioc, out_chi2, out_z_raw);
        out_skips = 0;
        return;
    }

    const double alpha = 2.5;
    scratch.ensure_log_cnt(n, alpha);
    const double skip_pen = std::max(6.5, 0.55 * std::log(static_cast<double>(std::max(n, 2))) + 3.2);
    if (beam_w < 1) beam_w = 1;

    scratch.cur_beam.clear();
    BeamNode init_node{};
    init_node.score = 0.0;
    init_node.s = 0;
    std::memset(init_node.cnt, 0, sizeof(init_node.cnt));
    scratch.cur_beam.push_back(init_node);

    const bool need_bt = (out_decoded != nullptr);
    if (need_bt) {
        scratch.bp.resize(static_cast<size_t>(n) * static_cast<size_t>(beam_w));
    }

    for (int i = 0; i < n; ++i) {
        int c = cipher[i] % N_RUNES;
        if (c < 0) c += N_RUNES;
        const int step_min = (f_interrupter && c == 0) ? 0 : 1;
        const int step_max_i = (i == 0) ? 1 : max_step;

        scratch.cands.clear();
        const int cur_sz = static_cast<int>(scratch.cur_beam.size());
        for (int b = 0; b < cur_sz; ++b) {
            const BeamNode& node = scratch.cur_beam[b];
            for (int step = step_min; step <= step_max_i; ++step) {
                int ns = node.s + (step - 1);
                int p;
                double pen;
                if (f_interrupter && step == 0) {
                    p = 0;
                    pen = -0.5 * skip_pen;
                } else {
                    long long j = static_cast<long long>(i) + static_cast<long long>(ns);
                    int kidx = static_cast<int>(j % klen);
                    if (kidx < 0) kidx += klen;
                    int k = key[kidx] % N_RUNES;
                    if (k < 0) k += N_RUNES;
                    p = decrypt_rune(c, k, mode);
                    if (i == 0 || step == 1) {
                        pen = 0.0;
                    } else {
                        pen = -skip_pen * (1.0 + 0.35 * static_cast<double>(step - 2));
                    }
                }
                double nsc = node.score + scratch.log_cnt[node.cnt[p]] + pen;
                scratch.cands.push_back({nsc, ns, b, p});
            }
        }

        // Deduplicate by s keeping highest score per s
        std::sort(scratch.cands.begin(), scratch.cands.end(), [](const Cand& a, const Cand& b) {
            if (a.s != b.s) return a.s < b.s;
            return a.score > b.score;
        });
        int uniq_sz = 0;
        for (int idx = 0; idx < static_cast<int>(scratch.cands.size()); ++idx) {
            if (uniq_sz == 0 || scratch.cands[idx].s != scratch.cands[uniq_sz - 1].s) {
                scratch.cands[uniq_sz++] = scratch.cands[idx];
            }
        }
        scratch.cands.resize(uniq_sz);

        // Keep top beam_w by score
        int keep = std::min(beam_w, uniq_sz);
        std::partial_sort(scratch.cands.begin(), scratch.cands.begin() + keep, scratch.cands.end(),
                          [](const Cand& a, const Cand& b) {
                              return a.score > b.score;
                          });

        scratch.nxt_beam.resize(keep);
        for (int k_idx = 0; k_idx < keep; ++k_idx) {
            const Cand& cd = scratch.cands[k_idx];
            BeamNode& dst = scratch.nxt_beam[k_idx];
            dst = scratch.cur_beam[cd.parent_idx];
            dst.score = cd.score;
            dst.s = cd.s;
            dst.cnt[cd.p] += 1;
            if (need_bt) {
                scratch.bp[static_cast<size_t>(i) * static_cast<size_t>(beam_w) + k_idx] = {
                    cd.parent_idx, cd.s, cd.p};
            }
        }
        scratch.cur_beam.swap(scratch.nxt_beam);
    }

    const BeamNode& best = scratch.cur_beam[0];
    compute_hist_stats(best.cnt, n, out_ioc, out_chi2, out_z_raw);
    out_skips = best.s;

    if (need_bt) {
        int slot = 0;
        for (int i = n - 1; i >= 0; --i) {
            const BackPtr& b = scratch.bp[static_cast<size_t>(i) * static_cast<size_t>(beam_w) + slot];
            out_decoded[i] = b.p;
            slot = b.prev_idx;
        }
    }
}

} // namespace

extern "C" {

int word_length_mi_c(const int* lengths, int n, int n_perm, uint64_t seed, double* out_stats) {
    if (!lengths || !out_stats || n < 4 || n_perm <= 0) {
        if (out_stats) std::memset(out_stats, 0, sizeof(double) * 10);
        return -1;
    }

    // Coordinate-compress unique lengths to 0..U-1
    std::vector<int> uniq(lengths, lengths + n);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const int U = static_cast<int>(uniq.size());
    std::vector<int> base(n);
    for (int i = 0; i < n; ++i) {
        base[i] = static_cast<int>(
            std::lower_bound(uniq.begin(), uniq.end(), lengths[i]) - uniq.begin());
    }

    std::vector<int> j0(U * U), mx0(U), my0(U);
    double obs1 = compute_mi_lag(base.data(), n, U, 1, j0, mx0, my0);
    double obs2 = compute_mi_lag(base.data(), n, U, 2, j0, mx0, my0);

    double sum1 = 0.0, sumsq1 = 0.0;
    double sum2 = 0.0, sumsq2 = 0.0;
    int ge1 = 0, ge2 = 0;

    #pragma omp parallel reduction(+:sum1,sumsq1,sum2,sumsq2,ge1,ge2)
    {
        std::vector<int> perm = base;
        std::vector<int> j(U * U), mx(U), my(U);
        #pragma omp for schedule(static)
        for (int p = 0; p < n_perm; ++p) {
            std::copy(base.begin(), base.end(), perm.begin());
            uint64_t rng = seed ^ (static_cast<uint64_t>(p + 1) * 0x9e3779b97f4a7c15ULL);
            for (int i = n - 1; i > 0; --i) {
                rng = splitmix64(rng);
                int k = static_cast<int>(rng % static_cast<uint64_t>(i + 1));
                std::swap(perm[i], perm[k]);
            }
            double m1 = compute_mi_lag(perm.data(), n, U, 1, j, mx, my);
            double m2 = compute_mi_lag(perm.data(), n, U, 2, j, mx, my);
            sum1 += m1;
            sumsq1 += m1 * m1;
            sum2 += m2;
            sumsq2 += m2 * m2;
            if (m1 >= obs1) ge1 += 1;
            if (m2 >= obs2) ge2 += 1;
        }
    }

    double mean1 = sum1 / static_cast<double>(n_perm);
    double var1 = std::max(0.0, sumsq1 / static_cast<double>(n_perm) - mean1 * mean1);
    double sd1 = std::sqrt(var1);
    double z1 = sd1 > 1e-12 ? (obs1 - mean1) / sd1 : 0.0;
    double p1 = static_cast<double>(1 + ge1) / static_cast<double>(n_perm + 1);

    double mean2 = sum2 / static_cast<double>(n_perm);
    double var2 = std::max(0.0, sumsq2 / static_cast<double>(n_perm) - mean2 * mean2);
    double sd2 = std::sqrt(var2);
    double z2 = sd2 > 1e-12 ? (obs2 - mean2) / sd2 : 0.0;
    double p2 = static_cast<double>(1 + ge2) / static_cast<double>(n_perm + 1);

    out_stats[0] = obs1;
    out_stats[1] = mean1;
    out_stats[2] = sd1;
    out_stats[3] = z1;
    out_stats[4] = p1;
    out_stats[5] = obs2;
    out_stats[6] = mean2;
    out_stats[7] = sd2;
    out_stats[8] = z2;
    out_stats[9] = p2;
    return 0;
}

int score_orderfree_ioc_c(const int* cipher, int n, const int* key, int klen,
                          int mode, int max_step, int f_interrupter,
                          int beam_w, int n_null, uint64_t seed,
                          double* out_stats, int* out_decoded) {
    if (!cipher || !key || !out_stats || n <= 1 || klen <= 0) {
        if (out_stats) std::memset(out_stats, 0, sizeof(double) * 8);
        return -1;
    }

    BeamScratch scratch;
    double ioc = 0.0, chi2 = 0.0, z_raw = 0.0;
    int skips_est = 0;
    run_orderfree_single(cipher, n, key, klen, mode, max_step, f_interrupter,
                         beam_w, scratch, ioc, chi2, z_raw, skips_est, out_decoded);

    double denom_pairs = static_cast<double>(n) * static_cast<double>(n - 1);
    double sd_analytic = std::sqrt(56.0 / (841.0 * denom_pairs));
    double null_mean = INV_29;
    double null_sd = sd_analytic;
    double z_cal = z_raw;

    if (n_null > 0 && (max_step > 1 || f_interrupter)) {
        double sum_ioc = 0.0;
        double sumsq_ioc = 0.0;
        #pragma omp parallel reduction(+:sum_ioc,sumsq_ioc)
        {
            BeamScratch t_scratch;
            std::vector<int> rand_c(n);
            #pragma omp for schedule(static)
            for (int t = 0; t < n_null; ++t) {
                uint64_t rng = seed ^ (static_cast<uint64_t>(t + 1) * 0x9e3779b97f4a7c15ULL);
                for (int i = 0; i < n; ++i) {
                    rng = splitmix64(rng);
                    rand_c[i] = static_cast<int>(rng % N_RUNES);
                }
                double nioc = 0.0, nchi2 = 0.0, nz = 0.0;
                int nsk = 0;
                run_orderfree_single(rand_c.data(), n, key, klen, mode, max_step,
                                     f_interrupter, beam_w, t_scratch,
                                     nioc, nchi2, nz, nsk, nullptr);
                sum_ioc += nioc;
                sumsq_ioc += nioc * nioc;
            }
        }
        null_mean = sum_ioc / static_cast<double>(n_null);
        double var_null = std::max(0.0, sumsq_ioc / static_cast<double>(n_null) - null_mean * null_mean);
        null_sd = std::max(std::sqrt(var_null), sd_analytic);
        z_cal = (ioc - null_mean) / null_sd;
    }

    out_stats[0] = ioc;
    out_stats[1] = chi2;
    out_stats[2] = z_cal;
    out_stats[3] = z_raw;
    out_stats[4] = static_cast<double>(skips_est);
    out_stats[5] = null_mean;
    out_stats[6] = null_sd;
    out_stats[7] = std::erfc(std::max(0.0, z_cal) / std::sqrt(2.0)) * 0.5;
    return 0;
}

int sweep_orderfree_ioc_c(const int* cipher, int n,
                          const int* keys_flat, const int* key_offsets, const int* key_lens, int n_keys,
                          const int* modes, int n_modes,
                          const int* max_steps, int n_steps,
                          const int* f_ints, int n_f,
                          int beam_w,
                          double* out_ioc, double* out_z_raw, int* out_skips) {
    if (!cipher || !keys_flat || !key_offsets || !key_lens || n <= 1 || n_keys <= 0) return -1;
    const long long total = static_cast<long long>(n_keys) * n_modes * n_steps * n_f;

    #pragma omp parallel
    {
        BeamScratch scratch;
        #pragma omp for schedule(dynamic, 16)
        for (long long idx = 0; idx < total; ++idx) {
            long long rem = idx;
            int fi = static_cast<int>(rem % n_f); rem /= n_f;
            int si = static_cast<int>(rem % n_steps); rem /= n_steps;
            int mi = static_cast<int>(rem % n_modes); rem /= n_modes;
            int ki = static_cast<int>(rem);

            const int* kptr = keys_flat + key_offsets[ki];
            int klen = key_lens[ki];
            double ioc = 0.0, chi2 = 0.0, z_raw = 0.0;
            int skips = 0;
            run_orderfree_single(cipher, n, kptr, klen, modes[mi], max_steps[si],
                                 f_ints[fi], beam_w, scratch,
                                 ioc, chi2, z_raw, skips, nullptr);
            out_ioc[idx] = ioc;
            out_z_raw[idx] = z_raw;
            out_skips[idx] = skips;
        }
    }
    return 0;
}

int sweep_stream_offsets_c(const int* cipher, int n,
                           const int* stream, int stream_len,
                           const int* offsets, int n_offsets, int key_slice_len,
                           const int* modes, int n_modes,
                           const int* max_steps, int n_steps,
                           const int* f_ints, int n_f,
                           int beam_w,
                           double* out_ioc, double* out_z_raw, int* out_skips) {
    if (!cipher || !stream || !offsets || n <= 1 || n_offsets <= 0) return -1;
    const long long total = static_cast<long long>(n_offsets) * n_modes * n_steps * n_f;

    #pragma omp parallel
    {
        BeamScratch scratch;
        #pragma omp for schedule(dynamic, 16)
        for (long long idx = 0; idx < total; ++idx) {
            long long rem = idx;
            int fi = static_cast<int>(rem % n_f); rem /= n_f;
            int si = static_cast<int>(rem % n_steps); rem /= n_steps;
            int mi = static_cast<int>(rem % n_modes); rem /= n_modes;
            int oi = static_cast<int>(rem);

            int off = offsets[oi];
            int avail = stream_len - off;
            int klen = std::min(key_slice_len, avail);
            if (klen <= 0) {
                out_ioc[idx] = 0.0;
                out_z_raw[idx] = 0.0;
                out_skips[idx] = 0;
                continue;
            }
            const int* kptr = stream + off;
            double ioc = 0.0, chi2 = 0.0, z_raw = 0.0;
            int skips = 0;
            run_orderfree_single(cipher, n, kptr, klen, modes[mi], max_steps[si],
                                 f_ints[fi], beam_w, scratch,
                                 ioc, chi2, z_raw, skips, nullptr);
            out_ioc[idx] = ioc;
            out_z_raw[idx] = z_raw;
            out_skips[idx] = skips;
        }
    }
    return 0;
}

int score_lag_ioc_c(const int* seq, int n, int max_lag, double* out_stats) {
    if (!seq || !out_stats || n < 8 || max_lag < 1) return -1;
    int eff_max = std::min(max_lag, n - 2);
    double best_ioc = -1.0;
    double best_z = -1e9;
    int best_lag = 1;
    double lag1_ioc = 0.0;
    double lag1_z = 0.0;

    for (int lag = 1; lag <= eff_max; ++lag) {
        int pairs = n - lag;
        int matches = 0;
        for (int i = 0; i < pairs; ++i) {
            if (seq[i] == seq[i + lag]) matches += 1;
        }
        double ioc = static_cast<double>(matches) / static_cast<double>(pairs);
        double sd = std::sqrt(INV_29 * (1.0 - INV_29) / static_cast<double>(pairs));
        double z = (ioc - INV_29) / sd;
        if (lag == 1) {
            lag1_ioc = ioc;
            lag1_z = z;
        }
        if (z > best_z) {
            best_z = z;
            best_ioc = ioc;
            best_lag = lag;
        }
    }

    // Also compute periodic column-mean IoC for periods 2..min(40, n/4)
    double best_col_ioc = 0.0;
    double best_col_z = -1e9;
    int best_period = 2;
    int max_p = std::min(eff_max, n / 4);
    for (int period = 2; period <= max_p; ++period) {
        double sum_pairs = 0.0;
        double sum_denom = 0.0;
        for (int col = 0; col < period; ++col) {
            int cnt[N_RUNES];
            std::memset(cnt, 0, sizeof(cnt));
            int m = 0;
            for (int i = col; i < n; i += period) {
                int r = seq[i] % N_RUNES;
                if (r < 0) r += N_RUNES;
                cnt[r] += 1;
                m += 1;
            }
            if (m >= 2) {
                for (int r = 0; r < N_RUNES; ++r) {
                    sum_pairs += static_cast<double>(cnt[r]) * static_cast<double>(cnt[r] - 1);
                }
                sum_denom += static_cast<double>(m) * static_cast<double>(m - 1);
            }
        }
        if (sum_denom > 0.0) {
            double col_ioc = sum_pairs / sum_denom;
            double col_sd = std::sqrt(56.0 / (841.0 * sum_denom));
            double col_z = (col_ioc - INV_29) / col_sd;
            if (col_z > best_col_z) {
                best_col_z = col_z;
                best_col_ioc = col_ioc;
                best_period = period;
            }
        }
    }

    out_stats[0] = best_ioc;
    out_stats[1] = static_cast<double>(best_lag);
    out_stats[2] = best_z;
    out_stats[3] = lag1_ioc;
    out_stats[4] = lag1_z;
    out_stats[5] = best_col_ioc;
    out_stats[6] = static_cast<double>(best_period);
    out_stats[7] = best_col_z;
    return 0;
}

} // extern "C"

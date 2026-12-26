#include "cls_v2_salience.h"
#include "cls_v2_blake2b.h"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace cls_v2 {

namespace {

constexpr double kLn2 = 0.693147180559945309417;
constexpr float kLn2f = 0.693147180559945309417f;

bool is_exempt_boilerplate_kind(const std::string & kind) {
    return kind == "secret_assignment" || kind == "document_id";
}

bool is_demote_critical_kind(const std::string & kind) {
    return kind == "surprisal_span"
        || kind == "intrinsic_surprisal"
        || kind == "intrinsic_violation"
        || kind == "intrinsic_fork"
        || kind == "signature"
        || kind == "numeric_fact"
        || kind == "constant";
}

bool is_guard_or_sig_kind(const std::string & kind) {
    return kind == "auth_guard"
        || kind == "branch_predicate"
        || kind == "signature"
        || kind == "constraint_clause";
}

bool is_irreducible_kind(const std::string & kind) {
    return kind == "secret_assignment"
        || kind == "auth_guard"
        || kind == "constant"
        || kind == "document_id"
        || kind == "constraint_clause";
}

float vec_median(std::vector<float> vals) {
    if (vals.empty()) {
        return 0.0f;
    }
    const size_t n = vals.size();
    const size_t mid = n / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(mid), vals.end());
    float hi = vals[mid];
    if (n % 2 == 1) {
        return hi;
    }
    std::nth_element(vals.begin(), vals.begin() + static_cast<ptrdiff_t>(mid - 1), vals.begin() + static_cast<ptrdiff_t>(mid));
    return 0.5f * (vals[mid - 1] + hi);
}

// PyTorch-compatible linear interpolation quantile (0 <= q <= 1).
float vec_quantile(std::vector<float> vals, double q) {
    if (vals.empty()) {
        return 0.0f;
    }
    if (vals.size() == 1) {
        return vals[0];
    }
    std::sort(vals.begin(), vals.end());
    const double idx = q * static_cast<double>(vals.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return static_cast<float>(static_cast<double>(vals[lo]) * (1.0 - frac) + static_cast<double>(vals[hi]) * frac);
}

float shannon_h0_bytes(const uint8_t * data, size_t len) {
    if (len == 0) {
        return 0.0f;
    }
    std::array<uint32_t, 256> counts{};
    for (size_t i = 0; i < len; ++i) {
        counts[data[i]]++;
    }
    double h = 0.0;
    const double inv = 1.0 / static_cast<double>(len);
    for (uint32_t c : counts) {
        if (c > 0) {
            const double p = static_cast<double>(c) * inv;
            h -= p * std::log2(p);
        }
    }
    return static_cast<float>(h);
}

std::vector<float> sliding_window_sum(const std::vector<float> & vals, int window) {
    const int L = static_cast<int>(vals.size());
    std::vector<float> out(static_cast<size_t>(L), 0.0f);
    if (L == 0) {
        return out;
    }
    const int w = std::max(1, std::min(window, L));
    std::vector<float> csum(static_cast<size_t>(L + 1), 0.0f);
    for (int i = 0; i < L; ++i) {
        csum[static_cast<size_t>(i + 1)] = csum[static_cast<size_t>(i)] + vals[static_cast<size_t>(i)];
    }
    const int n_sums = L - w + 1;
    const int half_w = w / 2;
    for (int j = 0; j < n_sums; ++j) {
        out[static_cast<size_t>(half_w + j)] = csum[static_cast<size_t>(j + w)] - csum[static_cast<size_t>(j)];
    }
    for (int i = 0; i < half_w; ++i) {
        const int hi = std::min(L, i + (w - half_w));
        out[static_cast<size_t>(i)] = csum[static_cast<size_t>(hi)] - csum[0];
    }
    const int tail_start = half_w + n_sums;
    for (int i = tail_start; i < L; ++i) {
        const int lo = std::max(0, i - half_w);
        out[static_cast<size_t>(i)] = csum[static_cast<size_t>(L)] - csum[static_cast<size_t>(lo)];
    }
    return out;
}

bool is_real_sentence_end_at(const std::string & text, size_t p) {
    if (p >= text.size()) {
        return false;
    }
    const char ch = text[p];
    if (ch != '.' && ch != '!' && ch != '?') {
        return false;
    }
    // Must be followed by whitespace (never split inside 450.000,00, 1.250, 3.14, 12.3, self.foo, URLs).
    if (p + 1 >= text.size() || !std::isspace(static_cast<unsigned char>(text[p + 1]))) {
        return false;
    }
    if (ch == '.') {
        // Avoid splitting after numbered list / clause markers ("12. ") or single-letter abbreviations ("R. ").
        if (p > 0 && std::isdigit(static_cast<unsigned char>(text[p - 1]))) {
            return false;
        }
        if (p > 0 && std::isalpha(static_cast<unsigned char>(text[p - 1]))) {
            if (p == 1 || std::isspace(static_cast<unsigned char>(text[p - 2]))) {
                return false;
            }
        }
    }
    return true;
}

std::pair<int, int> adaptive_expand_span(
    int center,
    int core_half,
    const std::vector<uint8_t> & active_mask,
    const std::vector<uint8_t> & is_noise,
    const SalienceConfig & cfg,
    const std::vector<uint8_t> * ends_line = nullptr,
    const std::string * source_text = nullptr,
    const std::vector<size_t> * tok_char_starts = nullptr,
    const std::vector<size_t> * tok_char_ends = nullptr) {
    const int L = static_cast<int>(active_mask.size());
    const int max_w = cfg.max_span_tokens;
    const int bridge = cfg.expand_gap_bridge;

    // Optional newline-aware boundary clamping (prevents bleeding into adjacent boilerplate lines)
    int left_floor = 0;
    int right_ceil = L;
    if (ends_line != nullptr && static_cast<int>(ends_line->size()) == L && L > 0) {
        const int c = std::max(0, std::min(L - 1, center));
        // Nearest newline strictly before center -> line starts at prev_nl + 1
        int line_start = 0;
        for (int i = c - 1; i >= 0; --i) {
            if ((*ends_line)[static_cast<size_t>(i)]) {
                line_start = i + 1;
                break;
            }
        }
        // Nearest newline at or after center -> line ends at next_nl + 1
        int line_end = L;
        for (int i = c; i < L; ++i) {
            if ((*ends_line)[static_cast<size_t>(i)]) {
                line_end = i + 1;
                break;
            }
        }

        if (c - line_start >= 3) {
            left_floor = line_start;
        } else if (line_start > 0) {
            // Allow crossing at most 1 previous line for very short indented lines (e.g. `return False`)
            int prev_line_start = 0;
            for (int i = line_start - 2; i >= 0; --i) {
                if ((*ends_line)[static_cast<size_t>(i)]) {
                    prev_line_start = i + 1;
                    break;
                }
            }
            left_floor = std::max(prev_line_start, std::max(0, c - max_w / 3));
        }

        if (line_end - c >= 4 || (line_end - line_start) >= 12) {
            right_ceil = line_end;
        } else if (line_end < L) {
            int next_line_end = L;
            for (int i = line_end; i < L; ++i) {
                if ((*ends_line)[static_cast<size_t>(i)]) {
                    next_line_end = i + 1;
                    break;
                }
            }
            right_ceil = std::min(next_line_end, L);
        }
    }

    int t0 = std::max(left_floor, center - core_half);
    int t1 = std::min(right_ceil, center + core_half + 1);
    if (t1 <= t0) {
        t0 = std::max(left_floor, std::min(center, std::max(left_floor, right_ceil - 1)));
        t1 = std::min(right_ceil, t0 + 1);
    }

    const int max_right_first = std::max(core_half + 6, (max_w * 3) / 4);

    // Pass 1 (Right-safe first): guarantee trailing passkeys/values on the right are
    // NEVER starved by active boilerplate on the left.
    int gap = 0;
    int cursor = t1;
    int best_right = t1;
    while (cursor < right_ceil && (cursor - t0) < max_w && (cursor + 1 - center) <= max_right_first) {
        if (is_noise[static_cast<size_t>(cursor)]) {
            break;
        }
        if (active_mask[static_cast<size_t>(cursor)]) {
            best_right = cursor + 1;
            gap = 0;
        } else {
            ++gap;
            if (gap > bridge) {
                break;
            }
        }
        ++cursor;
    }
    t1 = best_right;

    // Pass 2 (Left with remaining budget, strictly >= left_floor)
    gap = 0;
    cursor = t0 - 1;
    int best_left = t0;
    while (cursor >= left_floor && (t1 - cursor) <= max_w) {
        if (is_noise[static_cast<size_t>(cursor)]) {
            break;
        }
        if (active_mask[static_cast<size_t>(cursor)]) {
            best_left = cursor;
            gap = 0;
        } else {
            ++gap;
            if (gap > bridge) {
                break;
            }
        }
        --cursor;
    }
    t0 = best_left;

    // Pass 3 (Second right pass if spare budget remains, strictly <= right_ceil)
    if ((t1 - t0) < max_w) {
        gap = 0;
        cursor = t1;
        while (cursor < right_ceil && (cursor - t0) < max_w) {
            if (is_noise[static_cast<size_t>(cursor)]) {
                break;
            }
            if (active_mask[static_cast<size_t>(cursor)]) {
                best_right = cursor + 1;
                gap = 0;
            } else {
                ++gap;
                if (gap > bridge) {
                    break;
                }
            }
            ++cursor;
        }
        t1 = best_right;
    }

    const int pad = cfg.context_pad_tokens;
    const bool right_hit_active = (t1 < right_ceil && !is_noise[static_cast<size_t>(t1)] && active_mask[static_cast<size_t>(t1)]);
    int pad_left = 0;
    int pad_right = 0;
    if (right_hit_active) {
        pad_right = std::min(pad, std::max(0, max_w - (t1 - t0)));
        pad_left = std::min(pad, std::max(0, max_w - (t1 - t0) - pad_right));
    } else {
        pad_left = std::min(pad, std::max(0, (max_w - (t1 - t0)) / 2));
        pad_right = std::min(pad, std::max(0, max_w - (t1 - t0) - pad_left));
    }
    t0 = std::max(left_floor, t0 - pad_left);
    t1 = std::min(right_ceil, t1 + pad_right);

    // Pass 4 (Left sentence/line completion without splitting numeric/monetary literals like R$ 450.000,00)
    if (source_text != nullptr && !source_text->empty()
        && tok_char_starts != nullptr && tok_char_ends != nullptr
        && static_cast<int>(tok_char_starts->size()) == L
        && static_cast<int>(tok_char_ends->size()) == L
        && t0 > left_floor && (t1 - t0) < max_w) {
        const size_t tlen = source_text->size();
        while (t0 > left_floor && (t1 - t0) < max_w && !is_noise[static_cast<size_t>(t0 - 1)]) {
            const int prev = t0 - 1;
            const size_t b0 = std::min(tlen, (*tok_char_starts)[static_cast<size_t>(prev)]);
            const size_t b1 = std::min(tlen, (*tok_char_ends)[static_cast<size_t>(prev)]);
            bool hits_sent_end = false;
            for (size_t p = b0; p < b1; ++p) {
                if (is_real_sentence_end_at(*source_text, p)) {
                    hits_sent_end = true;
                    break;
                }
            }
            if (hits_sent_end) {
                break;
            }
            --t0;
        }
    }

    while (t0 < t1 && is_noise[static_cast<size_t>(t0)]) {
        ++t0;
    }
    while (t1 > t0 && is_noise[static_cast<size_t>(t1 - 1)]) {
        --t1;
    }
    return {t0, t1};
}

std::vector<CandidateSpan> merge_and_dedup_spans(
    std::vector<CandidateSpan> spans,
    const std::vector<int32_t> & tok_list,
    const SalienceConfig & cfg) {
    if (spans.empty()) {
        return spans;
    }
    std::sort(spans.begin(), spans.end(), [](const CandidateSpan & a, const CandidateSpan & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.start_tok < b.start_tok;
    });

    std::vector<CandidateSpan> kept;
    kept.reserve(spans.size());

    for (const auto & cur : spans) {
        bool merged_into_existing = false;
        for (auto & ex : kept) {
            const int inter = std::min(cur.end_tok, ex.end_tok) - std::max(cur.start_tok, ex.start_tok);
            const int min_len = std::max(1, std::min(cur.end_tok - cur.start_tok, ex.end_tok - ex.start_tok));
            const bool is_heavy_overlap = inter > 0 && (static_cast<float>(inter) / static_cast<float>(min_len)) >= cfg.dedup_overlap_ratio;
            const bool is_adjacent = cur.start_tok <= ex.end_tok + cfg.merge_adjacent_gap
                                  && ex.start_tok <= cur.end_tok + cfg.merge_adjacent_gap;

            if (is_heavy_overlap || is_adjacent) {
                const int new_start = std::min(ex.start_tok, cur.start_tok);
                const int new_end = std::max(ex.end_tok, cur.end_tok);
                const float multi_axis_bonus = (cur.kind != ex.kind) ? 14.0f : 0.0f;
                if ((new_end - new_start) <= cfg.max_merge_tokens) {
                    ex.start_tok = new_start;
                    ex.end_tok = new_end;
                    ex.score += multi_axis_bonus;
                    ex.excess_bits = std::max(ex.excess_bits, cur.excess_bits);
                    ex.symbol = canonical_span_symbol(tok_list, new_start, new_end, ex.kind);
                    ex.is_critical = ex.is_critical || cur.is_critical;
                    merged_into_existing = true;
                    break;
                } else if (is_heavy_overlap) {
                    ex.score += multi_axis_bonus;
                    ex.excess_bits = std::max(ex.excess_bits, cur.excess_bits);
                    ex.is_critical = ex.is_critical || cur.is_critical;
                    merged_into_existing = true;
                    break;
                }
            }
        }
        if (!merged_into_existing) {
            kept.push_back(cur);
        }
    }
    return kept;
}

void reduce_single_row(
    const float * row,
    int n_vocab,
    int32_t target_id,
    PerTokenRawSalience & dst,
    const SalienceConfig & cfg) {
    if (n_vocab <= 0) {
        dst = {};
        return;
    }

    // Pass 1: find max logit for numerical stability
    float max_z = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < n_vocab; ++v) {
        const float z = row[v];
        if (z > max_z) {
            max_z = z;
        }
    }

    // Pass 2: sum exp(z - max_z), weighted sum z*exp(z - max_z) for exact entropy,
    // and track top-K logits (monotone with probability, avoiding per-elem exp comparisons!).
    const int k = std::max(2, std::min(std::min(cfg.topk, 8), n_vocab));
    std::array<float, 8> top_z;
    top_z.fill(-std::numeric_limits<float>::infinity());
    float top_min_z = -std::numeric_limits<float>::infinity();

    double sum_exp = 0.0;
    double sum_z_exp = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        const float z = row[v];
        const float dz = z - max_z;
        const float e = std::exp(dz);
        sum_exp += static_cast<double>(e);
        sum_z_exp += static_cast<double>(dz) * static_cast<double>(e);

        if (z > top_min_z) {
            int pos = k - 1;
            while (pos > 0 && z > top_z[static_cast<size_t>(pos - 1)]) {
                top_z[static_cast<size_t>(pos)] = top_z[static_cast<size_t>(pos - 1)];
                --pos;
            }
            top_z[static_cast<size_t>(pos)] = z;
            top_min_z = top_z[static_cast<size_t>(k - 1)];
        }
    }

    const double log_z = std::log(std::max(sum_exp, 1e-30));
    const double mean_dz = sum_z_exp / std::max(sum_exp, 1e-30);
    // H(P) = log(sum exp(dz)) - E[dz] in nats
    const double ent_nats = std::max(0.0, log_z - mean_dz);
    const float ent_bits = static_cast<float>(ent_nats / kLn2);

    const int tg = std::max(0, std::min(n_vocab - 1, static_cast<int>(target_id)));
    const double surp_nats = std::max(0.0, log_z - static_cast<double>(row[tg] - max_z));
    const float surp_bits = static_cast<float>(surp_nats / kLn2);

    // Top-K probabilities
    std::array<float, 8> top_p{};
    const double inv_sum = 1.0 / std::max(sum_exp, 1e-30);
    for (int i = 0; i < k; ++i) {
        top_p[static_cast<size_t>(i)] = static_cast<float>(std::exp(static_cast<double>(top_z[static_cast<size_t>(i)] - max_z)) * inv_sum);
    }

    const float p1 = top_p[0];
    const float p2 = top_p[1];
    const float m2 = std::max(0.0f, std::min(1.0f, p1 + p2));
    float mk = 0.0f;
    for (int i = 0; i < k; ++i) {
        mk += top_p[static_cast<size_t>(i)];
    }
    mk = std::max(0.0f, std::min(1.0f, mk));

    // Bimodal fork: F_bi = M_2^alpha * h_2(p_2 / M_2)
    float f_bi = 0.0f;
    if (p2 > 1e-6f) {
        const float q2 = std::max(1e-7f, std::min(1.0f - 1e-7f, p2 / std::max(m2, 1e-9f)));
        const float h2 = -(q2 * std::log2(q2) + (1.0f - q2) * std::log2(1.0f - q2));
        f_bi = std::pow(m2, cfg.bimodal_power) * h2;
    }

    // Oligomodal K-way fork: F_oligo = M_K^beta * H(topK / M_K) / log2(K)
    float f_ol = f_bi;
    if (k > 2) {
        const float mk_safe = std::max(mk, 1e-9f);
        float hk = 0.0f;
        for (int i = 0; i < k; ++i) {
            const float q = std::max(1e-9f, top_p[static_cast<size_t>(i)] / mk_safe);
            hk -= q * std::log2(q);
        }
        const float hk_norm = std::max(0.0f, hk) / std::log2(static_cast<float>(k));
        f_ol = std::pow(mk, cfg.oligomodal_power) * hk_norm;
    }

    float raw_fork = std::max(f_bi, f_ol);
    if (!(ent_bits <= cfg.fork_max_entropy_bits && p2 >= cfg.fork_min_p2)) {
        raw_fork = 0.0f;
    }

    const float excess_s = std::max(0.0f, surp_bits - cfg.violation_min_surprisal);
    const float raw_viol = excess_s / std::max(ent_bits, cfg.violation_entropy_floor);

    dst.surprisal_bits = surp_bits;
    dst.entropy_bits = ent_bits;
    dst.top2_mass = m2;
    dst.topk_mass = mk;
    dst.bimodal_fork = f_bi;
    dst.oligomodal_fork = f_ol;
    dst.raw_fork_score = raw_fork;
    dst.raw_violation_ratio = raw_viol;
}

} // namespace

void reduce_logits_microbatch(
    const float * logits,
    int n_rows,
    int n_vocab,
    const int32_t * target_ids,
    PerTokenRawSalience * out,
    const SalienceConfig & cfg,
    int n_threads) {
    if (n_rows <= 0 || n_vocab <= 0 || logits == nullptr || target_ids == nullptr || out == nullptr) {
        return;
    }
    const int workers = std::max(1, std::min(n_threads, n_rows));
    if (workers <= 1 || n_rows < 4) {
        for (int r = 0; r < n_rows; ++r) {
            reduce_single_row(logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab), n_vocab, target_ids[r], out[r], cfg);
        }
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));
    const int chunk = (n_rows + workers - 1) / workers;
    for (int t = 0; t < workers; ++t) {
        const int r0 = t * chunk;
        const int r1 = std::min(n_rows, r0 + chunk);
        if (r0 >= r1) {
            break;
        }
        threads.emplace_back([=]() {
            for (int r = r0; r < r1; ++r) {
                reduce_single_row(logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab), n_vocab, target_ids[r], out[r], cfg);
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
}

std::vector<float> compute_empirical_bpb(
    const std::vector<int32_t> & tok_list,
    const std::string & source_bytes,
    int block_size) {
    const int L = static_cast<int>(tok_list.size());
    std::vector<float> emp_bpb(static_cast<size_t>(L), 0.0f);
    if (L == 0) {
        return emp_bpb;
    }
    const int bs = std::max(16, block_size);

    if (!source_bytes.empty()) {
        const size_t raw_len = source_bytes.size();
        const int n_blocks = static_cast<int>((raw_len + static_cast<size_t>(bs) - 1) / static_cast<size_t>(bs));
        std::vector<float> blk_rates(static_cast<size_t>(n_blocks), 0.0f);
        std::vector<Bytef> zbuf(static_cast<size_t>(compressBound(static_cast<uLong>(bs))));

        for (int bi = 0; bi < n_blocks; ++bi) {
            size_t b0 = static_cast<size_t>(bi) * static_cast<size_t>(bs);
            size_t b1 = std::min(raw_len, b0 + static_cast<size_t>(bs));
            size_t c_len = b1 - b0;
            const uint8_t * ptr = reinterpret_cast<const uint8_t *>(source_bytes.data()) + b0;
            if (c_len < static_cast<size_t>(bs) && raw_len >= static_cast<size_t>(bs)) {
                ptr = reinterpret_cast<const uint8_t *>(source_bytes.data()) + (raw_len - static_cast<size_t>(bs));
                c_len = static_cast<size_t>(bs);
            }
            if (c_len < 16) {
                blk_rates[static_cast<size_t>(bi)] = 3.0f;
                continue;
            }
            uLongf dst_len = static_cast<uLongf>(zbuf.size());
            int zrc = compress2(zbuf.data(), &dst_len, ptr, static_cast<uLong>(c_len), Z_BEST_SPEED);
            float bpb = 8.0f;
            if (zrc == Z_OK) {
                const double comp_len = std::max(1.0, static_cast<double>(dst_len) - 11.0);
                bpb = static_cast<float>(8.0 * comp_len / static_cast<double>(c_len));
            }
            bpb = std::min(bpb, shannon_h0_bytes(ptr, c_len));
            blk_rates[static_cast<size_t>(bi)] = std::min(8.0f, std::max(0.2f, bpb));
        }

        const double scale = static_cast<double>(raw_len) / static_cast<double>(L);
        for (int bi = 0; bi < n_blocks; ++bi) {
            int t0 = static_cast<int>(std::llround(static_cast<double>(bi * bs) / scale));
            int t1 = std::min(L, static_cast<int>(std::llround(static_cast<double>((bi + 1) * bs) / scale)));
            t0 = std::max(0, std::min(L, t0));
            for (int t = t0; t < t1; ++t) {
                emp_bpb[static_cast<size_t>(t)] = blk_rates[static_cast<size_t>(bi)];
            }
        }
        return emp_bpb;
    }

    // Pure token-ID fallback
    const int n_blocks = std::max(1, (L + bs - 1) / bs);
    for (int bi = 0; bi < n_blocks; ++bi) {
        int t0 = bi * bs;
        int t1 = std::min(L, t0 + bs);
        int w0 = (t1 - t0 < bs && L >= bs) ? (L - bs) : t0;
        std::unordered_set<int32_t> uniq;
        for (int t = w0; t < t1; ++t) {
            uniq.insert(tok_list[static_cast<size_t>(t)]);
        }
        const float uniq_ratio = static_cast<float>(uniq.size()) / static_cast<float>(std::max(1, t1 - w0));
        const float bpb = 1.5f + 6.5f * uniq_ratio * uniq_ratio;
        for (int t = t0; t < t1; ++t) {
            emp_bpb[static_cast<size_t>(t)] = bpb;
        }
    }
    return emp_bpb;
}

std::vector<float> compute_flanking_ambient(
    const std::vector<float> & rate_per_tok,
    int flank_inner,
    int flank_outer) {
    const int L = static_cast<int>(rate_per_tok.size());
    std::vector<float> out(static_cast<size_t>(L), 0.0f);
    if (L == 0) {
        return out;
    }
    const float global_med = vec_median(rate_per_tok);
    if (L < 2 * flank_inner) {
        std::fill(out.begin(), out.end(), global_med);
        return out;
    }
    std::vector<float> csum(static_cast<size_t>(L + 1), 0.0f);
    for (int i = 0; i < L; ++i) {
        csum[static_cast<size_t>(i + 1)] = csum[static_cast<size_t>(i)] + rate_per_tok[static_cast<size_t>(i)];
    }
    const float inf = std::numeric_limits<float>::infinity();
    for (int i = 0; i < L; ++i) {
        const int l_lo = std::max(0, std::min(L, i - flank_outer));
        const int l_hi = std::max(0, std::min(L, i - flank_inner));
        const int l_cnt = l_hi - l_lo;
        const float l_mean = (l_cnt >= 8) ? (csum[static_cast<size_t>(l_hi)] - csum[static_cast<size_t>(l_lo)]) / static_cast<float>(l_cnt) : inf;

        const int r_lo = std::max(0, std::min(L, i + flank_inner + 1));
        const int r_hi = std::max(0, std::min(L, i + flank_outer + 1));
        const int r_cnt = r_hi - r_lo;
        const float r_mean = (r_cnt >= 8) ? (csum[static_cast<size_t>(r_hi)] - csum[static_cast<size_t>(r_lo)]) / static_cast<float>(r_cnt) : inf;

        const float m = std::min(l_mean, r_mean);
        out[static_cast<size_t>(i)] = std::isfinite(m) ? m : global_med;
    }
    return out;
}

TokenSalienceSignals build_salience_signals(
    const std::vector<PerTokenRawSalience> & raw,
    const std::vector<int32_t> & tok_list,
    const std::string & source_bytes,
    int vocab_size,
    const SalienceConfig & cfg) {
    const int L = static_cast<int>(raw.size());
    TokenSalienceSignals sig;
    sig.surprisal_bits.resize(static_cast<size_t>(L));
    sig.entropy_bits.resize(static_cast<size_t>(L));
    sig.top2_mass.resize(static_cast<size_t>(L));
    sig.topk_mass.resize(static_cast<size_t>(L));
    sig.bimodal_fork.resize(static_cast<size_t>(L));
    sig.oligomodal_fork.resize(static_cast<size_t>(L));
    sig.fork_score.resize(static_cast<size_t>(L), 0.0f);
    sig.violation_ratio.resize(static_cast<size_t>(L), 0.0f);
    sig.excess_spike_bits.resize(static_cast<size_t>(L), 0.0f);
    sig.is_noise.resize(static_cast<size_t>(L), 0u);

    if (L == 0) {
        return sig;
    }

    double sum_surp = 0.0;
    for (int i = 0; i < L; ++i) {
        const size_t idx = static_cast<size_t>(i);
        sig.surprisal_bits[idx] = raw[idx].surprisal_bits;
        sig.entropy_bits[idx] = raw[idx].entropy_bits;
        sig.top2_mass[idx] = raw[idx].top2_mass;
        sig.topk_mass[idx] = raw[idx].topk_mass;
        sig.bimodal_fork[idx] = raw[idx].bimodal_fork;
        sig.oligomodal_fork[idx] = raw[idx].oligomodal_fork;
        sum_surp += static_cast<double>(raw[idx].surprisal_bits);
    }

    float bytes_per_tok = 1.0f;
    if (!source_bytes.empty()) {
        bytes_per_tok = std::max(1.0f, static_cast<float>(source_bytes.size()) / static_cast<float>(L));
    }
    const float max_ent = std::log2(static_cast<float>(std::max(2, vocab_size)));
    const float mean_surp_bpb = static_cast<float>(sum_surp / static_cast<double>(L)) / bytes_per_tok;
    sig.is_calibrated = (max_ent > 0.0f) && (mean_surp_bpb < cfg.calibration_entropy_ratio * max_ent);

    std::vector<float> model_bpb(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        model_bpb[static_cast<size_t>(i)] = sig.surprisal_bits[static_cast<size_t>(i)] / bytes_per_tok;
    }
    std::vector<float> emp_bpb = compute_empirical_bpb(tok_list, source_bytes, cfg.emp_block_size);
    std::vector<float> eff_amb_in(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        eff_amb_in[static_cast<size_t>(i)] = std::min(model_bpb[static_cast<size_t>(i)], emp_bpb[static_cast<size_t>(i)]);
    }

    sig.ambient_bpb = compute_flanking_ambient(eff_amb_in, cfg.flank_inner, cfg.flank_outer);

    int noise_cnt = 0;
    for (int i = 0; i < L; ++i) {
        if (sig.ambient_bpb[static_cast<size_t>(i)] > cfg.tau_noise_bpb) {
            sig.is_noise[static_cast<size_t>(i)] = 1u;
            ++noise_cnt;
        }
    }
    // Snap sustained noise boundaries cleanly on contiguous high-rate tokens
    if (noise_cnt > 0 && L > 1) {
        for (int i = 1; i < L; ++i) {
            if (sig.is_noise[static_cast<size_t>(i - 1)] && model_bpb[static_cast<size_t>(i)] >= cfg.tau_noise_bpb) {
                sig.is_noise[static_cast<size_t>(i)] = 1u;
            }
        }
        for (int i = L - 2; i >= 0; --i) {
            if (sig.is_noise[static_cast<size_t>(i + 1)] && model_bpb[static_cast<size_t>(i)] >= cfg.tau_noise_bpb) {
                sig.is_noise[static_cast<size_t>(i)] = 1u;
            }
        }
    }

    std::vector<float> non_noise_surp;
    non_noise_surp.reserve(static_cast<size_t>(L));
    noise_cnt = 0;
    for (int i = 0; i < L; ++i) {
        if (sig.is_noise[static_cast<size_t>(i)]) {
            ++noise_cnt;
        } else {
            non_noise_surp.push_back(sig.surprisal_bits[static_cast<size_t>(i)]);
        }
    }
    sig.noise_shed_ratio = static_cast<float>(noise_cnt) / static_cast<float>(L);

    float baseline_cap = std::numeric_limits<float>::infinity();
    if (cfg.use_cold_start_safe_ambient && !non_noise_surp.empty()) {
        const float global_med = vec_median(non_noise_surp);
        baseline_cap = std::max(cfg.cold_start_floor_bits, cfg.cold_start_median_scale * global_med + 0.5f);
    }

    for (int i = 0; i < L; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (sig.is_noise[idx]) {
            sig.excess_spike_bits[idx] = 0.0f;
            sig.fork_score[idx] = 0.0f;
            sig.violation_ratio[idx] = 0.0f;
        } else {
            const float amb_bits = sig.ambient_bpb[idx] * bytes_per_tok;
            const float surp_base = cfg.use_cold_start_safe_ambient ? std::min(amb_bits, baseline_cap) : amb_bits;
            sig.excess_spike_bits[idx] = std::max(0.0f, sig.surprisal_bits[idx] - surp_base);
            if (sig.is_calibrated) {
                sig.fork_score[idx] = raw[idx].raw_fork_score;
                sig.violation_ratio[idx] = raw[idx].raw_violation_ratio;
            }
        }
    }

    sig.macro_excess_bits = sliding_window_sum(sig.excess_spike_bits, cfg.macro_window);
    sig.micro_excess_bits = sliding_window_sum(sig.excess_spike_bits, cfg.micro_window);
    return sig;
}

std::string canonical_span_symbol(
    const std::vector<int32_t> & tok_list,
    int start_tok,
    int end_tok,
    const std::string & channel) {
    if (!tok_list.empty() && end_tok > start_tok) {
        const int s = std::max(0, start_tok);
        const int e = std::min(static_cast<int>(tok_list.size()), end_tok);
        std::vector<uint8_t> payload(static_cast<size_t>(e - s) * 4u);
        for (int i = s; i < e; ++i) {
            const uint32_t v = static_cast<uint32_t>(tok_list[static_cast<size_t>(i)]);
            const size_t off = static_cast<size_t>(i - s) * 4u;
            payload[off + 0] = static_cast<uint8_t>(v);
            payload[off + 1] = static_cast<uint8_t>(v >> 8);
            payload[off + 2] = static_cast<uint8_t>(v >> 16);
            payload[off + 3] = static_cast<uint8_t>(v >> 24);
        }
        return channel + ":" + blake2b_hex(payload.data(), payload.size(), 6);
    }
    return channel + "@" + std::to_string(start_tok) + ":" + std::to_string(end_tok);
}

std::string normalize_line_skeleton(const std::string & line) {
    size_t start = 0;
    while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) {
        ++start;
    }
    size_t end = line.size();
    while (end > start && std::isspace(static_cast<unsigned char>(line[end - 1]))) {
        --end;
    }
    if (start >= end) {
        return "";
    }
    std::string out;
    out.reserve(end - start);
    bool in_space = false;
    bool in_digit = false;
    for (size_t i = start; i < end; ++i) {
        unsigned char c = static_cast<unsigned char>(line[i]);
        if (std::isspace(c)) {
            in_digit = false;
            if (!in_space) {
                out.push_back(' ');
                in_space = true;
            }
        } else if (c >= '0' && c <= '9') {
            in_space = false;
            if (!in_digit) {
                out.push_back('#');
                in_digit = true;
            }
        } else {
            in_space = false;
            in_digit = false;
            out.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return out;
}

LineSkeletonTable build_line_skeleton_table(const std::string & text, int min_skel_len) {
    LineSkeletonTable tbl;
    std::unordered_map<std::string, int> freqs;
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t nl = text.find('\n', pos);
        size_t e = (nl == std::string::npos) ? n : (nl + 1);
        std::string skel = normalize_line_skeleton(text.substr(pos, e - pos));
        tbl.starts.push_back(pos);
        tbl.ends.push_back(e);
        if (static_cast<int>(skel.size()) >= min_skel_len) {
            freqs[skel] += 1;
        }
        tbl.skels.push_back(std::move(skel));
        pos = e;
    }
    tbl.line_freqs.resize(tbl.skels.size(), 1);
    for (size_t i = 0; i < tbl.skels.size(); ++i) {
        if (static_cast<int>(tbl.skels[i].size()) >= min_skel_len) {
            auto it = freqs.find(tbl.skels[i]);
            if (it != freqs.end()) {
                tbl.line_freqs[i] = it->second;
            }
        }
    }
    return tbl;
}

std::vector<CandidateSpan> coalesce_structural_spans(
    std::vector<CandidateSpan> spans,
    int max_merged_tokens,
    int max_gap) {
    if (spans.size() <= 1) {
        return spans;
    }
    std::sort(spans.begin(), spans.end(), [](const CandidateSpan & a, const CandidateSpan & b) {
        if (a.start_tok != b.start_tok) {
            return a.start_tok < b.start_tok;
        }
        return a.end_tok < b.end_tok;
    });

    std::vector<CandidateSpan> merged;
    merged.reserve(spans.size());
    for (const auto & cur : spans) {
        if (merged.empty()) {
            merged.push_back(cur);
            continue;
        }
        CandidateSpan & prev = merged.back();
        const bool can_merge = !is_exempt_boilerplate_kind(cur.kind)
                            && !is_exempt_boilerplate_kind(prev.kind)
                            && cur.start_tok <= prev.end_tok + max_gap
                            && (std::max(prev.end_tok, cur.end_tok) - prev.start_tok) <= max_merged_tokens;
        if (!can_merge) {
            merged.push_back(cur);
            continue;
        }
        const int r_prev = is_guard_or_sig_kind(prev.kind) ? 1 : 0;
        const int r_cur = is_guard_or_sig_kind(cur.kind) ? 1 : 0;
        const bool cur_wins = (r_cur > r_prev) || (r_cur == r_prev && cur.score > prev.score);
        if (cur_wins) {
            prev.symbol = cur.symbol;
            prev.kind = cur.kind;
        }
        prev.end_tok = std::max(prev.end_tok, cur.end_tok);
        prev.score = std::max(prev.score, cur.score);
        prev.excess_bits = std::max(prev.excess_bits, cur.excess_bits);
        prev.is_critical = prev.is_critical || cur.is_critical;
    }
    return merged;
}

std::vector<CandidateSpan> demote_template_boilerplate(
    std::vector<CandidateSpan> candidates,
    const std::string & text,
    const std::vector<int32_t> & tok_list,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends,
    int min_skel_len,
    int max_candidates) {
    if (candidates.empty()) {
        return candidates;
    }
    const int L = static_cast<int>(tok_list.size());
    const bool use_text = !text.empty() && L > 0;
    const size_t txt_len = text.size();
    const double scale = (use_text && L > 0) ? (static_cast<double>(txt_len) / static_cast<double>(L)) : 1.0;

    LineSkeletonTable tbl;
    if (use_text) {
        tbl = build_line_skeleton_table(text, min_skel_len);
    }

    auto span_char_bounds = [&](int t0, int t1) -> std::pair<size_t, size_t> {
        if (tok_char_starts && tok_char_ends
            && static_cast<int>(tok_char_starts->size()) == L
            && static_cast<int>(tok_char_ends->size()) == L) {
            const int i0 = std::max(0, std::min(L - 1, t0));
            const int i1 = std::max(0, std::min(L - 1, t1 - 1));
            const size_t c0 = std::min(txt_len, (*tok_char_starts)[static_cast<size_t>(i0)]);
            const size_t c1 = std::max(c0, std::min(txt_len, (*tok_char_ends)[static_cast<size_t>(i1)]));
            return {c0, c1};
        }
        const size_t c0 = std::min(txt_len, static_cast<size_t>(std::max(0.0, std::floor(static_cast<double>(t0) * scale))));
        const size_t c1 = std::max(c0, std::min(txt_len, static_cast<size_t>(std::ceil(static_cast<double>(t1) * scale))));
        return {c0, c1};
    };

    for (auto & cand : candidates) {
        if (is_exempt_boilerplate_kind(cand.kind)) {
            continue;
        }
        int rep_freq = 1;
        if (use_text && !tbl.ends.empty()) {
            auto [c0, c1] = span_char_bounds(cand.start_tok, cand.end_tok);
            if (c1 > c0) {
                auto it0 = std::upper_bound(tbl.ends.begin(), tbl.ends.end(), c0);
                auto it1 = std::lower_bound(tbl.starts.begin(), tbl.starts.end(), c1);
                const size_t li0 = static_cast<size_t>(it0 - tbl.ends.begin());
                const size_t li1 = static_cast<size_t>(it1 - tbl.starts.begin());
                bool found = false;
                int min_f = std::numeric_limits<int>::max();
                for (size_t li = li0; li < std::min(tbl.skels.size(), li1); ++li) {
                    if (static_cast<int>(tbl.skels[li].size()) >= min_skel_len) {
                        min_f = std::min(min_f, tbl.line_freqs[li]);
                        found = true;
                    }
                }
                if (found) {
                    rep_freq = min_f;
                }
            }
        }
        if (rep_freq >= 3) {
            cand.score = cand.score / (1.0f + 1.5f * std::log2(static_cast<float>(rep_freq)));
            if (rep_freq >= 4 && is_demote_critical_kind(cand.kind)) {
                cand.is_critical = false;
                cand.excess_bits = std::min(cand.excess_bits, 10.0f);
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidateSpan & a, const CandidateSpan & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.start_tok < b.start_tok;
    });

    std::unordered_map<std::string, int> seen_cand_skels;
    for (auto & cand : candidates) {
        if (is_exempt_boilerplate_kind(cand.kind)) {
            continue;
        }
        std::string c_skel;
        if (use_text) {
            auto [c0, c1] = span_char_bounds(cand.start_tok, cand.end_tok);
            c_skel = normalize_line_skeleton(text.substr(c0, c1 - c0));
        } else {
            c_skel = "tok:" + canonical_span_symbol(tok_list, cand.start_tok, cand.end_tok, "s");
        }
        if (static_cast<int>(c_skel.size()) >= min_skel_len) {
            int & cnt = seen_cand_skels[c_skel];
            if (cnt >= 1) {
                cand.score *= 0.25f;
                if (is_demote_critical_kind(cand.kind)) {
                    cand.excess_bits = std::min(cand.excess_bits, 10.0f);
                }
                cand.is_critical = false;
            }
            ++cnt;
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidateSpan & a, const CandidateSpan & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.start_tok < b.start_tok;
    });
    if (max_candidates > 0 && static_cast<int>(candidates.size()) > max_candidates) {
        candidates.resize(static_cast<size_t>(max_candidates));
    }
    return candidates;
}

std::vector<uint8_t> build_token_is_boilerplate_line(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends,
    int min_skel_len,
    int min_repeat_freq) {
    std::vector<uint8_t> out(static_cast<size_t>(std::max(0, L)), 0u);
    if (text.empty() || L <= 0) {
        return out;
    }
    LineSkeletonTable tbl = build_line_skeleton_table(text, min_skel_len);
    if (tbl.ends.empty()) {
        return out;
    }
    const size_t txt_len = text.size();
    const bool has_offsets = (tok_char_starts != nullptr && tok_char_ends != nullptr
        && static_cast<int>(tok_char_starts->size()) == L
        && static_cast<int>(tok_char_ends->size()) == L);
    const double scale = static_cast<double>(txt_len) / static_cast<double>(L);
    size_t li = 0;
    for (int i = 0; i < L; ++i) {
        size_t c0 = 0;
        if (has_offsets) {
            c0 = std::min(txt_len, (*tok_char_starts)[static_cast<size_t>(i)]);
        } else {
            c0 = std::min(txt_len, static_cast<size_t>(std::max(0.0, std::floor(static_cast<double>(i) * scale))));
        }
        while (li + 1 < tbl.ends.size() && tbl.ends[li] <= c0) {
            ++li;
        }
        if (li < tbl.skels.size()
            && static_cast<int>(tbl.skels[li].size()) >= min_skel_len
            && tbl.line_freqs[li] >= min_repeat_freq) {
            out[static_cast<size_t>(i)] = 1u;
        }
    }
    return out;
}

std::vector<uint8_t> build_token_ends_line(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends) {
    std::vector<uint8_t> out(static_cast<size_t>(std::max(0, L)), 0u);
    if (text.empty() || L <= 0 || !tok_char_starts || !tok_char_ends
        || static_cast<int>(tok_char_starts->size()) != L
        || static_cast<int>(tok_char_ends->size()) != L) {
        return out;
    }
    const size_t tlen = text.size();
    for (int i = 0; i < L; ++i) {
        const size_t c0 = std::min(tlen, (*tok_char_starts)[static_cast<size_t>(i)]);
        const size_t c1 = std::min(tlen, (*tok_char_ends)[static_cast<size_t>(i)]);
        for (size_t c = c0; c < c1; ++c) {
            if (text[c] == '\n') {
                out[static_cast<size_t>(i)] = 1u;
                break;
            }
        }
    }
    return out;
}

std::vector<CandidateSpan> extract_intrinsic_candidates(
    const TokenSalienceSignals & sig,
    const std::vector<int32_t> & tok_list,
    const SalienceConfig & cfg,
    const std::vector<uint8_t> * token_ends_line,
    const std::vector<uint8_t> * token_is_boilerplate,
    const std::string * source_text,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends) {
    const int L = static_cast<int>(sig.surprisal_bits.size());
    if (L <= 0) {
        return {};
    }
    std::vector<float> nn_fork;
    nn_fork.reserve(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        if (!sig.is_noise[static_cast<size_t>(i)]) {
            nn_fork.push_back(sig.fork_score[static_cast<size_t>(i)]);
        }
    }
    if (nn_fork.empty()) {
        return {};
    }

    const float fork_p75 = (nn_fork.size() >= 4) ? vec_quantile(nn_fork, 0.75) : 0.0f;
    const float eff_fork_thr = std::max(cfg.fork_threshold, fork_p75 + cfg.fork_excess_margin);
    const float exp_fork_thr = std::max(cfg.expand_fork_floor, eff_fork_thr * 0.90f);

    std::vector<uint8_t> active(static_cast<size_t>(L), 0u);
    for (int i = 0; i < L; ++i) {
        const size_t idx = static_cast<size_t>(i);
        if (!sig.is_noise[idx] && (
                sig.excess_spike_bits[idx] >= cfg.expand_spike_bits
                || sig.fork_score[idx] >= exp_fork_thr
                || sig.violation_ratio[idx] >= cfg.expand_violation_floor)) {
            active[idx] = 1u;
        }
    }

    auto span_exc_sum = [&](int t0, int t1) -> float {
        float s = 0.0f;
        for (int i = t0; i < t1; ++i) {
            s += sig.excess_spike_bits[static_cast<size_t>(i)];
        }
        return s;
    };

    const bool use_bp = (token_is_boilerplate != nullptr && static_cast<int>(token_is_boilerplate->size()) == L);
    auto find_max = [&](const std::vector<float> & arr, const std::vector<uint8_t> & covered, float min_threshold) -> std::pair<float, int> {
        if (!use_bp) {
            float best_v = 0.0f;
            int best_p = 0;
            for (int i = 0; i < L; ++i) {
                const size_t idx = static_cast<size_t>(i);
                const float v = covered[idx] ? 0.0f : arr[idx];
                if (v > best_v) {
                    best_v = v;
                    best_p = i;
                }
            }
            return {best_v, best_p};
        }
        float best_non_bp_v = 0.0f;
        int best_non_bp_p = 0;
        float best_bp_v = 0.0f;
        int best_bp_p = 0;
        for (int i = 0; i < L; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (covered[idx]) {
                continue;
            }
            const float v = arr[idx];
            if (!(*token_is_boilerplate)[idx]) {
                if (v > best_non_bp_v) {
                    best_non_bp_v = v;
                    best_non_bp_p = i;
                }
            } else {
                if (v > best_bp_v) {
                    best_bp_v = v;
                    best_bp_p = i;
                }
            }
        }
        if (best_non_bp_v >= min_threshold) {
            return {best_non_bp_v, best_non_bp_p};
        }
        return {best_bp_v, best_bp_p};
    };

    std::vector<CandidateSpan> raw_spans;

    // 1a. Macro Window-Integral Excess Surprisal
    {
        auto covered = sig.is_noise;
        const int core_half = std::min(8, std::max(3, cfg.macro_window / 3));
        for (int p = 0; p < cfg.max_macro_peaks; ++p) {
            auto [val, bp] = find_max(sig.macro_excess_bits, covered, cfg.macro_min_bits);
            if (val < cfg.macro_min_bits) {
                break;
            }
            auto [t0, t1] = adaptive_expand_span(bp, core_half, active, sig.is_noise, cfg, token_ends_line, source_text, tok_char_starts, tok_char_ends);
            for (int i = t0; i < t1; ++i) {
                covered[static_cast<size_t>(i)] = 1u;
            }
            if (t1 - t0 < cfg.min_span_tokens) {
                covered[static_cast<size_t>(bp)] = 1u;
                continue;
            }
            const float se = span_exc_sum(t0, t1);
            const float density = se / static_cast<float>(std::max(1, t1 - t0));
            const float cold_factor = (t0 < 16 && density < 3.0f) ? 0.72f : 1.0f;
            const float max_e = std::max(val, se);
            raw_spans.push_back(CandidateSpan{
                t0, t1, (70.0f + max_e) * cold_factor, max_e,
                canonical_span_symbol(tok_list, t0, t1, "surp"),
                "intrinsic_surprisal",
                max_e >= 48.0f
            });
        }
    }

    // 2b. Violated-Expectation Flips
    if (cfg.enable_violation_axis && sig.is_calibrated) {
        auto covered = sig.is_noise;
        for (int p = 0; p < cfg.max_violation_peaks; ++p) {
            auto [val, bp] = find_max(sig.violation_ratio, covered, cfg.violation_ratio_threshold);
            if (val < cfg.violation_ratio_threshold) {
                break;
            }
            auto [t0, t1] = adaptive_expand_span(bp, 2, active, sig.is_noise, cfg, token_ends_line, source_text, tok_char_starts, tok_char_ends);
            for (int i = t0; i < t1; ++i) {
                covered[static_cast<size_t>(i)] = 1u;
            }
            if (t1 - t0 < cfg.min_span_tokens) {
                covered[static_cast<size_t>(bp)] = 1u;
                continue;
            }
            const float se = span_exc_sum(t0, t1);
            const float score = 90.0f + 18.0f * std::log2(1.0f + val) + 0.85f * se;
            const float exc = std::max(se, sig.surprisal_bits[static_cast<size_t>(bp)] * 2.0f);
            raw_spans.push_back(CandidateSpan{
                t0, t1, score, exc,
                canonical_span_symbol(tok_list, t0, t1, "viol"),
                "intrinsic_violation",
                val >= 12.0f
            });
        }
    }

    // 1b. Micro Window-Integral Excess Surprisal
    {
        auto covered = sig.is_noise;
        const int core_half = std::max(2, cfg.micro_window / 2);
        for (int p = 0; p < cfg.max_micro_peaks; ++p) {
            auto [val, bp] = find_max(sig.micro_excess_bits, covered, cfg.micro_min_bits);
            if (val < cfg.micro_min_bits) {
                break;
            }
            auto [t0, t1] = adaptive_expand_span(bp, core_half, active, sig.is_noise, cfg, token_ends_line, source_text, tok_char_starts, tok_char_ends);
            for (int i = t0; i < t1; ++i) {
                covered[static_cast<size_t>(i)] = 1u;
            }
            if (t1 - t0 < cfg.min_span_tokens) {
                covered[static_cast<size_t>(bp)] = 1u;
                continue;
            }
            const float se = span_exc_sum(t0, t1);
            const float score = 72.0f + 1.8f * val + 0.65f * se;
            raw_spans.push_back(CandidateSpan{
                t0, t1, score, std::max(val, se),
                canonical_span_symbol(tok_list, t0, t1, "micro"),
                "intrinsic_surprisal",
                val >= 22.0f
            });
        }
    }

    // 2a. Bimodal / Oligomodal Closed-Set Decision Forks
    if (cfg.enable_fork_axis && sig.is_calibrated) {
        std::vector<float> fork_exc(static_cast<size_t>(L), 0.0f);
        for (int i = 0; i < L; ++i) {
            fork_exc[static_cast<size_t>(i)] = std::max(0.0f, sig.fork_score[static_cast<size_t>(i)] - eff_fork_thr);
        }
        auto fork_win = sliding_window_sum(fork_exc, 8);
        std::vector<float> fork_rank(static_cast<size_t>(L), 0.0f);
        for (int i = 0; i < L; ++i) {
            const size_t idx = static_cast<size_t>(i);
            if (!sig.is_noise[idx] && sig.fork_score[idx] >= eff_fork_thr) {
                fork_rank[idx] = sig.fork_score[idx] + 0.50f * fork_win[idx] + 0.04f * std::min(sig.micro_excess_bits[idx], 24.0f);
            }
        }
        auto covered = sig.is_noise;
        for (int p = 0; p < cfg.max_fork_peaks; ++p) {
            auto [val, bp] = find_max(fork_rank, covered, 1e-9f);
            if (val <= 0.0f) {
                break;
            }
            const float f_peak = sig.fork_score[static_cast<size_t>(bp)];
            if (f_peak < eff_fork_thr) {
                covered[static_cast<size_t>(bp)] = 1u;
                continue;
            }
            auto [t0, t1] = adaptive_expand_span(bp, 2, active, sig.is_noise, cfg, token_ends_line, source_text, tok_char_starts, tok_char_ends);
            for (int i = t0; i < t1; ++i) {
                covered[static_cast<size_t>(i)] = 1u;
            }
            if (t1 - t0 < cfg.min_span_tokens) {
                covered[static_cast<size_t>(bp)] = 1u;
                continue;
            }
            const float se = span_exc_sum(t0, t1);
            int n_forks = 0;
            for (int i = t0; i < t1; ++i) {
                if (sig.fork_score[static_cast<size_t>(i)] >= eff_fork_thr) {
                    ++n_forks;
                }
            }
            const float score = 82.0f + 42.0f * f_peak + 10.0f * static_cast<float>(std::min(n_forks, 5)) + 0.85f * se;
            raw_spans.push_back(CandidateSpan{
                t0, t1, score, std::max(se, 12.0f * f_peak),
                canonical_span_symbol(tok_list, t0, t1, "fork"),
                "intrinsic_fork",
                f_peak >= 0.55f && (n_forks >= 2 || se >= 3.0f)
            });
        }
    }

    auto merged = merge_and_dedup_spans(std::move(raw_spans), tok_list, cfg);
    std::sort(merged.begin(), merged.end(), [](const CandidateSpan & a, const CandidateSpan & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.start_tok < b.start_tok;
    });
    const int pre_dedup_cap = std::max(cfg.max_candidates * 16, 1024);
    if (static_cast<int>(merged.size()) > pre_dedup_cap) {
        merged.resize(static_cast<size_t>(pre_dedup_cap));
    }
    return merged;
}

PackedHippocampus select_and_pack_hippocampus(
    const std::vector<int32_t> & tok_list,
    const std::vector<CandidateSpan> & candidates,
    const std::vector<uint8_t> & is_noise,
    float noise_shed_ratio,
    const SalienceConfig & cfg,
    int bloom_bytes) {
    const int L = static_cast<int>(tok_list.size());
    const int token_cap = cfg.max_hippocampus_tokens;

    PackedHippocampus packed;
    packed.spill = WholeSymbolSpillBoundary(bloom_bytes);
    packed.spill.set_noise_shed_ratio(noise_shed_ratio);
    packed.token_capacity = token_cap;
    packed.noise_shed_ratio = noise_shed_ratio;

    std::vector<int> non_noise_idx;
    non_noise_idx.reserve(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) {
        if (i >= static_cast<int>(is_noise.size()) || !is_noise[static_cast<size_t>(i)]) {
            non_noise_idx.push_back(i);
        }
    }
    const int nn_count = static_cast<int>(non_noise_idx.size());

    if (token_cap <= 0 || L <= 0 || nn_count == 0) {
        return packed;
    }

    // Fast path: all non-noise tokens fit verbatim
    if (nn_count <= token_cap) {
        packed.tokens.reserve(static_cast<size_t>(nn_count));
        for (int idx : non_noise_idx) {
            packed.tokens.push_back(tok_list[static_cast<size_t>(idx)]);
        }
        packed.retained_spans = static_cast<int>(candidates.size());
        return packed;
    }

    // Reserve recency tail
    const int target_tail = std::max(16, std::min(token_cap / 3, static_cast<int>(std::llround(static_cast<double>(token_cap) * static_cast<double>(cfg.tail_fraction)))));
    const int tail_len = std::min(nn_count, target_tail);
    const int tail_begin_pos = nn_count - tail_len;
    const int episodic_budget = std::max(0, token_cap - tail_len);

    std::vector<uint8_t> kept_mask(static_cast<size_t>(L), 0u);
    std::vector<uint8_t> used(static_cast<size_t>(L), 0u);
    for (int i = 0; i < L && i < static_cast<int>(is_noise.size()); ++i) {
        if (is_noise[static_cast<size_t>(i)]) {
            used[static_cast<size_t>(i)] = 1u;
        }
    }
    for (int k = tail_begin_pos; k < nn_count; ++k) {
        const size_t ti = static_cast<size_t>(non_noise_idx[static_cast<size_t>(k)]);
        kept_mask[ti] = 1u;
        used[ti] = 1u;
    }

    std::vector<std::pair<int, int>> selected;
    std::vector<CandidateSpan> evicted;
    int remaining = episodic_budget;

    for (const auto & cand : candidates) {
        int s_tok = std::max(0, std::min(L, cand.start_tok));
        int e_tok = std::max(s_tok, std::min(L, cand.end_tok));
        if (e_tok <= s_tok) {
            continue;
        }
        int kept_cnt = 0;
        for (int i = s_tok; i < e_tok; ++i) {
            kept_cnt += kept_mask[static_cast<size_t>(i)];
        }
        const float cover_frac = static_cast<float>(kept_cnt) / static_cast<float>(e_tok - s_tok);
        const float cover_thr = cand.is_critical ? 0.99f : 0.70f;
        if (cover_frac >= cover_thr) {
            continue;
        }
        while (s_tok < e_tok && used[static_cast<size_t>(s_tok)]) {
            ++s_tok;
        }
        while (e_tok > s_tok && used[static_cast<size_t>(e_tok - 1)]) {
            --e_tok;
        }
        const int span_len = e_tok - s_tok;
        const int min_len = cand.is_critical ? 1 : 3;
        if (span_len < min_len) {
            continue;
        }
        const int sep_cost = selected.empty() ? 0 : 1;
        const int needed = span_len + sep_cost;
        if (static_cast<int>(selected.size()) < cfg.max_episodic_spans && needed <= remaining) {
            selected.emplace_back(s_tok, e_tok);
            for (int i = s_tok; i < e_tok; ++i) {
                used[static_cast<size_t>(i)] = 1u;
                kept_mask[static_cast<size_t>(i)] = 1u;
            }
            remaining -= needed;
        } else {
            evicted.push_back(cand);
        }
    }

    const float high_exc_thr = std::max(cfg.min_evict_excess_bits, 48.0f);
    for (const auto & ev : evicted) {
        const bool is_irred = is_irreducible_kind(ev.kind) || ev.is_critical || ev.excess_bits >= high_exc_thr;
        if (!is_irred) {
            continue;
        }
        if (packed.spill.add_evicted_symbol(ev.symbol, ev.excess_bits)) {
            ++packed.evicted_symbols_tracked;
        }
    }

    std::sort(selected.begin(), selected.end());
    packed.selected_spans = selected;
    packed.retained_spans = static_cast<int>(selected.size());
    packed.evicted_candidates = static_cast<int>(evicted.size());

    std::vector<int32_t> assembled;
    assembled.reserve(static_cast<size_t>(token_cap + 64));
    for (size_t idx_s = 0; idx_s < selected.size(); ++idx_s) {
        if (idx_s > 0) {
            assembled.push_back(cfg.sep_token_id);
        }
        auto [a, b] = selected[idx_s];
        for (int i = a; i < b; ++i) {
            assembled.push_back(tok_list[static_cast<size_t>(i)]);
        }
    }
    if (!assembled.empty()) {
        assembled.push_back(cfg.sep_token_id);
    }
    for (int k = tail_begin_pos; k < nn_count; ++k) {
        assembled.push_back(tok_list[static_cast<size_t>(non_noise_idx[static_cast<size_t>(k)])]);
    }
    if (static_cast<int>(assembled.size()) > token_cap) {
        assembled.erase(assembled.begin(), assembled.end() - token_cap);
    }
    packed.tokens = std::move(assembled);
    return packed;
}

PackedHippocampus merge_diff_pack_hippocampus(
    const PackedHippocampus & base_packed,
    const std::vector<int32_t> & diff_tok_list,
    const std::vector<CandidateSpan> & diff_candidates,
    const std::vector<uint8_t> & diff_is_noise,
    float diff_noise_shed_ratio,
    const SalienceConfig & cfg) {
    PackedHippocampus out = base_packed;
    int non_noise = 0;
    for (size_t i = 0; i < diff_tok_list.size(); ++i) {
        if (i >= diff_is_noise.size() || !diff_is_noise[i]) {
            ++non_noise;
        }
    }
    if (non_noise == 0 || cfg.max_hippocampus_tokens <= 0) {
        return out;
    }

    bool has_critical = false;
    for (const auto & c : diff_candidates) {
        if (c.is_critical || is_irreducible_kind(c.kind) || c.kind == "return_literal" || c.kind == "branch_predicate") {
            has_critical = true;
            break;
        }
    }

    auto diff_packed = select_and_pack_hippocampus(
        diff_tok_list, diff_candidates, diff_is_noise, diff_noise_shed_ratio, cfg, base_packed.spill.bloom_bytes());
    out.spill.merge_from(diff_packed.spill);

    const int cap = cfg.max_hippocampus_tokens;
    const int n_base = static_cast<int>(base_packed.tokens.size());
    const int n_diff = static_cast<int>(diff_packed.tokens.size());

    std::vector<int32_t> combined;
    if (n_base == 0) {
        combined.assign(diff_packed.tokens.begin(), diff_packed.tokens.begin() + std::min(n_diff, cap));
    } else if (n_diff == 0) {
        combined = base_packed.tokens;
    } else if (n_base + 1 + n_diff <= cap) {
        combined = base_packed.tokens;
        combined.push_back(cfg.sep_token_id);
        combined.insert(combined.end(), diff_packed.tokens.begin(), diff_packed.tokens.end());
    } else if (!has_critical) {
        combined = base_packed.tokens;
        const int free_slots = std::max(0, cap - n_base - 1);
        if (free_slots >= 8) {
            combined.push_back(cfg.sep_token_id);
            combined.insert(combined.end(), diff_packed.tokens.begin(), diff_packed.tokens.begin() + std::min(n_diff, free_slots));
        }
    } else {
        const int max_diff_keep = std::min(n_diff, std::max(32, cap / 2));
        const int avail_base = std::max(0, cap - max_diff_keep - 1);
        combined.insert(combined.end(), base_packed.tokens.begin(), base_packed.tokens.begin() + std::min(n_base, avail_base));
        if (!combined.empty()) {
            combined.push_back(cfg.sep_token_id);
        }
        combined.insert(combined.end(), diff_packed.tokens.begin(), diff_packed.tokens.begin() + max_diff_keep);
        if (n_diff > max_diff_keep) {
            out.spill.add_evicted_symbol("diff_overflow@" + std::to_string(n_diff), 48.0f);
        }
    }
    if (static_cast<int>(combined.size()) > cap) {
        combined.resize(static_cast<size_t>(cap));
    }
    out.tokens = std::move(combined);
    out.retained_spans = diff_packed.retained_spans;
    out.evicted_candidates = diff_packed.evicted_candidates;
    out.evicted_symbols_tracked = diff_packed.evicted_symbols_tracked;
    out.noise_shed_ratio = diff_noise_shed_ratio;
    return out;
}

} // namespace cls_v2

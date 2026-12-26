#pragma once
// Stage 1 v2 (Zero-Regex Intrinsic Semantic Salience + Skeleton Deduplication)
// and Stage 3 (Bounded Hippocampus Selection + Stage 4 Spill Population).

#include "cls_v2_spill.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cls_v2 {

struct SalienceConfig {
    // Axis 2a: Bimodal & Oligomodal Fork Detector
    int topk = 4;
    float bimodal_power = 2.0f;
    float oligomodal_power = 3.0f;
    float fork_threshold = 0.42f;
    float fork_excess_margin = 0.18f;
    float fork_max_entropy_bits = 3.8f;
    float fork_min_p2 = 0.10f;
    bool enable_fork_axis = true;

    // Axis 2b: Violated-Expectation Ratio
    float violation_min_surprisal = 4.0f;
    float violation_entropy_floor = 0.25f;
    float violation_ratio_threshold = 8.0f;
    bool enable_violation_axis = true;

    // Axis 1: Multi-Scale Cold-Start-Safe Window-Integral Excess Surprisal
    int macro_window = 24;
    int micro_window = 6;
    float macro_min_bits = 18.0f;
    float micro_min_bits = 10.0f;
    bool use_cold_start_safe_ambient = true;
    float cold_start_median_scale = 1.5f;
    float cold_start_floor_bits = 2.0f;

    // Adaptive Contiguous Span Expansion
    float expand_spike_bits = 1.50f;
    float expand_fork_floor = 0.38f;
    float expand_violation_floor = 6.0f;
    int expand_gap_bridge = 4;
    int context_pad_tokens = 3;
    int max_span_tokens = 52;
    int max_merge_tokens = 64;
    int min_span_tokens = 3;
    int merge_adjacent_gap = 3;
    float dedup_overlap_ratio = 0.45f;

    // Candidate budgets & noise/calibration guards
    int max_macro_peaks = 24;
    int max_micro_peaks = 20;
    int max_fork_peaks = 20;
    int max_violation_peaks = 16;
    int max_candidates = 64;
    float calibration_entropy_ratio = 0.72f;

    // Stage 1 Router Noise Gate
    float tau_noise_bpb = 5.5f;
    int flank_inner = 16;
    int flank_outer = 64;
    int emp_block_size = 512;

    // Stage 1 v2 Skeleton Deduplication
    int min_skel_len = 12;

    // Stage 3 Hippocampus
    int max_hippocampus_tokens = 1536;
    float tail_fraction = 0.20f;
    int max_episodic_spans = 24;
    float min_evict_excess_bits = 24.0f;
    int32_t sep_token_id = 0;
};

struct PerTokenRawSalience {
    float surprisal_bits = 0.0f;
    float entropy_bits = 0.0f;
    float top2_mass = 0.0f;
    float topk_mass = 0.0f;
    float bimodal_fork = 0.0f;
    float oligomodal_fork = 0.0f;
    float raw_fork_score = 0.0f;
    float raw_violation_ratio = 0.0f;
};

struct CandidateSpan {
    int start_tok = 0;
    int end_tok = 0;
    float score = 0.0f;
    float excess_bits = 0.0f;
    std::string symbol;
    std::string kind;
    bool is_critical = false;
};

struct TokenSalienceSignals {
    std::vector<float> surprisal_bits;
    std::vector<float> entropy_bits;
    std::vector<float> top2_mass;
    std::vector<float> topk_mass;
    std::vector<float> bimodal_fork;
    std::vector<float> oligomodal_fork;
    std::vector<float> fork_score;
    std::vector<float> violation_ratio;
    std::vector<float> excess_spike_bits;
    std::vector<float> macro_excess_bits;
    std::vector<float> micro_excess_bits;
    std::vector<uint8_t> is_noise;
    std::vector<float> ambient_bpb;
    bool is_calibrated = true;
    float noise_shed_ratio = 0.0f;
};

struct PackedHippocampus {
    std::vector<int32_t> tokens;
    std::vector<std::pair<int, int>> selected_spans;
    WholeSymbolSpillBoundary spill;
    int token_capacity = 1536;
    int retained_spans = 0;
    int evicted_candidates = 0;
    int evicted_symbols_tracked = 0;
    float noise_shed_ratio = 0.0f;
};

// Streaming micro-batch reduction of FP32 logits [n_rows, n_vocab] -> PerTokenRawSalience[n_rows].
// Uses std::thread across rows when n_rows >= 4 && n_threads > 1.
void reduce_logits_microbatch(
    const float * logits,
    int n_rows,
    int n_vocab,
    const int32_t * target_ids,
    PerTokenRawSalience * out,
    const SalienceConfig & cfg,
    int n_threads = 8);

// O(L) empirical bits-per-byte via zlib level-1 capped by 0th-order Shannon H0.
std::vector<float> compute_empirical_bpb(
    const std::vector<int32_t> & tok_list,
    const std::string & source_bytes,
    int block_size = 512);

// O(L) flanking ambient rate via prefix sums: min(left_mean, right_mean).
std::vector<float> compute_flanking_ambient(
    const std::vector<float> & rate_per_tok,
    int flank_inner = 16,
    int flank_outer = 64);

// Assemble noise-gated, cold-start-safe TokenSalienceSignals from raw per-token stats.
TokenSalienceSignals build_salience_signals(
    const std::vector<PerTokenRawSalience> & raw,
    const std::vector<int32_t> & tok_list,
    const std::string & source_bytes,
    int vocab_size,
    const SalienceConfig & cfg);

// Canonical whole-span symbol key using BLAKE2b-48 (matches _canonical_span_symbol in Python).
std::string canonical_span_symbol(
    const std::vector<int32_t> & tok_list,
    int start_tok,
    int end_tok,
    const std::string & channel);

// Stage 1 v2 zero-regex line skeleton normalization.
std::string normalize_line_skeleton(const std::string & line);

struct LineSkeletonTable {
    std::vector<size_t> starts;
    std::vector<size_t> ends;
    std::vector<std::string> skels;
    // frequency map stored internally via lookup vector
    std::vector<int> line_freqs;
};

LineSkeletonTable build_line_skeleton_table(const std::string & text, int min_skel_len = 12);

std::vector<CandidateSpan> coalesce_structural_spans(
    std::vector<CandidateSpan> spans,
    int max_merged_tokens = 64,
    int max_gap = 2);

std::vector<CandidateSpan> demote_template_boilerplate(
    std::vector<CandidateSpan> candidates,
    const std::string & text,
    const std::vector<int32_t> & tok_list,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends,
    int min_skel_len = 12,
    int max_candidates = 0);

// Build per-token flag indicating whether token text contains a newline ('\n').
std::vector<uint8_t> build_token_ends_line(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends);

// Build per-token flag indicating whether token lies on a repeated boilerplate line.
std::vector<uint8_t> build_token_is_boilerplate_line(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends,
    int min_skel_len = 12,
    int min_repeat_freq = 3);

// Extract domain-general zero-regex CandidateSpans from TokenSalienceSignals.
std::vector<CandidateSpan> extract_intrinsic_candidates(
    const TokenSalienceSignals & sig,
    const std::vector<int32_t> & tok_list,
    const SalienceConfig & cfg,
    const std::vector<uint8_t> * token_ends_line = nullptr,
    const std::vector<uint8_t> * token_is_boilerplate = nullptr,
    const std::string * source_text = nullptr,
    const std::vector<size_t> * tok_char_starts = nullptr,
    const std::vector<size_t> * tok_char_ends = nullptr);

// Stage 3 selection + Stage 4 Bloom population.
PackedHippocampus select_and_pack_hippocampus(
    const std::vector<int32_t> & tok_list,
    const std::vector<CandidateSpan> & candidates,
    const std::vector<uint8_t> & is_noise,
    float noise_shed_ratio,
    const SalienceConfig & cfg,
    int bloom_bytes = 128);

// Incremental diff merge (exact port of HippocampusEpisodicStore::merge_diff_pack).
PackedHippocampus merge_diff_pack_hippocampus(
    const PackedHippocampus & base_packed,
    const std::vector<int32_t> & diff_tok_list,
    const std::vector<CandidateSpan> & diff_candidates,
    const std::vector<uint8_t> & diff_is_noise,
    float diff_noise_shed_ratio,
    const SalienceConfig & cfg);

} // namespace cls_v2

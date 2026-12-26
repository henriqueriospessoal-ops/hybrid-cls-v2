#pragma once
// Stage 4: Calibrated O(1) Whole-Symbol Spill Boundary (exact port of spill_boundary.py).

#include <cstdint>
#include <string>
#include <vector>

namespace cls_v2 {

std::string normalize_symbol(const std::string & symbol);

struct SpillDecision {
    std::string status; // "WITHIN_CAPACITY" | "NOISE_SHED" | "CAPACITY_EXCEEDED"
    bool should_escalate_to_ol = false;
    bool evicted_symbol_hit = false;
    bool bloom_saturated = false;
    float bloom_fill_ratio = 0.0f;
    float excess_dropped_bits = 0.0f;
    float noise_shed_ratio = 0.0f;
    int evicted_symbol_count = 0;
    std::vector<std::string> matched_symbols;
};

class WholeSymbolSpillBoundary {
public:
    explicit WholeSymbolSpillBoundary(
        int bloom_bytes = 128,
        float saturation_threshold = 0.50f,
        int num_hashes = 4,
        float excess_bits_threshold = 48.0f,
        float noise_dominant_threshold = 0.80f);

    bool add_evicted_symbol(const std::string & symbol, float excess_bits = 0.0f);
    bool contains_symbol(const std::string & symbol) const;
    void set_noise_shed_ratio(float ratio);
    void merge_from(const WholeSymbolSpillBoundary & other);
    void reset();

    int bloom_bytes() const { return bloom_bytes_; }
    int num_bits() const { return bloom_bytes_ * 8; }
    int num_hashes() const { return num_hashes_; }
    int evicted_symbol_count() const;
    float excess_dropped_bits() const { return stats_[1]; }
    float noise_shed_ratio() const { return stats_[2]; }
    int popcount() const;
    float bloom_fill_ratio() const;
    bool bloom_saturated() const;
    size_t exact_bytes() const { return bloom_.size() + sizeof(stats_); }

    SpillDecision evaluate(const std::vector<std::string> & query_symbols = {}) const;

private:
    std::vector<int> hash_positions(const std::string & norm) const;
    bool bit_is_set(int bit_idx) const;
    void set_bit(int bit_idx);

    int bloom_bytes_;
    float saturation_threshold_;
    int num_hashes_;
    float excess_bits_threshold_;
    float noise_dominant_threshold_;

    std::vector<uint8_t> bloom_;
    float stats_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // stats_[0] = evicted_symbol_count
    // stats_[1] = excess_dropped_bits
    // stats_[2] = noise_shed_ratio
    // stats_[3] = bloom_saturated_fuse
};

} // namespace cls_v2

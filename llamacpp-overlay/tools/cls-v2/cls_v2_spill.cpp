#include "cls_v2_spill.h"
#include "cls_v2_blake2b.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cls_v2 {

std::string normalize_symbol(const std::string & symbol) {
    size_t start = 0;
    while (start < symbol.size() && std::isspace(static_cast<unsigned char>(symbol[start]))) {
        ++start;
    }
    size_t end = symbol.size();
    while (end > start && std::isspace(static_cast<unsigned char>(symbol[end - 1]))) {
        --end;
    }
    std::string out;
    out.reserve(end - start);
    bool in_ws = false;
    for (size_t i = start; i < end; ++i) {
        unsigned char c = static_cast<unsigned char>(symbol[i]);
        if (std::isspace(c)) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            in_ws = false;
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

WholeSymbolSpillBoundary::WholeSymbolSpillBoundary(
    int bloom_bytes,
    float saturation_threshold,
    int num_hashes,
    float excess_bits_threshold,
    float noise_dominant_threshold)
    : bloom_bytes_(bloom_bytes),
      saturation_threshold_(saturation_threshold),
      num_hashes_(num_hashes),
      excess_bits_threshold_(excess_bits_threshold),
      noise_dominant_threshold_(noise_dominant_threshold),
      bloom_(static_cast<size_t>(std::max(0, bloom_bytes)), 0u) {
    if (bloom_bytes < 64) {
        throw std::invalid_argument("bloom_bytes must be >= 64");
    }
    if (num_hashes < 2 || num_hashes > 8) {
        throw std::invalid_argument("num_hashes must be in [2, 8]");
    }
}

void WholeSymbolSpillBoundary::reset() {
    std::fill(bloom_.begin(), bloom_.end(), 0u);
    stats_[0] = stats_[1] = stats_[2] = stats_[3] = 0.0f;
}

std::vector<int> WholeSymbolSpillBoundary::hash_positions(const std::string & norm) const {
    uint8_t digest[16] = {};
    blake2b(norm.data(), norm.size(), digest, 16);
    uint64_t h1 = blake2b_detail::load64_le(digest);
    uint64_t h2 = blake2b_detail::load64_le(digest + 8);
    const uint64_t m = static_cast<uint64_t>(num_bits());
    h2 = (h2 | 1ULL) % m;
    if (h2 == 0) {
        h2 = 1;
    }
    std::vector<int> pos;
    pos.reserve(static_cast<size_t>(num_hashes_));
    for (int i = 0; i < num_hashes_; ++i) {
        pos.push_back(static_cast<int>((h1 + static_cast<uint64_t>(i) * h2) % m));
    }
    return pos;
}

bool WholeSymbolSpillBoundary::bit_is_set(int bit_idx) const {
    return ((bloom_[static_cast<size_t>(bit_idx >> 3)] >> (bit_idx & 7)) & 1u) != 0u;
}

void WholeSymbolSpillBoundary::set_bit(int bit_idx) {
    bloom_[static_cast<size_t>(bit_idx >> 3)] |= static_cast<uint8_t>(1u << (bit_idx & 7));
}

bool WholeSymbolSpillBoundary::contains_symbol(const std::string & symbol) const {
    const std::string norm = normalize_symbol(symbol);
    if (norm.empty()) {
        return false;
    }
    int sum_bytes = 0;
    for (uint8_t b : bloom_) {
        sum_bytes += b;
    }
    if (static_cast<int>(stats_[0]) <= 0 && sum_bytes == 0) {
        return false;
    }
    for (int pos : hash_positions(norm)) {
        if (!bit_is_set(pos)) {
            return false;
        }
    }
    return true;
}

bool WholeSymbolSpillBoundary::add_evicted_symbol(const std::string & symbol, float excess_bits) {
    const std::string norm = normalize_symbol(symbol);
    if (norm.empty()) {
        return false;
    }
    const bool already_present = contains_symbol(norm);
    for (int pos : hash_positions(norm)) {
        set_bit(pos);
    }
    if (!already_present) {
        stats_[0] += 1.0f;
    }
    if (excess_bits > 0.0f) {
        stats_[1] += excess_bits;
    }
    if (bloom_fill_ratio() > saturation_threshold_) {
        stats_[3] = 1.0f;
    }
    return !already_present;
}

void WholeSymbolSpillBoundary::set_noise_shed_ratio(float ratio) {
    stats_[2] = std::max(0.0f, std::min(1.0f, ratio));
}

void WholeSymbolSpillBoundary::merge_from(const WholeSymbolSpillBoundary & other) {
    if (other.bloom_bytes_ != bloom_bytes_) {
        throw std::invalid_argument("Cannot merge WholeSymbolSpillBoundary of mismatched size");
    }
    for (size_t i = 0; i < bloom_.size(); ++i) {
        bloom_[i] |= other.bloom_[i];
    }
    stats_[0] += other.stats_[0];
    stats_[1] += other.stats_[1];
    if (other.bloom_saturated() || bloom_fill_ratio() > saturation_threshold_) {
        stats_[3] = 1.0f;
    }
}

int WholeSymbolSpillBoundary::evicted_symbol_count() const {
    return static_cast<int>(std::lround(stats_[0]));
}

int WholeSymbolSpillBoundary::popcount() const {
    int count = 0;
    for (uint8_t b : bloom_) {
        count += __builtin_popcount(static_cast<unsigned int>(b));
    }
    return count;
}

float WholeSymbolSpillBoundary::bloom_fill_ratio() const {
    return static_cast<float>(popcount()) / static_cast<float>(num_bits());
}

bool WholeSymbolSpillBoundary::bloom_saturated() const {
    return stats_[3] >= 0.5f || bloom_fill_ratio() > saturation_threshold_;
}

SpillDecision WholeSymbolSpillBoundary::evaluate(const std::vector<std::string> & query_symbols) const {
    SpillDecision d;
    d.bloom_fill_ratio = bloom_fill_ratio();
    d.bloom_saturated = bloom_saturated();
    d.evicted_symbol_count = evicted_symbol_count();
    d.excess_dropped_bits = excess_dropped_bits();
    d.noise_shed_ratio = noise_shed_ratio();

    for (const auto & sym : query_symbols) {
        const std::string norm = normalize_symbol(sym);
        if (!norm.empty() && contains_symbol(norm)) {
            d.matched_symbols.push_back(norm);
        }
    }
    d.evicted_symbol_hit = !d.matched_symbols.empty();

    if (d.bloom_saturated) {
        d.status = "CAPACITY_EXCEEDED";
        d.should_escalate_to_ol = true;
        return d;
    }
    if (d.evicted_symbol_hit || d.excess_dropped_bits >= excess_bits_threshold_) {
        d.status = "CAPACITY_EXCEEDED";
        d.should_escalate_to_ol = true;
        return d;
    }
    if (d.noise_shed_ratio >= noise_dominant_threshold_ && d.evicted_symbol_count == 0) {
        d.status = "NOISE_SHED";
        d.should_escalate_to_ol = false;
        d.matched_symbols.clear();
        return d;
    }
    d.status = "WITHIN_CAPACITY";
    d.should_escalate_to_ol = false;
    d.matched_symbols.clear();
    return d;
}

} // namespace cls_v2

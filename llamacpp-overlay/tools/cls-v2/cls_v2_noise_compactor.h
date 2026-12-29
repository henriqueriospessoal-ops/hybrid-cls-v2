// SPDX-License-Identifier: MIT
#pragma once
// Pre-Stage-1 AmbientNoiseCompactor in pure C++17 (zero external crypto deps).
// Replaces high-entropy machine-generated noise blocks with deterministic markers:
//   [noise_shed: <tipo> <bytes>B sha256=<8-hex>]
// Covers:
//   1. base64        (PEM blocks, data:*;base64,... URIs, long raw base64 runs)
//   2. hex_dump      (multi-line hexdumps / hash walls, inline hex >= 96 chars)
//   3. minified_json (long low-whitespace JSON/JS lines >= 400 chars)
//   4. lockfile      (package-lock.json / yarn.lock / Cargo.lock stanzas)
//
// Zero-false-positive guarantee: never compacts prose, readable code, special
// tokens, short keys/IDs, monetary literals, or standalone 64-char SHA-256 hashes.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cls_v2 {

enum class NoiseKind : uint8_t {
    Base64 = 0,
    HexDump = 1,
    MinifiedJson = 2,
    Lockfile = 3,
};

const char * noise_kind_name(NoiseKind kind);

// Zero-dependency FIPS 180-4 SHA-256 returning lowercase hex (first n_hex chars, max 64).
std::string sha256_hex(const uint8_t * data, size_t len, size_t n_hex = 64);

struct NoiseCompactionSpan {
    size_t start_byte = 0;
    size_t end_byte = 0;
    size_t raw_bytes = 0;
    NoiseKind kind = NoiseKind::Base64;
    std::string sha256_8;
    std::string marker;
};

struct NoiseCompactionStats {
    size_t input_bytes = 0;
    size_t output_bytes = 0;
    size_t bytes_shed_total = 0;
    int blocks_total = 0;
    int blocks_by_type[4] = {};
    size_t bytes_shed_by_type[4] = {};
    double elapsed_ms = 0.0;
    std::vector<NoiseCompactionSpan> spans;
};

struct NoiseCompactionResult {
    std::string text;
    NoiseCompactionStats stats;
};

struct AmbientNoiseConfig {
    size_t min_pem_body_lines = 4;
    size_t min_data_uri_b64_len = 96;
    size_t min_raw_b64_len = 160;
    double min_b64_entropy = 4.2;

    size_t min_hexdump_lines = 4;
    size_t min_inline_hex_len = 96; // strictly > 64 so single SHA-256 hashes stay intact
    double min_hex_entropy = 3.0;

    size_t min_minified_line_len = 400;
    double max_minified_ws_ratio = 0.04;
    double min_minified_punct_ratio = 0.10;

    size_t min_lockfile_lines = 4;
    size_t min_lockfile_entries = 2;
};

NoiseCompactionResult compact_ambient_noise(
    const std::string & input,
    const AmbientNoiseConfig & cfg = {});

// Marks every token whose byte span overlaps a `[noise_shed: ...]` marker as 1u.
// Prevents Stage 1 v2 surprisal from treating the marker's sha256 digest as a salient fact.
std::vector<uint8_t> build_noise_marker_token_mask(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends);

} // namespace cls_v2

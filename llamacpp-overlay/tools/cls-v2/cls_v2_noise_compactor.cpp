// SPDX-License-Identifier: MIT
#include "cls_v2_noise_compactor.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace cls_v2 {

const char * noise_kind_name(NoiseKind kind) {
    switch (kind) {
        case NoiseKind::Base64:       return "base64";
        case NoiseKind::HexDump:      return "hex_dump";
        case NoiseKind::MinifiedJson: return "minified_json";
        case NoiseKind::Lockfile:     return "lockfile";
    }
    return "unknown";
}

namespace {

// Zero-dependency FIPS 180-4 SHA-256
inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8)
                 | (static_cast<uint32_t>(block[i * 4 + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64 - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            std::memcpy(buf, data + off, len - off);
            buf_len = len - off;
        }
    }

    std::array<uint8_t, 32> finish() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffu);
        }
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
        return out;
    }
};

struct LineInfo {
    size_t start = 0;      // byte offset in input
    size_t content_end = 0;// excluding trailing '\r' / '\n'
    size_t end = 0;        // including trailing '\n' if present
    std::string_view sv;   // content without '\r'/'\n'
};

std::string_view trim_sv(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

bool contains_special_token(std::string_view s) {
    return s.find("<bos>") != std::string_view::npos
        || s.find("<|turn>") != std::string_view::npos
        || s.find("<turn|>") != std::string_view::npos
        || s.find("<eos>") != std::string_view::npos
        || s.find("[noise_shed:") != std::string_view::npos;
}

inline bool is_b64_char(unsigned char c) {
    return (c >= 'A' && c <= 'Z')
        || (c >= 'a' && c <= 'z')
        || (c >= '0' && c <= '9')
        || c == '+' || c == '/' || c == '=';
}

inline bool is_hex_char(unsigned char c) {
    return (c >= '0' && c <= '9')
        || (c >= 'a' && c <= 'f')
        || (c >= 'A' && c <= 'F');
}

inline bool is_ident_char(unsigned char c) {
    return std::isalnum(c) || c == '_' || c == '-';
}

double shannon_entropy(std::string_view s) {
    if (s.empty()) return 0.0;
    uint32_t freq[256] = {};
    for (unsigned char c : s) freq[c]++;
    const double inv = 1.0 / static_cast<double>(s.size());
    double ent = 0.0;
    for (int i = 0; i < 256; ++i) {
        if (freq[i] > 0) {
            const double p = static_cast<double>(freq[i]) * inv;
            ent -= p * std::log2(p);
        }
    }
    return ent;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool is_pure_b64_body_line(std::string_view raw) {
    auto s = trim_sv(raw);
    if (s.size() < 16 || contains_special_token(s)) return false;
    for (unsigned char c : s) {
        if (!is_b64_char(c)) return false;
    }
    return true;
}

bool is_hexdump_or_hash_line(std::string_view raw) {
    auto s = trim_sv(raw);
    if (s.size() < 32 || contains_special_token(s)) return false;

    // Form 1: classic hexdump address prefix ("00000000: 4a 3f ..." or "0x000000: ...")
    size_t colon = s.find(':');
    if (colon != std::string_view::npos && colon >= 4 && colon <= 18) {
        std::string_view addr = s.substr(0, colon);
        bool addr_ok = false;
        if (starts_with(addr, "0x") || starts_with(addr, "0X")) {
            std::string_view rest = addr.substr(2);
            addr_ok = !rest.empty() && std::all_of(rest.begin(), rest.end(), [](unsigned char c) { return is_hex_char(c); });
        } else if (std::all_of(addr.begin(), addr.end(), [](unsigned char c) { return is_hex_char(c); })) {
            addr_ok = true;
        }
        if (addr_ok) {
            std::string_view body = s.substr(colon + 1);
            // Allow optional ASCII column at the right after 2+ spaces or '|'
            size_t pipe = body.find('|');
            if (pipe != std::string_view::npos) body = body.substr(0, pipe);
            size_t dspace = body.find("  ");
            if (dspace != std::string_view::npos && dspace >= 16) body = body.substr(0, dspace);
            size_t hex_cnt = 0, bad_cnt = 0;
            for (unsigned char c : body) {
                if (is_hex_char(c)) ++hex_cnt;
                else if (c == ' ' || c == '\t' || c == ':') continue;
                else ++bad_cnt;
            }
            if (hex_cnt >= 16 && bad_cnt == 0) return true;
        }
    }

    // Form 2: pure/near-pure hex or checksum wall (optional sha256:/sha512:/md5: prefix)
    std::string_view t = s;
    for (std::string_view pfx : {"sha256:", "sha512:", "sha1:", "md5:", "SHA256:", "SHA512:", "0x", "0X"}) {
        if (starts_with(t, pfx)) {
            t = trim_sv(t.substr(pfx.size()));
            break;
        }
    }
    size_t hex_cnt = 0, sep_cnt = 0, total_non_ws = 0;
    bool has_digit = false, has_alpha_hex = false;
    for (unsigned char c : t) {
        if (c == ' ' || c == '\t') continue;
        ++total_non_ws;
        if (is_hex_char(c)) {
            ++hex_cnt;
            if (c >= '0' && c <= '9') has_digit = true;
            else has_alpha_hex = true;
        } else if (c == ':' || c == '-' || c == ',' || c == ';') {
            ++sep_cnt;
        }
    }
    if (hex_cnt >= 48 && total_non_ws > 0 && has_digit && has_alpha_hex
        && t.find('=') == std::string_view::npos
        && static_cast<double>(hex_cnt) >= 0.90 * static_cast<double>(total_non_ws)) {
        return true;
    }
    // Space/colon separated hex byte sequence (e.g., "4a 3f 9b 0c ..." without offset prefix)
    if (hex_cnt >= 32 && total_non_ws == hex_cnt + sep_cnt && has_digit && has_alpha_hex) {
        return true;
    }
    return false;
}

bool is_cargo_checksum_line(std::string_view raw) {
    auto s = trim_sv(raw);
    if (!starts_with(s, "checksum = \"")) return false;
    const size_t q = s.rfind('"');
    if (q <= 12) return false;
    std::string_view val = s.substr(12, q - 12);
    return val.size() == 64 && std::all_of(val.begin(), val.end(), [](unsigned char c) { return is_hex_char(c); });
}

bool is_lockfile_entry_key(std::string_view s) {
    return starts_with(s, "\"integrity\": \"sha")
        || starts_with(s, "\"integrity\":\"sha")
        || starts_with(s, "integrity sha");
}

bool is_lockfile_resolved_line(std::string_view s) {
    return starts_with(s, "\"resolved\": \"http")
        || starts_with(s, "\"resolved\":\"http")
        || starts_with(s, "resolved \"http");
}

bool is_npm_yarn_lock_line(std::string_view raw, bool & is_entry_marker) {
    is_entry_marker = false;
    auto s = trim_sv(raw);
    if (s.empty()) return false;
    if (contains_special_token(s)) return false;
    if (is_lockfile_entry_key(s) || is_lockfile_resolved_line(s)) {
        is_entry_marker = true;
        return true;
    }
    if (s == "{" || s == "}" || s == "}," || s == "]" || s == "],") return true;
    for (std::string_view pfx : {
             "\"version\":", "\"dev\":", "\"optional\":", "\"license\":",
             "\"dependencies\":", "\"devDependencies\":", "\"peerDependencies\":",
             "\"optionalDependencies\":", "\"engines\":", "\"bin\":", "\"funding\":",
             "\"requires\":", "\"cpu\":", "\"os\":", "\"node\":", "\"npm\":",
             "\"node_modules/", "\"packages\":", "\"lockfileVersion\":", "\"name\":",
             "\"hasShrinkwrap\":", "\"peer\":", "\"bundled\":", "\"link\":", "\"libc\":",
             "\"integrity\":", "\"resolved\":",
             "version \"", "dependencies:", "optionalDependencies:", "npm:"
         }) {
        if (starts_with(s, pfx)) return true;
    }
    // yarn.lock package header e.g. `"lodash@^4.17.21":`
    if (s.size() >= 6 && s[0] == '"' && s.back() == ':') return true;
    return false;
}

bool is_minified_json_or_js_line(std::string_view raw, const AmbientNoiseConfig & cfg) {
    auto s = trim_sv(raw);
    if (s.size() < cfg.min_minified_line_len || contains_special_token(s)) return false;

    size_t ws = 0;
    size_t json_punct = 0;
    size_t js_punct = 0;
    size_t cur_run = 0;
    size_t sum_runs = 0;
    size_t n_runs = 0;

    for (unsigned char c : s) {
        if (c == ' ' || c == '\t') {
            ++ws;
            if (cur_run > 0) {
                sum_runs += cur_run;
                ++n_runs;
                cur_run = 0;
            }
        } else {
            ++cur_run;
        }
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',' || c == '"') {
            ++json_punct;
        }
        if (c == '{' || c == '}' || c == '[' || c == ']' || c == '(' || c == ')' ||
            c == ';' || c == ',' || c == '=' || c == '.' || c == ':') {
            ++js_punct;
        }
    }
    if (cur_run > 0) {
        sum_runs += cur_run;
        ++n_runs;
    }

    const double len_d = static_cast<double>(s.size());
    const double ws_ratio = static_cast<double>(ws) / len_d;
    if (ws_ratio > cfg.max_minified_ws_ratio) return false;

    const double avg_run = (n_runs > 0) ? (static_cast<double>(sum_runs) / static_cast<double>(n_runs)) : len_d;
    if (avg_run < 25.0) return false;

    // JSON form: starts with { or [ (or optional var/export/key = {|[) and ends with } or ] (optional ; or ,)
    std::string_view trimmed_end = s;
    if (!trimmed_end.empty() && (trimmed_end.back() == ';' || trimmed_end.back() == ',')) {
        trimmed_end.remove_suffix(1);
    }
    const bool json_punct_ok = (static_cast<double>(json_punct) / len_d) >= cfg.min_minified_punct_ratio;
    if (json_punct_ok && !trimmed_end.empty()) {
        if ((trimmed_end.front() == '{' && trimmed_end.back() == '}')
            || (trimmed_end.front() == '[' && trimmed_end.back() == ']')) {
            return true;
        }
        size_t eq = trimmed_end.find('=');
        if (eq != std::string_view::npos && eq < 64 && eq + 1 < trimmed_end.size()) {
            std::string_view rhs = trim_sv(trimmed_end.substr(eq + 1));
            if (!rhs.empty() && ((rhs.front() == '{' && rhs.back() == '}')
                              || (rhs.front() == '[' && rhs.back() == ']'))) {
                return true;
            }
        }
    }

    // Minified JS form
    const bool js_punct_ok = (static_cast<double>(js_punct) / len_d) >= cfg.min_minified_punct_ratio;
    if (js_punct_ok) {
        size_t js_sigs = 0;
        if (s.find("function(") != std::string_view::npos) ++js_sigs;
        if (s.find("=>") != std::string_view::npos) ++js_sigs;
        if (s.find("var ") != std::string_view::npos) ++js_sigs;
        if (s.find("const ") != std::string_view::npos) ++js_sigs;
        if (s.find("let ") != std::string_view::npos) ++js_sigs;
        if (s.find("return ") != std::string_view::npos) ++js_sigs;
        if (s.find("return{") != std::string_view::npos) ++js_sigs;
        if (s.find("return[") != std::string_view::npos) ++js_sigs;
        if (s.find(';') != std::string_view::npos) ++js_sigs;
        if (js_sigs >= 2) return true;
    }
    return false;
}

std::string make_marker(NoiseKind kind, size_t raw_bytes, const std::string & sha8) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "[noise_shed: %s %zuB sha256=%s]",
                  noise_kind_name(kind), raw_bytes, sha8.c_str());
    return std::string(buf);
}

struct Replacement {
    size_t start = 0;
    size_t end = 0;
    NoiseKind kind = NoiseKind::Base64;
};

void scan_inline_blobs(
    std::string_view input,
    size_t seg_start,
    size_t seg_end,
    const AmbientNoiseConfig & cfg,
    std::vector<Replacement> & out_reps) {
    size_t i = seg_start;
    while (i < seg_end) {
        // 1. Inline data:*;base64,<payload>
        if (input[i] == 'd' && seg_end - i > 16 && input.substr(i, 5) == "data:") {
            size_t b64_tag = input.find(";base64,", i + 5);
            if (b64_tag != std::string_view::npos && b64_tag < seg_end && (b64_tag - i) <= 80) {
                bool valid_mime = true;
                for (size_t m = i + 5; m < b64_tag; ++m) {
                    unsigned char mc = static_cast<unsigned char>(input[m]);
                    if (mc == '\n' || mc == '\r' || mc == ' ' || mc == '\t' || mc == '<' || mc == '>') {
                        valid_mime = false;
                        break;
                    }
                }
                if (valid_mime) {
                    size_t p_start = b64_tag + 8;
                    size_t p_end = p_start;
                    while (p_end < seg_end && is_b64_char(static_cast<unsigned char>(input[p_end]))) {
                        ++p_end;
                    }
                    std::string_view payload = input.substr(p_start, p_end - p_start);
                    if (payload.size() >= cfg.min_data_uri_b64_len && shannon_entropy(payload) >= cfg.min_b64_entropy) {
                        out_reps.push_back({i, p_end, NoiseKind::Base64});
                        i = p_end;
                        continue;
                    }
                }
            }
        }

        // 2. Skip special tokens verbatim
        if (input[i] == '<') {
            for (std::string_view sp : {"<bos>", "<|turn>", "<turn|>", "<eos>"}) {
                if (seg_end - i >= sp.size() && input.substr(i, sp.size()) == sp) {
                    i += sp.size();
                    goto next_iter;
                }
            }
        }

        // 3. Inline long contiguous hex blob (optionally prefixed with 0x)
        {
            bool has_0x = (seg_end - i >= 2 && input[i] == '0' && (input[i + 1] == 'x' || input[i + 1] == 'X'));
            size_t h_start = has_0x ? i + 2 : i;
            if (h_start < seg_end && is_hex_char(static_cast<unsigned char>(input[h_start]))) {
                // Only start at a non-identifier boundary so we don't slice mid-word
                bool left_ok = (i == seg_start) || !is_ident_char(static_cast<unsigned char>(input[i - 1]));
                if (left_ok) {
                    size_t h_end = h_start;
                    bool has_digit = false, has_alpha = false;
                    while (h_end < seg_end && is_hex_char(static_cast<unsigned char>(input[h_end]))) {
                        unsigned char hc = static_cast<unsigned char>(input[h_end]);
                        if (hc >= '0' && hc <= '9') has_digit = true;
                        else has_alpha = true;
                        ++h_end;
                    }
                    bool right_ok = (h_end == seg_end) || !is_ident_char(static_cast<unsigned char>(input[h_end]));
                    const size_t h_len = h_end - h_start;
                    if (right_ok && h_len >= cfg.min_inline_hex_len && has_digit && has_alpha) {
                        std::string_view hex_sv = input.substr(h_start, h_len);
                        if (shannon_entropy(hex_sv) >= cfg.min_hex_entropy) {
                            out_reps.push_back({i, h_end, NoiseKind::HexDump});
                            i = h_end;
                            continue;
                        }
                    }
                }
            }
        }

        // 4. Inline raw contiguous base64 run (>= 160 chars, excludes '-' and '_')
        if (is_b64_char(static_cast<unsigned char>(input[i])) && input[i] != '=') {
            bool left_ok = (i == seg_start) || (input[i - 1] == '=')
                || (!is_b64_char(static_cast<unsigned char>(input[i - 1]))
                    && input[i - 1] != '-' && input[i - 1] != '_');
            if (left_ok) {
                size_t b_end = i;
                bool has_upper = false, has_lower = false, has_digit = false;
                while (b_end < seg_end) {
                    unsigned char bc = static_cast<unsigned char>(input[b_end]);
                    if (bc == '=') {
                        // Treat '=' as base64 padding ONLY at the end of a long base64 payload,
                        // never as a key=value separator like "img=data:" or "blob=<b64>".
                        if (b_end - i >= cfg.min_raw_b64_len) {
                            while (b_end < seg_end && input[b_end] == '=') ++b_end;
                        }
                        break;
                    }
                    if (!is_b64_char(bc)) break;
                    if (bc >= 'A' && bc <= 'Z') has_upper = true;
                    else if (bc >= 'a' && bc <= 'z') has_lower = true;
                    else if (bc >= '0' && bc <= '9') has_digit = true;
                    ++b_end;
                }
                bool right_ok = (b_end == seg_end) || (input[b_end] != '-' && input[b_end] != '_');
                const size_t b_len = b_end - i;
                if (right_ok && b_len >= cfg.min_raw_b64_len && has_upper && has_lower && has_digit) {
                    std::string_view b_sv = input.substr(i, b_len);
                    if (shannon_entropy(b_sv) >= cfg.min_b64_entropy) {
                        out_reps.push_back({i, b_end, NoiseKind::Base64});
                        i = b_end;
                        continue;
                    }
                }
                // Advance past entire run so we don't re-scan inside a rejected identifier
                i = (b_end > i) ? b_end : (i + 1);
                continue;
            }
        }

        ++i;
    next_iter:
        ;
    }
}

} // namespace

std::string sha256_hex(const uint8_t * data, size_t len, size_t n_hex) {
    Sha256Ctx ctx;
    if (len > 0 && data != nullptr) {
        ctx.update(data, len);
    }
    const auto digest = ctx.finish();
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t want = std::min<size_t>(64, n_hex);
    std::string out;
    out.reserve(want);
    for (size_t i = 0; i < want; ++i) {
        const uint8_t byte = digest[i / 2];
        const uint8_t nib = (i % 2 == 0) ? (byte >> 4) : (byte & 0x0fu);
        out.push_back(kHex[nib]);
    }
    return out;
}

NoiseCompactionResult compact_ambient_noise(
    const std::string & input,
    const AmbientNoiseConfig & cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    NoiseCompactionResult result;
    result.stats.input_bytes = input.size();
    if (input.empty()) {
        result.stats.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return result;
    }

    // Build line index once (O(N))
    std::vector<LineInfo> lines;
    {
        const size_t n = input.size();
        size_t pos = 0;
        while (pos < n) {
            size_t nl = input.find('\n', pos);
            size_t line_end = (nl == std::string::npos) ? n : (nl + 1);
            size_t c_end = (nl == std::string::npos) ? n : nl;
            if (c_end > pos && input[c_end - 1] == '\r') --c_end;
            lines.push_back({pos, c_end, line_end, std::string_view(input.data() + pos, c_end - pos)});
            pos = line_end;
        }
    }

    const size_t n_lines = lines.size();
    std::vector<uint8_t> line_claimed(n_lines, 0u);
    std::vector<Replacement> reps;

    // Pass 1: PEM blocks (-----BEGIN ...----- ... -----END ...-----) -> Base64
    for (size_t li = 0; li < n_lines; ++li) {
        if (line_claimed[li]) continue;
        auto s = trim_sv(lines[li].sv);
        if (!starts_with(s, "-----BEGIN ") || s.find("-----", 11) == std::string_view::npos) continue;
        size_t end_li = li + 1;
        size_t body_lines = 0;
        bool found_end = false;
        while (end_li < n_lines) {
            auto es = trim_sv(lines[end_li].sv);
            if (starts_with(es, "-----END ") && es.find("-----", 9) != std::string_view::npos) {
                found_end = true;
                break;
            }
            if (is_pure_b64_body_line(es)) {
                ++body_lines;
            } else if (!es.empty()) {
                break;
            }
            ++end_li;
        }
        if (found_end && body_lines >= cfg.min_pem_body_lines) {
            reps.push_back({lines[li].start, lines[end_li].content_end, NoiseKind::Base64});
            for (size_t k = li; k <= end_li; ++k) line_claimed[k] = 1u;
            li = end_li;
        }
    }

    // Pass 2: Lockfile blocks (Cargo.lock [[package]] + package-lock.json / yarn.lock)
    for (size_t li = 0; li < n_lines; ++li) {
        if (line_claimed[li]) continue;
        auto s = trim_sv(lines[li].sv);

        // 2a. Cargo.lock [[package]] stanzas containing checksum = "<64-hex>"
        if (s == "[[package]]") {
            size_t run_end = li;
            size_t stanzas_with_checksum = 0;
            size_t cursor = li;
            while (cursor < n_lines && !line_claimed[cursor]) {
                if (trim_sv(lines[cursor].sv) != "[[package]]") break;
                size_t j = cursor + 1;
                bool has_checksum = false;
                while (j < n_lines && !line_claimed[j]) {
                    auto jt = trim_sv(lines[j].sv);
                    if (jt.empty()) { ++j; break; }
                    if (jt == "[[package]]") break;
                    if (contains_special_token(jt)) { has_checksum = false; break; }
                    if (is_cargo_checksum_line(jt)) {
                        has_checksum = true;
                        ++j;
                        continue;
                    }
                    // Only stay inside Cargo.lock stanza on valid TOML assignment / dependency-array lines.
                    const bool is_toml_kv = jt.find(" = ") != std::string_view::npos;
                    const bool is_arr_item = (jt.size() >= 2 && jt.front() == '"') || jt == "]";
                    if (!is_toml_kv && !is_arr_item) break;
                    ++j;
                }
                if (!has_checksum) break;
                ++stanzas_with_checksum;
                run_end = j - 1;
                while (run_end > cursor && trim_sv(lines[run_end].sv).empty()) --run_end;
                cursor = j;
                while (cursor < n_lines && trim_sv(lines[cursor].sv).empty()) ++cursor;
            }
            if (stanzas_with_checksum >= 1) {
                reps.push_back({lines[li].start, lines[run_end].content_end, NoiseKind::Lockfile});
                for (size_t k = li; k <= run_end; ++k) line_claimed[k] = 1u;
                li = run_end;
                continue;
            }
        }

        // 2b. package-lock.json / yarn.lock contiguous runs
        bool is_entry = false;
        if (is_npm_yarn_lock_line(s, is_entry)) {
            size_t j = li;
            size_t entries = 0;
            size_t integrity_cnt = 0;
            size_t last_non_empty = li;
            while (j < n_lines && !line_claimed[j]) {
                auto jt = trim_sv(lines[j].sv);
                if (jt.empty()) {
                    // allow single blank line inside lockfile block only if followed by lockfile line
                    if (j + 1 < n_lines && !line_claimed[j + 1]) {
                        bool nxt_e = false;
                        if (is_npm_yarn_lock_line(lines[j + 1].sv, nxt_e)) {
                            ++j;
                            continue;
                        }
                    }
                    break;
                }
                bool e = false;
                if (!is_npm_yarn_lock_line(jt, e)) break;
                if (e) ++entries;
                if (is_lockfile_entry_key(jt)) ++integrity_cnt;
                last_non_empty = j;
                ++j;
            }
            const size_t span_lines = (last_non_empty >= li) ? (last_non_empty - li + 1) : 0;
            if (span_lines >= cfg.min_lockfile_lines && entries >= cfg.min_lockfile_entries && integrity_cnt >= 1) {
                reps.push_back({lines[li].start, lines[last_non_empty].content_end, NoiseKind::Lockfile});
                for (size_t k = li; k <= last_non_empty; ++k) line_claimed[k] = 1u;
                li = last_non_empty;
                continue;
            }
        }
    }

    // Pass 3: Multi-line Hex Dumps / Hash Walls
    for (size_t li = 0; li < n_lines; ++li) {
        if (line_claimed[li]) continue;
        if (!is_hexdump_or_hash_line(lines[li].sv)) continue;
        size_t j = li + 1;
        while (j < n_lines && !line_claimed[j] && is_hexdump_or_hash_line(lines[j].sv)) {
            ++j;
        }
        if (j - li >= cfg.min_hexdump_lines) {
            reps.push_back({lines[li].start, lines[j - 1].content_end, NoiseKind::HexDump});
            for (size_t k = li; k < j; ++k) line_claimed[k] = 1u;
            li = j - 1;
        }
    }

    // Pass 4: Minified JSON / JS lines
    for (size_t li = 0; li < n_lines; ++li) {
        if (line_claimed[li]) continue;
        if (is_minified_json_or_js_line(lines[li].sv, cfg)) {
            reps.push_back({lines[li].start, lines[li].content_end, NoiseKind::MinifiedJson});
            line_claimed[li] = 1u;
        }
    }

    // Pass 5: Inline Base64 & Inline Long Hex on unclaimed lines
    for (size_t li = 0; li < n_lines; ++li) {
        if (line_claimed[li]) continue;
        scan_inline_blobs(input, lines[li].start, lines[li].content_end, cfg, reps);
    }

    if (reps.empty()) {
        result.text = input;
        result.stats.output_bytes = input.size();
        result.stats.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return result;
    }

    // Sort and drop any accidental overlaps
    std::sort(reps.begin(), reps.end(), [](const Replacement & a, const Replacement & b) {
        if (a.start != b.start) return a.start < b.start;
        return a.end > b.end;
    });

    std::string out;
    out.reserve(input.size() / 2 + 256);
    size_t cursor = 0;
    for (const auto & r : reps) {
        if (r.start < cursor || r.end <= r.start) continue;
        out.append(input.data() + cursor, r.start - cursor);
        const size_t raw_bytes = r.end - r.start;
        const std::string h8 = sha256_hex(reinterpret_cast<const uint8_t *>(input.data() + r.start), raw_bytes, 8);
        std::string marker = make_marker(r.kind, raw_bytes, h8);
        out.append(marker);

        const int ki = static_cast<int>(r.kind);
        result.stats.blocks_total++;
        result.stats.blocks_by_type[ki]++;
        result.stats.bytes_shed_total += raw_bytes;
        result.stats.bytes_shed_by_type[ki] += raw_bytes;
        result.stats.spans.push_back({r.start, r.end, raw_bytes, r.kind, h8, std::move(marker)});
        cursor = r.end;
    }
    if (cursor < input.size()) {
        out.append(input.data() + cursor, input.size() - cursor);
    }

    result.stats.output_bytes = out.size();
    result.stats.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    result.text = std::move(out);
    return result;
}

std::vector<uint8_t> build_noise_marker_token_mask(
    const std::string & text,
    int L,
    const std::vector<size_t> * tok_char_starts,
    const std::vector<size_t> * tok_char_ends) {
    std::vector<uint8_t> mask(static_cast<size_t>(std::max(0, L)), 0u);
    if (text.empty() || L <= 0 || !tok_char_starts || !tok_char_ends
        || static_cast<int>(tok_char_starts->size()) != L
        || static_cast<int>(tok_char_ends->size()) != L) {
        return mask;
    }

    static constexpr const char * kPrefix = "[noise_shed:";
    static constexpr size_t kPrefixLen = 12;
    std::vector<std::pair<size_t, size_t>> ranges;
    size_t pos = 0;
    while ((pos = text.find(kPrefix, pos)) != std::string::npos) {
        size_t close = text.find(']', pos + kPrefixLen);
        if (close == std::string::npos) break;
        ranges.emplace_back(pos, close + 1);
        pos = close + 1;
    }
    if (ranges.empty()) {
        return mask;
    }

    size_t ri = 0;
    for (int i = 0; i < L; ++i) {
        const size_t a = (*tok_char_starts)[static_cast<size_t>(i)];
        const size_t b = (*tok_char_ends)[static_cast<size_t>(i)];
        while (ri < ranges.size() && ranges[ri].second <= a) {
            ++ri;
        }
        if (ri >= ranges.size()) break;
        if (a < ranges[ri].second && b > ranges[ri].first) {
            mask[static_cast<size_t>(i)] = 1u;
        }
    }
    return mask;
}

} // namespace cls_v2

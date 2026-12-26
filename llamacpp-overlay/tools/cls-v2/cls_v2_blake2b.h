#pragma once
// Self-contained RFC 7693 BLAKE2b implementation (unkeyed, digest_size 1..64).
// Matches Python hashlib.blake2b(data, digest_size=outlen).digest() bit-for-bit.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace cls_v2 {

namespace blake2b_detail {

inline uint64_t rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64u - n));
}

inline uint64_t load64_le(const uint8_t * p) {
    return static_cast<uint64_t>(p[0])
         | (static_cast<uint64_t>(p[1]) << 8)
         | (static_cast<uint64_t>(p[2]) << 16)
         | (static_cast<uint64_t>(p[3]) << 24)
         | (static_cast<uint64_t>(p[4]) << 32)
         | (static_cast<uint64_t>(p[5]) << 40)
         | (static_cast<uint64_t>(p[6]) << 48)
         | (static_cast<uint64_t>(p[7]) << 56);
}

inline void store64_le(uint8_t * p, uint64_t w) {
    p[0] = static_cast<uint8_t>(w);
    p[1] = static_cast<uint8_t>(w >> 8);
    p[2] = static_cast<uint8_t>(w >> 16);
    p[3] = static_cast<uint8_t>(w >> 24);
    p[4] = static_cast<uint8_t>(w >> 32);
    p[5] = static_cast<uint8_t>(w >> 40);
    p[6] = static_cast<uint8_t>(w >> 48);
    p[7] = static_cast<uint8_t>(w >> 56);
}

inline constexpr uint64_t kIV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
};

inline constexpr uint8_t kSigma[12][16] = {
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
    { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
    {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
    {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
    {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
    { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
    { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
    {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
    { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
    {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
    { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 }
};

inline void compress(uint64_t h[8], const uint8_t block[128], uint64_t t0, uint64_t t1, bool last) {
    uint64_t m[16];
    for (int i = 0; i < 16; ++i) {
        m[i] = load64_le(block + i * 8);
    }
    uint64_t v[16];
    for (int i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = kIV[i];
    }
    v[12] ^= t0;
    v[13] ^= t1;
    if (last) {
        v[14] = ~v[14];
    }

    auto G = [&](int a, int b, int c, int d, uint64_t x, uint64_t y) {
        v[a] = v[a] + v[b] + x;
        v[d] = rotr64(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + y;
        v[d] = rotr64(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 63);
    };

    for (int r = 0; r < 12; ++r) {
        const uint8_t * s = kSigma[r];
        G(0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
        G(1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
        G(2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
        G(3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
        G(0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
        G(1, 6, 11, 12, m[s[10]], m[s[11]]);
        G(2, 7,  8, 13, m[s[12]], m[s[13]]);
        G(3, 4,  9, 14, m[s[14]], m[s[15]]);
    }

    for (int i = 0; i < 8; ++i) {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

} // namespace blake2b_detail

inline bool blake2b(const void * data, size_t len, uint8_t * out, size_t outlen) {
    if (outlen == 0 || outlen > 64 || (len > 0 && data == nullptr) || out == nullptr) {
        return false;
    }
    uint64_t h[8];
    for (int i = 0; i < 8; ++i) {
        h[i] = blake2b_detail::kIV[i];
    }
    // Parameter block word 0: digest_length | (key_length=0 << 8) | (fanout=1 << 16) | (depth=1 << 24)
    h[0] ^= 0x01010000ULL ^ static_cast<uint64_t>(outlen);

    const auto * p = static_cast<const uint8_t *>(data);
    uint64_t t0 = 0;
    uint64_t t1 = 0;

    while (len > 128) {
        t0 += 128;
        if (t0 < 128) {
            t1 += 1;
        }
        blake2b_detail::compress(h, p, t0, t1, false);
        p += 128;
        len -= 128;
    }

    uint8_t final_block[128] = {};
    if (len > 0) {
        std::memcpy(final_block, p, len);
    }
    t0 += static_cast<uint64_t>(len);
    if (t0 < static_cast<uint64_t>(len)) {
        t1 += 1;
    }
    blake2b_detail::compress(h, final_block, t0, t1, true);

    uint8_t full_out[64];
    for (int i = 0; i < 8; ++i) {
        blake2b_detail::store64_le(full_out + i * 8, h[i]);
    }
    std::memcpy(out, full_out, outlen);
    return true;
}

inline std::string blake2b_hex(const void * data, size_t len, size_t outlen) {
    static constexpr char kHex[] = "0123456789abcdef";
    uint8_t raw[64] = {};
    if (!blake2b(data, len, raw, outlen)) {
        return "";
    }
    std::string res;
    res.reserve(outlen * 2);
    for (size_t i = 0; i < outlen; ++i) {
        res.push_back(kHex[(raw[i] >> 4) & 0x0f]);
        res.push_back(kHex[raw[i] & 0x0f]);
    }
    return res;
}

} // namespace cls_v2

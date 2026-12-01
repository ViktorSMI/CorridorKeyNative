#pragma once
#include "Parallel.h"
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <intrin.h>
#include <span>

namespace ckn {

struct Hash128 {
    uint64_t lo = 0, hi = 0;
    bool operator==(const Hash128&) const = default;
    auto operator<=>(const Hash128&) const = default;
};

namespace detail {

inline uint64_t wymix(uint64_t a, uint64_t b) noexcept {
    uint64_t high = 0;
    const uint64_t low = _umul128(a, b, &high);
    return low ^ high;
}

inline uint64_t load64(const std::byte* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// 4-way independent 64-bit mixing over a contiguous byte slice.
inline Hash128 hashSlice(const std::byte* data, size_t size, uint64_t seed) noexcept {
    constexpr uint64_t k0 = 0xa0761d6478bd642full;
    constexpr uint64_t k1 = 0xe7037ed1a0b428dbull;
    constexpr uint64_t k2 = 0x8ebc6af09c88c6e3ull;
    constexpr uint64_t k3 = 0x589965cc75374cc3ull;
    uint64_t s0 = seed ^ k0;
    uint64_t s1 = seed ^ k1;
    uint64_t s2 = seed ^ k2;
    uint64_t s3 = seed ^ k3;

    const std::byte* p = data;
    size_t remaining = size;
    while (remaining >= 64) {
        s0 = wymix(load64(p + 0) ^ s0, load64(p + 8) ^ k0);
        s1 = wymix(load64(p + 16) ^ s1, load64(p + 24) ^ k1);
        s2 = wymix(load64(p + 32) ^ s2, load64(p + 40) ^ k2);
        s3 = wymix(load64(p + 48) ^ s3, load64(p + 56) ^ k3);
        p += 64;
        remaining -= 64;
    }
    while (remaining >= 16) {
        s0 = wymix(load64(p) ^ s0, load64(p + 8) ^ k1);
        p += 16;
        remaining -= 16;
    }
    if (remaining >= 8) {
        s1 = wymix(load64(p) ^ s1, k2);
        p += 8;
        remaining -= 8;
    }
    if (remaining > 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, p, remaining);
        s2 = wymix(tail ^ s2, k3 ^ remaining);
    }
    const uint64_t lo = wymix(s0 ^ s2, s1 ^ uint64_t(size) ^ k0);
    const uint64_t hi = wymix(s1 ^ s3, s2 ^ std::rotl(uint64_t(size), 17) ^ k3);
    return {lo, hi};
}

} // namespace detail

// Deterministic parallel 128-bit hash of a byte span.
// Uses fixed 4 MiB blocks so the result is completely independent of CPU core count.
inline Hash128 fastHash128(std::span<const std::byte> bytes, uint64_t seed = 0) {
    constexpr size_t kBlock = size_t(4) << 20;
    if (bytes.size() <= kBlock) {
        return detail::hashSlice(bytes.data(), bytes.size(), seed);
    }
    const size_t blocks = (bytes.size() + kBlock - 1) / kBlock;
    std::vector<Hash128> partials(blocks);
    parallelFor(blocks, 1, [&](size_t begin, size_t end) {
        for (size_t b = begin; b < end; ++b) {
            const size_t offset = b * kBlock;
            const size_t len = std::min(kBlock, bytes.size() - offset);
            partials[b] = detail::hashSlice(bytes.data() + offset, len, seed ^ (b * 0x9e3779b97f4a7c15ull));
        }
    });
    return detail::hashSlice(reinterpret_cast<const std::byte*>(partials.data()),
                             partials.size() * sizeof(Hash128),
                             seed ^ uint64_t(bytes.size()));
}

inline uint64_t fastHash64(std::span<const std::byte> bytes, uint64_t seed = 0) {
    const auto h = fastHash128(bytes, seed);
    return detail::wymix(h.lo, h.hi ^ 0x589965cc75374cc3ull);
}

} // namespace ckn

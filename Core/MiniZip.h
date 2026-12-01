#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ckn::minizip {

inline uint32_t crc32(std::span<const uint8_t> data) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xffffffffu;
    for (uint8_t b : data) c = table[(c ^ b) & 0xffu] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

namespace detail {

inline uint16_t rd16(const uint8_t* p) {
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t rd32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

struct BitReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint64_t buf = 0;
    int bits = 0;

    void fill(int need) {
        while (bits < need && pos < size) {
            buf |= uint64_t(data[pos++]) << bits;
            bits += 8;
        }
    }
    uint32_t readBits(int n) {
        if (n == 0) return 0;
        fill(n);
        if (bits < n) throw std::runtime_error("Unexpected EOF in DEFLATE stream");
        const uint32_t v = static_cast<uint32_t>(buf & ((uint64_t(1) << n) - 1));
        buf >>= n;
        bits -= n;
        return v;
    }
    void alignByte() {
        const int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }
    void readBytes(uint8_t* dst, size_t n) {
        alignByte();
        while (n > 0 && bits >= 8) {
            *dst++ = static_cast<uint8_t>(buf & 0xffu);
            buf >>= 8;
            bits -= 8;
            --n;
        }
        if (pos + n > size) throw std::runtime_error("Truncated stored block in DEFLATE stream");
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
    }
};

struct Huffman {
    static constexpr int kMaxBits = 15;
    std::array<int, kMaxBits + 1> count{};
    std::vector<uint16_t> symbols;

    void build(std::span<const uint8_t> lengths) {
        count.fill(0);
        for (uint8_t l : lengths) {
            if (l > kMaxBits) throw std::runtime_error("Invalid Huffman code length");
            if (l > 0) ++count[l];
        }
        std::array<int, kMaxBits + 1> offsets{};
        int total = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            offsets[len] = total;
            total += count[len];
        }
        symbols.assign(size_t(total), 0);
        for (size_t sym = 0; sym < lengths.size(); ++sym) {
            const uint8_t l = lengths[sym];
            if (l > 0) symbols[size_t(offsets[l]++)] = static_cast<uint16_t>(sym);
        }
    }

    uint16_t decode(BitReader& br) const {
        int code = 0;
        int first = 0;
        int index = 0;
        for (int len = 1; len <= kMaxBits; ++len) {
            code |= int(br.readBits(1));
            const int c = count[len];
            if (code - c < first) {
                return symbols[size_t(index + (code - first))];
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        throw std::runtime_error("Invalid Huffman code in DEFLATE stream");
    }
};

inline void inflateRaw(std::span<const uint8_t> in, std::vector<uint8_t>& out, size_t expectedSize) {
    static constexpr std::array<uint16_t, 29> kLenBase{
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static constexpr std::array<uint8_t, 29> kLenExtra{
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static constexpr std::array<uint16_t, 30> kDistBase{
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static constexpr std::array<uint8_t, 30> kDistExtra{
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static constexpr std::array<uint8_t, 19> kOrder{
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    out.clear();
    if (expectedSize > 0 && expectedSize <= (size_t(512) << 20)) out.reserve(expectedSize);
    BitReader br{in.data(), in.size()};

    bool finalBlock = false;
    while (!finalBlock) {
        finalBlock = br.readBits(1) != 0;
        const uint32_t btype = br.readBits(2);
        if (btype == 0) {
            uint8_t hdr[4]{};
            br.readBytes(hdr, 4);
            const uint16_t len = rd16(hdr);
            const uint16_t nlen = rd16(hdr + 2);
            if (static_cast<uint16_t>(len ^ 0xffffu) != nlen) {
                throw std::runtime_error("Corrupt stored block header in DEFLATE stream");
            }
            const size_t oldSize = out.size();
            out.resize(oldSize + len);
            br.readBytes(out.data() + oldSize, len);
        } else if (btype == 1 || btype == 2) {
            Huffman litLen, dist;
            if (btype == 1) {
                std::array<uint8_t, 288> ll{};
                for (int i = 0; i <= 143; ++i) ll[i] = 8;
                for (int i = 144; i <= 255; ++i) ll[i] = 9;
                for (int i = 256; i <= 279; ++i) ll[i] = 7;
                for (int i = 280; i <= 287; ++i) ll[i] = 8;
                std::array<uint8_t, 32> dd{};
                dd.fill(5);
                litLen.build(ll);
                dist.build(dd);
            } else {
                const uint32_t hlit = br.readBits(5) + 257;
                const uint32_t hdist = br.readBits(5) + 1;
                const uint32_t hclen = br.readBits(4) + 4;
                if (hlit > 286 || hdist > 30) throw std::runtime_error("Invalid dynamic Huffman header");
                std::array<uint8_t, 19> clLen{};
                for (uint32_t i = 0; i < hclen; ++i) clLen[kOrder[i]] = static_cast<uint8_t>(br.readBits(3));
                Huffman codeLenTree;
                codeLenTree.build(clLen);

                std::vector<uint8_t> lengths(hlit + hdist, 0);
                size_t idx = 0;
                while (idx < lengths.size()) {
                    const uint16_t sym = codeLenTree.decode(br);
                    if (sym < 16) {
                        lengths[idx++] = static_cast<uint8_t>(sym);
                    } else if (sym == 16) {
                        if (idx == 0) throw std::runtime_error("Invalid repeat code in DEFLATE");
                        const uint32_t rep = br.readBits(2) + 3;
                        const uint8_t prev = lengths[idx - 1];
                        if (idx + rep > lengths.size()) throw std::runtime_error("Overflow in DEFLATE code lengths");
                        for (uint32_t r = 0; r < rep; ++r) lengths[idx++] = prev;
                    } else if (sym == 17) {
                        const uint32_t rep = br.readBits(3) + 3;
                        if (idx + rep > lengths.size()) throw std::runtime_error("Overflow in DEFLATE code lengths");
                        idx += rep;
                    } else if (sym == 18) {
                        const uint32_t rep = br.readBits(7) + 11;
                        if (idx + rep > lengths.size()) throw std::runtime_error("Overflow in DEFLATE code lengths");
                        idx += rep;
                    } else {
                        throw std::runtime_error("Invalid code length symbol");
                    }
                }
                litLen.build(std::span<const uint8_t>(lengths.data(), hlit));
                dist.build(std::span<const uint8_t>(lengths.data() + hlit, hdist));
            }

            while (true) {
                const uint16_t sym = litLen.decode(br);
                if (sym < 256) {
                    out.push_back(static_cast<uint8_t>(sym));
                } else if (sym == 256) {
                    break;
                } else {
                    const uint32_t li = sym - 257;
                    if (li >= kLenBase.size()) throw std::runtime_error("Invalid length symbol in DEFLATE");
                    const uint32_t length = kLenBase[li] + br.readBits(kLenExtra[li]);
                    const uint16_t dsym = dist.decode(br);
                    if (dsym >= kDistBase.size()) throw std::runtime_error("Invalid distance symbol in DEFLATE");
                    const uint32_t distance = kDistBase[dsym] + br.readBits(kDistExtra[dsym]);
                    if (distance == 0 || distance > out.size()) throw std::runtime_error("Invalid back-reference in DEFLATE");
                    const size_t start = out.size() - distance;
                    out.reserve(out.size() + length);
                    for (uint32_t k = 0; k < length; ++k) {
                        out.push_back(out[start + k]);
                    }
                }
            }
        } else {
            throw std::runtime_error("Invalid DEFLATE block type");
        }
    }
}

inline bool isSafeRelativeZipPath(std::string_view name) {
    if (name.empty() || name[0] == '/' || name[0] == '\\') return false;
    if (name.find(':') != std::string_view::npos) return false;
    size_t pos = 0;
    while (pos < name.size()) {
        const size_t sep = name.find_first_of("/\\", pos);
        const auto part = (sep == std::string_view::npos) ? name.substr(pos) : name.substr(pos, sep - pos);
        if (part == "..") return false;
        if (sep == std::string_view::npos) break;
        pos = sep + 1;
    }
    return true;
}

} // namespace detail

struct ZipEntry {
    std::string name;
    uint16_t method = 0;
    uint32_t crc = 0;
    uint32_t compSize = 0;
    uint32_t uncompSize = 0;
    uint32_t localHeaderOffset = 0;
};

class ZipArchive {
public:
    explicit ZipArchive(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open zip archive: " + path.string());
        const auto sz = in.tellg();
        if (sz < 22) throw std::runtime_error("Zip archive is too small");
        bytes_.resize(static_cast<size_t>(sz));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(bytes_.data()), sz))
            throw std::runtime_error("Failed reading zip archive");
        parseCentralDirectory();
    }

    explicit ZipArchive(std::vector<uint8_t> data) : bytes_(std::move(data)) {
        if (bytes_.size() < 22) throw std::runtime_error("Zip archive is too small");
        parseCentralDirectory();
    }

    const std::vector<ZipEntry>& entries() const { return entries_; }

    std::vector<uint8_t> readEntry(const ZipEntry& e) const {
        if (size_t(e.localHeaderOffset) + 30 > bytes_.size())
            throw std::runtime_error("Zip local header out of bounds");
        const uint8_t* lh = bytes_.data() + e.localHeaderOffset;
        if (detail::rd32(lh) != 0x04034b50u)
            throw std::runtime_error("Invalid zip local file header signature");
        const uint16_t nameLen = detail::rd16(lh + 26);
        const uint16_t extraLen = detail::rd16(lh + 28);
        const size_t dataOff = size_t(e.localHeaderOffset) + 30 + nameLen + extraLen;
        if (dataOff + e.compSize > bytes_.size())
            throw std::runtime_error("Zip entry payload out of bounds");

        const std::span<const uint8_t> comp(bytes_.data() + dataOff, e.compSize);
        std::vector<uint8_t> out;
        if (e.method == 0) {
            out.assign(comp.begin(), comp.end());
        } else if (e.method == 8) {
            detail::inflateRaw(comp, out, e.uncompSize);
        } else {
            throw std::runtime_error("Unsupported zip compression method: " + std::to_string(e.method));
        }
        if (out.size() != e.uncompSize)
            throw std::runtime_error("Zip entry size mismatch: " + e.name);
        if (crc32(out) != e.crc)
            throw std::runtime_error("Zip entry CRC-32 mismatch: " + e.name);
        return out;
    }

    void extractAll(const std::filesystem::path& destDir) const {
        std::filesystem::create_directories(destDir);
        for (const auto& e : entries_) {
            if (e.name.empty() || e.name.back() == '/' || e.name.back() == '\\') continue;
            if (!detail::isSafeRelativeZipPath(e.name))
                throw std::runtime_error("Unsafe path in zip archive: " + e.name);
            const auto target = destDir / std::filesystem::path(std::u8string_view(
                reinterpret_cast<const char8_t*>(e.name.data()), e.name.size()));
            std::filesystem::create_directories(target.parent_path());
            const auto data = readEntry(e);
            std::ofstream out(target, std::ios::binary | std::ios::trunc);
            if (!out) throw std::runtime_error("Cannot create extracted file: " + target.string());
            if (!data.empty()) out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
            out.flush();
            if (!out) throw std::runtime_error("Failed writing extracted file: " + target.string());
        }
    }

private:
    void parseCentralDirectory() {
        const size_t maxBack = std::min<size_t>(bytes_.size(), 65557);
        size_t eocd = std::string::npos;
        for (size_t i = bytes_.size() - 22; ; --i) {
            if (detail::rd32(bytes_.data() + i) == 0x06054b50u) {
                const uint16_t commentLen = detail::rd16(bytes_.data() + i + 20);
                if (i + 22 + commentLen == bytes_.size()) {
                    eocd = i;
                    break;
                }
            }
            if (i == 0 || bytes_.size() - i >= maxBack) break;
        }
        if (eocd == std::string::npos) throw std::runtime_error("Zip EOCD signature not found");
        const uint16_t entryCount = detail::rd16(bytes_.data() + eocd + 10);
        const uint32_t cdSize = detail::rd32(bytes_.data() + eocd + 12);
        const uint32_t cdOff = detail::rd32(bytes_.data() + eocd + 16);
        if (size_t(cdOff) + cdSize > bytes_.size())
            throw std::runtime_error("Zip central directory out of bounds");

        size_t pos = cdOff;
        entries_.reserve(entryCount);
        for (uint16_t i = 0; i < entryCount; ++i) {
            if (pos + 46 > size_t(cdOff) + cdSize)
                throw std::runtime_error("Truncated zip central directory entry");
            const uint8_t* p = bytes_.data() + pos;
            if (detail::rd32(p) != 0x02014b50u)
                throw std::runtime_error("Invalid zip central directory signature");
            ZipEntry e;
            e.method = detail::rd16(p + 10);
            e.crc = detail::rd32(p + 16);
            e.compSize = detail::rd32(p + 20);
            e.uncompSize = detail::rd32(p + 24);
            const uint16_t nameLen = detail::rd16(p + 28);
            const uint16_t extraLen = detail::rd16(p + 30);
            const uint16_t commentLen = detail::rd16(p + 32);
            e.localHeaderOffset = detail::rd32(p + 42);
            if (pos + 46 + nameLen + extraLen + commentLen > size_t(cdOff) + cdSize)
                throw std::runtime_error("Zip central directory entry overflows directory");
            e.name.assign(reinterpret_cast<const char*>(p + 46), nameLen);
            entries_.push_back(std::move(e));
            pos += 46 + nameLen + extraLen + commentLen;
        }
    }

    std::vector<uint8_t> bytes_;
    std::vector<ZipEntry> entries_;
};

} // namespace ckn::minizip

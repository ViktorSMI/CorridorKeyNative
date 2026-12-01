#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include "Weights.h"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ckn {
struct Weights::Mapping {
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    const std::byte* data = nullptr;
    uint64_t size = 0;
    explicit Mapping(const std::filesystem::path& path) {
        file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open weights: " + path.string());
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file, &length) || length.QuadPart < 10) { CloseHandle(file); file = INVALID_HANDLE_VALUE; throw std::runtime_error("Weights file is truncated"); }
        size = uint64_t(length.QuadPart);
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) data = static_cast<const std::byte*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) {
            if (mapping) CloseHandle(mapping);
            CloseHandle(file); file = INVALID_HANDLE_VALUE; mapping = nullptr;
            throw std::runtime_error("Cannot map weights into memory");
        }
    }
    ~Mapping() { if (data) UnmapViewOfFile(data); if (mapping) CloseHandle(mapping); if (file != INVALID_HANDLE_VALUE) CloseHandle(file); }
};
namespace {
class Header {
    std::string_view text;
    size_t position = 0;
public:
    explicit Header(std::string_view value) : text(value) {}
    [[noreturn]] void fail(const char* why) const { throw std::runtime_error(std::string("Invalid safetensors header: ") + why); }
    void space() { while (position < text.size() && (text[position] == ' ' || text[position] == '\t' || text[position] == '\r' || text[position] == '\n')) ++position; }
    bool take(char c) { space(); if (position < text.size() && text[position] == c) { ++position; return true; } return false; }
    void expect(char c) { if (!take(c)) fail("unexpected token"); }
    uint64_t integer() {
        space(); size_t begin = position;
        while (position < text.size() && text[position] >= '0' && text[position] <= '9') ++position;
        if (begin == position || (position - begin > 1 && text[begin] == '0')) fail("invalid unsigned integer");
        uint64_t value = 0;
        auto result = std::from_chars(text.data() + begin, text.data() + position, value);
        if (result.ec != std::errc{}) fail("integer overflow");
        return value;
    }
    uint32_t hex4() {
        uint32_t code = 0;
        for (int i = 0; i < 4; ++i) {
            if (position >= text.size()) fail("truncated Unicode escape");
            char c = text[position++];
            int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (digit < 0) fail("invalid Unicode escape");
            code = code * 16 + uint32_t(digit);
        }
        return code;
    }
    static void unicode(std::string& out, uint32_t code) {
        if (code < 0x80) out.push_back(char(code));
        else if (code < 0x800) { out.push_back(char(0xc0 | (code >> 6))); out.push_back(char(0x80 | (code & 63))); }
        else if (code < 0x10000) { out.push_back(char(0xe0 | (code >> 12))); out.push_back(char(0x80 | ((code >> 6) & 63))); out.push_back(char(0x80 | (code & 63))); }
        else { out.push_back(char(0xf0 | (code >> 18))); out.push_back(char(0x80 | ((code >> 12) & 63))); out.push_back(char(0x80 | ((code >> 6) & 63))); out.push_back(char(0x80 | (code & 63))); }
    }
    std::string string() {
        expect('"'); std::string value;
        while (position < text.size()) {
            unsigned char c = static_cast<unsigned char>(text[position++]);
            if (c == '"') return value;
            if (c < 32) fail("control character in string");
            if (c != '\\') { value.push_back(char(c)); continue; }
            if (position >= text.size()) fail("truncated string escape");
            c = static_cast<unsigned char>(text[position++]);
            switch (c) {
                case '"': case '\\': case '/': value.push_back(char(c)); break;
                case 'b': value.push_back('\b'); break; case 'f': value.push_back('\f'); break;
                case 'n': value.push_back('\n'); break; case 'r': value.push_back('\r'); break; case 't': value.push_back('\t'); break;
                case 'u': {
                    uint32_t code = hex4();
                    if (code >= 0xd800 && code <= 0xdbff) {
                        if (position + 2 > text.size() || text.substr(position, 2) != "\\u") fail("unpaired Unicode surrogate");
                        position += 2; uint32_t low = hex4();
                        if (low < 0xdc00 || low > 0xdfff) fail("invalid Unicode surrogate");
                        code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                    } else if (code >= 0xdc00 && code <= 0xdfff) fail("unpaired Unicode surrogate");
                    unicode(value, code); break;
                }
                default: fail("invalid string escape");
            }
        }
        fail("unterminated string");
    }
    void metadata() {
        expect('{'); if (take('}')) return;
        do { string(); expect(':'); string(); } while (take(','));
        expect('}');
    }
    std::vector<uint64_t> integers(size_t limit) {
        expect('['); std::vector<uint64_t> result;
        if (take(']')) return result;
        do { if (result.size() >= limit) fail("too many dimensions"); result.push_back(integer()); } while (take(','));
        expect(']'); return result;
    }
    bool finished() { space(); return position == text.size(); }
};
std::pair<WeightType, size_t> dtype(const std::string& name) {
    if (name == "F32") return {WeightType::F32, 4};
    if (name == "F16") return {WeightType::F16, 2};
    if (name == "BF16") return {WeightType::BF16, 2};
    if (name == "I64") return {WeightType::I64, 8};
    if (name == "I32") return {WeightType::I32, 4};
    if (name == "I16") return {WeightType::I16, 2};
    if (name == "I8") return {WeightType::I8, 1};
    if (name == "U8") return {WeightType::U8, 1};
    if (name == "BOOL") return {WeightType::Bool, 1};
    throw std::runtime_error("Unsupported safetensors dtype: " + name);
}
}
Weights::Weights(const std::filesystem::path& path) : mapping_(std::make_shared<Mapping>(path)) {
    uint64_t headerBytes = 0; std::memcpy(&headerBytes, mapping_->data, 8);
    if (headerBytes < 2 || headerBytes > 100000000 || headerBytes > mapping_->size - 8) throw std::runtime_error("Invalid safetensors header length");
    const uint64_t dataStart = headerBytes + 8, payload = mapping_->size - dataStart;
    Header parser(std::string_view(reinterpret_cast<const char*>(mapping_->data + 8), size_t(headerBytes)));
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    bool hadMetadata = false;
    parser.expect('{');
    if (!parser.take('}')) {
        do {
            std::string name = parser.string(); parser.expect(':');
            if (name == "__metadata__") {
                if (hadMetadata) parser.fail("duplicate metadata");
                hadMetadata = true; parser.metadata(); continue;
            }
            if (tensors_.contains(name)) parser.fail("duplicate tensor name");
            parser.expect('{');
            std::optional<std::string> type;
            std::optional<std::vector<uint64_t>> shape, offsets;
            if (!parser.take('}')) {
                do {
                    auto key = parser.string(); parser.expect(':');
                    if (key == "dtype" && !type) type = parser.string();
                    else if (key == "shape" && !shape) shape = parser.integers(32);
                    else if (key == "data_offsets" && !offsets) offsets = parser.integers(2);
                    else parser.fail("unknown or duplicate tensor field");
                } while (parser.take(','));
                parser.expect('}');
            }
            if (!type || !shape || !offsets || offsets->size() != 2) parser.fail("incomplete tensor descriptor");
            auto [kind, bytes] = dtype(*type);
            uint64_t count = 1;
            for (auto dimension : *shape) {
                if (dimension && count > UINT64_MAX / dimension) parser.fail("tensor shape overflow");
                count *= dimension;
            }
            uint64_t begin = (*offsets)[0], end = (*offsets)[1];
            if (begin > end || end > payload || count > UINT64_MAX / bytes || count * bytes != end - begin) parser.fail("tensor byte range does not match its shape");
            ranges.emplace_back(begin, end);
            tensors_.emplace(std::move(name), Weight{kind, std::move(*shape), std::span(mapping_->data + dataStart + begin, size_t(end - begin))});
        } while (parser.take(','));
        parser.expect('}');
    }
    if (!parser.finished()) parser.fail("trailing data after header");
    std::sort(ranges.begin(), ranges.end());
    uint64_t previous = 0;
    for (auto [begin, end] : ranges) { if (begin != previous) parser.fail("overlapping tensors or unindexed bytes"); previous = end; }
    if (previous != payload) parser.fail("unindexed tensor payload");
}
const Weight& Weights::at(const std::string& name) const {
    auto found = tensors_.find(name);
    if (found == tensors_.end()) throw std::runtime_error("Weight tensor is missing: " + name);
    return found->second;
}
uint64_t Weights::fileBytes() const { return mapping_->size; }
}

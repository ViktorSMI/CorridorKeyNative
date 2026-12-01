#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include "ShotCache.h"
#include "Engine/Common/FastHash.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Image/ExrCodec.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ckn {
namespace {

constexpr const char* kManifestName = ".corridorkey-render.json";

size_t availableMemory() {
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) throw std::runtime_error("Cannot read the system memory budget");
    return size_t(std::min(memory.ullAvailPhys, memory.ullAvailPageFile));
}

void writeU32(std::vector<std::byte>& out, uint32_t v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

uint32_t readU32(std::span<const std::byte> in, size_t offset) {
    if (offset > in.size() || in.size() - offset < 4) throw std::runtime_error("Corrupt compressed prediction header");
    uint32_t v = 0;
    std::memcpy(&v, in.data() + offset, 4);
    return v;
}

void encodeRlePlane(std::span<const uint8_t> src, std::vector<std::byte>& out) {
    const size_t n = src.size();
    const size_t start = out.size();
    out.push_back(std::byte{1});
    const size_t lenPos = out.size();
    writeU32(out, 0);
    const size_t payloadStart = out.size();

    size_t i = 0;
    while (i < n) {
        size_t run = 1;
        while (i + run < n && run < 130 && src[i + run] == src[i]) ++run;
        if (run >= 3) {
            out.push_back(std::byte(uint8_t(128u + (run - 3u))));
            out.push_back(std::byte(src[i]));
            i += run;
            continue;
        }
        const size_t litStart = i;
        while (i < n && (i - litStart) < 128) {
            if (i + 2 < n && src[i] == src[i + 1] && src[i] == src[i + 2]) break;
            ++i;
        }
        const size_t litLen = i - litStart;
        out.push_back(std::byte(uint8_t(litLen - 1u)));
        const size_t dst = out.size();
        out.resize(dst + litLen);
        std::memcpy(out.data() + dst, src.data() + litStart, litLen);
        if (out.size() - payloadStart >= n) {
            out.resize(start);
            out.push_back(std::byte{0});
            const size_t rawDst = out.size();
            out.resize(rawDst + n);
            std::memcpy(out.data() + rawDst, src.data(), n);
            return;
        }
    }
    const uint32_t encodedLen = uint32_t(out.size() - payloadStart);
    std::memcpy(out.data() + lenPos, &encodedLen, 4);
}

size_t decodeRlePlane(std::span<const std::byte> in, size_t offset, std::span<uint8_t> dst) {
    if (offset >= in.size()) throw std::runtime_error("Truncated compressed prediction plane");
    const uint8_t mode = uint8_t(in[offset++]);
    if (mode == 0) {
        if (in.size() - offset < dst.size()) throw std::runtime_error("Truncated raw prediction plane");
        std::memcpy(dst.data(), in.data() + offset, dst.size());
        return offset + dst.size();
    }
    if (mode != 1) throw std::runtime_error("Invalid compressed prediction plane mode");
    const uint32_t encodedLen = readU32(in, offset);
    offset += 4;
    if (in.size() - offset < encodedLen) throw std::runtime_error("Truncated RLE prediction plane");
    const size_t end = offset + encodedLen;
    size_t outPos = 0;
    while (offset < end) {
        const uint8_t ctrl = uint8_t(in[offset++]);
        if (ctrl < 128) {
            const size_t len = size_t(ctrl) + 1;
            if (end - offset < len || dst.size() - outPos < len) throw std::runtime_error("Corrupt RLE literal run");
            std::memcpy(dst.data() + outPos, in.data() + offset, len);
            offset += len;
            outPos += len;
        } else {
            const size_t run = size_t(ctrl - 128) + 3;
            if (offset >= end || dst.size() - outPos < run) throw std::runtime_error("Corrupt RLE repeat run");
            const uint8_t value = uint8_t(in[offset++]);
            std::memset(dst.data() + outPos, value, run);
            outPos += run;
        }
    }
    if (outPos != dst.size()) throw std::runtime_error("Decoded prediction plane length mismatch");
    return offset;
}

std::atomic<uint64_t> tempCounter{0};

std::wstring tempDirectory() {
    wchar_t path[MAX_PATH + 2]{};
    const DWORD len = GetTempPathW(MAX_PATH + 1, path);
    if (!len || len > MAX_PATH) throw std::runtime_error("Cannot locate temporary directory for shot cache");
    return std::wstring(path, len);
}

void writeExactAt(HANDLE file, uint64_t offset, std::span<const std::byte> data) {
    size_t writtenTotal = 0;
    while (writtenTotal < data.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(data.size() - writtenTotal, size_t(64) << 20));
        OVERLAPPED ov{};
        const uint64_t pos = offset + writtenTotal;
        ov.Offset = DWORD(pos & 0xffffffffull);
        ov.OffsetHigh = DWORD(pos >> 32);
        DWORD written = 0;
        if (!WriteFile(file, data.data() + writtenTotal, chunk, &written, &ov) || written != chunk)
            throw std::runtime_error("Failed writing spilled shot cache frame to temporary disk file");
        writtenTotal += written;
    }
}

void readExactAt(HANDLE file, uint64_t offset, std::span<std::byte> data) {
    size_t readTotal = 0;
    while (readTotal < data.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(data.size() - readTotal, size_t(64) << 20));
        OVERLAPPED ov{};
        const uint64_t pos = offset + readTotal;
        ov.Offset = DWORD(pos & 0xffffffffull);
        ov.OffsetHigh = DWORD(pos >> 32);
        DWORD got = 0;
        if (!ReadFile(file, data.data() + readTotal, chunk, &got, &ov) || got != chunk)
            throw std::runtime_error("Failed reading spilled shot cache frame from temporary disk file");
        readTotal += got;
    }
}

void writeTextFileAtomic(const std::filesystem::path& path, std::string_view text) {
    auto tmp = path;
    tmp += L".tmp";
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot write cache manifest: " + path.string());
    struct Closer { HANDLE f; ~Closer() { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); } } closer{h};
    DWORD written = 0;
    if (!text.empty() && (!WriteFile(h, text.data(), DWORD(text.size()), &written, nullptr) || written != text.size()))
        throw std::runtime_error("Failed writing cache manifest");
    CloseHandle(closer.f);
    closer.f = INVALID_HANDLE_VALUE;
    if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        throw std::runtime_error("Cannot finalize cache manifest");
    }
}

std::optional<std::string> readTextFile(const std::filesystem::path& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return std::nullopt;
    struct Closer { HANDLE f; ~Closer() { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); } } closer{h};
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0 || sz.QuadPart > (64ll << 20)) return std::nullopt;
    std::string text(size_t(sz.QuadPart), '\0');
    DWORD got = 0;
    if (!ReadFile(h, text.data(), DWORD(text.size()), &got, nullptr) || got != text.size()) return std::nullopt;
    return text;
}

bool isReparsePoint(const std::filesystem::path& p) {
    const DWORD attrs = GetFileAttributesW(p.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
}

std::string exrFrameFileName(int64_t frame) {
    char buf[64];
    if (frame < 0) std::snprintf(buf, sizeof(buf), "ck2_n%06lld.exr", static_cast<long long>(-frame));
    else std::snprintf(buf, sizeof(buf), "ck2_%06lld.exr", static_cast<long long>(frame));
    return buf;
}

std::string toHex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

bool parseHex64(std::string_view s, uint64_t& out) {
    if (s.empty() || s.size() > 16) return false;
    uint64_t v = 0;
    for (char ch : s) {
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= uint64_t(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= uint64_t(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= uint64_t(ch - 'A' + 10);
        else return false;
    }
    out = v;
    return true;
}

std::string jsonEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else if (ch < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(ch));
            out += buf;
        } else {
            out.push_back(char(ch));
        }
    }
    return out;
}

std::string pathToUtf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path utf8ToPath(std::string_view s) {
    return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

// Minimal, strict, zero-dependency JSON parser for .corridorkey-render.json manifests.
struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal, std::less<>> obj;

    const JsonVal* get(std::string_view key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    std::string_view src;
    size_t pos = 0;

    void skipWs() {
        while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) ++pos;
    }
    bool consume(char c) {
        skipWs();
        if (pos < src.size() && src[pos] == c) { ++pos; return true; }
        return false;
    }
    bool parseString(std::string& out) {
        skipWs();
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            char c = src[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= src.size()) return false;
                char e = src[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (src.size() - pos < 4) return false;
                        uint64_t code = 0;
                        if (!parseHex64(src.substr(pos, 4), code)) return false;
                        pos += 4;
                        if (code < 0x80) out.push_back(char(code));
                        else out.push_back('?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parseValue(JsonVal& out) {
        skipWs();
        if (pos >= src.size()) return false;
        const char c = src[pos];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parseString(out.str);
        }
        if (c == '{') {
            ++pos;
            out.kind = JsonVal::Kind::Object;
            skipWs();
            if (consume('}')) return true;
            while (true) {
                std::string key;
                if (!parseString(key) || !consume(':')) return false;
                JsonVal val;
                if (!parseValue(val)) return false;
                out.obj.emplace(std::move(key), std::move(val));
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos;
            out.kind = JsonVal::Kind::Array;
            skipWs();
            if (consume(']')) return true;
            while (true) {
                JsonVal val;
                if (!parseValue(val)) return false;
                out.arr.push_back(std::move(val));
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (src.substr(pos, 4) == "true") { pos += 4; out.kind = JsonVal::Kind::Bool; out.b = true; return true; }
        if (src.substr(pos, 5) == "false") { pos += 5; out.kind = JsonVal::Kind::Bool; out.b = false; return true; }
        if (src.substr(pos, 4) == "null") { pos += 4; out.kind = JsonVal::Kind::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const size_t start = pos;
            if (src[pos] == '-') ++pos;
            while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            if (pos < src.size() && src[pos] == '.') {
                ++pos;
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
                ++pos;
                if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) ++pos;
                while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') ++pos;
            }
            try {
                out.num = std::stod(std::string(src.substr(start, pos - start)));
                out.kind = JsonVal::Kind::Number;
                return std::isfinite(out.num);
            } catch (...) {
                return false;
            }
        }
        return false;
    }
};

std::string_view trimView(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

std::optional<std::filesystem::path> envPath(const wchar_t* name) {
    wchar_t buf[32768]{};
    const DWORD len = GetEnvironmentVariableW(name, buf, 32768);
    if (len > 0 && len < 32768) return std::filesystem::path(std::wstring_view(buf, len));
    return std::nullopt;
}

} // namespace

std::optional<std::filesystem::path> parseResolveCacheDir(std::string_view configText) {
    int cacheFsNo = 1;
    std::string cacheDir = "CacheClip";
    std::map<int, std::string> fsRoots;

    size_t pos = 0;
    while (pos < configText.size()) {
        size_t nl = configText.find('\n', pos);
        if (nl == std::string_view::npos) nl = configText.size();
        const std::string_view line = trimView(configText.substr(pos, nl - pos));
        pos = nl + 1;
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;
        const std::string_view key = trimView(line.substr(0, eq));
        const std::string_view val = trimView(line.substr(eq + 1));
        if (key == "RenderCaching.FsNo") {
            try { cacheFsNo = std::stoi(std::string(val)); } catch (...) {}
        } else if (key == "RenderCaching.CacheDir" && !val.empty()) {
            cacheDir = std::string(val);
        } else if (key.starts_with("Site.1.FS.") && key.ends_with(".Root")) {
            const std::string_view mid = key.substr(10, key.size() - 15);
            try {
                const int idx = std::stoi(std::string(mid));
                if (!val.empty()) fsRoots[idx] = std::string(val);
            } catch (...) {}
        }
    }

    const auto cacheDirPath = utf8ToPath(cacheDir);
    if (cacheDirPath.is_absolute()) {
        return cacheDirPath / "CorridorKeyNative";
    }

    auto validRoot = [](std::string_view r) -> bool {
        if (r.empty() || r == "ResolveVirtual") return false;
        const auto p = utf8ToPath(r);
        return p.is_absolute();
    };

    std::string chosen;
    if (auto it = fsRoots.find(cacheFsNo); it != fsRoots.end() && validRoot(it->second)) {
        chosen = it->second;
    } else {
        for (const auto& [idx, r] : fsRoots) {
            if (validRoot(r)) { chosen = r; break; }
        }
    }
    if (chosen.empty()) return std::nullopt;
    return utf8ToPath(chosen) / cacheDirPath / "CorridorKeyNative";
}

std::optional<std::filesystem::path> detectResolveCacheDir() {
    std::error_code ec;
    for (const wchar_t* env : {L"APPDATA", L"PROGRAMDATA"}) {
        const auto base = envPath(env);
        if (!base) continue;
        const auto cfg = *base / "Blackmagic Design" / "DaVinci Resolve" / "Preferences" / "config.dat";
        const auto text = readTextFile(cfg);
        if (!text) continue;
        const auto parsed = parseResolveCacheDir(*text);
        if (!parsed) continue;
        // Ensure the parent Media Storage / CacheClip volume actually exists and is writable.
        auto probe = parsed->parent_path();
        while (!probe.empty() && !std::filesystem::exists(probe, ec)) probe = probe.parent_path();
        if (!probe.empty() && std::filesystem::is_directory(probe, ec) && !isReparsePoint(probe)) {
            return parsed;
        }
    }
    return std::nullopt;
}

std::filesystem::path defaultCacheRoot() {
    if (const auto resolveCache = detectResolveCacheDir()) return *resolveCache;
    if (const auto local = envPath(L"LOCALAPPDATA")) return *local / "CorridorKeyNative" / "cache";
    return std::filesystem::path(tempDirectory()) / "CorridorKeyNative" / "cache";
}

std::string formatByteSize(uint64_t bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = kMiB * 1024.0;
    char buf[64];
    if (double(bytes) < kGiB) std::snprintf(buf, sizeof(buf), "%.1f MiB", double(bytes) / kMiB);
    else std::snprintf(buf, sizeof(buf), "%.2f GiB", double(bytes) / kGiB);
    return buf;
}

CacheFolderUsage measureCacheFolder(const std::filesystem::path& root) {
    CacheFolderUsage usage{};
    std::error_code ec;
    if (root.empty() || !std::filesystem::is_directory(root, ec) || isReparsePoint(root)) return usage;
    usage.exists = true;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) break;
        const auto p = entry.path();
        if (!entry.is_directory(ec) || isReparsePoint(p)) continue;
        if (!std::filesystem::is_regular_file(p / kManifestName, ec)) continue;
        uint64_t folderBytes = 0;
        size_t exrs = 0;
        for (const auto& f : std::filesystem::directory_iterator(p, ec)) {
            if (ec) break;
            if (!f.is_regular_file(ec) || isReparsePoint(f.path())) continue;
            folderBytes += f.file_size(ec);
            const auto ext = f.path().extension().wstring();
            if (ext == L".exr" || ext == L".EXR") ++exrs;
        }
        if (exrs > 0) {
            ++usage.shots;
            usage.bytes += folderBytes;
        }
    }
    return usage;
}

bool clearPersistentNodeCache(const std::filesystem::path& nodeDir) {
    std::error_code ec;
    if (nodeDir.empty() || !std::filesystem::is_directory(nodeDir, ec) || isReparsePoint(nodeDir)) return false;
    // Safety invariant: never touch a folder that does not carry our own manifest.
    if (!std::filesystem::is_regular_file(nodeDir / kManifestName, ec)) return false;
    for (const auto& entry : std::filesystem::directory_iterator(nodeDir, ec)) {
        if (ec) break;
        const auto p = entry.path();
        if (!entry.is_regular_file(ec) || isReparsePoint(p)) continue;
        const auto name = p.filename().string();
        const bool ours = name == kManifestName
            || (name.rfind("ck2_", 0) == 0 && (name.ends_with(".exr") || name.ends_with(".tmp")))
            || name == std::string(kManifestName) + ".tmp";
        if (ours) std::filesystem::remove(p, ec);
    }
    if (std::filesystem::is_empty(nodeDir, ec)) std::filesystem::remove(nodeDir, ec);
    return true;
}

SourceStamp sourceStamp(const Frame& source, std::span<const float> hint) {
    const uint64_t geometry = (uint64_t(source.width) << 32) | uint32_t(source.height);
    return {
        fastHash64(std::as_bytes(std::span<const float>(source.rgba)), 14695981039346656037ull ^ geometry),
        hint.empty() ? uint64_t(0) : fastHash64(std::as_bytes(hint), hint.size())
    };
}

namespace {
std::vector<std::byte> compressPredictionSpan(int width, int height, std::span<const uint16_t> rgba) {
    if (width <= 0 || height <= 0 || rgba.size() != size_t(width) * height * 4)
        throw std::invalid_argument("Invalid prediction geometry for compression");
    const size_t totalPixels = size_t(width) * height;
    const size_t tileCount = std::clamp((totalPixels + 65535) / 65536, size_t(1), workerCount());
    std::vector<std::vector<std::byte>> tiles(tileCount);

    parallelFor(tileCount, 1, [&](size_t tb, size_t te) {
        std::vector<uint8_t> plane;
        for (size_t tile = tb; tile < te; ++tile) {
            const size_t pBegin = tile * totalPixels / tileCount;
            const size_t pEnd = (tile + 1) * totalPixels / tileCount;
            const size_t count = pEnd - pBegin;
            plane.resize(count);
            auto& out = tiles[tile];
            out.reserve(count * 5);
            const uint16_t* src = rgba.data() + pBegin * 4;
            for (int ch = 0; ch < 4; ++ch) {
                for (size_t i = 0; i < count; ++i) plane[i] = uint8_t(src[i * 4 + ch] >> 8);
                encodeRlePlane(plane, out);
                for (size_t i = 0; i < count; ++i) plane[i] = uint8_t(src[i * 4 + ch] & 0xffu);
                encodeRlePlane(plane, out);
            }
        }
    });

    const size_t headerBytes = 4 + (tileCount + 1) * 4;
    size_t totalBytes = headerBytes;
    for (const auto& t : tiles) totalBytes += t.size();
    std::vector<std::byte> packed(totalBytes);
    const uint32_t tc32 = uint32_t(tileCount);
    std::memcpy(packed.data(), &tc32, 4);
    uint32_t cursor = uint32_t(headerBytes);
    for (size_t i = 0; i < tileCount; ++i) {
        std::memcpy(packed.data() + 4 + i * 4, &cursor, 4);
        std::memcpy(packed.data() + cursor, tiles[i].data(), tiles[i].size());
        cursor += uint32_t(tiles[i].size());
    }
    std::memcpy(packed.data() + 4 + tileCount * 4, &cursor, 4);
    return packed;
}
} // namespace

std::vector<std::byte> compressPrediction(const Prediction& prediction) {
    return compressPredictionSpan(prediction.width, prediction.height, prediction.rgba);
}

Prediction decompressPrediction(std::span<const std::byte> compressed, int width, int height) {
    if (width <= 0 || height <= 0) throw std::invalid_argument("Invalid decompression geometry");
    const uint32_t tileCount = readU32(compressed, 0);
    if (!tileCount || compressed.size() < size_t(4) + (size_t(tileCount) + 1) * 4)
        throw std::runtime_error("Invalid compressed prediction tile directory");
    std::vector<uint32_t> offsets(tileCount + 1);
    for (size_t i = 0; i <= tileCount; ++i) offsets[i] = readU32(compressed, 4 + i * 4);
    if (offsets.back() != compressed.size()) throw std::runtime_error("Compressed prediction size mismatch");

    const size_t totalPixels = size_t(width) * height;
    Prediction output{width, height, std::vector<uint16_t>(totalPixels * 4)};

    parallelFor(tileCount, 1, [&](size_t tb, size_t te) {
        std::vector<uint8_t> hi, lo;
        for (size_t tile = tb; tile < te; ++tile) {
            const size_t pBegin = tile * totalPixels / tileCount;
            const size_t pEnd = (tile + 1) * totalPixels / tileCount;
            const size_t count = pEnd - pBegin;
            hi.resize(count);
            lo.resize(count);
            const auto slice = compressed.subspan(offsets[tile], offsets[tile + 1] - offsets[tile]);
            size_t pos = 0;
            uint16_t* dst = output.rgba.data() + pBegin * 4;
            for (int ch = 0; ch < 4; ++ch) {
                pos = decodeRlePlane(slice, pos, hi);
                pos = decodeRlePlane(slice, pos, lo);
                for (size_t i = 0; i < count; ++i)
                    dst[i * 4 + ch] = uint16_t((uint16_t(hi[i]) << 8) | uint16_t(lo[i]));
            }
        }
    });
    return output;
}

ShotCache::ShotCache(ShotSettings settings, size_t ramLimitOverride, std::filesystem::path persistentDir)
    : settings_(std::move(settings)),
      persistentDir_(std::move(persistentDir)),
      ramLimit_(ramLimitOverride ? ramLimitOverride : std::clamp(availableMemory() / 4, size_t(64) << 20, size_t(2) << 30)),
      explicitLimit_(ramLimitOverride != 0) {}

ShotCache::~ShotCache() {
    {
        std::lock_guard lock(mutex_);
        stopWriter_ = true;
    }
    queueCv_.notify_all();
    if (writerThread_.joinable()) writerThread_.join();
    if (spillHandle_) {
        CloseHandle(static_cast<HANDLE>(spillHandle_));
        spillHandle_ = nullptr;
    }
}

void ShotCache::ensureWriterStartedLocked() const {
    if (writerThread_.joinable()) return;
    stopWriter_ = false;
    writerThread_ = std::thread([this] { writerLoop(); });
}

void ShotCache::writerLoop() const {
    for (;;) {
        PendingJob job;
        {
            std::unique_lock lock(mutex_);
            queueCv_.wait(lock, [&] { return stopWriter_ || !writeQueue_.empty(); });
            if (writeQueue_.empty()) {
                if (stopWriter_) break;
                continue;
            }
            job = std::move(writeQueue_.front());
            writeQueue_.pop_front();
            ++activeJobs_;
        }

        try {
            bool stale = false;
            {
                std::lock_guard lock(mutex_);
                auto it = frames_.find(job.time);
                stale = (it == frames_.end() || it->second.pendingRaw != job.rgba);
            }
            if (!stale) {
                uint64_t exrBytes = 0;
                if (!job.exrPath.empty()) {
                    std::error_code ec;
                    std::filesystem::create_directories(job.exrPath.parent_path(), ec);
                    auto linearExr = predictionToLinearExr(job.width, job.height, *job.rgba);
                    writeExrHalfRgba(job.exrPath, linearExr);
                    exrBytes = std::filesystem::file_size(job.exrPath, ec);
                }
                auto compressed = std::make_shared<std::vector<std::byte>>(
                    compressPredictionSpan(job.width, job.height, *job.rgba));
                const size_t bytes = compressed->size();

                std::lock_guard lock(mutex_);
                if (auto it = frames_.find(job.time); it != frames_.end() && it->second.pendingRaw == job.rgba) {
                    auto& entry = it->second;
                    if (!job.exrPath.empty()) {
                        entry.diskSize = uint32_t(std::min<uint64_t>(exrBytes, UINT32_MAX));
                        diskBytes_ += exrBytes;
                    }
                    const bool systemLow = !explicitLimit_ && availableMemory() < (size_t(1) << 30) + bytes;
                    if (bytes <= ramLimit_ && !systemLow) {
                        if (ramBytes_ + bytes > ramLimit_) evictLruLocked(ramLimit_ - bytes);
                        entry.ramData = std::move(compressed);
                        lru_.push_front(job.time);
                        entry.lruIt = lru_.begin();
                        entry.inLru = true;
                        ramBytes_ += bytes;
                    } else if (entry.exrFile.empty()) {
                        writeToDiskLocked(entry, *compressed);
                    }
                    entry.pendingRaw.reset();
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex_);
            if (!writerError_) writerError_ = std::current_exception();
            if (auto it = frames_.find(job.time); it != frames_.end() && it->second.pendingRaw == job.rgba) {
                it->second.pendingRaw.reset();
            }
        }

        {
            std::lock_guard lock(mutex_);
            --activeJobs_;
        }
        spaceCv_.notify_all();
    }
}

void ShotCache::flush() const {
    std::exception_ptr err;
    {
        std::unique_lock lock(mutex_);
        spaceCv_.wait(lock, [&] { return writeQueue_.empty() && activeJobs_ == 0; });
        err = writerError_;
        writerError_ = nullptr;
    }
    if (err) std::rethrow_exception(err);
}

std::shared_ptr<ShotCache> ShotCache::loadPersistent(const std::filesystem::path& nodeDir,
                                                     const ShotSettings& expectedSettings,
                                                     size_t ramLimitOverride) {
    std::error_code ec;
    if (nodeDir.empty() || !std::filesystem::is_directory(nodeDir, ec) || isReparsePoint(nodeDir)) return nullptr;
    const auto text = readTextFile(nodeDir / kManifestName);
    if (!text) return nullptr;

    JsonParser parser{*text};
    JsonVal root;
    if (!parser.parseValue(root) || root.kind != JsonVal::Kind::Object) return nullptr;
    const auto* ver = root.get("version");
    if (!ver || ver->kind != JsonVal::Kind::Number || int(ver->num) != 1) return nullptr;

    const auto* sObj = root.get("settings");
    if (!sObj || sObj->kind != JsonVal::Kind::Object) return nullptr;
    auto reqBool = [&](std::string_view k, bool& dst) {
        const auto* v = sObj->get(k);
        if (!v || v->kind != JsonVal::Kind::Bool) return false;
        dst = v->b; return true;
    };
    auto reqNum = [&](std::string_view k, double& dst) {
        const auto* v = sObj->get(k);
        if (!v || v->kind != JsonVal::Kind::Number) return false;
        dst = v->num; return true;
    };
    auto reqStr = [&](std::string_view k, std::string& dst) {
        const auto* v = sObj->get(k);
        if (!v || v->kind != JsonVal::Kind::String) return false;
        dst = v->str; return true;
    };

    ShotSettings loaded{};
    std::string modelsUtf8;
    double hs = 0, ihs = 0, tr = 0, rf = 0, ir = 0;
    if (!reqStr("models", modelsUtf8) || !reqBool("linear", loaded.linear) ||
        !reqBool("hintConnected", loaded.hintConnected) || !reqNum("hintStrength", hs) ||
        !reqNum("temporalRadius", tr) || !reqBool("timeAwareness", loaded.timeAwareness) ||
        !reqBool("singleFrameHint", loaded.singleFrameHint) ||
        !reqBool("useReferenceFrame", loaded.useReferenceFrame) || !reqNum("referenceFrame", rf) ||
        !reqNum("internalHintStrength", ihs) || !reqNum("internalResolution", ir)) {
        return nullptr;
    }
    loaded.models = utf8ToPath(modelsUtf8);
    loaded.hintStrength = float(hs);
    loaded.temporalRadius = int(tr);
    loaded.referenceFrame = int64_t(rf);
    loaded.internalHintStrength = float(ihs);
    loaded.internalResolution = static_cast<InternalResolution>(std::clamp(int(ir), 0, 3));

    auto normPath = [](const std::filesystem::path& p) {
        std::error_code e;
        auto c = std::filesystem::weakly_canonical(p, e);
        return e ? p : c;
    };
    auto sameSettings = [&](const ShotSettings& a, const ShotSettings& b) {
        return normPath(a.models) == normPath(b.models)
            && a.linear == b.linear
            && a.hintConnected == b.hintConnected
            && std::abs(a.hintStrength - b.hintStrength) < 1e-4f
            && a.temporalRadius == b.temporalRadius
            && a.timeAwareness == b.timeAwareness
            && a.singleFrameHint == b.singleFrameHint
            && a.useReferenceFrame == b.useReferenceFrame
            && a.referenceFrame == b.referenceFrame
            && std::abs(a.internalHintStrength - b.internalHintStrength) < 1e-4f
            && a.internalResolution == b.internalResolution;
    };
    if (!sameSettings(loaded, expectedSettings)) return nullptr;

    auto cache = std::make_shared<ShotCache>(expectedSettings, ramLimitOverride, nodeDir);
    if (const auto* sc = root.get("autoScreenColor"); sc && sc->kind == JsonVal::Kind::Array && sc->arr.size() == 3) {
        if (sc->arr[0].kind == JsonVal::Kind::Number && sc->arr[1].kind == JsonVal::Kind::Number && sc->arr[2].kind == JsonVal::Kind::Number) {
            cache->autoScreen_ = std::array<float, 3>{float(sc->arr[0].num), float(sc->arr[1].num), float(sc->arr[2].num)};
        }
    }

    const auto* framesObj = root.get("frames");
    if (!framesObj || framesObj->kind != JsonVal::Kind::Object) return nullptr;
    for (const auto& [kStr, fVal] : framesObj->obj) {
        if (fVal.kind != JsonVal::Kind::Object) continue;
        int64_t frameTime = 0;
        try { frameTime = std::stoll(kStr); } catch (...) { continue; }
        const auto* fileV = fVal.get("file");
        const auto* wV = fVal.get("width");
        const auto* hV = fVal.get("height");
        const auto* imgV = fVal.get("imageStamp");
        const auto* hintV = fVal.get("hintStamp");
        if (!fileV || fileV->kind != JsonVal::Kind::String ||
            !wV || wV->kind != JsonVal::Kind::Number ||
            !hV || hV->kind != JsonVal::Kind::Number ||
            !imgV || imgV->kind != JsonVal::Kind::String ||
            !hintV || hintV->kind != JsonVal::Kind::String) continue;
        uint64_t imgStamp = 0, hintStamp = 0;
        if (!parseHex64(imgV->str, imgStamp) || !parseHex64(hintV->str, hintStamp)) continue;
        const auto exrPath = nodeDir / utf8ToPath(fileV->str);
        if (!std::filesystem::is_regular_file(exrPath, ec)) continue;
        const uint64_t fSize = std::filesystem::file_size(exrPath, ec);
        Entry entry;
        entry.stamp = {imgStamp, hintStamp};
        entry.width = int(wV->num);
        entry.height = int(hV->num);
        entry.exrFile = fileV->str;
        entry.diskSize = uint32_t(std::min<uint64_t>(fSize, UINT32_MAX));
        cache->diskBytes_ += fSize;
        cache->frames_.emplace(frameTime, std::move(entry));
    }
    return cache->frames_.empty() ? nullptr : cache;
}

void ShotCache::ensureSpillFileLocked() const {
    if (spillHandle_) return;
    std::filesystem::path spillDir;
    if (const auto resolveCache = detectResolveCacheDir()) {
        std::error_code ec;
        std::filesystem::create_directories(*resolveCache, ec);
        if (!ec && std::filesystem::is_directory(*resolveCache, ec)) spillDir = *resolveCache;
    }
    if (spillDir.empty()) spillDir = std::filesystem::path(tempDirectory());
    const DWORD pid = GetCurrentProcessId();
    for (int attempt = 0; attempt < 32; ++attempt) {
        const uint64_t seq = tempCounter.fetch_add(1, std::memory_order_relaxed);
        const auto path = spillDir / (L"ckn-shot-" + std::to_wstring(pid) + L"-" + std::to_wstring(seq) + L".tmp");
        HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                               FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
            spillHandle_ = h;
            return;
        }
    }
    throw std::runtime_error("Cannot create temporary spill file for long shot cache");
}

void ShotCache::writeToDiskLocked(Entry& entry, const std::vector<std::byte>& data) const {
    if (!persistentDir_.empty() && !entry.exrFile.empty()) return; // Already persisted as ck2_*.exr
    if (entry.diskOffset != UINT64_MAX) return;
    ensureSpillFileLocked();
    const uint64_t offset = diskBytes_;
    writeExactAt(static_cast<HANDLE>(spillHandle_), offset, data);
    entry.diskOffset = offset;
    entry.diskSize = uint32_t(data.size());
    diskBytes_ += data.size();
}

ShotCache::Blob ShotCache::readFromDiskLocked(const Entry& entry) const {
    if (!spillHandle_ || entry.diskOffset == UINT64_MAX)
        throw std::runtime_error("Spilled shot cache frame is missing on disk");
    auto data = std::make_shared<std::vector<std::byte>>(entry.diskSize);
    readExactAt(static_cast<HANDLE>(spillHandle_), entry.diskOffset, *data);
    return data;
}

void ShotCache::evictLruLocked(size_t targetBytes) const {
    while (ramBytes_ > targetBytes && !lru_.empty()) {
        const int64_t oldestTime = lru_.back();
        lru_.pop_back();
        auto it = frames_.find(oldestTime);
        if (it == frames_.end()) continue;
        auto& entry = it->second;
        entry.inLru = false;
        if (!entry.ramData) continue;
        writeToDiskLocked(entry, *entry.ramData);
        ramBytes_ -= entry.ramData->size();
        entry.ramData.reset();
    }
}

void ShotCache::writeManifestLocked() const {
    if (persistentDir_.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(persistentDir_, ec);
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{\n";
    os << "  \"version\": 1,\n";
    os << "  \"format\": \"openexr_rle_half_linear_rgba\",\n";
    os << "  \"settings\": {\n";
    os << "    \"models\": \"" << jsonEscape(pathToUtf8(settings_.models)) << "\",\n";
    os << "    \"linear\": " << (settings_.linear ? "true" : "false") << ",\n";
    os << "    \"hintConnected\": " << (settings_.hintConnected ? "true" : "false") << ",\n";
    os << "    \"hintStrength\": " << settings_.hintStrength << ",\n";
    os << "    \"temporalRadius\": " << settings_.temporalRadius << ",\n";
    os << "    \"timeAwareness\": " << (settings_.timeAwareness ? "true" : "false") << ",\n";
    os << "    \"singleFrameHint\": " << (settings_.singleFrameHint ? "true" : "false") << ",\n";
    os << "    \"useReferenceFrame\": " << (settings_.useReferenceFrame ? "true" : "false") << ",\n";
    os << "    \"referenceFrame\": " << settings_.referenceFrame << ",\n";
    os << "    \"internalHintStrength\": " << settings_.internalHintStrength << ",\n";
    os << "    \"internalResolution\": " << int(settings_.internalResolution) << "\n";
    os << "  },\n";
    if (autoScreen_) {
        os << "  \"autoScreenColor\": [" << (*autoScreen_)[0] << ", " << (*autoScreen_)[1] << ", " << (*autoScreen_)[2] << "],\n";
    }
    os << "  \"frames\": {\n";
    size_t idx = 0;
    for (const auto& [t, e] : frames_) {
        if (e.exrFile.empty()) continue;
        if (idx++ > 0) os << ",\n";
        os << "    \"" << t << "\": {\"file\": \"" << jsonEscape(e.exrFile)
           << "\", \"width\": " << e.width << ", \"height\": " << e.height
           << ", \"imageStamp\": \"" << toHex64(e.stamp.image)
           << "\", \"hintStamp\": \"" << toHex64(e.stamp.hint) << "\"}";
    }
    os << "\n  }\n}\n";
    writeTextFileAtomic(persistentDir_ / kManifestName, os.str());
}

void ShotCache::saveManifest() const {
    flush();
    std::lock_guard lock(mutex_);
    writeManifestLocked();
}

void ShotCache::setAutoScreenColor(std::array<float, 3> color) {
    std::lock_guard lock(mutex_);
    autoScreen_ = color;
}

std::optional<std::array<float, 3>> ShotCache::autoScreenColor() const {
    std::lock_guard lock(mutex_);
    return autoScreen_;
}

void ShotCache::checkFit(size_t frameCount, int width, int height) const {
    if (!frameCount || width <= 0 || height <= 0) throw std::invalid_argument("Invalid frame range or dimensions");
    const size_t rawFrameBytes = size_t(width) * height * 4 * sizeof(uint16_t);
    const bool needsDisk = !persistentDir_.empty() || (frameCount > ramLimit_ / rawFrameBytes);
    if (!needsDisk) return;

    std::filesystem::path probeDir = persistentDir_;
    if (probeDir.empty()) {
        if (const auto resolveCache = detectResolveCacheDir()) probeDir = *resolveCache;
        else probeDir = std::filesystem::path(tempDirectory());
    }
    {
        std::error_code ec;
        std::filesystem::create_directories(probeDir, ec);
        while (!probeDir.empty() && !std::filesystem::exists(probeDir, ec)) probeDir = probeDir.parent_path();
        if (probeDir.empty()) probeDir = std::filesystem::path(tempDirectory());
    }

    ULARGE_INTEGER freeAvail{};
    if (GetDiskFreeSpaceExW(probeDir.c_str(), &freeAvail, nullptr, nullptr)) {
        const uint64_t estDisk = uint64_t(frameCount) * uint64_t(rawFrameBytes);
        const uint64_t margin = uint64_t(512) << 20;
        if (freeAvail.QuadPart < estDisk / 2 + margin) {
            throw std::runtime_error("Not enough free disk space for shot cache (" +
                std::to_string(freeAvail.QuadPart >> 20) + " MiB free). Free space or shorten the frame range.");
        }
    }
}

void ShotCache::add(int64_t time, SourceStamp stamp, Prediction prediction) {
    {
        std::lock_guard lock(mutex_);
        if (frames_.contains(time)) throw std::logic_error("Shot frame was processed twice");
    }
    addOrReplace(time, stamp, std::move(prediction));
}

void ShotCache::addOrReplace(int64_t time, SourceStamp stamp, Prediction prediction) {
    if (prediction.width <= 0 || prediction.height <= 0 ||
        prediction.rgba.size() != size_t(prediction.width) * prediction.height * 4)
        throw std::invalid_argument("Invalid prediction geometry for shot cache");

    const int width = prediction.width, height = prediction.height;
    auto rawPtr = std::make_shared<std::vector<uint16_t>>(std::move(prediction.rgba));
    std::string exrName;
    std::filesystem::path exrPath;
    if (!persistentDir_.empty()) {
        exrName = exrFrameFileName(time);
        exrPath = persistentDir_ / utf8ToPath(exrName);
    }

    constexpr size_t kMaxPendingJobs = 3;
    std::exception_ptr pendingErr;
    {
        std::unique_lock lock(mutex_);
        spaceCv_.wait(lock, [&] { return writeQueue_.size() + activeJobs_ < kMaxPendingJobs || writerError_ != nullptr; });
        if (writerError_) {
            pendingErr = writerError_;
            writerError_ = nullptr;
        } else {
            if (auto existing = frames_.find(time); existing != frames_.end()) {
                auto& old = existing->second;
                if (old.inLru) { lru_.erase(old.lruIt); old.inLru = false; }
                if (old.ramData) { ramBytes_ -= old.ramData->size(); old.ramData.reset(); }
                if (!old.exrFile.empty()) diskBytes_ = diskBytes_ >= old.diskSize ? diskBytes_ - old.diskSize : 0;
                frames_.erase(existing);
            }

            Entry entry;
            entry.stamp = stamp;
            entry.width = width;
            entry.height = height;
            entry.pendingRaw = rawPtr;
            entry.exrFile = std::move(exrName);
            frames_.emplace(time, std::move(entry));

            writeQueue_.push_back(PendingJob{time, width, height, std::move(exrPath), std::move(rawPtr)});
            ensureWriterStartedLocked();
        }
    }
    if (pendingErr) std::rethrow_exception(pendingErr);
    queueCv_.notify_one();
}

bool ShotCache::hasFrame(int64_t time, const ShotSettings& settings, SourceStamp stamp) const {
    if (settings_ != settings) return false;
    std::lock_guard lock(mutex_);
    const auto it = frames_.find(time);
    return it != frames_.end() && it->second.stamp == stamp;
}

std::optional<Prediction> ShotCache::find(int64_t time, const ShotSettings& settings, SourceStamp stamp) const {
    if (settings_ != settings) return std::nullopt;
    RawHalf pendingRaw;
    Blob blob;
    std::filesystem::path exrPath;
    int width = 0, height = 0;
    {
        std::lock_guard lock(mutex_);
        const auto it = frames_.find(time);
        if (it == frames_.end() || it->second.stamp != stamp) return std::nullopt;
        auto& entry = it->second;
        width = entry.width;
        height = entry.height;
        if (entry.pendingRaw) {
            pendingRaw = entry.pendingRaw;
        } else if (entry.ramData) {
            blob = entry.ramData;
            if (entry.inLru) lru_.splice(lru_.begin(), lru_, entry.lruIt);
        } else if (!persistentDir_.empty() && !entry.exrFile.empty()) {
            exrPath = persistentDir_ / utf8ToPath(entry.exrFile);
        } else {
            blob = readFromDiskLocked(entry);
            const size_t bytes = blob->size();
            if (bytes <= ramLimit_) {
                if (ramBytes_ + bytes > ramLimit_) evictLruLocked(ramLimit_ - bytes);
                entry.ramData = blob;
                lru_.push_front(time);
                entry.lruIt = lru_.begin();
                entry.inLru = true;
                ramBytes_ += bytes;
            }
        }
    }
    if (pendingRaw) {
        return Prediction{width, height, *pendingRaw};
    }
    if (!exrPath.empty()) {
        auto exr = readExrHalfRgba(exrPath);
        Prediction pred{exr.width, exr.height, linearExrToPrediction(exr)};
        auto recompressed = std::make_shared<std::vector<std::byte>>(compressPrediction(pred));
        std::lock_guard lock(mutex_);
        if (auto it = frames_.find(time); it != frames_.end() && !it->second.ramData && !it->second.pendingRaw) {
            const size_t bytes = recompressed->size();
            if (bytes <= ramLimit_) {
                if (ramBytes_ + bytes > ramLimit_) evictLruLocked(ramLimit_ - bytes);
                it->second.ramData = std::move(recompressed);
                lru_.push_front(time);
                it->second.lruIt = lru_.begin();
                it->second.inLru = true;
                ramBytes_ += bytes;
            }
        }
        return pred;
    }
    return decompressPrediction(*blob, width, height);
}

size_t ShotCache::frames() const {
    std::lock_guard lock(mutex_);
    return frames_.size();
}
size_t ShotCache::ramBytes() const {
    flush();
    std::lock_guard lock(mutex_);
    return ramBytes_;
}
size_t ShotCache::diskBytes() const {
    flush();
    std::lock_guard lock(mutex_);
    return size_t(diskBytes_);
}
size_t ShotCache::spilledFrames() const {
    flush();
    std::lock_guard lock(mutex_);
    size_t count = 0;
    for (const auto& [t, e] : frames_) {
        if (!e.ramData && (e.diskOffset != UINT64_MAX || !e.exrFile.empty())) ++count;
    }
    return count;
}

} // namespace ckn

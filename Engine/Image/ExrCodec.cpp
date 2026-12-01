#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include "ExrCodec.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Image/Image.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ckn {
namespace {

constexpr uint8_t kExrMagic[4]{0x76, 0x2f, 0x31, 0x01};
constexpr uint32_t kExrVersion = 2; // OpenEXR 2.0 single-part scanline

void appendBytes(std::vector<uint8_t>& out, const void* data, size_t n) {
    const size_t pos = out.size();
    out.resize(pos + n);
    std::memcpy(out.data() + pos, data, n);
}

void appendU32(std::vector<uint8_t>& out, uint32_t v) { appendBytes(out, &v, 4); }
void appendI32(std::vector<uint8_t>& out, int32_t v) { appendBytes(out, &v, 4); }
void appendU64(std::vector<uint8_t>& out, uint64_t v) { appendBytes(out, &v, 8); }
void appendF32(std::vector<uint8_t>& out, float v) { appendBytes(out, &v, 4); }

void appendCString(std::vector<uint8_t>& out, std::string_view s) {
    appendBytes(out, s.data(), s.size());
    out.push_back(0);
}

void appendAttr(std::vector<uint8_t>& out, std::string_view name, std::string_view type, std::span<const uint8_t> payload) {
    appendCString(out, name);
    appendCString(out, type);
    appendI32(out, int32_t(payload.size()));
    appendBytes(out, payload.data(), payload.size());
}

// Official ILM OpenEXR RLE compressor (deinterleave even/odd bytes -> predictor -> signed RLE).
void exrRleCompress(std::span<const uint8_t> raw, std::vector<uint8_t>& scratch, std::vector<uint8_t>& packed) {
    const size_t n = raw.size();
    scratch.resize(n);
    const size_t half = (n + 1) / 2;
    uint8_t* t1 = scratch.data();
    uint8_t* t2 = scratch.data() + half;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 1u) == 0) *t1++ = raw[i];
        else *t2++ = raw[i];
    }
    int prev = scratch[0];
    for (size_t i = 1; i < n; ++i) {
        const int cur = scratch[i];
        scratch[i] = uint8_t((cur - prev + 128 + 256) & 0xff);
        prev = cur;
    }

    packed.clear();
    packed.reserve(n);
    size_t i = 0;
    while (i < n) {
        size_t run = 1;
        while (i + run < n && run < 128 && scratch[i + run] == scratch[i]) ++run;
        if (run >= 3) {
            packed.push_back(static_cast<uint8_t>(int8_t(run - 1)));
            packed.push_back(scratch[i]);
            i += run;
            continue;
        }
        const size_t litStart = i;
        while (i < n && (i - litStart) < 127) {
            if (i + 2 < n && scratch[i] == scratch[i + 1] && scratch[i] == scratch[i + 2]) break;
            ++i;
        }
        const size_t litLen = i - litStart;
        packed.push_back(static_cast<uint8_t>(int8_t(-int(litLen))));
        appendBytes(packed, scratch.data() + litStart, litLen);
        if (packed.size() >= n) {
            // Per OpenEXR spec: if compressed size >= raw size, store raw bytes directly.
            packed.assign(raw.begin(), raw.end());
            return;
        }
    }
    if (packed.size() >= n) packed.assign(raw.begin(), raw.end());
}

void exrRleDecompress(std::span<const uint8_t> packed, size_t rawSize, std::vector<uint8_t>& scratch, std::vector<uint8_t>& raw) {
    raw.resize(rawSize);
    if (packed.size() == rawSize) {
        std::memcpy(raw.data(), packed.data(), rawSize);
        return;
    }
    scratch.clear();
    scratch.reserve(rawSize);
    size_t inPos = 0;
    while (inPos < packed.size()) {
        const int8_t ctrl = static_cast<int8_t>(packed[inPos++]);
        if (ctrl < 0) {
            const size_t count = size_t(-int(ctrl));
            if (packed.size() - inPos < count || scratch.size() + count > rawSize)
                throw std::runtime_error("Corrupt OpenEXR RLE literal run");
            appendBytes(scratch, packed.data() + inPos, count);
            inPos += count;
        } else {
            const size_t count = size_t(ctrl) + 1;
            if (inPos >= packed.size() || scratch.size() + count > rawSize)
                throw std::runtime_error("Corrupt OpenEXR RLE repeat run");
            const uint8_t val = packed[inPos++];
            scratch.insert(scratch.end(), count, val);
        }
    }
    if (scratch.size() != rawSize) throw std::runtime_error("OpenEXR RLE scanline size mismatch");

    for (size_t i = 1; i < rawSize; ++i) {
        scratch[i] = uint8_t((int(scratch[i - 1]) + int(scratch[i]) - 128) & 0xff);
    }
    const size_t half = (rawSize + 1) / 2;
    const uint8_t* t1 = scratch.data();
    const uint8_t* t2 = scratch.data() + half;
    for (size_t i = 0; i < rawSize; ++i) {
        raw[i] = ((i & 1u) == 0) ? *t1++ : *t2++;
    }
}

void writeFileAll(const std::filesystem::path& path, std::span<const uint8_t> data) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open OpenEXR file for writing: " + path.string());
    struct Closer { HANDLE f; ~Closer() { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); } } closer{h};
    size_t offset = 0;
    while (offset < data.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(data.size() - offset, size_t(64) << 20));
        DWORD written = 0;
        if (!WriteFile(h, data.data() + offset, chunk, &written, nullptr) || written != chunk)
            throw std::runtime_error("Failed writing OpenEXR file: " + path.string());
        offset += written;
    }
}

std::vector<uint8_t> readFileAll(const std::filesystem::path& path) {
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open OpenEXR file for reading: " + path.string());
    struct Closer { HANDLE f; ~Closer() { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); } } closer{h};
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(h, &size) || size.QuadPart < 0 || uint64_t(size.QuadPart) > (uint64_t(2) << 30))
        throw std::runtime_error("Invalid OpenEXR file size: " + path.string());
    std::vector<uint8_t> buf(size_t(size.QuadPart));
    size_t offset = 0;
    while (offset < buf.size()) {
        const DWORD chunk = DWORD(std::min<size_t>(buf.size() - offset, size_t(64) << 20));
        DWORD got = 0;
        if (!ReadFile(h, buf.data() + offset, chunk, &got, nullptr) || got != chunk)
            throw std::runtime_error("Failed reading OpenEXR file: " + path.string());
        offset += got;
    }
    return buf;
}

template <typename T>
T readPod(std::span<const uint8_t> buf, size_t& pos) {
    if (pos > buf.size() || buf.size() - pos < sizeof(T)) throw std::runtime_error("Truncated OpenEXR file");
    T v{};
    std::memcpy(&v, buf.data() + pos, sizeof(T));
    pos += sizeof(T);
    return v;
}

std::string readCString(std::span<const uint8_t> buf, size_t& pos) {
    const size_t start = pos;
    while (pos < buf.size() && buf[pos] != 0) ++pos;
    if (pos >= buf.size()) throw std::runtime_error("Unterminated OpenEXR header string");
    std::string s(reinterpret_cast<const char*>(buf.data() + start), pos - start);
    ++pos;
    return s;
}

const std::array<uint16_t, 65536>& modelToLinearHalfLut() {
    static const auto lut = [] {
        std::array<uint16_t, 65536> t{};
        for (size_t i = 0; i < t.size(); ++i) {
            const float lin = decodeHdr(fromHalf(uint16_t(i)));
            t[i] = toHalf(std::isfinite(lin) ? std::clamp(lin, -65504.f, 65504.f) : 0.f);
        }
        return t;
    }();
    return lut;
}

const std::array<uint16_t, 65536>& linearToModelHalfLut() {
    static const auto lut = [] {
        std::array<uint16_t, 65536> t{};
        for (size_t i = 0; i < t.size(); ++i) {
            const float hdr = encodeHdr(fromHalf(uint16_t(i)));
            t[i] = toHalf(std::isfinite(hdr) ? std::clamp(hdr, -65504.f, 65504.f) : 0.f);
        }
        return t;
    }();
    return lut;
}

} // namespace

void writeExrHalfRgba(const std::filesystem::path& path, const HalfRgbaImage& image) {
    if (image.width <= 0 || image.height <= 0 ||
        image.rgba.size() != size_t(image.width) * image.height * 4)
        throw std::invalid_argument("Invalid HalfRgbaImage geometry for OpenEXR");

    const int w = image.width, h = image.height;
    std::vector<uint8_t> header;
    header.reserve(512);
    appendBytes(header, kExrMagic, 4);
    appendU32(header, kExrVersion);

    // channels attribute: strictly sorted A, B, G, R (HALF = 1)
    std::vector<uint8_t> chlist;
    for (const char* name : {"A", "B", "G", "R"}) {
        appendCString(chlist, name);
        appendI32(chlist, 1); // HALF
        const uint8_t flags[4]{0, 0, 0, 0};
        appendBytes(chlist, flags, 4);
        appendI32(chlist, 1); // xSampling
        appendI32(chlist, 1); // ySampling
    }
    chlist.push_back(0);
    appendAttr(header, "channels", "chlist", chlist);

    const uint8_t comp = 1; // RLE_COMPRESSION
    appendAttr(header, "compression", "compression", {&comp, 1});

    const int32_t box[4]{0, 0, w - 1, h - 1};
    appendAttr(header, "dataWindow", "box2i", {reinterpret_cast<const uint8_t*>(box), 16});
    appendAttr(header, "displayWindow", "box2i", {reinterpret_cast<const uint8_t*>(box), 16});

    const uint8_t lineOrder = 0; // INCREASING_Y
    appendAttr(header, "lineOrder", "lineOrder", {&lineOrder, 1});

    const float aspect = 1.0f;
    appendAttr(header, "pixelAspectRatio", "float", {reinterpret_cast<const uint8_t*>(&aspect), 4});

    const float center[2]{0.0f, 0.0f};
    appendAttr(header, "screenWindowCenter", "v2f", {reinterpret_cast<const uint8_t*>(center), 8});

    const float swWidth = 1.0f;
    appendAttr(header, "screenWindowWidth", "float", {reinterpret_cast<const uint8_t*>(&swWidth), 4});

    header.push_back(0); // end of header

    // Compress all scanlines in parallel (channels planar per scanline in A, B, G, R order).
    const size_t heightCount = static_cast<size_t>(h);
    std::vector<std::vector<uint8_t>> lines(heightCount);
    parallelFor(heightCount, 16, [&](size_t yb, size_t ye) {
        std::vector<uint8_t> raw(size_t(w) * 8);
        std::vector<uint8_t> scratch;
        for (size_t y = yb; y < ye; ++y) {
            const uint16_t* row = image.rgba.data() + y * size_t(w) * 4;
            uint16_t* dstA = reinterpret_cast<uint16_t*>(raw.data());
            uint16_t* dstB = dstA + w;
            uint16_t* dstG = dstB + w;
            uint16_t* dstR = dstG + w;
            for (int x = 0; x < w; ++x) {
                const uint16_t* p = row + size_t(x) * 4;
                dstR[x] = p[0];
                dstG[x] = p[1];
                dstB[x] = p[2];
                dstA[x] = p[3];
            }
            exrRleCompress(raw, scratch, lines[y]);
        }
    });

    const size_t offsetTableBytes = size_t(h) * 8;
    size_t totalBytes = header.size() + offsetTableBytes;
    for (int y = 0; y < h; ++y) totalBytes += 8 + lines[size_t(y)].size();

    std::vector<uint8_t> file;
    file.reserve(totalBytes);
    appendBytes(file, header.data(), header.size());

    uint64_t cursor = header.size() + offsetTableBytes;
    for (int y = 0; y < h; ++y) {
        appendU64(file, cursor);
        cursor += 8 + lines[size_t(y)].size();
    }
    for (int y = 0; y < h; ++y) {
        const auto& line = lines[size_t(y)];
        appendI32(file, y);
        appendI32(file, int32_t(line.size()));
        appendBytes(file, line.data(), line.size());
    }

    auto tmpPath = path;
    tmpPath += L".tmp";
    writeFileAll(tmpPath, file);
    if (!MoveFileExW(tmpPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmpPath.c_str());
        throw std::runtime_error("Cannot finalize OpenEXR file: " + path.string());
    }
}

HalfRgbaImage readExrHalfRgba(const std::filesystem::path& path) {
    const auto file = readFileAll(path);
    size_t pos = 0;
    if (file.size() < 8 || std::memcmp(file.data(), kExrMagic, 4) != 0)
        throw std::runtime_error("Not a valid OpenEXR file: " + path.string());
    pos = 4;
    const uint32_t ver = readPod<uint32_t>(file, pos);
    if ((ver & 0xffu) != 2 || (ver & 0xfffffe00u) != 0)
        throw std::runtime_error("Unsupported OpenEXR variant (only single-part scanline supported)");

    struct Chan { std::string name; int32_t type = 0; int dstIndex = -1; };
    std::vector<Chan> channels;
    uint8_t compression = 0;
    int32_t dataWindow[4]{0, 0, -1, -1};
    bool hasDataWindow = false;

    while (pos < file.size()) {
        if (file[pos] == 0) { ++pos; break; }
        const std::string name = readCString(file, pos);
        const std::string type = readCString(file, pos);
        const int32_t size = readPod<int32_t>(file, pos);
        if (size < 0 || size_t(size) > file.size() - pos) throw std::runtime_error("Corrupt OpenEXR attribute size");
        const size_t attrEnd = pos + size_t(size);
        if (name == "channels" && type == "chlist") {
            size_t cpos = pos;
            while (cpos < attrEnd && file[cpos] != 0) {
                Chan ch;
                ch.name = readCString(file, cpos);
                ch.type = readPod<int32_t>(file, cpos);
                cpos += 12; // pLinear + reserved[3] + xSampling + ySampling
                if (ch.name == "R") ch.dstIndex = 0;
                else if (ch.name == "G") ch.dstIndex = 1;
                else if (ch.name == "B") ch.dstIndex = 2;
                else if (ch.name == "A") ch.dstIndex = 3;
                channels.push_back(std::move(ch));
            }
        } else if (name == "compression" && size == 1) {
            compression = file[pos];
        } else if (name == "dataWindow" && size == 16) {
            std::memcpy(dataWindow, file.data() + pos, 16);
            hasDataWindow = true;
        }
        pos = attrEnd;
    }

    if (!hasDataWindow || channels.empty()) throw std::runtime_error("Incomplete OpenEXR header");
    if (compression != 0 && compression != 1) throw std::runtime_error("Unsupported OpenEXR compression mode");
    const int w = dataWindow[2] - dataWindow[0] + 1;
    const int h = dataWindow[3] - dataWindow[1] + 1;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) throw std::runtime_error("Invalid OpenEXR dimensions");

    size_t rowBytes = 0;
    std::vector<size_t> chOffsets(channels.size());
    for (size_t i = 0; i < channels.size(); ++i) {
        if (channels[i].type != 1) throw std::runtime_error("Expected HALF channels in OpenEXR cache");
        chOffsets[i] = rowBytes;
        rowBytes += size_t(w) * 2;
    }

    const size_t heightCount = static_cast<size_t>(h);
    std::vector<uint64_t> offsets(heightCount);
    for (int y = 0; y < h; ++y) offsets[size_t(y)] = readPod<uint64_t>(file, pos);

    HalfRgbaImage out{w, h, std::vector<uint16_t>(size_t(w) * h * 4, 0)};
    const int yMin = dataWindow[1];

    parallelFor(heightCount, 16, [&](size_t yb, size_t ye) {
        std::vector<uint8_t> scratch, raw;
        for (size_t idx = yb; idx < ye; ++idx) {
            size_t lp = size_t(offsets[idx]);
            const int32_t yCoord = readPod<int32_t>(file, lp);
            const int32_t packedSize = readPod<int32_t>(file, lp);
            if (yCoord < yMin || yCoord >= yMin + h || packedSize < 0 || size_t(packedSize) > file.size() - lp)
                throw std::runtime_error("Corrupt OpenEXR scanline block");
            const std::span<const uint8_t> payload(file.data() + lp, size_t(packedSize));
            if (compression == 1) {
                exrRleDecompress(payload, rowBytes, scratch, raw);
            } else {
                if (payload.size() != rowBytes) throw std::runtime_error("Invalid uncompressed OpenEXR scanline");
                raw.assign(payload.begin(), payload.end());
            }
            uint16_t* dstRow = out.rgba.data() + size_t(yCoord - yMin) * size_t(w) * 4;
            for (size_t ci = 0; ci < channels.size(); ++ci) {
                const int di = channels[ci].dstIndex;
                if (di < 0) continue;
                const uint16_t* srcCh = reinterpret_cast<const uint16_t*>(raw.data() + chOffsets[ci]);
                for (int x = 0; x < w; ++x) dstRow[size_t(x) * 4 + di] = srcCh[x];
            }
        }
    });
    return out;
}

HalfRgbaImage predictionToLinearExr(int width, int height, std::span<const uint16_t> modelRgba) {
    if (width <= 0 || height <= 0 || modelRgba.size() != size_t(width) * height * 4)
        throw std::invalid_argument("Invalid prediction geometry for EXR conversion");
    const auto& lut = modelToLinearHalfLut();
    const size_t pixels = size_t(width) * height;
    HalfRgbaImage out{width, height, std::vector<uint16_t>(pixels * 4)};
    parallelFor(pixels, 32768, [&](size_t pb, size_t pe) {
        const uint16_t* src = modelRgba.data();
        uint16_t* dst = out.rgba.data();
        for (size_t p = pb; p < pe; ++p) {
            const size_t i = p * 4;
            dst[i + 0] = lut[src[i + 0]];
            dst[i + 1] = lut[src[i + 1]];
            dst[i + 2] = lut[src[i + 2]];
            dst[i + 3] = src[i + 3]; // Alpha is exact FP16
        }
    });
    return out;
}

std::vector<uint16_t> linearExrToPrediction(const HalfRgbaImage& linearExr) {
    if (linearExr.width <= 0 || linearExr.height <= 0 ||
        linearExr.rgba.size() != size_t(linearExr.width) * linearExr.height * 4)
        throw std::invalid_argument("Invalid EXR geometry for prediction conversion");
    const auto& lut = linearToModelHalfLut();
    const size_t pixels = size_t(linearExr.width) * linearExr.height;
    std::vector<uint16_t> out(pixels * 4);
    parallelFor(pixels, 32768, [&](size_t pb, size_t pe) {
        const uint16_t* src = linearExr.rgba.data();
        uint16_t* dst = out.data();
        for (size_t p = pb; p < pe; ++p) {
            const size_t i = p * 4;
            dst[i + 0] = lut[src[i + 0]];
            dst[i + 1] = lut[src[i + 1]];
            dst[i + 2] = lut[src[i + 2]];
            dst[i + 3] = src[i + 3]; // Exact FP16 alpha
        }
    });
    return out;
}

} // namespace ckn

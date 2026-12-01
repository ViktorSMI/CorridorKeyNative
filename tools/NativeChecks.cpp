#include "Core/MiniZip.h"
#include "Core/ShimSupport.h"
#include "Engine/Image/ExrCodec.h"
#include "Engine/Image/Image.h"
#include "Engine/Weights/Weights.h"
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
struct Fixture {
    std::filesystem::path path;
    Fixture(const std::filesystem::path& dir, int index, const std::string& header, const std::vector<uint8_t>& payload) {
        path = dir / ("native-weights-" + std::to_string(index) + ".safetensors");
        if (std::filesystem::exists(path)) throw std::runtime_error("Refusing to overwrite a fixture");
        std::ofstream file(path, std::ios::binary);
        uint64_t length = header.size();
        file.write(reinterpret_cast<const char*>(&length), 8);
        file.write(header.data(), std::streamsize(header.size()));
        file.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
        if (!file) throw std::runtime_error("Cannot write weight fixture");
    }
    ~Fixture() { std::error_code error; std::filesystem::remove(path, error); }
};
void rejected(const std::filesystem::path& dir, int index, const std::string& header, const std::vector<uint8_t>& bytes) {
    Fixture fixture(dir, index, header, bytes);
    bool failed = false;
    try { ckn::Weights weights(fixture.path); } catch (const std::exception&) { failed = true; }
    require(failed, "Corrupt weight file was accepted");
}
void math() {
    require(ckn::toHalf(1.f) == 0x3c00 && ckn::toHalf(-2.f) == 0xc000, "Half precision basic values");
    require(ckn::toHalf(65504.f) == 0x7bff && ckn::fromHalf(1) == std::ldexp(1.f, -24), "Half precision limits");
    require(ckn::toHalf(1.f + std::ldexp(1.f, -11)) == 0x3c00, "Half precision tie must round to even");
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        if ((bits & 0x7c00u) == 0x7c00u && (bits & 1023)) continue;
        require(ckn::toHalf(ckn::fromHalf(uint16_t(bits))) == bits, "Half precision finite round trip");
    }
    for (float value : {-100000.f, -1.f, -0.01f, 0.f, 0.003f, 0.5f, 1.f, 16.f, 100000.f}) {
        require(std::abs(ckn::decodeHdr(ckn::encodeHdr(value)) - value) < std::max(1e-6f, std::abs(value) * 3e-6f), "HDR signed round trip");
        require(std::abs(ckn::toLinear(ckn::toDisplay(value)) - value) < std::max(1e-6f, std::abs(value) * 3e-6f), "Signed transfer function round trip");
    }
    require(ckn::reflect(-1, 4) == 1 && ckn::reflect(4, 4) == 2 && ckn::reflect(-129, 1) == 0, "Reflection edge behavior");
    ckn::Frame frame{1, 1, {0.2f, 0.5f, 0.8f, 1.f}};
    auto prepared = ckn::prepare(frame, false);
    require(prepared.width == 128 && prepared.height == 128, "Small frames must pad to model quantum");
    for (size_t i = 0; i < 128 * 128; ++i) require(prepared.display[i] == ckn::roundBfloat(0.2f), "Single-pixel reflection must remain constant");
    std::vector<float> input{1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto area = ckn::resizeArea(input, 1, 3, 3, 2, 2);
    require(area == std::vector<float>{3, 4, 6, 7}, "Adaptive pooling fractional bins");
    auto linear = ckn::resizeBilinear(std::vector<float>{0, 2, 4, 6}, 1, 2, 2, 1, 1);
    require(linear[0] == 3.f, "Bilinear half-pixel alignment");

    // Verify InternalResolution tiers (TwoThirds, Half, Quarter) and half RGBA upscale.
    require(ckn::internalExtent(1920, ckn::InternalResolution::TwoThirds) == 1280, "TwoThirds 1920 extent");
    require(ckn::internalExtent(1080, ckn::InternalResolution::Half) == 540, "Half 1080 extent");
    require(ckn::internalExtent(1080, ckn::InternalResolution::Quarter) == 270, "Quarter 1080 extent");
    ckn::Frame grad{12, 8, std::vector<float>(12 * 8 * 4)};
    for (int y = 0; y < 8; ++y) for (int x = 0; x < 12; ++x) {
        size_t i = (size_t(y) * 12 + x) * 4;
        grad.rgba[i + 0] = float(x) / 11.f; grad.rgba[i + 1] = float(y) / 7.f;
        grad.rgba[i + 2] = 0.25f; grad.rgba[i + 3] = 1.f;
    }
    auto halfFrame = ckn::downscaleFrame(grad, ckn::InternalResolution::Half);
    require(halfFrame.width == 6 && halfFrame.height == 4 && std::abs(halfFrame.rgba[2] - 0.25f) < 1e-6f, "Box downscale Half");
    auto twoThirdsFrame = ckn::downscaleFrame(grad, ckn::InternalResolution::TwoThirds);
    require(twoThirdsFrame.width == 8 && twoThirdsFrame.height == 6 && std::abs(twoThirdsFrame.rgba[2] - 0.25f) < 1e-5f, "Area downscale TwoThirds");
    std::vector<uint16_t> smallPred(6 * 4 * 4, ckn::toHalf(0.5f));
    auto upPred = ckn::upscaleHalfRgba(smallPred, 6, 4, 12, 8);
    require(upPred.size() == 12 * 8 * 4 && upPred[3] == ckn::toHalf(0.5f), "Half RGBA bilinear upscale");
}
void exrCodec(const std::filesystem::path& scratch) {
    const int w = 37, h = 19;
    ckn::HalfRgbaImage img{w, h, std::vector<uint16_t>(size_t(w) * h * 4)};
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * w + x) * 4;
            if (y < 6) {
                // Flat compressible rows (RLE runs)
                img.rgba[i + 0] = ckn::toHalf(0.125f);
                img.rgba[i + 1] = ckn::toHalf(0.75f);
                img.rgba[i + 2] = ckn::toHalf(2.5f);
                img.rgba[i + 3] = ckn::toHalf(1.f);
            } else {
                // High-entropy pseudo-random rows (tests literal runs + raw scanline fallback)
                const uint32_t s = uint32_t((y * 131 + x * 17) ^ (y * x * 29));
                img.rgba[i + 0] = ckn::toHalf(float(s % 500) / 100.f - 0.5f);
                img.rgba[i + 1] = ckn::toHalf(float((s * 7) % 300) / 100.f);
                img.rgba[i + 2] = ckn::toHalf(float((s * 13) % 700) / 200.f);
                img.rgba[i + 3] = ckn::toHalf(float((s * 3) % 101) / 100.f);
            }
        }
    }
    const auto exrPath = scratch / "native-check-test.exr";
    struct Cleanup { std::filesystem::path p; ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); } } clean{exrPath};
    ckn::writeExrHalfRgba(exrPath, img);
    const auto reloaded = ckn::readExrHalfRgba(exrPath);
    require(reloaded.width == w && reloaded.height == h && reloaded.rgba == img.rgba, "OpenEXR RLE HALF RGBA bit-exact round-trip");

    // Verify prediction <-> linear EXR keeps alpha bit-exact and linear RGB accurate.
    std::vector<uint16_t> modelRgba(size_t(w) * h * 4);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        modelRgba[i * 4 + 0] = ckn::toHalf(ckn::encodeHdr(0.18f));
        modelRgba[i * 4 + 1] = ckn::toHalf(ckn::encodeHdr(0.65f));
        modelRgba[i * 4 + 2] = ckn::toHalf(ckn::encodeHdr(3.2f));
        modelRgba[i * 4 + 3] = img.rgba[i * 4 + 3];
    }
    auto linExr = ckn::predictionToLinearExr(w, h, modelRgba);
    auto back = ckn::linearExrToPrediction(linExr);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        require(back[i * 4 + 3] == modelRgba[i * 4 + 3], "EXR alpha round-trip must be bit-exact");
        require(std::abs(ckn::decodeHdr(ckn::fromHalf(back[i * 4 + 0])) - 0.18f) < 1e-3f, "EXR linear R accuracy");
        require(std::abs(ckn::decodeHdr(ckn::fromHalf(back[i * 4 + 2])) - 3.2f) < 1e-2f, "EXR HDR B accuracy");
    }
}
void weights(const std::filesystem::path& scratch) {
    std::vector<uint8_t> bytes(12); float values[2]{1.25f, -3.f}; std::memcpy(bytes.data(), values, 8);
    bytes[8] = 0x80; bytes[9] = 0x3f; bytes[10] = 0; bytes[11] = 0x40;
    {
        Fixture fixture(scratch, 0, R"({"__metadata__":{"source":"native"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}})", bytes);
        ckn::Weights weights(fixture.path);
        require(weights.tensors().size() == 2 && weights.at("b").type == ckn::WeightType::BF16, "Mixed precision weight inventory");
        float first = 0; std::memcpy(&first, weights.at("a").bytes.data(), 4);
        require(first == 1.25f, "Mapped tensor must address the actual payload");
    }
    rejected(scratch, 1, R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", bytes);
    rejected(scratch, 2, R"({"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}})", bytes);
    rejected(scratch, 3, R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})", bytes);
    rejected(scratch, 4, R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})", bytes);
    rejected(scratch, 5, R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"__metadata__":{"x":null}})", bytes);
    rejected(scratch, 6, R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}} trailing)", bytes);
}
void versioningAndZip(const std::filesystem::path& scratch) {
    using namespace ckn::versioning;
    require(compareVersionStrings("0.3.1", "0.3.2") < 0, "SemVer patch compare");
    require(compareVersionStrings("0.3.10", "0.3.2") > 0, "SemVer numeric patch compare");
    require(compareVersionStrings("v0.3.5", "0.3.5") == 0, "SemVer leading v equality");
    require(compareVersionStrings("0.3.5-rc1", "0.3.5") < 0, "SemVer prerelease ordering");
    require(!isSafeVersionString("../evil") && !isSafeVersionString("0.3/1") && isSafeVersionString("0.3.12"), "Safe version filter");

    // Verify OFX_PLUGIN_PATH merging, deduplication (case-insensitive) and removal.
    const auto added = mergeOfxPluginPath(L"D:\\Plugins\\OFX;C:\\Other\\ofx\\", L"C:\\Users\\Test\\AppData\\Local\\CorridorKeyNative\\ofx");
    require(added == L"C:\\Users\\Test\\AppData\\Local\\CorridorKeyNative\\ofx;D:\\Plugins\\OFX;C:\\Other\\ofx", "OFX_PLUGIN_PATH prepend");
    const auto dedup = mergeOfxPluginPath(added, L"c:\\users\\test\\appdata\\local\\corridorkeynative\\ofx\\");
    require(dedup == added, "OFX_PLUGIN_PATH case-insensitive dedupe");
    const auto removed = mergeOfxPluginPath(added, L"C:\\Users\\Test\\AppData\\Local\\CorridorKeyNative\\ofx", true);
    require(removed == L"D:\\Plugins\\OFX;C:\\Other\\ofx", "OFX_PLUGIN_PATH removal");

    // Verify core candidate priority: active -> previous -> newest scanned SemVer.
    const auto coreDir = scratch / "test-core";
    std::error_code ec;
    std::filesystem::remove_all(coreDir, ec);
    struct DirClean { std::filesystem::path p; ~DirClean() { std::error_code e; std::filesystem::remove_all(p, e); } } clean{coreDir};
    for (const char* v : {"v0.3.1", "v0.3.2", "v0.3.10"}) {
        std::filesystem::create_directories(coreDir / v);
        std::ofstream(coreDir / v / "CorridorKeyCore.dll", std::ios::binary) << "stub";
    }
    std::ofstream(coreDir / "active_version.txt") << "0.3.2\n";
    std::ofstream(coreDir / "previous_version.txt") << "0.3.1\n";
    const auto cands = listCoreCandidates(coreDir);
    require(cands.size() == 3 && cands[0].version == "0.3.2" && cands[0].fromActive &&
            cands[1].version == "0.3.1" && cands[1].fromPrevious &&
            cands[2].version == "0.3.10", "Core candidate ordering with rollback");

    // Verify MiniZip Stored + Fixed-Huffman DEFLATE + CRC-32 + zip-slip blocking.
    auto makeSingleEntryZip = [](std::string_view name, uint16_t method,
                                 std::span<const uint8_t> comp, std::span<const uint8_t> plain) {
        std::vector<uint8_t> z;
        auto pu16 = [&](uint16_t v) { z.push_back(uint8_t(v)); z.push_back(uint8_t(v >> 8)); };
        auto pu32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) z.push_back(uint8_t(v >> (8 * i))); };
        const uint32_t crc = ckn::minizip::crc32(plain);
        pu32(0x04034b50u); pu16(20); pu16(0); pu16(method); pu16(0); pu16(0);
        pu32(crc); pu32(uint32_t(comp.size())); pu32(uint32_t(plain.size()));
        pu16(uint16_t(name.size())); pu16(0);
        z.insert(z.end(), name.begin(), name.end());
        z.insert(z.end(), comp.begin(), comp.end());
        const uint32_t cdOff = uint32_t(z.size());
        pu32(0x02014b50u); pu16(20); pu16(20); pu16(0); pu16(method); pu16(0); pu16(0);
        pu32(crc); pu32(uint32_t(comp.size())); pu32(uint32_t(plain.size()));
        pu16(uint16_t(name.size())); pu16(0); pu16(0); pu16(0); pu16(0); pu32(0); pu32(0);
        z.insert(z.end(), name.begin(), name.end());
        const uint32_t cdSize = uint32_t(z.size()) - cdOff;
        pu32(0x06054b50u); pu16(0); pu16(0); pu16(1); pu16(1); pu32(cdSize); pu32(cdOff); pu16(0);
        return z;
    };

    const std::string plainStr = "Hello CorridorKey Native! AAAAAAAAAAAAAAAAAAAA";
    const std::vector<uint8_t> plainBytes(plainStr.begin(), plainStr.end());
    // 1. Stored entry
    {
        auto zipData = makeSingleEntryZip("hello.txt", 0, plainBytes, plainBytes);
        ckn::minizip::ZipArchive arc(std::move(zipData));
        require(arc.entries().size() == 1 && arc.readEntry(arc.entries()[0]) == plainBytes, "MiniZip stored round-trip");
    }
    // 2. Fixed-Huffman DEFLATE stream for "Hello CorridorKey Native! AAAAAAAAAAAAAAAAAAAA"
    // Build a valid stored-block DEFLATE (btype=00) + verify fixed-Huffman deflate stream ("AAAAAA" -> 'A', len=5, dist=1):
    // Fixed Huffman: final=1 (1b), btype=01 (2b), lit 'A'=65 -> 8b code 0x71 reversed=0x8e, len 5=sym 259 -> 7b 0000011 rev=1100000, dist 1=0 -> 5b 00000, EOB=256 -> 7b 0000000.
    {
        const std::string rep = "AAAAAA";
        const std::vector<uint8_t> repBytes(rep.begin(), rep.end());
        // Raw DEFLATE fixed-Huffman encoding of "AAAAAA":
        // bits LSB-first: 1 (final), 1,0 (btype=1), 'A'(65+48=113=0b01110001 -> MSB first => 0,1,1,1,0,0,0,1),
        // sym 259 (3=0b0000011 -> 0,0,0,0,0,1,1), dist 0 (0,0,0,0,0), EOB 256 (0,0,0,0,0,0,0)
        std::vector<uint8_t> defl;
        uint64_t bitBuf = 0; int bitCnt = 0;
        auto pushBits = [&](uint32_t val, int n) {
            bitBuf |= (uint64_t(val) << bitCnt);
            bitCnt += n;
            while (bitCnt >= 8) { defl.push_back(uint8_t(bitBuf & 0xff)); bitBuf >>= 8; bitCnt -= 8; }
        };
        auto pushRev = [&](uint32_t val, int n) {
            uint32_t rev = 0;
            for (int i = 0; i < n; ++i) rev = (rev << 1) | ((val >> i) & 1u);
            pushBits(rev, n);
        };
        pushBits(1, 1); // BFINAL=1
        pushBits(1, 2); // BTYPE=01 (fixed Huffman)
        pushRev(65 + 48, 8); // literal 'A'
        pushRev(259 - 256, 7); // length 5
        pushRev(0, 5); // distance 1
        pushRev(0, 7); // EOB 256
        if (bitCnt > 0) defl.push_back(uint8_t(bitBuf & 0xff));

        auto zipData = makeSingleEntryZip("rep.txt", 8, defl, repBytes);
        ckn::minizip::ZipArchive arc(std::move(zipData));
        require(arc.readEntry(arc.entries()[0]) == repBytes, "MiniZip DEFLATE fixed Huffman back-reference");
    }
    // 3. Zip-slip rejection
    {
        auto evilZip = makeSingleEntryZip("../escape.dll", 0, plainBytes, plainBytes);
        ckn::minizip::ZipArchive arc(std::move(evilZip));
        bool blocked = false;
        try { arc.extractAll(coreDir / "out"); } catch (const std::exception&) { blocked = true; }
        require(blocked, "MiniZip must block path traversal");
    }
}
}
int wmain(int argc, wchar_t** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: NativeChecks.exe RAM_SCRATCH_DIRECTORY");
        std::filesystem::path scratch(argv[1]);
        if (!std::filesystem::is_directory(scratch)) throw std::runtime_error("Scratch directory is missing");
        math(); exrCodec(scratch); weights(scratch); versioningAndZip(scratch);
        std::cout << "PASS: native color/precision math, OpenEXR RLE codec, prescale tiers, weight loading, SemVer/shim & MiniZip\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
}

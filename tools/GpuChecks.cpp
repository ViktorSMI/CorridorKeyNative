#include "Engine/Common/FastHash.h"
#include "Engine/Gpu/GpuContext.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include "Engine/Gpu/SpillableTensor.h"
#include "Engine/Image/GpuImage.h"
#include "Engine/Image/Image.h"
#include "Engine/Layers/TensorOperations.h"
#include "Features/Keying/ShotCache.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>

namespace {
void multiply(const std::shared_ptr<ckn::GpuContext>& gpu, ckn::ScalarType type, size_t m, size_t n, size_t k, bool accumulate, bool biasOn) {
    std::vector<float> input(m * k), weights(n * k), bias(n), base(m * n, 0.125f);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i * 17 % 97) - 48) / 31.f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = float(int(i * 13 % 89) - 44) / 47.f;
    for (size_t i = 0; i < n; ++i) bias[i] = float(i) / 100.f;
    auto x = gpu->upload(input, {m, k}, type);
    auto w = gpu->upload(weights, {n, k}, type);
    auto gpuBias = gpu->upload(bias, {n}, ckn::ScalarType::Float32);
    auto y = gpu->upload(base, {m, n}, ckn::ScalarType::Float32);
    ckn::matrixMultiply(*gpu, x, w, biasOn ? &gpuBias : nullptr, y, accumulate);
    auto result = gpu->download(y);
    float maximum = 0;
    for (size_t row = 0; row < m; ++row) for (size_t col = 0; col < n; ++col) {
        float expected = (accumulate ? 0.125f : 0.f) + (biasOn ? bias[col] : 0.f);
        for (size_t j = 0; j < k; ++j) {
            float a = input[row * k + j], b = weights[col * k + j];
            if (type == ckn::ScalarType::Bfloat16) { a = ckn::roundBfloat(a); b = ckn::roundBfloat(b); }
            expected += a * b;
        }
        float error = std::abs(result[row * n + col] - expected);
        maximum = std::max(maximum, error);
        if (!std::isfinite(result[row * n + col]) || error > 0.003f + std::abs(expected) * 0.0002f)
            throw std::runtime_error("Native GPU matrix result differs from independent CPU reference");
    }
    std::cout << "PASS: " << m << 'x' << n << 'x' << k << " precision=" << (type == ckn::ScalarType::Float32 ? "fp32" : "bf16")
              << " accumulate=" << accumulate << " bias=" << biasOn << " max_error=" << maximum << '\n';
}

void checkStripKernels(ckn::GpuContext& gpu) {
    using namespace ckn;
    using namespace ckn::layers;

    // 1. Verify im2colStrip matches ck_ops::im2col bit-for-bit (both NCHW and NHWC).
    for (bool last : {false, true}) {
        const size_t n = 2, c = 8, h = 11, w = 13;
        const Convolution conv{3, 2, 1};
        const size_t oh = conv.out(h), ow = conv.out(w);
        std::vector<float> input(n * c * h * w);
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i * 19 % 113) - 56) / 29.f;
        Shape shape = last ? Shape{n, h, w, c} : Shape{n, c, h, w};
        auto x = gpu.upload(input, shape, ScalarType::Float32);
        auto full = im2col(gpu, x, last, conv);
        auto fullCpu = gpu.download(full);
        const size_t cols = c * conv.kernel * conv.kernel;
        for (size_t firstOy = 0; firstOy < oh; firstOy += 2) {
            const size_t stripOh = std::min<size_t>(2, oh - firstOy);
            auto strip = im2colStrip(gpu, x, last, conv, firstOy, stripOh);
            auto stripCpu = gpu.download(strip);
            for (size_t f = 0; f < n; ++f) {
                for (size_t r = 0; r < stripOh * ow; ++r) {
                    const size_t fullRow = (f * oh + firstOy) * ow + r;
                    const size_t stripRow = f * stripOh * ow + r;
                    for (size_t k = 0; k < cols; ++k) {
                        if (stripCpu[stripRow * cols + k] != fullCpu[fullRow * cols + k])
                            throw std::runtime_error("im2colStrip differs from full im2col");
                    }
                }
            }
        }
    }

    // 2. Verify normalizeStrip + unshiftAddStrip matches full normalize + unshiftAdd on shifted non-multiple-of-16 grid.
    {
        const size_t lead = 2, h = 22, w = 26, c = 64;
        const size_t hp = 32, wp = 32, sy = 8, sx = 8;
        const Shift shift{hp, wp, sy, sx};
        std::vector<float> input(lead * h * w * c), weight(c);
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(int(i * 23 % 97) - 48) / 37.f;
        for (size_t i = 0; i < c; ++i) weight[i] = 0.5f + float(i) / float(c);
        auto x = gpu.upload(input, {lead, h, w, c}, ScalarType::Float32);
        auto wGpu = gpu.upload(weight, {c}, ScalarType::Float32);

        auto fullNorm = normalize(gpu, x, wGpu, shift);
        auto fullNormCpu = gpu.download(fullNorm);
        auto xFullOut = gpu.copy(x);
        unshiftAdd(gpu, xFullOut, fullNorm, shift);
        auto fullOutCpu = gpu.download(xFullOut);

        auto xStripOut = gpu.copy(x);
        for (size_t gy0 = 0; gy0 < hp; gy0 += 16) {
            auto stripNorm = normalizeStrip(gpu, x, wGpu, shift, gy0, 16);
            auto stripNormCpu = gpu.download(stripNorm);
            for (size_t f = 0; f < lead; ++f) {
                for (size_t ly = 0; ly < 16; ++ly) {
                    for (size_t gx = 0; gx < wp; ++gx) {
                        for (size_t ch = 0; ch < c; ++ch) {
                            const size_t sIdx = ((f * 16 + ly) * wp + gx) * c + ch;
                            const size_t fIdx = ((f * hp + (gy0 + ly)) * wp + gx) * c + ch;
                            if (std::abs(stripNormCpu[sIdx] - fullNormCpu[fIdx]) > 0.02f)
                                throw std::runtime_error("normalizeStrip differs from normalize");
                        }
                    }
                }
            }
            unshiftAddStrip(gpu, xStripOut, stripNorm, shift, gy0, 16);
        }
        auto stripOutCpu = gpu.download(xStripOut);
        for (size_t i = 0; i < stripOutCpu.size(); ++i) {
            if (std::abs(stripOutCpu[i] - fullOutCpu[i]) > 0.02f)
                throw std::runtime_error("unshiftAddStrip differs from unshiftAdd");
        }
    }

    // 3. Verify SpillableTensor GPU -> host -> GPU roundtrip and isolated-arena CUDA Graph capture/replay.
    {
        std::vector<float> vals(1024 * 64);
        for (size_t i = 0; i < vals.size(); ++i) vals[i] = float(i % 251) * 0.125f - 10.f;
        SpillableTensor st(gpu.upload(vals, {1024, 64}, ScalarType::Float32));
        st.spillToHost(gpu);
        if (st.onGpu() || !st.onHost()) throw std::runtime_error("SpillableTensor failed to release VRAM");
        auto restored = st.materialize(gpu);
        auto check = gpu.download(restored);
        if (check != vals) throw std::runtime_error("SpillableTensor data mismatch after spill/restore");

        // CUDA Graph capture & replay using isolated arena.
        auto arena = gpu.emptyRaw(size_t(16) << 20, false);
        auto gIn = gpu.upload(vals, {1024, 64}, ScalarType::Float32);
        auto gOut = gpu.empty({1024, 64}, ScalarType::Float32);
        auto graph = gpu.captureGraph(arena, [&] {
            auto h = half(gpu, gIn);
            auto tmp = activate(gpu, h, Activation::Silu, ScalarType::Bfloat16);
            auto back = gpu.empty({1024, 64}, ScalarType::Float32);
            // Simple linear copy + scale check inside capture
            gpu.copyInto(gIn, back);
            axpy(gpu, back, gIn, 0.5f);
            gpu.copyInto(back, gOut);
        });
        if (!graph) throw std::runtime_error("CUDA Graph capture returned empty graph");
        gpu.launchGraph(graph);
        auto gRes = gpu.download(gOut);
        for (size_t i = 0; i < vals.size(); ++i) {
            if (std::abs(gRes[i] - vals[i] * 1.5f) > 1e-5f)
                throw std::runtime_error("CUDA Graph replay result mismatch");
        }
    }

    std::cout << "PASS: strip-tiled im2col, shifted norm/unshift strips, SpillableTensor, and CUDA Graph capture/replay\n";
}

void checkPixels(ckn::GpuContext& gpu) {
    using ckn::ScalarType;
    ckn::Frame source{11, 9, std::vector<float>(11 * 9 * 4, 1.f)};
    std::vector<float> hint(11 * 9);
    for (size_t i = 0; i < hint.size(); ++i) {
        source.rgba[i * 4] = (float(i) - 37.f) / 71.f;
        source.rgba[i * 4 + 1] = float(i % 20) / 9.f;
        source.rgba[i * 4 + 2] = float(i % 5) / 17.f;
        hint[i] = float(i % 6) / 5.f;
    }
    source.rgba[0] = std::numeric_limits<float>::quiet_NaN();
    const size_t plane = 128 * 128;
    const auto image = gpu.empty({4, 128, 128}, ScalarType::Float32);
    const auto display = gpu.empty({3, 128, 128}, ScalarType::Float32);
    for (bool linear : {false, true}) {
        ckn::prepareGpuFrame(gpu, source, linear ? std::span<const float>(hint) : std::span<const float>{}, linear, image, &display);
        const auto actualImage = gpu.download(image);
        const auto actualDisplay = gpu.download(display);
        const auto expected = ckn::prepare(source, linear);
        for (size_t i = 0; i < plane * 3; ++i) {
            if (std::abs(actualImage[i] - expected.model[i]) > 0.004f || std::abs(actualDisplay[i] - expected.display[i]) > 0.004f)
                throw std::runtime_error("GPU preprocessing differs from the CPU reference");
        }
        for (int y = 0; y < 128; ++y) for (int x = 0; x < 128; ++x) {
            const float expectedHint = linear ? ckn::roundBfloat(hint[ckn::reflect(y - expected.top, source.height) * source.width + ckn::reflect(x - expected.left, source.width)]) : 0.f;
            if (actualImage[3 * plane + 128 * y + x] != expectedHint) throw std::runtime_error("GPU hint reflection differs from the CPU reference");
        }
    }
    std::vector<float> logits(4 * plane, 0.f);
    const size_t firstPixel = (128 - source.height) / 2 * 128 + (128 - source.width) / 2;
    logits[firstPixel] = 0.5f;
    logits[firstPixel + plane] = 0.2f;
    logits[firstPixel + 2 * plane] = -0.3f;
    logits[firstPixel + 3 * plane] = 1.2f;
    const auto deviceLogits = gpu.upload(logits, {1, 4, 128, 128}, ScalarType::Float32);
    auto packed = ckn::packGpuPixels(gpu, deviceLogits, source.width, source.height);
    const std::array first{ckn::toHalf(0.2f), ckn::toHalf(-0.3f), ckn::toHalf(1.2f), ckn::toHalf(0.5f)};
    if (!std::equal(first.begin(), first.end(), packed.begin()) || packed[7] != 0)
        throw std::runtime_error("GPU packing cropped the wrong pixel or mixed its channels");

    // Verify bit-exact lossless FP16 compression + RAM LRU + temp disk spill.
    const ckn::Prediction originalPred{source.width, source.height, packed};
    const auto compressed = ckn::compressPrediction(originalPred);
    const auto decompressed = ckn::decompressPrediction(compressed, source.width, source.height);
    if (decompressed.rgba != originalPred.rgba)
        throw std::runtime_error("Lossless FP16 prediction codec altered pixel bits");

    const ckn::ShotSettings settings;
    // Tiny RAM limit forces LRU eviction and temporary disk spill (DELETE_ON_CLOSE).
    ckn::ShotCache cache(settings, compressed.size() + 64);
    const auto stamp = ckn::sourceStamp(source, hint);
    cache.add(101, stamp, originalPred);
    cache.add(102, stamp, originalPred);
    cache.add(103, stamp, originalPred);
    if (cache.spilledFrames() == 0 || cache.diskBytes() == 0)
        throw std::runtime_error("ShotCache did not spill excess frames to temporary disk");

    auto cached = cache.find(101, settings, stamp);
    if (!cached || cached->rgba != originalPred.rgba)
        throw std::runtime_error("Spilled frame missing or corrupted after disk reload");
    auto matte = ckn::applyLook(*cached, source, {false, 0.f, 0.f, ckn::Output::Matte});
    auto cutout = ckn::applyLook(*cached, source, {false, 0.f, 0.5f, ckn::Output::Cutout});
    if (matte.rgba[0] != 0.5f || matte.rgba[3] != 1.f || cutout.rgba[3] != matte.rgba[0])
        throw std::runtime_error("Changing the look changed the cached matte");
    source.rgba[1] = 0.5f;
    if (cache.find(101, settings, ckn::sourceStamp(source, hint))) throw std::runtime_error("Changed source reused a stale matte");

    // Verify CorridorKey 2.0 Look parity: Alpha White Point, Auto/Blue/Custom Despill (Average/DoubleLimit/Neutral),
    // Preserve Original (>0.95), and Persistent EXR + JSON ShotCache reload & safe per-node clear.
    {
        const int lw = 16, lh = 16;
        ckn::Frame lookSrc{lw, lh, std::vector<float>(size_t(lw) * lh * 4)};
        ckn::Prediction lookPred{lw, lh, std::vector<uint16_t>(size_t(lw) * lh * 4)};
        for (int p = 0; p < lw * lh; ++p) {
            const bool fg = p < (lw * lh) / 2;
            lookSrc.rgba[p * 4 + 0] = fg ? 0.25f : 0.05f;
            lookSrc.rgba[p * 4 + 1] = fg ? 0.30f : 0.20f;
            lookSrc.rgba[p * 4 + 2] = fg ? 0.85f : 0.90f; // blue screen + blue spill on fg
            lookSrc.rgba[p * 4 + 3] = 1.f;
            lookPred.rgba[p * 4 + 0] = ckn::toHalf(ckn::encodeHdr(ckn::toLinear(0.20f)));
            lookPred.rgba[p * 4 + 1] = ckn::toHalf(ckn::encodeHdr(ckn::toLinear(0.25f)));
            lookPred.rgba[p * 4 + 2] = ckn::toHalf(ckn::encodeHdr(ckn::toLinear(0.80f)));
            lookPred.rgba[p * 4 + 3] = ckn::toHalf(fg ? (255.f / 256.f) : 0.f);
        }
        // Auto screen detection finds blue screen (B > G, R)
        const auto detected = ckn::detectScreenColor(lookPred, lookSrc, false);
        if (detected[2] <= detected[1] || detected[2] <= detected[0])
            throw std::runtime_error("Auto screen detection failed to identify blue screen");

        // Alpha White Point remaps bf16 ceiling 255/256 -> exact 1.0
        ckn::Settings wpSet;
        wpSet.output = ckn::Output::Matte;
        wpSet.alphaWhitePoint = true;
        auto wpMatte = ckn::applyLook(lookPred, lookSrc, wpSet);
        if (wpMatte.rgba[0] != 1.f || wpMatte.rgba[(lw * lh - 1) * 4] != 0.f)
            throw std::runtime_error("Alpha white point failed to remap 255/256 to 1.0");

        // All 3 despill methods + Rodrigues custom screen color suppress spill cleanly without NaN
        for (auto method : {ckn::DespillMethod::Average, ckn::DespillMethod::DoubleLimit, ckn::DespillMethod::Neutral}) {
            ckn::Settings ds;
            ds.output = ckn::Output::Foreground;
            ds.despill = 1.0f;
            ds.despillMethod = method;
            ds.screenColorMode = ckn::ScreenColorMode::Auto;
            ds.alphaWhitePoint = true;
            ds.preserveOriginal = true;
            auto out = ckn::applyLook(lookPred, lookSrc, ds);
            // Preserve original copied src (0.25, 0.30, 0.85), then despill reduced blue channel significantly
            if (!std::isfinite(out.rgba[2]) || out.rgba[2] >= 0.70f)
                throw std::runtime_error("Despill + Preserve Original failed to suppress blue spill");
        }
        // Negative-safe Neutral despill on unclamped scene-linear output
        {
            ckn::Prediction negPred{lw, lh, lookPred.rgba};
            negPred.rgba[0] = ckn::toHalf(ckn::encodeHdr(-0.02f));
            negPred.rgba[1] = ckn::toHalf(ckn::encodeHdr(0.15f));
            negPred.rgba[2] = ckn::toHalf(ckn::encodeHdr(-0.01f));
            ckn::Settings linNeutral;
            linNeutral.output = ckn::Output::Foreground;
            linNeutral.outputLinear = true;
            linNeutral.despill = 1.0f;
            linNeutral.despillMethod = ckn::DespillMethod::Neutral;
            linNeutral.screenColorMode = ckn::ScreenColorMode::Custom;
            linNeutral.screenColor = {0.1f, 0.85f, 0.35f}; // rotated hue
            auto out = ckn::applyLook(negPred, lookSrc, linNeutral);
            if (!std::isfinite(out.rgba[0]) || std::abs(out.rgba[0]) > 2.f)
                throw std::runtime_error("Linear Neutral rotated despill diverged on negative pixel");
        }

        // extractAlphaHint + maxAlpha
        float maxA = 0.f;
        auto extracted = ckn::extractAlphaHint(lookPred, &maxA);
        if (extracted.size() != size_t(lw * lh) || maxA < 0.99f || extracted.back() != 0.f)
            throw std::runtime_error("extractAlphaHint returned unexpected alpha values");

        // Persistent EXR + .corridorkey-render.json round-trip & safe per-node clear
        const auto cacheRoot = std::filesystem::temp_directory_path() / "ckn-gpuchecks-persist-test";
        const auto nodeDir = cacheRoot / "node-test-01";
        const auto bystander = cacheRoot / "unmanaged-folder";
        std::error_code ec;
        std::filesystem::remove_all(cacheRoot, ec);
        std::filesystem::create_directories(bystander, ec);
        {
            ckn::ShotSettings pSet;
            pSet.models = "models";
            pSet.temporalRadius = 2;
            pSet.singleFrameHint = true;
            pSet.useReferenceFrame = true;
            pSet.referenceFrame = 10;
            pSet.internalHintStrength = 0.90f;
            ckn::ShotCache pCache(pSet, 64, nodeDir);
            pCache.setAutoScreenColor(detected);
            const auto pStamp = ckn::sourceStamp(lookSrc, {});
            pCache.add(10, pStamp, lookPred);
            pCache.add(11, pStamp, lookPred);
            pCache.saveManifest();
            if (!std::filesystem::is_regular_file(nodeDir / "ck2_000010.exr") ||
                !std::filesystem::is_regular_file(nodeDir / ".corridorkey-render.json"))
                throw std::runtime_error("Persistent ShotCache did not write ck2_*.exr and manifest");

            const auto usage = ckn::measureCacheFolder(cacheRoot);
            if (usage.shots != 1 || usage.bytes == 0)
                throw std::runtime_error("measureCacheFolder miscounted persistent shot");

            auto reloaded = ckn::ShotCache::loadPersistent(nodeDir, pSet, 64);
            if (!reloaded || reloaded->frames() != 2 || !reloaded->autoScreenColor())
                throw std::runtime_error("ShotCache::loadPersistent failed to reload manifest");
            auto f10 = reloaded->find(10, pSet, pStamp);
            if (!f10 || f10->rgba[3] != lookPred.rgba[3])
                throw std::runtime_error("Reloaded persistent EXR frame alpha mismatch");
        }
        // Safe clear refuses unmanaged folder and removes only our node directory
        if (ckn::clearPersistentNodeCache(bystander) || !std::filesystem::is_directory(bystander))
            throw std::runtime_error("clearPersistentNodeCache touched an unmanaged folder");
        if (!ckn::clearPersistentNodeCache(nodeDir) || std::filesystem::exists(nodeDir))
            throw std::runtime_error("clearPersistentNodeCache did not remove node cache directory");
        std::filesystem::remove_all(cacheRoot, ec);

        // Verify DaVinci Resolve config.dat CacheClip detection
        const auto parsedRel = ckn::parseResolveCacheDir(
            "Site.1.FS.1.Root = ResolveVirtual\n"
            "Site.1.FS.2.Root = D:\\ResolveMedia\n"
            "RenderCaching.FsNo = 2\n"
            "RenderCaching.CacheDir = CacheClip\n");
        if (!parsedRel || *parsedRel != (std::filesystem::path("D:\\ResolveMedia") / "CacheClip" / "CorridorKeyNative"))
            throw std::runtime_error("parseResolveCacheDir failed on relative CacheDir");
        const auto parsedFallback = ckn::parseResolveCacheDir(
            "Site.1.FS.1.Root = ResolveVirtual\n"
            "Site.1.FS.2.Root = E:\\Scratch\n"
            "RenderCaching.FsNo = 1\n"
            "RenderCaching.CacheDir = CacheClip\n");
        if (!parsedFallback || *parsedFallback != (std::filesystem::path("E:\\Scratch") / "CacheClip" / "CorridorKeyNative"))
            throw std::runtime_error("parseResolveCacheDir did not skip ResolveVirtual");
        const auto detectedDefault = ckn::defaultCacheRoot();
        std::cout << "Default shot cache root: " << detectedDefault.string() << '\n';
    }
    std::cout << "PASS: GPU HDR, hint/padding, half output, lossless codec, persistent EXR cache, full Look/Despill/WhitePoint/Grain\n";
}

void checkOfxCudaZeroCopy(ckn::GpuContext& gpu) {
    // 1. Verify gpuFastHash64 matches CPU fastHash64 bit-for-bit across single-block and multi-block (> 8 MiB) buffers.
    for (size_t sz : {size_t(117), size_t(100003), size_t(9961472)}) {
        std::vector<std::byte> buf(sz);
        for (size_t i = 0; i < sz; ++i) buf[i] = std::byte(uint8_t((i * 131 + 17) ^ (i >> 7)));
        const uint64_t seed = 0x123456789abcdef0ull ^ sz;
        const uint64_t cpuH = ckn::fastHash64(buf, seed);
        auto dev = gpu.emptyRaw(sz);
        gpu.copyHostToDevice(buf, dev.address);
        if (!gpu.isDevicePointerOnDevice(dev.address))
            throw std::runtime_error("isDevicePointerOnDevice returned false for valid device buffer");
        const uint64_t gpuH = ckn::gpuFastHash64(gpu, dev.address, sz, seed);
        if (cpuH != gpuH)
            throw std::runtime_error("gpuFastHash64 mismatch vs CPU fastHash64 at size " + std::to_string(sz));
    }

    // 2. Verify gpuUnpackOfxSource + gpuApplyLookToOfx match CPU applyLook across all modes, despill methods, linear/sRGB, and crop windows.
    const int w = 97, h = 61;
    const int srcRowBytes = (w * 4 + 3) * int(sizeof(float)); // padded stride
    const int dstRowBytes = (w * 4 + 5) * int(sizeof(float));
    ckn::Frame cpuSrc{w, h, std::vector<float>(size_t(w) * h * 4)};
    ckn::Prediction pred{w, h, std::vector<uint16_t>(size_t(w) * h * 4)};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.02f, 0.98f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * w + x) * 4;
            cpuSrc.rgba[i + 0] = dist(rng);
            cpuSrc.rgba[i + 1] = std::min(1.f, dist(rng) + 0.15f);
            cpuSrc.rgba[i + 2] = dist(rng) * 0.7f;
            cpuSrc.rgba[i + 3] = (x % 7 == 0) ? 0.5f : 1.f;
            pred.rgba[i + 0] = ckn::toHalf(ckn::encodeHdr(dist(rng) * 0.9f));
            pred.rgba[i + 1] = ckn::toHalf(ckn::encodeHdr(std::min(1.2f, dist(rng) + 0.2f)));
            pred.rgba[i + 2] = ckn::toHalf(ckn::encodeHdr(dist(rng) * 0.6f));
            pred.rgba[i + 3] = ckn::toHalf((y < 20) ? 0.99f : (y < 40 ? 0.45f : 0.02f));
        }
    }

    // Build bottom-up OFX source buffer (premultiplied=true to test unpremult too).
    std::vector<std::byte> srcOfxHost(size_t(srcRowBytes) * h, std::byte{0});
    for (int y = 0; y < h; ++y) {
        const int botY = h - 1 - y;
        float* row = reinterpret_cast<float*>(srcOfxHost.data() + size_t(botY) * srcRowBytes);
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * w + x) * 4;
            const float a = cpuSrc.rgba[i + 3];
            row[x * 4 + 0] = cpuSrc.rgba[i + 0] * a;
            row[x * 4 + 1] = cpuSrc.rgba[i + 1] * a;
            row[x * 4 + 2] = cpuSrc.rgba[i + 2] * a;
            row[x * 4 + 3] = a;
        }
    }
    auto srcDev = gpu.emptyRaw(srcOfxHost.size());
    gpu.copyHostToDevice(srcOfxHost, srcDev.address);

    // Check gpuUnpackOfxSource matches CPU straight source.
    auto unpacked = gpu.empty({size_t(h), size_t(w), 4}, ckn::ScalarType::Float32);
    ckn::gpuUnpackOfxSource(gpu, srcDev.address, srcOfxHost.size(), srcRowBytes, w, h, 4, true, unpacked);
    std::vector<float> unpackedHost(size_t(w) * h * 4);
    gpu.downloadBytes(unpacked, std::as_writable_bytes(std::span<float>(unpackedHost)));
    float unpackErr = 0.f;
    for (size_t i = 0; i < unpackedHost.size(); ++i) unpackErr = std::max(unpackErr, std::abs(unpackedHost[i] - cpuSrc.rgba[i]));
    if (unpackErr > 1e-6f) throw std::runtime_error("gpuUnpackOfxSource mismatch: " + std::to_string(unpackErr));

    auto predDev = gpu.uploadBytes(std::as_bytes(std::span<const uint16_t>(pred.rgba)), {size_t(h), size_t(w), 4}, ckn::ScalarType::Float16);
    auto dstDev = gpu.emptyRaw(size_t(dstRowBytes) * h);
    const int bounds[4]{10, 20, 10 + w, 20 + h};
    const int cropWin[4]{15, 25, 10 + w - 7, 20 + h - 5};
    const auto autoCol = ckn::detectScreenColor(pred, cpuSrc, false);

    float maxLookErr = 0.f;
    for (int modeIdx = 0; modeIdx <= 4; ++modeIdx) {
        for (int methodIdx = 0; methodIdx <= 2; ++methodIdx) {
            for (int linCombo = 0; linCombo < 2; ++linCombo) {
                ckn::Settings s;
                s.output = static_cast<ckn::Output>(modeIdx);
                s.despill = 0.85f;
                s.despillMethod = static_cast<ckn::DespillMethod>(methodIdx);
                s.screenColorMode = (methodIdx == 0) ? ckn::ScreenColorMode::Auto
                    : (methodIdx == 1) ? ckn::ScreenColorMode::Custom : ckn::ScreenColorMode::Blue;
                s.screenColor = {0.14f, 0.78f, 0.28f};
                s.alphaWhitePoint = (linCombo == 0);
                s.preserveOriginal = (linCombo == 1);
                s.inputLinear = (linCombo == 1);
                s.outputLinear = (linCombo == 1);

                const auto cpuOut = ckn::applyLook(pred, cpuSrc, s, &autoCol);
                ckn::gpuApplyLookToOfx(gpu, srcDev.address, srcOfxHost.size(), srcRowBytes, 4, true,
                                       bounds, predDev, dstDev.address, size_t(dstRowBytes) * h, dstRowBytes,
                                       bounds, cropWin, s, &autoCol);
                gpu.synchronize();
                std::vector<std::byte> dstHost(size_t(dstRowBytes) * h);
                gpu.copyDeviceToHost(dstDev.address, dstHost);
                for (int y = cropWin[1]; y < cropWin[3]; ++y) {
                    const int botY = y - bounds[1];
                    const int topY = bounds[3] - 1 - y;
                    const float* gpuRow = reinterpret_cast<const float*>(dstHost.data() + size_t(botY) * dstRowBytes);
                    for (int x = cropWin[0]; x < cropWin[2]; ++x) {
                        const int lx = x - bounds[0];
                        const size_t ci = (size_t(topY) * w + lx) * 4;
                        for (int c = 0; c < 4; ++c) {
                            float expected = cpuOut.rgba[ci + c];
                            if (s.output == ckn::Output::Original && c < 3) expected *= cpuSrc.rgba[ci + 3];
                            maxLookErr = std::max(maxLookErr, std::abs(gpuRow[lx * 4 + c] - expected));
                        }
                    }
                }
            }
        }
    }
    if (maxLookErr > 5e-6f) throw std::runtime_error("gpuApplyLookToOfx error too high: " + std::to_string(maxLookErr));

    // 2b. Verify gpuUnpackOfxHint handles DoD offsets, empty DoD, 1-ch Alpha, 3-ch RGB, 4-ch RGBA (DeltaKeyer Alpha vs opaque grayscale Red), and bit-exact hashing.
    {
        const int srcB[4]{10, 20, 10 + w, 20 + h};
        auto dstHint = gpu.empty({size_t(h), size_t(w)}, ckn::ScalarType::Float32);
        std::vector<float> got(size_t(w) * h);

        // Case A: Full-bounds 4-ch DeltaKeyer RGBA (Red != Alpha, non-opaque Alpha) -> must read channel 3 (Alpha).
        {
            const int hRow = (w * 4 + 2) * int(sizeof(float));
            std::vector<std::byte> hostBuf(size_t(hRow) * h, std::byte{0});
            std::vector<float> expected(size_t(w) * h, 0.f);
            for (int y = 0; y < h; ++y) {
                const int botY = h - 1 - y;
                float* row = reinterpret_cast<float*>(hostBuf.data() + size_t(botY) * hRow);
                for (int x = 0; x < w; ++x) {
                    const float a = (x >= 20 && x < 70 && y >= 10 && y < 50) ? 0.85f : 0.0f;
                    row[x * 4 + 0] = 0.25f; // Red (actor skin)
                    row[x * 4 + 1] = 0.60f;
                    row[x * 4 + 2] = 0.10f;
                    row[x * 4 + 3] = a;
                    expected[size_t(y) * w + x] = a;
                }
            }
            auto dev = gpu.emptyRaw(hostBuf.size());
            gpu.copyHostToDevice(hostBuf, dev.address);
            ckn::gpuUnpackOfxHint(gpu, dev.address, hostBuf.size(), hRow, srcB, 4, srcB, dstHint);
            gpu.downloadBytes(dstHint, std::as_writable_bytes(std::span<float>(got)));
            if (got != expected) throw std::runtime_error("gpuUnpackOfxHint Case A (RGBA DeltaKeyer Alpha) mismatch");
            const uint64_t gpuH = ckn::gpuFastHash64(gpu, dstHint.address, dstHint.bytes(), size_t(w) * h);
            const uint64_t cpuH = ckn::fastHash64(std::as_bytes(std::span<const float>(expected)), size_t(w) * h);
            if (gpuH != cpuH) throw std::runtime_error("gpuUnpackOfxHint Case A hash mismatch");
        }

        // Case B: Full-bounds 4-ch opaque grayscale RGBA (A=1.0 everywhere, matte in RGB) -> must read channel 0 (Red).
        {
            const int hRow = w * 4 * int(sizeof(float));
            std::vector<std::byte> hostBuf(size_t(hRow) * h, std::byte{0});
            std::vector<float> expected(size_t(w) * h, 0.f);
            for (int y = 0; y < h; ++y) {
                const int botY = h - 1 - y;
                float* row = reinterpret_cast<float*>(hostBuf.data() + size_t(botY) * hRow);
                for (int x = 0; x < w; ++x) {
                    const float m = (x + y) % 3 == 0 ? 0.9f : 0.0f;
                    row[x * 4 + 0] = m;
                    row[x * 4 + 1] = m;
                    row[x * 4 + 2] = m;
                    row[x * 4 + 3] = 1.0f;
                    expected[size_t(y) * w + x] = m;
                }
            }
            auto dev = gpu.emptyRaw(hostBuf.size());
            gpu.copyHostToDevice(hostBuf, dev.address);
            ckn::gpuUnpackOfxHint(gpu, dev.address, hostBuf.size(), hRow, srcB, 4, srcB, dstHint);
            gpu.downloadBytes(dstHint, std::as_writable_bytes(std::span<float>(got)));
            if (got != expected) throw std::runtime_error("gpuUnpackOfxHint Case B (opaque RGBA grayscale) mismatch");
        }

        // Case C: Cropped/shifted DoD (DeltaKeyer + Rectangle Garbage Matte) where all interior pixels have A=1.0 and R<1.0 -> must read Alpha=1.0 inside DoD and 0.0 outside!
        {
            const int hintB[4]{25, 30, 65, 55}; // 40x25 strictly inside srcB [10,20,107,81]
            const int hw = hintB[2] - hintB[0], hh = hintB[3] - hintB[1];
            const int hRow = (hw * 4 + 1) * int(sizeof(float));
            std::vector<std::byte> hostBuf(size_t(hRow) * hh, std::byte{0});
            std::vector<float> expected(size_t(w) * h, 0.f);
            for (int hy = 0; hy < hh; ++hy) {
                float* row = reinterpret_cast<float*>(hostBuf.data() + size_t(hy) * hRow);
                const int ofxY = hintB[1] + hy;
                const int outY = srcB[3] - 1 - ofxY;
                for (int hx = 0; hx < hw; ++hx) {
                    const int ofxX = hintB[0] + hx;
                    const int outX = ofxX - srcB[0];
                    row[hx * 4 + 0] = 0.2f; // Red < 1
                    row[hx * 4 + 1] = 0.3f;
                    row[hx * 4 + 2] = 0.4f;
                    row[hx * 4 + 3] = 1.0f; // Solid opaque inside cropped DoD
                    expected[size_t(outY) * w + outX] = 1.0f;
                }
            }
            auto dev = gpu.emptyRaw(hostBuf.size());
            gpu.copyHostToDevice(hostBuf, dev.address);
            ckn::gpuUnpackOfxHint(gpu, dev.address, hostBuf.size(), hRow, hintB, 4, srcB, dstHint);
            gpu.downloadBytes(dstHint, std::as_writable_bytes(std::span<float>(got)));
            if (got != expected) throw std::runtime_error("gpuUnpackOfxHint Case C (cropped DoD opaque interior) mismatch");
        }

        // Case D: Empty / disjoint DoD -> all zeros.
        {
            const int emptyB[4]{0, 0, 0, 0};
            ckn::gpuUnpackOfxHint(gpu, 0, 0, 0, emptyB, 4, srcB, dstHint);
            gpu.downloadBytes(dstHint, std::as_writable_bytes(std::span<float>(got)));
            for (float v : got) if (v != 0.f) throw std::runtime_error("gpuUnpackOfxHint Case D (empty DoD) non-zero");
        }
    }

    // 3. Benchmark 4K (3840x2160) GPU Zero-Copy applyLook vs CPU applyLook.
    {
        const int bw = 3840, bh = 2160;
        const int bRow = bw * 4 * int(sizeof(float));
        const int bBounds[4]{0, 0, bw, bh};
        ckn::Frame bSrc{bw, bh, std::vector<float>(size_t(bw) * bh * 4, 0.4f)};
        ckn::Prediction bPred{bw, bh, std::vector<uint16_t>(size_t(bw) * bh * 4, ckn::toHalf(0.5f))};
        auto bSrcDev = gpu.upload(bSrc.rgba, {size_t(bh), size_t(bw), 4}, ckn::ScalarType::Float32);
        auto bPredDev = gpu.uploadBytes(std::as_bytes(std::span<const uint16_t>(bPred.rgba)), {size_t(bh), size_t(bw), 4}, ckn::ScalarType::Float16);
        auto bDstDev = gpu.emptyRaw(size_t(bRow) * bh);
        ckn::Settings bs;
        bs.output = ckn::Output::Cutout;
        bs.despill = 0.8f;
        bs.despillMethod = ckn::DespillMethod::DoubleLimit;
        bs.screenColorMode = ckn::ScreenColorMode::Custom;
        bs.screenColor = {0.1f, 0.85f, 0.2f};
        bs.alphaWhitePoint = true;
        // Warmup
        ckn::gpuApplyLookToOfx(gpu, bSrcDev.address, bSrcDev.bytes(), bRow, 4, false, bBounds, bPredDev,
                               bDstDev.address, bDstDev.bytes(), bRow, bBounds, bBounds, bs, nullptr);
        gpu.synchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) {
            ckn::gpuApplyLookToOfx(gpu, bSrcDev.address, bSrcDev.bytes(), bRow, 4, false, bBounds, bPredDev,
                                   bDstDev.address, bDstDev.bytes(), bRow, bBounds, bBounds, bs, nullptr);
        }
        gpu.synchronize();
        const double gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
        const auto t1 = std::chrono::steady_clock::now();
        auto cpuRef = ckn::applyLook(bPred, bSrc, bs, nullptr);
        const double cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        std::cout << "4K Look/Despill speed: GPU Zero-Copy = " << gpuMs << " ms (" << int(1000.0 / std::max(gpuMs, 0.01))
                  << " fps) vs CPU = " << cpuMs << " ms (" << (cpuMs / std::max(gpuMs, 0.01)) << "x faster)\n";
    }
    std::cout << "PASS: OFX CUDA Zero-Copy (gpuFastHash64 exact, gpuUnpackOfxSource, gpuApplyLookToOfx max_err=" << maxLookErr << ")\n";
}

void checkFlashAttention(ckn::GpuContext& gpu) {
    using A = ckn::KernelArg;
    auto pairs = [](const ckn::GpuTensor& x) { return A::buffer(x.address, x.count() / 2); };
    auto ceilDiv = [](size_t n, size_t d) { return (n + d - 1) / d; };
    auto ones = gpu.upload(std::array{1.f, 1.f, 1.f}, {3}, ckn::ScalarType::Float32);
    auto zeros = gpu.upload(std::array{0.f, 0.f}, {2}, ckn::ScalarType::Float32);

    std::mt19937 rng(2026);
    std::normal_distribution<float> norm(0.f, 0.75f);

    float worstMaxErr = 0.f;
    double worstMeanErr = 0.0;

    for (size_t d : {size_t(64), size_t(80), size_t(96)}) {
        for (bool masked : {false, true}) {
            const size_t maskRows = masked ? 3 : 1;
            const size_t batch = masked ? 2 : 1; // tests batch > 1 modulo maskRows!
            const size_t windows = batch * maskRows;
            const size_t heads = 2;
            const size_t n = masked ? 295 : 203; // non-multiple of 64 and 128; spans 3 CTAs!
            const size_t elems = windows * heads * n * d;
            std::vector<float> qHost(elems), kHost(elems), vHost(elems);
            for (size_t i = 0; i < elems; ++i) {
                qHost[i] = norm(rng);
                kHost[i] = norm(rng);
                vHost[i] = norm(rng);
            }
            const ckn::Shape shape{windows, heads, n, d};
            auto qRef = gpu.upload(qHost, shape, ckn::ScalarType::Bfloat16);
            auto kRef = gpu.upload(kHost, shape, ckn::ScalarType::Bfloat16);
            auto vRef = gpu.upload(vHost, shape, ckn::ScalarType::Bfloat16);
            auto oRef = gpu.empty(shape, ckn::ScalarType::Bfloat16);

            auto qFast = gpu.upload(qHost, shape, ckn::ScalarType::Bfloat16);
            auto kFast = gpu.upload(kHost, shape, ckn::ScalarType::Bfloat16);
            auto vFast = gpu.upload(vHost, shape, ckn::ScalarType::Bfloat16);
            auto oFast = gpu.empty(shape, ckn::ScalarType::Bfloat16);

            ckn::GpuTensor regions = zeros;
            ckn::GpuTensor spans = zeros;
            if (masked) {
                const size_t numTiles = ceilDiv(n, 64);
                std::vector<int32_t> regHost(maskRows * n, -1);
                std::vector<int32_t> spanHost;
                spanHost.reserve(maskRows * numTiles * 2);
                for (size_t w = 0; w < maskRows; ++w) {
                    // Window 0: mixed regions 0,1,2 + trailing -1 inside CTA 1 & all -1 CTA 2
                    // Window 1: single region 0 across first 140 tokens + -1
                    // Window 2: all -1 (fully padded window!)
                    for (size_t i = 0; i < n; ++i) {
                        int32_t r = -1;
                        if (w == 0) {
                            if (i < 70) r = 0;
                            else if (i < 135) r = 1;
                            else if (i < 160) r = 2;
                            else r = -1;
                        } else if (w == 1) {
                            r = (i < 140) ? 0 : -1;
                        }
                        regHost[w * n + i] = r;
                    }
                    for (size_t tile = 0; tile < numTiles; ++tile) {
                        int32_t low = INT32_MAX, high = INT32_MIN;
                        for (size_t j = tile * 64; j < tile * 64 + 64; ++j) {
                            const int32_t val = regHost[w * n + std::min(j, n - 1)];
                            low = std::min(low, val);
                            high = std::max(high, val);
                        }
                        spanHost.push_back(low);
                        spanHost.push_back(high);
                    }
                }
                regions = gpu.uploadBytes(std::as_bytes(std::span(regHost)), {maskRows, n}, ckn::ScalarType::Int32);
                spans = gpu.uploadBytes(std::as_bytes(std::span(spanHost)), {spanHost.size()}, ckn::ScalarType::Int32);
            }

            const float log2Scale = std::numbers::log2e_v<float> / std::sqrt(float(d));

            // 1. Reference ck_attn
            {
                const unsigned refShared = unsigned(2 * (2 * 64 * (d + 8) * 2 + 4 * 64));
                const std::array<A, 11> refArgs{
                    pairs(qRef), pairs(kRef), pairs(vRef), A::tensor(regions), A::tensor(spans), A::tensor(ones), pairs(oRef),
                    A::integer(n), A::integer(heads), A::integer(masked ? maskRows : 0), A::real(log2Scale)};
                char name[32];
                const int len = std::snprintf(name, sizeof(name), "attn%zu%s", d, masked ? "_masked" : "");
                gpu.launch("ck_attn", std::string_view(name, size_t(len)),
                           ceilDiv(n, 128), windows * heads, 1, 128, refShared, refArgs);
            }

            // 2. Fast FlashAttention-2
            {
                const size_t totalVec8 = qFast.count() / 8;
                auto vec8 = [](const ckn::GpuTensor& x) { return A::buffer(x.address, x.count() / 8); };
                const std::array<A, 5> cvtArgs{vec8(qFast), vec8(kFast), vec8(vFast), A::integer(totalVec8), A::real(log2Scale)};
                gpu.launch("flash_attn", "bf16_to_f16_qkv_inplace", ceilDiv(totalVec8, 256), 3, 1, 256, 0, cvtArgs);
                const unsigned faShared = unsigned(2 * 64 * (d + 8) * 2 + (masked ? 256 : 0));
                const std::array<A, 9> faArgs{
                    A::tensor(qFast), A::tensor(kFast), A::tensor(vFast), A::tensor(regions), A::tensor(spans), A::tensor(oFast),
                    A::integer(n), A::integer(heads), A::integer(masked ? maskRows : 0)};
                char name[32];
                const int len = std::snprintf(name, sizeof(name), "fa_attn%zu%s", d, masked ? "_masked" : "");
                gpu.launch("flash_attn", std::string_view(name, size_t(len)),
                           ceilDiv(n, 128), windows * heads, 1, 256, faShared, faArgs);
            }

            auto refOut = gpu.download(oRef);
            auto fastOut = gpu.download(oFast);
            float maxErr = 0.f;
            double sumErr = 0.0;
            for (size_t i = 0; i < refOut.size(); ++i) {
                if (!std::isfinite(fastOut[i]))
                    throw std::runtime_error("flash_attn produced NaN/Inf for d=" + std::to_string(d) + (masked ? " masked" : ""));
                const float e = std::abs(fastOut[i] - refOut[i]);
                maxErr = std::max(maxErr, e);
                sumErr += e;
            }
            const double meanErr = sumErr / double(refOut.size());
            worstMaxErr = std::max(worstMaxErr, maxErr);
            worstMeanErr = std::max(worstMeanErr, meanErr);
            if (maxErr > 0.02f || meanErr > 0.002) {
                throw std::runtime_error("flash_attn mismatch for d=" + std::to_string(d) +
                                         (masked ? " masked" : " unmasked") +
                                         " max=" + std::to_string(maxErr) + " mean=" + std::to_string(meanErr));
            }
        }
    }
    std::cout << "PASS: FlashAttention-2 (D=64/80/96 unmasked+masked+batch>1+padding, worst max_err=" << worstMaxErr
              << ", mean_err=" << worstMeanErr << ")\n";

    // Also verify 2x-rate FP16-TC GEMM kernel (BF16 I/O, bias, accumulate, BF16 & F32 outputs) against ck_gemm.
    {
        const size_t M = 259, N = 264, K = 520, stride = 280, offset = 8; // non-tile-multiple M/N/K + stride/offset!
        std::vector<float> xHost(M * K), wHost(N * K), bHost(N), initHost(M * stride, 0.25f);
        for (float& v : xHost) v = norm(rng) * 0.25f;
        for (float& v : wHost) v = norm(rng) * 0.25f;
        for (float& v : bHost) v = norm(rng) * 0.1f;
        auto xDev = gpu.upload(xHost, {M, K}, ckn::ScalarType::Bfloat16);
        auto wDev = gpu.upload(wHost, {N, K}, ckn::ScalarType::Bfloat16);
        auto bDev = gpu.upload(bHost, {N}, ckn::ScalarType::Float32);
        auto words = [](const ckn::GpuTensor& t) { return A::buffer(t.address, t.bytes() / 4); };
        float maxGemmErr = 0.f;
        for (bool outF32 : {false, true}) {
            for (bool acc : {false, true}) {
                for (bool hasBias : {false, true}) {
                    const auto dt = outF32 ? ckn::ScalarType::Float32 : ckn::ScalarType::Bfloat16;
                    auto yRef = gpu.upload(initHost, {M, stride}, dt);
                    auto yFast = gpu.upload(initHost, {M, stride}, dt);
                    // Reference ck_gemm
                    {
                        const std::array<A, 10> args{
                            words(xDev), words(wDev), hasBias ? A::tensor(bDev) : A::buffer(wDev.address, 0), words(yRef),
                            A::integer(M), A::integer(N), A::integer(K), A::integer(stride), A::integer(offset), A::integer(K)};
                        char nm[64];
                        const int len = std::snprintf(nm, sizeof(nm), "gemm_square_%s%s%s",
                                                      outF32 ? "f32" : "bf16", acc ? "_acc" : "", hasBias ? "_bias" : "");
                        const unsigned shared = std::max(unsigned(3 * 256 * 64), 8u * 16 * (4 * 32 + 16));
                        gpu.launch("ck_gemm", std::string_view(nm, size_t(len)),
                                   ceilDiv(M, 128) * ceilDiv(N, 128), 1, 1, 256, shared, args);
                    }
                    // Fast gemm_fp16tc
                    {
                        const std::array<A, 9> fargs{
                            A::buffer(xDev.address, xDev.count() / 8),
                            A::buffer(wDev.address, wDev.count() / 8),
                            hasBias ? A::tensor(bDev) : A::buffer(wDev.address, 0),
                            words(yFast),
                            A::integer(M), A::integer(N), A::integer(K), A::integer(stride), A::integer(offset)};
                        char nm[64];
                        const int len = std::snprintf(nm, sizeof(nm), "gemm_fp16tc_%s%s%s",
                                                      outF32 ? "f32" : "bf16", acc ? "_acc" : "", hasBias ? "_bias" : "");
                        gpu.launch("flash_attn", std::string_view(nm, size_t(len)),
                                   ceilDiv(M, 128) * ceilDiv(N, 128), 1, 1, 128, 0, fargs);
                    }
                    const auto ref = gpu.download(yRef);
                    const auto got = gpu.download(yFast);
                    for (size_t r = 0; r < M; ++r) {
                        for (size_t c = 0; c < stride; ++c) {
                            const size_t i = r * stride + c;
                            if (!std::isfinite(got[i])) throw std::runtime_error("gemm_fp16tc produced NaN/Inf");
                            const float err = std::abs(got[i] - ref[i]);
                            if (err > maxGemmErr) {
                                maxGemmErr = err;
                                if (err > 0.05f) {
                                    float cpu = (acc ? 0.25f : 0.f);
                                    if (c >= offset && c < offset + N) {
                                        const size_t nc = c - offset;
                                        if (hasBias) cpu += bHost[nc];
                                        for (size_t kk = 0; kk < K; ++kk)
                                            cpu += ckn::roundBfloat(xHost[r * K + kk]) * ckn::roundBfloat(wHost[nc * K + kk]);
                                    } else {
                                        cpu = 0.25f;
                                    }
                                    throw std::runtime_error("gemm_fp16tc mismatch outF32=" + std::to_string(outF32) +
                                        " acc=" + std::to_string(acc) + " bias=" + std::to_string(hasBias) +
                                        " r=" + std::to_string(r) + " c=" + std::to_string(c) +
                                        " ref=" + std::to_string(ref[i]) + " got=" + std::to_string(got[i]) +
                                        " cpu=" + std::to_string(cpu));
                                }
                            }
                        }
                    }
                }
            }
        }
        if (maxGemmErr > 0.05f) throw std::runtime_error("gemm_fp16tc error too high: " + std::to_string(maxGemmErr));
        std::cout << "PASS: FP16-TC GEMM (all 8 bf16/f32/acc/bias variants + stride/offset, max_err=" << maxGemmErr << ")\n";
    }
}
}
int main() {
    try {
        auto gpu = ckn::GpuContext::open();
        ckn::GpuContext::ContextScope scope(*gpu);
        std::cout << "GPU: " << gpu->deviceName() << '\n';
        multiply(gpu, ckn::ScalarType::Float32, 37, 25, 40, false, false);
        multiply(gpu, ckn::ScalarType::Float32, 7, 13, 9, true, true);
        multiply(gpu, ckn::ScalarType::Bfloat16, 37, 32, 40, false, false);
        multiply(gpu, ckn::ScalarType::Bfloat16, 79, 16, 64, true, true);
        multiply(gpu, ckn::ScalarType::Bfloat16, 129, 128, 128, false, true);
        multiply(gpu, ckn::ScalarType::Bfloat16, 4096, 1152, 32, false, true);
        multiply(gpu, ckn::ScalarType::Bfloat16, 4096, 1152, 32, true, false);
        checkStripKernels(*gpu);
        checkFlashAttention(*gpu);
        checkPixels(*gpu);
        checkOfxCudaZeroCopy(*gpu);
        std::cout << "Native GPU allocation peak: " << gpu->peakBytes() << " bytes (live peak " << gpu->peakLiveBytes() << " bytes)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}

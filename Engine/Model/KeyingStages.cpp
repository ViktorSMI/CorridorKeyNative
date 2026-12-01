#include "KeyingStages.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace ckn {
namespace {
using namespace layers;
constexpr Convolution stem{32, 16, 8}, down{8, 4, 2}, smooth{3, 1, 1};
BlockSpec full(bool temporal, size_t heads) { return {AttentionKind::Full, temporal, heads, 16, 0, 0}; }
BlockSpec window(bool temporal, size_t heads, size_t y, size_t x) { return {AttentionKind::Window, temporal, heads, 16, y, x}; }
BlockSpec cross(bool temporal, size_t heads) { return {AttentionKind::CrossWindow, temporal, heads, 16, 0, 0}; }
size_t blockCount(const WeightLoader& loader, const char* name) {
    size_t n = 0;
    while (n < 64 && loader.has(std::string(name) + "." + std::to_string(n) + ".norm1.weight")) ++n;
    return n;
}

GpuTensor depatch(GpuContext& gpu, const GpuTensor& tokens, const GpuTensor& weights, const GpuTensor& bias) {
    const size_t n = tokens.shape[0], h = tokens.shape[2], w = tokens.shape[3], d = tokens.shape[4];
    const auto [height, width] = stem.inverse(h, w);
    const size_t channels = bias.count(), projected = weights.shape[0];
    auto output = gpu.empty({n, channels, height, width}, ScalarType::Float32);
    const size_t avail = gpu.availableBytes();
    const bool highHeadroom = avail >= (size_t(2048) << 20) || (gpu.isCapturing() && avail >= (size_t(1024) << 20));
    const size_t cap = highHeadroom ? (size_t(384) << 20) : (size_t(80) << 20);
    const size_t stripBudget = std::min(cap, avail > (size_t(16) << 20) ? avail * 55 / 100 : avail * 75 / 100);
    const size_t bytesPerPatchRow = w * projected * sizeof(float) + w * d * 2;
    const size_t stripRows = std::clamp(bytesPerPatchRow ? stripBudget / bytesPerPatchRow : h, size_t(1), h);
    using Arg = KernelArg;
    for (size_t frame = 0; frame < n; ++frame) {
        const auto image = output.rows(frame, 1);
        const auto patches = tokens.rows(frame, 1).reshape({h * w, d});
        for (size_t y = 0; y < height; y += stripRows * stem.stride) {
            const size_t rows = std::min(stripRows * stem.stride, height - y);
            const size_t first = (y + stem.padding + stem.stride > stem.kernel)
                ? (y + stem.padding + stem.stride - stem.kernel) / stem.stride : 0;
            const size_t last = std::min(h - 1, (y + rows - 1 + stem.padding) / stem.stride);
            const size_t count = (last - first + 1) * w;
            auto columns = gpu.empty({count, projected}, ScalarType::Float32);
            {
                auto halfPatches = half(gpu, patches.rows(first * w, count));
                matrixMultiply(gpu, halfPatches, weights, nullptr, columns);
            }
            const std::array args{Arg::tensor(columns), Arg::tensor(bias), Arg::tensor(image),
                Arg::integer(w), Arg::integer(h), Arg::integer(stem.kernel), Arg::integer(stem.stride),
                Arg::integer(stem.padding), Arg::integer(width), Arg::integer(height), Arg::integer(first),
                Arg::integer(y), Arg::integer(rows)};
            gpu.launch("pixels", "depatch_strip", (rows * width * channels + 255) / 256, 1, 1, 256, 0, args);
        }
    }
    return output;
}
} // namespace

GpuTensor KeyingStageOne::UpsampleSlots::forward(GpuContext& gpu, const GpuTensor& x, bool evictAfter) const {
    pack.ensureResident(gpu);
    const auto& blob = pack.residentBlob;
    const auto projW = projection.weight.bind(blob), projB = projection.bias.bind(blob);
    const auto smoothW = smoothing.weight.bind(blob), smoothB = smoothing.bias.bind(blob);
    const auto [n, h, w, c] = nhwc(x);
    const size_t projOut = projW.shape[0];
    const size_t cOut = projOut / 16;

    // Allocate final output once, then project + pixelShuffle + smooth in frame chunks
    // so projected [n, h, w, 8192] never sits alive concurrently across all frames or during smooth.
    auto output = gpu.empty({n, h * 4, w * 4, cOut}, ScalarType::Float32);
    const size_t avail = gpu.availableBytes();
    const size_t perFrameProj = h * w * projOut * sizeof(float) + h * w * c * 2;
    const size_t step = std::clamp(perFrameProj ? std::min(size_t(256) << 20, avail * 60 / 100) / perFrameProj : n, size_t(1), n);

    for (size_t i = 0; i < n; i += step) {
        const size_t cnt = std::min(step, n - i);
        auto outSlice = output.rows(i, cnt);
        {
            auto projected = gpu.empty({cnt, h, w, projOut}, ScalarType::Float32);
            {
                auto xHalf = half(gpu, x.reshape({n, h * w, c}).rows(i, cnt).reshape({cnt * h * w, c}));
                matrixMultiply(gpu, xHalf, projW, &projB, projected);
            }
            pixelShuffleInto(gpu, projected, outSlice, 4);
        }
        convolution(gpu, outSlice, true, smooth, smoothW, smoothB, outSlice, cOut, 0, true);
    }
    if (evictAfter) pack.evictGpu();
    return output;
}

GpuTensor KeyingStageOne::FuseSlots::forward(GpuContext& gpu, const GpuTensor& x, bool evictAfter) const {
    pack.ensureResident(gpu);
    const auto& blob = pack.residentBlob;
    const auto scW = shortcut.weight.bind(blob), scB = shortcut.bias.bind(blob);
    const auto guW = gateUp.weight.bind(blob), guB = gateUp.bias.bind(blob);
    const auto normW = norm.bind(blob), downW = down.bind(blob);

    const size_t c = x.shape.back(), totalRows = x.count() / c;
    const size_t outC = scW.shape[0], gateOut = guW.shape[0];
    auto output = gpu.empty({totalRows, outC}, ScalarType::Float32);
    const size_t avail = gpu.availableBytes();
    const size_t bytesPerRow = c * 2 + gateOut * 2 + (gateOut / 2 + 8) * 2;
    const size_t cap = std::min(size_t(192) << 20, avail > (size_t(16) << 20) ? avail * 65 / 100 : avail * 75 / 100);
    const size_t step = std::clamp(bytesPerRow ? cap / bytesPerRow : totalRows, size_t(64), totalRows);

    const auto flatX = x.reshape({totalRows, c});
    for (size_t row = 0; row < totalRows; row += step) {
        const size_t cnt = std::min(step, totalRows - row);
        const auto xSlice = flatX.rows(row, cnt);
        const auto outSlice = output.rows(row, cnt);
        {
            auto xHalf = half(gpu, xSlice);
            matrixMultiply(gpu, xHalf, scW, &scB, outSlice);
        }
        auto normalized = normalize(gpu, xSlice.reshape({cnt, 1, 1, c}), normW, Shift::none(1, 1));
        auto hidden = gpu.empty({cnt, gateOut}, ScalarType::Bfloat16);
        matrixMultiply(gpu, normalized, guW, &guB, hidden);
        normalized = {};
        auto activated = swiglu(gpu, hidden);
        hidden = {};
        matrixMultiply(gpu, activated, downW, nullptr, outSlice, true);
    }
    if (evictAfter) pack.evictGpu();
    return output;
}

KeyingStageOne::KeyingStageOne(const WeightLoader& l, WeightResidency mode)
    : mode_(mode), hostBacked_(mode != WeightResidency::Resident) {
    const bool keepHost = hostBacked_;
    const bool uploadGpu = mode == WeightResidency::Resident;

    {
        WeightPackBuilder b;
        stem_ = {b.matrix(l, "stem.conv.weight"), b.float32(l, "stem.conv.bias")};
        stemPack_ = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        down_ = {b.convolutionNHWC(l, "down.conv.weight"), b.float32(l, "down.conv.bias")};
        downPack_ = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        middleDown_ = {b.convolutionNHWC(l, "mid_down.conv.weight"), b.float32(l, "mid_down.conv.bias")};
        middleDownPack_ = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        fuse_.shortcut = {b.matrix(l, "fuse.linear_shortcut.weight"), b.float32(l, "fuse.linear_shortcut.bias")};
        fuse_.norm = b.float32(l, "fuse.norm.weight");
        fuse_.gateUp = {b.stacked(l, {"fuse.w_gate.weight", "fuse.w_up.weight"}),
                        b.concatenated(l, {"fuse.w_gate.bias", "fuse.w_up.bias"})};
        fuse_.down = b.withBias(l, "fuse.w_down.weight", "fuse.w_down.bias");
        fuse_.pack = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        middleUp_.projection = {b.matrix(l, "mid_up.proj.weight"), b.float32(l, "mid_up.proj.bias")};
        middleUp_.smoothing = {b.convolutionNHWC(l, "mid_up.smooth.weight"), b.float32(l, "mid_up.smooth.bias")};
        middleUp_.pack = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        up_.projection = {b.matrix(l, "up.proj.weight"), b.float32(l, "up.proj.bias")};
        up_.smoothing = {b.convolutionNHWC(l, "up.smooth.weight"), b.float32(l, "up.smooth.bias")};
        up_.pack = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    {
        WeightPackBuilder b;
        middleScale_ = b.float32(l, "mid_skip_scale");
        skipScale_ = b.float32(l, "uskip_scale");
        lateScale_ = b.float32(l, "patch_late_skip_scale");
        scalesPack_ = b.finalize(l.gpu, keepHost, uploadGpu);
    }

    encoder_ = loadBlocks(l, "enc_16", std::vector<BlockSpec>(blockCount(l, "enc_16"), full(false, 8)), keepHost, uploadGpu);
    body_ = loadBlocks(l, "body_64", std::vector<BlockSpec>(blockCount(l, "body_64"), full(true, 16)), keepHost, uploadGpu);
    std::array phases{window(true, 8, 0, 0), window(true, 8, 8, 8), window(true, 8, 8, 0), window(true, 8, 0, 8)};
    std::vector<BlockSpec> middle;
    for (size_t i = 0; i < blockCount(l, "mid_16"); ++i) middle.push_back(phases[i % 4]);
    middle_ = loadBlocks(l, "mid_16", middle, keepHost, uploadGpu);
    std::vector<BlockSpec> decoder = blockCount(l, "dec_16") == 8
        ? std::vector<BlockSpec>{phases[0], phases[1], cross(true, 8), phases[2], phases[3], cross(true, 8), phases[2], phases[3]}
        : std::vector<BlockSpec>{phases[0], phases[1], cross(true, 8), cross(true, 8), phases[2], phases[3]};
    decoder_ = loadBlocks(l, "dec_16", decoder, keepHost, uploadGpu);
}

void KeyingStageOne::setResidency(WeightResidency mode) {
    if (mode != WeightResidency::Resident && !hostBacked_)
        throw std::logic_error("KeyingStageOne was loaded without host weight backup");
    mode_ = mode;
    if (mode != WeightResidency::Resident) evictGpu();
}

void KeyingStageOne::evictEncoder() const {
    stemPack_.evictGpu();
    for (auto& b : encoder_) b.evictGpu();
}

void KeyingStageOne::evictGpu() const {
    evictEncoder();
    downPack_.evictGpu();
    middleDownPack_.evictGpu();
    scalesPack_.evictGpu();
    fuse_.pack.evictGpu();
    middleUp_.pack.evictGpu();
    up_.pack.evictGpu();
    for (auto& b : body_) b.evictGpu();
    for (auto& b : middle_) b.evictGpu();
    for (auto& b : decoder_) b.evictGpu();
}

SpatialEncoding KeyingStageOne::encode(GpuContext& gpu, AttentionCache& cache,
                                       const GpuTensor& image, const GpuTensor& quality) const {
    const bool streamBlocks = mode_ == WeightResidency::BlockStream;
    stemPack_.ensureResident(gpu);
    if (!streamBlocks) {
        for (auto& b : encoder_) b.ensureResident(gpu);
    }
    const auto stemW = stem_.weight.bind(stemPack_.residentBlob);
    const auto stemB = stem_.bias.bind(stemPack_.residentBlob);
    const size_t h = image.shape.at(2) / 16, w = image.shape.at(3) / 16, channels = stemW.shape[0];
    auto patch = gpu.empty({1, h, w, channels}, ScalarType::Float32);
    convolution(gpu, image, false, stem, stemW, stemB, patch, channels);
    auto encoded = gpu.copy(patch).reshape({1, 1, h, w, channels});
    encoded = runBlockStack(gpu, cache, encoder_, std::move(encoded), &quality, streamBlocks);
    if (mode_ == WeightResidency::BlockStream) {
        stemPack_.evictGpu();
        for (auto& b : encoder_) b.evictGpu();
    }
    return {SpillableTensor(std::move(patch)), SpillableTensor(encoded.reshape({1, h, w, channels}))};
}

GpuTensor KeyingStageOne::forward(GpuContext& gpu, AttentionCache& cache, std::span<const StageOneFrame> inputs) const {
    const bool streamBlocks = mode_ == WeightResidency::BlockStream;
    const bool evictIntermediate = mode_ == WeightResidency::BlockStream;
    const size_t frames = inputs.size();
    const auto& sample = inputs.front();
    const size_t h16 = sample.spatial.patch.shape.at(1), w16 = sample.spatial.patch.shape.at(2);
    const size_t h64 = h16 / 4, w64 = w16 / 4;
    const size_t d16 = stem_.weight.shape.at(0), d64 = fuse_.shortcut.weight.shape.at(0);
    const size_t featureChannels = sample.foundation.cradio.shape.at(1)
        + sample.foundation.moge.shape.at(1)
        + sample.recurrent.shape.at(1);
    const size_t stride = featureChannels + d16;

    scalesPack_.ensureResident(gpu);
    downPack_.ensureResident(gpu);
    const auto downW = down_.weight.bind(downPack_.residentBlob);
    const auto downB = down_.bias.bind(downPack_.residentBlob);

    auto combined = gpu.empty({frames, h64, w64, stride}, ScalarType::Float32);
    for (size_t i = 0; i < frames; ++i) {
        const auto& frame = inputs[i];
        const auto plane = combined.rows(i, 1);
        size_t offset = 0;
        {
            auto c = frame.foundation.cradio.materialize(gpu);
            channelsLast(gpu, c, plane, stride, offset);
            offset += c.shape[1];
        }
        {
            auto m = frame.foundation.moge.materialize(gpu);
            channelsLast(gpu, m, plane, stride, offset);
            offset += m.shape[1];
        }
        channelsLast(gpu, frame.recurrent, plane, stride, offset);
        offset += frame.recurrent.shape[1];
        {
            auto enc = frame.spatial.encoded.materialize(gpu);
            convolution(gpu, enc, true, down, downW, downB, plane, stride, featureChannels);
        }
    }
    if (evictIntermediate) downPack_.evictGpu();

    auto coarse = fuse_.forward(gpu, combined, evictIntermediate).reshape({1, frames, h64, w64, d64});
    combined = {};

    const size_t split = body_.size() / 2;
    if (!streamBlocks) {
        for (size_t i = 0; i < split; ++i) body_[i].ensureResident(gpu);
    }
    coarse = runBlockStack(gpu, cache, std::span(body_).subspan(0, split), std::move(coarse), nullptr, streamBlocks);
    if (evictIntermediate) {
        for (size_t i = 0; i < split; ++i) body_[i].evictGpu();
    }

    auto middle = middleUp_.forward(gpu, coarse.reshape({frames, h64, w64, d64}), evictIntermediate);
    const auto midScale = middleScale_.bind(scalesPack_.residentBlob);
    for (size_t i = 0; i < frames; ++i) {
        auto enc = inputs[i].spatial.encoded.materialize(gpu);
        addScaled(gpu, middle.rows(i, 1), enc, midScale);
    }
    middle = middle.reshape({1, frames, h16, w16, d16});
    if (!streamBlocks) {
        for (auto& b : middle_) b.ensureResident(gpu);
    }
    middle = runBlockStack(gpu, cache, middle_, std::move(middle), nullptr, streamBlocks);
    if (evictIntermediate) {
        for (auto& b : middle_) b.evictGpu();
    }

    middleDownPack_.ensureResident(gpu);
    convolution(gpu, middle.reshape({frames, h16, w16, d16}), true, down,
                middleDown_.weight.bind(middleDownPack_.residentBlob),
                middleDown_.bias.bind(middleDownPack_.residentBlob),
                coarse, d64, 0, true);
    if (evictIntermediate) middleDownPack_.evictGpu();

    if (!streamBlocks) {
        for (size_t i = split; i < body_.size(); ++i) body_[i].ensureResident(gpu);
    }
    coarse = runBlockStack(gpu, cache, std::span(body_).subspan(split), std::move(coarse), nullptr, streamBlocks);
    if (evictIntermediate) {
        for (size_t i = split; i < body_.size(); ++i) body_[i].evictGpu();
    }

    auto decoded = up_.forward(gpu, coarse.reshape({frames, h64, w64, d64}), evictIntermediate);
    coarse = {};
    addScaled(gpu, decoded, middle, skipScale_.bind(scalesPack_.residentBlob));
    middle = {};

    decoded = decoded.reshape({1, frames, h16, w16, d16});
    const size_t late = decoder_.size() > 2 ? decoder_.size() - 2 : 0;
    if (!streamBlocks) {
        for (auto& b : decoder_) b.ensureResident(gpu);
    }
    decoded = runBlockStack(gpu, cache, std::span(decoder_).subspan(0, late), std::move(decoded), nullptr, streamBlocks);
    {
        const auto batch = decoded.reshape({frames, h16, w16, d16});
        const auto lScale = lateScale_.bind(scalesPack_.residentBlob);
        for (size_t frame = 0; frame < frames; ++frame) {
            auto patch = inputs[frame].spatial.patch.materialize(gpu);
            addScaled(gpu, batch.rows(frame, 1), patch, lScale);
        }
    }
    decoded = runBlockStack(gpu, cache, std::span(decoder_).subspan(late), std::move(decoded), nullptr, streamBlocks);

    if (mode_ != WeightResidency::Resident) evictGpu();
    return decoded;
}

KeyingStageTwo::KeyingStageTwo(const WeightLoader& l, WeightResidency mode)
    : mode_(mode), hostBacked_(mode != WeightResidency::Resident) {
    const bool keepHost = hostBacked_;
    const bool uploadGpu = mode == WeightResidency::Resident;
    {
        WeightPackBuilder b;
        patchOne_ = {b.matrix(l, "patch_1.conv.weight"), b.float32(l, "patch_1.conv.bias")};
        patchTwo_ = {b.matrix(l, "patch_2.conv.weight"), b.float32(l, "patch_2.conv.bias")};
        gate_ = {b.matrix(l, "patch_2_gate.weight"), b.float32(l, "patch_2_gate.bias")};
        channels_ = l.weights.at(l.prefix + "depatchify.deconv.weight").shape.at(0);
        batonChannels_ = channels_ - patchOne_.weight.shape.at(0);
        depatch_ = {b.transposedConvolution(l, "depatchify.deconv.weight"), b.float32(l, "depatchify.deconv.bias")};
        ioPack_ = b.finalize(l.gpu, keepHost, uploadGpu);
    }
    pre_ = loadBlocks(l, "pre_blocks", {
        full(false, 16), window(false, 16, 8, 8), cross(false, 16), window(false, 16, 8, 0),
        full(false, 16), cross(false, 16), window(false, 16, 0, 0), window(false, 16, 8, 8)
    }, keepHost, uploadGpu);
    final_ = loadBlocks(l, "final_blocks", {window(false, 16, 8, 0), window(false, 16, 0, 8)}, keepHost, uploadGpu);
}

void KeyingStageTwo::setResidency(WeightResidency mode) {
    if (mode != WeightResidency::Resident && !hostBacked_)
        throw std::logic_error("KeyingStageTwo was loaded without host weight backup");
    mode_ = mode;
    if (mode != WeightResidency::Resident) evictGpu();
}

void KeyingStageTwo::evictGpu() const {
    ioPack_.evictGpu();
    for (auto& b : pre_) b.evictGpu();
    for (auto& b : final_) b.evictGpu();
}

GpuTensor KeyingStageTwo::forward(GpuContext& gpu, AttentionCache& cache, GpuTensor rgb, GpuTensor baton) const {
    const bool streamBlocks = mode_ == WeightResidency::BlockStream;
    ioPack_.ensureResident(gpu);
    const auto& ioBlob = ioPack_.residentBlob;
    const auto p1W = patchOne_.weight.bind(ioBlob), p1B = patchOne_.bias.bind(ioBlob);
    const auto p2W = patchTwo_.weight.bind(ioBlob), p2B = patchTwo_.bias.bind(ioBlob);
    const auto gW = gate_.weight.bind(ioBlob), gB = gate_.bias.bind(ioBlob);
    const auto depW = depatch_.weight.bind(ioBlob), depB = depatch_.bias.bind(ioBlob);

    const size_t n = rgb.shape.at(0), h = rgb.shape.at(2) / 16, w = rgb.shape.at(3) / 16, d = channels_;
    if (baton.count() != n * h * w * batonChannels_) throw std::runtime_error("Stage two baton geometry mismatch");
    auto x = gpu.empty({n, 1, h, w, d}, ScalarType::Float32);
    place(gpu, baton.reshape({n, h, w, batonChannels_}), x, d, 0, 1.f);
    baton = {};
    const size_t rgbChannels = d - batonChannels_;
    auto skip = gpu.empty({n * h * w, rgbChannels}, ScalarType::Float32);

    // Strip-tiled shared im2col for patch_1 and patch_2 when full im2col exceeds workspace.
    const size_t kCols = p1W.shape.at(1);
    const size_t fullColsBytes = n * h * w * kCols * 2;
    const size_t avail = gpu.availableBytes();
    const bool highHeadroom = avail >= (size_t(2048) << 20) || (gpu.isCapturing() && avail >= (size_t(1024) << 20));
    const size_t cap = highHeadroom ? (size_t(512) << 20) : (size_t(128) << 20);
    const size_t colBudget = std::min(cap, avail > (size_t(16) << 20) ? avail * 55 / 100 : avail * 75 / 100);
    if (fullColsBytes <= colBudget) {
        auto columns = im2col(gpu, rgb, false, stem);
        matrixMultiply(gpu, columns, p1W, &p1B, x, false, d, batonChannels_);
        matrixMultiply(gpu, columns, p2W, &p2B, skip);
    } else {
        const size_t rowColsBytes = w * kCols * 2;
        const size_t stripOh = std::clamp(rowColsBytes ? colBudget / rowColsBytes : h, size_t(1), h);
        auto xFlat = x.reshape({n * h * w, d});
        for (size_t f = 0; f < n; ++f) {
            const auto rgbFrame = rgb.rows(f, 1);
            for (size_t oy = 0; oy < h; oy += stripOh) {
                const size_t rows = std::min(stripOh, h - oy);
                auto cols = im2colStrip(gpu, rgbFrame, false, stem, oy, rows);
                const size_t firstRow = (f * h + oy) * w, rowCount = rows * w;
                matrixMultiply(gpu, cols, p1W, &p1B, xFlat.rows(firstRow, rowCount), false, d, batonChannels_);
                matrixMultiply(gpu, cols, p2W, &p2B, skip.rows(firstRow, rowCount));
            }
        }
    }
    rgb = {};

    if (!streamBlocks) {
        for (auto& b : pre_) b.ensureResident(gpu);
    }
    x = runBlockStack(gpu, cache, pre_, std::move(x), nullptr, streamBlocks);
    if (mode_ == WeightResidency::BlockStream) {
        for (auto& b : pre_) b.evictGpu();
    }

    {
        auto gate = gpu.empty({n * h * w, rgbChannels}, ScalarType::Float32);
        {
            auto xHalf = half(gpu, x);
            matrixMultiply(gpu, xHalf, gW, &gB, gate);
        }
        addGated(gpu, x, skip, gate, d, batonChannels_);
    }
    skip = {};

    if (!streamBlocks) {
        for (auto& b : final_) b.ensureResident(gpu);
    }
    x = runBlockStack(gpu, cache, final_, std::move(x), nullptr, streamBlocks);
    if (mode_ == WeightResidency::BlockStream) {
        for (auto& b : final_) b.evictGpu();
    }

    auto out = depatch(gpu, x, depW, depB);
    return out;
}

} // namespace ckn

#include "Foundations.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include <array>
#include <stdexcept>

namespace ckn {
namespace {
using namespace layers;

TensorSlot packPlanes(WeightPackBuilder& b, const std::vector<float>& values, size_t h, size_t w, size_t c) {
    if (values.size() != h * w * c) throw std::runtime_error("Position grid geometry mismatch");
    std::vector<float> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = values[(i % (h * w)) * c + i / (h * w)];
    return b.addFloats(result, {1, c, h, w}, ScalarType::Float32);
}

struct PositionSlots {
    TensorSlot prefix, grid;
    Resize interpolation = Resize::Bilinear;
    Tensor table(GpuContext& gpu, const Tensor& blob, size_t h, size_t w, float sy, float sx, const Tensor& zero, const Tensor& one) const {
        auto pref = prefix.bind(blob);
        auto gr = grid.bind(blob);
        const size_t p = pref.shape.at(0), c = pref.shape.at(1);
        auto resized = resize(gpu, gr, h, w, sy, sx, interpolation, zero, one);
        auto output = gpu.zeros({p + h * w, c}, ScalarType::Float32);
        channelsLast(gpu, resized, output.at(p * c, {h * w, c}), c, 0);
        return output;
    }
};

Tensor tokenize(GpuContext& gpu, const Tensor& input, const Tensor& weight, const Tensor& bias, size_t patch,
                const Tensor& table, const Tensor& prefix) {
    const size_t batch = input.shape.at(0), h = input.shape.at(2), w = input.shape.at(3), channels = weight.shape.at(0);
    auto patches = gpu.empty({batch * (h / patch) * (w / patch), channels}, ScalarType::Float32);
    convolution(gpu, input, false, {patch, patch, 0}, weight, bias, patches, channels);
    return embedTokens(gpu, patches, prefix, table, batch);
}

struct StatsSlots {
    TensorSlot mean, deviation;
    static StatsSlots pack(WeightPackBuilder& b, const WeightLoader& l, const std::string& name) {
        return {b.float32(l, "stats." + name + "_mean"), b.float32(l, "stats." + name + "_std")};
    }
};

struct Radio {
    mutable WeightPack fixedPack;
    TensorSlot inputMean, inputStd, patch, bias;
    StatsSlots statistics;
    PositionSlots positions;
    mutable std::vector<VisionBlock> blocks;

    Radio(const WeightLoader& l, bool keepHost, bool uploadGpu) {
        const std::string prefix = "cradio.model.patch_generator";
        WeightPackBuilder b;
        inputMean = b.float32(l, "cradio.input_conditioner.norm_mean");
        inputStd = b.float32(l, "cradio.input_conditioner.norm_std");
        auto coordinates = l.read(prefix + ".pos_embed").second;
        auto clsSlot = b.float32(l, prefix + ".cls_token.token");
        const size_t c = clsSlot.shape.at(1);
        patch = b.matrix(l, prefix + ".embedder.weight");
        bias = b.addZeros({c}, ScalarType::Float32);
        positions = {clsSlot, packPlanes(b, coordinates, 128, 128, c), Resize::Bilinear};
        statistics = StatsSlots::pack(b, l, "cradio");
        fixedPack = b.finalize(l.gpu, keepHost, uploadGpu);

        blocks.reserve(27);
        for (size_t i = 0; i < 27; ++i)
            blocks.push_back(VisionBlock::timm(l, "cradio.model.blocks." + std::to_string(i), 16, 1e-6f, keepHost, uploadGpu));
    }

    void ensureResident(GpuContext& gpu, bool streamBlocks) const {
        fixedPack.ensureResident(gpu);
        if (!streamBlocks) {
            for (auto& block : blocks) block.ensureResident(gpu);
        } else {
            for (auto& block : blocks) block.evictGpu();
        }
    }
    void evictGpu() const {
        fixedPack.evictGpu();
        for (auto& block : blocks) block.evictGpu();
    }

    Tensor forward(GpuContext& gpu, const Tensor& display, const Tensor& zero, const Tensor& one, const Tensor& ones,
                   WeightResidency mode) const {
        const bool streamBlocks = mode == WeightResidency::BlockStream;
        const bool evictAfter = mode != WeightResidency::Resident;
        ensureResident(gpu, streamBlocks);
        const auto& blob = fixedPack.residentBlob;
        const size_t batch = display.shape.at(0), h = display.shape.at(2), w = display.shape.at(3), gh = h / 64, gw = w / 64;
        Tensor tokens;
        {
            auto inputFrame = resize(gpu, display, h / 4, w / 4, 4.f, 4.f, Resize::Area, inputMean.bind(blob), inputStd.bind(blob));
            const float scale = 128.f / float(std::max(gh, gw));
            auto table = positions.table(gpu, blob, gh, gw, scale, scale, zero, one);
            tokens = tokenize(gpu, inputFrame, patch.bind(blob), bias.bind(blob), 16, table, positions.prefix.bind(blob));
        }
        runVisionBlocks(gpu, blocks, tokens, batch, tokens.shape[1], ones, streamBlocks);
        auto out = standardizeFeatures(gpu, tokens, statistics.mean.bind(blob), statistics.deviation.bind(blob),
                                       batch, positions.prefix.shape.at(0), gh, gw, false);
        if (evictAfter) evictGpu();
        return out;
    }
};

struct Moge {
    mutable WeightPack fixedPack;
    TensorSlot inputMean, inputStd, patch, bias;
    PositionSlots positions;
    LayerNormSlots outputNorm;
    std::array<LinearSlots, 2> projections;
    StatsSlots statistics;
    mutable std::vector<VisionBlock> blocks;

    Moge(const WeightLoader& l, bool keepHost, bool uploadGpu) {
        const std::string prefix = "moge.backbone";
        WeightPackBuilder b;
        inputMean = b.float32(l, "moge.image_mean");
        inputStd = b.float32(l, "moge.image_std");
        auto pos = l.read(prefix + ".pos_embed").second;
        auto cls = l.read(prefix + ".cls_token").second;
        const size_t c = cls.size();
        for (size_t i = 0; i < c; ++i) cls[i] += pos[i];
        std::vector<float> grid(pos.begin() + c, pos.end());
        positions = {b.addFloats(cls, {1, c}, ScalarType::Float32), packPlanes(b, grid, 37, 37, c), Resize::Bicubic};
        patch = b.matrix(l, prefix + ".patch_embed.proj.weight");
        bias = b.float32(l, prefix + ".patch_embed.proj.bias");
        outputNorm = LayerNormSlots::pack(b, l, prefix + ".norm", 1e-6f);
        for (size_t i = 0; i < 2; ++i) projections[i] = LinearSlots::pack(b, l, {"moge.output_projections." + std::to_string(i)});
        statistics = StatsSlots::pack(b, l, "moge");
        fixedPack = b.finalize(l.gpu, keepHost, uploadGpu);

        blocks.reserve(12);
        for (size_t i = 0; i < 12; ++i)
            blocks.push_back(VisionBlock::timm(l, prefix + ".blocks." + std::to_string(i), 12, 1e-6f, keepHost, uploadGpu));
    }

    void ensureResident(GpuContext& gpu, bool streamBlocks) const {
        fixedPack.ensureResident(gpu);
        if (!streamBlocks) {
            for (auto& block : blocks) block.ensureResident(gpu);
        } else {
            for (auto& block : blocks) block.evictGpu();
        }
    }
    void evictGpu() const {
        fixedPack.evictGpu();
        for (auto& block : blocks) block.evictGpu();
    }

    Tensor forward(GpuContext& gpu, const Tensor& display, const Tensor& zero, const Tensor& one, const Tensor& ones,
                   WeightResidency mode) const {
        const bool streamBlocks = mode == WeightResidency::BlockStream;
        const bool evictAfter = mode != WeightResidency::Resident;
        ensureResident(gpu, streamBlocks);
        const auto& blob = fixedPack.residentBlob;
        const size_t batch = display.shape.at(0), h = display.shape.at(2) * 7 / 32, w = display.shape.at(3) * 7 / 32;
        const size_t gh = h / 14, gw = w / 14;
        Tensor tokens;
        {
            auto inputFrame = resize(gpu, display, h, w, 0.f, 0.f, Resize::Area, inputMean.bind(blob), inputStd.bind(blob));
            auto step = [](size_t grid) { return float(1.0 / ((double(grid) + 0.1) / 37.0)); };
            auto table = positions.table(gpu, blob, gh, gw, step(gh), step(gw), zero, one);
            tokens = tokenize(gpu, inputFrame, patch.bind(blob), bias.bind(blob), 14, table, positions.prefix.bind(blob));
        }
        const size_t n = tokens.shape[1];
        auto normLayer = outputNorm.bind(blob);
        std::array<LinearProjection, 2> projs{projections[0].bind(blob), projections[1].bind(blob)};
        auto output = gpu.empty({batch * n, normLayer.weight.count()}, ScalarType::Float32);
        runVisionBlocks(gpu, blocks, tokens, batch, n, ones, streamBlocks, [&](size_t i) {
            if (i == 5 || i == 11) {
                auto normed = normLayer.apply(gpu, tokens, ScalarType::Bfloat16);
                projs[i / 6].run(gpu, normed, output, i == 11);
            }
        });
        tokens = {};
        auto out = standardizeFeatures(gpu, output, statistics.mean.bind(blob), statistics.deviation.bind(blob), batch, 1, gh, gw, false);
        if (evictAfter) evictGpu();
        return out;
    }
};

struct RecurrentCrossSlots {
    LayerNormSlots caNorm, ffnNorm, saNorm;
    LinearSlots caQkv, caOut, fc1, fc2, saQkv, saOut;
    static RecurrentCrossSlots pack(WeightPackBuilder& b, const WeightLoader& l, const std::string& name) {
        return {
            LayerNormSlots::pack(b, l, name + ".ca_attention_norm", 1e-5f),
            LayerNormSlots::pack(b, l, name + ".mlp_norm", 1e-5f),
            LayerNormSlots::pack(b, l, name + ".attention_norm", 1e-5f),
            LinearSlots::pack(b, l, {name + ".ca_attention.query", name + ".ca_attention.key", name + ".ca_attention.value"}),
            LinearSlots::packTailed(b, l, name + ".ca_attention.out"),
            LinearSlots::pack(b, l, {name + ".mlp.dense_in"}),
            LinearSlots::packTailed(b, l, name + ".mlp.dense_out"),
            LinearSlots::pack(b, l, {name + ".attention.query", name + ".attention.key", name + ".attention.value"}),
            LinearSlots::packTailed(b, l, name + ".attention.out")
        };
    }
    void forward(GpuContext& gpu, const Tensor& blob, const Tensor& hidden, size_t n, const Tensor& kv, const Tensor& ones) const {
        VisionAttention cross{caNorm.bind(blob), caQkv.bind(blob), caOut.bind(blob), 8};
        VisionFeedForward ffn{ffnNorm.bind(blob), fc1.bind(blob), fc2.bind(blob)};
        VisionAttention self{saNorm.bind(blob), saQkv.bind(blob), saOut.bind(blob), 8};
        cross.forward(gpu, hidden, 1, n, &kv, ones);
        ffn.forward(gpu, hidden);
        self.forward(gpu, hidden, 1, n, nullptr, ones);
    }
};

struct Recurrent {
    mutable WeightPack encoderFixedPack;
    TensorSlot patch, bias;
    PositionSlots positions;
    LayerNormSlots encoderNorm;
    mutable std::vector<VisionBlock> blocks;

    mutable WeightPack corePack;
    TensorSlot inputGates, stateGates, stateNorm;
    std::vector<RecurrentCrossSlots> cross;
    LayerNormSlots outputNorm;
    StatsSlots statistics;

    Recurrent(const WeightLoader& l, bool keepHost, bool uploadGpu) {
        {
            WeightPackBuilder b;
            auto pos = l.read("rvm.base_posenc").second;
            auto cls = b.float32(l, "rvm.cls_token");
            const size_t c = cls.shape.at(1);
            patch = b.matrix(l, "rvm.patch_embed.weight");
            bias = b.float32(l, "rvm.patch_embed.bias");
            positions = {cls, packPlanes(b, pos, 16, 16, c), Resize::Bicubic};
            encoderNorm = LayerNormSlots::pack(b, l, "rvm.encoder_final_norm", 1e-5f);
            encoderFixedPack = b.finalize(l.gpu, keepHost, uploadGpu);
        }
        blocks.reserve(12);
        for (size_t i = 0; i < 12; ++i) {
            blocks.push_back(VisionBlock::recurrent(l, "rvm.encoder_layers." + std::to_string(i), 6, keepHost, uploadGpu));
        }
        {
            WeightPackBuilder b;
            const std::string core = "rvm.rnn_core";
            inputGates = b.stacked(l, {core + ".input_update.weight", core + ".input_reset.weight"});
            stateGates = b.stacked(l, {core + ".state_update.weight", core + ".state_reset.weight"});
            stateNorm = b.float32(l, core + ".state_layer_norm.weight");
            cross.reserve(4);
            for (size_t i = 0; i < 4; ++i)
                cross.push_back(RecurrentCrossSlots::pack(b, l, core + ".transformer.xa_blocks." + std::to_string(i)));
            outputNorm = LayerNormSlots::pack(b, l, core + ".transformer.output_norm", 1e-5f);
            statistics = StatsSlots::pack(b, l, "rvm");
            corePack = b.finalize(l.gpu, keepHost, uploadGpu);
        }
    }

    void ensureEncoderResident(GpuContext& gpu, bool streamBlocks) const {
        encoderFixedPack.ensureResident(gpu);
        if (!streamBlocks) {
            for (auto& block : blocks) block.ensureResident(gpu);
        } else {
            for (auto& block : blocks) block.evictGpu();
        }
    }
    void evictEncoder() const {
        encoderFixedPack.evictGpu();
        for (auto& block : blocks) block.evictGpu();
    }
    void ensureCoreResident(GpuContext& gpu) const { corePack.ensureResident(gpu); }
    void evictCore() const { corePack.evictGpu(); }

    Tensor encode(GpuContext& gpu, const Tensor& display, const Tensor& zero, const Tensor& one, const Tensor& ones,
                  WeightResidency mode) const {
        const bool streamBlocks = mode == WeightResidency::BlockStream;
        const bool evictAfter = mode != WeightResidency::Resident;
        ensureEncoderResident(gpu, streamBlocks);
        const auto& blob = encoderFixedPack.residentBlob;
        const size_t batch = display.shape.at(0), h = display.shape.at(2), w = display.shape.at(3), gh = h / 64, gw = w / 64;
        Tensor tokens;
        {
            auto input = resize(gpu, display, h / 4, w / 4, 4.f, 4.f, Resize::Bilinear, zero, one);
            auto table = positions.table(gpu, blob, gh, gw, 16.f / float(gh), 16.f / float(gw), zero, one);
            tokens = tokenize(gpu, input, patch.bind(blob), bias.bind(blob), 16, table, positions.prefix.bind(blob));
        }
        runVisionBlocks(gpu, blocks, tokens, batch, tokens.shape[1], ones, streamBlocks);
        auto norm = encoderNorm.bind(blob).apply(gpu, tokens, ScalarType::Float32);
        auto out = batch == 1
            ? norm.reshape({tokens.shape[1], tokens.shape[2]})
            : norm.reshape({batch, tokens.shape[1], tokens.shape[2]});
        if (evictAfter) evictEncoder();
        return out;
    }

    Tensor step(GpuContext& gpu, const Tensor& encoder, GpuTensor& state, size_t gh, size_t gw, const Tensor& ones) const {
        ensureCoreResident(gpu);
        const auto& blob = corePack.residentBlob;
        if (!state.storage) state = gpu.zeros(encoder.shape, ScalarType::Float32);
        const size_t n = encoder.shape.at(0), c = encoder.shape.at(1);
        auto next = gpu.empty(encoder.shape, ScalarType::Float32);
        auto gates = gpu.empty({n, 2 * c}, ScalarType::Float32);
        {
            auto encHalf = half(gpu, encoder);
            matrixMultiply(gpu, encHalf, inputGates.bind(blob), nullptr, gates);
        }
        {
            auto prevHalf = half(gpu, state);
            matrixMultiply(gpu, prevHalf, stateGates.bind(blob), nullptr, gates, true);
        }
        auto kv = recurrentKeys(gpu, gates, state, stateNorm.bind(blob));
        auto hidden = gpu.copy(encoder);
        for (const auto& block : cross) block.forward(gpu, blob, hidden, n, kv, ones);
        kv = {};
        auto normed = outputNorm.bind(blob).apply(gpu, hidden, ScalarType::Float32);
        hidden = {};
        recurrentMix(gpu, gates, normed, state, next);
        gates = {};
        normed = {};
        state = std::move(next);
        return standardizeFeatures(gpu, state, statistics.mean.bind(blob), statistics.deviation.bind(blob), 1, 1, gh, gw, true);
    }
};
} // namespace

struct FoundationNetworks::Impl {
    WeightResidency mode;
    bool hostBacked;
    Radio radio;
    Moge moge;
    Recurrent recurrent;
    GpuTensor ones, zero;

    Impl(const WeightLoader& loader, WeightResidency residency)
        : mode(residency),
          hostBacked(residency != WeightResidency::Resident),
          radio(loader, hostBacked, residency == WeightResidency::Resident),
          moge(loader, hostBacked, residency == WeightResidency::Resident),
          recurrent(loader, hostBacked, residency == WeightResidency::Resident),
          ones(loader.gpu.upload(std::array{1.f, 1.f, 1.f}, {3}, ScalarType::Float32, true)),
          zero(loader.gpu.upload(std::array{0.f}, {1}, ScalarType::Float32, true)) {}
};

FoundationNetworks::FoundationNetworks(const WeightLoader& loader, WeightResidency mode)
    : impl_(std::make_unique<Impl>(loader, mode)) {}
FoundationNetworks::~FoundationNetworks() = default;

WeightResidency FoundationNetworks::residency() const { return impl_->mode; }
bool FoundationNetworks::hasHostBackup() const { return impl_->hostBacked; }

void FoundationNetworks::setResidency(WeightResidency mode) {
    if (mode != WeightResidency::Resident && !impl_->hostBacked)
        throw std::logic_error("FoundationNetworks was loaded without host weight backup");
    impl_->mode = mode;
    if (mode != WeightResidency::Resident) evictGpu();
}

void FoundationNetworks::evictGpu() {
    impl_->radio.evictGpu();
    impl_->moge.evictGpu();
    impl_->recurrent.evictEncoder();
    impl_->recurrent.evictCore();
}

void FoundationNetworks::ensureResident(GpuContext& gpu) {
    impl_->radio.ensureResident(gpu, false);
    impl_->moge.ensureResident(gpu, false);
    impl_->recurrent.ensureEncoderResident(gpu, false);
    impl_->recurrent.ensureCoreResident(gpu);
}

FoundationFrame FoundationNetworks::encode(GpuContext& gpu, const GpuTensor& display) const {
    auto one = impl_->ones.rows(0, 1);
    auto cradio = impl_->radio.forward(gpu, display, impl_->zero, one, impl_->ones, impl_->mode);
    auto moge = impl_->moge.forward(gpu, display, impl_->zero, one, impl_->ones, impl_->mode);
    auto encoder = impl_->recurrent.encode(gpu, display, impl_->zero, one, impl_->ones, impl_->mode);
    return {SpillableTensor(std::move(cradio)), SpillableTensor(std::move(moge)), SpillableTensor(std::move(encoder))};
}

std::vector<FoundationFrame> FoundationNetworks::encodeBatch(GpuContext& gpu, size_t count,
                                                             const std::function<GpuTensor(size_t)>& prepareDisplay,
                                                             bool spillResults) const {
    std::vector<FoundationFrame> results(count);
    if (!count) return results;
    auto one = impl_->ones.rows(0, 1);

    auto chooseChunkSize = [&](size_t h, size_t w, size_t remaining) -> size_t {
        if (remaining <= 1) return 1;
        const size_t tokens = (h / 64) * (w / 64) + 16;
        // Conservative per-frame activation footprint across RADIO/MoGe/RVM vision blocks + display batch.
        const size_t perFrameBytes = 3 * h * w * 4 + tokens * (1152 * 16 + 4608 * 6) + (size_t(48) << 20);
        const size_t avail = gpu.availableBytes();
        const size_t headroom = size_t(512) << 20;
        if (avail <= headroom + perFrameBytes * 2) return 1;
        return std::clamp((avail - headroom) / perFrameBytes, size_t(1), std::min<size_t>(remaining, 4));
    };

    auto buildDisplayBatch = [&](size_t firstIdx, size_t chunk, std::optional<GpuTensor>& cachedFirst) -> GpuTensor {
        GpuTensor first = cachedFirst ? std::move(*cachedFirst) : prepareDisplay(firstIdx);
        cachedFirst.reset();
        if (chunk == 1) return first;
        const size_t h = first.shape.at(2), w = first.shape.at(3);
        auto batch = gpu.empty({chunk, 3, h, w}, ScalarType::Float32);
        gpu.copyInto(first, batch.rows(0, 1));
        first = {};
        for (size_t j = 1; j < chunk; ++j) {
            auto disp = prepareDisplay(firstIdx + j);
            gpu.copyInto(disp, batch.rows(j, 1));
        }
        return batch;
    };

    if (impl_->mode == WeightResidency::PhaseSwap && count > 1) {
        // Upload each foundation backbone once across the entire batch of frames, running batched chunks when VRAM permits.
        impl_->radio.ensureResident(gpu, false);
        for (size_t i = 0; i < count;) {
            std::optional<GpuTensor> firstDisp = prepareDisplay(i);
            const size_t chunk = chooseChunkSize(firstDisp->shape.at(2), firstDisp->shape.at(3), count - i);
            auto disp = buildDisplayBatch(i, chunk, firstDisp);
            auto out = impl_->radio.forward(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            disp = {};
            for (size_t j = 0; j < chunk; ++j) {
                results[i + j].cradio = SpillableTensor(chunk == 1 ? std::move(out) : gpu.copy(out.rows(j, 1)));
                if (spillResults) results[i + j].cradio.spillToHost(gpu);
            }
            i += chunk;
        }
        impl_->radio.evictGpu();

        impl_->moge.ensureResident(gpu, false);
        for (size_t i = 0; i < count;) {
            std::optional<GpuTensor> firstDisp = prepareDisplay(i);
            const size_t chunk = chooseChunkSize(firstDisp->shape.at(2), firstDisp->shape.at(3), count - i);
            auto disp = buildDisplayBatch(i, chunk, firstDisp);
            auto out = impl_->moge.forward(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            disp = {};
            for (size_t j = 0; j < chunk; ++j) {
                results[i + j].moge = SpillableTensor(chunk == 1 ? std::move(out) : gpu.copy(out.rows(j, 1)));
                if (spillResults) results[i + j].moge.spillToHost(gpu);
            }
            i += chunk;
        }
        impl_->moge.evictGpu();

        impl_->recurrent.ensureEncoderResident(gpu, false);
        for (size_t i = 0; i < count;) {
            std::optional<GpuTensor> firstDisp = prepareDisplay(i);
            const size_t chunk = chooseChunkSize(firstDisp->shape.at(2), firstDisp->shape.at(3), count - i);
            auto disp = buildDisplayBatch(i, chunk, firstDisp);
            auto out = impl_->recurrent.encode(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            disp = {};
            for (size_t j = 0; j < chunk; ++j) {
                if (chunk == 1) {
                    results[i + j].rvmEncoder = SpillableTensor(std::move(out));
                } else {
                    const size_t toks = out.shape.at(1), ch = out.shape.at(2);
                    results[i + j].rvmEncoder = SpillableTensor(gpu.copy(out.rows(j, 1).reshape({toks, ch})));
                }
                if (spillResults) results[i + j].rvmEncoder.spillToHost(gpu);
            }
            i += chunk;
        }
        impl_->recurrent.evictEncoder();
        return results;
    }

    if (impl_->mode == WeightResidency::Resident && count > 1) {
        for (size_t i = 0; i < count;) {
            std::optional<GpuTensor> firstDisp = prepareDisplay(i);
            const size_t chunk = chooseChunkSize(firstDisp->shape.at(2), firstDisp->shape.at(3), count - i);
            auto disp = buildDisplayBatch(i, chunk, firstDisp);
            auto cradio = impl_->radio.forward(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            auto moge = impl_->moge.forward(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            auto enc = impl_->recurrent.encode(gpu, disp, impl_->zero, one, impl_->ones, WeightResidency::Resident);
            disp = {};
            for (size_t j = 0; j < chunk; ++j) {
                if (chunk == 1) {
                    results[i + j] = {SpillableTensor(std::move(cradio)), SpillableTensor(std::move(moge)), SpillableTensor(std::move(enc))};
                } else {
                    const size_t toks = enc.shape.at(1), ch = enc.shape.at(2);
                    results[i + j] = {
                        SpillableTensor(gpu.copy(cradio.rows(j, 1))),
                        SpillableTensor(gpu.copy(moge.rows(j, 1))),
                        SpillableTensor(gpu.copy(enc.rows(j, 1).reshape({toks, ch})))
                    };
                }
                if (spillResults) results[i + j].spillToHost(gpu);
            }
            i += chunk;
        }
        return results;
    }

    for (size_t i = 0; i < count; ++i) {
        auto display = prepareDisplay(i);
        results[i] = encode(gpu, display);
        if (spillResults) results[i].spillToHost(gpu);
    }
    return results;
}

GpuTensor FoundationNetworks::recur(GpuContext& gpu, const FoundationFrame& frame, GpuTensor& state) const {
    auto encoder = frame.rvmEncoder.materialize(gpu);
    const size_t gh = frame.cradio.shape.at(2), gw = frame.cradio.shape.at(3);
    return impl_->recurrent.step(gpu, encoder, state, gh, gw, impl_->ones);
}

void FoundationNetworks::evictRecurrentCore() {
    impl_->recurrent.evictCore();
}

} // namespace ckn

#include "VisionTransformer.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace ckn::layers {
namespace {
using A = KernelArg;
A t(const Tensor& x) { return A::tensor(x); }
A u(size_t x) { return A::integer(x); }
A f(float x) { return A::real(x); }
size_t ceil(size_t n, size_t d) { return (n + d - 1) / d; }
void ops(GpuContext& g, const char* name, size_t count, std::initializer_list<A> args) {
    g.launch("ck_ops", name, ceil(count, 256), 1, 1, 256, 0, {args.begin(), args.size()});
}
void warps(GpuContext& g, const char* name, size_t rows, std::initializer_list<A> args) {
    g.launch("ck_ops", name, ceil(rows, 8), 1, 1, 256, 0, {args.begin(), args.size()});
}
}

LayerNormalization LayerNormalization::load(const WeightLoader& loader, const std::string& name, float epsilon) {
    return {loader.float32(name + ".weight"), loader.float32(name + ".bias"), epsilon};
}
LayerNormSlots LayerNormSlots::pack(WeightPackBuilder& b, const WeightLoader& loader, const std::string& name, float epsilon) {
    return {b.float32(loader, name + ".weight"), b.float32(loader, name + ".bias"), epsilon};
}
Tensor LayerNormalization::apply(GpuContext& gpu, const Tensor& x, ScalarType type) const {
    const size_t channels = weight.count(), rows = x.count() / channels;
    auto output = gpu.empty({rows, channels}, type);
    warps(gpu, type == ScalarType::Float32 ? "layer_norm_f32" : "layer_norm", rows,
          {t(x), t(weight), t(bias), t(output), u(rows), u(channels), f(epsilon)});
    return output;
}

LinearSlots LinearSlots::pack(WeightPackBuilder& b, const WeightLoader& loader, const std::vector<std::string>& names,
                              const std::optional<std::string>& gamma) {
    std::vector<float> scale, bias;
    std::vector<std::string> weights;
    if (gamma) scale = loader.read(*gamma).second;
    for (const auto& name : names) {
        weights.push_back(name + ".weight");
        auto values = loader.read(name + ".bias").second;
        bias.insert(bias.end(), values.begin(), values.end());
    }
    if (gamma) {
        if (bias.size() != scale.size()) throw std::runtime_error("Vision projection scale geometry mismatch");
        for (size_t i = 0; i < bias.size(); ++i) bias[i] *= scale[i];
    }
    return {b.stacked(loader, weights, gamma ? &scale : nullptr), b.addFloats(bias, {bias.size()}, ScalarType::Float32)};
}

LinearSlots LinearSlots::packTailed(WeightPackBuilder& b, const WeightLoader& loader, const std::string& name,
                                    const std::optional<std::string>& gamma) {
    if (!gamma) return {b.withBias(loader, name + ".weight", name + ".bias"), std::nullopt};
    auto [shape, weights] = loader.read(name + ".weight");
    auto bias = loader.read(name + ".bias").second;
    auto scales = loader.read(*gamma).second;
    const size_t width = weights.size() / scales.size();
    if (bias.size() != scales.size()) throw std::runtime_error("Vision projection scale geometry mismatch");
    for (size_t i = 0; i < weights.size(); ++i) weights[i] *= scales[i / width];
    for (size_t i = 0; i < bias.size(); ++i) bias[i] *= scales[i];
    return {b.biasTail(shape, weights, bias), std::nullopt};
}

LinearProjection LinearProjection::load(const WeightLoader& loader, const std::vector<std::string>& names,
                                        const std::optional<std::string>& gamma) {
    WeightPackBuilder b;
    auto s = LinearSlots::pack(b, loader, names, gamma);
    auto pack = b.finalize(loader.gpu, false, true);
    return s.bind(pack.residentBlob);
}

LinearProjection LinearProjection::tailed(const WeightLoader& loader, const std::string& name,
                                          const std::optional<std::string>& gamma) {
    WeightPackBuilder b;
    auto s = LinearSlots::packTailed(b, loader, name, gamma);
    auto pack = b.finalize(loader.gpu, false, true);
    return s.bind(pack.residentBlob);
}

void LinearProjection::run(GpuContext& gpu, const Tensor& input, const Tensor& output, bool accumulate) const {
    matrixMultiply(gpu, input, weight, bias ? &*bias : nullptr, output, accumulate);
}

void VisionAttention::forward(GpuContext& gpu, const Tensor& x, size_t batch, size_t tokens, const Tensor* keyValue, const Tensor& ones) const {
    auto normalized = norm.apply(gpu, x, ScalarType::Bfloat16);
    const size_t width = qkv.outputs(), inner = width / 3;
    auto joined = gpu.empty({batch * tokens, width}, ScalarType::Bfloat16);
    if (!keyValue) {
        qkv.run(gpu, normalized, joined);
    } else {
        if (!qkv.bias) throw std::runtime_error("Cross-attention query/key/value bias is missing");
        auto queryWeight = qkv.weight.rows(0, inner), queryBias = qkv.bias->rows(0, inner);
        matrixMultiply(gpu, normalized, queryWeight, &queryBias, joined, false, width, 0);
        auto kvWeight = qkv.weight.rows(inner, 2 * inner), kvBias = qkv.bias->rows(inner, 2 * inner);
        matrixMultiply(gpu, *keyValue, kvWeight, &kvBias, joined, false, width, inner);
    }
    normalized = {};
    auto attended = visionAttention(gpu, joined, batch, tokens, heads, inner / heads, ones);
    joined = {};
    projection.run(gpu, attended, x, true);
}

void VisionFeedForward::forward(GpuContext& gpu, const Tensor& x) const {
    const size_t channels = norm.weight.count();
    const size_t totalRows = x.count() / channels;
    const size_t hiddenDim = first.outputs();
    const size_t rowBytes = channels * 2 + hiddenDim * 4 + (hiddenDim + 8) * 2;
    const size_t avail = gpu.availableBytes();
    const size_t cap = std::min(size_t(128) << 20, avail > (size_t(16) << 20) ? avail * 65 / 100 : avail * 75 / 100);
    const size_t step = std::clamp(rowBytes ? cap / rowBytes : totalRows, size_t(64), totalRows);
    const auto flat = x.reshape({totalRows, channels});
    for (size_t row = 0; row < totalRows; row += step) {
        const size_t cnt = std::min(step, totalRows - row);
        const auto slice = flat.rows(row, cnt);
        auto normalized = norm.apply(gpu, slice, ScalarType::Bfloat16);
        auto hidden = gpu.empty({cnt, hiddenDim}, ScalarType::Float32);
        first.run(gpu, normalized, hidden);
        normalized = {};
        auto activated = activate(gpu, hidden, Activation::Gelu, ScalarType::Bfloat16, 8);
        hidden = {};
        second.run(gpu, activated, slice, true);
    }
}

VisionBlock VisionBlock::timm(const WeightLoader& loader, const std::string& name, size_t heads, float epsilon,
                              bool keepHost, bool uploadGpu) {
    auto gamma = [&](int index) -> std::optional<std::string> {
        auto key = name + ".ls" + std::to_string(index) + ".gamma";
        return loader.has(key) ? std::optional(key) : std::nullopt;
    };
    VisionBlock block;
    block.heads = heads;
    WeightPackBuilder b;
    block.attnNorm = LayerNormSlots::pack(b, loader, name + ".norm1", epsilon);
    block.qkv = LinearSlots::pack(b, loader, {name + ".attn.qkv"});
    block.proj = LinearSlots::packTailed(b, loader, name + ".attn.proj", gamma(1));
    block.ffnNorm = LayerNormSlots::pack(b, loader, name + ".norm2", epsilon);
    block.fc1 = LinearSlots::pack(b, loader, {name + ".mlp.fc1"});
    block.fc2 = LinearSlots::packTailed(b, loader, name + ".mlp.fc2", gamma(2));
    block.pack = b.finalize(loader.gpu, keepHost, uploadGpu);
    return block;
}

VisionBlock VisionBlock::recurrent(const WeightLoader& loader, const std::string& name, size_t heads,
                                   bool keepHost, bool uploadGpu) {
    VisionBlock block;
    block.heads = heads;
    WeightPackBuilder b;
    block.attnNorm = LayerNormSlots::pack(b, loader, name + ".attention_norm", 1e-5f);
    block.qkv = LinearSlots::pack(b, loader, {name + ".attention.query", name + ".attention.key", name + ".attention.value"});
    block.proj = LinearSlots::packTailed(b, loader, name + ".attention.out");
    block.ffnNorm = LayerNormSlots::pack(b, loader, name + ".mlp_norm", 1e-5f);
    block.fc1 = LinearSlots::pack(b, loader, {name + ".mlp.dense_in"});
    block.fc2 = LinearSlots::packTailed(b, loader, name + ".mlp.dense_out");
    block.pack = b.finalize(loader.gpu, keepHost, uploadGpu);
    return block;
}

void VisionBlock::forward(GpuContext& gpu, const Tensor& x, size_t batch, size_t tokens, const Tensor& ones) const {
    if (!pack.residentBlob.storage) throw std::runtime_error("VisionBlock weights are not resident in GPU memory");
    forwardWithBlob(gpu, x, pack.residentBlob, batch, tokens, ones);
}

void VisionBlock::forwardWithBlob(GpuContext& gpu, const Tensor& x, const Tensor& blob, size_t batch, size_t tokens, const Tensor& ones) const {
    VisionAttention attn{attnNorm.bind(blob), qkv.bind(blob), proj.bind(blob), heads};
    VisionFeedForward ffn{ffnNorm.bind(blob), fc1.bind(blob), fc2.bind(blob)};
    attn.forward(gpu, x, batch, tokens, nullptr, ones);
    ffn.forward(gpu, x);
}

void runVisionBlocks(GpuContext& gpu, std::span<const VisionBlock> blocks, const Tensor& tokens,
                     size_t batch, size_t tokenCount, const Tensor& ones, bool streamBlocks,
                     const std::function<void(size_t)>& afterBlock) {
    if (blocks.empty()) return;
    if (!streamBlocks) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i].forward(gpu, tokens, batch, tokenCount, ones);
            if (afterBlock) afterBlock(i);
        }
        return;
    }

    size_t maxBytes = 0;
    for (const auto& block : blocks) maxBytes = std::max(maxBytes, block.weightBytes());
    const size_t slotCount = blocks.size() > 1 && gpu.availableBytes() > maxBytes * 3 ? 2 : 1;
    std::array<GpuTensor, 2> slots;
    std::array<GpuEvent, 2> ready, done;
    for (size_t s = 0; s < slotCount; ++s) {
        slots[s] = gpu.emptyRaw(maxBytes, /*weightPool=*/true);
        ready[s] = gpu.createEvent();
        done[s] = gpu.createEvent();
        // Ensure copyStream waits for any prior compute work that previously used this recycled VRAM.
        gpu.recordCompute(done[s]);
    }

    struct CopyDrain {
        GpuContext& g;
        bool active = true;
        ~CopyDrain() { if (active) { try { g.synchronizeCopy(); } catch (...) {} } }
    } drain{gpu};

    auto prefetch = [&](size_t index, size_t slot) {
        const auto& pack = blocks[index].pack;
        gpu.copyWaitCompute(done[slot]);
        gpu.uploadPinnedAsync(pack.hostBlob, 0, slots[slot], pack.totalBytes, /*onCopyStream=*/true);
        gpu.recordCopy(ready[slot]);
    };

    prefetch(0, 0);
    for (size_t i = 0; i < blocks.size(); ++i) {
        const size_t cur = i % slotCount;
        const size_t nxt = (i + 1) % slotCount;
        if (slotCount == 2 && i + 1 < blocks.size()) prefetch(i + 1, nxt);
        gpu.computeWaitCopy(ready[cur]);
        blocks[i].forwardWithBlob(gpu, tokens, slots[cur], batch, tokenCount, ones);
        gpu.recordCompute(done[cur]);
        if (afterBlock) afterBlock(i);
        if (slotCount == 1 && i + 1 < blocks.size()) prefetch(i + 1, 0);
    }
    gpu.copyWaitCompute(done[(blocks.size() - 1) % slotCount]);
    drain.active = false;
}

VisionAttention recurrentAttention(const WeightLoader& loader, const std::string& norm, const std::string& name, size_t heads) {
    return {LayerNormalization::load(loader, norm, 1e-5f),
            LinearProjection::load(loader, {name + ".query", name + ".key", name + ".value"}),
            LinearProjection::tailed(loader, name + ".out"), heads};
}
VisionFeedForward recurrentFeedForward(const WeightLoader& loader, const std::string& norm, const std::string& name) {
    return {LayerNormalization::load(loader, norm, 1e-5f),
            LinearProjection::load(loader, {name + ".dense_in"}),
            LinearProjection::tailed(loader, name + ".dense_out")};
}
Tensor embedTokens(GpuContext& gpu, const Tensor& patches, const Tensor& prefix, const Tensor& positions, size_t batch) {
    size_t p = prefix.shape.at(0), channels = prefix.shape.at(1), pixels = patches.count() / (batch * channels);
    auto output = gpu.empty({batch, p + pixels, channels}, ScalarType::Float32);
    ops(gpu, "embed", output.count(), {t(patches), t(prefix), t(positions), t(output), u(batch), u(p), u(pixels), u(channels)});
    return output;
}
Tensor standardizeFeatures(GpuContext& gpu, const Tensor& input, const Tensor& mean, const Tensor& deviation, size_t batch, size_t skip, size_t height, size_t width, bool halfPrecision) {
    size_t c = mean.count();
    auto output = gpu.empty({batch, c, height, width}, ScalarType::Float32);
    ops(gpu, "standardise", output.count(), {t(input), t(mean), t(deviation), t(output), u(batch), u(skip), u(height * width), u(c), u(halfPrecision)});
    return output;
}
Tensor resize(GpuContext& gpu, const Tensor& x, size_t oh, size_t ow, float sy, float sx, Resize mode, const Tensor& mean, const Tensor& deviation) {
    if (x.shape.size() != 4) throw std::runtime_error("Resize expects NCHW");
    size_t n = x.shape[0], c = x.shape[1], h = x.shape[2], w = x.shape[3];
    auto output = gpu.empty({n, c, oh, ow}, ScalarType::Float32);
    ops(gpu, "resize", output.count(),
        {t(x), t(mean), t(deviation), t(output), u(n * c), u(mean.count()), u(h), u(w), u(oh), u(ow),
         f(sy), f(sx), u(size_t(mode)), f(std::numeric_limits<float>::lowest()), f(std::numeric_limits<float>::max())});
    return output;
}
Tensor recurrentKeys(GpuContext& gpu, const Tensor& gates, const Tensor& state, const Tensor& weight) {
    size_t channels = weight.count(), rows = state.count() / channels;
    auto output = gpu.empty({rows, channels}, ScalarType::Bfloat16);
    warps(gpu, "gru_kv", rows, {t(gates), t(state), t(weight), t(output), u(rows), u(channels), f(1e-4f)});
    return output;
}
void recurrentMix(GpuContext& gpu, const Tensor& gates, const Tensor& hidden, const Tensor& previous, const Tensor& output) {
    size_t c = previous.shape.back();
    ops(gpu, "gru_mix", previous.count(), {t(gates), t(hidden), t(previous), t(output), u(previous.count() / c), u(c)});
}
} // namespace ckn::layers

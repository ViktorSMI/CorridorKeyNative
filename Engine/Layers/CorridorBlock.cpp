#include "CorridorBlock.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace ckn::layers {

CorridorBlock::CorridorBlock(const WeightLoader& loader, BlockSpec spec, bool keepHost, bool uploadGpu) : spec_(spec) {
    WeightPackBuilder b;
    attentionNorm_ = b.float32(loader, "norm1.weight");
    qkvWeight_ = b.matrix(loader, "attn.qkv.qkv.weight");
    qkvBias_ = b.float32(loader, "attn.qkv.qkv.bias");
    queryNorm_ = b.float32(loader, "attn.q_norm.weight");
    keyNorm_ = b.float32(loader, "attn.k_norm.weight");
    attentionGate_ = b.matrix(loader, "attn.attn_gate.proj.weight");
    attentionProjection_ = b.withBias(loader, "attn.proj.weight", "attn.proj.bias");
    feedForwardNorm_ = b.float32(loader, "norm2.weight");
    feedForwardGateUp_ = b.stacked(loader, {"mlp.w_gate.weight", "mlp.w_up.weight"});
    feedForwardGateUpBias_ = b.concatenated(loader, {"mlp.w_gate.bias", "mlp.w_up.bias"});
    feedForwardDown_ = b.withBias(loader, "mlp.w_down.weight", "mlp.w_down.bias");
    if (loader.has("attn.qkv_dw.dw.weight")) {
        depthwiseQueryKeyValue_ = std::make_pair(
            b.depthwiseTaps(loader, {"attn.qkv_dw.dw.weight"}),
            b.float32(loader, "attn.qkv_dw.dw.bias"));
    }
    if (loader.has("local_mix.gamma")) {
        localMixer_ = MixSlots{
            b.float32(loader, "local_mix.norm.weight"),
            b.depthwiseTaps(loader, {"local_mix.value.weight", "local_mix.gate.weight"}),
            b.concatenated(loader, {"local_mix.value.bias", "local_mix.gate.bias"}),
            b.float32(loader, "local_mix.gamma")};
    }
    if (loader.has("adaln.proj.weight")) {
        adaptiveNormalization_ = AdaptiveSlots{
            b.float32(loader, "adaln.in_proj.weight"),
            b.float32(loader, "adaln.in_proj.bias"),
            b.float32(loader, "adaln.proj.weight"),
            b.float32(loader, "adaln.proj.bias")};
    }
    pack_ = b.finalize(loader.gpu, keepHost, uploadGpu);
}

void CorridorBlock::ensureResident(GpuContext& gpu) { pack_.ensureResident(gpu); }
void CorridorBlock::evictGpu() { pack_.evictGpu(); }

CorridorBlock::BoundWeights CorridorBlock::bind(const Tensor& blob) const {
    BoundWeights w;
    w.attentionNorm = attentionNorm_.bind(blob);
    w.qkvWeight = qkvWeight_.bind(blob);
    w.qkvBias = qkvBias_.bind(blob);
    w.queryNorm = queryNorm_.bind(blob);
    w.keyNorm = keyNorm_.bind(blob);
    w.attentionGate = attentionGate_.bind(blob);
    w.attentionProjection = attentionProjection_.bind(blob);
    w.feedForwardNorm = feedForwardNorm_.bind(blob);
    w.feedForwardGateUp = feedForwardGateUp_.bind(blob);
    w.feedForwardGateUpBias = feedForwardGateUpBias_.bind(blob);
    w.feedForwardDown = feedForwardDown_.bind(blob);
    if (depthwiseQueryKeyValue_) {
        w.depthwiseQkv = std::make_pair(depthwiseQueryKeyValue_->first.bind(blob), depthwiseQueryKeyValue_->second.bind(blob));
    }
    if (localMixer_) {
        w.localMixer = Mix{localMixer_->norm.bind(blob), localMixer_->taps.bind(blob), localMixer_->bias.bind(blob), localMixer_->gamma.bind(blob)};
    }
    if (adaptiveNormalization_) {
        w.adaptiveNormalization = BoundWeights::Adaptive{
            adaptiveNormalization_->inputWeight.bind(blob), adaptiveNormalization_->inputBias.bind(blob),
            adaptiveNormalization_->weight.bind(blob), adaptiveNormalization_->bias.bind(blob)};
    }
    return w;
}

CorridorBlock::Groups CorridorBlock::groups(size_t batch, size_t frames, size_t h, size_t w) const {
    AttentionLayout layout{batch, frames, h, w, h, w, h, w};
    auto group = [&](AttentionLayout l, size_t rt, size_t rh, size_t rw, size_t sy, size_t sx) {
        return AttentionGroup{0, spec_.heads, l, rt, rh, rw, !spec_.temporal, sy, sx, h, w};
    };
    if (spec_.kind == AttentionKind::Full) {
        if (!spec_.temporal) { layout.batch *= frames; layout.frames = 1; }
        return {{group(layout, layout.frames, h, w, 0, 0)}, Shift::none(h, w), h, w};
    }
    if (spec_.kind == AttentionKind::Window) {
        size_t hp = (h + spec_.window - 1) / spec_.window * spec_.window;
        size_t wp = (w + spec_.window - 1) / spec_.window * spec_.window;
        bool shifted = spec_.shiftY || spec_.shiftX;
        layout.height = shifted ? hp : h;
        layout.width = shifted ? wp : w;
        layout.paddedHeight = hp;
        layout.paddedWidth = wp;
        layout.windowHeight = layout.windowWidth = spec_.window;
        Shift shift = shifted ? Shift{hp, wp, spec_.shiftY, spec_.shiftX} : Shift::none(h, w);
        return {{group(layout, frames, spec_.window, spec_.window, spec_.shiftY, spec_.shiftX)}, shift, layout.height, layout.width};
    }
    auto rowLayout = layout;
    rowLayout.windowWidth = 1;
    auto row = group(rowLayout, frames, h, 1, 0, 0);
    row.heads = spec_.heads / 2;
    auto columnLayout = layout;
    columnLayout.windowHeight = 1;
    auto column = group(columnLayout, frames, 1, w, 0, 0);
    column.firstHead = column.heads = spec_.heads / 2;
    return {{row, column}, Shift::none(h, w), h, w};
}

Tensor CorridorBlock::modulation(GpuContext& gpu, const BoundWeights& w, const Tensor& condition) const {
    const auto& adaptive = *w.adaptiveNormalization;
    const size_t frames = condition.count();
    auto hidden = gpu.empty({frames, adaptive.inputWeight.shape[0]}, ScalarType::Float32);
    matrixMultiply(gpu, condition.reshape({frames, 1}), adaptive.inputWeight, &adaptive.inputBias, hidden);
    hidden = activate(gpu, hidden, Activation::Silu, ScalarType::Float32);
    auto parameters = gpu.empty({frames, adaptive.weight.shape[0]}, ScalarType::Float32);
    matrixMultiply(gpu, hidden, adaptive.weight, &adaptive.bias, parameters);
    return parameters;
}

void CorridorBlock::forwardWindowTiled(GpuContext& gpu, AttentionCache& cache, const BoundWeights& w, const Tensor& frames,
                                       const Groups& layout, size_t b, size_t time, size_t h, size_t wDim, size_t channels) const {
    const auto& fullGroup = layout.groups.front();
    const auto& l = fullGroup.layout;
    const size_t W = spec_.window;
    const size_t nh = l.paddedHeight / W, nw = l.paddedWidth / W;
    const size_t lead = b * time;
    const bool shifted = layout.shift.moved(h, wDim);
    const size_t gh = layout.height, gw = layout.width;
    const size_t d = channels / spec_.heads;
    const QueryKeyNormalization qk{w.queryNorm, w.keyNorm, spec_.heads, d};

    const size_t perWinRow = lead * W * gw * (channels * 2 + 3 * channels * 2 + (channels + 8) * 2 + (shifted ? channels * 2 : 0))
        + (b * nw) * (time * W * W) * d * 8
        + (w.depthwiseQkv ? lead * (W + 6) * gw * 3 * channels * 2 : 0);
    const size_t avail = gpu.availableBytes();
    const size_t target = avail * 65 / 100;
    const size_t stripWinRows = std::clamp(perWinRow ? target / perWinRow : nh, size_t(1), nh);

    for (size_t wr = 0; wr < nh; wr += stripWinRows) {
        const size_t cntWr = std::min(stripWinRows, nh - wr);
        const size_t gy0 = wr * W;
        const size_t stripHp = cntWr * W;
        const size_t stripRealH = shifted ? stripHp : std::min(h - gy0, stripHp);

        Tensor normStrip, qkvStrip;
        if (w.depthwiseQkv) {
            const size_t haloStart = gy0 >= 3 ? gy0 - 3 : 0;
            const size_t haloEnd = std::min(gh, gy0 + stripRealH + 3);
            const size_t haloH = haloEnd - haloStart;
            auto normHalo = normalizeStrip(gpu, frames, w.attentionNorm, layout.shift, haloStart, haloH);
            auto qkvHalo = gpu.empty({lead, haloH, gw, 3 * channels}, ScalarType::Bfloat16);
            const size_t frameBytes = haloH * gw * 3 * channels * 2;
            const size_t dwAvail = gpu.availableBytes();
            const size_t fStep = std::clamp(frameBytes ? std::min(size_t(128) << 20, dwAvail * 50 / 100) / frameBytes : lead, size_t(1), lead);
            for (size_t first = 0; first < lead; first += fStep) {
                const size_t cnt = std::min(fStep, lead - first);
                auto linear = gpu.empty({cnt, haloH, gw, 3 * channels}, ScalarType::Bfloat16);
                matrixMultiply(gpu, normHalo.rows(first, cnt), w.qkvWeight, &w.qkvBias, linear);
                depthwiseQkv(gpu, linear, w.depthwiseQkv->first, w.depthwiseQkv->second, qkvHalo.rows(first, cnt));
            }
            if (haloH == stripRealH && haloStart == gy0) {
                qkvStrip = std::move(qkvHalo);
                normStrip = std::move(normHalo);
            } else {
                qkvStrip = extractRowsBf16(gpu, qkvHalo, gy0 - haloStart, stripRealH);
                qkvHalo = {};
                normStrip = extractRowsBf16(gpu, normHalo, gy0 - haloStart, stripRealH);
                normHalo = {};
            }
        } else {
            normStrip = normalizeStrip(gpu, frames, w.attentionNorm, layout.shift, gy0, stripRealH);
            qkvStrip = gpu.empty({lead, stripRealH, gw, 3 * channels}, ScalarType::Bfloat16);
            matrixMultiply(gpu, normStrip, w.qkvWeight, &w.qkvBias, qkvStrip);
        }

        auto gateStrip = gpu.empty({lead * stripRealH * gw, spec_.heads}, ScalarType::Float32);
        matrixMultiply(gpu, normStrip, w.attentionGate, nullptr, gateStrip);
        normStrip = {};

        auto attendedStrip = gpu.empty({lead, stripRealH, gw, channels + 8}, ScalarType::Bfloat16);
        auto stripGroup = fullGroup;
        stripGroup.layout.height = stripRealH;
        stripGroup.layout.paddedHeight = stripHp;
        stripGroup.realHeight = stripRealH;
        auto stripMask = cache.maskWindowRowSlice(gpu, fullGroup, wr, cntWr);
        attendWithMask(gpu, cache, qkvStrip, gateStrip, attendedStrip, qk, stripGroup, stripMask);
        qkvStrip = {};
        gateStrip = {};
        stripMask = std::nullopt;

        if (shifted) {
            auto projected = gpu.empty({lead, stripRealH, gw, channels}, ScalarType::Bfloat16);
            matrixMultiply(gpu, attendedStrip, w.attentionProjection, nullptr, projected);
            attendedStrip = {};
            unshiftAddStrip(gpu, frames, projected, layout.shift, gy0, stripRealH);
        } else if (lead == 1) {
            auto dst = frames.reshape({h, wDim, channels}).rows(gy0, stripRealH);
            matrixMultiply(gpu, attendedStrip, w.attentionProjection, nullptr, dst, true);
        } else {
            for (size_t f = 0; f < lead; ++f) {
                auto dst = frames.rows(f, 1).reshape({h, wDim, channels}).rows(gy0, stripRealH);
                matrixMultiply(gpu, attendedStrip.rows(f, 1), w.attentionProjection, nullptr, dst, true);
            }
        }
    }
}

void CorridorBlock::forwardCrossWindowTiled(GpuContext& gpu, AttentionCache& cache, const BoundWeights& w, const Tensor& frames,
                                            const Groups& layout, size_t b, size_t time, size_t h, size_t wDim, size_t channels) const {
    const size_t lead = b * time;
    const size_t d = channels / spec_.heads;
    const size_t halfChannels = (spec_.heads / 2) * d;
    const QueryKeyNormalization qk{w.queryNorm, w.keyNorm, spec_.heads, d};

    auto attended = gpu.empty({lead, h, wDim, channels + 8}, ScalarType::Bfloat16);

    // Group 0: column-wise attention (windowHeight = h, windowWidth = 1) -> tile across columns x.
    {
        const auto& g0 = layout.groups[0];
        const size_t perCol = lead * h * (channels * 4 + channels * 2 + 3 * channels * 2 + (channels + 8) * 2
            + (w.depthwiseQkv ? 3 * channels * 2 + channels * 2 : 0))
            + b * (time * h) * d * 8;
        const size_t avail = gpu.availableBytes();
        const size_t stripW = std::clamp(perCol ? (avail * 45 / 100) / perCol : wDim, size_t(1), wDim);
        for (size_t x0 = 0; x0 < wDim; x0 += stripW) {
            const size_t sw = std::min(stripW, wDim - x0);
            Tensor normSub, qkvSub;
            if (w.depthwiseQkv) {
                const size_t haloX0 = x0 >= 3 ? x0 - 3 : 0;
                const size_t haloX1 = std::min(wDim, x0 + sw + 3);
                const size_t haloW = haloX1 - haloX0;
                auto subFrames = gatherRectF32(gpu, frames, 0, haloX0, h, haloW);
                auto normHalo = normalize(gpu, subFrames, w.attentionNorm, Shift::none(h, haloW));
                subFrames = {};
                auto qkvHalo = gpu.empty({lead, h, haloW, 3 * channels}, ScalarType::Bfloat16);
                const size_t frameBytes = h * haloW * 3 * channels * 2;
                const size_t dwAvail = gpu.availableBytes();
                const size_t fStep = std::clamp(frameBytes ? std::min(size_t(64) << 20, dwAvail * 45 / 100) / frameBytes : lead, size_t(1), lead);
                for (size_t first = 0; first < lead; first += fStep) {
                    const size_t cnt = std::min(fStep, lead - first);
                    auto linear = gpu.empty({cnt, h, haloW, 3 * channels}, ScalarType::Bfloat16);
                    matrixMultiply(gpu, normHalo.rows(first, cnt), w.qkvWeight, &w.qkvBias, linear);
                    depthwiseQkv(gpu, linear, w.depthwiseQkv->first, w.depthwiseQkv->second, qkvHalo.rows(first, cnt));
                }
                if (haloW == sw && haloX0 == x0) {
                    normSub = std::move(normHalo);
                    qkvSub = std::move(qkvHalo);
                } else {
                    normSub = extractRectBf16(gpu, normHalo, 0, x0 - haloX0, h, sw);
                    normHalo = {};
                    qkvSub = extractRectBf16(gpu, qkvHalo, 0, x0 - haloX0, h, sw);
                    qkvHalo = {};
                }
            } else {
                auto subFrames = gatherRectF32(gpu, frames, 0, x0, h, sw);
                normSub = normalize(gpu, subFrames, w.attentionNorm, Shift::none(h, sw));
                subFrames = {};
                qkvSub = gpu.empty({lead, h, sw, 3 * channels}, ScalarType::Bfloat16);
                matrixMultiply(gpu, normSub, w.qkvWeight, &w.qkvBias, qkvSub);
            }
            auto gateSub = gpu.empty({lead * h * sw, spec_.heads}, ScalarType::Float32);
            matrixMultiply(gpu, normSub, w.attentionGate, nullptr, gateSub);
            normSub = {};
            auto attSub = gpu.empty({lead, h, sw, channels + 8}, ScalarType::Bfloat16);
            auto subGroup = g0;
            subGroup.layout.width = subGroup.layout.paddedWidth = subGroup.realWidth = sw;
            attend(gpu, cache, qkvSub, gateSub, attSub, qk, subGroup);
            qkvSub = {};
            gateSub = {};
            scatterRectChannelsBf16(gpu, attSub, attended, 0, x0, 0, halfChannels, true);
        }
    }

    // Group 1: row-wise attention (windowHeight = 1, windowWidth = w) -> tile across rows y.
    {
        const auto& g1 = layout.groups[1];
        const size_t perRow = lead * wDim * (channels * 2 + 3 * channels * 2 + (channels + 8) * 2
            + (w.depthwiseQkv ? 3 * channels * 2 + channels * 2 : 0))
            + b * (time * wDim) * d * 8;
        const size_t avail = gpu.availableBytes();
        const size_t stripH = std::clamp(perRow ? (avail * 45 / 100) / perRow : h, size_t(1), h);
        for (size_t y0 = 0; y0 < h; y0 += stripH) {
            const size_t sh = std::min(stripH, h - y0);
            Tensor normSub, qkvSub;
            if (w.depthwiseQkv) {
                const size_t haloY0 = y0 >= 3 ? y0 - 3 : 0;
                const size_t haloY1 = std::min(h, y0 + sh + 3);
                const size_t haloH = haloY1 - haloY0;
                auto normHalo = normalizeStrip(gpu, frames, w.attentionNorm, Shift::none(h, wDim), haloY0, haloH);
                auto qkvHalo = gpu.empty({lead, haloH, wDim, 3 * channels}, ScalarType::Bfloat16);
                const size_t frameBytes = haloH * wDim * 3 * channels * 2;
                const size_t dwAvail = gpu.availableBytes();
                const size_t fStep = std::clamp(frameBytes ? std::min(size_t(64) << 20, dwAvail * 45 / 100) / frameBytes : lead, size_t(1), lead);
                for (size_t first = 0; first < lead; first += fStep) {
                    const size_t cnt = std::min(fStep, lead - first);
                    auto linear = gpu.empty({cnt, haloH, wDim, 3 * channels}, ScalarType::Bfloat16);
                    matrixMultiply(gpu, normHalo.rows(first, cnt), w.qkvWeight, &w.qkvBias, linear);
                    depthwiseQkv(gpu, linear, w.depthwiseQkv->first, w.depthwiseQkv->second, qkvHalo.rows(first, cnt));
                }
                if (haloH == sh && haloY0 == y0) {
                    normSub = std::move(normHalo);
                    qkvSub = std::move(qkvHalo);
                } else {
                    normSub = extractRowsBf16(gpu, normHalo, y0 - haloY0, sh);
                    normHalo = {};
                    qkvSub = extractRowsBf16(gpu, qkvHalo, y0 - haloY0, sh);
                    qkvHalo = {};
                }
            } else {
                normSub = normalizeStrip(gpu, frames, w.attentionNorm, Shift::none(h, wDim), y0, sh);
                qkvSub = gpu.empty({lead, sh, wDim, 3 * channels}, ScalarType::Bfloat16);
                matrixMultiply(gpu, normSub, w.qkvWeight, &w.qkvBias, qkvSub);
            }
            auto gateSub = gpu.empty({lead * sh * wDim, spec_.heads}, ScalarType::Float32);
            matrixMultiply(gpu, normSub, w.attentionGate, nullptr, gateSub);
            normSub = {};
            auto attSub = gpu.empty({lead, sh, wDim, channels + 8}, ScalarType::Bfloat16);
            auto subGroup = g1;
            subGroup.layout.height = subGroup.layout.paddedHeight = subGroup.realHeight = sh;
            attend(gpu, cache, qkvSub, gateSub, attSub, qk, subGroup);
            qkvSub = {};
            gateSub = {};
            scatterRectChannelsBf16(gpu, attSub, attended, y0, 0, halfChannels, channels - halfChannels, false);
        }
    }

    matrixMultiply(gpu, attended, w.attentionProjection, nullptr, frames, true);
}

Tensor CorridorBlock::forward(GpuContext& gpu, AttentionCache& cache, Tensor input, const Tensor* condition) const {
    if (!pack_.residentBlob.storage) throw std::runtime_error("CorridorBlock weights are not resident in GPU memory");
    return forwardWithBlob(gpu, cache, std::move(input), pack_.residentBlob, condition);
}

Tensor CorridorBlock::forwardWithBlob(GpuContext& gpu, AttentionCache& cache, Tensor input,
                                      const Tensor& blob, const Tensor* condition) const {
    if (input.shape.size() != 5) throw std::runtime_error("Corridor block expects [batch,time,height,width,channels]");
    const auto w = bind(blob);
    const Shape inputShape = input.shape;
    const size_t b = inputShape[0], time = inputShape[1], h = inputShape[2], wDim = inputShape[3], channels = inputShape[4];
    auto frames = input.reshape({b * time, h, wDim, channels});
    input = {};
    const auto layout = groups(b, time, h, wDim);
    const bool shifted = layout.shift.moved(h, wDim);
    const size_t gh = layout.height, gw = layout.width;

    std::optional<Tensor> parameters;
    if (w.adaptiveNormalization) parameters = modulation(gpu, w, condition ? *condition : gpu.zeros({b * time}, ScalarType::Float32));

    // Check if untiled attention fits comfortably in free VRAM; otherwise automatically strip-tile.
    const size_t fullPixels = b * time * gh * gw;
    const size_t d = channels / spec_.heads;
    const size_t oneHeadAttn = layout.groups.front().layout.windows() * layout.groups.front().layout.tokens() * d * 8;
    const size_t untiledPeak = fullPixels * (channels * 2 + 3 * channels * 2 + (channels + 8) * 2)
        + std::max(oneHeadAttn, w.depthwiseQkv ? std::min(size_t(128) << 20, fullPixels * 3 * channels * 2) : size_t(0));
    const size_t avail = gpu.availableBytes();

    const bool useWindowTiled = !parameters && spec_.kind == AttentionKind::Window
        && (layout.groups.front().layout.paddedHeight / spec_.window) > 1
        && untiledPeak > avail * 70 / 100;
    const bool useCrossTiled = !parameters && spec_.kind == AttentionKind::CrossWindow
        && h > 1 && wDim > 1
        && untiledPeak > avail * 70 / 100;

    if (useWindowTiled) {
        forwardWindowTiled(gpu, cache, w, frames, layout, b, time, h, wDim, channels);
    } else if (useCrossTiled) {
        forwardCrossWindowTiled(gpu, cache, w, frames, layout, b, time, h, wDim, channels);
    } else {
        auto normalized = parameters
            ? normalizeModulated(gpu, frames, w.attentionNorm, *parameters, h * wDim, 0, channels)
            : normalize(gpu, frames, w.attentionNorm, layout.shift);
        auto qkv = gpu.empty({b * time, gh, gw, 3 * channels}, ScalarType::Bfloat16);
        if (w.depthwiseQkv) {
            const size_t frameBytes = gh * gw * 3 * channels * 2;
            const size_t dwAvail = gpu.availableBytes();
            const size_t step = std::clamp(frameBytes ? std::min(size_t(256) << 20, dwAvail * 60 / 100) / frameBytes : b * time, size_t(1), b * time);
            for (size_t first = 0; first < b * time; first += step) {
                const size_t count = std::min(step, b * time - first);
                auto linear = gpu.empty({count, gh, gw, 3 * channels}, ScalarType::Bfloat16);
                matrixMultiply(gpu, normalized.rows(first, count), w.qkvWeight, &w.qkvBias, linear);
                depthwiseQkv(gpu, linear, w.depthwiseQkv->first, w.depthwiseQkv->second, qkv.rows(first, count));
            }
        } else {
            matrixMultiply(gpu, normalized, w.qkvWeight, &w.qkvBias, qkv);
        }
        auto gate = gpu.empty({b * time * gh * gw, spec_.heads}, ScalarType::Float32);
        matrixMultiply(gpu, normalized, w.attentionGate, nullptr, gate);
        normalized = {};

        auto attended = gpu.empty({b * time, gh, gw, channels + 8}, ScalarType::Bfloat16);
        const QueryKeyNormalization qk{w.queryNorm, w.keyNorm, spec_.heads, d};
        for (const auto& group : layout.groups) attend(gpu, cache, qkv, gate, attended, qk, group);
        qkv = {};
        gate = {};

        if (parameters) {
            auto projected = gpu.empty({b * time * h * wDim, channels}, ScalarType::Float32);
            matrixMultiply(gpu, attended, w.attentionProjection, nullptr, projected);
            attended = {};
            auto attentionGate = parameters->at(2 * channels, {parameters->count() - 2 * channels});
            addGated(gpu, frames, projected, attentionGate, channels, 0, h * wDim, 6 * channels);
        } else if (shifted) {
            auto projected = gpu.empty({b * time, gh, gw, channels}, ScalarType::Bfloat16);
            matrixMultiply(gpu, attended, w.attentionProjection, nullptr, projected);
            attended = {};
            unshiftAdd(gpu, frames, projected, layout.shift);
        } else {
            matrixMultiply(gpu, attended, w.attentionProjection, nullptr, frames, true);
        }
    }

    if (w.localMixer) frames = localMix(gpu, std::move(frames), *w.localMixer);

    // Batched fast path when all tokens fit in free VRAM; adaptive chunking otherwise.
    const size_t pixels = h * wDim;
    const size_t totalTokens = b * time * pixels;
    const size_t rowBytes = w.feedForwardGateUp.shape[0] * 3 + channels * 2 + (parameters ? channels * 4 : 0);
    const size_t ffnAvail = gpu.availableBytes();
    const size_t ffnCap = ffnAvail >= (size_t(2500) << 20) ? (size_t(1024) << 20)
        : ((ffnAvail >= (size_t(2048) << 20) || (gpu.isCapturing() && ffnAvail >= (size_t(1024) << 20)))
            ? (size_t(512) << 20) : (size_t(192) << 20));
    const size_t ffnBudget = std::min(ffnCap, ffnAvail > (size_t(24) << 20) ? ffnAvail * 60 / 100 : ffnAvail * 75 / 100);
    const size_t step = std::max(size_t(128), (rowBytes ? ffnBudget / rowBytes : totalTokens) / 128 * 128);

    if (!parameters) {
        const auto flatTokens = frames.reshape({totalTokens, channels});
        for (size_t first = 0; first < totalTokens;) {
            const size_t count = totalTokens - first <= step + 128 ? totalTokens - first : step;
            feedForward(gpu, w, flatTokens.rows(first, count).reshape({1, 1, count, channels}), nullptr);
            first += count;
        }
    } else {
        for (size_t frame = 0; frame < b * time; ++frame) {
            const auto frameTokens = frames.rows(frame, 1).reshape({pixels, channels});
            const auto frameParameters = parameters->rows(frame, 1);
            for (size_t first = 0; first < pixels;) {
                const size_t count = pixels - first <= step + 128 ? pixels - first : step;
                feedForward(gpu, w, frameTokens.rows(first, count).reshape({1, 1, count, channels}), &frameParameters);
                first += count;
            }
        }
    }
    return frames.reshape(inputShape);
}

void CorridorBlock::feedForward(GpuContext& gpu, const BoundWeights& w, const Tensor& tokens, const Tensor* parameters) const {
    const size_t pixels = tokens.shape[2], channels = tokens.shape[3];
    auto normalized = parameters
        ? normalizeModulated(gpu, tokens, w.feedForwardNorm, *parameters, pixels, 3 * channels, 4 * channels)
        : normalize(gpu, tokens, w.feedForwardNorm, Shift::none(1, pixels));
    auto gateUp = gpu.empty({pixels, w.feedForwardGateUp.shape[0]}, ScalarType::Bfloat16);
    matrixMultiply(gpu, normalized, w.feedForwardGateUp, &w.feedForwardGateUpBias, gateUp);
    normalized = {};
    auto activated = swiglu(gpu, gateUp);
    gateUp = {};
    if (parameters) {
        auto projected = gpu.empty({pixels, channels}, ScalarType::Float32);
        matrixMultiply(gpu, activated, w.feedForwardDown, nullptr, projected);
        activated = {};
        auto gate = parameters->at(5 * channels, {parameters->count() - 5 * channels});
        addGated(gpu, tokens, projected, gate, channels, 0, pixels, 6 * channels);
    } else {
        matrixMultiply(gpu, activated, w.feedForwardDown, nullptr, tokens, true);
    }
}

std::vector<CorridorBlock> loadBlocks(const WeightLoader& loader, const std::string& name, const std::vector<BlockSpec>& specs,
                                      bool keepHost, bool uploadGpu) {
    std::vector<CorridorBlock> blocks;
    blocks.reserve(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        blocks.emplace_back(WeightLoader{loader.gpu, loader.weights, loader.prefix + name + "." + std::to_string(i) + "."},
                            specs[i], keepHost, uploadGpu);
    }
    return blocks;
}

Tensor runBlockStack(GpuContext& gpu, AttentionCache& cache, std::span<const CorridorBlock> blocks,
                     Tensor x, const Tensor* condition, bool streamBlocks) {
    if (blocks.empty()) return x;
    if (!streamBlocks) {
        for (const auto& block : blocks) x = block.forward(gpu, cache, std::move(x), condition);
        return x;
    }

    // Double-buffered async block weight streaming over copyStream:
    // keeps at most 2 block weight blobs in VRAM while overlapping HtoD with compute.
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
        const auto& pack = blocks[index].pack();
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
        x = blocks[i].forwardWithBlob(gpu, cache, std::move(x), slots[cur], condition);
        gpu.recordCompute(done[cur]);
        if (slotCount == 1 && i + 1 < blocks.size()) prefetch(i + 1, 0);
    }
    gpu.copyWaitCompute(done[(blocks.size() - 1) % slotCount]);
    drain.active = false;
    return x;
}

} // namespace ckn::layers

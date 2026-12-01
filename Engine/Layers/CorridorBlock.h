#pragma once
#include "Attention.h"
#include "TensorOperations.h"
#include "Engine/Model/WeightLoader.h"
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ckn::layers {
enum class AttentionKind { Full, Window, CrossWindow };
struct BlockSpec {
    AttentionKind kind = AttentionKind::Full;
    bool temporal = false;
    size_t heads = 8, window = 16, shiftY = 0, shiftX = 0;
};

class CorridorBlock {
public:
    CorridorBlock(const WeightLoader& loader, BlockSpec spec, bool keepHost = false, bool uploadGpu = true);
    Tensor forward(GpuContext& gpu, AttentionCache& cache, Tensor input, const Tensor* hintQuality = nullptr) const;
    Tensor forwardWithBlob(GpuContext& gpu, AttentionCache& cache, Tensor input, const Tensor& blob, const Tensor* hintQuality = nullptr) const;

    void ensureResident(GpuContext& gpu);
    void evictGpu();
    bool isResident() const { return pack_.isResident(); }
    bool hasHost() const { return pack_.hasHost(); }
    size_t weightBytes() const { return pack_.totalBytes; }
    const WeightPack& pack() const { return pack_; }
private:
    struct AdaptiveSlots { TensorSlot inputWeight, inputBias, weight, bias; };
    struct MixSlots { TensorSlot norm, taps, bias, gamma; };
    struct BoundWeights {
        Tensor attentionNorm, qkvWeight, qkvBias, queryNorm, keyNorm, attentionGate, attentionProjection;
        Tensor feedForwardNorm, feedForwardGateUp, feedForwardGateUpBias, feedForwardDown;
        std::optional<std::pair<Tensor, Tensor>> depthwiseQkv;
        std::optional<Mix> localMixer;
        struct Adaptive { Tensor inputWeight, inputBias, weight, bias; };
        std::optional<Adaptive> adaptiveNormalization;
    };
    struct Groups { std::vector<AttentionGroup> groups; Shift shift; size_t height, width; };

    BlockSpec spec_;
    WeightPack pack_;
    TensorSlot attentionNorm_, qkvWeight_, qkvBias_, queryNorm_, keyNorm_, attentionGate_, attentionProjection_;
    TensorSlot feedForwardNorm_, feedForwardGateUp_, feedForwardGateUpBias_, feedForwardDown_;
    std::optional<std::pair<TensorSlot, TensorSlot>> depthwiseQueryKeyValue_;
    std::optional<MixSlots> localMixer_;
    std::optional<AdaptiveSlots> adaptiveNormalization_;

    BoundWeights bind(const Tensor& blob) const;
    Groups groups(size_t batch, size_t frames, size_t height, size_t width) const;
    Tensor modulation(GpuContext& gpu, const BoundWeights& w, const Tensor& condition) const;
    void feedForward(GpuContext& gpu, const BoundWeights& w, const Tensor& tokens, const Tensor* parameters) const;
    void forwardWindowTiled(GpuContext& gpu, AttentionCache& cache, const BoundWeights& w, const Tensor& frames,
                            const Groups& layout, size_t b, size_t time, size_t h, size_t wDim, size_t channels) const;
    void forwardCrossWindowTiled(GpuContext& gpu, AttentionCache& cache, const BoundWeights& w, const Tensor& frames,
                                 const Groups& layout, size_t b, size_t time, size_t h, size_t wDim, size_t channels) const;
};

std::vector<CorridorBlock> loadBlocks(const WeightLoader& loader, const std::string& name, const std::vector<BlockSpec>& specs,
                                      bool keepHost = false, bool uploadGpu = true);

// Executes a stack of CorridorBlocks either from resident VRAM weights (zero overhead)
// or via double-buffered async weight streaming on copyStream when streamBlocks is true.
Tensor runBlockStack(GpuContext& gpu, AttentionCache& cache, std::span<const CorridorBlock> blocks,
                     Tensor input, const Tensor* condition = nullptr, bool streamBlocks = false);
} // namespace ckn::layers

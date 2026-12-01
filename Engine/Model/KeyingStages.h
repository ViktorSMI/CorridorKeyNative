#pragma once
#include "Engine/Gpu/SpillableTensor.h"
#include "Engine/Layers/CorridorBlock.h"
#include "Foundations.h"
#include <span>
#include <vector>

namespace ckn {

struct SpatialEncoding {
    SpillableTensor patch, encoded;
    size_t bytes() const { return patch.bytes() + encoded.bytes(); }
    size_t gpuBytes() const { return patch.gpuBytes() + encoded.gpuBytes(); }
    void spillToHost(GpuContext& gpu) {
        patch.spillToHost(gpu);
        encoded.spillToHost(gpu);
    }
};

struct StageOneFrame {
    const SpatialEncoding& spatial;
    const FoundationFrame& foundation;
    GpuTensor recurrent;
};

class KeyingStageOne {
public:
    explicit KeyingStageOne(const WeightLoader& loader, WeightResidency mode = WeightResidency::Resident);

    WeightResidency residency() const { return mode_; }
    bool hasHostBackup() const { return hostBacked_; }
    void setResidency(WeightResidency mode);
    void evictGpu() const;
    void evictEncoder() const;

    SpatialEncoding encode(GpuContext& gpu, layers::AttentionCache& cache, const GpuTensor& imageAndHint, const GpuTensor& hintQuality) const;
    GpuTensor forward(GpuContext& gpu, layers::AttentionCache& cache, std::span<const StageOneFrame> inputs) const;
private:
    struct PairSlots { TensorSlot weight, bias; };
    struct UpsampleSlots {
        mutable WeightPack pack;
        PairSlots projection, smoothing;
        GpuTensor forward(GpuContext& gpu, const GpuTensor& input, bool evictAfter) const;
    };
    struct FuseSlots {
        mutable WeightPack pack;
        PairSlots shortcut, gateUp;
        TensorSlot norm, down;
        GpuTensor forward(GpuContext& gpu, const GpuTensor& input, bool evictAfter) const;
    };

    WeightResidency mode_ = WeightResidency::Resident;
    bool hostBacked_ = false;
    mutable WeightPack stemPack_, downPack_, middleDownPack_, scalesPack_;
    PairSlots stem_, down_, middleDown_;
    FuseSlots fuse_;
    UpsampleSlots middleUp_, up_;
    TensorSlot middleScale_, skipScale_, lateScale_;
    mutable std::vector<layers::CorridorBlock> encoder_, body_, middle_, decoder_;
};

class KeyingStageTwo {
public:
    explicit KeyingStageTwo(const WeightLoader& loader, WeightResidency mode = WeightResidency::Resident);

    WeightResidency residency() const { return mode_; }
    bool hasHostBackup() const { return hostBacked_; }
    void setResidency(WeightResidency mode);
    void evictGpu() const;

    GpuTensor forward(GpuContext& gpu, layers::AttentionCache& cache, GpuTensor rgb, GpuTensor baton) const;
private:
    struct PairSlots { TensorSlot weight, bias; };
    WeightResidency mode_ = WeightResidency::Resident;
    bool hostBacked_ = false;
    mutable WeightPack ioPack_;
    PairSlots patchOne_, patchTwo_, gate_, depatch_;
    size_t batonChannels_ = 0, channels_ = 0;
    mutable std::vector<layers::CorridorBlock> pre_, final_;
};

} // namespace ckn

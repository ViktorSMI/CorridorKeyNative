#pragma once
#include "Engine/Gpu/SpillableTensor.h"
#include "Engine/Layers/VisionTransformer.h"
#include <memory>

namespace ckn {

enum class WeightResidency {
    Resident,     // Tier 0: all weights resident in VRAM (zero overhead)
    PhaseSwap,    // Tier 1: pinned host bank; only active phase/sub-model in VRAM
    BlockStream   // Tier 2: double-buffered async block streaming over copyStream (<200 MiB weights in VRAM)
};

struct FoundationFrame {
    SpillableTensor cradio, moge, rvmEncoder;
    size_t bytes() const { return cradio.bytes() + moge.bytes() + rvmEncoder.bytes(); }
    size_t gpuBytes() const { return cradio.gpuBytes() + moge.gpuBytes() + rvmEncoder.gpuBytes(); }
    void spillToHost(GpuContext& gpu) {
        cradio.spillToHost(gpu);
        moge.spillToHost(gpu);
        rvmEncoder.spillToHost(gpu);
    }
};

class FoundationNetworks {
public:
    explicit FoundationNetworks(const WeightLoader& loader, WeightResidency mode = WeightResidency::Resident);
    ~FoundationNetworks();

    WeightResidency residency() const;
    bool hasHostBackup() const;
    void setResidency(WeightResidency mode);
    void evictGpu();
    void ensureResident(GpuContext& gpu);

    FoundationFrame encode(GpuContext& gpu, const GpuTensor& display) const;
    std::vector<FoundationFrame> encodeBatch(GpuContext& gpu, size_t count,
                                             const std::function<GpuTensor(size_t)>& prepareDisplay,
                                             bool spillResults = false) const;
    GpuTensor recur(GpuContext& gpu, const FoundationFrame& frame, GpuTensor& state) const;
    void evictRecurrentCore();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ckn

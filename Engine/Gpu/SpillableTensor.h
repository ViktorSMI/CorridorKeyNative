#pragma once
#include "GpuContext.h"
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ckn {

// Tensor that lives in VRAM on the fast path (zero overhead) and can spill
// transparently to host RAM under VRAM pressure, materializing on demand.
struct SpillableTensor {
    GpuTensor gpu;
    Shape shape;
    ScalarType type = ScalarType::Float32;
    std::shared_ptr<std::vector<std::byte>> host;

    SpillableTensor() = default;
    explicit SpillableTensor(GpuTensor tensor)
        : gpu(std::move(tensor)), shape(gpu.shape), type(gpu.type) {}

    size_t bytes() const { return shape.empty() ? 0 : elementCount(shape) * scalarBytes(type); }
    size_t gpuBytes() const { return gpu.storage ? gpu.bytes() : 0; }
    size_t hostBytes() const { return host ? host->size() : 0; }
    bool onGpu() const { return gpu.storage != nullptr; }
    bool onHost() const { return host != nullptr; }
    bool valid() const { return onGpu() || onHost(); }

    // Returns resident VRAM tensor without copy if already on GPU; otherwise uploads from host RAM.
    GpuTensor materialize(GpuContext& ctx) const {
        if (gpu.storage) return gpu;
        if (!host) throw std::runtime_error("Cannot materialize empty SpillableTensor");
        return ctx.uploadBytes(*host, shape, type);
    }

    // Moves tensor from VRAM to host RAM to reclaim GPU budget immediately.
    void spillToHost(GpuContext& ctx) {
        if (!gpu.storage) return;
        if (!host) {
            auto buffer = std::make_shared<std::vector<std::byte>>(gpu.bytes());
            ctx.downloadBytes(gpu, *buffer);
            host = std::move(buffer);
        }
        gpu = {};
    }

    void evictGpuIfBacked() {
        if (host) gpu = {};
    }
};

} // namespace ckn

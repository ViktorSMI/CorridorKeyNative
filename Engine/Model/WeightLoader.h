#pragma once
#include "Engine/Gpu/GpuContext.h"
#include "Engine/Weights/Weights.h"
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ckn {

struct TensorSlot {
    size_t byteOffset = 0;
    Shape shape;
    ScalarType type = ScalarType::Float32;
    size_t bytes() const { return shape.empty() ? 0 : elementCount(shape) * scalarBytes(type); }
    GpuTensor bind(const GpuTensor& blob) const { return blob.atByte(byteOffset, shape, type); }
};

struct WeightPack {
    size_t totalBytes = 0;
    PinnedBuffer hostBlob;
    GpuTensor residentBlob;

    bool isResident() const { return residentBlob.storage != nullptr; }
    bool hasHost() const { return static_cast<bool>(hostBlob); }
    void ensureResident(GpuContext& gpu) {
        if (residentBlob.storage || !totalBytes) return;
        if (!hostBlob) throw std::runtime_error("Weight pack has no host backing buffer");
        residentBlob = gpu.emptyRaw(totalBytes, /*weightPool=*/true);
        gpu.uploadPinnedAsync(hostBlob, 0, residentBlob, totalBytes, false);
    }
    void evictGpu() { residentBlob = {}; }
};

class WeightLoader {
public:
    GpuContext& gpu;
    const Weights& weights;
    std::string prefix;
    bool has(const std::string& name) const;
    std::pair<Shape, std::vector<float>> read(const std::string& name) const;
    GpuTensor float32(const std::string& name) const;
    GpuTensor matrix(const std::string& name) const;
    GpuTensor stacked(const std::vector<std::string>& names, const std::vector<float>* gamma = nullptr) const;
    GpuTensor concatenated(const std::vector<std::string>& names) const;
    GpuTensor withBias(const std::string& matrix, const std::string& bias) const;
    GpuTensor biasTail(const Shape& shape, const std::vector<float>& values, const std::vector<float>& bias) const;
    GpuTensor convolutionNHWC(const std::string& name) const;
    GpuTensor transposedConvolution(const std::string& name) const;
    GpuTensor depthwiseTaps(const std::vector<std::string>& names) const;
};

// Packs multiple model weights into one 256-byte-aligned contiguous blob on CPU
// (parallel F32->BF16 conversion directly from mmap) for 1-shot upload or streaming.
class WeightPackBuilder {
public:
    TensorSlot addFloats(std::span<const float> values, Shape shape, ScalarType type);
    TensorSlot addZeros(Shape shape, ScalarType type);
    TensorSlot float32(const WeightLoader& loader, const std::string& name);
    TensorSlot matrix(const WeightLoader& loader, const std::string& name);
    TensorSlot stacked(const WeightLoader& loader, const std::vector<std::string>& names, const std::vector<float>* gamma = nullptr);
    TensorSlot concatenated(const WeightLoader& loader, const std::vector<std::string>& names);
    TensorSlot withBias(const WeightLoader& loader, const std::string& matrix, const std::string& bias);
    TensorSlot biasTail(const Shape& shape, std::span<const float> values, std::span<const float> bias);
    TensorSlot convolutionNHWC(const WeightLoader& loader, const std::string& name);
    TensorSlot transposedConvolution(const WeightLoader& loader, const std::string& name);
    TensorSlot depthwiseTaps(const WeightLoader& loader, const std::vector<std::string>& names);
    WeightPack finalize(GpuContext& gpu, bool keepHost, bool uploadGpu);
private:
    std::vector<std::byte> buffer_;
    size_t reserveAligned(size_t bytes);
};

} // namespace ckn

#pragma once
#include "Attention.h"
#include "TensorOperations.h"
#include "Engine/Model/WeightLoader.h"
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ckn::layers {
struct LayerNormalization {
    Tensor weight, bias;
    float epsilon = 1e-6f;
    static LayerNormalization load(const WeightLoader& loader, const std::string& name, float epsilon);
    Tensor apply(GpuContext& gpu, const Tensor& input, ScalarType type) const;
};
struct LayerNormSlots {
    TensorSlot weight, bias;
    float epsilon = 1e-6f;
    static LayerNormSlots pack(WeightPackBuilder& b, const WeightLoader& loader, const std::string& name, float epsilon);
    LayerNormalization bind(const Tensor& blob) const { return {weight.bind(blob), bias.bind(blob), epsilon}; }
};

struct LinearProjection {
    Tensor weight;
    std::optional<Tensor> bias;
    static LinearProjection load(const WeightLoader& loader, const std::vector<std::string>& names, const std::optional<std::string>& gamma = {});
    static LinearProjection tailed(const WeightLoader& loader, const std::string& name, const std::optional<std::string>& gamma = {});
    void run(GpuContext& gpu, const Tensor& input, const Tensor& output, bool accumulate = false) const;
    size_t outputs() const { return weight.shape.at(0); }
};
struct LinearSlots {
    TensorSlot weight;
    std::optional<TensorSlot> bias;
    static LinearSlots pack(WeightPackBuilder& b, const WeightLoader& loader, const std::vector<std::string>& names, const std::optional<std::string>& gamma = {});
    static LinearSlots packTailed(WeightPackBuilder& b, const WeightLoader& loader, const std::string& name, const std::optional<std::string>& gamma = {});
    LinearProjection bind(const Tensor& blob) const {
        return {weight.bind(blob), bias ? std::optional(bias->bind(blob)) : std::nullopt};
    }
};

struct VisionAttention {
    LayerNormalization norm;
    LinearProjection qkv, projection;
    size_t heads;
    void forward(GpuContext& gpu, const Tensor& input, size_t batch, size_t tokens, const Tensor* keyValue, const Tensor& ones) const;
};
struct VisionFeedForward {
    LayerNormalization norm;
    LinearProjection first, second;
    void forward(GpuContext& gpu, const Tensor& input) const;
};

struct VisionBlock {
    WeightPack pack;
    LayerNormSlots attnNorm, ffnNorm;
    LinearSlots qkv, proj, fc1, fc2;
    size_t heads = 0;

    static VisionBlock timm(const WeightLoader& loader, const std::string& name, size_t heads, float epsilon,
                            bool keepHost = false, bool uploadGpu = true);
    static VisionBlock recurrent(const WeightLoader& loader, const std::string& name, size_t heads,
                                 bool keepHost = false, bool uploadGpu = true);

    void ensureResident(GpuContext& gpu) { pack.ensureResident(gpu); }
    void evictGpu() { pack.evictGpu(); }
    size_t weightBytes() const { return pack.totalBytes; }

    void forward(GpuContext& gpu, const Tensor& input, size_t batch, size_t tokens, const Tensor& ones) const;
    void forwardWithBlob(GpuContext& gpu, const Tensor& input, const Tensor& blob, size_t batch, size_t tokens, const Tensor& ones) const;
};

// Runs VisionBlock stack from resident VRAM or double-buffered async streaming on copyStream.
// Optional afterBlock(index, tokens) callback supports intermediate tapouts (e.g. MoGe layer 5 & 11).
void runVisionBlocks(GpuContext& gpu, std::span<const VisionBlock> blocks, const Tensor& tokens,
                     size_t batch, size_t tokenCount, const Tensor& ones, bool streamBlocks = false,
                     const std::function<void(size_t)>& afterBlock = {});

VisionAttention recurrentAttention(const WeightLoader& loader, const std::string& norm, const std::string& name, size_t heads);
VisionFeedForward recurrentFeedForward(const WeightLoader& loader, const std::string& norm, const std::string& name);
Tensor embedTokens(GpuContext& gpu, const Tensor& patches, const Tensor& prefix, const Tensor& positions, size_t batch);
Tensor standardizeFeatures(GpuContext& gpu, const Tensor& input, const Tensor& mean, const Tensor& deviation, size_t batch, size_t skip, size_t height, size_t width, bool halfPrecision);
enum class Resize { Area, Bilinear, Bicubic, Lanczos };
Tensor resize(GpuContext& gpu, const Tensor& input, size_t height, size_t width, float scaleY, float scaleX, Resize mode, const Tensor& mean, const Tensor& deviation);
Tensor recurrentKeys(GpuContext& gpu, const Tensor& gates, const Tensor& state, const Tensor& weight);
void recurrentMix(GpuContext& gpu, const Tensor& gates, const Tensor& hidden, const Tensor& previous, const Tensor& output);
} // namespace ckn::layers

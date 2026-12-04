#pragma once
#include "Engine/Gpu/GpuContext.h"
#include "Engine/Image/Image.h"
#include <array>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ckn {
enum class Output { Cutout, Matte, Foreground, Original, SourceMatte };
enum class PerformanceMode { Auto, MaxSpeed, LowMemory };
enum class DespillMethod { Average, DoubleLimit, Neutral };
enum class ScreenColorMode { Auto, Green, Blue, Custom };

struct Settings {
    bool inputLinear = false;
    float hintStrength = 0.75f;
    float despill = 0.f;
    Output output = Output::Cutout;
    PerformanceMode performance = PerformanceMode::Auto;
    bool outputLinear = false;
    bool alphaWhitePoint = false;
    bool preserveOriginal = false;
    DespillMethod despillMethod = DespillMethod::Average;
    ScreenColorMode screenColorMode = ScreenColorMode::Auto;
    std::array<float, 3> screenColor{0.f, 1.f, 0.f}; // Display-referred picked RGB
    InternalResolution internalResolution = InternalResolution::Full;
    float internalHintStrength = 0.95f;
    int gpuMemoryPercent = 0; // 0 = Auto, 50..90 = percentage of total VRAM
};

struct Statistics {
    double loadSeconds = 0, inferenceSeconds = 0;
    std::string backend;
    std::string residencyMode;
    bool cacheHit = false;
    bool graphUsed = false;
    size_t gpuPeakBytes = 0, gpuPeakLiveBytes = 0, gpuBudgetBytes = 0;
    size_t reusedFrames = 0, windowFrames = 0;
    int inferenceWidth = 0, inferenceHeight = 0;
};

// Four half values per pixel: the model's alpha and three HDR-encoded channels.
// Keeping them in model space preserves highlights and lets the look update live.
struct Prediction {
    int width = 0, height = 0;
    std::vector<uint16_t> rgba;
    size_t bytes() const { return rgba.size() * sizeof(uint16_t); }
};

// Detects the display-referred mean backing color where raw alpha < 0.05 (falls back to green if < 1% background).
std::array<float, 3> detectScreenColor(const Prediction& prediction, const Frame& source, bool inputLinear);

// Applies exact CorridorKey 2.0 matte post & composition:
// Screen Auto/Picked resolution -> BF16 alpha white-point remap -> opaque source passthrough (>0.95)
// -> Rodrigues hue-rotated Average/DoubleLimit/Neutral despill -> output mode composition.
Frame applyLook(const Prediction& prediction, const Frame& source, const Settings& settings,
                const std::array<float, 3>* precomputedAutoScreen = nullptr);

// Extracts the predicted FP16 alpha channel to float32 [0..1] for temporal hint carry; optionally returns max alpha.
std::vector<float> extractAlphaHint(const Prediction& prediction, float* maxAlphaOut = nullptr);

// GPU Zero-Copy helpers for OpenFX CUDA Render hosts (bit-exact with CPU fastHash64 / applyLook).
uint64_t gpuFastHash64(GpuContext& gpu, uint64_t devPtr, size_t totalBytes, uint64_t seed = 0);
void gpuUnpackOfxSource(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int rowBytes, int width, int height,
                        int channels, bool premult, const GpuTensor& dstRgba);
void gpuUnpackOfxHint(GpuContext& gpu, uint64_t hintDev, size_t hintByteSize, int rowBytes,
                      const int hintBounds[4], int channels, const int srcBounds[4],
                      const GpuTensor& dstHint);
void gpuApplyLookToOfx(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int srcRowBytes, int srcChannels, bool srcPremult,
                       const int srcBounds[4], const GpuTensor& predHalf4,
                       uint64_t dstDev, size_t dstByteSize, int dstRowBytes, const int dstBounds[4], const int window[4],
                       const Settings& settings, const std::array<float, 3>* autoScreen = nullptr);
void gpuPassthroughToOfx(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int srcRowBytes, int srcChannels, bool srcPremult,
                         const int srcBounds[4], uint64_t dstDev, size_t dstByteSize, int dstRowBytes,
                         const int dstBounds[4], const int window[4], bool outPremult);
void gpuWriteFrameToOfx(GpuContext& gpu, const Frame& frame, const int srcBounds[4],
                        uint64_t dstDev, size_t dstByteSize, int dstRowBytes, const int dstBounds[4], const int window[4]);

class Keyer {
public:
    explicit Keyer(std::filesystem::path models, size_t gpuMemoryLimit = 0);
    ~Keyer();
    Frame process(const std::vector<Frame>& frames, size_t center, const std::vector<std::vector<float>>& hints,
                  const Settings& settings, const std::function<bool()>& abort = {},
                  std::span<const float> hintStrengths = {});
    std::vector<Prediction> predictWindow(std::span<const Frame> frames, size_t first, size_t count,
        std::span<const std::vector<float>> hints, const Settings& settings,
        const std::function<bool()>& abort = {}, std::span<const float> hintStrengths = {});
    void checkWeights() const;
    void park();
    bool isParked() const;
    void setIdleParkSeconds(int seconds);
    size_t gpuAllocatedBytes() const;
    Statistics statistics() const;
    std::optional<std::array<float, 3>> lastAutoScreenColor() const;
    std::shared_ptr<GpuContext> gpuContext() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
std::shared_ptr<Keyer> sharedKeyer(const std::filesystem::path& models);
} // namespace ckn

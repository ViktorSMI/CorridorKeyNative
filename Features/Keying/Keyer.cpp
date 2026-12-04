#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include "Keyer.h"
#include "Engine/Common/FastHash.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Gpu/GpuContext.h"
#include "Engine/Image/GpuImage.h"
#include "Engine/Model/Foundations.h"
#include "Engine/Model/KeyingStages.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <list>
#include <map>
#include <mutex>
#include <stdexcept>

namespace ckn {
namespace {
using Clock = std::chrono::steady_clock;

constexpr float kAlphaWhitePointGain = static_cast<float>(256.0 / 255.0);
constexpr float kOpaquePassthroughThreshold = 0.95f;
constexpr std::array<float, 3> kGreenScreen{0.f, 1.f, 0.f};
constexpr std::array<float, 3> kBlueScreen{0.f, 0.f, 1.f};

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void checkCancellation(const std::function<bool()>& abort) {
    if (abort && abort()) throw std::runtime_error("Processing cancelled");
}

struct AbortScope {
    GpuContext& gpu;
    AbortScope(GpuContext& gpu, const std::function<bool()>& probe) : gpu(gpu) { gpu.setAbortProbe(probe); }
    ~AbortScope() { gpu.setAbortProbe({}); }
};

struct ModelFiles {
    std::filesystem::path keyer, foundations;
};

ModelFiles modelFiles(const std::filesystem::path& directory) {
    auto keyer = directory / "corridorkey_v2.safetensors";
    if (!std::filesystem::is_regular_file(keyer)) keyer = directory / "corridorkey_v2.bf16.safetensors";
    if (!std::filesystem::is_regular_file(keyer))
        throw std::runtime_error("CorridorKey weights missing. Set Models Folder to the folder with corridorkey_v2.safetensors.");
    auto foundations = directory / "foundations.safetensors";
    if (!std::filesystem::is_regular_file(foundations))
        throw std::runtime_error("Foundation weights missing. Add foundations.safetensors to Models Folder.");
    return {keyer, foundations};
}

const char* residencyName(WeightResidency mode) {
    switch (mode) {
        case WeightResidency::Resident: return "resident";
        case WeightResidency::PhaseSwap: return "phase-swap";
        case WeightResidency::BlockStream: return "block-stream";
    }
    return "unknown";
}

inline float unit(float value) noexcept { return std::isfinite(value) ? std::clamp(value, 0.f, 1.f) : 0.f; }

inline float sdrViewChannel(float linear) noexcept {
    const float x = std::max(std::isfinite(linear) ? linear : 0.f, 0.f);
    const float enc = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
    return std::min(1.f, enc);
}

inline float frameHintQuality(size_t index, bool hasHint, const Settings& settings, std::span<const float> hintStrengths) noexcept {
    if (!hasHint) return 0.f;
    if (index < hintStrengths.size()) return unit(hintStrengths[index]);
    return unit(settings.hintStrength);
}

struct Fingerprint {
    Hash128 image{};
    Hash128 hint{};
    uint64_t meta = 0;
    bool operator==(const Fingerprint&) const = default;
};

std::vector<Fingerprint> fingerprint(std::span<const Frame> frames,
                                     std::span<const std::vector<float>> hints,
                                     const Settings& settings,
                                     std::span<const float> hintStrengths) {
    std::vector<Fingerprint> result(frames.size());
    const uint64_t resBits = uint64_t(uint32_t(settings.internalResolution)) << 56;
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto& frame = frames[i];
        const bool hasHint = i < hints.size() && !hints[i].empty();
        const float q = frameHintQuality(i, hasHint, settings, hintStrengths);
        const uint64_t geom = (uint64_t(uint32_t(frame.width)) << 32) | uint32_t(frame.height);
        const uint64_t flags = (uint64_t(settings.inputLinear ? 1 : 0) << 63)
            | resBits
            | (hasHint ? (uint64_t(1) << 62) | uint64_t(std::bit_cast<uint32_t>(q)) : 0ull);
        result[i].meta = detail::wymix(geom, flags ^ 0xa0761d6478bd642full);
        result[i].image = fastHash128(std::as_bytes(std::span<const float>(frame.rgba)), result[i].meta);
        if (hasHint) {
            result[i].hint = fastHash128(std::as_bytes(std::span<const float>(hints[i])), result[i].meta ^ 0x589965cc75374cc3ull);
        }
    }
    return result;
}

void validateWindow(std::span<const Frame> frames, size_t first, size_t count,
                    std::span<const std::vector<float>> hints) {
    if (frames.empty() || frames.size() > 17 || first >= frames.size() || !count || count > frames.size() - first)
        throw std::invalid_argument("Invalid temporal window");
    const auto& source = frames.front();
    for (const auto& frame : frames) {
        frame.validate();
        if (frame.width != source.width || frame.height != source.height)
            throw std::invalid_argument("Frame dimensions changed inside the temporal window");
    }
    if (!hints.empty() && hints.size() != frames.size()) throw std::invalid_argument("Hint window dimensions differ");
    const auto pixels = size_t(source.width) * source.height;
    for (const auto& hint : hints) {
        if (!hint.empty() && hint.size() != pixels) throw std::invalid_argument("Hint and source dimensions differ");
    }
}

const std::array<float, 65536>& halfTable() {
    static const auto table = [] {
        std::array<float, 65536> t{};
        for (size_t i = 0; i < t.size(); ++i) t[i] = fromHalf(uint16_t(i));
        return t;
    }();
    return table;
}

const std::array<float, 65536>& colors(bool linear) {
    static const auto hdr = [] {
        const auto& h = halfTable();
        std::array<float, 65536> table{};
        for (size_t i = 0; i < table.size(); ++i) table[i] = decodeHdr(h[i]);
        return table;
    }();
    static const auto display = [] {
        std::array<float, 65536> table{};
        for (size_t i = 0; i < table.size(); ++i) table[i] = std::clamp(toDisplay(std::max(hdr[i], 0.f)), 0.f, 1.f);
        return table;
    }();
    return linear ? hdr : display;
}

// Mirrors CorridorKey 2.0 ck::DespillFrame / ck_runtime/despill.py (Rodrigues hue rotation about grey axis).
struct DespillFrame {
    int screen = 1; // 0=R, 1=G, 2=B
    bool rotated = false;
    bool noHue = false;
    float a = 1.f, b = 0.f, c = 0.f;
};

constexpr std::array<std::array<int, 3>, 3> kChannelRoles{{
    {0, 1, 2},
    {1, 0, 2},
    {2, 0, 1}
}};

DespillFrame computeDespillFrame(std::array<double, 3> colour) noexcept {
    const double sr = std::isfinite(colour[0]) ? colour[0] : 0.0;
    const double sg = std::isfinite(colour[1]) ? colour[1] : 1.0;
    const double sb = std::isfinite(colour[2]) ? colour[2] : 0.0;
    const double m = (sr + sg + sb) / 3.0;
    const std::array<double, 3> chroma{sr - m, sg - m, sb - m};
    if (chroma[0] == chroma[1] && chroma[1] == chroma[2]) {
        DespillFrame f;
        f.noHue = true;
        return f;
    }
    int screen = 0;
    if (chroma[1] > chroma[screen]) screen = 1;
    if (chroma[2] > chroma[screen]) screen = 2;
    const auto roles = kChannelRoles[size_t(screen)];
    if (chroma[size_t(roles[1])] == chroma[size_t(roles[2])]) {
        DespillFrame f;
        f.screen = screen;
        return f;
    }
    const double ur = chroma[0], ug = chroma[1], ub = chroma[2];
    double v[3]{-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0};
    v[screen] = 2.0 / 3.0;
    const double vr = v[0], vg = v[1], vb = v[2];
    const double dot = ur * vr + ug * vg + ub * vb;
    const double crossR = ug * vb - ub * vg;
    const double crossG = ub * vr - ur * vb;
    const double crossB = ur * vg - ug * vr;
    const double sqrt3 = std::sqrt(3.0);
    const double nDotCross = (crossR + crossG + crossB) / sqrt3;
    const double den = std::sqrt(ur * ur + ug * ug + ub * ub) * std::sqrt(vr * vr + vg * vg + vb * vb);
    if (den <= 0.0) {
        DespillFrame f;
        f.screen = screen;
        return f;
    }
    const double cosT = dot / den;
    const double sinT = nDotCross / den;
    const double k = (1.0 - cosT) / 3.0;
    const double s3 = sinT / sqrt3;
    return {screen, true, false, float(cosT + k), float(k - s3), float(k + s3)};
}

inline void rotateHue(float& r, float& g, float& bl, const DespillFrame& frame, bool inverse) noexcept {
    const float a = frame.a;
    const float b = inverse ? frame.c : frame.b;
    const float c = inverse ? frame.b : frame.c;
    const float nr = a * r + b * g + c * bl;
    const float ng = c * r + a * g + b * bl;
    const float nb = b * r + c * g + a * bl;
    r = nr; g = ng; bl = nb;
}

inline float neutralFill(float channel, float fill, float grey, float screenBefore) noexcept {
    const float filled = (channel < 0.f || grey < 0.f)
        ? (channel + fill)
        : (channel + fill * (grey / std::max(channel, 1e-6f)));
    return channel < screenBefore ? std::min(filled, screenBefore) : filled;
}

inline bool despillChannels(float& r, float& g, float& bl, float strength, DespillMethod method, int screen) noexcept {
    float ch[3]{r, g, bl};
    const auto roles = kChannelRoles[size_t(screen)];
    const int s = roles[0], o1 = roles[1], o2 = roles[2];
    const float spillCh = ch[s], a = ch[o1], b = ch[o2];
    const float limit = method == DespillMethod::DoubleLimit ? std::max(a, b) : (a + b) * 0.5f;
    const float spill = spillCh - limit;
    if (spill <= 0.f) return false;
    const float eff = spill * strength;
    const float newSpillCh = spillCh - eff;
    ch[s] = newSpillCh;
    if (method == DespillMethod::Neutral) {
        const float grey = (a + newSpillCh + b) / 3.f;
        const float fill = eff * 0.5f;
        ch[o1] = neutralFill(a, fill, grey, spillCh);
        ch[o2] = neutralFill(b, fill, grey, spillCh);
    } else {
        ch[o1] = a + eff * 0.5f;
        ch[o2] = b + eff * 0.5f;
    }
    r = ch[0]; g = ch[1]; bl = ch[2];
    return true;
}

inline void despillPixel(float& r, float& g, float& bl, float strength, DespillMethod method, const DespillFrame& frame) noexcept {
    if (strength <= 0.f || frame.noHue) return;
    if (!frame.rotated) {
        despillChannels(r, g, bl, strength, method, frame.screen);
        return;
    }
    float tr = r, tg = g, tb = bl;
    rotateHue(tr, tg, tb, frame, false);
    if (despillChannels(tr, tg, tb, strength, method, frame.screen)) {
        rotateHue(tr, tg, tb, frame, true);
        r = tr; g = tg; bl = tb;
    }
}

struct EncodedFrame {
    FoundationFrame foundation;
    SpatialEncoding spatial;
    GpuTensor cachedRgb;
    size_t bytes() const { return foundation.bytes() + spatial.bytes() + (cachedRgb.storage ? cachedRgb.bytes() : 0); }
    size_t gpuBytes() const { return foundation.gpuBytes() + spatial.gpuBytes() + (cachedRgb.storage ? cachedRgb.bytes() : 0); }
    void dropCachedRgb() { cachedRgb = {}; }
    void spillToHost(GpuContext& gpu) {
        cachedRgb = {};
        foundation.spillToHost(gpu);
        spatial.spillToHost(gpu);
    }
};

WeightResidency chooseInitialResidency(size_t budgetBytes, PerformanceMode perf) {
    if (perf == PerformanceMode::LowMemory) return WeightResidency::BlockStream;
    if (perf == PerformanceMode::MaxSpeed) {
        if (budgetBytes >= (size_t(3600) << 20)) return WeightResidency::Resident;
        if (budgetBytes >= (size_t(2600) << 20)) return WeightResidency::PhaseSwap;
        return WeightResidency::BlockStream;
    }
    if (budgetBytes >= (size_t(5200) << 20)) return WeightResidency::Resident;
    if (budgetBytes >= (size_t(2600) << 20)) return WeightResidency::PhaseSwap;
    return WeightResidency::BlockStream;
}

struct GraphCache {
    int width = 0, height = 0;
    size_t paddedH = 0, paddedW = 0;
    GpuTensor arena;

    bool encWarmed = false;
    bool encFailed = false;
    GpuGraph encGraph;
    GpuTensor encImage, encDisplay, encQuality;
    GpuTensor encCradio, encMoge, encRvm, encPatch, encSpatial;
    PinnedBuffer qualityPinned;

    bool recWarmed = false;
    bool recFailed = false;
    GpuGraph recGraph;
    GpuTensor recEnc, recStateIn, recStateOut, recFeatOut;

    size_t s1Window = 0;
    bool s1Warmed = false;
    bool s1Failed = false;
    GpuGraph s1Graph;
    std::vector<GpuTensor> s1Cradio, s1Moge, s1Rec, s1Patch, s1Enc;
    GpuTensor s1BatonOut;

    bool s2Warmed = false;
    bool s2Failed = false;
    GpuGraph s2Graph;
    GpuTensor s2Rgb, s2Baton, s2Packed;

    std::array<PinnedBuffer, 2> packHost;
    std::array<GpuEvent, 2> packDone;
    size_t packHostBytes = 0;

    void clearStage1() {
        s1Window = 0;
        s1Warmed = s1Failed = false;
        s1Graph = {};
        s1Cradio.clear(); s1Moge.clear(); s1Rec.clear(); s1Patch.clear(); s1Enc.clear();
        s1BatonOut = {};
    }

    void clear() {
        width = height = 0;
        paddedH = paddedW = 0;
        encGraph = {};
        recGraph = {};
        s2Graph = {};
        encWarmed = recWarmed = s2Warmed = false;
        encFailed = recFailed = s2Failed = false;
        encImage = {}; encDisplay = {}; encQuality = {};
        encCradio = {}; encMoge = {}; encRvm = {}; encPatch = {}; encSpatial = {};
        recEnc = {}; recStateIn = {}; recStateOut = {}; recFeatOut = {};
        clearStage1();
        s2Rgb = {}; s2Baton = {}; s2Packed = {};
        arena = {};
    }

    void ensureGeometry(int w, int h, size_t ph, size_t pw) {
        if (width == w && height == h && paddedH == ph && paddedW == pw) return;
        clear();
        width = w; height = h; paddedH = ph; paddedW = pw;
    }

    void ensurePackHost(GpuContext& gpu, size_t bytes) {
        if (packHostBytes >= bytes && packHost[0] && packHost[1]) return;
        for (int i = 0; i < 2; ++i) {
            packHost[i] = gpu.allocPinned(bytes);
            if (!packDone[i]) packDone[i] = gpu.createEvent();
        }
        packHostBytes = bytes;
    }

    bool ensureArena(GpuContext& gpu, size_t minNeeded = 0) {
        const size_t h16 = paddedH / 16, w16 = paddedW / 16;
        const size_t gh = (h16 + 15) / 16 * 16, gw = (w16 + 15) / 16 * 16;
        const size_t baseLive = h16 * w16 * 1280 * 4 + h16 * w16 * 768 * 4;
        const size_t untiledAttn = gh * gw * (1280 * 2 + 3840 * 2 + 1288 * 2) + (gh / 16) * (gw / 16) * 256 * 80 * 8;
        const size_t desired = std::clamp(std::max(minNeeded, baseLive + untiledAttn * 2 + (size_t(512) << 20)),
                                          size_t(128) << 20, size_t(3200) << 20);
        if (arena.storage && arena.bytes() >= desired) return true;
        if (arena.storage) {
            encGraph = {}; recGraph = {}; s2Graph = {}; s1Graph = {};
            arena = {};
        }
        if (gpu.availableBytes() < desired + (size_t(512) << 20)) return false;
        try {
            arena = gpu.emptyRaw(desired, false);
            return true;
        } catch (const GpuMemoryError&) {
            arena = {};
            return false;
        }
    }
};

} // namespace

struct Keyer::Impl {
    explicit Impl(std::filesystem::path directory, size_t memoryLimit)
        : models(std::move(directory)), explicitMemoryLimit(memoryLimit) {
        idleTimer = CreateThreadpoolTimer(&Impl::onIdleTimer, this, nullptr);
    }

    ~Impl() {
        if (idleTimer) {
            SetThreadpoolTimer(idleTimer, nullptr, 0, 0);
            WaitForThreadpoolTimerCallbacks(idleTimer, TRUE);
            CloseThreadpoolTimer(idleTimer);
            idleTimer = nullptr;
        }
    }

    static VOID CALLBACK onIdleTimer(PTP_CALLBACK_INSTANCE, PVOID ctx, PTP_TIMER) {
        auto* self = static_cast<Impl*>(ctx);
        std::unique_lock lock(self->mutex, std::try_to_lock);
        if (!lock.owns_lock() || self->parked) return;
        const int timeoutSec = self->idleParkSeconds.load(std::memory_order_relaxed);
        if (timeoutSec <= 0 || self->lastPerformance == PerformanceMode::MaxSpeed) return;
        if (elapsed(self->lastActivity) < double(timeoutSec) - 0.5) return;
        self->parkLocked();
    }

    std::filesystem::path models;
    size_t explicitMemoryLimit;
    int lastMemoryPercent = -1;
    std::shared_ptr<GpuContext> gpu;
    WeightResidency residency = WeightResidency::Resident;
    std::unique_ptr<FoundationNetworks> foundations;
    std::unique_ptr<KeyingStageOne> stageOne;
    std::unique_ptr<KeyingStageTwo> stageTwo;
    layers::AttentionCache attention;
    std::pair<size_t, size_t> attentionGeometry{};
    GraphCache graphs;
    mutable std::mutex mutex;
    Statistics stats;
    std::vector<Fingerprint> lastInputs;
    size_t lastCenter = 0;
    Prediction lastPrediction;
    mutable std::mutex autoScreenMutex;
    std::optional<std::array<float, 3>> lastAutoScreen;
    bool parked = false;
    PerformanceMode lastPerformance = PerformanceMode::Auto;
    std::atomic<int> idleParkSeconds{0};
    Clock::time_point lastActivity = Clock::now();
    PTP_TIMER idleTimer = nullptr;

    struct CachedFrame {
        Fingerprint key;
        std::shared_ptr<EncodedFrame> encoding;
    };
    std::list<CachedFrame> encodedFrames;
    static constexpr size_t kMaxHostCacheBytes = size_t(2) << 30;

    void touchActivity(PerformanceMode perf) {
        lastActivity = Clock::now();
        lastPerformance = perf;
        if (!idleTimer) return;
        const int sec = idleParkSeconds.load(std::memory_order_relaxed);
        if (sec > 0 && perf != PerformanceMode::MaxSpeed) {
            LONGLONG rel = -LONGLONG(sec) * 10000000LL;
            FILETIME due{};
            due.dwLowDateTime = DWORD(rel & 0xffffffffull);
            due.dwHighDateTime = DWORD(uint64_t(rel) >> 32);
            SetThreadpoolTimer(idleTimer, &due, 0, 1000);
        } else {
            SetThreadpoolTimer(idleTimer, nullptr, 0, 0);
        }
    }

    void parkLocked() {
        if (!gpu) {
            parked = true;
            return;
        }
        GpuContext::ContextScope ctxScope(*gpu);
        graphs.clear();
        attention = {};
        attentionGeometry = {};
        spillAllCachedToHost();
        if (foundations && stageOne && stageTwo) {
            if (foundations->hasHostBackup()) {
                foundations->evictGpu();
                stageOne->evictGpu();
                stageTwo->evictGpu();
            } else {
                foundations.reset();
                stageOne.reset();
                stageTwo.reset();
            }
        }
        gpu->setRetainSlabs(false);
        gpu->releaseUnusedMemory();
        parked = true;
    }

    void applyMemoryPercent(int percent) {
        if (!gpu || explicitMemoryLimit != 0) return;
        const int clamped = (percent >= 50 && percent <= 90) ? percent : 0;
        if (clamped == lastMemoryPercent) return;
        lastMemoryPercent = clamped;
        const size_t limit = clamped ? (gpu->totalVramBytes() * size_t(clamped) / 100) : size_t(0);
        gpu->setMemoryLimit(limit);
    }

    void trimEncodings(size_t gpuLimit, size_t maxFrames) {
        size_t gpuUsed = 0, hostUsed = 0;
        for (auto it = encodedFrames.begin(); it != encodedFrames.end();) {
            auto& enc = *it->encoding;
            if (enc.cachedRgb.storage && gpuUsed + enc.gpuBytes() > gpuLimit) {
                enc.dropCachedRgb();
            }
            const size_t gb = enc.gpuBytes();
            if (gb > 0 && gpuUsed + gb > gpuLimit) {
                enc.spillToHost(*gpu);
            } else {
                gpuUsed += gb;
            }
            const size_t hb = enc.bytes() - enc.gpuBytes();
            if (hostUsed + hb > kMaxHostCacheBytes) {
                it = encodedFrames.erase(it);
                continue;
            }
            hostUsed += hb;
            ++it;
        }
        while (encodedFrames.size() > maxFrames) encodedFrames.pop_back();
    }

    void spillAllCachedToHost() {
        for (auto& entry : encodedFrames) entry.encoding->spillToHost(*gpu);
    }

    void loadModels(WeightResidency targetMode, const std::function<bool()>& abort) {
        const auto start = Clock::now();
        const auto files = modelFiles(models);
        if (!gpu) gpu = GpuContext::open(explicitMemoryLimit);
        GpuContext::ContextScope ctxScope(*gpu);
        AbortScope cancellation(*gpu, abort);

        graphs.clear();

        if (foundations && stageOne && stageTwo && foundations->hasHostBackup() && targetMode != WeightResidency::Resident) {
            foundations->setResidency(targetMode);
            stageOne->setResidency(targetMode);
            stageTwo->setResidency(targetMode);
            residency = targetMode;
            gpu->releaseUnusedMemory();
            stats.residencyMode = residencyName(residency);
            parked = false;
            return;
        }

        foundations.reset();
        stageOne.reset();
        stageTwo.reset();
        gpu->releaseUnusedMemory();
        gpu->refreshMemoryBudget();

        residency = targetMode;
        {
            Weights main(files.keyer);
            stageTwo = std::make_unique<KeyingStageTwo>(WeightLoader{*gpu, main, "stage2."}, residency);
            stageOne = std::make_unique<KeyingStageOne>(WeightLoader{*gpu, main, "stage1."}, residency);
        }
        {
            Weights base(files.foundations);
            foundations = std::make_unique<FoundationNetworks>(WeightLoader{*gpu, base, ""}, residency);
        }
        parked = false;
        stats.loadSeconds += elapsed(start);
        stats.backend = gpu->deviceName() + " / embedded native kernels";
        stats.residencyMode = residencyName(residency);
    }

    void ensureLoaded(const Settings& settings, const std::function<bool()>& abort) {
        if (!gpu) gpu = GpuContext::open(explicitMemoryLimit);
        applyMemoryPercent(settings.gpuMemoryPercent);
        const PerformanceMode perf = settings.performance;
        gpu->setRetainSlabs(perf == PerformanceMode::MaxSpeed);
        if (foundations && stageOne && stageTwo) {
            parked = false;
            const WeightResidency budgetTarget = chooseInitialResidency(gpu->memoryBudget(), perf);
            if (perf == PerformanceMode::LowMemory && residency != WeightResidency::BlockStream) {
                graphs.clear();
                spillAllCachedToHost();
                loadModels(WeightResidency::BlockStream, abort);
            } else if (residency == WeightResidency::Resident && budgetTarget != WeightResidency::Resident) {
                graphs.clear();
                spillAllCachedToHost();
                loadModels(budgetTarget, abort);
            } else if (perf == PerformanceMode::MaxSpeed && residency != WeightResidency::Resident && budgetTarget == WeightResidency::Resident) {
                try {
                    loadModels(WeightResidency::Resident, abort);
                } catch (const GpuMemoryError&) {
                    loadModels(WeightResidency::PhaseSwap, abort);
                }
            }
            return;
        }
        gpu->refreshMemoryBudget();
        const WeightResidency target = chooseInitialResidency(gpu->memoryBudget(), perf);
        try {
            loadModels(target, abort);
        } catch (const GpuMemoryError&) {
            if (target == WeightResidency::Resident) {
                try {
                    loadModels(WeightResidency::PhaseSwap, abort);
                    return;
                } catch (const GpuMemoryError&) {}
            }
            loadModels(WeightResidency::BlockStream, abort);
        }
    }

    std::shared_ptr<EncodedFrame> findCached(const Fingerprint& key) {
        const auto found = std::find_if(encodedFrames.begin(), encodedFrames.end(),
                                        [&](const auto& entry) { return entry.key == key; });
        if (found == encodedFrames.end()) return nullptr;
        auto enc = found->encoding;
        encodedFrames.splice(encodedFrames.begin(), encodedFrames, found);
        ++stats.reusedFrames;
        return enc;
    }

    void rememberEncoded(const Fingerprint& key, std::shared_ptr<EncodedFrame> frame, size_t gpuCacheLimit, size_t maxFrames) {
        encodedFrames.push_front({key, std::move(frame)});
        trimEncodings(gpuCacheLimit, maxFrames);
    }

    std::shared_ptr<EncodedFrame> encodeFrameSingle(const Frame& source, std::span<const float> mask,
                                                    float hintQuality, const Settings& settings, size_t h, size_t w,
                                                    bool spillFeatures, bool keepRgbOnGpu, bool allowGraphs,
                                                    bool& usedGraph) {
        const float quality = mask.empty() ? 0.f : roundBfloat(unit(hintQuality));
        const bool canGraph = allowGraphs && !spillFeatures && residency == WeightResidency::Resident && !graphs.encFailed;

        if (canGraph && graphs.encWarmed && !graphs.encGraph && graphs.ensureArena(*gpu)) {
            if (!graphs.encImage.storage) {
                graphs.encImage = gpu->empty({1, 4, h, w}, ScalarType::Float32);
                graphs.encDisplay = gpu->empty({1, 3, h, w}, ScalarType::Float32);
                graphs.encQuality = gpu->empty({1}, ScalarType::Float32);
                graphs.qualityPinned = gpu->allocPinned(sizeof(float));
                const size_t h16 = h / 16, w16 = w / 16, h64 = h / 64, w64 = w / 64;
                graphs.encCradio = gpu->empty({1, 1152, h64, w64}, ScalarType::Float32);
                graphs.encMoge = gpu->empty({1, 768, h64, w64}, ScalarType::Float32);
                graphs.encRvm = gpu->empty({1 + h64 * w64, 384}, ScalarType::Float32);
                graphs.encPatch = gpu->empty({1, h16, w16, 512}, ScalarType::Float32);
                graphs.encSpatial = gpu->empty({1, h16, w16, 512}, ScalarType::Float32);
            }
            auto captured = gpu->captureGraph(graphs.arena, [&] {
                auto fnd = foundations->encode(*gpu, graphs.encDisplay);
                gpu->copyInto(fnd.cradio.gpu, graphs.encCradio);
                gpu->copyInto(fnd.moge.gpu, graphs.encMoge);
                gpu->copyInto(fnd.rvmEncoder.gpu, graphs.encRvm);
                fnd = {};
                auto sp = stageOne->encode(*gpu, attention, graphs.encImage, graphs.encQuality);
                gpu->copyInto(sp.patch.gpu, graphs.encPatch);
                gpu->copyInto(sp.encoded.gpu, graphs.encSpatial);
            });
            if (captured) {
                graphs.encGraph = std::move(captured);
            } else {
                graphs.encFailed = true;
                graphs.encImage = {}; graphs.encDisplay = {}; graphs.encQuality = {};
                graphs.encCradio = {}; graphs.encMoge = {}; graphs.encRvm = {};
                graphs.encPatch = {}; graphs.encSpatial = {};
            }
        }

        if (canGraph && graphs.encGraph) {
            std::memcpy(graphs.qualityPinned.ptr, &quality, sizeof(float));
            gpu->uploadPinnedAsync(graphs.qualityPinned, 0, graphs.encQuality, sizeof(float), false);
            auto encDispView = graphs.encDisplay.reshape({3, h, w});
            prepareGpuFrame(*gpu, source, mask, settings.inputLinear,
                            graphs.encImage.reshape({4, h, w}), &encDispView);
            gpu->launchGraph(graphs.encGraph);
            usedGraph = true;
            FoundationFrame foundation{
                SpillableTensor(gpu->copy(graphs.encCradio)),
                SpillableTensor(gpu->copy(graphs.encMoge)),
                SpillableTensor(gpu->copy(graphs.encRvm))};
            SpatialEncoding spatial{
                SpillableTensor(gpu->copy(graphs.encPatch)),
                SpillableTensor(gpu->copy(graphs.encSpatial))};
            GpuTensor cachedRgb;
            if (keepRgbOnGpu) cachedRgb = gpu->copy(graphs.encImage.at(0, {1, 3, h, w}));
            return std::make_shared<EncodedFrame>(EncodedFrame{std::move(foundation), std::move(spatial), std::move(cachedRgb)});
        }

        auto image = gpu->empty({4, h, w}, ScalarType::Float32);
        auto display = gpu->empty({3, h, w}, ScalarType::Float32);
        prepareGpuFrame(*gpu, source, mask, settings.inputLinear, image, &display);
        auto foundation = foundations->encode(*gpu, display.reshape({1, 3, h, w}));
        display = {};
        if (spillFeatures) foundation.spillToHost(*gpu);
        auto qTensor = gpu->upload({&quality, 1}, {1}, ScalarType::Float32);
        auto spatial = stageOne->encode(*gpu, attention, image.reshape({1, 4, h, w}), qTensor);
        qTensor = {};
        if (spillFeatures) spatial.spillToHost(*gpu);
        GpuTensor cachedRgb;
        if (keepRgbOnGpu && !spillFeatures) cachedRgb = image.at(0, {1, 3, h, w});
        image = {};
        if (canGraph) graphs.encWarmed = true;
        return std::make_shared<EncodedFrame>(EncodedFrame{std::move(foundation), std::move(spatial), std::move(cachedRgb)});
    }

    std::vector<Prediction> run(std::span<const Frame> frames, size_t first, size_t count,
                                std::span<const std::vector<float>> hints, const Settings& settings,
                                std::span<const Fingerprint> keys, const std::function<bool()>& abort,
                                size_t gpuCacheLimit, size_t maxCachedFrames, bool forceSpillWindow,
                                std::span<const float> hintStrengths) {
        const int nativeWidth = frames.front().width, nativeHeight = frames.front().height;
        const bool tiered = settings.internalResolution != InternalResolution::Full;
        const int width = internalExtent(nativeWidth, settings.internalResolution);
        const int height = internalExtent(nativeHeight, settings.internalResolution);
        const size_t w = (size_t(width) + 127) / 128 * 128, h = (size_t(height) + 127) / 128 * 128;

        if (attentionGeometry != std::pair{h, w}) {
            attention = {};
            graphs.clear();
            attentionGeometry = {h, w};
        }
        graphs.ensureGeometry(width, height, h, w);
        trimEncodings(gpuCacheLimit, maxCachedFrames);
        stats.reusedFrames = 0;
        bool usedGraph = false;

        const bool maxSpeed = settings.performance == PerformanceMode::MaxSpeed;
        const bool lowMem = settings.performance == PerformanceMode::LowMemory;
        const bool phaseManaged = residency != WeightResidency::Resident;
        const size_t h16 = h / 16, w16 = w / 16;
        const size_t estimatedFeatureBytes = frames.size() * (h16 * w16 * 512 * 4 * 2 + (h / 64) * (w / 64) * 2304 * 4);
        const size_t availBeforeEncode = gpu->availableBytes();
        const bool spillFeatures = lowMem || forceSpillWindow || phaseManaged
            || (estimatedFeatureBytes * 2 > availBeforeEncode);
        const bool allowGraphs = !lowMem && !phaseManaged && !spillFeatures
            && (maxSpeed || (size_t(width) * height <= 2100000 && gpu->memoryBudget() >= (size_t(5200) << 20)));
        const bool keepRgbOnGpu = !lowMem && !phaseManaged && !spillFeatures
            && (maxSpeed || availBeforeEncode >= (size_t(3000) << 20));

        if (phaseManaged) {
            graphs.clear();
            stageTwo->evictGpu();
            stageOne->evictGpu();
        }

        // Lazy scaled frame & hint cache (only downscales frames that are actually encoded or run through Stage 2).
        std::vector<std::optional<Frame>> scaledFrames(frames.size());
        auto frameAt = [&](size_t idx) -> const Frame& {
            if (!tiered || (width == nativeWidth && height == nativeHeight)) return frames[idx];
            if (!scaledFrames[idx]) scaledFrames[idx] = downscaleFrame(frames[idx], settings.internalResolution);
            return *scaledFrames[idx];
        };
        std::vector<std::optional<std::vector<float>>> scaledHints(frames.size());
        auto hintAt = [&](size_t idx) -> std::span<const float> {
            if (idx >= hints.size() || hints[idx].empty()) return {};
            if (!tiered || (width == nativeWidth && height == nativeHeight)) return hints[idx];
            if (!scaledHints[idx]) scaledHints[idx] = downscaleHint(hints[idx], nativeWidth, nativeHeight, settings.internalResolution);
            return *scaledHints[idx];
        };

        std::vector<std::shared_ptr<EncodedFrame>> encodings(frames.size());
        std::vector<size_t> missing;
        missing.reserve(frames.size());
        for (size_t i = 0; i < frames.size(); ++i) {
            encodings[i] = findCached(keys[i]);
            if (!encodings[i]) missing.push_back(i);
        }

        if (!missing.empty()) {
            const bool batchFoundations = missing.size() > 1 && residency != WeightResidency::BlockStream;
            if (batchFoundations) {
                std::vector<GpuTensor> preparedImages(missing.size());
                const size_t imageBytes = 4 * h * w * sizeof(float);
                const bool cachePreparedImages = residency == WeightResidency::Resident && !spillFeatures
                    && missing.size() * imageBytes + (size_t(1024) << 20) < gpu->availableBytes();

                auto foundationBatch = foundations->encodeBatch(*gpu, missing.size(), [&](size_t idx) {
                    checkCancellation(abort);
                    const size_t fi = missing[idx];
                    auto display = gpu->empty({3, h, w}, ScalarType::Float32);
                    if (cachePreparedImages) {
                        auto image = gpu->empty({4, h, w}, ScalarType::Float32);
                        prepareGpuFrame(*gpu, frameAt(fi), hintAt(fi), settings.inputLinear, image, &display);
                        preparedImages[idx] = std::move(image);
                    } else {
                        auto image = gpu->empty({3, h, w}, ScalarType::Float32);
                        prepareGpuFrame(*gpu, frameAt(fi), {}, settings.inputLinear, image, &display);
                    }
                    return display.reshape({1, 3, h, w});
                }, spillFeatures);

                for (size_t idx = 0; idx < missing.size(); ++idx) {
                    checkCancellation(abort);
                    const size_t fi = missing[idx];
                    const auto mask = hintAt(fi);
                    GpuTensor image = std::move(preparedImages[idx]);
                    if (!image.storage) {
                        image = gpu->empty({4, h, w}, ScalarType::Float32);
                        prepareGpuFrame(*gpu, frameAt(fi), mask, settings.inputLinear, image, nullptr);
                    }
                    const float qRaw = frameHintQuality(fi, !mask.empty(), settings, hintStrengths);
                    const float quality = mask.empty() ? 0.f : roundBfloat(qRaw);
                    auto qTensor = gpu->upload({&quality, 1}, {1}, ScalarType::Float32);
                    auto spatial = stageOne->encode(*gpu, attention, image.reshape({1, 4, h, w}), qTensor);
                    GpuTensor cachedRgb;
                    if (keepRgbOnGpu) cachedRgb = gpu->copy(image.rows(0, 3)).reshape({1, 3, h, w});
                    image = {};
                    qTensor = {};
                    if (spillFeatures) spatial.spillToHost(*gpu);
                    auto encoded = std::make_shared<EncodedFrame>(EncodedFrame{std::move(foundationBatch[idx]), std::move(spatial), std::move(cachedRgb)});
                    encodings[fi] = encoded;
                    rememberEncoded(keys[fi], std::move(encoded), spillFeatures ? 0 : gpuCacheLimit, maxCachedFrames);
                }
            } else {
                for (size_t fi : missing) {
                    checkCancellation(abort);
                    const auto mask = hintAt(fi);
                    const float qRaw = frameHintQuality(fi, !mask.empty(), settings, hintStrengths);
                    auto encoded = encodeFrameSingle(frameAt(fi), mask, qRaw, settings, h, w,
                                                     spillFeatures, keepRgbOnGpu, allowGraphs, usedGraph);
                    encodings[fi] = encoded;
                    rememberEncoded(keys[fi], std::move(encoded), spillFeatures ? 0 : gpuCacheLimit, maxCachedFrames);
                }
            }
            if (phaseManaged) stageOne->evictEncoder();
        }

        if (spillFeatures) {
            for (auto& enc : encodings) enc->spillToHost(*gpu);
        }

        std::vector<GpuTensor> targetRgb(count);
        if (keepRgbOnGpu) {
            for (size_t k = 0; k < count; ++k) targetRgb[k] = encodings[first + k]->cachedRgb;
        }

        GpuTensor baton;
        {
            std::vector<StageOneFrame> inputs;
            inputs.reserve(frames.size());
            GpuTensor rvmState;
            const size_t h64 = h / 64, w64 = w / 64;
            const bool canRecGraph = allowGraphs && !graphs.recFailed;
            for (size_t i = 0; i < frames.size(); ++i) {
                checkCancellation(abort);
                if (canRecGraph && graphs.recWarmed && !graphs.recGraph && graphs.ensureArena(*gpu)) {
                    if (!graphs.recEnc.storage) {
                        graphs.recEnc = gpu->empty({1 + h64 * w64, 384}, ScalarType::Float32);
                        graphs.recStateIn = gpu->empty({1 + h64 * w64, 384}, ScalarType::Float32);
                        graphs.recStateOut = gpu->empty({1 + h64 * w64, 384}, ScalarType::Float32);
                        graphs.recFeatOut = gpu->empty({1, 384, h64, w64}, ScalarType::Float32);
                    }
                    FoundationFrame dummyFnd;
                    dummyFnd.cradio = SpillableTensor(gpu->empty({1, 1, h64, w64}, ScalarType::Float32));
                    dummyFnd.rvmEncoder = SpillableTensor(graphs.recEnc);
                    auto captured = gpu->captureGraph(graphs.arena, [&] {
                        GpuTensor st = graphs.recStateIn;
                        auto feat = foundations->recur(*gpu, dummyFnd, st);
                        gpu->copyInto(st, graphs.recStateOut);
                        gpu->copyInto(feat, graphs.recFeatOut);
                    });
                    if (captured) {
                        graphs.recGraph = std::move(captured);
                    } else {
                        graphs.recFailed = true;
                        graphs.recEnc = {}; graphs.recStateIn = {}; graphs.recStateOut = {}; graphs.recFeatOut = {};
                    }
                }
                GpuTensor recurrent;
                if (canRecGraph && graphs.recGraph && encodings[i]->foundation.rvmEncoder.onGpu()) {
                    gpu->copyInto(encodings[i]->foundation.rvmEncoder.gpu, graphs.recEnc);
                    if (!rvmState.storage) {
                        auto zeroSt = gpu->zeros({1 + h64 * w64, 384}, ScalarType::Float32);
                        gpu->copyInto(zeroSt, graphs.recStateIn);
                    } else {
                        gpu->copyInto(rvmState, graphs.recStateIn);
                    }
                    gpu->launchGraph(graphs.recGraph);
                    rvmState = gpu->copy(graphs.recStateOut);
                    recurrent = gpu->copy(graphs.recFeatOut);
                    usedGraph = true;
                } else {
                    recurrent = foundations->recur(*gpu, encodings[i]->foundation, rvmState);
                    if (canRecGraph) graphs.recWarmed = true;
                }
                inputs.push_back({encodings[i]->spatial, encodings[i]->foundation, std::move(recurrent)});
            }
            rvmState = {};
            if (phaseManaged) foundations->evictRecurrentCore();

            const size_t s1EstArena = frames.size() * (h16 * w16 * 512 * 4 * 2 + ((h16 + 15) / 16 * 16) * ((w16 + 15) / 16 * 16) * 512 * 12) + (size_t(256) << 20);
            const bool canS1Graph = allowGraphs && frames.size() <= 3 && s1EstArena <= (size_t(3000) << 20);
            if (canS1Graph && graphs.s1Window != frames.size()) {
                graphs.clearStage1();
                graphs.s1Window = frames.size();
            }
            if (canS1Graph && graphs.s1Warmed && !graphs.s1Graph && !graphs.s1Failed && graphs.ensureArena(*gpu, s1EstArena)) {
                if (graphs.s1Cradio.size() != frames.size()) {
                    graphs.s1Cradio.resize(frames.size());
                    graphs.s1Moge.resize(frames.size());
                    graphs.s1Rec.resize(frames.size());
                    graphs.s1Patch.resize(frames.size());
                    graphs.s1Enc.resize(frames.size());
                    for (size_t i = 0; i < frames.size(); ++i) {
                        graphs.s1Cradio[i] = gpu->empty({1, 1152, h64, w64}, ScalarType::Float32);
                        graphs.s1Moge[i] = gpu->empty({1, 768, h64, w64}, ScalarType::Float32);
                        graphs.s1Rec[i] = gpu->empty({1, 384, h64, w64}, ScalarType::Float32);
                        graphs.s1Patch[i] = gpu->empty({1, h16, w16, 512}, ScalarType::Float32);
                        graphs.s1Enc[i] = gpu->empty({1, h16, w16, 512}, ScalarType::Float32);
                    }
                    graphs.s1BatonOut = gpu->empty({1, frames.size(), h16, w16, 512}, ScalarType::Float32);
                }
                std::vector<SpatialEncoding> fixedSp(frames.size());
                std::vector<FoundationFrame> fixedFnd(frames.size());
                std::vector<StageOneFrame> fixedIn;
                fixedIn.reserve(frames.size());
                for (size_t i = 0; i < frames.size(); ++i) {
                    fixedSp[i] = {SpillableTensor(graphs.s1Patch[i]), SpillableTensor(graphs.s1Enc[i])};
                    fixedFnd[i] = {SpillableTensor(graphs.s1Cradio[i]), SpillableTensor(graphs.s1Moge[i]), {}};
                    fixedIn.push_back({fixedSp[i], fixedFnd[i], graphs.s1Rec[i]});
                }
                auto captured = gpu->captureGraph(graphs.arena, [&] {
                    auto out = stageOne->forward(*gpu, attention, fixedIn);
                    gpu->copyInto(out, graphs.s1BatonOut);
                });
                if (captured) {
                    graphs.s1Graph = std::move(captured);
                } else {
                    graphs.clearStage1();
                    graphs.s1Window = frames.size();
                    graphs.s1Failed = true;
                }
            }
            if (canS1Graph && graphs.s1Graph) {
                for (size_t i = 0; i < frames.size(); ++i) {
                    gpu->copyInto(inputs[i].foundation.cradio.gpu, graphs.s1Cradio[i]);
                    gpu->copyInto(inputs[i].foundation.moge.gpu, graphs.s1Moge[i]);
                    gpu->copyInto(inputs[i].recurrent, graphs.s1Rec[i]);
                    gpu->copyInto(inputs[i].spatial.patch.gpu, graphs.s1Patch[i]);
                    gpu->copyInto(inputs[i].spatial.encoded.gpu, graphs.s1Enc[i]);
                }
                gpu->launchGraph(graphs.s1Graph);
                baton = graphs.s1BatonOut;
                usedGraph = true;
            } else {
                baton = stageOne->forward(*gpu, attention, inputs);
                if (canS1Graph) graphs.s1Warmed = true;
            }
        }
        encodings.clear();

        const auto channels = baton.shape.back();
        const size_t patchPlane = h16 * w16 * channels;
        if (count < frames.size()) {
            baton = gpu->copy(baton.at(first * patchPlane, {count, h16, w16, channels}));
        }

        SpillableTensor spillableBaton(std::move(baton));
        if (residency == WeightResidency::BlockStream && count > 1) {
            spillableBaton.spillToHost(*gpu);
        }

        const size_t pixels = size_t(width) * height;
        const size_t packedBytes = pixels * 4 * sizeof(uint16_t);
        const bool canStage2Graph = allowGraphs && !graphs.s2Failed;
        if (count > 1) graphs.ensurePackHost(*gpu, packedBytes);

        const bool needUpscale = width != nativeWidth || height != nativeHeight;
        std::vector<Prediction> result;
        result.reserve(count);
        bool hasPending = false;
        size_t pendingSlot = 0;

        auto pushPacked = [&](std::vector<uint16_t>&& out) {
            if (needUpscale) {
                auto up = upscaleHalfRgba(out, width, height, nativeWidth, nativeHeight);
                result.push_back({nativeWidth, nativeHeight, std::move(up)});
            } else {
                result.push_back({width, height, std::move(out)});
            }
        };

        auto drainPending = [&] {
            if (!hasPending) return;
            gpu->waitEvent(graphs.packDone[pendingSlot]);
            std::vector<uint16_t> out(pixels * 4);
            std::memcpy(out.data(), graphs.packHost[pendingSlot].ptr, packedBytes);
            pushPacked(std::move(out));
            hasPending = false;
        };

        for (size_t k = 0; k < count; ++k) {
            checkCancellation(abort);
            const size_t fi = first + k;

            if (canStage2Graph && graphs.s2Warmed && !graphs.s2Graph && graphs.ensureArena(*gpu)) {
                if (!graphs.s2Rgb.storage) {
                    graphs.s2Rgb = gpu->empty({1, 3, h, w}, ScalarType::Float32);
                    graphs.s2Baton = gpu->empty({1, h16, w16, channels}, ScalarType::Float32);
                    graphs.s2Packed = gpu->empty({pixels, 4}, ScalarType::Float16);
                }
                auto captured = gpu->captureGraph(graphs.arena, [&] {
                    auto out = stageTwo->forward(*gpu, attention, graphs.s2Rgb, graphs.s2Baton);
                    packGpuPixelsInto(*gpu, out, graphs.s2Packed, width, height);
                });
                if (captured) {
                    graphs.s2Graph = std::move(captured);
                } else {
                    graphs.s2Failed = true;
                    graphs.s2Rgb = {}; graphs.s2Baton = {}; graphs.s2Packed = {};
                }
            }

            GpuTensor context;
            if (spillableBaton.onGpu()) {
                context = spillableBaton.gpu.at(k * patchPlane, {1, h16, w16, channels});
                if (k + 1 == count) spillableBaton = {};
            } else {
                const size_t sliceBytes = patchPlane * sizeof(float);
                auto hostSlice = std::span<const std::byte>(*spillableBaton.host).subspan(k * sliceBytes, sliceBytes);
                context = gpu->uploadBytes(hostSlice, {1, h16, w16, channels}, ScalarType::Float32);
                if (k + 1 == count) spillableBaton = {};
            }

            GpuTensor packedOut;
            if (canStage2Graph && graphs.s2Graph) {
                if (targetRgb[k].storage) {
                    gpu->copyInto(targetRgb[k], graphs.s2Rgb);
                } else {
                    prepareGpuFrame(*gpu, frameAt(fi), {}, settings.inputLinear, graphs.s2Rgb.reshape({3, h, w}));
                }
                gpu->copyInto(context, graphs.s2Baton);
                context = {};
                gpu->launchGraph(graphs.s2Graph);
                packedOut = graphs.s2Packed;
                usedGraph = true;
            } else {
                GpuTensor rgb;
                if (targetRgb[k].storage) {
                    rgb = std::move(targetRgb[k]);
                } else {
                    rgb = gpu->empty({1, 3, h, w}, ScalarType::Float32);
                    prepareGpuFrame(*gpu, frameAt(fi), {}, settings.inputLinear, rgb.reshape({3, h, w}));
                }
                auto output = stageTwo->forward(*gpu, attention, std::move(rgb), std::move(context));
                packedOut = gpu->empty({pixels, 4}, ScalarType::Float16);
                packGpuPixelsInto(*gpu, output, packedOut, width, height);
                output = {};
                if (canStage2Graph) graphs.s2Warmed = true;
            }
            targetRgb[k] = {};

            if (count > 1) {
                const size_t slot = k & 1;
                if (hasPending && pendingSlot == slot) drainPending();
                gpu->downloadToPinnedAsync(packedOut, graphs.packHost[slot], 0, packedBytes, false);
                gpu->recordCompute(graphs.packDone[slot]);
                if (hasPending) drainPending();
                hasPending = true;
                pendingSlot = slot;
            } else {
                std::vector<uint16_t> out(pixels * 4);
                gpu->downloadBytes(packedOut, std::as_writable_bytes(std::span(out)));
                pushPacked(std::move(out));
            }
        }
        drainPending();

        if (phaseManaged || lowMem) {
            stageTwo->evictGpu();
            gpu->releaseUnusedMemory();
        }
        stats.windowFrames = frames.size();
        stats.inferenceWidth = width;
        stats.inferenceHeight = height;
        stats.residencyMode = residencyName(residency);
        stats.graphUsed = usedGraph;
        return result;
    }

    std::vector<Prediction> predict(std::span<const Frame> frames, size_t first, size_t count,
                                    std::span<const std::vector<float>> hints, const Settings& settings,
                                    std::span<const Fingerprint> keys, const std::function<bool()>& abort,
                                    std::span<const float> hintStrengths) {
        checkCancellation(abort);
        ensureLoaded(settings, abort);
        GpuContext::ContextScope ctxScope(*gpu);
        AbortScope cancellation(*gpu, abort);
        const auto start = Clock::now();
        if (settings.performance != PerformanceMode::MaxSpeed) gpu->refreshMemoryBudget();

        const bool maxSpeed = settings.performance == PerformanceMode::MaxSpeed;
        const size_t gpuCacheLimit = residency == WeightResidency::Resident
            ? (maxSpeed ? std::min(gpu->memoryBudget() / 2, size_t(4096) << 20)
                        : std::min(gpu->memoryBudget() / 8, size_t(1024) << 20))
            : size_t(0);
        const size_t maxCachedFrames = maxSpeed ? 32 : 24;

        std::vector<Prediction> result;
        try {
            result = run(frames, first, count, hints, settings, keys, abort, gpuCacheLimit, maxCachedFrames, false, hintStrengths);
        } catch (const GpuMemoryError&) {
            graphs.clear();
            spillAllCachedToHost();
            attention = {};
            gpu->setRetainSlabs(false);
            gpu->releaseUnusedMemory();
            gpu->refreshMemoryBudget();

            if (residency == WeightResidency::Resident) {
                const WeightResidency nextTier = gpu->memoryBudget() >= (size_t(2600) << 20)
                    ? WeightResidency::PhaseSwap : WeightResidency::BlockStream;
                loadModels(nextTier, abort);
                try {
                    result = run(frames, first, count, hints, settings, keys, abort, 0, maxCachedFrames, true, hintStrengths);
                } catch (const GpuMemoryError&) {
                    if (residency != WeightResidency::BlockStream) {
                        spillAllCachedToHost();
                        attention = {};
                        loadModels(WeightResidency::BlockStream, abort);
                        result = run(frames, first, count, hints, settings, keys, abort, 0, maxCachedFrames, true, hintStrengths);
                    } else {
                        throw;
                    }
                }
            } else if (residency == WeightResidency::PhaseSwap) {
                loadModels(WeightResidency::BlockStream, abort);
                result = run(frames, first, count, hints, settings, keys, abort, 0, maxCachedFrames, true, hintStrengths);
            } else {
                encodedFrames.clear();
                gpu->releaseUnusedMemory();
                result = run(frames, first, count, hints, settings, keys, abort, 0, maxCachedFrames, true, hintStrengths);
            }
        }

        stats.inferenceSeconds = elapsed(start);
        stats.gpuPeakBytes = gpu->peakBytes();
        stats.gpuPeakLiveBytes = gpu->peakLiveBytes();
        stats.gpuBudgetBytes = gpu->memoryBudget();
        stats.residencyMode = residencyName(residency);
        touchActivity(settings.performance);
        return result;
    }
};

Keyer::Keyer(std::filesystem::path models, size_t gpuMemoryLimit)
    : impl_(std::make_unique<Impl>(std::move(models), gpuMemoryLimit)) {}
Keyer::~Keyer() = default;

void Keyer::checkWeights() const { modelFiles(impl_->models); }

void Keyer::park() {
    std::lock_guard lock(impl_->mutex);
    impl_->parkLocked();
}

bool Keyer::isParked() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->parked;
}

void Keyer::setIdleParkSeconds(int seconds) {
    impl_->idleParkSeconds.store(std::max(0, seconds), std::memory_order_relaxed);
    std::lock_guard lock(impl_->mutex);
    impl_->touchActivity(impl_->lastPerformance);
}

size_t Keyer::gpuAllocatedBytes() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->gpu ? impl_->gpu->allocatedBytes() : 0;
}

Statistics Keyer::statistics() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->stats;
}

std::optional<std::array<float, 3>> Keyer::lastAutoScreenColor() const {
    std::lock_guard lock(impl_->autoScreenMutex);
    return impl_->lastAutoScreen;
}

std::shared_ptr<GpuContext> Keyer::gpuContext() const {
    std::unique_lock lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock() || impl_->parked) return nullptr;
    return impl_->gpu;
}

std::array<float, 3> detectScreenColor(const Prediction& prediction, const Frame& source, bool inputLinear) {
    source.validate();
    if (prediction.width != source.width || prediction.height != source.height || prediction.rgba.size() != source.rgba.size())
        throw std::invalid_argument("Prediction and source dimensions differ for screen detection");
    const size_t pixels = size_t(source.width) * source.height;
    const auto& halfLut = halfTable();
    const uint16_t* pred = prediction.rgba.data();
    const float* src = source.rgba.data();

    const size_t chunks = std::clamp((pixels + 65535) / 65536, size_t(1), workerCount());
    struct Accum { double r = 0, g = 0, b = 0; uint64_t n = 0; };
    std::vector<Accum> partials(chunks);

    parallelFor(chunks, 1, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
            const size_t pb = c * pixels / chunks;
            const size_t pe = (c + 1) * pixels / chunks;
            double sr = 0, sg = 0, sb = 0;
            uint64_t cnt = 0;
            for (size_t p = pb; p < pe; ++p) {
                const size_t i = p * 4;
                if (halfLut[pred[i + 3]] < 0.05f) {
                    if (inputLinear) {
                        sr += double(sdrViewChannel(src[i + 0]));
                        sg += double(sdrViewChannel(src[i + 1]));
                        sb += double(sdrViewChannel(src[i + 2]));
                    } else {
                        sr += double(std::isfinite(src[i + 0]) ? src[i + 0] : 0.f);
                        sg += double(std::isfinite(src[i + 1]) ? src[i + 1] : 0.f);
                        sb += double(std::isfinite(src[i + 2]) ? src[i + 2] : 0.f);
                    }
                    ++cnt;
                }
            }
            partials[c] = {sr, sg, sb, cnt};
        }
    });

    double sumR = 0, sumG = 0, sumB = 0;
    uint64_t totalBg = 0;
    for (const auto& a : partials) {
        sumR += a.r; sumG += a.g; sumB += a.b; totalBg += a.n;
    }
    if (totalBg * 100 < pixels || totalBg == 0) return kGreenScreen;
    auto quantise = [](double mean) -> float {
        return float(std::floor(mean * 255.0 + 0.5) / 255.0);
    };
    return {quantise(sumR / double(totalBg)), quantise(sumG / double(totalBg)), quantise(sumB / double(totalBg))};
}

std::vector<float> extractAlphaHint(const Prediction& prediction, float* maxAlphaOut) {
    if (prediction.width <= 0 || prediction.height <= 0 ||
        prediction.rgba.size() != size_t(prediction.width) * prediction.height * 4)
        throw std::invalid_argument("Invalid prediction geometry for alpha hint extraction");
    const size_t pixels = size_t(prediction.width) * prediction.height;
    std::vector<float> alpha(pixels);
    const auto& halfLut = halfTable();
    const uint16_t* pred = prediction.rgba.data();
    const size_t chunks = std::clamp((pixels + 65535) / 65536, size_t(1), workerCount());
    std::vector<float> chunkMax(chunks, 0.f);
    parallelFor(chunks, 1, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
            const size_t pb = c * pixels / chunks;
            const size_t pe = (c + 1) * pixels / chunks;
            float localMax = 0.f;
            for (size_t p = pb; p < pe; ++p) {
                const float a = std::clamp(halfLut[pred[p * 4 + 3]], 0.f, 1.f);
                alpha[p] = a;
                if (a > localMax) localMax = a;
            }
            chunkMax[c] = localMax;
        }
    });
    if (maxAlphaOut) {
        float m = 0.f;
        for (float v : chunkMax) m = std::max(m, v);
        *maxAlphaOut = m;
    }
    return alpha;
}

Frame applyLook(const Prediction& prediction, const Frame& source, const Settings& settings,
                const std::array<float, 3>* precomputedAutoScreen) {
    source.validate();
    if (settings.output == Output::Original) return source;
    if (prediction.width != source.width || prediction.height != source.height || prediction.rgba.size() != source.rgba.size())
        throw std::invalid_argument("Cached key dimensions differ from the source");

    const size_t pixels = size_t(source.width) * source.height;
    const float despillAmt = unit(settings.despill);
    const bool outLinear = settings.outputLinear;
    const bool inLinear = settings.inputLinear;
    const bool whitePoint = settings.alphaWhitePoint;
    const bool preserveOrig = settings.preserveOriginal;
    const Output mode = settings.output;

    // Resolve screen color on the RAW matte (before alpha white-point remap), matching CorridorKey 2.0 look.py.
    DespillFrame dFrame{};
    if (despillAmt > 0.f && (mode == Output::Cutout || mode == Output::Foreground)) {
        std::array<float, 3> picker = kGreenScreen;
        switch (settings.screenColorMode) {
            case ScreenColorMode::Green: picker = kGreenScreen; break;
            case ScreenColorMode::Blue: picker = kBlueScreen; break;
            case ScreenColorMode::Custom: picker = settings.screenColor; break;
            case ScreenColorMode::Auto:
                picker = precomputedAutoScreen ? *precomputedAutoScreen : detectScreenColor(prediction, source, inLinear);
                break;
        }
        std::array<double, 3> axis{double(picker[0]), double(picker[1]), double(picker[2])};
        if (outLinear && settings.screenColorMode != ScreenColorMode::Green && settings.screenColorMode != ScreenColorMode::Blue) {
            axis = {srgbToLinearDouble(axis[0]), srgbToLinearDouble(axis[1]), srgbToLinearDouble(axis[2])};
        }
        dFrame = computeDespillFrame(axis);
    }

    Frame output{source.width, source.height, std::vector<float>(source.rgba.size())};
    const auto& halfLut = halfTable();
    const auto& colorLut = colors(outLinear);
    const uint16_t* pred = prediction.rgba.data();
    const float* src = source.rgba.data();
    float* dst = output.rgba.data();
    const DespillMethod dMethod = settings.despillMethod;

    parallelFor(pixels, 32768, [&](size_t begin, size_t end) {
        if (mode == Output::Matte) {
            for (size_t p = begin; p < end; ++p) {
                const size_t i = p * 4;
                float m = halfLut[pred[i + 3]];
                if (whitePoint) m = std::min(m * kAlphaWhitePointGain, 1.f);
                const float alpha = m * unit(src[i + 3]);
                dst[i + 0] = alpha;
                dst[i + 1] = alpha;
                dst[i + 2] = alpha;
                dst[i + 3] = 1.f;
            }
        } else if (mode == Output::SourceMatte) {
            for (size_t p = begin; p < end; ++p) {
                const size_t i = p * 4;
                float m = halfLut[pred[i + 3]];
                if (whitePoint) m = std::min(m * kAlphaWhitePointGain, 1.f);
                const float alpha = m * unit(src[i + 3]);
                dst[i + 0] = src[i + 0];
                dst[i + 1] = src[i + 1];
                dst[i + 2] = src[i + 2];
                dst[i + 3] = alpha;
            }
        } else {
            const bool premulOut = (mode == Output::Cutout);
            for (size_t p = begin; p < end; ++p) {
                const size_t i = p * 4;
                float m = halfLut[pred[i + 3]];
                if (whitePoint) m = std::min(m * kAlphaWhitePointGain, 1.f);
                float r, g, b;
                if (preserveOrig && m > kOpaquePassthroughThreshold) {
                    // Preserve original source texture/grain in opaque areas (>0.95), crossing encoding if needed.
                    const float sr = src[i + 0], sg = src[i + 1], sb = src[i + 2];
                    if (inLinear == outLinear) {
                        r = sr; g = sg; b = sb;
                    } else if (outLinear) {
                        r = float(srgbToLinearDouble(double(sr)));
                        g = float(srgbToLinearDouble(double(sg)));
                        b = float(srgbToLinearDouble(double(sb)));
                    } else {
                        r = sdrViewChannel(sr);
                        g = sdrViewChannel(sg);
                        b = sdrViewChannel(sb);
                    }
                } else {
                    r = colorLut[pred[i + 0]];
                    g = colorLut[pred[i + 1]];
                    b = colorLut[pred[i + 2]];
                }
                if (despillAmt > 0.f) {
                    despillPixel(r, g, b, despillAmt, dMethod, dFrame);
                }
                const float alpha = m * unit(src[i + 3]);
                const float scale = premulOut ? alpha : 1.f;
                dst[i + 0] = r * scale;
                dst[i + 1] = g * scale;
                dst[i + 2] = b * scale;
                dst[i + 3] = alpha;
            }
        }
    });
    return output;
}

uint64_t gpuFastHash64(GpuContext& gpu, uint64_t devPtr, size_t totalBytes, uint64_t seed) {
    if (!totalBytes) return fastHash64({}, seed);
    constexpr size_t kBlock = size_t(4) << 20;
    const size_t blocks = (totalBytes + kBlock - 1) / kBlock;
    auto partialsGpu = gpu.empty({blocks * 4}, ScalarType::Int32); // 16 bytes (2x uint64) per block
    using A = KernelArg;
    const std::array<A, 5> args{
        A::buffer(devPtr, totalBytes),
        A::buffer(partialsGpu.address, blocks * 2),
        A::integer(uint32_t(seed & 0xffffffffull)),
        A::integer(uint32_t(seed >> 32)),
        A::integer(blocks)
    };
    gpu.launch("pixels", "fast_hash_blocks_cuda", blocks, 1, 1, 1, 0, args);
    std::vector<Hash128> partials(blocks);
    gpu.downloadBytes(partialsGpu, std::as_writable_bytes(std::span(partials)));
    const Hash128 h = blocks == 1
        ? partials[0]
        : detail::hashSlice(reinterpret_cast<const std::byte*>(partials.data()),
                            partials.size() * sizeof(Hash128),
                            seed ^ uint64_t(totalBytes));
    return detail::wymix(h.lo, h.hi ^ 0x589965cc75374cc3ull);
}

void gpuUnpackOfxSource(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int rowBytes, int width, int height,
                        int channels, bool premult, const GpuTensor& dstRgba) {
    if (width <= 0 || height <= 0 || rowBytes <= 0 || (channels != 3 && channels != 4))
        throw std::invalid_argument("Invalid OFX CUDA source geometry");
    const size_t pixels = size_t(width) * size_t(height);
    const size_t blocks = std::clamp((pixels + 255) / 256, size_t(1), size_t(65535));
    using A = KernelArg;
    const std::array<A, 7> args{
        A::buffer(srcDev, srcByteSize),
        A::tensor(dstRgba),
        A::integer(uint32_t(width)),
        A::integer(uint32_t(height)),
        A::integer(uint32_t(rowBytes)),
        A::integer(uint32_t(channels)),
        A::integer(premult ? 1u : 0u)
    };
    gpu.launch("pixels", "ofx_unpack_source_cuda", blocks, 1, 1, 256, 0, args);
}

void gpuUnpackOfxHint(GpuContext& gpu, uint64_t hintDev, size_t hintByteSize, int rowBytes,
                      const int hintBounds[4], int channels, const int srcBounds[4],
                      const GpuTensor& dstHint) {
    const int dstW = srcBounds[2] - srcBounds[0];
    const int dstH = srcBounds[3] - srcBounds[1];
    if (dstW <= 0 || dstH <= 0)
        throw std::invalid_argument("Invalid OFX source bounds for hint unpack");
    const int hintW = hintBounds[2] - hintBounds[0];
    const int hintH = hintBounds[3] - hintBounds[1];
    const int interX0 = std::max(srcBounds[0], hintBounds[0]);
    const int interY0 = std::max(srcBounds[1], hintBounds[1]);
    const int interX1 = std::min(srcBounds[2], hintBounds[2]);
    const int interY1 = std::min(srcBounds[3], hintBounds[3]);

    const size_t pixels = size_t(dstW) * size_t(dstH);
    const size_t blocks = std::clamp((pixels + 255) / 256, size_t(1), size_t(65535));
    using A = KernelArg;

    if (!hintDev || hintByteSize == 0 || hintW <= 0 || hintH <= 0 || interX0 >= interX1 || interY0 >= interY1) {
        const std::array<A, 13> args{
            A::buffer(0, 0),
            A::tensor(dstHint),
            A::integer(uint32_t(dstW)),
            A::integer(uint32_t(dstH)),
            A::integer(0u),
            A::integer(1u),
            A::integer(0u),
            A::integer(uint32_t(srcBounds[0])),
            A::integer(uint32_t(srcBounds[3])),
            A::integer(0u),
            A::integer(0u),
            A::integer(0u),
            A::integer(0u)
        };
        gpu.launch("pixels", "ofx_unpack_hint_cuda", blocks, 1, 1, 256, 0, args);
        return;
    }

    if (rowBytes <= 0 || channels <= 0)
        throw std::invalid_argument("Invalid OFX CUDA hint geometry");

    unsigned channelIdx = 0u;
    if (channels == 4) {
        const bool coversAll = hintBounds[0] <= srcBounds[0] && hintBounds[1] <= srcBounds[1]
                            && hintBounds[2] >= srcBounds[2] && hintBounds[3] >= srcBounds[3];
        if (!coversAll) {
            channelIdx = 3u;
        } else {
            auto flagsGpu = gpu.zeros({2}, ScalarType::Float32);
            const unsigned interW = unsigned(interX1 - interX0);
            const unsigned interH = unsigned(interY1 - interY0);
            const size_t probeTotal = size_t(interW) * interH;
            const size_t probeBlocks = std::clamp((probeTotal + 255) / 256, size_t(1), size_t(65535));
            const std::array<A, 7> probeArgs{
                A::buffer(hintDev, hintByteSize),
                A::buffer(flagsGpu.address, 2),
                A::integer(uint32_t(rowBytes)),
                A::integer(uint32_t(interX0 - hintBounds[0])),
                A::integer(uint32_t(interY0 - hintBounds[1])),
                A::integer(interW),
                A::integer(interH)
            };
            gpu.launch("pixels", "ofx_probe_hint_rgba_cuda", probeBlocks, 1, 1, 256, 0, probeArgs);
            uint32_t flags[2]{0u, 0u};
            gpu.downloadBytes(flagsGpu, std::as_writable_bytes(std::span<uint32_t>(flags)));
            channelIdx = (flags[0] == 0u && flags[1] != 0u) ? 0u : 3u;
        }
    }

    const std::array<A, 13> args{
        A::buffer(hintDev, hintByteSize),
        A::tensor(dstHint),
        A::integer(uint32_t(dstW)),
        A::integer(uint32_t(dstH)),
        A::integer(uint32_t(rowBytes)),
        A::integer(uint32_t(channels)),
        A::integer(channelIdx),
        A::integer(uint32_t(srcBounds[0])),
        A::integer(uint32_t(srcBounds[3])),
        A::integer(uint32_t(hintBounds[0])),
        A::integer(uint32_t(hintBounds[1])),
        A::integer(uint32_t(hintBounds[2])),
        A::integer(uint32_t(hintBounds[3]))
    };
    gpu.launch("pixels", "ofx_unpack_hint_cuda", blocks, 1, 1, 256, 0, args);
}

void gpuApplyLookToOfx(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int srcRowBytes, int srcChannels, bool srcPremult,
                       const int srcBounds[4], const GpuTensor& predHalf4,
                       uint64_t dstDev, size_t dstByteSize, int dstRowBytes, const int dstBounds[4], const int window[4],
                       const Settings& settings, const std::array<float, 3>* autoScreen) {
    const int left = std::max(dstBounds[0], window[0]);
    const int right = std::min(dstBounds[2], window[2]);
    const int bottom = std::max(dstBounds[1], window[1]);
    const int top = std::min(dstBounds[3], window[3]);
    if (left >= right || bottom >= top) return;

    const float despillAmt = unit(settings.despill);
    const bool outLinear = settings.outputLinear;
    const bool inLinear = settings.inputLinear;
    const bool whitePoint = settings.alphaWhitePoint;
    const bool preserveOrig = settings.preserveOriginal;
    const Output mode = settings.output;

    DespillFrame dFrame{};
    if (despillAmt > 0.f && (mode == Output::Cutout || mode == Output::Foreground)) {
        std::array<float, 3> picker = kGreenScreen;
        switch (settings.screenColorMode) {
            case ScreenColorMode::Green: picker = kGreenScreen; break;
            case ScreenColorMode::Blue: picker = kBlueScreen; break;
            case ScreenColorMode::Custom: picker = settings.screenColor; break;
            case ScreenColorMode::Auto: picker = autoScreen ? *autoScreen : kGreenScreen; break;
        }
        std::array<double, 3> axis{double(picker[0]), double(picker[1]), double(picker[2])};
        if (outLinear && settings.screenColorMode != ScreenColorMode::Green && settings.screenColorMode != ScreenColorMode::Blue) {
            axis = {srgbToLinearDouble(axis[0]), srgbToLinearDouble(axis[1]), srgbToLinearDouble(axis[2])};
        }
        dFrame = computeDespillFrame(axis);
    }

    const uint32_t flags = (inLinear ? 1u : 0u)
        | (outLinear ? 2u : 0u)
        | (whitePoint ? 4u : 0u)
        | (preserveOrig ? 8u : 0u)
        | ((uint32_t(mode) & 7u) << 4)
        | ((uint32_t(settings.despillMethod) & 3u) << 7)
        | ((uint32_t(dFrame.screen) & 3u) << 9)
        | (dFrame.rotated ? (1u << 11) : 0u)
        | (dFrame.noHue ? (1u << 12) : 0u);

    const size_t total = size_t(right - left) * size_t(top - bottom);
    const size_t blocks = std::clamp((total + 255) / 256, size_t(1), size_t(65535));
    using A = KernelArg;
    const std::array<A, 22> args{
        A::buffer(srcDev, srcByteSize),
        A::tensor(predHalf4),
        A::buffer(dstDev, dstByteSize),
        A::integer(uint32_t(srcRowBytes)),
        A::integer(uint32_t(srcChannels)),
        A::integer(srcPremult ? 1u : 0u),
        A::integer(uint32_t(srcBounds[0])),
        A::integer(uint32_t(srcBounds[1])),
        A::integer(uint32_t(srcBounds[2])),
        A::integer(uint32_t(srcBounds[3])),
        A::integer(uint32_t(dstRowBytes)),
        A::integer(uint32_t(dstBounds[0])),
        A::integer(uint32_t(dstBounds[1])),
        A::integer(uint32_t(left)),
        A::integer(uint32_t(right)),
        A::integer(uint32_t(bottom)),
        A::integer(uint32_t(top)),
        A::integer(flags),
        A::real(despillAmt),
        A::real(dFrame.a),
        A::real(dFrame.b),
        A::real(dFrame.c)
    };
    gpu.launch("pixels", "ofx_apply_look_cuda", blocks, 1, 1, 256, 0, args);
}

void gpuPassthroughToOfx(GpuContext& gpu, uint64_t srcDev, size_t srcByteSize, int srcRowBytes, int srcChannels, bool srcPremult,
                         const int srcBounds[4], uint64_t dstDev, size_t dstByteSize, int dstRowBytes,
                         const int dstBounds[4], const int window[4], bool outPremult) {
    const int left = std::max(dstBounds[0], window[0]);
    const int right = std::min(dstBounds[2], window[2]);
    const int bottom = std::max(dstBounds[1], window[1]);
    const int top = std::min(dstBounds[3], window[3]);
    if (left >= right || bottom >= top) return;

    const size_t total = size_t(right - left) * size_t(top - bottom);
    const size_t blocks = std::clamp((total + 255) / 256, size_t(1), size_t(65535));
    using A = KernelArg;
    const std::array<A, 17> args{
        A::buffer(srcDev, srcByteSize),
        A::buffer(dstDev, dstByteSize),
        A::integer(uint32_t(srcRowBytes)),
        A::integer(uint32_t(srcChannels)),
        A::integer(srcPremult ? 1u : 0u),
        A::integer(uint32_t(srcBounds[0])),
        A::integer(uint32_t(srcBounds[1])),
        A::integer(uint32_t(srcBounds[2])),
        A::integer(uint32_t(srcBounds[3])),
        A::integer(uint32_t(dstRowBytes)),
        A::integer(uint32_t(dstBounds[0])),
        A::integer(uint32_t(dstBounds[1])),
        A::integer(uint32_t(left)),
        A::integer(uint32_t(right)),
        A::integer(uint32_t(bottom)),
        A::integer(uint32_t(top)),
        A::integer(outPremult ? 1u : 0u)
    };
    gpu.launch("pixels", "ofx_passthrough_cuda", blocks, 1, 1, 256, 0, args);
}

void gpuWriteFrameToOfx(GpuContext& gpu, const Frame& frame, const int srcBounds[4],
                        uint64_t dstDev, size_t dstByteSize, int dstRowBytes, const int dstBounds[4], const int window[4]) {
    frame.validate();
    const int left = std::max(dstBounds[0], window[0]);
    const int right = std::min(dstBounds[2], window[2]);
    const int bottom = std::max(dstBounds[1], window[1]);
    const int top = std::min(dstBounds[3], window[3]);
    if (left >= right || bottom >= top) return;

    auto gpuSrc = gpu.upload(frame.rgba, {size_t(frame.height), size_t(frame.width), 4}, ScalarType::Float32);
    const size_t total = size_t(right - left) * size_t(top - bottom);
    const size_t blocks = std::clamp((total + 255) / 256, size_t(1), size_t(65535));
    using A = KernelArg;
    const std::array<A, 13> args{
        A::tensor(gpuSrc),
        A::buffer(dstDev, dstByteSize),
        A::integer(uint32_t(srcBounds[0])),
        A::integer(uint32_t(srcBounds[1])),
        A::integer(uint32_t(srcBounds[2])),
        A::integer(uint32_t(srcBounds[3])),
        A::integer(uint32_t(dstRowBytes)),
        A::integer(uint32_t(dstBounds[0])),
        A::integer(uint32_t(dstBounds[1])),
        A::integer(uint32_t(left)),
        A::integer(uint32_t(right)),
        A::integer(uint32_t(bottom)),
        A::integer(uint32_t(top))
    };
    gpu.launch("pixels", "ofx_pack_frame_cuda", blocks, 1, 1, 256, 0, args);
}

Frame Keyer::process(const std::vector<Frame>& frames, size_t center, const std::vector<std::vector<float>>& hints,
                     const Settings& settings, const std::function<bool()>& abort,
                     std::span<const float> hintStrengths) {
    validateWindow(frames, center, 1, hints);
    if (settings.output == Output::Original) return frames[center];
    std::lock_guard lock(impl_->mutex);
    checkCancellation(abort);
    auto keys = fingerprint(frames, hints, settings, hintStrengths);
    impl_->stats.cacheHit = impl_->lastCenter == center && impl_->lastInputs == keys;
    if (!impl_->stats.cacheHit) {
        auto predictions = impl_->predict(frames, center, 1, hints, settings, keys, abort, hintStrengths);
        impl_->lastPrediction = std::move(predictions.front());
        impl_->lastInputs = std::move(keys);
        impl_->lastCenter = center;
        const auto detected = detectScreenColor(impl_->lastPrediction, frames[center], settings.inputLinear);
        std::lock_guard autoLock(impl_->autoScreenMutex);
        impl_->lastAutoScreen = detected;
    } else {
        impl_->stats.inferenceSeconds = 0;
        impl_->touchActivity(settings.performance);
    }
    std::optional<std::array<float, 3>> autoCol;
    {
        std::lock_guard autoLock(impl_->autoScreenMutex);
        autoCol = impl_->lastAutoScreen;
    }
    return applyLook(impl_->lastPrediction, frames[center], settings, autoCol ? &*autoCol : nullptr);
}

std::vector<Prediction> Keyer::predictWindow(std::span<const Frame> frames, size_t first, size_t count,
    std::span<const std::vector<float>> hints, const Settings& settings, const std::function<bool()>& abort,
    std::span<const float> hintStrengths) {
    validateWindow(frames, first, count, hints);
    std::lock_guard lock(impl_->mutex);
    impl_->stats.cacheHit = false;
    const auto keys = fingerprint(frames, hints, settings, hintStrengths);
    return impl_->predict(frames, first, count, hints, settings, keys, abort, hintStrengths);
}

std::shared_ptr<Keyer> sharedKeyer(const std::filesystem::path& models) {
    static std::mutex mutex;
    static std::map<std::filesystem::path, std::weak_ptr<Keyer>> keyers;
    std::lock_guard lock(mutex);
    const auto path = std::filesystem::weakly_canonical(models);
    auto& weak = keyers[path];
    auto keyer = weak.lock();
    if (!keyer) {
        keyer = std::make_shared<Keyer>(path);
        weak = keyer;
    }
    return keyer;
}

} // namespace ckn

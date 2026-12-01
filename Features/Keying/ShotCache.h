#pragma once
#include "Keyer.h"
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ckn {
struct ShotSettings {
    std::filesystem::path models;
    bool linear = false;
    bool hintConnected = false;
    float hintStrength = 0.f;
    int temporalRadius = 0;
    bool timeAwareness = true;
    bool singleFrameHint = false;
    bool useReferenceFrame = false;
    int64_t referenceFrame = 0;
    float internalHintStrength = 0.95f;
    InternalResolution internalResolution = InternalResolution::Full;
    bool operator==(const ShotSettings&) const = default;
};

struct SourceStamp {
    uint64_t image = 0, hint = 0;
    bool operator==(const SourceStamp&) const = default;
};
SourceStamp sourceStamp(const Frame& source, std::span<const float> hint);

// Bit-exact lossless FP16 RGBA codec (planar byte-split + parallel tile RLE).
std::vector<std::byte> compressPrediction(const Prediction& prediction);
Prediction decompressPrediction(std::span<const std::byte> compressed, int width, int height);

struct CacheFolderUsage {
    size_t shots = 0;
    uint64_t bytes = 0;
    bool exists = false;
};

// Parses a DaVinci Resolve config.dat to locate <MediaStorage>/<CacheClip>/CorridorKeyNative.
std::optional<std::filesystem::path> parseResolveCacheDir(std::string_view configText);
std::optional<std::filesystem::path> detectResolveCacheDir();

// Durable cache root: DaVinci Resolve's CacheClip\CorridorKeyNative if configured, else %LOCALAPPDATA%\CorridorKeyNative\cache.
std::filesystem::path defaultCacheRoot();
CacheFolderUsage measureCacheFolder(const std::filesystem::path& root);
std::string formatByteSize(uint64_t bytes);
bool clearPersistentNodeCache(const std::filesystem::path& nodeDir);

class ShotCache {
public:
    explicit ShotCache(ShotSettings settings, size_t ramLimitOverride = 0,
                       std::filesystem::path persistentDir = {});
    ~ShotCache();
    ShotCache(const ShotCache&) = delete;
    ShotCache& operator=(const ShotCache&) = delete;

    // Loads an existing persistent node cache (.corridorkey-render.json + ck2_*.exr) if present and matching settings.
    static std::shared_ptr<ShotCache> loadPersistent(const std::filesystem::path& nodeDir,
                                                     const ShotSettings& expectedSettings,
                                                     size_t ramLimitOverride = 0);

    void checkFit(size_t frameCount, int width, int height) const;
    void add(int64_t time, SourceStamp stamp, Prediction prediction);
    void addOrReplace(int64_t time, SourceStamp stamp, Prediction prediction);
    bool hasFrame(int64_t time, const ShotSettings& settings, SourceStamp stamp) const;
    std::optional<Prediction> find(int64_t time, const ShotSettings& settings, SourceStamp stamp) const;
    void flush() const;
    void saveManifest() const;

    void setAutoScreenColor(std::array<float, 3> color);
    std::optional<std::array<float, 3>> autoScreenColor() const;

    const std::filesystem::path& persistentDirectory() const { return persistentDir_; }
    const ShotSettings& settings() const { return settings_; }
    size_t frames() const;
    size_t ramBytes() const;
    size_t diskBytes() const;
    size_t spilledFrames() const;
private:
    using Blob = std::shared_ptr<const std::vector<std::byte>>;
    using RawHalf = std::shared_ptr<const std::vector<uint16_t>>;
    struct PendingJob {
        int64_t time = 0;
        int width = 0, height = 0;
        std::filesystem::path exrPath;
        RawHalf rgba;
    };
    struct Entry {
        SourceStamp stamp{};
        int width = 0, height = 0;
        RawHalf pendingRaw;
        Blob ramData;
        uint64_t diskOffset = UINT64_MAX;
        uint32_t diskSize = 0;
        std::string exrFile;
        bool inLru = false;
        std::list<int64_t>::iterator lruIt;
    };

    void ensureWriterStartedLocked() const;
    void writerLoop() const;
    void ensureSpillFileLocked() const;
    void writeToDiskLocked(Entry& entry, const std::vector<std::byte>& data) const;
    Blob readFromDiskLocked(const Entry& entry) const;
    void evictLruLocked(size_t targetBytes) const;
    void writeManifestLocked() const;

    ShotSettings settings_;
    std::filesystem::path persistentDir_;
    size_t ramLimit_ = 0;
    bool explicitLimit_ = false;
    mutable std::mutex mutex_;
    mutable std::condition_variable queueCv_;
    mutable std::condition_variable spaceCv_;
    mutable std::deque<PendingJob> writeQueue_;
    mutable std::thread writerThread_;
    mutable size_t activeJobs_ = 0;
    mutable bool stopWriter_ = false;
    mutable std::exception_ptr writerError_;
    mutable size_t ramBytes_ = 0;
    mutable uint64_t diskBytes_ = 0;
    mutable std::optional<std::array<float, 3>> autoScreen_;
    mutable std::map<int64_t, Entry> frames_;
    mutable std::list<int64_t> lru_;
    mutable void* spillHandle_ = nullptr;
};
} // namespace ckn

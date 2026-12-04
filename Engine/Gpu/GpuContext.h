#pragma once
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ckn {
enum class ScalarType { Float32, Bfloat16, Float16, Int32 };
size_t scalarBytes(ScalarType type);
using Shape = std::vector<size_t>;
size_t elementCount(std::span<const size_t> shape);

struct GpuTensor {
    Shape shape;
    ScalarType type = ScalarType::Float32;
    std::shared_ptr<void> storage;
    uint64_t address = 0;
    size_t count() const { return elementCount(shape); }
    size_t bytes() const { return count() * scalarBytes(type); }
    GpuTensor reshape(Shape dimensions) const;
    GpuTensor at(size_t firstElement, Shape dimensions) const;
    GpuTensor atByte(size_t byteOffset, Shape dimensions, ScalarType elementType) const;
    GpuTensor rows(size_t firstRow, size_t rowCount) const;
};

struct PinnedBuffer {
    std::shared_ptr<void> storage;
    std::byte* ptr = nullptr;
    size_t size = 0;
    bool pinned = false;
    std::span<std::byte> bytes() const { return {ptr, size}; }
    std::span<const std::byte> cbytes() const { return {ptr, size}; }
    explicit operator bool() const { return ptr != nullptr && size > 0; }
};

struct GpuEvent {
    std::shared_ptr<void> handle;
    void* raw() const { return handle.get(); }
    explicit operator bool() const { return handle != nullptr; }
};

struct GpuGraph {
    std::shared_ptr<void> exec;
    size_t peakArenaBytes = 0;
    explicit operator bool() const { return exec != nullptr; }
};

struct KernelArg {
    enum class Kind { Buffer, Integer, Real } kind;
    uint64_t pointer = 0, length = 0;
    uint32_t scalar = 0;
    static KernelArg buffer(uint64_t pointer, size_t length);
    static KernelArg tensor(const GpuTensor& tensor);
    static KernelArg integer(size_t value);
    static KernelArg real(float value);
};

class GpuMemoryError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class GpuContext : public std::enable_shared_from_this<GpuContext> {
public:
    class ContextScope {
    public:
        explicit ContextScope(GpuContext& gpu);
        ~ContextScope();
        ContextScope(const ContextScope&) = delete;
        ContextScope& operator=(const ContextScope&) = delete;
    private:
        GpuContext* gpu_ = nullptr;
        bool pushed_ = false;
        void* prev_ = nullptr;
        int prevDepth_ = 0;
    };

    static std::shared_ptr<GpuContext> open(size_t memoryLimit = 0);
    ~GpuContext();

    GpuTensor empty(Shape shape, ScalarType type);
    GpuTensor emptyWeight(Shape shape, ScalarType type);
    GpuTensor emptyRaw(size_t bytes, bool weightPool = false);
    GpuTensor zeros(Shape shape, ScalarType type);
    GpuTensor upload(std::span<const float> values, Shape shape, ScalarType type, bool weightPool = false);
    GpuTensor uploadBytes(std::span<const std::byte> bytes, Shape shape, ScalarType type, bool weightPool = false);
    std::vector<float> download(const GpuTensor& tensor);
    void downloadBytes(const GpuTensor& tensor, std::span<std::byte> output);
    GpuTensor copy(const GpuTensor& tensor);
    void copyInto(const GpuTensor& from, const GpuTensor& to);

    // Pinned host buffers and async transfer / stream sync primitives.
    PinnedBuffer allocPinned(size_t bytes);
    void uploadPinnedAsync(const PinnedBuffer& src, size_t srcOffset, const GpuTensor& dst, size_t byteCount, bool onCopyStream = false);
    void downloadToPinnedAsync(const GpuTensor& src, const PinnedBuffer& dst, size_t dstOffset, size_t byteCount, bool onCopyStream = false);
    GpuEvent createEvent();
    void recordCompute(const GpuEvent& ev);
    void recordCopy(const GpuEvent& ev);
    void computeWaitCopy(const GpuEvent& ev);
    void copyWaitCompute(const GpuEvent& ev);
    void waitEvent(const GpuEvent& ev);
    void synchronizeCopy();

    // Isolated-arena CUDA Graph capture & replay (zero driver launch overhead).
    // Returns an empty GpuGraph if capture cannot fit in arena or hits a non-capturable op.
    GpuGraph captureGraph(const GpuTensor& arena, const std::function<void()>& recordFn);
    void launchGraph(const GpuGraph& graph);
    bool isCapturing() const;

    enum class PointerLocation { Host, SameDevice, OtherDevice };

    void launch(std::string_view module, std::string_view kernel, size_t gridX, size_t gridY, size_t gridZ,
                unsigned threads, unsigned sharedBytes, std::span<const KernelArg> args);
    PointerLocation classifyPointer(uint64_t ptr) const;
    bool isDevicePointerOnDevice(uint64_t devPtr) const;
    void copyDeviceToHost(uint64_t srcDevPtr, std::span<std::byte> dstHost);
    void copyHostToDevice(std::span<const std::byte> srcHost, uint64_t dstDevPtr);
    void synchronize();
    void refreshMemoryBudget();
    void releaseUnusedMemory();
    void setMemoryLimit(size_t memoryLimit);
    void setRetainSlabs(bool retain);
    void setAbortProbe(std::function<bool()> probe);
    std::string deviceName() const;
    unsigned smCount() const;
    unsigned maxSharedOptIn() const;
    size_t totalVramBytes() const;
    size_t allocatedBytes() const;
    size_t peakBytes() const;
    size_t liveBytes() const;
    size_t peakLiveBytes() const;
    size_t memoryBudget() const;
    size_t availableBytes() const;
private:
    explicit GpuContext(size_t memoryLimit);
    struct Impl;
    std::unique_ptr<Impl> impl_;
    void recycle(uint64_t pointer, size_t bytes, bool weightPool);
};
}

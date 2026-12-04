#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <cuda.h>
#include "GpuContext.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Image/Image.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace ckn {
namespace {
template<class T> T symbol(HMODULE module, const char* name) {
    auto address = GetProcAddress(module, name);
    if (!address) throw std::runtime_error(std::string("NVIDIA driver export is missing: ") + name);
    return reinterpret_cast<T>(address);
}

struct Driver {
    HMODULE module = nullptr;
    #define CUDA_FUNCTION(name) decltype(&name) name##Fn = nullptr;
    CUDA_FUNCTION(cuInit) CUDA_FUNCTION(cuDeviceGet) CUDA_FUNCTION(cuDeviceGetName) CUDA_FUNCTION(cuDeviceGetAttribute)
    CUDA_FUNCTION(cuDevicePrimaryCtxRetain) CUDA_FUNCTION(cuDevicePrimaryCtxRelease) CUDA_FUNCTION(cuCtxPushCurrent) CUDA_FUNCTION(cuCtxPopCurrent)
    CUDA_FUNCTION(cuStreamCreate) CUDA_FUNCTION(cuStreamDestroy) CUDA_FUNCTION(cuStreamSynchronize) CUDA_FUNCTION(cuStreamWaitEvent)
    CUDA_FUNCTION(cuStreamBeginCapture) CUDA_FUNCTION(cuStreamEndCapture)
    CUDA_FUNCTION(cuGraphInstantiate) CUDA_FUNCTION(cuGraphLaunch) CUDA_FUNCTION(cuGraphDestroy) CUDA_FUNCTION(cuGraphExecDestroy)
    CUDA_FUNCTION(cuEventCreate) CUDA_FUNCTION(cuEventDestroy) CUDA_FUNCTION(cuEventRecord) CUDA_FUNCTION(cuEventSynchronize)
    CUDA_FUNCTION(cuModuleLoadData) CUDA_FUNCTION(cuModuleUnload) CUDA_FUNCTION(cuModuleGetFunction) CUDA_FUNCTION(cuFuncSetAttribute)
    CUDA_FUNCTION(cuLaunchKernel) CUDA_FUNCTION(cuMemAlloc) CUDA_FUNCTION(cuMemFree) CUDA_FUNCTION(cuMemGetInfo)
    CUDA_FUNCTION(cuMemHostAlloc) CUDA_FUNCTION(cuMemFreeHost)
    CUDA_FUNCTION(cuMemcpyHtoD) CUDA_FUNCTION(cuMemcpyDtoH) CUDA_FUNCTION(cuMemcpyHtoDAsync) CUDA_FUNCTION(cuMemcpyDtoHAsync)
    CUDA_FUNCTION(cuMemcpyDtoDAsync) CUDA_FUNCTION(cuMemsetD8Async) CUDA_FUNCTION(cuPointerGetAttribute)
    CUDA_FUNCTION(cuGetErrorString)
    #undef CUDA_FUNCTION
    void load() {
        module = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) throw std::runtime_error("The installed NVIDIA driver could not be loaded");
        #define STRING_IMPL(x) #x
        #define STRING(x) STRING_IMPL(x)
        #define LOAD(name) name##Fn = symbol<decltype(&name)>(module, STRING(name));
        LOAD(cuInit) LOAD(cuDeviceGet) LOAD(cuDeviceGetName) LOAD(cuDeviceGetAttribute)
        LOAD(cuDevicePrimaryCtxRetain) LOAD(cuDevicePrimaryCtxRelease) LOAD(cuCtxPushCurrent) LOAD(cuCtxPopCurrent)
        LOAD(cuStreamCreate) LOAD(cuStreamDestroy) LOAD(cuStreamSynchronize) LOAD(cuStreamWaitEvent)
        LOAD(cuStreamBeginCapture) LOAD(cuStreamEndCapture)
        LOAD(cuGraphInstantiate) LOAD(cuGraphLaunch) LOAD(cuGraphDestroy) LOAD(cuGraphExecDestroy)
        LOAD(cuEventCreate) LOAD(cuEventDestroy) LOAD(cuEventRecord) LOAD(cuEventSynchronize)
        LOAD(cuModuleLoadData) LOAD(cuModuleUnload) LOAD(cuModuleGetFunction) LOAD(cuFuncSetAttribute)
        LOAD(cuLaunchKernel) LOAD(cuMemAlloc) LOAD(cuMemFree) LOAD(cuMemGetInfo)
        LOAD(cuMemHostAlloc) LOAD(cuMemFreeHost)
        LOAD(cuMemcpyHtoD) LOAD(cuMemcpyDtoH) LOAD(cuMemcpyHtoDAsync) LOAD(cuMemcpyDtoHAsync)
        LOAD(cuMemcpyDtoDAsync) LOAD(cuMemsetD8Async) LOAD(cuPointerGetAttribute)
        LOAD(cuGetErrorString)
        #undef LOAD
        #undef STRING
        #undef STRING_IMPL
    }
    ~Driver() { if (module) FreeLibrary(module); }
    void check(CUresult status, const char* operation) const {
        if (status == CUDA_SUCCESS) return;
        const char* reason = nullptr; cuGetErrorStringFn(status, &reason);
        if (status == CUDA_ERROR_OUT_OF_MEMORY)
            throw GpuMemoryError(std::string(operation) + ": GPU memory exhausted");
        throw std::runtime_error(std::string(operation) + ": " + (reason ? reason : "NVIDIA driver error"));
    }
};

thread_local CUcontext tlsActiveContext = nullptr;
thread_local int tlsContextDepth = 0;

struct CurrentContext {
    Driver& driver;
    bool pushed = false;
    CUcontext prev = nullptr;
    int prevDepth = 0;
    CurrentContext(Driver& d, CUcontext context) : driver(d) {
        if (tlsActiveContext == context && tlsContextDepth > 0) {
            ++tlsContextDepth;
            return;
        }
        driver.check(driver.cuCtxPushCurrentFn(context), "Select GPU context");
        pushed = true;
        prev = tlsActiveContext;
        prevDepth = tlsContextDepth;
        tlsActiveContext = context;
        tlsContextDepth = 1;
    }
    ~CurrentContext() {
        if (pushed) {
            CUcontext old = nullptr;
            driver.cuCtxPopCurrentFn(&old);
            tlsActiveContext = prev;
            tlsContextDepth = prevDepth;
        } else {
            --tlsContextDepth;
        }
    }
};

int resourceAnchor;
const void* kernelResource(int number) {
    HMODULE module = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<const wchar_t*>(&resourceAnchor), &module);
    HRSRC resource = FindResourceW(module, MAKEINTRESOURCEW(number), RT_RCDATA);
    if (!resource) throw std::runtime_error("An embedded GPU kernel is missing");
    HGLOBAL loaded = LoadResource(module, resource);
    const auto image = LockResource(loaded);
    if (!image || SizeofResource(module, resource) < 4) throw std::runtime_error("Cannot read embedded GPU kernel");
    return image;
}

struct Slab {
    CUdeviceptr base = 0;
    size_t size = 0;
    size_t freeBytes = 0;
};

struct FreeInterval {
    size_t size = 0;
    CUdeviceptr slabBase = 0;
};

struct MemoryPool {
    std::map<CUdeviceptr, Slab> slabs;
    std::map<CUdeviceptr, FreeInterval> freeByAddr;
    std::multimap<size_t, CUdeviceptr> freeBySize;

    void clear() {
        slabs.clear();
        freeByAddr.clear();
        freeBySize.clear();
    }

    void eraseBySize(size_t size, CUdeviceptr addr) {
        auto [lo, hi] = freeBySize.equal_range(size);
        for (auto it = lo; it != hi; ++it) {
            if (it->second == addr) {
                freeBySize.erase(it);
                return;
            }
        }
    }

    bool tryAllocate(size_t bytes, CUdeviceptr& out) {
        auto it = freeBySize.lower_bound(bytes);
        if (it == freeBySize.end()) return false;
        const size_t blockSize = it->first;
        const CUdeviceptr addr = it->second;
        freeBySize.erase(it);
        auto addrIt = freeByAddr.find(addr);
        const CUdeviceptr slabBase = addrIt->second.slabBase;
        freeByAddr.erase(addrIt);
        if (blockSize > bytes) {
            const CUdeviceptr remAddr = addr + bytes;
            const size_t remSize = blockSize - bytes;
            freeByAddr.emplace(remAddr, FreeInterval{remSize, slabBase});
            freeBySize.emplace(remSize, remAddr);
        }
        slabs.at(slabBase).freeBytes -= bytes;
        out = addr;
        return true;
    }

    void addSlab(CUdeviceptr base, size_t slabSize, size_t takeBytes) {
        slabs.emplace(base, Slab{base, slabSize, slabSize - takeBytes});
        if (slabSize > takeBytes) {
            const CUdeviceptr remAddr = base + takeBytes;
            const size_t remSize = slabSize - takeBytes;
            freeByAddr.emplace(remAddr, FreeInterval{remSize, base});
            freeBySize.emplace(remSize, remAddr);
        }
    }

    void release(CUdeviceptr addr, size_t bytes) {
        auto slabIt = slabs.upper_bound(addr);
        if (slabIt == slabs.begin()) return;
        --slabIt;
        const CUdeviceptr slabBase = slabIt->first;
        CUdeviceptr mergedAddr = addr;
        size_t mergedSize = bytes;

        auto next = freeByAddr.lower_bound(addr + bytes);
        if (next != freeByAddr.end() && next->first == addr + bytes && next->second.slabBase == slabBase) {
            eraseBySize(next->second.size, next->first);
            mergedSize += next->second.size;
            next = freeByAddr.erase(next);
        }
        if (next != freeByAddr.begin()) {
            auto prev = std::prev(next);
            if (prev->second.slabBase == slabBase && prev->first + prev->second.size == mergedAddr) {
                eraseBySize(prev->second.size, prev->first);
                mergedAddr = prev->first;
                mergedSize += prev->second.size;
                freeByAddr.erase(prev);
            }
        }
        freeByAddr.emplace(mergedAddr, FreeInterval{mergedSize, slabBase});
        freeBySize.emplace(mergedSize, mergedAddr);
        slabIt->second.freeBytes += bytes;
    }

    bool hasEmptySlab() const {
        for (const auto& [base, slab] : slabs) {
            if (slab.freeBytes == slab.size) return true;
        }
        return false;
    }

    std::vector<std::pair<CUdeviceptr, size_t>> detachEmptySlabs(size_t maxBytesToFree) {
        std::vector<std::pair<CUdeviceptr, size_t>> candidates;
        for (const auto& [base, slab] : slabs) {
            if (slab.freeBytes == slab.size) candidates.emplace_back(base, slab.size);
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::vector<std::pair<CUdeviceptr, size_t>> detached;
        size_t freed = 0;
        for (const auto& [base, size] : candidates) {
            if (maxBytesToFree && freed >= maxBytesToFree) break;
            eraseBySize(size, base);
            freeByAddr.erase(base);
            slabs.erase(base);
            detached.emplace_back(base, size);
            freed += size;
        }
        return detached;
    }

    std::vector<CUdeviceptr> allSlabBases() const {
        std::vector<CUdeviceptr> out;
        out.reserve(slabs.size());
        for (const auto& [base, slab] : slabs) out.push_back(base);
        return out;
    }
};

struct CachedKernel {
    CUfunction fn = nullptr;
    unsigned maxShared = 49152;
};

struct StagingSlot {
    void* ptr = nullptr;
    size_t capacity = 0;
    CUevent done = nullptr;
};

struct CaptureAbort : std::exception {};

} // namespace

size_t scalarBytes(ScalarType type) { return type == ScalarType::Bfloat16 || type == ScalarType::Float16 ? 2 : 4; }
size_t elementCount(std::span<const size_t> shape) {
    size_t count = 1;
    for (size_t dimension : shape) {
        if (!dimension || dimension > SIZE_MAX / count) throw std::invalid_argument("Invalid GPU tensor shape");
        count *= dimension;
    }
    return count;
}
GpuTensor GpuTensor::at(size_t firstElement, Shape dimensions) const {
    size_t n = elementCount(dimensions);
    if (firstElement > count() || n > count() - firstElement) throw std::out_of_range("GPU tensor view exceeds its allocation");
    return {std::move(dimensions), type, storage, address + firstElement * scalarBytes(type)};
}
GpuTensor GpuTensor::atByte(size_t byteOffset, Shape dimensions, ScalarType elementType) const {
    const size_t elemBytes = scalarBytes(elementType);
    const size_t n = elementCount(dimensions);
    if (byteOffset % elemBytes != 0 || n > SIZE_MAX / elemBytes) throw std::invalid_argument("Invalid GPU byte view");
    const size_t spanBytes = n * elemBytes;
    if (byteOffset > bytes() || spanBytes > bytes() - byteOffset) throw std::out_of_range("GPU tensor byte view exceeds its allocation");
    return {std::move(dimensions), elementType, storage, address + byteOffset};
}
GpuTensor GpuTensor::reshape(Shape dimensions) const {
    if (elementCount(dimensions) != count()) throw std::invalid_argument("GPU tensor reshape changes element count");
    return at(0, std::move(dimensions));
}
GpuTensor GpuTensor::rows(size_t firstRow, size_t rowCount) const {
    if (shape.empty() || !rowCount || firstRow > shape[0] || rowCount > shape[0] - firstRow) throw std::out_of_range("GPU tensor row range");
    Shape dimensions = shape; dimensions[0] = rowCount;
    return at(firstRow * count() / shape[0], std::move(dimensions));
}
KernelArg KernelArg::buffer(uint64_t pointer, size_t length) { return {Kind::Buffer, pointer, uint64_t(length), 0}; }
KernelArg KernelArg::tensor(const GpuTensor& tensor) { return buffer(tensor.address, tensor.count()); }
KernelArg KernelArg::integer(size_t value) {
    if (value > UINT32_MAX) throw std::overflow_error("GPU kernel scalar exceeds uint32");
    return {Kind::Integer, 0, 0, uint32_t(value)};
}
KernelArg KernelArg::real(float value) { return {Kind::Real, 0, 0, std::bit_cast<uint32_t>(value)}; }

struct GpuContext::Impl {
    Driver driver;
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    CUstream copyStream = nullptr;
    std::string deviceLabel;
    unsigned multiprocessors = 0;
    unsigned maxOptInShared = 49152;
    std::map<std::string, CUmodule, std::less<>> modules;
    std::map<std::string, std::map<std::string, CachedKernel, std::less<>>, std::less<>> functions;
    MemoryPool scratchPool;
    MemoryPool weightPool;
    // Isolated capture arena state (active only during captureGraph).
    bool capturing = false;
    bool retainSlabs = false;
    std::shared_ptr<MemoryPool> capturePool;
    size_t captureLive = 0, capturePeak = 0, captureCapacity = 0;
    std::array<StagingSlot, 2> staging{};
    size_t stagingCursor = 0;
    bool pinnedDisabled = false;
    size_t allocated = 0, peak = 0, live = 0, peakLive = 0, budget = 0, limit = 0, totalMemory = 0;
    mutable std::mutex mutex;
    std::function<bool()> abort;

    void updateBudget() {
        size_t available = 0, total = 0;
        driver.check(driver.cuMemGetInfoFn(&available, &total), "Read GPU memory");
        totalMemory = total;
        const size_t reserve = std::clamp(total / 12, size_t(384) << 20, size_t(1) << 30);
        const size_t accessible = std::min(total, available + allocated);
        budget = accessible > reserve ? accessible - reserve : 0;
        if (limit) budget = std::min(budget, limit);
    }

    void trimEmpty(size_t targetAllocated) {
        if (allocated <= targetAllocated) return;
        if (!scratchPool.hasEmptySlab() && !weightPool.hasEmptySlab()) return;
        driver.check(driver.cuStreamSynchronizeFn(stream), "Wait before releasing GPU slabs");
        if (copyStream) driver.check(driver.cuStreamSynchronizeFn(copyStream), "Wait copy stream before releasing GPU slabs");
        const size_t need = allocated - targetAllocated;
        auto freed = scratchPool.detachEmptySlabs(need);
        for (const auto& [base, sz] : freed) {
            driver.check(driver.cuMemFreeFn(base), "Release unused GPU scratch slab");
            allocated -= sz;
        }
        if (allocated > targetAllocated) {
            auto wfreed = weightPool.detachEmptySlabs(allocated - targetAllocated);
            for (const auto& [base, sz] : wfreed) {
                driver.check(driver.cuMemFreeFn(base), "Release unused GPU weight slab");
                allocated -= sz;
            }
        }
    }

    bool ensureStaging(size_t wantedBytes) {
        if (pinnedDisabled) return false;
        const size_t cap = std::clamp(wantedBytes, size_t(2) << 20, size_t(32) << 20);
        for (auto& slot : staging) {
            if (slot.capacity >= cap) continue;
            if (slot.done) driver.cuEventSynchronizeFn(slot.done);
            if (slot.ptr) {
                driver.cuMemFreeHostFn(slot.ptr);
                slot.ptr = nullptr;
                slot.capacity = 0;
            }
            if (driver.cuMemHostAllocFn(&slot.ptr, cap, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
                pinnedDisabled = true;
                return false;
            }
            slot.capacity = cap;
            if (!slot.done) {
                driver.check(driver.cuEventCreateFn(&slot.done, CU_EVENT_DISABLE_TIMING), "Create staging event");
            }
        }
        return true;
    }

    CachedKernel& resolveKernel(std::string_view module, std::string_view kernel) {
        auto modIt = functions.find(module);
        if (modIt == functions.end()) {
            auto loaded = modules.find(module);
            if (loaded == modules.end()) throw std::runtime_error("Unknown embedded kernel module: " + std::string(module));
            modIt = functions.emplace(std::string(module), std::map<std::string, CachedKernel, std::less<>>{}).first;
        }
        auto& table = modIt->second;
        auto fnIt = table.find(kernel);
        if (fnIt != table.end()) return fnIt->second;
        auto loaded = modules.find(module);
        if (loaded == modules.end()) throw std::runtime_error("Unknown embedded kernel module: " + std::string(module));
        CUfunction fn = nullptr;
        std::string name(kernel);
        driver.check(driver.cuModuleGetFunctionFn(&fn, loaded->second, name.c_str()), name.c_str());
        return table.emplace(std::move(name), CachedKernel{fn, 49152}).first->second;
    }

    void initialize(size_t memoryLimit) {
        limit = memoryLimit;
        driver.load();
        driver.check(driver.cuInitFn(0), "Initialize NVIDIA driver");
        driver.check(driver.cuDeviceGetFn(&device, 0), "Select NVIDIA GPU");
        char text[256]{};
        driver.check(driver.cuDeviceGetNameFn(text, sizeof(text), device), "Read GPU name");
        deviceLabel = text;
        int major = 0, sm = 0, optShared = 49152;
        driver.check(driver.cuDeviceGetAttributeFn(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "Read GPU architecture");
        if (major != 8 && major != 12)
            throw std::runtime_error("CorridorKey Native requires an NVIDIA GPU with CUDA architecture 8.x or 12.x");
        if (driver.cuDeviceGetAttributeFn(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) == CUDA_SUCCESS && sm > 0)
            multiprocessors = unsigned(sm);
        if (driver.cuDeviceGetAttributeFn(&optShared, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device) == CUDA_SUCCESS && optShared > 49152)
            maxOptInShared = unsigned(optShared);
        const int resourceOffset = major == 8 ? 10 : 0;
        driver.check(driver.cuDevicePrimaryCtxRetainFn(&context, device), "Retain GPU context");
        CurrentContext current(driver, context);
        driver.check(driver.cuStreamCreateFn(&stream, CU_STREAM_NON_BLOCKING), "Create GPU compute stream");
        driver.check(driver.cuStreamCreateFn(&copyStream, CU_STREAM_NON_BLOCKING), "Create GPU copy stream");
        updateBudget();
        const std::pair<const char*, int> resources[]{
            {"ck_ops", 501}, {"ck_glue", 502}, {"ck_gemm", 503}, {"ck_dw", 504},
            {"ck_attn", 505}, {"pixels", 506}, {"flash_attn", 507}};
        for (const auto& [name, id] : resources) {
            CUmodule module = nullptr;
            driver.check(driver.cuModuleLoadDataFn(&module, kernelResource(id + resourceOffset)), name);
            modules.emplace(name, module);
        }
    }

    ~Impl() {
        if (!context) return;
        try {
            CurrentContext current(driver, context);
            if (stream) driver.cuStreamSynchronizeFn(stream);
            if (copyStream) driver.cuStreamSynchronizeFn(copyStream);
            for (auto& slot : staging) {
                if (slot.done) driver.cuEventDestroyFn(slot.done);
                if (slot.ptr) driver.cuMemFreeHostFn(slot.ptr);
            }
            for (CUdeviceptr base : scratchPool.allSlabBases()) driver.cuMemFreeFn(base);
            for (CUdeviceptr base : weightPool.allSlabBases()) driver.cuMemFreeFn(base);
            for (const auto& [name, module] : modules) driver.cuModuleUnloadFn(module);
            if (copyStream) driver.cuStreamDestroyFn(copyStream);
            if (stream) driver.cuStreamDestroyFn(stream);
        } catch (...) {}
        driver.cuDevicePrimaryCtxReleaseFn(device);
    }
};

GpuContext::ContextScope::ContextScope(GpuContext& gpu) : gpu_(&gpu) {
    auto& state = *gpu_->impl_;
    if (tlsActiveContext == state.context && tlsContextDepth > 0) {
        ++tlsContextDepth;
        return;
    }
    state.driver.check(state.driver.cuCtxPushCurrentFn(state.context), "Select GPU context");
    pushed_ = true;
    prev_ = tlsActiveContext;
    prevDepth_ = tlsContextDepth;
    tlsActiveContext = state.context;
    tlsContextDepth = 1;
}

GpuContext::ContextScope::~ContextScope() {
    if (!gpu_) return;
    if (pushed_) {
        CUcontext old = nullptr;
        gpu_->impl_->driver.cuCtxPopCurrentFn(&old);
        tlsActiveContext = static_cast<CUcontext>(prev_);
        tlsContextDepth = prevDepth_;
    } else {
        --tlsContextDepth;
    }
}

GpuContext::GpuContext(size_t memoryLimit) : impl_(std::make_unique<Impl>()) { impl_->initialize(memoryLimit); }
std::shared_ptr<GpuContext> GpuContext::open(size_t memoryLimit) { return std::shared_ptr<GpuContext>(new GpuContext(memoryLimit)); }
GpuContext::~GpuContext() = default;

GpuTensor GpuContext::emptyRaw(size_t rawBytes, bool weightPoolFlag) {
    if (!impl_->capturing && impl_->abort && impl_->abort()) throw std::runtime_error("Render cancelled");
    if (!rawBytes || rawBytes > SIZE_MAX - 255) throw std::overflow_error("GPU tensor allocation overflow");
    const size_t bytes = (rawBytes + 255) / 256 * 256;
    auto& state = *impl_;

    // During CUDA Graph capture, route scratch allocations strictly into the private capture arena
    // so captured kernel addresses can never alias external caches or trigger cuMemAlloc.
    if (state.capturing) {
        if (weightPoolFlag) throw CaptureAbort();
        CUdeviceptr pointer = 0;
        std::unique_lock lock(state.mutex);
        if (!state.capturePool->tryAllocate(bytes, pointer)) throw CaptureAbort();
        state.captureLive += bytes;
        state.capturePeak = std::max(state.capturePeak, state.captureLive);
        auto capPool = state.capturePool;
        auto owner = shared_from_this();
        lock.unlock();
        auto storage = std::shared_ptr<void>(reinterpret_cast<void*>(uintptr_t(pointer)),
            [owner, capPool, bytes](void* p) {
                std::lock_guard g(owner->impl_->mutex);
                capPool->release(CUdeviceptr(uintptr_t(p)), bytes);
                if (owner->impl_->capturePool == capPool && owner->impl_->captureLive >= bytes)
                    owner->impl_->captureLive -= bytes;
            });
        return {{bytes / 4}, ScalarType::Int32, std::move(storage), uint64_t(pointer)};
    }

    CUdeviceptr pointer = 0;
    std::unique_lock lock(state.mutex);
    CurrentContext current(state.driver, state.context);
    if (bytes > state.budget || state.live > state.budget - bytes)
        throw GpuMemoryError("GPU memory budget reached");

    auto& pool = weightPoolFlag ? state.weightPool : state.scratchPool;
    if (!pool.tryAllocate(bytes, pointer)) {
        const size_t headroom = state.budget > state.allocated ? state.budget - state.allocated : 0;
        const size_t minSlab = weightPoolFlag
            ? (state.budget >= (size_t(4) << 30) ? (size_t(32) << 20) : (size_t(16) << 20))
            : (state.retainSlabs && state.budget >= (size_t(8) << 30) ? (size_t(256) << 20)
                : (state.budget >= (size_t(6) << 30) ? (size_t(128) << 20) : (size_t(48) << 20)));
        size_t slabSize = bytes;
        if (bytes < minSlab && headroom >= minSlab) {
            slabSize = minSlab;
        } else if (bytes < minSlab && headroom > bytes) {
            slabSize = (headroom / (size_t(4) << 20)) * (size_t(4) << 20);
            if (slabSize < bytes) slabSize = bytes;
        }

        if (slabSize > state.budget || state.allocated > state.budget - slabSize) {
            slabSize = bytes;
            state.trimEmpty(state.budget - bytes);
        }
        if (state.allocated > state.budget - bytes) {
            throw GpuMemoryError("GPU memory budget reached");
        }

        auto status = state.driver.cuMemAllocFn(&pointer, slabSize);
        if (status == CUDA_ERROR_OUT_OF_MEMORY) {
            state.trimEmpty(0);
            slabSize = bytes;
            status = state.driver.cuMemAllocFn(&pointer, slabSize);
        }
        state.driver.check(status, "Allocate GPU slab");
        pool.addSlab(pointer, slabSize, bytes);
        state.allocated += slabSize;
        state.peak = std::max(state.peak, state.allocated);
    }
    state.live += bytes;
    state.peakLive = std::max(state.peakLive, state.live);
    lock.unlock();
    auto owner = shared_from_this();
    auto storage = std::shared_ptr<void>(reinterpret_cast<void*>(uintptr_t(pointer)),
        [owner, bytes, weightPoolFlag](void* p) { owner->recycle(uint64_t(uintptr_t(p)), bytes, weightPoolFlag); });
    return {{bytes / 4}, ScalarType::Int32, std::move(storage), uint64_t(pointer)};
}

GpuTensor GpuContext::empty(Shape shape, ScalarType type) {
    const size_t elements = elementCount(shape), elementBytes = scalarBytes(type);
    if (elements > (SIZE_MAX - 255) / elementBytes) throw std::overflow_error("GPU tensor allocation overflow");
    auto raw = emptyRaw(elements * elementBytes, false);
    return {std::move(shape), type, std::move(raw.storage), raw.address};
}

GpuTensor GpuContext::emptyWeight(Shape shape, ScalarType type) {
    const size_t elements = elementCount(shape), elementBytes = scalarBytes(type);
    if (elements > (SIZE_MAX - 255) / elementBytes) throw std::overflow_error("GPU tensor allocation overflow");
    auto raw = emptyRaw(elements * elementBytes, true);
    return {std::move(shape), type, std::move(raw.storage), raw.address};
}

void GpuContext::recycle(uint64_t pointer, size_t bytes, bool weightPoolFlag) {
    std::lock_guard lock(impl_->mutex);
    auto& pool = weightPoolFlag ? impl_->weightPool : impl_->scratchPool;
    pool.release(CUdeviceptr(pointer), bytes);
    impl_->live -= bytes;
}

GpuTensor GpuContext::zeros(Shape shape, ScalarType type) {
    auto tensor = empty(std::move(shape), type);
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuMemsetD8AsyncFn(tensor.address, 0, tensor.bytes(), state.stream), "Clear GPU tensor");
    return tensor;
}

GpuTensor GpuContext::uploadBytes(std::span<const std::byte> bytes, Shape shape, ScalarType type, bool weightPoolFlag) {
    if (impl_->capturing) throw CaptureAbort();
    auto tensor = weightPoolFlag ? emptyWeight(std::move(shape), type) : empty(std::move(shape), type);
    if (bytes.size() != tensor.bytes()) throw std::invalid_argument("GPU upload size mismatch");
    if (bytes.empty()) return tensor;
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    if (state.ensureStaging(bytes.size())) {
        auto copyChunk = [](void* dst, const void* src, size_t n) {
            if (n >= (size_t(4) << 20)) {
                auto* d = static_cast<std::byte*>(dst);
                const auto* s = static_cast<const std::byte*>(src);
                parallelFor(n, size_t(2) << 20, [&](size_t b, size_t e) { std::memcpy(d + b, s + b, e - b); });
            } else {
                std::memcpy(dst, src, n);
            }
        };
        size_t offset = 0;
        while (offset < bytes.size()) {
            auto& slot = state.staging[state.stagingCursor++ & 1];
            const size_t chunk = std::min(slot.capacity, bytes.size() - offset);
            state.driver.check(state.driver.cuEventSynchronizeFn(slot.done), "Wait staging slot");
            copyChunk(slot.ptr, bytes.data() + offset, chunk);
            state.driver.check(state.driver.cuMemcpyHtoDAsyncFn(tensor.address + offset, slot.ptr, chunk, state.stream), "Async upload GPU tensor");
            state.driver.check(state.driver.cuEventRecordFn(slot.done, state.stream), "Record staging upload");
            offset += chunk;
        }
    } else {
        state.driver.check(state.driver.cuStreamSynchronizeFn(state.stream), "Wait before host upload");
        state.driver.check(state.driver.cuMemcpyHtoDFn(tensor.address, bytes.data(), bytes.size()), "Upload GPU tensor");
    }
    return tensor;
}

GpuTensor GpuContext::upload(std::span<const float> values, Shape shape, ScalarType type, bool weightPoolFlag) {
    if (impl_->capturing) throw CaptureAbort();
    if (values.size() != elementCount(shape)) throw std::invalid_argument("GPU float upload size mismatch");
    if (type == ScalarType::Float32) return uploadBytes(std::as_bytes(values), std::move(shape), type, weightPoolFlag);
    if (type != ScalarType::Bfloat16 && type != ScalarType::Float16) throw std::invalid_argument("GPU float upload dtype");

    auto tensor = weightPoolFlag ? emptyWeight(std::move(shape), type) : empty(std::move(shape), type);
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    const size_t totalBytes = values.size() * 2;
    if (state.ensureStaging(totalBytes)) {
        size_t elemOffset = 0;
        while (elemOffset < values.size()) {
            auto& slot = state.staging[state.stagingCursor++ & 1];
            const size_t chunkElems = std::min(slot.capacity / 2, values.size() - elemOffset);
            state.driver.check(state.driver.cuEventSynchronizeFn(slot.done), "Wait staging slot");
            auto* dst = static_cast<uint16_t*>(slot.ptr);
            const float* src = values.data() + elemOffset;
            if (type == ScalarType::Bfloat16) {
                parallelFor(chunkElems, 65536, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) {
                        uint32_t bits = std::bit_cast<uint32_t>(src[i]);
                        bits += 0x7fffu + ((bits >> 16) & 1u);
                        dst[i] = uint16_t(bits >> 16);
                    }
                });
            } else {
                parallelFor(chunkElems, 65536, [&](size_t b, size_t e) {
                    for (size_t i = b; i < e; ++i) dst[i] = toHalf(src[i]);
                });
            }
            state.driver.check(state.driver.cuMemcpyHtoDAsyncFn(tensor.address + elemOffset * 2, slot.ptr, chunkElems * 2, state.stream), "Async upload half GPU tensor");
            state.driver.check(state.driver.cuEventRecordFn(slot.done, state.stream), "Record staging upload");
            elemOffset += chunkElems;
        }
        return tensor;
    }

    std::vector<uint16_t> half(values.size());
    parallelFor(values.size(), 65536, [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            uint32_t bits = std::bit_cast<uint32_t>(values[i]);
            half[i] = type == ScalarType::Float16 ? toHalf(values[i])
                : uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
    });
    state.driver.check(state.driver.cuStreamSynchronizeFn(state.stream), "Wait before host upload");
    state.driver.check(state.driver.cuMemcpyHtoDFn(tensor.address, half.data(), half.size() * 2), "Upload half GPU tensor");
    return tensor;
}

void GpuContext::downloadBytes(const GpuTensor& tensor, std::span<std::byte> output) {
    if (impl_->capturing) throw CaptureAbort();
    if (output.size() != tensor.bytes()) throw std::invalid_argument("GPU output size mismatch");
    if (output.empty()) return;
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    if (state.ensureStaging(output.size())) {
        auto copyChunk = [](void* dst, const void* src, size_t n) {
            if (n >= (size_t(4) << 20)) {
                auto* d = static_cast<std::byte*>(dst);
                const auto* s = static_cast<const std::byte*>(src);
                parallelFor(n, size_t(2) << 20, [&](size_t b, size_t e) { std::memcpy(d + b, s + b, e - b); });
            } else {
                std::memcpy(dst, src, n);
            }
        };
        const size_t maxChunk = std::min(state.staging[0].capacity, state.staging[1].capacity);
        const size_t totalChunks = (output.size() + maxChunk - 1) / maxChunk;
        struct Pending { size_t slot = 0; size_t offset = 0; size_t bytes = 0; };
        std::array<Pending, 2> pending{};
        size_t queued = 0;
        for (size_t c = 0; c < totalChunks; ++c) {
            const size_t slotIdx = state.stagingCursor++ & 1;
            auto& slot = state.staging[slotIdx];
            if (queued >= 2) {
                const auto& prev = pending[c & 1];
                state.driver.check(state.driver.cuEventSynchronizeFn(state.staging[prev.slot].done), "Wait staging download");
                copyChunk(output.data() + prev.offset, state.staging[prev.slot].ptr, prev.bytes);
            } else {
                state.driver.check(state.driver.cuEventSynchronizeFn(slot.done), "Wait staging slot");
            }
            const size_t offset = c * maxChunk;
            const size_t chunk = std::min(maxChunk, output.size() - offset);
            state.driver.check(state.driver.cuMemcpyDtoHAsyncFn(slot.ptr, tensor.address + offset, chunk, state.stream), "Async download GPU tensor");
            state.driver.check(state.driver.cuEventRecordFn(slot.done, state.stream), "Record staging download");
            pending[c & 1] = {slotIdx, offset, chunk};
            ++queued;
        }
        const size_t drainStart = totalChunks > 1 ? totalChunks - 2 : 0;
        for (size_t c = drainStart; c < totalChunks; ++c) {
            const auto& prev = pending[c & 1];
            state.driver.check(state.driver.cuEventSynchronizeFn(state.staging[prev.slot].done), "Wait staging download");
            copyChunk(output.data() + prev.offset, state.staging[prev.slot].ptr, prev.bytes);
        }
    } else {
        state.driver.check(state.driver.cuStreamSynchronizeFn(state.stream), "Wait for GPU output");
        state.driver.check(state.driver.cuMemcpyDtoHFn(output.data(), tensor.address, output.size()), "Download GPU tensor");
    }
}

std::vector<float> GpuContext::download(const GpuTensor& tensor) {
    std::vector<float> values(tensor.count());
    if (tensor.type == ScalarType::Float32) downloadBytes(tensor, std::as_writable_bytes(std::span(values)));
    else if (tensor.type == ScalarType::Bfloat16 || tensor.type == ScalarType::Float16) {
        std::vector<std::byte> bytes(tensor.bytes());
        downloadBytes(tensor, bytes);
        for (size_t i = 0; i < values.size(); ++i) {
            uint16_t h = 0; std::memcpy(&h, bytes.data() + i * 2, 2);
            values[i] = tensor.type == ScalarType::Float16 ? fromHalf(h) : std::bit_cast<float>(uint32_t(h) << 16);
        }
    } else throw std::invalid_argument("GPU tensor is not floating point");
    return values;
}

void GpuContext::copyInto(const GpuTensor& from, const GpuTensor& to) {
    if (from.bytes() != to.bytes() || from.type != to.type) throw std::invalid_argument("GPU copy geometry mismatch");
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuMemcpyDtoDAsyncFn(to.address, from.address, from.bytes(), state.stream), "Copy GPU tensor");
}
GpuTensor GpuContext::copy(const GpuTensor& tensor) { auto out = empty(tensor.shape, tensor.type); copyInto(tensor, out); return out; }

PinnedBuffer GpuContext::allocPinned(size_t bytes) {
    if (!bytes) return {};
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    void* ptr = nullptr;
    if (!state.pinnedDisabled && state.driver.cuMemHostAllocFn(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS) {
        auto owner = shared_from_this();
        auto storage = std::shared_ptr<void>(ptr, [owner](void* p) {
            if (!p) return;
            auto& s = *owner->impl_;
            CurrentContext guard(s.driver, s.context);
            s.driver.cuMemFreeHostFn(p);
        });
        return {std::move(storage), static_cast<std::byte*>(ptr), bytes, true};
    }
    auto vec = std::make_shared<std::vector<std::byte>>(bytes);
    auto* data = vec->data();
    return {std::move(vec), data, bytes, false};
}

void GpuContext::uploadPinnedAsync(const PinnedBuffer& src, size_t srcOffset, const GpuTensor& dst, size_t byteCount, bool onCopyStream) {
    if (srcOffset > src.size || byteCount > src.size - srcOffset || byteCount > dst.bytes())
        throw std::invalid_argument("Pinned upload range exceeds buffer");
    if (!byteCount) return;
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    CUstream target = onCopyStream ? state.copyStream : state.stream;
    if (src.pinned) {
        state.driver.check(state.driver.cuMemcpyHtoDAsyncFn(dst.address, src.ptr + srcOffset, byteCount, target), "Pinned async upload");
    } else if (!onCopyStream && !state.capturing && state.ensureStaging(byteCount)) {
        size_t off = 0;
        while (off < byteCount) {
            auto& slot = state.staging[state.stagingCursor++ & 1];
            const size_t chunk = std::min(slot.capacity, byteCount - off);
            state.driver.check(state.driver.cuEventSynchronizeFn(slot.done), "Wait staging slot");
            std::memcpy(slot.ptr, src.ptr + srcOffset + off, chunk);
            state.driver.check(state.driver.cuMemcpyHtoDAsyncFn(dst.address + off, slot.ptr, chunk, target), "Staged async upload");
            state.driver.check(state.driver.cuEventRecordFn(slot.done, target), "Record staging");
            off += chunk;
        }
    } else {
        state.driver.check(state.driver.cuMemcpyHtoDAsyncFn(dst.address, src.ptr + srcOffset, byteCount, target), "Host async upload");
    }
}

void GpuContext::downloadToPinnedAsync(const GpuTensor& src, const PinnedBuffer& dst, size_t dstOffset, size_t byteCount, bool onCopyStream) {
    if (dstOffset > dst.size || byteCount > dst.size - dstOffset || byteCount > src.bytes())
        throw std::invalid_argument("Pinned download range exceeds buffer");
    if (!byteCount) return;
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    CUstream target = onCopyStream ? state.copyStream : state.stream;
    state.driver.check(state.driver.cuMemcpyDtoHAsyncFn(dst.ptr + dstOffset, src.address, byteCount, target), "Pinned async download");
}

GpuEvent GpuContext::createEvent() {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    CUevent ev = nullptr;
    state.driver.check(state.driver.cuEventCreateFn(&ev, CU_EVENT_DISABLE_TIMING), "Create GPU event");
    auto owner = shared_from_this();
    auto handle = std::shared_ptr<void>(ev, [owner](void* e) {
        if (!e) return;
        auto& s = *owner->impl_;
        CurrentContext guard(s.driver, s.context);
        s.driver.cuEventDestroyFn(static_cast<CUevent>(e));
    });
    return {std::move(handle)};
}

void GpuContext::recordCompute(const GpuEvent& ev) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuEventRecordFn(static_cast<CUevent>(ev.raw()), state.stream), "Record compute event");
}
void GpuContext::recordCopy(const GpuEvent& ev) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuEventRecordFn(static_cast<CUevent>(ev.raw()), state.copyStream), "Record copy event");
}
void GpuContext::computeWaitCopy(const GpuEvent& ev) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuStreamWaitEventFn(state.stream, static_cast<CUevent>(ev.raw()), 0), "Compute wait copy event");
}
void GpuContext::copyWaitCompute(const GpuEvent& ev) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuStreamWaitEventFn(state.copyStream, static_cast<CUevent>(ev.raw()), 0), "Copy wait compute event");
}
void GpuContext::waitEvent(const GpuEvent& ev) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuEventSynchronizeFn(static_cast<CUevent>(ev.raw())), "Wait GPU event");
}
void GpuContext::synchronizeCopy() {
    auto& s = *impl_;
    CurrentContext current(s.driver, s.context);
    s.driver.check(s.driver.cuStreamSynchronizeFn(s.copyStream), "Synchronize native GPU copy stream");
}

GpuGraph GpuContext::captureGraph(const GpuTensor& arena, const std::function<void()>& recordFn) {
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    auto pool = std::make_shared<MemoryPool>();
    pool->addSlab(CUdeviceptr(arena.address), arena.bytes(), 0);

    {
        std::lock_guard lock(state.mutex);
        state.capturePool = pool;
        state.captureLive = 0;
        state.capturePeak = 0;
        state.captureCapacity = arena.bytes();
        state.capturing = true;
    }

    struct Reset {
        Impl& s;
        ~Reset() {
            std::lock_guard lock(s.mutex);
            s.capturing = false;
            s.capturePool.reset();
            s.captureLive = 0;
            s.captureCapacity = 0;
        }
    } reset{state};

    if (state.driver.cuStreamBeginCaptureFn(state.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS)
        return {};

    bool ok = true;
    try {
        recordFn();
    } catch (const CaptureAbort&) {
        ok = false;
    } catch (...) {
        CUgraph discard = nullptr;
        state.driver.cuStreamEndCaptureFn(state.stream, &discard);
        if (discard) state.driver.cuGraphDestroyFn(discard);
        throw;
    }

    CUgraph graph = nullptr;
    const CUresult endStatus = state.driver.cuStreamEndCaptureFn(state.stream, &graph);
    if (!ok || endStatus != CUDA_SUCCESS || !graph) {
        if (graph) state.driver.cuGraphDestroyFn(graph);
        return {};
    }

    CUgraphExec exec = nullptr;
    const CUresult instStatus = state.driver.cuGraphInstantiateFn(&exec, graph, 0);
    state.driver.cuGraphDestroyFn(graph);
    if (instStatus != CUDA_SUCCESS || !exec) return {};

    auto owner = shared_from_this();
    auto handle = std::shared_ptr<void>(exec, [owner](void* e) {
        if (!e) return;
        auto& s = *owner->impl_;
        CurrentContext guard(s.driver, s.context);
        s.driver.cuGraphExecDestroyFn(static_cast<CUgraphExec>(e));
    });
    return {std::move(handle), state.capturePeak};
}

void GpuContext::launchGraph(const GpuGraph& graph) {
    if (!graph) throw std::invalid_argument("Cannot launch empty GPU graph");
    if (impl_->abort && impl_->abort()) throw std::runtime_error("Render cancelled");
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    state.driver.check(state.driver.cuGraphLaunchFn(static_cast<CUgraphExec>(graph.exec.get()), state.stream), "Launch CUDA graph");
}

bool GpuContext::isCapturing() const { return impl_->capturing; }

void GpuContext::launch(std::string_view module, std::string_view kernel, size_t gx, size_t gy, size_t gz,
                        unsigned threads, unsigned sharedBytes, std::span<const KernelArg> args) {
    if (!impl_->capturing && impl_->abort && impl_->abort()) throw std::runtime_error("Render cancelled");
    if (!gx || !gy || !gz || gx > UINT32_MAX || gy > UINT32_MAX || gz > UINT32_MAX || !threads || threads > 1024)
        throw std::invalid_argument("GPU launch geometry");
    auto& state = *impl_;
    CurrentContext current(state.driver, state.context);
    auto& entry = state.resolveKernel(module, kernel);
    if (sharedBytes > entry.maxShared) {
        state.driver.check(state.driver.cuFuncSetAttributeFn(entry.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(sharedBytes)), "Set GPU shared memory");
        entry.maxShared = sharedBytes;
    }
    void* stackPointers[64];
    std::vector<void*> heapPointers;
    void** ptrs = stackPointers;
    if (args.size() * 2 > 64) {
        heapPointers.resize(args.size() * 2);
        ptrs = heapPointers.data();
    }
    size_t count = 0;
    for (const auto& argument : args) {
        if (argument.kind == KernelArg::Kind::Buffer) {
            ptrs[count++] = const_cast<uint64_t*>(&argument.pointer);
            ptrs[count++] = const_cast<uint64_t*>(&argument.length);
        } else {
            ptrs[count++] = const_cast<uint32_t*>(&argument.scalar);
        }
    }
    state.driver.check(state.driver.cuLaunchKernelFn(entry.fn, unsigned(gx), unsigned(gy), unsigned(gz), threads, 1, 1,
                        sharedBytes, state.stream, ptrs, nullptr), "Launch GPU kernel");
}

GpuContext::PointerLocation GpuContext::classifyPointer(uint64_t ptr) const {
    if (!ptr) return PointerLocation::Host;
    auto& s = *impl_;
    CurrentContext current(s.driver, s.context);
    unsigned memType = 0;
    if (s.driver.cuPointerGetAttributeFn(&memType, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CUdeviceptr(ptr)) != CUDA_SUCCESS)
        return PointerLocation::Host;
    if (memType != CU_MEMORYTYPE_DEVICE) return PointerLocation::Host;
    int ordinal = -1;
    if (s.driver.cuPointerGetAttributeFn(&ordinal, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, CUdeviceptr(ptr)) != CUDA_SUCCESS)
        return PointerLocation::OtherDevice;
    return ordinal == int(s.device) ? PointerLocation::SameDevice : PointerLocation::OtherDevice;
}

bool GpuContext::isDevicePointerOnDevice(uint64_t devPtr) const {
    return classifyPointer(devPtr) == PointerLocation::SameDevice;
}

void GpuContext::copyDeviceToHost(uint64_t srcDevPtr, std::span<std::byte> dstHost) {
    if (dstHost.empty()) return;
    auto& s = *impl_;
    CurrentContext current(s.driver, s.context);
    s.driver.check(s.driver.cuMemcpyDtoHAsyncFn(dstHost.data(), CUdeviceptr(srcDevPtr), dstHost.size(), s.stream), "Copy external GPU memory to host");
    s.driver.check(s.driver.cuStreamSynchronizeFn(s.stream), "Synchronize external GPU copy");
}

void GpuContext::copyHostToDevice(std::span<const std::byte> srcHost, uint64_t dstDevPtr) {
    if (srcHost.empty()) return;
    auto& s = *impl_;
    CurrentContext current(s.driver, s.context);
    s.driver.check(s.driver.cuMemcpyHtoDAsyncFn(CUdeviceptr(dstDevPtr), srcHost.data(), srcHost.size(), s.stream), "Copy host memory to external GPU");
    s.driver.check(s.driver.cuStreamSynchronizeFn(s.stream), "Synchronize external GPU upload");
}

void GpuContext::synchronize() {
    auto& s = *impl_;
    CurrentContext current(s.driver, s.context);
    s.driver.check(s.driver.cuStreamSynchronizeFn(s.stream), "Synchronize native GPU stream");
}
void GpuContext::refreshMemoryBudget() {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    CurrentContext current(state.driver, state.context);
    state.updateBudget();
    if (!state.retainSlabs || state.allocated > state.budget) state.trimEmpty(state.budget);
}
void GpuContext::releaseUnusedMemory() {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    CurrentContext current(state.driver, state.context);
    state.trimEmpty(state.live);
}
void GpuContext::setMemoryLimit(size_t memoryLimit) {
    auto& state = *impl_;
    std::lock_guard lock(state.mutex);
    CurrentContext current(state.driver, state.context);
    state.limit = memoryLimit;
    state.updateBudget();
    if (state.allocated > state.budget) state.trimEmpty(state.budget);
}
void GpuContext::setRetainSlabs(bool retain) {
    std::lock_guard lock(impl_->mutex);
    impl_->retainSlabs = retain;
}
void GpuContext::setAbortProbe(std::function<bool()> probe) { impl_->abort = std::move(probe); }
std::string GpuContext::deviceName() const { return impl_->deviceLabel; }
unsigned GpuContext::smCount() const { return impl_->multiprocessors; }
unsigned GpuContext::maxSharedOptIn() const { return impl_->maxOptInShared; }
size_t GpuContext::totalVramBytes() const { std::lock_guard lock(impl_->mutex); return impl_->totalMemory; }
size_t GpuContext::allocatedBytes() const { std::lock_guard lock(impl_->mutex); return impl_->allocated; }
size_t GpuContext::peakBytes() const { std::lock_guard lock(impl_->mutex); return impl_->peak; }
size_t GpuContext::liveBytes() const { std::lock_guard lock(impl_->mutex); return impl_->live; }
size_t GpuContext::peakLiveBytes() const { std::lock_guard lock(impl_->mutex); return impl_->peakLive; }
size_t GpuContext::memoryBudget() const { std::lock_guard lock(impl_->mutex); return impl_->budget; }
size_t GpuContext::availableBytes() const {
    std::lock_guard lock(impl_->mutex);
    if (impl_->capturing) {
        return impl_->captureCapacity > impl_->captureLive ? impl_->captureCapacity - impl_->captureLive : 0;
    }
    return impl_->budget > impl_->live ? impl_->budget - impl_->live : 0;
}
}

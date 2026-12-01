#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ckn {

inline size_t workerCount() {
    static const size_t count = [] {
        const unsigned hw = std::thread::hardware_concurrency();
        return size_t(std::clamp(hw ? hw : 4u, 1u, 16u));
    }();
    return count;
}

// Parallel range execution backed by the OS Windows Threadpool (KERNEL32.dll).
// Avoids static std::thread destructors that deadlock under DllMain loader lock,
// adds zero extra DLL imports, and runs chunk 0 inline on the calling thread.
template<class Fn>
void parallelFor(size_t count, size_t minGrain, Fn&& fn) {
    if (!count) return;
    const size_t grain = std::max<size_t>(1, minGrain);
    const size_t maxWorkers = workerCount();
    const size_t chunks = std::min(maxWorkers, (count + grain - 1) / grain);
    if (chunks <= 1) {
        fn(size_t(0), count);
        return;
    }

    struct State {
        const Fn* body;
        size_t count;
        size_t chunks;
        std::atomic<size_t> next{1};
        std::mutex errorMutex;
        std::exception_ptr error;
    } state{&fn, count, chunks};

    auto runChunk = [&](size_t chunk) {
        const size_t begin = chunk * state.count / state.chunks;
        const size_t end = (chunk + 1) * state.count / state.chunks;
        if (begin < end) (*state.body)(begin, end);
    };

    const auto callback = [](PTP_CALLBACK_INSTANCE, PVOID context, PTP_WORK) noexcept {
        auto& s = *static_cast<State*>(context);
        const size_t chunk = s.next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= s.chunks) return;
        try {
            const size_t begin = chunk * s.count / s.chunks;
            const size_t end = (chunk + 1) * s.count / s.chunks;
            if (begin < end) (*s.body)(begin, end);
        } catch (...) {
            std::lock_guard lock(s.errorMutex);
            if (!s.error) s.error = std::current_exception();
        }
    };

    PTP_WORK work = CreateThreadpoolWork(callback, &state, nullptr);
    if (!work) {
        fn(size_t(0), count);
        return;
    }

    for (size_t i = 1; i < chunks; ++i) SubmitThreadpoolWork(work);
    try {
        runChunk(0);
    } catch (...) {
        std::lock_guard lock(state.errorMutex);
        if (!state.error) state.error = std::current_exception();
    }
    WaitForThreadpoolWorkCallbacks(work, FALSE);
    CloseThreadpoolWork(work);

    if (state.error) std::rethrow_exception(state.error);
}

} // namespace ckn

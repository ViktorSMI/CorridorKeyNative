#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include "Attention.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace ckn::layers {
namespace {
using A = KernelArg;
A t(const GpuTensor& x) { return A::tensor(x); }
A u(size_t value) { return A::integer(value); }
A f(float value) { return A::real(value); }
A pairs(const GpuTensor& x) { return A::buffer(x.address, x.count() / 2); }
size_t ceil(size_t n, size_t d) { return (n + d - 1) / d; }
std::pair<unsigned, unsigned> attentionLaunch(size_t head) { return {unsigned(2 * (2 * 64 * (head + 8) * 2 + 4 * 64)), 128}; }
bool useFastFlashAttention() {
    static const bool enabled = [] {
        char buf[16]{};
        return !(GetEnvironmentVariableA("CKN_NO_FAST_ATTN", buf, sizeof(buf)) > 0 && buf[0] != '0');
    }();
    return enabled;
}
void launchFlashAttention(GpuContext& gpu, const GpuTensor& q, const GpuTensor& k, const GpuTensor& v,
                          const GpuTensor& regions, const GpuTensor& spans, const GpuTensor& ones, const GpuTensor& o,
                          size_t windows, size_t headsCount, size_t n, size_t d, bool masked, float log2Scale) {
    if (useFastFlashAttention() && (d == 64 || d == 80 || d == 96)) {
        const size_t totalVec8 = q.count() / 8;
        auto vec8 = [](const GpuTensor& x) { return A::buffer(x.address, x.count() / 8); };
        const std::array<A, 5> cvtArgs{vec8(q), vec8(k), vec8(v), u(totalVec8), f(log2Scale)};
        gpu.launch("flash_attn", "bf16_to_f16_qkv_inplace", ceil(totalVec8, 256), 3, 1, 256, 0, cvtArgs);
        const unsigned shared = unsigned(2 * 64 * (d + 8) * 2 + (masked ? 256 : 0));
        const std::array<A, 9> faArgs{
            t(q), t(k), t(v), t(regions), t(spans), t(o),
            u(n), u(headsCount), u(masked ? regions.shape[0] : 0)};
        char faName[32];
        const int nameLen = std::snprintf(faName, sizeof(faName), "fa_attn%zu%s", d, masked ? "_masked" : "");
        gpu.launch("flash_attn", std::string_view(faName, size_t(nameLen)),
                   ceil(n, 128), windows * headsCount, 1, 256, shared, faArgs);
        return;
    }
    auto [shared, threads] = attentionLaunch(d);
    const std::array<A, 11> attention{
        pairs(q), pairs(k), pairs(v), t(regions), t(spans), t(ones), pairs(o),
        u(n), u(headsCount), u(masked ? regions.shape[0] : 0), f(log2Scale)};
    char attnName[32];
    const int nameLen = std::snprintf(attnName, sizeof(attnName), "attn%zu%s", d, masked ? "_masked" : "");
    gpu.launch("ck_attn", std::string_view(attnName, size_t(nameLen)), ceil(n, 128), windows * headsCount, 1, threads, shared, attention);
}
std::vector<std::pair<size_t, size_t>> bands(size_t n, size_t shift, size_t window) {
    if (!shift) return {{0, n}};
    return {{0, n - window}, {n - window, n - shift}, {n - shift, n}};
}

struct RotaryAxis {
    size_t pairs;
    std::vector<float> cosine, sine;
    RotaryAxis(size_t positions, size_t channels) : pairs(channels / 2), cosine(positions * pairs), sine(positions * pairs) {
        if (!pairs) return;
        std::vector<float> periods(pairs);
        for (size_t i = 0; i < pairs; ++i) periods[i] = std::pow(100.f, float(i) * 2.f / float(channels));
        for (size_t position = 0; position < positions; ++position) {
            const float coordinate = 2.f * ((float(position) + 0.5f) / float(positions)) - 1.f;
            for (size_t i = 0; i < pairs; ++i) {
                const float angle = 2.f * std::numbers::pi_v<float> * coordinate / periods[i];
                cosine[position * pairs + i] = std::cos(angle);
                sine[position * pairs + i] = std::sin(angle);
            }
        }
    }
};

void heads(GpuContext& gpu, AttentionCache& cache, const GpuTensor& qkv, const GpuTensor& gate, const GpuTensor& out,
           const QueryKeyNormalization& norm, AttentionGroup g, const std::optional<AttentionMask>& mask) {
    const auto l = g.layout;
    const size_t windows = l.windows(), n = l.tokens(), d = norm.headWidth;
    const Shape shape{windows, g.heads, n, d};
    auto q = gpu.empty(shape, ScalarType::Bfloat16);
    auto k = gpu.empty(shape, ScalarType::Bfloat16);
    auto v = gpu.empty(shape, ScalarType::Bfloat16);
    auto o = gpu.empty(shape, ScalarType::Bfloat16);
    auto rope = cache.rotary(gpu, d, g.rotaryFrames, g.rotaryHeight, g.rotaryWidth, g.spatial);
    auto zeros = cache.zeros(gpu), ones = cache.ones(gpu);
    const auto& order = mask ? mask->order : zeros;

    const std::array<A, 23> split{
        t(qkv), t(norm.query), t(norm.key), t(rope.first), t(rope.second), t(q), t(k), t(v), t(order), u(windows),
        u(l.frames), u(l.height), u(l.width), u(l.paddedHeight), u(l.paddedWidth), u(l.windowHeight), u(l.windowWidth),
        u(norm.heads), u(d), u(g.firstHead), u(g.heads), f(1e-6f), u(3)};
    gpu.launch("ck_ops", "split", ceil(q.count() / d, 8 * (32 / (d / 8))), 1, 1, 256, 0, split);

    launchFlashAttention(gpu, q, k, v,
                         mask ? mask->regions : zeros, mask ? mask->spans : zeros, ones, o,
                         windows, g.heads, n, d, mask.has_value(),
                         std::numbers::log2e_v<float> / std::sqrt(float(d)));
    q = {}; k = {}; v = {};

    const size_t tokens = l.batch * l.frames * l.height * l.width, ld = out.shape.back();
    const std::array<A, 17> merge{
        t(o), t(gate), t(out), t(order), u(tokens), u(ld),
        u(l.frames), u(l.height), u(l.width), u(l.paddedHeight), u(l.paddedWidth), u(l.windowHeight), u(l.windowWidth),
        u(norm.heads), u(d), u(g.firstHead), u(g.heads)};
    gpu.launch("ck_ops", "merge", ceil(tokens * g.heads * d / 8, 256), 1, 1, 256, 0, merge);
}
} // namespace

size_t AttentionLayout::windows() const { return batch * (paddedHeight / windowHeight) * (paddedWidth / windowWidth); }
size_t AttentionLayout::tokens() const { return frames * windowHeight * windowWidth; }

std::pair<GpuTensor, GpuTensor> AttentionCache::rotary(GpuContext& gpu, size_t head, size_t frames, size_t height, size_t width, bool spatial) {
    auto key = std::make_tuple(head, frames, height, width, spatial);
    if (auto found = rotary_.find(key); found != rotary_.end()) return found->second;
    const size_t pairs = head / 2, third = pairs / 3, remainder = pairs % 3;
    const std::array axis{
        RotaryAxis(frames, spatial ? 0 : 2 * third),
        RotaryAxis(height, spatial ? pairs : 2 * (third + (remainder >= 2))),
        RotaryAxis(width, spatial ? pairs : 2 * (third + (remainder >= 1)))};
    if (axis[0].pairs + axis[1].pairs + axis[2].pairs != pairs)
        throw std::runtime_error("Rotary position geometry mismatch");
    std::vector<float> cosine(frames * height * width * pairs), sine(cosine.size());
    for (size_t token = 0; token < frames * height * width; ++token) {
        const std::array coordinate{token / (height * width), token / width % height, token % width};
        size_t offset = token * pairs;
        for (size_t i = 0; i < axis.size(); ++i) {
            const auto& table = axis[i];
            if (!table.pairs) continue;
            std::copy_n(table.cosine.data() + coordinate[i] * table.pairs, table.pairs, cosine.data() + offset);
            std::copy_n(table.sine.data() + coordinate[i] * table.pairs, table.pairs, sine.data() + offset);
            offset += table.pairs;
        }
    }
    auto pair = std::make_pair(gpu.upload(cosine, {frames * height * width, head / 2}, ScalarType::Float32),
                               gpu.upload(sine, {frames * height * width, head / 2}, ScalarType::Float32));
    rotary_.emplace(key, pair);
    return pair;
}

std::optional<AttentionMask> AttentionCache::mask(GpuContext& gpu, const AttentionGroup& g) {
    auto key = std::make_tuple(g.layout, g.shiftY, g.shiftX, g.realHeight, g.realWidth);
    if (auto found = masks_.find(key); found != masks_.end()) return found->second;
    const auto l = g.layout;
    if (!g.shiftY && !g.shiftX && l.paddedHeight == g.realHeight && l.paddedWidth == g.realWidth) {
        masks_.emplace(key, std::nullopt);
        return {};
    }
    std::vector<int32_t> grid(l.paddedHeight * l.paddedWidth, -1);
    int32_t id = 0;
    for (auto [y0, y1] : bands(l.paddedHeight, g.shiftY, l.windowHeight)) {
        for (auto [x0, x1] : bands(l.paddedWidth, g.shiftX, l.windowWidth)) {
            for (size_t y = y0; y < y1; ++y)
                for (size_t x = x0; x < x1; ++x)
                    if (y < g.realHeight && x < g.realWidth) grid[y * l.paddedWidth + x] = id;
            ++id;
        }
    }
    const size_t n = l.tokens(), nh = l.paddedHeight / l.windowHeight, nw = l.paddedWidth / l.windowWidth, rows = nh * nw;
    std::vector<int32_t> regions(rows * n), spans;
    spans.reserve(rows * ceil(n, 64) * 2);
    std::vector<uint32_t> order(rows * n * 2);
    std::vector<int32_t> unsorted(n);
    std::vector<size_t> permutation(n);
    for (size_t win = 0; win < rows; ++win) {
        for (size_t token = 0; token < n; ++token) {
            const size_t p = token % (l.windowHeight * l.windowWidth);
            const size_t y = win / nw * l.windowHeight + p / l.windowWidth;
            const size_t x = win % nw * l.windowWidth + p % l.windowWidth;
            unsorted[token] = grid[(y + g.shiftY) % l.paddedHeight * l.paddedWidth + (x + g.shiftX) % l.paddedWidth];
        }
        std::iota(permutation.begin(), permutation.end(), 0);
        std::stable_sort(permutation.begin(), permutation.end(),
            [&](size_t a, size_t b) { return std::make_pair(unsorted[a] < 0, unsorted[a]) < std::make_pair(unsorted[b] < 0, unsorted[b]); });
        for (size_t j = 0; j < n; ++j) {
            const size_t at = win * n + j;
            regions[at] = unsorted[permutation[j]];
            order[at] = uint32_t(permutation[j]);
            order[rows * n + win * n + permutation[j]] = uint32_t(j);
        }
        for (size_t tile = 0; tile < ceil(n, 64); ++tile) {
            int32_t low = INT32_MAX, high = INT32_MIN;
            for (size_t j = tile * 64; j < tile * 64 + 64; ++j) {
                const auto value = regions[win * n + std::min(j, n - 1)];
                low = std::min(low, value);
                high = std::max(high, value);
            }
            spans.push_back(low);
            spans.push_back(high);
        }
    }
    AttentionMask result{
        gpu.uploadBytes(std::as_bytes(std::span(regions)), {rows, n}, ScalarType::Int32),
        gpu.uploadBytes(std::as_bytes(std::span(spans)), {spans.size()}, ScalarType::Int32),
        gpu.uploadBytes(std::as_bytes(std::span(order)), {order.size()}, ScalarType::Int32)};
    masks_.emplace(key, result);
    return result;
}

std::optional<AttentionMask> AttentionCache::maskWindowRowSlice(GpuContext& gpu, const AttentionGroup& fullGroup,
                                                                size_t firstWindowRow, size_t windowRowCount) {
    auto full = mask(gpu, fullGroup);
    if (!full) return std::nullopt;
    const auto& l = fullGroup.layout;
    const size_t nh = l.paddedHeight / l.windowHeight, nw = l.paddedWidth / l.windowWidth;
    if (firstWindowRow == 0 && windowRowCount == nh) return full;
    const size_t totalWins = nh * nw;
    const size_t win0 = firstWindowRow * nw, stripWins = windowRowCount * nw;
    const size_t n = l.tokens();
    const size_t spanPerWin = ceil(n, 64) * 2;
    auto regions = full->regions.rows(win0, stripWins);
    auto spans = full->spans.at(win0 * spanPerWin, {stripWins * spanPerWin});
    auto order = gpu.empty({stripWins * n * 2}, ScalarType::Int32);
    gpu.copyInto(full->order.at(win0 * n, {stripWins * n}), order.at(0, {stripWins * n}));
    gpu.copyInto(full->order.at((totalWins + win0) * n, {stripWins * n}), order.at(stripWins * n, {stripWins * n}));
    return AttentionMask{std::move(regions), std::move(spans), std::move(order)};
}

GpuTensor AttentionCache::ones(GpuContext& gpu) { if (!ones_) ones_ = gpu.upload(std::array{1.f, 1.f, 1.f}, {3}, ScalarType::Float32); return *ones_; }
GpuTensor AttentionCache::zeros(GpuContext& gpu) { if (!zeros_) zeros_ = gpu.upload(std::array{0.f, 0.f}, {2}, ScalarType::Float32); return *zeros_; }

void attendWithMask(GpuContext& gpu, AttentionCache& cache, const GpuTensor& qkv, const GpuTensor& gate, const GpuTensor& output,
                    const QueryKeyNormalization& norm, AttentionGroup g, const std::optional<AttentionMask>& explicitMask) {
    const size_t perHead = g.layout.windows() * g.layout.tokens() * norm.headWidth * 2 * 4;
    const size_t avail = gpu.availableBytes();
    const size_t workspace = std::min(size_t(512) << 20, avail * 80 / 100);
    const size_t step = std::clamp(perHead ? workspace / perHead : g.heads, size_t(1), g.heads);
    for (size_t h = 0; h < g.heads; h += step) {
        auto group = g;
        group.firstHead += h;
        group.heads = std::min(step, g.heads - h);
        heads(gpu, cache, qkv, gate, output, norm, group, explicitMask);
    }
}

void attend(GpuContext& gpu, AttentionCache& cache, const GpuTensor& qkv, const GpuTensor& gate, const GpuTensor& output,
            const QueryKeyNormalization& norm, AttentionGroup g) {
    auto m = cache.mask(gpu, g);
    attendWithMask(gpu, cache, qkv, gate, output, norm, g, m);
}

GpuTensor visionAttention(GpuContext& gpu, const GpuTensor& qkv, size_t batch, size_t tokens, size_t headsCount, size_t head, const GpuTensor& ones) {
    const size_t padded = head <= 64 ? 64 : head <= 80 ? 80 : 96;
    if (head > 96) throw std::runtime_error("Vision attention head is too wide");
    const Shape shape{batch, headsCount, tokens, padded};
    auto q = gpu.empty(shape, ScalarType::Bfloat16);
    auto k = gpu.empty(shape, ScalarType::Bfloat16);
    auto v = gpu.empty(shape, ScalarType::Bfloat16);
    auto o = gpu.empty(shape, ScalarType::Bfloat16);
    const std::array split{t(qkv), t(q), t(k), t(v), u(batch), u(tokens), u(headsCount), u(head), u(padded)};
    gpu.launch("ck_ops", "heads", ceil(3 * q.count(), 256), 1, 1, 256, 0, split);
    launchFlashAttention(gpu, q, k, v, ones, ones, ones, o,
                         batch, headsCount, tokens, padded, false,
                         std::numbers::log2e_v<float> / std::sqrt(float(head)));
    q = {}; k = {}; v = {};
    auto output = gpu.empty({batch * tokens, headsCount * head + 8}, ScalarType::Bfloat16);
    const std::array merge{t(o), t(output), u(batch), u(tokens), u(headsCount), u(head), u(padded), u(headsCount * head + 8)};
    gpu.launch("ck_ops", "unheads", ceil(batch * tokens * headsCount * head, 256), 1, 1, 256, 0, merge);
    return output;
}
} // namespace ckn::layers

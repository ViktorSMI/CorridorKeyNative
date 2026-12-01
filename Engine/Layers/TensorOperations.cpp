#include "TensorOperations.h"
#include "Engine/Gpu/MatrixMultiply.h"
#include <algorithm>
#include <stdexcept>
namespace ckn::layers {
namespace {
using A = KernelArg;
A t(const Tensor& x) { return A::tensor(x); }
A u(size_t x) { return A::integer(x); }
A f(float x) { return A::real(x); }
A pairs(const Tensor& x) { return A::buffer(x.address, x.count() / 2); }
size_t ceil(size_t n, size_t d) { return (n + d - 1) / d; }
void ops(GpuContext& g, const char* name, size_t count, std::initializer_list<A> args) {
    g.launch("ck_ops", name, ceil(count, 256), 1, 1, 256, 0, {args.begin(), args.size()});
}
void warps(GpuContext& g, const char* name, size_t rows, std::initializer_list<A> args) {
    g.launch("ck_ops", name, ceil(rows, 8), 1, 1, 256, 0, {args.begin(), args.size()});
}
size_t gridCapped(size_t elements) {
    return std::clamp(ceil(elements, 256), size_t(1), size_t(65535));
}
}

size_t Convolution::out(size_t n) const {
    if (n + 2 * padding < kernel) throw std::invalid_argument("Convolution kernel exceeds image");
    return (n + 2 * padding - kernel) / stride + 1;
}
std::pair<size_t, size_t> Convolution::inverse(size_t h, size_t w) const {
    return {(h - 1) * stride + kernel - 2 * padding, (w - 1) * stride + kernel - 2 * padding};
}
bool Shift::moved(size_t h, size_t w) const { return y || x || height != h || width != w; }
Shift Shift::none(size_t h, size_t w) { return {h, w, 0, 0}; }
std::array<size_t, 4> nhwc(const Tensor& x) {
    if (x.shape.size() < 3) throw std::invalid_argument("Expected [...,height,width,channels]");
    size_t c = x.shape.back(), h = x.shape[x.shape.size() - 3], w = x.shape[x.shape.size() - 2];
    return {x.count() / (h * w * c), h, w, c};
}

Tensor im2col(GpuContext& g, const Tensor& x, bool last, Convolution v) {
    if (x.shape.size() != 4) throw std::invalid_argument("Convolution input must be four dimensional");
    size_t n = x.shape[0], c = x.shape[last ? 3 : 1], h = x.shape[last ? 1 : 2], w = x.shape[last ? 2 : 3], oh = v.out(h), ow = v.out(w);
    auto y = g.empty({n * oh * ow, c * v.kernel * v.kernel}, ScalarType::Bfloat16);
    ops(g, "im2col", ceil(y.count(), 8), {t(x), t(y), u(n), u(c), u(h), u(w), u(v.kernel), u(v.stride), u(v.padding), u(oh), u(ow), u(last)});
    return y;
}

Tensor im2colStrip(GpuContext& g, const Tensor& x, bool last, Convolution v, size_t firstOy, size_t stripOh) {
    if (x.shape.size() != 4) throw std::invalid_argument("Convolution input must be four dimensional");
    size_t n = x.shape[0], c = x.shape[last ? 3 : 1], h = x.shape[last ? 1 : 2], w = x.shape[last ? 2 : 3], ow = v.out(w);
    const size_t totalRows = n * stripOh * ow;
    auto y = g.empty({totalRows, c * v.kernel * v.kernel}, ScalarType::Bfloat16);
    const std::array args{t(x), t(y), u(n), u(c), u(h), u(w), u(v.kernel), u(v.stride), u(v.padding), u(ow), u(last), u(firstOy), u(stripOh)};
    const size_t blocks = std::clamp(totalRows, size_t(1), size_t(65535));
    g.launch("pixels", "im2col_strip", blocks, 1, 1, 256, 0, args);
    return y;
}

void convolution(GpuContext& g, const Tensor& x, bool last, Convolution v, const Tensor& weight, const Tensor& bias,
                 const Tensor& y, size_t ld, size_t off, bool acc) {
    const size_t n = x.shape.at(0), h = x.shape.at(last ? 1 : 2), w = x.shape.at(last ? 2 : 3);
    const size_t oh = v.out(h), ow = v.out(w), per = oh * ow;
    const size_t kCols = weight.shape.at(1);
    ld = ld ? ld : y.shape.back();
    auto output = y.reshape({y.count() / ld, ld});

    // Adapt im2col workspace to live GPU memory budget: single-shot vectorized im2col when
    // headroom allows (up to 512 MiB), strip-tiled under tight VRAM budgets.
    const size_t avail = g.availableBytes();
    const bool highHeadroom = avail >= (size_t(2048) << 20) || (g.isCapturing() && avail >= (size_t(1024) << 20));
    const size_t cap = highHeadroom ? (size_t(512) << 20) : (size_t(128) << 20);
    const size_t workspace = std::min(cap, avail > (size_t(32) << 20) ? avail * 55 / 100 : avail * 75 / 100);
    const size_t frameColsBytes = per * kCols * 2;
    const size_t rowColsBytes = ow * kCols * 2;

    if (frameColsBytes <= workspace) {
        const size_t step = std::clamp(workspace / frameColsBytes, size_t(1), n);
        for (size_t i = 0; i < n; i += step) {
            const size_t count = std::min(step, n - i);
            auto cols = im2col(g, x.rows(i, count), last, v);
            matrixMultiply(g, cols, weight, &bias, output.rows(i * per, count * per), acc, ld, off);
        }
        return;
    }

    // Tile along output height oh when a single frame's im2col exceeds workspace.
    const bool aliases = (x.address < y.address + y.bytes()) && (y.address < x.address + x.bytes());
    const size_t outChannels = weight.shape.at(0);
    const size_t minStrip = aliases ? std::max<size_t>(1, v.padding) : size_t(1);
    const size_t bytesPerRow = rowColsBytes + (aliases ? ow * outChannels * sizeof(float) : 0);
    const size_t stripOh = std::clamp(bytesPerRow ? workspace / bytesPerRow : oh, minStrip, oh);

    for (size_t i = 0; i < n; ++i) {
        const auto frameIn = x.rows(i, 1);
        const auto frameOut = output.rows(i * per, per);
        if (!aliases) {
            for (size_t oy = 0; oy < oh; oy += stripOh) {
                const size_t rows = std::min(stripOh, oh - oy);
                auto cols = im2colStrip(g, frameIn, last, v, oy, rows);
                matrixMultiply(g, cols, weight, &bias, frameOut.rows(oy * ow, rows * ow), acc, ld, off);
            }
        } else {
            // In-place convolution (e.g. smooth 3x3 with acc=true): delay writing strip s-1
            // until strip s has finished reading its halo via im2colStrip.
            Tensor pending;
            size_t pendingOy = 0, pendingRows = 0;
            for (size_t oy = 0; oy < oh; oy += stripOh) {
                const size_t rows = std::min(stripOh, oh - oy);
                auto cols = im2colStrip(g, frameIn, last, v, oy, rows);
                if (pending.storage) {
                    const auto dst = frameOut.rows(pendingOy * ow, pendingRows * ow);
                    if (acc) axpy(g, dst, pending, 1.f);
                    else g.copyInto(pending, dst);
                    pending = {};
                }
                pending = g.empty({rows * ow, outChannels}, ScalarType::Float32);
                matrixMultiply(g, cols, weight, &bias, pending, false, outChannels, 0);
                pendingOy = oy;
                pendingRows = rows;
            }
            if (pending.storage) {
                const auto dst = frameOut.rows(pendingOy * ow, pendingRows * ow);
                if (acc) axpy(g, dst, pending, 1.f);
                else g.copyInto(pending, dst);
            }
        }
    }
}

Tensor pixelShuffle(GpuContext& g, const Tensor& x, size_t r) {
    auto [n, h, w, cr] = nhwc(x);
    size_t c = cr / (r * r);
    auto y = g.empty({n, h * r, w * r, c}, ScalarType::Float32);
    ops(g, "shuffle", y.count(), {t(x), t(y), u(n), u(h), u(w), u(c), u(r)});
    return y;
}

void pixelShuffleInto(GpuContext& g, const Tensor& x, const Tensor& y, size_t r) {
    auto [n, h, w, cr] = nhwc(x);
    size_t c = cr / (r * r);
    if (y.count() != n * h * r * w * r * c || y.type != ScalarType::Float32)
        throw std::invalid_argument("PixelShuffle target geometry mismatch");
    ops(g, "shuffle", y.count(), {t(x), t(y), u(n), u(h), u(w), u(c), u(r)});
}

Tensor half(GpuContext& g, const Tensor& x) {
    if (x.type == ScalarType::Bfloat16) return x;
    if (x.type != ScalarType::Float32) throw std::invalid_argument("Expected float32 activation");
    auto y = g.empty(x.shape, ScalarType::Bfloat16);
    ops(g, "to_bf16", x.count(), {t(x), t(y), u(x.count())});
    return y;
}

Tensor activate(GpuContext& g, const Tensor& x, Activation kind, ScalarType type, size_t tail) {
    Shape shape = x.shape;
    size_t c = shape.back();
    shape.back() += tail;
    auto y = g.empty(shape, type);
    if (x.type == ScalarType::Float32 && type == ScalarType::Bfloat16)
        ops(g, "act_bf16", x.count(), {t(x), t(y), u(x.count()), u(size_t(kind)), u(c), u(c + tail)});
    else {
        if (tail) throw std::invalid_argument("Activation tail precision mismatch");
        ops(g, x.type == ScalarType::Float32 ? "act_f32" : "act_bf16_bf16", x.count(), {t(x), t(y), u(x.count()), u(size_t(kind))});
    }
    return y;
}

void channelsLast(GpuContext& g, const Tensor& x, const Tensor& y, size_t ld, size_t off) {
    if (x.shape.size() != 4) throw std::invalid_argument("Expected NCHW tensor");
    ops(g, "to_nhwc", x.count(), {t(x), t(y), u(x.shape[0]), u(x.shape[1]), u(x.shape[2] * x.shape[3]), u(ld), u(off)});
}
void place(GpuContext& g, const Tensor& x, const Tensor& y, size_t ld, size_t off, float scale) {
    size_t c = x.shape.back();
    ops(g, "place", x.count(), {t(x), t(y), u(x.count() / c), u(c), u(ld), u(off), f(scale)});
}
void axpy(GpuContext& g, const Tensor& x, const Tensor& y, float scale) {
    if (x.count() != y.count()) throw std::invalid_argument("AXPY geometry mismatch");
    ops(g, "axpy", x.count(), {t(x), t(y), f(scale), u(x.count())});
}
void addScaled(GpuContext& g, const Tensor& x, const Tensor& y, const Tensor& scale) {
    if (x.count() != y.count()) throw std::invalid_argument("Scaled add geometry mismatch");
    ops(g, "add_scaled", x.count(), {t(x), t(y), t(scale), u(x.count()), u(scale.count())});
}
void addGated(GpuContext& g, const Tensor& x, const Tensor& y, const Tensor& gate, size_t ld, size_t off, size_t per, size_t gld) {
    size_t c = y.shape.back();
    ops(g, "add_gated", y.count(), {t(x), t(y), t(gate), u(y.count() / c), u(c), u(ld), u(off), u(per), u(gld)});
}
Tensor normalize(GpuContext& g, const Tensor& x, const Tensor& weight, Shift s) {
    auto [lead, h, w, c] = nhwc(x);
    auto y = g.empty({lead, s.height, s.width, c}, ScalarType::Bfloat16);
    size_t pixels = lead * s.height * s.width;
    std::array args{t(x), t(weight), pairs(y), u(pixels), u(c), f(1e-6f), u(h), u(w), u(s.height), u(s.width), u(s.y), u(s.x)};
    g.launch("ck_glue", "norm_bf16", ceil(pixels, 8), 1, 1, 256, 0, args);
    return y;
}
Tensor normalizeStrip(GpuContext& g, const Tensor& x, const Tensor& weight, Shift s, size_t gy0, size_t stripH) {
    auto [lead, h, w, c] = nhwc(x);
    auto y = g.empty({lead, stripH, s.width, c}, ScalarType::Bfloat16);
    const size_t pixels = lead * stripH * s.width;
    const std::array args{t(x), t(weight), t(y), u(lead), u(c), f(1e-6f), u(h), u(w), u(s.height), u(s.width), u(s.y), u(s.x), u(gy0), u(stripH)};
    g.launch("pixels", "norm_bf16_strip", ceil(pixels, 8), 1, 1, 256, 0, args);
    return y;
}
Tensor normalizeModulated(GpuContext& g, const Tensor& x, const Tensor& weight, const Tensor& p, size_t per, size_t shift, size_t scale) {
    size_t c = weight.count(), pixels = x.count() / c;
    auto y = g.empty(x.shape, ScalarType::Bfloat16);
    warps(g, "norm_mod", pixels, {t(x), t(weight), t(p), t(y), u(pixels), u(c), f(1e-6f), u(per), u(p.shape.at(1)), u(shift), u(scale)});
    return y;
}
void unshiftAdd(GpuContext& g, const Tensor& x, const Tensor& add, Shift s) {
    auto [lead, h, w, c] = nhwc(x);
    size_t pixels = lead * h * w;
    std::array args{t(x), pairs(add), t(x), u(pixels), u(c), u(h), u(w), u(s.height), u(s.width), u(s.y), u(s.x)};
    g.launch("ck_glue", "unshift_add", ceil(pixels * c / 8, 256), 1, 1, 256, 0, args);
}
void unshiftAddStrip(GpuContext& g, const Tensor& x, const Tensor& add, Shift s, size_t gy0, size_t stripH) {
    auto [lead, h, w, c] = nhwc(x);
    const std::array args{t(x), t(add), u(lead), u(c), u(h), u(w), u(s.height), u(s.width), u(s.y), u(s.x), u(gy0), u(stripH)};
    g.launch("pixels", "unshift_add_strip", gridCapped(add.count()), 1, 1, 256, 0, args);
}
Tensor extractRowsBf16(GpuContext& g, const Tensor& src, size_t rowOffset, size_t outH) {
    auto [lead, inH, w, c] = nhwc(src);
    auto dst = g.empty({lead, outH, w, c}, ScalarType::Bfloat16);
    const std::array args{t(src), t(dst), u(lead), u(inH), u(outH), u(rowOffset), u(w * c)};
    g.launch("pixels", "extract_rows_bf16", gridCapped(dst.count()), 1, 1, 256, 0, args);
    return dst;
}
Tensor extractRectBf16(GpuContext& g, const Tensor& src, size_t yOffset, size_t xOffset, size_t outH, size_t outW) {
    auto [lead, inH, inW, c] = nhwc(src);
    auto dst = g.empty({lead, outH, outW, c}, ScalarType::Bfloat16);
    const std::array args{t(src), t(dst), u(lead), u(inH), u(inW), u(outH), u(outW), u(yOffset), u(xOffset), u(c)};
    const size_t blocks = std::clamp(lead * outH * outW, size_t(1), size_t(65535));
    g.launch("pixels", "extract_rect_bf16", blocks, 1, 1, 256, 0, args);
    return dst;
}
Tensor gatherRectF32(GpuContext& g, const Tensor& src, size_t y0, size_t x0, size_t sh, size_t sw) {
    auto [lead, h, w, c] = nhwc(src);
    auto dst = g.empty({lead, sh, sw, c}, ScalarType::Float32);
    const std::array args{t(src), t(dst), u(lead), u(h), u(w), u(c), u(y0), u(x0), u(sh), u(sw)};
    g.launch("pixels", "gather_rect_f32", gridCapped(dst.count()), 1, 1, 256, 0, args);
    return dst;
}
void scatterAddRectF32(GpuContext& g, const Tensor& src, const Tensor& dst, size_t y0, size_t x0) {
    auto [lead, h, w, c] = nhwc(dst);
    auto [sLead, sh, sw, sC] = nhwc(src);
    if (sLead != lead || sC != c) throw std::invalid_argument("Scatter rect geometry mismatch");
    const std::array args{t(src), t(dst), u(lead), u(h), u(w), u(c), u(y0), u(x0), u(sh), u(sw)};
    g.launch("pixels", "scatter_add_rect_f32", gridCapped(src.count()), 1, 1, 256, 0, args);
}
void scatterRectChannelsBf16(GpuContext& g, const Tensor& src, const Tensor& dst, size_t y0, size_t x0, size_t chStart, size_t chCount, bool copyTail) {
    auto [lead, h, w, ld] = nhwc(dst);
    auto [sLead, sh, sw, sLd] = nhwc(src);
    if (sLead != lead || sLd != ld) throw std::invalid_argument("Scatter BF16 rect geometry mismatch");
    const size_t total = lead * sh * sw * (chCount + (copyTail ? 8 : 0));
    const std::array args{t(src), t(dst), u(lead), u(h), u(w), u(ld), u(y0), u(x0), u(sh), u(sw), u(chStart), u(chCount), u(copyTail)};
    g.launch("pixels", "scatter_rect_channels_bf16", gridCapped(total), 1, 1, 256, 0, args);
}
Tensor swiglu(GpuContext& g, const Tensor& x) {
    size_t width = x.shape.back(), rows = x.count() / width, ld = width / 2 + 8;
    auto y = g.empty({rows, ld}, ScalarType::Bfloat16);
    std::array args{pairs(x), pairs(y), u(rows), u(width / 2), u(ld)};
    g.launch("ck_glue", "swiglu_bf16", ceil(rows * width / 2 / 8, 256), 1, 1, 256, 0, args);
    return y;
}
Tensor localMix(GpuContext& g, Tensor x, const Mix& mix) {
    auto [lead, h, w, c] = nhwc(x);
    const size_t avail = g.availableBytes();
    const size_t cap = std::min(size_t(256) << 20, avail > (size_t(16) << 20) ? avail * 65 / 100 : avail);
    const size_t frameBytes = h * w * c * 4 + h * w * 4;
    const size_t step = std::clamp(frameBytes ? cap / frameBytes : lead, size_t(1), lead);
    if (step == lead && avail > frameBytes * 2) {
        const size_t pixels = lead * h * w;
        auto rms = g.empty({pixels}, ScalarType::Float32);
        auto output = g.empty(x.shape, ScalarType::Float32);
        std::array rmsArgs{t(x), t(rms), u(pixels), u(c), f(1e-6f)};
        g.launch("ck_dw", "rms_f32", ceil(pixels, 8), 1, 1, 256, 0, rmsArgs);
        std::array args{t(x), t(rms), t(mix.norm), t(mix.taps), t(mix.bias), t(mix.gamma), t(output), u(h), u(w), u(c), u(h > 3 && w > 3), u(1)};
        g.launch("ck_dw", "mix_f32", ceil(w, 16), ceil(h, 8), lead * c / 32, 256, 14 * 22 * 32 * 4, args);
        return output;
    }
    for (size_t first = 0; first < lead; first += step) {
        auto frame = x.reshape({lead, h, w, c}).rows(first, std::min(step, lead - first));
        size_t n = frame.shape[0], pixels = n * h * w;
        auto rms = g.empty({pixels}, ScalarType::Float32);
        auto output = g.empty(frame.shape, ScalarType::Float32);
        std::array rmsArgs{t(frame), t(rms), u(pixels), u(c), f(1e-6f)};
        g.launch("ck_dw", "rms_f32", ceil(pixels, 8), 1, 1, 256, 0, rmsArgs);
        std::array args{t(frame), t(rms), t(mix.norm), t(mix.taps), t(mix.bias), t(mix.gamma), t(output), u(h), u(w), u(c), u(h > 3 && w > 3), u(1)};
        g.launch("ck_dw", "mix_f32", ceil(w, 16), ceil(h, 8), n * c / 32, 256, 14 * 22 * 32 * 4, args);
        g.copyInto(output, frame);
    }
    return x;
}
void depthwiseQkv(GpuContext& g, const Tensor& x, const Tensor& taps, const Tensor& bias, const Tensor& output) {
    auto [lead, h, w, c] = nhwc(x);
    std::array args{t(x), t(taps), t(bias), t(output), u(h), u(w), u(c), u(h > 3 && w > 3)};
    g.launch("ck_dw", "dw_bf16", ceil(w, 16), ceil(h, 8), lead * c / 32, 256, 14 * 22 * 32 * 4 + 49 * 32 * 4, args);
}
}

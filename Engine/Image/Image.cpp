#include "Image.h"
#include "Engine/Common/Parallel.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ckn {
namespace {
constexpr float knee = 0.008f;
const float denominator = static_cast<float>(std::asinh(16.0 / static_cast<double>(knee)));
float finite(float v) { return std::isnan(v) ? 0.f : std::clamp(v, -1e30f, 1e30f); }
void geometry(std::span<const float> data, int c, int h, int w, int oh, int ow) {
    if (c <= 0 || h <= 0 || w <= 0 || oh <= 0 || ow <= 0 ||
        data.size() != size_t(c) * h * w) throw std::invalid_argument("Invalid image geometry");
}

// Exact box-average downscale matching ck::downscale_box (Half / Quarter tiers).
void downscaleBoxInterleaved(const float* src, int h, int w, int channels, int factor, float* dst, int oh, int ow) {
    parallelFor(size_t(oh), 16, [&](size_t yb, size_t ye) {
        for (size_t oy = yb; oy < ye; ++oy) {
            const int y0 = int(oy) * factor;
            const int y1 = std::min(y0 + factor, h);
            for (int ox = 0; ox < ow; ++ox) {
                const int x0 = ox * factor;
                const int x1 = std::min(x0 + factor, w);
                const float invCount = 1.f / float((y1 - y0) * (x1 - x0));
                float sum[4]{0.f, 0.f, 0.f, 0.f};
                for (int y = y0; y < y1; ++y) {
                    const float* row = src + size_t(y) * size_t(w) * size_t(channels);
                    for (int x = x0; x < x1; ++x) {
                        const float* p = row + size_t(x) * size_t(channels);
                        for (int c = 0; c < channels; ++c) sum[c] += p[c];
                    }
                }
                float* out = dst + (oy * size_t(ow) + size_t(ox)) * size_t(channels);
                for (int c = 0; c < channels; ++c) out[c] = sum[c] * invCount;
            }
        }
    });
}

// Exact fractional area-average downscale matching ck::downscale_area (TwoThirds tier, summed in double).
void downscaleAreaInterleaved(const float* src, int h, int w, int channels, float* dst, int oh, int ow) {
    const double stepY = double(h) / double(oh);
    const double stepX = double(w) / double(ow);
    parallelFor(size_t(oh), 16, [&](size_t yb, size_t ye) {
        for (size_t oy = yb; oy < ye; ++oy) {
            const double loY = double(oy) * stepY;
            const double hiY = loY + stepY;
            const int firstY = int(loY);
            const int lastY = std::min(int(std::ceil(hiY)) - 1, h - 1);
            for (int ox = 0; ox < ow; ++ox) {
                const double loX = double(ox) * stepX;
                const double hiX = loX + stepX;
                const int firstX = int(loX);
                const int lastX = std::min(int(std::ceil(hiX)) - 1, w - 1);
                double sum[4]{0.0, 0.0, 0.0, 0.0};
                double wSum = 0.0;
                for (int sy = firstY; sy <= lastY; ++sy) {
                    const double wy = std::min(hiY, double(sy + 1)) - std::max(loY, double(sy));
                    if (wy <= 0.0) continue;
                    const float* row = src + size_t(sy) * size_t(w) * size_t(channels);
                    for (int sx = firstX; sx <= lastX; ++sx) {
                        const double wx = std::min(hiX, double(sx + 1)) - std::max(loX, double(sx));
                        if (wx <= 0.0) continue;
                        const double wt = wy * wx;
                        const float* p = row + size_t(sx) * size_t(channels);
                        for (int c = 0; c < channels; ++c) sum[c] += double(p[c]) * wt;
                        wSum += wt;
                    }
                }
                float* out = dst + (oy * size_t(ow) + size_t(ox)) * size_t(channels);
                const double inv = wSum > 0.0 ? 1.0 / wSum : 0.0;
                for (int c = 0; c < channels; ++c) out[c] = float(sum[c] * inv);
            }
        }
    });
}
} // namespace

void Frame::validate() const {
    if (width <= 0 || height <= 0 || width > 16384 || height > 16384 ||
        rgba.size() != size_t(width) * height * 4) throw std::invalid_argument("Invalid RGBA frame");
}
double srgbToLinearDouble(double x) {
    const double a = std::abs(x);
    const double lin = a <= 0.04045 ? a / 12.92 : std::pow((a + 0.055) / 1.055, 2.4);
    return x < 0.0 ? -lin : lin;
}
float toLinear(float x) {
    float a = std::abs(x);
    return std::copysign(a <= 0.04045f ? a / 12.92f : std::pow((a + 0.055f) / 1.055f, 2.4f), x);
}
float toDisplay(float x) {
    float a = std::abs(x);
    return std::copysign(a <= 0.0031308f ? a * 12.92f : 1.055f * std::pow(a, 1.f / 2.4f) - 0.055f, x);
}
float encodeHdr(float x) { return std::asinh(x / knee) / denominator; }
float decodeHdr(float x) { return finite(std::sinh(x * denominator) * knee); }
float roundBfloat(float x) {
    uint32_t bits = std::bit_cast<uint32_t>(x);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000u);
}
uint16_t toHalf(float x) {
    uint32_t b = std::bit_cast<uint32_t>(x);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exponent = int((b >> 23) & 255) - 127 + 15;
    uint32_t fraction = b & 0x7fffffu;
    if (((b >> 23) & 255) == 255) return uint16_t(sign | 0x7c00u | (fraction ? 0x200u : 0));
    if (exponent >= 31) return uint16_t(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10) return uint16_t(sign);
        fraction |= 0x800000u;
        int shift = 14 - exponent;
        uint32_t half = fraction >> shift;
        uint32_t rem = fraction & ((1u << shift) - 1);
        uint32_t midpoint = 1u << (shift - 1);
        return uint16_t(sign | (half + (rem > midpoint || (rem == midpoint && (half & 1)))));
    }
    uint32_t half = (uint32_t(exponent) << 10) | (fraction >> 13);
    uint32_t rem = fraction & 0x1fffu;
    half += rem > 0x1000u || (rem == 0x1000u && (half & 1));
    return uint16_t(sign | half);
}
float fromHalf(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exponent = (h >> 10) & 31, fraction = h & 1023;
    uint32_t bits;
    if (exponent == 0) {
        if (!fraction) bits = sign;
        else {
            int e = -14;
            while (!(fraction & 0x400u)) { fraction <<= 1; --e; }
            bits = sign | (uint32_t(e + 127) << 23) | ((fraction & 1023u) << 13);
        }
    } else if (exponent == 31) bits = sign | 0x7f800000u | (fraction << 13);
    else bits = sign | ((exponent + 112) << 23) | (fraction << 13);
    return std::bit_cast<float>(bits);
}
int reflect(int p, int n) {
    if (n <= 0) throw std::invalid_argument("Empty reflection axis");
    if (n == 1) return 0;
    const int period = 2 * n - 2;
    p %= period;
    if (p < 0) p += period;
    return p < n ? p : period - p;
}
int internalExtent(int full, InternalResolution tier) {
    if (full <= 0) return 1;
    switch (tier) {
        case InternalResolution::Full: return full;
        case InternalResolution::TwoThirds: return std::max(1, (full * 2 + 2) / 3);
        case InternalResolution::Half: return std::max(1, (full + 1) / 2);
        case InternalResolution::Quarter: return std::max(1, (full + 3) / 4);
    }
    return full;
}
Frame downscaleFrame(const Frame& source, InternalResolution tier) {
    source.validate();
    if (tier == InternalResolution::Full) return source;
    const int ow = internalExtent(source.width, tier);
    const int oh = internalExtent(source.height, tier);
    if (ow == source.width && oh == source.height) return source;
    Frame out{ow, oh, std::vector<float>(size_t(ow) * oh * 4)};
    if (tier == InternalResolution::TwoThirds) {
        downscaleAreaInterleaved(source.rgba.data(), source.height, source.width, 4, out.rgba.data(), oh, ow);
    } else {
        downscaleBoxInterleaved(source.rgba.data(), source.height, source.width, 4,
                                tier == InternalResolution::Half ? 2 : 4, out.rgba.data(), oh, ow);
    }
    return out;
}
std::vector<float> downscaleHint(std::span<const float> hint, int width, int height, InternalResolution tier) {
    if (hint.empty()) return {};
    if (width <= 0 || height <= 0 || hint.size() != size_t(width) * height)
        throw std::invalid_argument("Invalid hint geometry for downscale");
    if (tier == InternalResolution::Full) return {hint.begin(), hint.end()};
    const int ow = internalExtent(width, tier);
    const int oh = internalExtent(height, tier);
    if (ow == width && oh == height) return {hint.begin(), hint.end()};
    std::vector<float> out(size_t(ow) * oh);
    if (tier == InternalResolution::TwoThirds) {
        downscaleAreaInterleaved(hint.data(), height, width, 1, out.data(), oh, ow);
    } else {
        downscaleBoxInterleaved(hint.data(), height, width, 1,
                                tier == InternalResolution::Half ? 2 : 4, out.data(), oh, ow);
    }
    return out;
}
std::vector<uint16_t> upscaleHalfRgba(std::span<const uint16_t> src, int srcW, int srcH, int dstW, int dstH) {
    if (srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || src.size() != size_t(srcW) * srcH * 4)
        throw std::invalid_argument("Invalid geometry for half RGBA upscale");
    if (srcW == dstW && srcH == dstH) return {src.begin(), src.end()};
    static const auto halfLut = [] {
        std::array<float, 65536> t{};
        for (size_t i = 0; i < t.size(); ++i) t[i] = fromHalf(uint16_t(i));
        return t;
    }();
    std::vector<uint16_t> out(size_t(dstW) * dstH * 4);
    const float scaleY = float(srcH) / float(dstH);
    const float scaleX = float(srcW) / float(dstW);
    parallelFor(size_t(dstH), 16, [&](size_t yb, size_t ye) {
        for (size_t y = yb; y < ye; ++y) {
            const float fy = std::clamp(scaleY * (float(y) + 0.5f) - 0.5f, 0.f, float(srcH - 1));
            const int y0 = int(fy);
            const int y1 = std::min(y0 + 1, srcH - 1);
            const float wy = fy - float(y0);
            const uint16_t* r0 = src.data() + size_t(y0) * size_t(srcW) * 4;
            const uint16_t* r1 = src.data() + size_t(y1) * size_t(srcW) * 4;
            uint16_t* dstRow = out.data() + y * size_t(dstW) * 4;
            for (int x = 0; x < dstW; ++x) {
                const float fx = std::clamp(scaleX * (float(x) + 0.5f) - 0.5f, 0.f, float(srcW - 1));
                const int x0 = int(fx);
                const int x1 = std::min(x0 + 1, srcW - 1);
                const float wx = fx - float(x0);
                const uint16_t* p00 = r0 + size_t(x0) * 4;
                const uint16_t* p01 = r0 + size_t(x1) * 4;
                const uint16_t* p10 = r1 + size_t(x0) * 4;
                const uint16_t* p11 = r1 + size_t(x1) * 4;
                for (int c = 0; c < 4; ++c) {
                    const float top = halfLut[p00[c]] * (1.f - wx) + halfLut[p01[c]] * wx;
                    const float bot = halfLut[p10[c]] * (1.f - wx) + halfLut[p11[c]] * wx;
                    float v = top * (1.f - wy) + bot * wy;
                    if (c == 3) v = std::clamp(v, 0.f, 1.f);
                    dstRow[size_t(x) * 4 + c] = toHalf(v);
                }
            }
        }
    });
    return out;
}
Prepared prepare(const Frame& f, bool linear) {
    f.validate();
    Prepared p;
    p.width = (f.width + 127) / 128 * 128;
    p.height = (f.height + 127) / 128 * 128;
    p.left = (p.width - f.width) / 2;
    p.top = (p.height - f.height) / 2;
    const size_t plane = size_t(p.width) * p.height;
    p.model.resize(plane * 3); p.display.resize(plane * 3);
    parallelFor(size_t(p.height), 16, [&](size_t yb, size_t ye) {
        for (size_t y = yb; y < ye; ++y) {
            int sy = reflect(int(y) - p.top, f.height);
            for (int x = 0; x < p.width; ++x) {
                int sx = reflect(x - p.left, f.width);
                size_t src = (size_t(sy) * f.width + sx) * 4;
                for (int c = 0; c < 3; ++c) {
                    float v = finite(f.rgba[src + c]);
                    float d = linear ? std::clamp(toDisplay(std::max(v, 0.f)), 0.f, 1.f) : std::clamp(v, 0.f, 1.f);
                    float l = linear ? v : toLinear(d);
                    size_t dst = size_t(c) * plane + y * size_t(p.width) + x;
                    p.display[dst] = roundBfloat(d);
                    p.model[dst] = roundBfloat(encodeHdr(l));
                }
            }
        }
    });
    return p;
}
std::vector<float> resizeArea(std::span<const float> src, int c, int h, int w, int oh, int ow) {
    geometry(src, c, h, w, oh, ow);
    std::vector<float> out(size_t(c) * oh * ow);
    parallelFor(size_t(c) * oh, 16, [&](size_t b, size_t e) {
        for (size_t cy = b; cy < e; ++cy) {
            int ch = int(cy) / oh, y = int(cy) % oh;
            int y0 = y * h / oh, y1 = ((y + 1) * h + oh - 1) / oh;
            for (int x = 0; x < ow; ++x) {
                int x0 = x * w / ow, x1 = ((x + 1) * w + ow - 1) / ow;
                float sum = 0.f;
                for (int iy = y0; iy < y1; ++iy) {
                    float row = 0.f;
                    for (int ix = x0; ix < x1; ++ix) row += src[(size_t(ch) * h + iy) * w + ix];
                    sum += row;
                }
                out[(size_t(ch) * oh + y) * ow + x] = sum / float(y1 - y0) / float(x1 - x0);
            }
        }
    });
    return out;
}
std::vector<float> resizeBilinear(std::span<const float> src, int c, int h, int w, int oh, int ow) {
    geometry(src, c, h, w, oh, ow);
    std::vector<float> out(size_t(c) * oh * ow);
    parallelFor(size_t(c) * oh, 16, [&](size_t b, size_t e) {
        for (size_t cy = b; cy < e; ++cy) {
            int ch = int(cy) / oh, y = int(cy) % oh;
            float fy = std::max(float(h) / oh * (y + 0.5f) - 0.5f, 0.f);
            int y0 = std::min(int(fy), h - 1), y1 = std::min(y0 + 1, h - 1);
            float wy = std::min(fy - y0, 1.f);
            for (int x = 0; x < ow; ++x) {
                float fx = std::max(float(w) / ow * (x + 0.5f) - 0.5f, 0.f);
                int x0 = std::min(int(fx), w - 1), x1 = std::min(x0 + 1, w - 1);
                float wx = std::min(fx - x0, 1.f);
                size_t base = size_t(ch) * h * w;
                float a = src[base + size_t(y0) * w + x0] * (1.f - wx) + src[base + size_t(y0) * w + x1] * wx;
                float bVal = src[base + size_t(y1) * w + x0] * (1.f - wx) + src[base + size_t(y1) * w + x1] * wx;
                out[(size_t(ch) * oh + y) * ow + x] = a * (1.f - wy) + bVal * wy;
            }
        }
    });
    return out;
}
}

#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace {
constexpr float knee = 0.008f;
constexpr float denominator = 8.2940497f;

__device__ int reflected(int coordinate, int length) {
    if (length == 1) return 0;
    const int period = 2 * length - 2;
    coordinate %= period;
    if (coordinate < 0) coordinate += period;
    return coordinate < length ? coordinate : period - coordinate;
}

__device__ float unit(float value) { return fminf(fmaxf(value, 0.f), 1.f); }

__device__ float srgbToLinear(float x) {
    return x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
}

__device__ float linearToSrgb(float x) {
    return x <= 0.0031308f ? x * 12.92f : 1.055f * powf(x, 1.f / 2.4f) - 0.055f;
}

__device__ unsigned short toBfloatBits(float value) {
    unsigned bits = __float_as_uint(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<unsigned short>(bits >> 16);
}

__device__ float fromBfloatBits(unsigned short bits) {
    return __uint_as_float(static_cast<unsigned>(bits) << 16);
}

__device__ float toBfloat(float value) {
    unsigned bits = __float_as_uint(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}
}

extern "C" __global__ void prepare_pixels(const float* rgba, size_t rgbaSize, const float* hint, size_t hintSize,
    float* image, size_t imageSize, float* display, size_t displaySize,
    unsigned width, unsigned height, unsigned paddedWidth, unsigned paddedHeight, unsigned inputLinear) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned plane = paddedWidth * paddedHeight;
    if (index >= plane || imageSize < 3ull * plane) return;
    const unsigned y = index / paddedWidth, x = index % paddedWidth;
    const int left = (paddedWidth - width) / 2, top = (paddedHeight - height) / 2;
    const unsigned source = reflected(int(y) - top, height) * width + reflected(int(x) - left, width);
    if (4ull * source + 3 >= rgbaSize) return;
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        float value = rgba[4 * source + c];
        value = isnan(value) ? 0.f : fminf(fmaxf(value, -1e30f), 1e30f);
        const float linear = inputLinear ? value : srgbToLinear(unit(value));
        if (displaySize >= 3ull * plane) {
            const float view = inputLinear ? unit(linearToSrgb(unit(value))) : unit(value);
            display[c * plane + index] = toBfloat(view);
        }
        image[c * plane + index] = toBfloat(asinhf(linear / knee) / denominator);
    }
    if (imageSize >= 4ull * plane) {
        const float mask = source < hintSize ? hint[source] : 0.f;
        image[3 * plane + index] = toBfloat(isfinite(mask) ? unit(mask) : 0.f);
    }
}

extern "C" __global__ void pack_pixels(const float* logits, size_t logitsSize, __half* packed, size_t packedSize,
    unsigned width, unsigned height, unsigned paddedWidth, unsigned paddedHeight) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned plane = paddedWidth * paddedHeight;
    if (index >= width * height || logitsSize < 4ull * plane || 4ull * index + 3 >= packedSize) return;
    const unsigned y = index / width + (paddedHeight - height) / 2;
    const unsigned x = index % width + (paddedWidth - width) / 2;
    const unsigned source = y * paddedWidth + x;
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c) {
        const float value = logits[(c + 1) * plane + source];
        packed[index * 4 + c] = __float2half_rn(isfinite(value) ? fminf(fmaxf(value, -65504.f), 65504.f) : 0.f);
    }
    const float alpha = logits[source];
    packed[index * 4 + 3] = __float2half_rn(isfinite(alpha) ? unit(alpha) : 0.f);
}

extern "C" __global__ void depatch_strip(const float* columns, size_t columnsSize, const float* bias, size_t channels,
    float* output, size_t outputSize, int patchesWide, int patchesHigh, int kernel, int stride, int padding,
    int outputWide, int outputHigh, int firstPatch, int firstY, int rows) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const int strip = rows * outputWide;
    if (index >= channels * strip) return;
    const int channel = index / strip;
    const int y = firstY + (index % strip) / outputWide, x = index % outputWide;
    const int py = y + padding, px = x + padding;
    const int lastRow = min(patchesHigh - 1, py / stride), lastColumn = min(patchesWide - 1, px / stride);
    float pixel = bias[channel];
    for (int r = max(firstPatch, (py - kernel + stride) / stride); r <= lastRow; ++r) {
        for (int c = max(0, (px - kernel + stride) / stride); c <= lastColumn; ++c) {
            const size_t position = ((size_t(r - firstPatch) * patchesWide + c) * channels + channel) * kernel * kernel
                + (py - r * stride) * kernel + px - c * stride;
            if (position < columnsSize) pixel = __fadd_rn(pixel, columns[position]);
        }
    }
    const size_t target = (size_t(channel) * outputHigh + y) * outputWide + x;
    if (target < outputSize) output[target] = pixel;
}

extern "C" __global__ void im2col_strip(const float* input, size_t inputSize, unsigned short* output, size_t outputSize,
    unsigned n, unsigned c, unsigned h, unsigned w, unsigned kernel, unsigned stride, unsigned padding,
    unsigned ow, unsigned channelsLast, unsigned firstOy, unsigned stripOh) {
    const unsigned cols = c * kernel * kernel;
    const unsigned rowsPerFrame = stripOh * ow;
    const unsigned totalRows = n * rowsPerFrame;
    const unsigned taps = kernel * kernel;
    for (unsigned row = blockIdx.x; row < totalRows; row += gridDim.x) {
        const unsigned frame = row / rowsPerFrame;
        const unsigned rem = row - frame * rowsPerFrame;
        const unsigned oy = firstOy + rem / ow;
        const unsigned ox = rem % ow;
        const int baseY = int(oy * stride) - int(padding);
        const int baseX = int(ox * stride) - int(padding);
        const size_t outBase = size_t(row) * cols;
        for (unsigned col = threadIdx.x; col < cols; col += blockDim.x) {
            unsigned ch, ky, kx;
            if (channelsLast) {
                const unsigned tap = col / c;
                ch = col - tap * c;
                ky = tap / kernel;
                kx = tap - ky * kernel;
            } else {
                ch = col / taps;
                const unsigned tap = col - ch * taps;
                ky = tap / kernel;
                kx = tap - ky * kernel;
            }
            const int iy = baseY + int(ky);
            const int ix = baseX + int(kx);
            float value = 0.f;
            if (unsigned(iy) < h && unsigned(ix) < w) {
                const size_t src = channelsLast
                    ? (((size_t(frame) * h + unsigned(iy)) * w + unsigned(ix)) * c + ch)
                    : (((size_t(frame) * c + ch) * h + unsigned(iy)) * w + unsigned(ix));
                if (src < inputSize) value = input[src];
            }
            if (outBase + col < outputSize) output[outBase + col] = toBfloatBits(value);
        }
    }
}

extern "C" __global__ void norm_bf16_strip(const float* input, size_t inputSize, const float* weight, size_t weightSize,
    unsigned short* output, size_t outputSize, unsigned lead, unsigned c, float eps,
    unsigned h, unsigned w, unsigned fullSh, unsigned fullSw, unsigned shiftY, unsigned shiftX,
    unsigned gy0, unsigned stripH) {
    const unsigned warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const unsigned lane = threadIdx.x & 31u;
    const unsigned stripPlane = stripH * fullSw;
    const unsigned totalPixels = lead * stripPlane;
    if (warp >= totalPixels || c > weightSize) return;
    const unsigned frame = warp / stripPlane;
    const unsigned rem = warp % stripPlane;
    const unsigned gy = gy0 + rem / fullSw;
    const unsigned gx = rem % fullSw;
    const unsigned srcY = (gy + shiftY) % fullSh;
    const unsigned srcX = (gx + shiftX) % fullSw;
    const size_t dstBase = size_t(warp) * c;
    if (srcY >= h || srcX >= w) {
        for (unsigned ch = lane; ch < c; ch += 32u) {
            if (dstBase + ch < outputSize) output[dstBase + ch] = 0;
        }
        return;
    }
    const size_t srcBase = ((size_t(frame) * h + srcY) * w + srcX) * c;
    float sumSq = 0.f;
    for (unsigned ch = lane; ch < c; ch += 32u) {
        if (srcBase + ch < inputSize) {
            const float v = input[srcBase + ch];
            sumSq += v * v;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sumSq += __shfl_xor_sync(0xffffffffu, sumSq, offset);
    float invRms = 0.f;
    const float denom = sumSq / float(c) + eps;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(invRms) : "f"(denom));
    for (unsigned ch = lane; ch < c; ch += 32u) {
        if (srcBase + ch < inputSize && dstBase + ch < outputSize) {
            output[dstBase + ch] = toBfloatBits(input[srcBase + ch] * invRms * weight[ch]);
        }
    }
}

extern "C" __global__ void unshift_add_strip(float* frames, size_t framesSize, const unsigned short* add, size_t addSize,
    unsigned lead, unsigned c, unsigned h, unsigned w, unsigned fullSh, unsigned fullSw,
    unsigned shiftY, unsigned shiftX, unsigned gy0, unsigned stripH) {
    const size_t stripPlane = size_t(stripH) * fullSw;
    const size_t total = size_t(lead) * stripPlane * c;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total && idx < addSize; idx += step) {
        const size_t pixel = idx / c;
        const unsigned ch = unsigned(idx % c);
        const unsigned frame = unsigned(pixel / stripPlane);
        const unsigned rem = unsigned(pixel % stripPlane);
        const unsigned gy = gy0 + rem / fullSw;
        const unsigned gx = rem % fullSw;
        const unsigned dstY = (gy + shiftY) % fullSh;
        const unsigned dstX = (gx + shiftX) % fullSw;
        if (dstY < h && dstX < w) {
            const size_t dst = ((size_t(frame) * h + dstY) * w + dstX) * c + ch;
            if (dst < framesSize) frames[dst] += fromBfloatBits(add[idx]);
        }
    }
}

extern "C" __global__ void extract_rows_bf16(const unsigned short* src, size_t srcSize, unsigned short* dst, size_t dstSize,
    unsigned lead, unsigned inH, unsigned outH, unsigned rowOffset, unsigned rowElems) {
    const size_t total = size_t(lead) * outH * rowElems;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total && idx < dstSize; idx += step) {
        const size_t rowGlobal = idx / rowElems;
        const unsigned elem = unsigned(idx % rowElems);
        const unsigned frame = unsigned(rowGlobal / outH);
        const unsigned row = unsigned(rowGlobal % outH);
        const size_t srcIdx = (size_t(frame) * inH + (rowOffset + row)) * rowElems + elem;
        if (srcIdx < srcSize) dst[idx] = src[srcIdx];
    }
}

extern "C" __global__ void extract_rect_bf16(const unsigned short* src, size_t srcSize, unsigned short* dst, size_t dstSize,
    unsigned lead, unsigned inH, unsigned inW, unsigned outH, unsigned outW, unsigned yOff, unsigned xOff, unsigned c) {
    const unsigned totalPixels = lead * outH * outW;
    const unsigned outPlane = outH * outW;
    for (unsigned pixel = blockIdx.x; pixel < totalPixels; pixel += gridDim.x) {
        const unsigned frame = pixel / outPlane;
        const unsigned rem = pixel - frame * outPlane;
        const unsigned ly = rem / outW;
        const unsigned lx = rem - ly * outW;
        const size_t srcBase = ((size_t(frame) * inH + (yOff + ly)) * inW + (xOff + lx)) * c;
        const size_t dstBase = size_t(pixel) * c;
        for (unsigned ch = threadIdx.x; ch < c; ch += blockDim.x) {
            if (srcBase + ch < srcSize && dstBase + ch < dstSize) dst[dstBase + ch] = src[srcBase + ch];
        }
    }
}

extern "C" __global__ void gather_rect_f32(const float* src, size_t srcSize, float* dst, size_t dstSize,
    unsigned lead, unsigned h, unsigned w, unsigned c, unsigned y0, unsigned x0, unsigned sh, unsigned sw) {
    const size_t total = size_t(lead) * sh * sw * c;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total && idx < dstSize; idx += step) {
        const size_t pixel = idx / c;
        const unsigned ch = unsigned(idx % c);
        const unsigned frame = unsigned(pixel / (size_t(sh) * sw));
        const unsigned rem = unsigned(pixel % (size_t(sh) * sw));
        const unsigned ly = rem / sw, lx = rem % sw;
        const size_t s = ((size_t(frame) * h + (y0 + ly)) * w + (x0 + lx)) * c + ch;
        if (s < srcSize) dst[idx] = src[s];
    }
}

extern "C" __global__ void scatter_add_rect_f32(const float* src, size_t srcSize, float* dst, size_t dstSize,
    unsigned lead, unsigned h, unsigned w, unsigned c, unsigned y0, unsigned x0, unsigned sh, unsigned sw) {
    const size_t total = size_t(lead) * sh * sw * c;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total && idx < srcSize; idx += step) {
        const size_t pixel = idx / c;
        const unsigned ch = unsigned(idx % c);
        const unsigned frame = unsigned(pixel / (size_t(sh) * sw));
        const unsigned rem = unsigned(pixel % (size_t(sh) * sw));
        const unsigned ly = rem / sw, lx = rem % sw;
        const size_t d = ((size_t(frame) * h + (y0 + ly)) * w + (x0 + lx)) * c + ch;
        if (d < dstSize) dst[d] += src[idx];
    }
}

extern "C" __global__ void scatter_rect_channels_bf16(const unsigned short* src, size_t srcSize, unsigned short* dst, size_t dstSize,
    unsigned lead, unsigned h, unsigned w, unsigned ld, unsigned y0, unsigned x0, unsigned sh, unsigned sw,
    unsigned chStart, unsigned chCount, unsigned copyTail) {
    const unsigned copyCols = chCount + (copyTail ? 8u : 0u);
    const size_t total = size_t(lead) * sh * sw * copyCols;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const size_t pixel = idx / copyCols;
        const unsigned k = unsigned(idx % copyCols);
        const unsigned ch = k < chCount ? (chStart + k) : (ld - 8u + (k - chCount));
        const unsigned frame = unsigned(pixel / (size_t(sh) * sw));
        const unsigned rem = unsigned(pixel % (size_t(sh) * sw));
        const unsigned ly = rem / sw, lx = rem % sw;
        const size_t s = pixel * ld + ch;
        const size_t d = ((size_t(frame) * h + (y0 + ly)) * w + (x0 + lx)) * ld + ch;
        if (s < srcSize && d < dstSize) dst[d] = src[s];
    }
}

namespace {
__device__ inline float signedToLinear(float x) {
    const float a = fabsf(x);
    const float lin = a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f);
    return copysignf(lin, x);
}

__device__ inline float signedToDisplay(float x) {
    const float a = fabsf(x);
    const float disp = a <= 0.0031308f ? a * 12.92f : 1.055f * powf(a, 1.f / 2.4f) - 0.055f;
    return copysignf(disp, x);
}

__device__ inline float decodeHdrDev(float x) {
    const float v = sinhf(x * denominator) * knee;
    return isnan(v) ? 0.f : fminf(fmaxf(v, -1e30f), 1e30f);
}

__device__ inline float sdrViewDev(float x) {
    return unit(signedToDisplay(unit(x)));
}

__device__ inline void rotateHueDev(float& r, float& g, float& bl, float a, float b, float c, bool inverse) {
    const float rb = inverse ? c : b;
    const float rc = inverse ? b : c;
    const float nr = a * r + rb * g + rc * bl;
    const float ng = rc * r + a * g + rb * bl;
    const float nb = rb * r + rc * g + a * bl;
    r = nr; g = ng; bl = nb;
}

__device__ inline float neutralFillDev(float channel, float fill, float grey, float screenBefore) {
    const float filled = (channel < 0.f || grey < 0.f)
        ? (channel + fill)
        : (channel + fill * (grey / fmaxf(channel, 1e-6f)));
    return channel < screenBefore ? fminf(filled, screenBefore) : filled;
}

__device__ inline bool despillChannelsDev(float& r, float& g, float& bl, float strength, unsigned method, unsigned screen) {
    float ch[3]{r, g, bl};
    const int s = int(screen);
    const int o1 = s == 0 ? 1 : 0;
    const int o2 = s == 2 ? 1 : 2;
    const float spillCh = ch[s], a = ch[o1], b = ch[o2];
    const float limit = method == 1u ? fmaxf(a, b) : (a + b) * 0.5f;
    const float spill = spillCh - limit;
    if (spill <= 0.f) return false;
    const float eff = spill * strength;
    const float newSpillCh = spillCh - eff;
    ch[s] = newSpillCh;
    if (method == 2u) {
        const float grey = (a + newSpillCh + b) / 3.f;
        const float fill = eff * 0.5f;
        ch[o1] = neutralFillDev(a, fill, grey, spillCh);
        ch[o2] = neutralFillDev(b, fill, grey, spillCh);
    } else {
        ch[o1] = a + eff * 0.5f;
        ch[o2] = b + eff * 0.5f;
    }
    r = ch[0]; g = ch[1]; bl = ch[2];
    return true;
}

__device__ inline uint64_t wymixDev(uint64_t a, uint64_t b) {
    return (a * b) ^ __umul64hi(a, b);
}

__device__ inline uint64_t rotl64Dev(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

__device__ inline uint64_t load64Dev(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) return *reinterpret_cast<const uint64_t*>(p);
    uint64_t v = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (i * 8);
    return v;
}
} // namespace

extern "C" __global__ void ofx_unpack_source_cuda(const uint8_t* srcBytes, size_t srcByteSize,
    float* dstRgba, size_t dstElems, unsigned width, unsigned height, unsigned rowBytes,
    unsigned channels, unsigned premultiplied) {
    const size_t totalPixels = size_t(width) * height;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t pixel = size_t(blockIdx.x) * blockDim.x + threadIdx.x; pixel < totalPixels; pixel += step) {
        const unsigned y = unsigned(pixel / width);
        const unsigned x = unsigned(pixel - size_t(y) * width);
        const unsigned srcY = height - 1u - y;
        const size_t byteOff = size_t(srcY) * rowBytes + size_t(x) * channels * sizeof(float);
        if (byteOff + size_t(channels) * sizeof(float) > srcByteSize || pixel * 4 + 3 >= dstElems) continue;
        const float* s = reinterpret_cast<const float*>(srcBytes + byteOff);
        float a = channels == 4u ? s[3] : 1.f;
        a = isfinite(a) ? unit(a) : 0.f;
        const float inv = premultiplied ? (a > 1e-8f ? 1.f / a : 0.f) : 1.f;
        dstRgba[pixel * 4 + 0] = s[0] * inv;
        dstRgba[pixel * 4 + 1] = s[1] * inv;
        dstRgba[pixel * 4 + 2] = s[2] * inv;
        dstRgba[pixel * 4 + 3] = a;
    }
}

extern "C" __global__ void ofx_probe_hint_rgba_cuda(const uint8_t* srcBytes, size_t srcByteSize,
    unsigned* outFlags, size_t outFlagsCount, unsigned rowBytes,
    unsigned offX, unsigned offY, unsigned interW, unsigned interH) {
    if (outFlagsCount < 2u) return;
    const size_t total = size_t(interW) * interH;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    unsigned localNonOpaque = 0u;
    unsigned localNonWhiteRed = 0u;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        if (localNonOpaque && localNonWhiteRed) break;
        const unsigned y = unsigned(idx / interW);
        const unsigned x = unsigned(idx - size_t(y) * interW);
        const size_t byteOff = size_t(offY + y) * rowBytes + size_t(offX + x) * 4u * sizeof(float);
        if (byteOff + 4u * sizeof(float) > srcByteSize) continue;
        const float* p = reinterpret_cast<const float*>(srcBytes + byteOff);
        const float r = p[0];
        const float a = p[3];
        if (!(isfinite(a) && a >= 0.999f && a <= 1.001f)) localNonOpaque = 1u;
        if (isfinite(r) && r < 0.999f) localNonWhiteRed = 1u;
    }
    if (localNonOpaque && outFlags[0] == 0u) atomicOr(&outFlags[0], 1u);
    if (localNonWhiteRed && outFlags[1] == 0u) atomicOr(&outFlags[1], 1u);
}

extern "C" __global__ void ofx_unpack_hint_cuda(const uint8_t* srcBytes, size_t srcByteSize,
    float* dstHint, size_t dstElems, unsigned dstW, unsigned dstH, unsigned rowBytes,
    unsigned channels, unsigned channelIdx,
    int srcX0, int srcY1, int hintX0, int hintY0, int hintX1, int hintY1) {
    const size_t totalPixels = size_t(dstW) * dstH;
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t pixel = size_t(blockIdx.x) * blockDim.x + threadIdx.x; pixel < totalPixels; pixel += step) {
        if (pixel >= dstElems) continue;
        const unsigned y = unsigned(pixel / dstW);
        const unsigned x = unsigned(pixel - size_t(y) * dstW);
        const int ofxX = srcX0 + int(x);
        const int ofxY = srcY1 - 1 - int(y);
        if (ofxX < hintX0 || ofxX >= hintX1 || ofxY < hintY0 || ofxY >= hintY1) {
            dstHint[pixel] = 0.f;
            continue;
        }
        const unsigned hx = unsigned(ofxX - hintX0);
        const unsigned hy = unsigned(ofxY - hintY0);
        const size_t byteOff = size_t(hy) * rowBytes + (size_t(hx) * channels + channelIdx) * sizeof(float);
        if (byteOff + sizeof(float) > srcByteSize) {
            dstHint[pixel] = 0.f;
            continue;
        }
        dstHint[pixel] = *reinterpret_cast<const float*>(srcBytes + byteOff);
    }
}

extern "C" __global__ void fast_hash_blocks_cuda(const uint8_t* data, size_t totalBytes,
    uint64_t* outPartials, size_t outWords, unsigned seedLo, unsigned seedHi, unsigned blockCount) {
    const unsigned b = blockIdx.x;
    if (threadIdx.x != 0 || b >= blockCount || size_t(b) * 2 + 1 >= outWords) return;
    constexpr size_t kBlock = size_t(4) << 20;
    const uint64_t baseSeed = uint64_t(seedLo) | (uint64_t(seedHi) << 32);
    const uint64_t seed = blockCount == 1u ? baseSeed : (baseSeed ^ (uint64_t(b) * 0x9e3779b97f4a7c15ull));
    const size_t offset = size_t(b) * kBlock;
    const size_t len = offset < totalBytes ? min(kBlock, totalBytes - offset) : 0;

    constexpr uint64_t k0 = 0xa0761d6478bd642full;
    constexpr uint64_t k1 = 0xe7037ed1a0b428dbull;
    constexpr uint64_t k2 = 0x8ebc6af09c88c6e3ull;
    constexpr uint64_t k3 = 0x589965cc75374cc3ull;
    uint64_t s0 = seed ^ k0;
    uint64_t s1 = seed ^ k1;
    uint64_t s2 = seed ^ k2;
    uint64_t s3 = seed ^ k3;

    const uint8_t* p = data + offset;
    size_t remaining = len;
    while (remaining >= 64) {
        s0 = wymixDev(load64Dev(p + 0) ^ s0, load64Dev(p + 8) ^ k0);
        s1 = wymixDev(load64Dev(p + 16) ^ s1, load64Dev(p + 24) ^ k1);
        s2 = wymixDev(load64Dev(p + 32) ^ s2, load64Dev(p + 40) ^ k2);
        s3 = wymixDev(load64Dev(p + 48) ^ s3, load64Dev(p + 56) ^ k3);
        p += 64;
        remaining -= 64;
    }
    while (remaining >= 16) {
        s0 = wymixDev(load64Dev(p) ^ s0, load64Dev(p + 8) ^ k1);
        p += 16;
        remaining -= 16;
    }
    if (remaining >= 8) {
        s1 = wymixDev(load64Dev(p) ^ s1, k2);
        p += 8;
        remaining -= 8;
    }
    if (remaining > 0) {
        uint64_t tail = 0;
        for (size_t i = 0; i < remaining; ++i) tail |= uint64_t(p[i]) << (i * 8);
        s2 = wymixDev(tail ^ s2, k3 ^ uint64_t(remaining));
    }
    outPartials[size_t(b) * 2 + 0] = wymixDev(s0 ^ s2, s1 ^ uint64_t(len) ^ k0);
    outPartials[size_t(b) * 2 + 1] = wymixDev(s1 ^ s3, s2 ^ rotl64Dev(uint64_t(len), 17u) ^ k3);
}

extern "C" __global__ void ofx_apply_look_cuda(const uint8_t* srcBytes, size_t srcByteSize,
    const __half* predHalf, size_t predElems, uint8_t* dstBytes, size_t dstByteSize,
    unsigned srcRowBytes, unsigned srcChannels, unsigned srcPremult,
    int srcB0, int srcB1, int srcB2, int srcB3,
    unsigned dstRowBytes, int dstB0, int dstB1,
    int left, int right, int bottom, int top,
    unsigned flags, float despillAmt, float dA, float dB, float dC) {
    const int winW = right - left;
    const int winH = top - bottom;
    if (winW <= 0 || winH <= 0) return;
    const size_t total = size_t(winW) * size_t(winH);
    const size_t step = size_t(gridDim.x) * blockDim.x;
    const int srcW = srcB2 - srcB0;

    const bool inLinear = (flags & 1u) != 0u;
    const bool outLinear = (flags & 2u) != 0u;
    const bool whitePoint = (flags & 4u) != 0u;
    const bool preserveOrig = (flags & 8u) != 0u;
    const unsigned mode = (flags >> 4) & 7u;
    const unsigned dMethod = (flags >> 7) & 3u;
    const unsigned dScreen = (flags >> 9) & 3u;
    const bool dRotated = (flags & (1u << 11)) != 0u;
    const bool dNoHue = (flags & (1u << 12)) != 0u;

    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int lx = int(idx % size_t(winW));
        const int ly = int(idx / size_t(winW));
        const int x = left + lx;
        const int y = bottom + ly;
        const size_t dstOff = size_t(y - dstB1) * dstRowBytes + size_t(x - dstB0) * 16;
        if (dstOff + 16 > dstByteSize) continue;
        float* dst = reinterpret_cast<float*>(dstBytes + dstOff);

        if (x < srcB0 || x >= srcB2 || y < srcB1 || y >= srcB3) {
            dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f;
            continue;
        }
        const int sx = x - srcB0;
        const int syBot = y - srcB1;
        const int syTop = srcB3 - 1 - y;
        const size_t srcOff = size_t(syBot) * srcRowBytes + size_t(sx) * srcChannels * sizeof(float);
        if (srcOff + size_t(srcChannels) * sizeof(float) > srcByteSize) continue;
        const float* s = reinterpret_cast<const float*>(srcBytes + srcOff);
        float sa = srcChannels == 4u ? s[3] : 1.f;
        sa = isfinite(sa) ? unit(sa) : 0.f;
        const float inv = srcPremult ? (sa > 1e-8f ? 1.f / sa : 0.f) : 1.f;
        const float sr = s[0] * inv, sg = s[1] * inv, sb = s[2] * inv;

        if (mode == 3u) { // Original
            const float sc = srcPremult ? sa : 1.f;
            dst[0] = sr * sc; dst[1] = sg * sc; dst[2] = sb * sc; dst[3] = sa;
            continue;
        }

        const size_t pIdx = (size_t(syTop) * size_t(srcW) + size_t(sx)) * 4;
        if (pIdx + 3 >= predElems) continue;
        float m = __half2float(predHalf[pIdx + 3]);
        if (whitePoint) m = fminf(m * (256.f / 255.f), 1.f);
        const float alpha = m * unit(sa);

        if (mode == 1u) { // Matte
            dst[0] = alpha; dst[1] = alpha; dst[2] = alpha; dst[3] = 1.f;
        } else if (mode == 4u) { // SourceMatte
            dst[0] = sr; dst[1] = sg; dst[2] = sb; dst[3] = alpha;
        } else { // Cutout (0) or Foreground (2)
            float r, g, b;
            if (preserveOrig && m > 0.95f) {
                if (inLinear == outLinear) {
                    r = sr; g = sg; b = sb;
                } else if (outLinear) {
                    r = signedToLinear(sr); g = signedToLinear(sg); b = signedToLinear(sb);
                } else {
                    r = sdrViewDev(sr); g = sdrViewDev(sg); b = sdrViewDev(sb);
                }
            } else {
                const float hr = decodeHdrDev(__half2float(predHalf[pIdx + 0]));
                const float hg = decodeHdrDev(__half2float(predHalf[pIdx + 1]));
                const float hb = decodeHdrDev(__half2float(predHalf[pIdx + 2]));
                if (outLinear) {
                    r = hr; g = hg; b = hb;
                } else {
                    r = unit(signedToDisplay(fmaxf(hr, 0.f)));
                    g = unit(signedToDisplay(fmaxf(hg, 0.f)));
                    b = unit(signedToDisplay(fmaxf(hb, 0.f)));
                }
            }
            if (despillAmt > 0.f && !dNoHue) {
                if (!dRotated) {
                    despillChannelsDev(r, g, b, despillAmt, dMethod, dScreen);
                } else {
                    float tr = r, tg = g, tb = b;
                    rotateHueDev(tr, tg, tb, dA, dB, dC, false);
                    if (despillChannelsDev(tr, tg, tb, despillAmt, dMethod, dScreen)) {
                        rotateHueDev(tr, tg, tb, dA, dB, dC, true);
                        r = tr; g = tg; b = tb;
                    }
                }
            }
            const float scale = (mode == 0u) ? alpha : 1.f;
            dst[0] = r * scale;
            dst[1] = g * scale;
            dst[2] = b * scale;
            dst[3] = alpha;
        }
    }
}

extern "C" __global__ void ofx_passthrough_cuda(const uint8_t* srcBytes, size_t srcByteSize,
    uint8_t* dstBytes, size_t dstByteSize,
    unsigned srcRowBytes, unsigned srcChannels, unsigned srcPremult,
    int srcB0, int srcB1, int srcB2, int srcB3,
    unsigned dstRowBytes, int dstB0, int dstB1,
    int left, int right, int bottom, int top, unsigned outPremult) {
    const int winW = right - left;
    const int winH = top - bottom;
    if (winW <= 0 || winH <= 0) return;
    const size_t total = size_t(winW) * size_t(winH);
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int lx = int(idx % size_t(winW));
        const int ly = int(idx / size_t(winW));
        const int x = left + lx;
        const int y = bottom + ly;
        const size_t dstOff = size_t(y - dstB1) * dstRowBytes + size_t(x - dstB0) * 16;
        if (dstOff + 16 > dstByteSize) continue;
        float* dst = reinterpret_cast<float*>(dstBytes + dstOff);
        if (x < srcB0 || x >= srcB2 || y < srcB1 || y >= srcB3) {
            dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f;
            continue;
        }
        const size_t srcOff = size_t(y - srcB1) * srcRowBytes + size_t(x - srcB0) * srcChannels * sizeof(float);
        if (srcOff + size_t(srcChannels) * sizeof(float) > srcByteSize) continue;
        const float* s = reinterpret_cast<const float*>(srcBytes + srcOff);
        float a = srcChannels == 4u ? s[3] : 1.f;
        a = isfinite(a) ? unit(a) : 0.f;
        const float inv = srcPremult ? (a > 1e-8f ? 1.f / a : 0.f) : 1.f;
        const float sc = outPremult ? a : 1.f;
        dst[0] = s[0] * inv * sc;
        dst[1] = s[1] * inv * sc;
        dst[2] = s[2] * inv * sc;
        dst[3] = a;
    }
}

extern "C" __global__ void ofx_pack_frame_cuda(const float* srcRgba, size_t srcElems,
    uint8_t* dstBytes, size_t dstByteSize,
    int srcB0, int srcB1, int srcB2, int srcB3,
    unsigned dstRowBytes, int dstB0, int dstB1,
    int left, int right, int bottom, int top) {
    const int winW = right - left;
    const int winH = top - bottom;
    if (winW <= 0 || winH <= 0) return;
    const size_t total = size_t(winW) * size_t(winH);
    const size_t step = size_t(gridDim.x) * blockDim.x;
    const int srcW = srcB2 - srcB0;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int lx = int(idx % size_t(winW));
        const int ly = int(idx / size_t(winW));
        const int x = left + lx;
        const int y = bottom + ly;
        const size_t dstOff = size_t(y - dstB1) * dstRowBytes + size_t(x - dstB0) * 16;
        if (dstOff + 16 > dstByteSize) continue;
        float* dst = reinterpret_cast<float*>(dstBytes + dstOff);
        if (x < srcB0 || x >= srcB2 || y < srcB1 || y >= srcB3) {
            dst[0] = 0.f; dst[1] = 0.f; dst[2] = 0.f; dst[3] = 0.f;
            continue;
        }
        const size_t pIdx = (size_t(srcB3 - 1 - y) * size_t(srcW) + size_t(x - srcB0)) * 4;
        if (pIdx + 3 >= srcElems) continue;
        dst[0] = srcRgba[pIdx + 0];
        dst[1] = srcRgba[pIdx + 1];
        dst[2] = srcRgba[pIdx + 2];
        dst[3] = srcRgba[pIdx + 3];
    }
}

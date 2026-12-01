#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ckn {
enum class InternalResolution { Full, TwoThirds, Half, Quarter };

struct Frame {
    int width = 0, height = 0;
    std::vector<float> rgba;
    void validate() const;
};

struct Prepared {
    int width = 0, height = 0, left = 0, top = 0;
    std::vector<float> model, display;
};

float toLinear(float value);
float toDisplay(float value);
double srgbToLinearDouble(double value);
float encodeHdr(float value);
float decodeHdr(float value);
float roundBfloat(float value);
uint16_t toHalf(float value);
float fromHalf(uint16_t value);
int reflect(int coordinate, int length);
int internalExtent(int full, InternalResolution tier);
Frame downscaleFrame(const Frame& source, InternalResolution tier);
std::vector<float> downscaleHint(std::span<const float> hint, int width, int height, InternalResolution tier);
std::vector<uint16_t> upscaleHalfRgba(std::span<const uint16_t> src, int srcWidth, int srcHeight, int dstWidth, int dstHeight);
Prepared prepare(const Frame& frame, bool linear);
std::vector<float> resizeArea(std::span<const float> planes, int channels, int height, int width, int outHeight, int outWidth);
std::vector<float> resizeBilinear(std::span<const float> planes, int channels, int height, int width, int outHeight, int outWidth);
}

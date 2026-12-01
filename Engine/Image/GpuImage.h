#pragma once
#include "Engine/Gpu/GpuContext.h"
#include "Image.h"

namespace ckn {
void prepareGpuFrame(GpuContext& gpu, const Frame& source, std::span<const float> mask, bool inputLinear,
                     const GpuTensor& image, const GpuTensor* display = nullptr);
void packGpuPixelsInto(GpuContext& gpu, const GpuTensor& logits, const GpuTensor& packed, int width, int height);
std::vector<uint16_t> packGpuPixels(GpuContext& gpu, const GpuTensor& logits, int width, int height);
}

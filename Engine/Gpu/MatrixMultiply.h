#pragma once
#include "GpuContext.h"
namespace ckn {
void matrixMultiply(GpuContext& gpu, const GpuTensor& input, const GpuTensor& weights, const GpuTensor* bias,
                    const GpuTensor& output, bool accumulate = false, size_t outputStride = 0, size_t outputOffset = 0);
}

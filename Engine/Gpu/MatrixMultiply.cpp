#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include "MatrixMultiply.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace ckn {
namespace {
bool useFastFp16TcGemm() {
    static const bool enabled = [] {
        char buf[16]{};
        return !(GetEnvironmentVariableA("CKN_NO_FAST_GEMM", buf, sizeof(buf)) > 0 && buf[0] != '0');
    }();
    return enabled;
}
}
void matrixMultiply(GpuContext& gpu, const GpuTensor& x, const GpuTensor& weights, const GpuTensor* bias,
                    const GpuTensor& output, bool accumulate, size_t outputStride, size_t outputOffset) {
    if (weights.shape.size() != 2) throw std::invalid_argument("Matrix weights must be [out, in]");
    const size_t n = weights.shape[0], k = weights.shape[1], rows = x.count() / k;
    const size_t stride = outputStride ? outputStride : output.shape.back();
    if (x.count() != rows * k || output.count() != rows * stride || outputOffset > stride || n > stride - outputOffset)
        throw std::invalid_argument("Matrix multiply geometry mismatch");
    if (bias && (bias->type != ScalarType::Float32 || bias->count() != n)) throw std::invalid_argument("Matrix bias geometry mismatch");

    const char* dtype = output.type == ScalarType::Float32 ? "f32" : "bf16";
    const char* accStr = accumulate ? "_acc" : "";
    const char* biasStr = bias ? "_bias" : "";
    auto words = [](const GpuTensor& t) { return KernelArg::buffer(t.address, t.bytes() / 4); };
    const std::array<KernelArg, 10> args{
        words(x), words(weights), bias ? KernelArg::tensor(*bias) : KernelArg::buffer(weights.address, 0), words(output),
        KernelArg::integer(rows), KernelArg::integer(n), KernelArg::integer(k),
        KernelArg::integer(stride), KernelArg::integer(outputOffset), KernelArg::integer(k)};
    const size_t lanes = 16 / scalarBytes(output.type);
    char nameBuf[64];
    if (x.type == ScalarType::Bfloat16 && weights.type == ScalarType::Bfloat16 && k % 8 == 0 && stride % lanes == 0 && outputOffset % lanes == 0) {
        // High-throughput 2x-rate FP16 Tensor Core GEMM (BF16 I/O, zero extra VRAM, Ampere/Ada/Blackwell).
        // Outperforms ck_gemm (~122 TFLOPS vs ~91 TFLOPS) whenever N >= 2048 and rows >= 2048.
        if (useFastFp16TcGemm() && rows >= 2048 && n >= 2048 && k >= 512 && (n & 1u) == 0 &&
            (x.address & 15ull) == 0 && (weights.address & 15ull) == 0 && (output.address & 15ull) == 0) {
            const std::array<KernelArg, 9> fargs{
                KernelArg::buffer(x.address, x.count() / 8),
                KernelArg::buffer(weights.address, weights.count() / 8),
                bias ? KernelArg::tensor(*bias) : KernelArg::buffer(weights.address, 0),
                words(output),
                KernelArg::integer(rows), KernelArg::integer(n), KernelArg::integer(k),
                KernelArg::integer(stride), KernelArg::integer(outputOffset)};
            const int flen = std::snprintf(nameBuf, sizeof(nameBuf), "gemm_fp16tc_%s%s%s", dtype, accStr, biasStr);
            const size_t grid = ((rows + 127) / 128) * ((n + 127) / 128);
            gpu.launch("flash_attn", std::string_view(nameBuf, size_t(flen)), grid, 1, 1, 128, 0, fargs);
            return;
        }
        const char* tile = n <= 16 ? "thin" : rows <= 64 ? "small" : "square";
        const size_t bm = n <= 16 ? 128 : rows <= 64 ? 64 : 128;
        const size_t bn = n <= 16 ? 16 : rows <= 64 ? 64 : 128;
        const unsigned stages = (n <= 16 || rows <= 64) ? 4u : 3u;
        const unsigned width = n <= 16 ? 16u : 32u;
        const unsigned shared = std::max(unsigned(stages * (bm + bn) * 64), 8u * 16 * (4 * width + 16));
        const int len = std::snprintf(nameBuf, sizeof(nameBuf), "gemm_%s_%s%s%s", tile, dtype, accStr, biasStr);
        gpu.launch("ck_gemm", std::string_view(nameBuf, size_t(len)),
                   ((rows + bm - 1) / bm) * ((n + bn - 1) / bn), 1, 1, 256, shared, args);
    } else {
        if (output.type != ScalarType::Float32 || (x.type == ScalarType::Float32) != (weights.type == ScalarType::Float32))
            throw std::runtime_error("Unsupported matrix precision combination");
        const char* inStr = x.type == ScalarType::Float32 ? "f32in_" : "";
        const int len = std::snprintf(nameBuf, sizeof(nameBuf), "any_%s%s%s%s", inStr, dtype, accStr, biasStr);
        gpu.launch("ck_gemm", std::string_view(nameBuf, size_t(len)),
                   (n + 63) / 64, (rows + 63) / 64, 1, 256, 2 * 16 * 68 * 4, args);
    }
}
}

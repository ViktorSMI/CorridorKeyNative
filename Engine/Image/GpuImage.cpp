#include "GpuImage.h"
#include <array>
#include <optional>
#include <stdexcept>

namespace ckn {
void prepareGpuFrame(GpuContext& gpu, const Frame& source, std::span<const float> mask, bool inputLinear,
                     const GpuTensor& image, const GpuTensor* display) {
    source.validate();
    if (image.shape.size() != 3 || (image.shape[0] != 4 && (image.shape[0] != 3 || !mask.empty())) ||
        image.type != ScalarType::Float32)
        throw std::invalid_argument("Expected a float32 image batch slice");
    const auto h = image.shape[1], w = image.shape[2];
    if (h < size_t(source.height) || w < size_t(source.width) ||
        (display && (display->shape != Shape{3, h, w} || display->type != ScalarType::Float32)))
        throw std::invalid_argument("Invalid GPU padding geometry");
    auto rgba = gpu.upload(source.rgba, {size_t(source.height), size_t(source.width), 4}, ScalarType::Float32);
    std::optional<GpuTensor> hint;
    if (!mask.empty()) {
        if (mask.size() != size_t(source.height) * source.width) throw std::invalid_argument("Invalid alpha hint geometry");
        hint = gpu.upload(mask, {size_t(source.height), size_t(source.width)}, ScalarType::Float32);
    }
    using Arg = KernelArg;
    const std::array args{Arg::tensor(rgba), hint ? Arg::tensor(*hint) : Arg::buffer(0, 0), Arg::tensor(image),
        display ? Arg::tensor(*display) : Arg::buffer(0, 0),
        Arg::integer(source.width), Arg::integer(source.height), Arg::integer(w), Arg::integer(h), Arg::integer(inputLinear)};
    gpu.launch("pixels", "prepare_pixels", (h * w + 255) / 256, 1, 1, 256, 0, args);
}

void packGpuPixelsInto(GpuContext& gpu, const GpuTensor& logits, const GpuTensor& packed, int width, int height) {
    if (width <= 0 || height <= 0 || logits.shape.size() != 4 || logits.shape[0] != 1 || logits.shape[1] != 4 ||
        logits.shape[2] < size_t(height) || logits.shape[3] < size_t(width) || logits.type != ScalarType::Float32)
        throw std::invalid_argument("Invalid final prediction dimensions");
    const size_t pixels = size_t(width) * height;
    if (packed.type != ScalarType::Float16 || packed.count() != pixels * 4)
        throw std::invalid_argument("Invalid packed prediction buffer geometry");
    using Arg = KernelArg;
    const std::array args{Arg::tensor(logits), Arg::tensor(packed), Arg::integer(width), Arg::integer(height),
        Arg::integer(logits.shape[3]), Arg::integer(logits.shape[2])};
    gpu.launch("pixels", "pack_pixels", (pixels + 255) / 256, 1, 1, 256, 0, args);
}

std::vector<uint16_t> packGpuPixels(GpuContext& gpu, const GpuTensor& logits, int width, int height) {
    const size_t pixels = size_t(width) * height;
    auto packed = gpu.empty({pixels, 4}, ScalarType::Float16);
    packGpuPixelsInto(gpu, logits, packed, width, height);
    std::vector<uint16_t> result(pixels * 4);
    gpu.downloadBytes(packed, std::as_writable_bytes(std::span(result)));
    return result;
}
}

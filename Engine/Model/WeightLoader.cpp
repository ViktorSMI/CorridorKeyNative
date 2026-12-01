#include "WeightLoader.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Image/Image.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>

namespace ckn {
namespace {

inline uint16_t floatToBf16Bits(float v) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(v);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

void convertToBf16(const Weight& w, uint16_t* dst, const std::vector<float>* gamma, size_t gammaRowBase, size_t width) {
    const size_t n = elementCount(Shape(w.shape.begin(), w.shape.end()));
    if (!gamma && w.type == WeightType::BF16) {
        std::memcpy(dst, w.bytes.data(), n * 2);
        return;
    }
    if (w.type == WeightType::F32) {
        const auto* src = reinterpret_cast<const float*>(w.bytes.data());
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            if (!gamma) {
                for (size_t i = b; i < e; ++i) dst[i] = floatToBf16Bits(src[i]);
            } else {
                const auto& g = *gamma;
                for (size_t i = b; i < e; ++i) dst[i] = floatToBf16Bits(src[i] * g[gammaRowBase + i / width]);
            }
        });
    } else if (w.type == WeightType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            const auto& g = *gamma;
            for (size_t i = b; i < e; ++i) {
                const float v = std::bit_cast<float>(uint32_t(src[i]) << 16);
                dst[i] = floatToBf16Bits(v * g[gammaRowBase + i / width]);
            }
        });
    } else if (w.type == WeightType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            if (!gamma) {
                for (size_t i = b; i < e; ++i) dst[i] = floatToBf16Bits(fromHalf(src[i]));
            } else {
                const auto& g = *gamma;
                for (size_t i = b; i < e; ++i) dst[i] = floatToBf16Bits(fromHalf(src[i]) * g[gammaRowBase + i / width]);
            }
        });
    } else {
        throw std::runtime_error("Expected a floating-point model weight");
    }
}

void convertToFloat32(const Weight& w, float* dst) {
    const size_t n = elementCount(Shape(w.shape.begin(), w.shape.end()));
    if (w.type == WeightType::F32) {
        std::memcpy(dst, w.bytes.data(), n * 4);
    } else if (w.type == WeightType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) dst[i] = std::bit_cast<float>(uint32_t(src[i]) << 16);
        });
    } else if (w.type == WeightType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) dst[i] = fromHalf(src[i]);
        });
    } else {
        throw std::runtime_error("Expected a floating-point model weight");
    }
}

} // namespace

bool WeightLoader::has(const std::string& name) const { return weights.tensors().contains(prefix + name); }

std::pair<Shape, std::vector<float>> WeightLoader::read(const std::string& name) const {
    const auto& value = weights.at(prefix + name);
    Shape shape(value.shape.begin(), value.shape.end());
    std::vector<float> data(elementCount(shape));
    convertToFloat32(value, data.data());
    return {std::move(shape), std::move(data)};
}

GpuTensor WeightLoader::float32(const std::string& name) const {
    const auto& w = weights.at(prefix + name);
    Shape shape(w.shape.begin(), w.shape.end());
    if (w.type == WeightType::F32) return gpu.uploadBytes(w.bytes, std::move(shape), ScalarType::Float32, true);
    auto [s, v] = read(name);
    return gpu.upload(v, std::move(s), ScalarType::Float32, true);
}

GpuTensor WeightLoader::matrix(const std::string& name) const { return stacked({name}); }

GpuTensor WeightLoader::stacked(const std::vector<std::string>& names, const std::vector<float>* gamma) const {
    WeightPackBuilder builder;
    auto slot = builder.stacked(*this, names, gamma);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::concatenated(const std::vector<std::string>& names) const {
    WeightPackBuilder builder;
    auto slot = builder.concatenated(*this, names);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::biasTail(const Shape& shape, const std::vector<float>& values, const std::vector<float>& bias) const {
    WeightPackBuilder builder;
    auto slot = builder.biasTail(shape, values, bias);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::withBias(const std::string& matrixName, const std::string& biasName) const {
    WeightPackBuilder builder;
    auto slot = builder.withBias(*this, matrixName, biasName);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::convolutionNHWC(const std::string& name) const {
    WeightPackBuilder builder;
    auto slot = builder.convolutionNHWC(*this, name);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::transposedConvolution(const std::string& name) const {
    WeightPackBuilder builder;
    auto slot = builder.transposedConvolution(*this, name);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

GpuTensor WeightLoader::depthwiseTaps(const std::vector<std::string>& names) const {
    WeightPackBuilder builder;
    auto slot = builder.depthwiseTaps(*this, names);
    auto pack = builder.finalize(gpu, false, true);
    return slot.bind(pack.residentBlob);
}

// --- WeightPackBuilder ---

size_t WeightPackBuilder::reserveAligned(size_t bytes) {
    const size_t offset = (buffer_.size() + 255) / 256 * 256;
    const size_t padded = (bytes + 255) / 256 * 256;
    buffer_.resize(offset + padded, std::byte{0});
    return offset;
}

TensorSlot WeightPackBuilder::addFloats(std::span<const float> values, Shape shape, ScalarType type) {
    const size_t n = elementCount(shape);
    if (values.size() != n) throw std::invalid_argument("Packed float count mismatch");
    const size_t bytes = n * scalarBytes(type);
    const size_t offset = reserveAligned(bytes);
    if (type == ScalarType::Float32) {
        std::memcpy(buffer_.data() + offset, values.data(), bytes);
    } else if (type == ScalarType::Bfloat16) {
        auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) dst[i] = floatToBf16Bits(values[i]);
        });
    } else if (type == ScalarType::Float16) {
        auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
        parallelFor(n, 65536, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; ++i) dst[i] = toHalf(values[i]);
        });
    } else {
        throw std::invalid_argument("Unsupported packed float scalar type");
    }
    return {offset, std::move(shape), type};
}

TensorSlot WeightPackBuilder::addZeros(Shape shape, ScalarType type) {
    const size_t bytes = elementCount(shape) * scalarBytes(type);
    const size_t offset = reserveAligned(bytes);
    return {offset, std::move(shape), type};
}

TensorSlot WeightPackBuilder::float32(const WeightLoader& loader, const std::string& name) {
    const auto& w = loader.weights.at(loader.prefix + name);
    Shape shape(w.shape.begin(), w.shape.end());
    const size_t n = elementCount(shape);
    const size_t offset = reserveAligned(n * 4);
    convertToFloat32(w, reinterpret_cast<float*>(buffer_.data() + offset));
    return {offset, std::move(shape), ScalarType::Float32};
}

TensorSlot WeightPackBuilder::matrix(const WeightLoader& loader, const std::string& name) {
    return stacked(loader, {name});
}

TensorSlot WeightPackBuilder::stacked(const WeightLoader& loader, const std::vector<std::string>& names, const std::vector<float>* gamma) {
    if (names.empty()) throw std::invalid_argument("Empty matrix weight list");
    size_t width = 0, rows = 0;
    std::vector<const Weight*> parts;
    parts.reserve(names.size());
    for (const auto& name : names) {
        const auto& w = loader.weights.at(loader.prefix + name);
        if (w.shape.size() < 2) throw std::runtime_error("Matrix weight rank is too small: " + name);
        const size_t partCount = elementCount(Shape(w.shape.begin(), w.shape.end()));
        const size_t k = partCount / size_t(w.shape[0]);
        if (width && width != k) throw std::runtime_error("Stacked weight widths differ");
        width = k;
        rows += size_t(w.shape[0]);
        parts.push_back(&w);
    }
    if (gamma && rows > gamma->size()) throw std::runtime_error("Weight scale dimensions differ");
    const size_t offset = reserveAligned(rows * width * 2);
    auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
    size_t rowCursor = 0;
    for (const Weight* w : parts) {
        const size_t partRows = size_t(w->shape[0]);
        convertToBf16(*w, dst + rowCursor * width, gamma, rowCursor, width);
        rowCursor += partRows;
    }
    return {offset, {rows, width}, ScalarType::Bfloat16};
}

TensorSlot WeightPackBuilder::concatenated(const WeightLoader& loader, const std::vector<std::string>& names) {
    size_t total = 0;
    std::vector<const Weight*> parts;
    parts.reserve(names.size());
    for (const auto& name : names) {
        const auto& w = loader.weights.at(loader.prefix + name);
        total += elementCount(Shape(w.shape.begin(), w.shape.end()));
        parts.push_back(&w);
    }
    const size_t offset = reserveAligned(total * 4);
    auto* dst = reinterpret_cast<float*>(buffer_.data() + offset);
    size_t cursor = 0;
    for (const Weight* w : parts) {
        const size_t n = elementCount(Shape(w->shape.begin(), w->shape.end()));
        convertToFloat32(*w, dst + cursor);
        cursor += n;
    }
    return {offset, {total}, ScalarType::Float32};
}

TensorSlot WeightPackBuilder::biasTail(const Shape& shape, std::span<const float> values, std::span<const float> bias) {
    const size_t rows = shape.at(0), width = values.size() / rows;
    if (bias.size() != rows) throw std::runtime_error("Projection bias dimensions differ");
    const size_t stride = width + 8;
    const size_t offset = reserveAligned(rows * stride * 2);
    auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
    parallelFor(rows, 64, [&](size_t rb, size_t re) {
        for (size_t row = rb; row < re; ++row) {
            const float* srcRow = values.data() + row * width;
            uint16_t* dstRow = dst + row * stride;
            for (size_t c = 0; c < width; ++c) dstRow[c] = floatToBf16Bits(srcRow[c]);
            const float high = roundBfloat(bias[row]);
            dstRow[width] = floatToBf16Bits(high);
            dstRow[width + 1] = floatToBf16Bits(bias[row] - high);
            for (size_t c = 2; c < 8; ++c) dstRow[width + c] = 0;
        }
    });
    return {offset, {rows, stride}, ScalarType::Bfloat16};
}

TensorSlot WeightPackBuilder::withBias(const WeightLoader& loader, const std::string& matrixName, const std::string& biasName) {
    const auto& mw = loader.weights.at(loader.prefix + matrixName);
    auto [bs, bias] = loader.read(biasName);
    Shape shape(mw.shape.begin(), mw.shape.end());
    const size_t rows = shape.at(0), total = elementCount(shape), width = total / rows;
    if (bias.size() != rows) throw std::runtime_error("Projection bias dimensions differ");
    const size_t stride = width + 8;
    const size_t offset = reserveAligned(rows * stride * 2);
    auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
    if (mw.type == WeightType::F32) {
        const auto* src = reinterpret_cast<const float*>(mw.bytes.data());
        parallelFor(rows, 64, [&](size_t rb, size_t re) {
            for (size_t row = rb; row < re; ++row) {
                const float* srcRow = src + row * width;
                uint16_t* dstRow = dst + row * stride;
                for (size_t c = 0; c < width; ++c) dstRow[c] = floatToBf16Bits(srcRow[c]);
                const float high = roundBfloat(bias[row]);
                dstRow[width] = floatToBf16Bits(high);
                dstRow[width + 1] = floatToBf16Bits(bias[row] - high);
                for (size_t c = 2; c < 8; ++c) dstRow[width + c] = 0;
            }
        });
    } else if (mw.type == WeightType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(mw.bytes.data());
        parallelFor(rows, 64, [&](size_t rb, size_t re) {
            for (size_t row = rb; row < re; ++row) {
                std::memcpy(dst + row * stride, src + row * width, width * 2);
                const float high = roundBfloat(bias[row]);
                dst[row * stride + width] = floatToBf16Bits(high);
                dst[row * stride + width + 1] = floatToBf16Bits(bias[row] - high);
                for (size_t c = 2; c < 8; ++c) dst[row * stride + width + c] = 0;
            }
        });
    } else {
        auto [s, mat] = loader.read(matrixName);
        return biasTail(s, mat, bias);
    }
    return {offset, {rows, stride}, ScalarType::Bfloat16};
}

TensorSlot WeightPackBuilder::convolutionNHWC(const WeightLoader& loader, const std::string& name) {
    const auto& w = loader.weights.at(loader.prefix + name);
    Shape shape(w.shape.begin(), w.shape.end());
    if (shape.size() != 4 || shape[2] != shape[3]) throw std::runtime_error("Convolution weights must be [out,in,k,k]");
    const size_t rows = shape[0], channels = shape[1], taps = shape[2] * shape[3], cols = channels * taps;
    const size_t offset = reserveAligned(rows * cols * 2);
    auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
    if (w.type == WeightType::F32) {
        const auto* src = reinterpret_cast<const float*>(w.bytes.data());
        parallelFor(rows, 16, [&](size_t rb, size_t re) {
            for (size_t row = rb; row < re; ++row) {
                const float* srow = src + row * cols;
                uint16_t* drow = dst + row * cols;
                for (size_t tap = 0; tap < taps; ++tap) {
                    for (size_t ch = 0; ch < channels; ++ch) {
                        drow[tap * channels + ch] = floatToBf16Bits(srow[ch * taps + tap]);
                    }
                }
            }
        });
    } else if (w.type == WeightType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(rows, 16, [&](size_t rb, size_t re) {
            for (size_t row = rb; row < re; ++row) {
                const uint16_t* srow = src + row * cols;
                uint16_t* drow = dst + row * cols;
                for (size_t tap = 0; tap < taps; ++tap) {
                    for (size_t ch = 0; ch < channels; ++ch) {
                        drow[tap * channels + ch] = srow[ch * taps + tap];
                    }
                }
            }
        });
    } else {
        auto [s, data] = loader.read(name);
        parallelFor(rows, 16, [&](size_t rb, size_t re) {
            for (size_t row = rb; row < re; ++row) {
                for (size_t tap = 0; tap < taps; ++tap) {
                    for (size_t ch = 0; ch < channels; ++ch) {
                        dst[row * cols + tap * channels + ch] = floatToBf16Bits(data[row * cols + ch * taps + tap]);
                    }
                }
            }
        });
    }
    return {offset, {rows, cols}, ScalarType::Bfloat16};
}

TensorSlot WeightPackBuilder::transposedConvolution(const WeightLoader& loader, const std::string& name) {
    const auto& w = loader.weights.at(loader.prefix + name);
    Shape shape(w.shape.begin(), w.shape.end());
    const size_t rows = shape.at(0), total = elementCount(shape), cols = total / rows;
    const size_t offset = reserveAligned(total * 2);
    auto* dst = reinterpret_cast<uint16_t*>(buffer_.data() + offset);
    if (w.type == WeightType::F32) {
        const auto* src = reinterpret_cast<const float*>(w.bytes.data());
        parallelFor(cols, 32, [&](size_t cb, size_t ce) {
            for (size_t c = cb; c < ce; ++c) {
                uint16_t* drow = dst + c * rows;
                for (size_t r = 0; r < rows; ++r) drow[r] = floatToBf16Bits(src[r * cols + c]);
            }
        });
    } else if (w.type == WeightType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(w.bytes.data());
        parallelFor(cols, 32, [&](size_t cb, size_t ce) {
            for (size_t c = cb; c < ce; ++c) {
                uint16_t* drow = dst + c * rows;
                for (size_t r = 0; r < rows; ++r) drow[r] = src[r * cols + c];
            }
        });
    } else {
        auto [s, data] = loader.read(name);
        parallelFor(cols, 32, [&](size_t cb, size_t ce) {
            for (size_t c = cb; c < ce; ++c) {
                for (size_t r = 0; r < rows; ++r) dst[c * rows + r] = floatToBf16Bits(data[r * cols + c]);
            }
        });
    }
    return {offset, {cols, rows}, ScalarType::Bfloat16};
}

TensorSlot WeightPackBuilder::depthwiseTaps(const WeightLoader& loader, const std::vector<std::string>& names) {
    std::vector<float> values;
    size_t channels = 0;
    for (const auto& name : names) {
        auto [shape, data] = loader.read(name);
        channels = shape.at(0);
        if (data.size() != channels * 49) throw std::runtime_error("Expected 7x7 depthwise weights");
        const size_t base = values.size();
        values.resize(base + data.size());
        for (size_t tap = 0; tap < 49; ++tap) {
            for (size_t ch = 0; ch < channels; ++ch) values[base + tap * channels + ch] = data[ch * 49 + tap];
        }
    }
    return addFloats(values, {names.size(), 49, channels}, ScalarType::Float32);
}

WeightPack WeightPackBuilder::finalize(GpuContext& gpu, bool keepHost, bool uploadGpu) {
    WeightPack pack;
    pack.totalBytes = buffer_.size();
    if (!pack.totalBytes) return pack;
    if (keepHost) {
        pack.hostBlob = gpu.allocPinned(pack.totalBytes);
        std::memcpy(pack.hostBlob.ptr, buffer_.data(), pack.totalBytes);
        buffer_.clear();
        buffer_.shrink_to_fit();
        if (uploadGpu) pack.ensureResident(gpu);
    } else if (uploadGpu) {
        pack.residentBlob = gpu.uploadBytes(buffer_, {pack.totalBytes / 4}, ScalarType::Int32, /*weightPool=*/true);
        buffer_.clear();
        buffer_.shrink_to_fit();
    }
    return pack;
}

} // namespace ckn

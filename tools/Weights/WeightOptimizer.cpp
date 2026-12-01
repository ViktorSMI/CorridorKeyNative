#include "WeightOptimizer.h"
#include "Engine/Common/Parallel.h"
#include "Engine/Weights/Weights.h"
#include "StoredZip.h"
#include "CheckpointMetadata.h"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace ckn::weights_tool {
namespace {

struct Blob {
    WeightType type;
    std::vector<uint64_t> shape;
    std::span<const std::byte> data;
    std::shared_ptr<void> owner;
};
using Blobs = std::map<std::string, Blob>;

void emitLog(const LogCallback& log, const std::string& msg) {
    if (log) log(msg);
    else std::cout << msg << '\n';
}

size_t count(const std::vector<uint64_t>& shape) {
    size_t n = 1;
    for (uint64_t d : shape) {
        if (d && n > SIZE_MAX / d) throw std::runtime_error("Weight shape overflow");
        n *= size_t(d);
    }
    return n;
}

Blob owned(std::vector<uint64_t> shape, std::vector<float> values) {
    if (count(shape) != values.size()) throw std::runtime_error("Converted weight geometry mismatch");
    auto owner = std::make_shared<std::vector<float>>(std::move(values));
    return {WeightType::F32, std::move(shape), std::as_bytes(std::span(*owner)), owner};
}

Blob ownedBf16(std::vector<uint64_t> shape, std::vector<uint16_t> values) {
    if (count(shape) != values.size()) throw std::runtime_error("BF16 weight geometry mismatch");
    auto owner = std::make_shared<std::vector<uint16_t>>(std::move(values));
    return {WeightType::BF16, std::move(shape), std::as_bytes(std::span(*owner)), owner};
}

void insert(Blobs& out, const std::string& name, Blob blob) {
    if (!out.emplace(name, std::move(blob)).second)
        throw std::runtime_error("Duplicate converted tensor: " + name);
}

void safetensors(Blobs& out, const std::filesystem::path& file, const std::string& prefix, const std::string& replacement) {
    auto weights = std::make_shared<Weights>(file);
    for (const auto& [name, weight] : weights->tensors()) {
        if (name.starts_with(prefix))
            insert(out, replacement + name.substr(prefix.size()), {weight.type, weight.shape, weight.bytes, weights});
    }
}

void checkpoint(Blobs& out, const std::filesystem::path& file) {
    auto zip = std::make_shared<StoredZip>(file);
    std::string pkl;
    for (const auto& [name, data] : zip->entries())
        if (name == "data.pkl" || name.ends_with("/data.pkl")) { pkl = name; break; }
    if (pkl.empty()) throw std::runtime_error("Foundation checkpoint metadata is missing");
    const std::string root = pkl.substr(0, pkl.size() - 8), prefix = "model.encoder.";
    auto tensors = readCheckpointMetadata(zip->at(pkl));
    size_t accepted = 0;
    for (const auto& tensor : tensors) {
        if (!tensor.name.starts_with(prefix)) continue;
        WeightType kind;
        size_t elementBytes;
        if (tensor.dtype.ends_with(".FloatStorage")) { kind = WeightType::F32; elementBytes = 4; }
        else if (tensor.dtype.ends_with(".HalfStorage")) { kind = WeightType::F16; elementBytes = 2; }
        else if (tensor.dtype.ends_with(".BFloat16Storage")) { kind = WeightType::BF16; elementBytes = 2; }
        else if (tensor.dtype.ends_with(".LongStorage")) { kind = WeightType::I64; elementBytes = 8; }
        else throw std::runtime_error("Unsupported foundation storage type: " + tensor.dtype);
        if (tensor.shape.size() != tensor.stride.size()) throw std::runtime_error("Foundation tensor stride rank mismatch");
        uint64_t stride = 1;
        for (size_t i = tensor.shape.size(); i > 0; --i) {
            if (tensor.stride[i - 1] != stride) throw std::runtime_error("Foundation tensor is not contiguous");
            if (tensor.shape[i - 1] && stride > UINT64_MAX / tensor.shape[i - 1])
                throw std::runtime_error("Foundation tensor stride overflow");
            stride *= tensor.shape[i - 1];
        }
        auto storage = zip->at(root + "data/" + tensor.storage);
        size_t n = count(tensor.shape);
        if (tensor.offset > storage.size() / elementBytes || n > storage.size() / elementBytes - size_t(tensor.offset))
            throw std::runtime_error("Foundation storage range exceeds archive entry");
        insert(out, "moge." + tensor.name.substr(prefix.size()),
               {kind, tensor.shape, storage.subspan(size_t(tensor.offset) * elementBytes, n * elementBytes), zip});
        ++accepted;
    }
    if (!accepted) throw std::runtime_error("Foundation encoder tensors were not found");
}

template<class T> T number(std::span<const std::byte> bytes, size_t at) {
    if (at > bytes.size() || sizeof(T) > bytes.size() - at) throw std::runtime_error("Truncated NPY metadata");
    T value;
    std::memcpy(&value, bytes.data() + at, sizeof(value));
    return value;
}

std::pair<std::vector<uint64_t>, std::vector<float>> npy(std::span<const std::byte> bytes) {
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "\x93NUMPY", 6)) throw std::runtime_error("Invalid NPY weight");
    auto version = number<uint8_t>(bytes, 6);
    size_t start = version == 1 ? 10 : 12;
    size_t length = version == 1 ? number<uint16_t>(bytes, 8) : number<uint32_t>(bytes, 8);
    if (length > bytes.size() - start) throw std::runtime_error("Truncated NPY header");
    std::string header(reinterpret_cast<const char*>(bytes.data() + start), length);
    if (header.find("'<f4'") == std::string::npos || header.find("False") == std::string::npos)
        throw std::runtime_error("Expected contiguous little-endian float32 NPY weights");
    auto shapeAt = header.find("'shape'");
    auto begin = header.find('(', shapeAt), end = header.find(')', begin);
    if (shapeAt == std::string::npos || begin == std::string::npos || end == std::string::npos)
        throw std::runtime_error("NPY shape is missing");
    std::vector<uint64_t> shape;
    for (size_t p = begin + 1; p < end;) {
        while (p < end && (header[p] == ' ' || header[p] == ',')) ++p;
        if (p == end) break;
        uint64_t dimension = 0;
        auto result = std::from_chars(header.data() + p, header.data() + end, dimension);
        if (result.ec != std::errc{} || result.ptr == header.data() + p) throw std::runtime_error("Invalid NPY shape");
        shape.push_back(dimension);
        p = size_t(result.ptr - header.data());
        if (shape.size() > 32) throw std::runtime_error("NPY tensor rank is too large");
    }
    size_t n = count(shape);
    if (n > SIZE_MAX / 4 || n * 4 != bytes.size() - start - length)
        throw std::runtime_error("NPY weight size differs from shape");
    std::vector<float> values(n);
    std::memcpy(values.data(), bytes.data() + start + length, n * 4);
    return {std::move(shape), std::move(values)};
}

void replace(std::string& text, const std::string& from, const std::string& to) {
    size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
}

std::string rvmName(std::string name) {
    if (name == "cls_token") return name;
    auto first = name.substr(0, name.find('/'));
    if (first != "tokenizer" && first != "encoder" && first != "rnn_core") return {};
    auto slash = name.rfind('/');
    if (slash == std::string::npos) return {};
    auto leaf = name.substr(slash + 1);
    name.resize(slash);
    if (leaf == "kernel" || leaf == "scale") leaf = "weight";
    else if (leaf != "bias") return {};
    replace(name, "/", ".");
    replace(name, "tokenizer.patch_embedding.Conv_0", "patch_embed");
    replace(name, "encoder.LayerNorm_0", "encoder_final_norm");
    replace(name, "encoder.layers_", "encoder_layers.");
    replace(name, "xa_blocks_", "xa_blocks.");
    return name + "." + leaf;
}

Blob transpose(uint64_t rows, uint64_t columns, const std::vector<float>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = src[(i % rows) * columns + i / rows];
    return owned({columns, rows}, std::move(dst));
}

Blob rvmLayout(const std::string& name, std::vector<uint64_t> shape, std::vector<float> values) {
    bool kernel = name.ends_with(".weight") && shape.size() > 1;
    if (kernel && shape.size() == 5 && shape[0] == 1) {
        uint64_t kh = shape[1], kw = shape[2], c = shape[3], d = shape[4];
        std::vector<float> out(values.size());
        for (size_t i = 0; i < out.size(); ++i) {
            size_t o = i / (c * kh * kw), ci = i / (kh * kw) % c, y = i / kw % kh, x = i % kw;
            out[i] = values[((y * kw + x) * c + ci) * d + o];
        }
        return owned({d, c, kh, kw}, std::move(out));
    }
    if (kernel && shape.size() == 3) {
        if (name.find(".out.") != std::string::npos) return transpose(shape[0] * shape[1], shape[2], values);
        return transpose(shape[0], shape[1] * shape[2], values);
    }
    if (kernel && shape.size() == 2) return transpose(shape[0], shape[1], values);
    if (kernel) throw std::runtime_error("Unexpected recurrent weight geometry: " + name);
    if (name.ends_with(".bias") && shape.size() == 2) shape = {shape[0] * shape[1]};
    return owned(std::move(shape), std::move(values));
}

void recurrent(Blobs& out, const std::filesystem::path& file) {
    StoredZip zip(file);
    for (const auto& [name, data] : zip.entries()) {
        if (!name.ends_with(".npy")) continue;
        auto converted = rvmName(name.substr(0, name.size() - 4));
        if (converted.empty()) continue;
        auto [shape, values] = npy(data);
        insert(out, "rvm." + converted, rvmLayout(converted, std::move(shape), std::move(values)));
    }
    auto found = out.find("rvm.rnn_core.state_layer_norm.weight");
    if (found == out.end() || found->second.shape.size() != 1)
        throw std::runtime_error("Recurrent state normalization is missing");
    uint64_t d = found->second.shape[0];
    if (!out.contains("rvm.rnn_core.state_layer_norm.bias"))
        insert(out, "rvm.rnn_core.state_layer_norm.bias", owned({d}, std::vector<float>(size_t(d), 0.f)));
    std::vector<float> positions(size_t(16 * 16 * d));
    for (size_t i = 0; i < positions.size(); ++i) {
        size_t p = i / d, j = i % d;
        float angle = float(p) / std::pow(10000.f, 2.f * float(j / 2) / float(d));
        positions[i] = j % 2 == 0 ? std::sin(angle) : std::cos(angle);
    }
    insert(out, "rvm.base_posenc", owned({16, 16, d}, std::move(positions)));
}

const char* typeName(WeightType type) {
    switch (type) {
        case WeightType::F32: return "F32";
        case WeightType::F16: return "F16";
        case WeightType::BF16: return "BF16";
        case WeightType::I64: return "I64";
        case WeightType::I32: return "I32";
        case WeightType::I16: return "I16";
        case WeightType::I8: return "I8";
        case WeightType::U8: return "U8";
        case WeightType::Bool: return "BOOL";
    }
    throw std::runtime_error("Invalid converted dtype");
}

void writeBlobs(const Blobs& blobs, const std::filesystem::path& output, bool overwrite) {
    std::ostringstream header;
    header << "{\"__metadata__\":{\"source\":\"CorridorKey 2.0 public weights; native BF16-optimized conversion\"}";
    uint64_t offset = 0;
    for (const auto& [name, blob] : blobs) {
        header << ',' << std::quoted(name) << ":{\"dtype\":\"" << typeName(blob.type) << "\",\"shape\":[";
        for (size_t i = 0; i < blob.shape.size(); ++i) {
            if (i) header << ',';
            header << blob.shape[i];
        }
        if (blob.data.size() > UINT64_MAX - offset) throw std::runtime_error("Converted weight file size overflow");
        header << "],\"data_offsets\":[" << offset << ',' << offset + blob.data.size() << "]}";
        offset += blob.data.size();
    }
    header << '}';
    std::string text = header.str();
    text.append((8 - text.size() % 8) % 8, ' ');
    auto partial = output;
    partial += L".partial";
    std::error_code ec;
    if (!overwrite && (std::filesystem::exists(output, ec) || std::filesystem::exists(partial, ec)))
        throw std::runtime_error("Refusing to overwrite converted weights: " + output.string());
    if (overwrite) std::filesystem::remove(partial, ec);
    if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path(), ec);

    std::ofstream file(partial, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("Cannot open output weights file: " + partial.string());
    uint64_t length = text.size();
    file.write(reinterpret_cast<const char*>(&length), 8);
    file.write(text.data(), std::streamsize(text.size()));
    for (const auto& [name, blob] : blobs) {
        for (size_t at = 0; at < blob.data.size();) {
            size_t bytes = std::min<size_t>(4 << 20, blob.data.size() - at);
            file.write(reinterpret_cast<const char*>(blob.data.data() + at), std::streamsize(bytes));
            at += bytes;
        }
        if (!file) throw std::runtime_error("Cannot write converted weights");
    }
    file.close();
    {
        Weights verified(partial);
        if (verified.tensors().size() != blobs.size())
            throw std::runtime_error("Converted weight inventory mismatch");
    }
    if (overwrite && std::filesystem::exists(output, ec)) std::filesystem::remove(output, ec);
    std::filesystem::rename(partial, output);
}

inline uint16_t floatToBf16Bits(float v) noexcept {
    uint32_t bits = std::bit_cast<uint32_t>(v);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

bool keepFloat32(const std::string& name, const std::vector<uint64_t>& shape) {
    if (shape.size() <= 1 || count(shape) <= 1024) return true;
    if (shape.size() == 4 && shape[1] == 1) return true; // depthwise taps
    if (name.find("pos_embed") != std::string::npos) return true;
    if (name.find("base_posenc") != std::string::npos) return true;
    if (name.find("cls_token") != std::string::npos) return true;
    if (name.find("adaln.") != std::string::npos) return true;
    if (name.find("qkv_dw.") != std::string::npos) return true;
    if (name.find("local_mix.") != std::string::npos) return true;
    if (name.find("norm_mean") != std::string::npos || name.find("norm_std") != std::string::npos) return true;
    if (name.find("image_mean") != std::string::npos || name.find("image_std") != std::string::npos) return true;
    return false;
}

Blobs packBlobsBf16(const Blobs& input, const std::string& label, const LogCallback& log) {
    // Detect timm LayerScale gammas (ls1.gamma / ls2.gamma) so they can be pre-baked bit-exact into BF16 proj/fc2.
    std::map<std::string, std::string> weightGamma;
    std::map<std::string, std::string> biasGamma;
    for (const auto& [name, w] : input) {
        if (name.ends_with(".ls1.gamma")) {
            const std::string base = name.substr(0, name.size() - 10);
            weightGamma[base + ".attn.proj.weight"] = name;
            biasGamma[base + ".attn.proj.bias"] = name;
        } else if (name.ends_with(".ls2.gamma")) {
            const std::string base = name.substr(0, name.size() - 10);
            weightGamma[base + ".mlp.fc2.weight"] = name;
            biasGamma[base + ".mlp.fc2.bias"] = name;
        }
    }

    Blobs out;
    size_t bf16Count = 0, f32Count = 0, bakedCount = 0;
    for (const auto& [name, w] : input) {
        if (name.ends_with(".ls1.gamma") || name.ends_with(".ls2.gamma")) {
            ++bakedCount;
            continue;
        }
        if (w.type != WeightType::F32) {
            insert(out, name, w);
            continue;
        }
        const size_t n = count(w.shape);
        const auto* src = reinterpret_cast<const float*>(w.data.data());

        if (auto git = biasGamma.find(name); git != biasGamma.end()) {
            const auto& gw = input.at(git->second);
            const auto* g = reinterpret_cast<const float*>(gw.data.data());
            if (count(gw.shape) != n) throw std::runtime_error("Gamma bias size mismatch: " + name);
            std::vector<float> scaled(n);
            for (size_t i = 0; i < n; ++i) scaled[i] = src[i] * g[i];
            insert(out, name, owned(w.shape, std::move(scaled)));
            ++f32Count;
            continue;
        }

        if (keepFloat32(name, w.shape)) {
            insert(out, name, w);
            ++f32Count;
            continue;
        }

        std::vector<uint16_t> packed(n);
        if (auto git = weightGamma.find(name); git != weightGamma.end()) {
            const auto& gw = input.at(git->second);
            const auto* g = reinterpret_cast<const float*>(gw.data.data());
            const size_t rows = count(gw.shape);
            const size_t width = n / rows;
            parallelFor(n, 65536, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) packed[i] = floatToBf16Bits(src[i] * g[i / width]);
            });
        } else {
            parallelFor(n, 65536, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) packed[i] = floatToBf16Bits(src[i]);
            });
        }
        insert(out, name, ownedBf16(w.shape, std::move(packed)));
        ++bf16Count;
    }

    emitLog(log, "Optimized " + label + ": " + std::to_string(bf16Count) + " BF16, " +
                 std::to_string(f32Count) + " F32, " + std::to_string(bakedCount) + " baked gammas");
    return out;
}

} // namespace

void buildFoundations(const std::filesystem::path& sourceDir,
                      const std::filesystem::path& outputPath,
                      bool packBf16,
                      bool overwrite,
                      const LogCallback& log) {
    Blobs blobs;
    safetensors(blobs, sourceDir / "cradio.safetensors", "radio_model.", "cradio.");
    safetensors(blobs, sourceDir / "foundation_stats.safetensors", "", "stats.");
    checkpoint(blobs, sourceDir / "moge.pt");
    recurrent(blobs, sourceDir / "rvm.npz");
    emitLog(log, "Assembled foundation inventory: " + std::to_string(blobs.size()) + " tensors");
    if (packBf16) {
        Blobs packed = packBlobsBf16(blobs, "foundations.safetensors", log);
        blobs.clear();
        writeBlobs(packed, outputPath, overwrite);
    } else {
        writeBlobs(blobs, outputPath, overwrite);
    }
    emitLog(log, "Wrote: " + outputPath.string() + " (" +
                 std::to_string(std::filesystem::file_size(outputPath) >> 20) + " MiB)");
}

void optimizeSafetensorsToBf16(const std::filesystem::path& inputPath,
                               const std::filesystem::path& outputPath,
                               bool overwrite,
                               const LogCallback& log) {
    auto weights = std::make_shared<Weights>(inputPath);
    Blobs input;
    for (const auto& [name, w] : weights->tensors()) {
        insert(input, name, {w.type, w.shape, w.bytes, weights});
    }
    Blobs packed = packBlobsBf16(input, inputPath.filename().string(), log);
    writeBlobs(packed, outputPath, overwrite);
    emitLog(log, "Wrote: " + outputPath.string() + " (" +
                 std::to_string(std::filesystem::file_size(outputPath) >> 20) + " MiB)");
}

} // namespace ckn::weights_tool

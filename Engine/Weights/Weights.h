#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ckn {
enum class WeightType { F32, F16, BF16, I64, I32, I16, I8, U8, Bool };
struct Weight {
    WeightType type;
    std::vector<uint64_t> shape;
    std::span<const std::byte> bytes;
};
class Weights {
public:
    explicit Weights(const std::filesystem::path& file);
    const Weight& at(const std::string& name) const;
    const std::map<std::string, Weight>& tensors() const { return tensors_; }
    uint64_t fileBytes() const;
private:
    struct Mapping;
    std::shared_ptr<Mapping> mapping_;
    std::map<std::string, Weight> tensors_;
};
}

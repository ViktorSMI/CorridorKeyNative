#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>
namespace ckn::weights_tool {
struct CheckpointTensor {
    std::string name, storage, dtype;
    uint64_t offset = 0;
    std::vector<uint64_t> shape, stride;
};
std::vector<CheckpointTensor> readCheckpointMetadata(std::span<const std::byte> bytes);
}

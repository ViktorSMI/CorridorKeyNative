#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
namespace ckn {
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& file);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    std::span<const std::byte> bytes() const;
    uint64_t size() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

#pragma once
#include "Engine/Weights/MappedFile.h"
#include <map>
#include <memory>
#include <string>
namespace ckn::weights_tool {
class StoredZip {
public:
    explicit StoredZip(const std::filesystem::path& file);
    std::span<const std::byte> at(const std::string& name) const;
    const std::map<std::string, std::span<const std::byte>>& entries() const { return entries_; }
private:
    std::shared_ptr<MappedFile> file_;
    std::map<std::string, std::span<const std::byte>> entries_;
};
}

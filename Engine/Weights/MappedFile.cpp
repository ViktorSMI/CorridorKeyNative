#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include "MappedFile.h"
#include <stdexcept>
namespace ckn {
struct MappedFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    const std::byte* data = nullptr;
    uint64_t length = 0;
    explicit Impl(const std::filesystem::path& path) {
        file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open weights: " + path.string());
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0) { CloseHandle(file); file = INVALID_HANDLE_VALUE; throw std::runtime_error("Weight file is empty"); }
        length = uint64_t(size.QuadPart);
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (mapping) data = static_cast<const std::byte*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) {
            if (mapping) CloseHandle(mapping);
            CloseHandle(file); file = INVALID_HANDLE_VALUE; mapping = nullptr;
            throw std::runtime_error("Cannot map weight file");
        }
    }
    ~Impl() { if (data) UnmapViewOfFile(data); if (mapping) CloseHandle(mapping); if (file != INVALID_HANDLE_VALUE) CloseHandle(file); }
};
MappedFile::MappedFile(const std::filesystem::path& path) : impl_(std::make_unique<Impl>(path)) {}
MappedFile::~MappedFile() = default;
std::span<const std::byte> MappedFile::bytes() const { return {impl_->data, size_t(impl_->length)}; }
uint64_t MappedFile::size() const { return impl_->length; }
}

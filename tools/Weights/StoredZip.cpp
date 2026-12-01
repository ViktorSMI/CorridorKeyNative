#include "StoredZip.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace ckn::weights_tool {
namespace {
template<class T> T read(std::span<const std::byte> bytes, uint64_t at) {
    if (at > bytes.size() || sizeof(T) > bytes.size() - size_t(at)) throw std::runtime_error("Truncated ZIP archive");
    T value; std::memcpy(&value, bytes.data() + at, sizeof(value)); return value;
}
std::span<const std::byte> range(std::span<const std::byte> bytes, uint64_t at, uint64_t count) {
    if (at > bytes.size() || count > bytes.size() - size_t(at)) throw std::runtime_error("ZIP entry exceeds archive");
    return bytes.subspan(size_t(at), size_t(count));
}
}
StoredZip::StoredZip(const std::filesystem::path& file) : file_(std::make_shared<MappedFile>(file)) {
    auto bytes = file_->bytes();
    if (bytes.size() < 22) throw std::runtime_error("ZIP archive is too short");
    uint64_t end = UINT64_MAX;
    size_t limit = bytes.size() > 65557 ? bytes.size() - 65557 : 0;
    for (size_t at = bytes.size() - 22;; --at) {
        if (read<uint32_t>(bytes, at) == 0x06054b50 && at + 22 + read<uint16_t>(bytes, at + 20) == bytes.size()) { end = at; break; }
        if (at == limit) break;
    }
    if (end == UINT64_MAX) throw std::runtime_error("ZIP central directory is missing");
    if (read<uint16_t>(bytes, end + 4) || read<uint16_t>(bytes, end + 6)) throw std::runtime_error("Split ZIP archives are unsupported");
    uint64_t count = read<uint16_t>(bytes, end + 10), directory = read<uint32_t>(bytes, end + 16), directorySize = read<uint32_t>(bytes, end + 12);
    if (count == 65535 || directory == UINT32_MAX || directorySize == UINT32_MAX) {
        if (end < 20 || read<uint32_t>(bytes, end - 20) != 0x07064b50) throw std::runtime_error("ZIP64 locator is missing");
        uint64_t zip64 = read<uint64_t>(bytes, end - 12);
        if (read<uint32_t>(bytes, zip64) != 0x06064b50) throw std::runtime_error("ZIP64 record is missing");
        count = read<uint64_t>(bytes, zip64 + 32); directorySize = read<uint64_t>(bytes, zip64 + 40); directory = read<uint64_t>(bytes, zip64 + 48);
    }
    range(bytes, directory, directorySize);
    if (count > 1000000) throw std::runtime_error("Too many ZIP entries");
    uint64_t at = directory;
    for (uint64_t index = 0; index < count; ++index) {
        if (read<uint32_t>(bytes, at) != 0x02014b50) throw std::runtime_error("Invalid ZIP directory entry");
        uint16_t flags = read<uint16_t>(bytes, at + 8), compression = read<uint16_t>(bytes, at + 10);
        uint64_t packed = read<uint32_t>(bytes, at + 20), size = read<uint32_t>(bytes, at + 24), local = read<uint32_t>(bytes, at + 42);
        uint16_t nameBytes = read<uint16_t>(bytes, at + 28), extraBytes = read<uint16_t>(bytes, at + 30), commentBytes = read<uint16_t>(bytes, at + 32);
        auto nameData = range(bytes, at + 46, nameBytes);
        std::string name(reinterpret_cast<const char*>(nameData.data()), nameData.size());
        auto extra = range(bytes, at + 46 + nameBytes, extraBytes);
        for (size_t p = 0; p + 4 <= extra.size();) {
            uint16_t kind = read<uint16_t>(extra, p), length = read<uint16_t>(extra, p + 2);
            auto content = range(extra, p + 4, length);
            if (kind == 1) {
                size_t q = 0;
                if (size == UINT32_MAX) { size = read<uint64_t>(content, q); q += 8; }
                if (packed == UINT32_MAX) { packed = read<uint64_t>(content, q); q += 8; }
                if (local == UINT32_MAX) local = read<uint64_t>(content, q);
            }
            p += 4 + length;
        }
        if (flags & 1) throw std::runtime_error("Encrypted weight ZIP is unsupported");
        if (compression != 0 || packed != size) throw std::runtime_error("Expected uncompressed weight ZIP entries");
        if (read<uint32_t>(bytes, local) != 0x04034b50) throw std::runtime_error("Invalid ZIP local entry");
        uint64_t data = local + 30 + read<uint16_t>(bytes, local + 26) + read<uint16_t>(bytes, local + 28);
        if (!entries_.emplace(std::move(name), range(bytes, data, size)).second) throw std::runtime_error("Duplicate ZIP entry");
        at += 46 + nameBytes + extraBytes + commentBytes;
    }
    if (at != directory + directorySize) throw std::runtime_error("ZIP directory length mismatch");
}
std::span<const std::byte> StoredZip::at(const std::string& name) const {
    auto found = entries_.find(name);
    if (found == entries_.end()) throw std::runtime_error("ZIP weight entry is missing: " + name);
    return found->second;
}
}

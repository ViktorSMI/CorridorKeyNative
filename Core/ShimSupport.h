#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ckn::versioning {

struct SemVer {
    uint32_t major = 0;
    uint32_t minor = 0;
    uint32_t patch = 0;
    std::string prerelease;
    bool valid = false;
};

inline std::string trimAscii(std::string_view sv) {
    size_t a = 0, b = sv.size();
    while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
    return std::string(sv.substr(a, b - a));
}

inline std::string stripLeadingV(std::string_view sv) {
    auto s = trimAscii(sv);
    if (!s.empty() && (s[0] == 'v' || s[0] == 'V')) s.erase(s.begin());
    return s;
}

inline bool isSafeVersionString(std::string_view sv) {
    if (sv.empty() || sv.size() > 64) return false;
    if (sv.find("..") != std::string_view::npos) return false;
    for (char ch : sv) {
        const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') ||
                        (ch >= 'A' && ch <= 'Z') || ch == '.' || ch == '-' || ch == '_';
        if (!ok) return false;
    }
    return true;
}

inline SemVer parseSemVer(std::string_view input) {
    SemVer out{};
    std::string s = stripLeadingV(input);
    if (s.empty()) return out;
    const auto plus = s.find('+');
    if (plus != std::string::npos) s.resize(plus);
    const auto dash = s.find('-');
    if (dash != std::string::npos) {
        out.prerelease = s.substr(dash + 1);
        s.resize(dash);
    }
    if (s.empty()) return out;

    std::array<uint32_t, 3> parts{0, 0, 0};
    size_t partIdx = 0;
    size_t pos = 0;
    while (pos <= s.size() && partIdx < 3) {
        const size_t dot = s.find('.', pos);
        const auto token = (dot == std::string::npos) ? std::string_view(s).substr(pos)
                                                      : std::string_view(s).substr(pos, dot - pos);
        if (token.empty()) return SemVer{};
        uint64_t val = 0;
        for (char c : token) {
            if (c < '0' || c > '9') return SemVer{};
            val = val * 10 + uint64_t(c - '0');
            if (val > 0xffffffffull) return SemVer{};
        }
        parts[partIdx++] = static_cast<uint32_t>(val);
        if (dot == std::string::npos) break;
        pos = dot + 1;
    }
    if (partIdx == 0) return SemVer{};
    out.major = parts[0];
    out.minor = parts[1];
    out.patch = parts[2];
    out.valid = true;
    return out;
}

// Returns -1 if a < b, 0 if equal, +1 if a > b.
inline int compareSemVer(const SemVer& a, const SemVer& b) {
    if (a.valid != b.valid) return a.valid ? 1 : -1;
    if (!a.valid) return 0;
    if (a.major != b.major) return a.major < b.major ? -1 : 1;
    if (a.minor != b.minor) return a.minor < b.minor ? -1 : 1;
    if (a.patch != b.patch) return a.patch < b.patch ? -1 : 1;
    if (a.prerelease.empty() != b.prerelease.empty()) return a.prerelease.empty() ? 1 : -1;
    if (a.prerelease != b.prerelease) return a.prerelease < b.prerelease ? -1 : 1;
    return 0;
}

inline int compareVersionStrings(std::string_view a, std::string_view b) {
    return compareSemVer(parseSemVer(a), parseSemVer(b));
}

inline std::optional<std::string> readVersionFile(const std::filesystem::path& file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec)) return std::nullopt;
    std::ifstream in(file, std::ios::binary);
    if (!in) return std::nullopt;
    std::string line;
    std::getline(in, line);
    const auto clean = stripLeadingV(line);
    if (!isSafeVersionString(clean)) return std::nullopt;
    return clean;
}

struct CoreCandidate {
    std::string version;
    std::filesystem::path dllPath;
    bool fromActive = false;
    bool fromPrevious = false;
};

inline std::vector<CoreCandidate> listCoreCandidates(const std::filesystem::path& coreDir) {
    std::vector<CoreCandidate> out;
    std::error_code ec;
    if (!std::filesystem::is_directory(coreDir, ec)) return out;

    auto pushIfUnique = [&](const std::string& ver, bool isActive, bool isPrev) {
        if (!isSafeVersionString(ver)) return;
        for (const auto& existing : out) {
            if (existing.version == ver) return;
        }
        const auto dll = coreDir / ("v" + ver) / "CorridorKeyCore.dll";
        if (std::filesystem::is_regular_file(dll, ec)) {
            out.push_back({ver, dll, isActive, isPrev});
        }
    };

    if (const auto active = readVersionFile(coreDir / "active_version.txt")) {
        pushIfUnique(*active, true, false);
    }
    if (const auto prev = readVersionFile(coreDir / "previous_version.txt")) {
        pushIfUnique(*prev, false, true);
    }

    std::vector<std::string> scanned;
    for (const auto& entry : std::filesystem::directory_iterator(coreDir, ec)) {
        if (!entry.is_directory(ec)) continue;
        const auto name = entry.path().filename().string();
        if (name.size() < 2 || (name[0] != 'v' && name[0] != 'V')) continue;
        const auto ver = name.substr(1);
        if (!isSafeVersionString(ver)) continue;
        if (std::filesystem::is_regular_file(entry.path() / "CorridorKeyCore.dll", ec)) {
            scanned.push_back(ver);
        }
    }
    std::sort(scanned.begin(), scanned.end(), [](const std::string& a, const std::string& b) {
        const int cmp = compareVersionStrings(a, b);
        if (cmp != 0) return cmp > 0;
        return a > b;
    });
    for (const auto& ver : scanned) pushIfUnique(ver, false, false);
    return out;
}

// Merge targetDir into a semicolon-separated OFX_PLUGIN_PATH without duplicates (case-insensitive on Windows).
inline std::wstring mergeOfxPluginPath(std::wstring_view existing, std::wstring_view targetDir, bool removeInstead = false) {
    auto normalize = [](std::wstring_view s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == L' ' || s[a] == L'\t')) ++a;
        while (b > a && (s[b - 1] == L' ' || s[b - 1] == L'\t')) --b;
        std::wstring r(s.substr(a, b - a));
        while (r.size() > 3 && (r.back() == L'\\' || r.back() == L'/')) r.pop_back();
        std::wstring lower;
        lower.reserve(r.size());
        for (wchar_t c : r) {
            if (c == L'/') c = L'\\';
            lower.push_back(static_cast<wchar_t>(c >= L'A' && c <= L'Z' ? (c - L'A' + L'a') : c));
        }
        return std::pair{r, lower};
    };

    const auto [cleanTarget, normTarget] = normalize(targetDir);
    std::vector<std::wstring> kept;
    std::vector<std::wstring> seen;

    size_t pos = 0;
    while (pos <= existing.size()) {
        const size_t sep = existing.find(L';', pos);
        const auto seg = (sep == std::wstring_view::npos)
            ? existing.substr(pos)
            : existing.substr(pos, sep - pos);
        const auto [clean, norm] = normalize(seg);
        if (!clean.empty()) {
            const bool isTarget = (!normTarget.empty() && norm == normTarget);
            if (!(removeInstead && isTarget)) {
                if (std::find(seen.begin(), seen.end(), norm) == seen.end()) {
                    seen.push_back(norm);
                    kept.push_back(clean);
                }
            }
        }
        if (sep == std::wstring_view::npos) break;
        pos = sep + 1;
    }

    if (!removeInstead && !cleanTarget.empty() &&
        std::find(seen.begin(), seen.end(), normTarget) == seen.end()) {
        kept.insert(kept.begin(), cleanTarget);
    }

    std::wstring result;
    for (size_t i = 0; i < kept.size(); ++i) {
        if (i > 0) result.push_back(L';');
        result += kept[i];
    }
    return result;
}

} // namespace ckn::versioning

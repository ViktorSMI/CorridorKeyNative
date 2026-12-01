#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <winhttp.h>
#include <bcrypt.h>
#include "Core/Version.h"
#include "Core/ShimSupport.h"
#include "Core/MiniZip.h"
#include "tools/Weights/WeightOptimizer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::wstring utf8ToWide(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::string wideToUtf8(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::string toLowerAscii(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

fs::path exePath() {
    wchar_t buf[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, buf, 32768);
    if (!n || n >= 32768) throw std::runtime_error("Cannot determine executable path");
    return fs::path(buf);
}

fs::path defaultInstallRoot() {
    wchar_t buf[32768]{};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, 32768);
    if (n > 0 && n < 32768) return fs::path(buf) / L"CorridorKeyNative";
    throw std::runtime_error("LOCALAPPDATA environment variable is not set");
}

bool writeTextFileAtomic(const fs::path& file, std::string_view content) {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    const auto tmp = file.parent_path() / (file.filename().wstring() + L".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(content.data(), std::streamsize(content.size()));
        out.flush();
        if (!out) return false;
    }
    return MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

// Preserves all keys in %LOCALAPPDATA%\CorridorKeyNative\settings.ini.
struct SettingsIni {
    std::vector<std::pair<std::string, std::string>> entries;

    static SettingsIni load(const fs::path& file) {
        SettingsIni ini;
        std::ifstream in(file, std::ios::binary);
        if (!in) return ini;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            ini.entries.emplace_back(ckn::versioning::trimAscii(line.substr(0, eq)),
                                     ckn::versioning::trimAscii(line.substr(eq + 1)));
        }
        return ini;
    }

    std::string get(std::string_view key) const {
        for (const auto& [k, v] : entries) if (k == key) return v;
        return {};
    }

    void set(std::string_view key, std::string val) {
        for (auto& [k, v] : entries) {
            if (k == key) {
                v = std::move(val);
                return;
            }
        }
        entries.emplace_back(std::string(key), std::move(val));
    }

    void save(const fs::path& file) const {
        std::ostringstream oss;
        for (const auto& [k, v] : entries) {
            if (!v.empty()) oss << k << "=" << v << "\n";
        }
        writeTextFileAtomic(file, oss.str());
    }
};

// Hardware-accelerated SHA-256 via Windows BCrypt.
std::string sha256FileHex(const fs::path& path) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    DWORD objLen = 0, cbData = 0, hashLen = 0;

    auto cleanup = [&] {
        if (hash) BCryptDestroyHash(hash);
        if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    };

    try {
        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
            throw std::runtime_error("BCryptOpenAlgorithmProvider(SHA256) failed");
        if (BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objLen), sizeof(objLen), &cbData, 0) < 0 ||
            BCryptGetProperty(alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hashLen), sizeof(hashLen), &cbData, 0) < 0)
            throw std::runtime_error("BCryptGetProperty failed");

        std::vector<UCHAR> hashObj(objLen);
        if (BCryptCreateHash(alg, &hash, hashObj.data(), objLen, nullptr, 0, 0) < 0)
            throw std::runtime_error("BCryptCreateHash failed");

        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open file for SHA-256: " + path.string());
        std::vector<char> buf(1 << 20);
        while (in) {
            in.read(buf.data(), std::streamsize(buf.size()));
            const auto got = in.gcount();
            if (got > 0) {
                if (BCryptHashData(hash, reinterpret_cast<PUCHAR>(buf.data()), ULONG(got), 0) < 0)
                    throw std::runtime_error("BCryptHashData failed");
            }
        }
        std::vector<UCHAR> digest(hashLen);
        if (BCryptFinishHash(hash, digest.data(), hashLen, 0) < 0)
            throw std::runtime_error("BCryptFinishHash failed");
        cleanup();

        static constexpr char kHex[] = "0123456789abcdef";
        std::string hex;
        hex.reserve(digest.size() * 2);
        for (UCHAR b : digest) {
            hex.push_back(kHex[b >> 4]);
            hex.push_back(kHex[b & 0xf]);
        }
        return hex;
    } catch (...) {
        cleanup();
        throw;
    }
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    WinHttpHandle() = default;
    explicit WinHttpHandle(HINTERNET handle) : h(handle) {}
    ~WinHttpHandle() { if (h) WinHttpCloseHandle(h); }
    WinHttpHandle(const WinHttpHandle&) = delete;
    WinHttpHandle& operator=(const WinHttpHandle&) = delete;
    WinHttpHandle(WinHttpHandle&& o) noexcept : h(o.h) { o.h = nullptr; }
    WinHttpHandle& operator=(WinHttpHandle&& o) noexcept {
        if (this != &o) { if (h) WinHttpCloseHandle(h); h = o.h; o.h = nullptr; }
        return *this;
    }
    explicit operator bool() const { return h != nullptr; }
};

struct ParsedUrl {
    std::wstring host;
    std::wstring pathAndQuery;
    INTERNET_PORT port = INTERNET_DEFAULT_HTTPS_PORT;
    bool https = true;
};

ParsedUrl crackUrl(const std::wstring& url) {
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwHostNameLength = static_cast<DWORD>(-1);
    uc.dwUrlPathLength = static_cast<DWORD>(-1);
    uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(url.c_str(), DWORD(url.size()), 0, &uc))
        throw std::runtime_error("Invalid URL: " + wideToUtf8(url));
    ParsedUrl p;
    p.host.assign(uc.lpszHostName, uc.dwHostNameLength);
    p.pathAndQuery.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.dwExtraInfoLength > 0) p.pathAndQuery.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (p.pathAndQuery.empty()) p.pathAndQuery = L"/";
    p.port = uc.nPort;
    p.https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    return p;
}

WinHttpHandle openHttpSession(const std::wstring& proxy) {
    const DWORD accessType = proxy.empty() ? WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY : WINHTTP_ACCESS_TYPE_NAMED_PROXY;
    const wchar_t* proxyName = proxy.empty() ? WINHTTP_NO_PROXY_NAME : proxy.c_str();
    WinHttpHandle session(WinHttpOpen(L"CorridorKeyNative-Updater/1.0", accessType, proxyName, WINHTTP_NO_PROXY_BYPASS, 0));
    if (!session) throw std::runtime_error("WinHttpOpen failed (" + std::to_string(GetLastError()) + ")");
    WinHttpSetTimeouts(session.h, 15000, 20000, 30000, 60000);
    DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
    WinHttpSetOption(session.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols));
    return session;
}

struct HttpResponse {
    DWORD status = 0;
    std::string body;
};

HttpResponse httpGetString(const std::string& urlUtf8, const std::wstring& proxy) {
    const auto u = crackUrl(utf8ToWide(urlUtf8));
    for (int attempt = 0; attempt < 3; ++attempt) {
        try {
            auto session = openHttpSession(proxy);
            WinHttpHandle conn(WinHttpConnect(session.h, u.host.c_str(), u.port, 0));
            if (!conn) throw std::runtime_error("WinHttpConnect failed (" + std::to_string(GetLastError()) + ")");
            const DWORD flags = u.https ? WINHTTP_FLAG_SECURE : 0;
            WinHttpHandle req(WinHttpOpenRequest(conn.h, L"GET", u.pathAndQuery.c_str(), nullptr,
                                                 WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
            if (!req) throw std::runtime_error("WinHttpOpenRequest failed (" + std::to_string(GetLastError()) + ")");
            DWORD redirectPolicy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
            WinHttpSetOption(req.h, WINHTTP_OPTION_REDIRECT_POLICY, &redirectPolicy, sizeof(redirectPolicy));
            WinHttpAddRequestHeaders(req.h, L"Accept: application/json\r\n", static_cast<DWORD>(-1), WINHTTP_ADDREQ_FLAG_ADD);

            if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
                !WinHttpReceiveResponse(req.h, nullptr)) {
                throw std::runtime_error("HTTPS request failed (" + std::to_string(GetLastError()) + ") for " + urlUtf8);
            }

            DWORD status = 0, statusSize = sizeof(status);
            WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusSize, WINHTTP_NO_HEADER_INDEX);
            if (status >= 500 || status == 429) {
                throw std::runtime_error("HTTP " + std::to_string(status) + " for " + urlUtf8);
            }
            std::string body;
            std::vector<char> chunk(65536);
            while (true) {
                DWORD avail = 0;
                if (!WinHttpQueryDataAvailable(req.h, &avail)) throw std::runtime_error("WinHttpQueryDataAvailable failed");
                if (avail == 0) break;
                const DWORD toRead = std::min<DWORD>(avail, DWORD(chunk.size()));
                DWORD read = 0;
                if (!WinHttpReadData(req.h, chunk.data(), toRead, &read)) throw std::runtime_error("WinHttpReadData failed");
                if (read == 0) break;
                body.append(chunk.data(), read);
                if (body.size() > (size_t(8) << 20)) throw std::runtime_error("HTTP response too large");
            }
            return {status, std::move(body)};
        } catch (const std::exception&) {
            if (attempt + 1 >= 3) throw;
            Sleep(350 * DWORD(attempt + 1));
        }
    }
    throw std::runtime_error("HTTPS request failed for " + urlUtf8);
}

void httpDownloadFile(const std::string& urlUtf8, const fs::path& destPath, uint64_t expectedBytes,
                      const std::wstring& proxy, const std::string& label, bool quiet) {
    std::error_code ec;
    fs::create_directories(destPath.parent_path(), ec);
    const auto partial = fs::path(destPath.wstring() + L".partial");

    for (int attempt = 0; attempt < 5; ++attempt) {
        uint64_t existingOffset = 0;
        if (fs::is_regular_file(partial, ec)) {
            existingOffset = fs::file_size(partial, ec);
            if (expectedBytes > 0 && existingOffset > expectedBytes) {
                fs::remove(partial, ec);
                existingOffset = 0;
            }
            if (expectedBytes > 0 && existingOffset == expectedBytes) {
                if (!MoveFileExW(partial.c_str(), destPath.c_str(), MOVEFILE_REPLACE_EXISTING))
                    throw std::runtime_error("Cannot finalize downloaded file: " + destPath.string());
                return;
            }
        }

        try {
            const auto u = crackUrl(utf8ToWide(urlUtf8));
            auto session = openHttpSession(proxy);
            WinHttpHandle conn(WinHttpConnect(session.h, u.host.c_str(), u.port, 0));
            if (!conn) throw std::runtime_error("WinHttpConnect failed");
            const DWORD flags = u.https ? WINHTTP_FLAG_SECURE : 0;
            WinHttpHandle req(WinHttpOpenRequest(conn.h, L"GET", u.pathAndQuery.c_str(), nullptr,
                                                 WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags));
            if (!req) throw std::runtime_error("WinHttpOpenRequest failed");
            DWORD redirectPolicy = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
            WinHttpSetOption(req.h, WINHTTP_OPTION_REDIRECT_POLICY, &redirectPolicy, sizeof(redirectPolicy));

            if (existingOffset > 0) {
                const std::wstring rangeHdr = L"Range: bytes=" + std::to_wstring(existingOffset) + L"-\r\n";
                WinHttpAddRequestHeaders(req.h, rangeHdr.c_str(), DWORD(rangeHdr.size()), WINHTTP_ADDREQ_FLAG_ADD);
            }

            if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
                !WinHttpReceiveResponse(req.h, nullptr)) {
                throw std::runtime_error("HTTP request failed (" + std::to_string(GetLastError()) + ")");
            }

            DWORD status = 0, statusSize = sizeof(status);
            WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                WINHTTP_HEADER_NAME_BY_INDEX, &status, &statusSize, WINHTTP_NO_HEADER_INDEX);
            if (status >= 500 || status == 429) {
                throw std::runtime_error("HTTP " + std::to_string(status) + " for " + urlUtf8);
            }
            if (status == 416 && expectedBytes > 0 && existingOffset == expectedBytes) {
                MoveFileExW(partial.c_str(), destPath.c_str(), MOVEFILE_REPLACE_EXISTING);
                return;
            }
            if (status != 200 && status != 206) {
                throw std::runtime_error("HTTP " + std::to_string(status) + " downloading " + label);
            }

            uint64_t totalBytes = expectedBytes;
            wchar_t clBuf[64]{};
            DWORD clSize = sizeof(clBuf);
            if (WinHttpQueryHeaders(req.h, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX,
                                    clBuf, &clSize, WINHTTP_NO_HEADER_INDEX)) {
                const uint64_t cl = std::stoull(clBuf);
                totalBytes = (status == 206) ? (existingOffset + cl) : cl;
            }

            std::ios::openmode mode = std::ios::binary | ((status == 206 && existingOffset > 0) ? std::ios::app : std::ios::trunc);
            if (status == 200) existingOffset = 0;
            std::ofstream out(partial, mode);
            if (!out) throw std::runtime_error("Cannot open partial download file: " + partial.string());

            uint64_t written = existingOffset;
            uint64_t sessionBytes = 0;
            const auto tStart = std::chrono::steady_clock::now();
            auto lastPrint = tStart;
            int lastQuietPct = -10;
            std::vector<char> buf(256 << 10);

            while (true) {
                DWORD avail = 0;
                if (!WinHttpQueryDataAvailable(req.h, &avail))
                    throw std::runtime_error("Download interrupted (" + std::to_string(GetLastError()) + ")");
                if (avail == 0) break;
                const DWORD toRead = std::min<DWORD>(avail, DWORD(buf.size()));
                DWORD read = 0;
                if (!WinHttpReadData(req.h, buf.data(), toRead, &read))
                    throw std::runtime_error("Read failed during download (" + std::to_string(GetLastError()) + ")");
                if (read == 0) break;
                out.write(buf.data(), std::streamsize(read));
                if (!out) throw std::runtime_error("Disk write failed for " + partial.string());
                written += read;
                sessionBytes += read;

                const auto now = std::chrono::steady_clock::now();
                const double sec = std::chrono::duration<double>(now - tStart).count();
                const double mbps = sec > 0.05 ? (double(sessionBytes) / (1024.0 * 1024.0) / sec) : 0.0;
                if (quiet) {
                    if (totalBytes > 0) {
                        const int pct = int(written * 100 / totalBytes);
                        if (pct >= lastQuietPct + 10) {
                            lastQuietPct = pct;
                            std::cout << "PROGRESS=" << label << " " << pct << "%\n" << std::flush;
                        }
                    }
                } else if (std::chrono::duration<double>(now - lastPrint).count() >= 0.25) {
                    lastPrint = now;
                    std::ostringstream line;
                    line << "\r  " << label << ": " << std::fixed << std::setprecision(1)
                         << (double(written) / (1024.0 * 1024.0));
                    if (totalBytes > 0) {
                        line << " / " << (double(totalBytes) / (1024.0 * 1024.0)) << " MiB ("
                             << (written * 100 / totalBytes) << "%)";
                    } else {
                        line << " MiB";
                    }
                    line << "  " << mbps << " MB/s   ";
                    std::cout << line.str() << std::flush;
                }
            }
            out.flush();
            out.close();

            if (!quiet) {
                std::cout << "\r  " << label << ": " << std::fixed << std::setprecision(1)
                          << (double(written) / (1024.0 * 1024.0)) << " MiB (100%)          \n" << std::flush;
            }
            if (expectedBytes > 0 && written != expectedBytes) {
                throw std::runtime_error("Incomplete download for " + label + " (" +
                                         std::to_string(written) + " / " + std::to_string(expectedBytes) + " bytes)");
            }
            if (!MoveFileExW(partial.c_str(), destPath.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                throw std::runtime_error("Cannot move completed download into place: " + destPath.string());
            }
            return;
        } catch (const std::exception& ex) {
            if (attempt + 1 >= 5) throw;
            if (!quiet) std::cout << "\n  Retry " << (attempt + 1) << "/4 after error: " << ex.what() << "\n";
            Sleep(1500);
        }
    }
}

// Lightweight JSON string value extractor (matches "key": "value").
std::optional<std::string> jsonStringField(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    size_t pos = 0;
    while ((pos = json.find(needle, pos)) != std::string_view::npos) {
        pos += needle.size();
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
        if (pos >= json.size() || json[pos] != ':') continue;
        ++pos;
        while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\r' || json[pos] == '\n')) ++pos;
        if (pos >= json.size() || json[pos] != '"') continue;
        ++pos;
        std::string val;
        while (pos < json.size()) {
            const char c = json[pos++];
            if (c == '"') return val;
            if (c == '\\' && pos < json.size()) {
                const char esc = json[pos++];
                if (esc == 'n') val.push_back('\n');
                else if (esc == 'r') val.push_back('\r');
                else if (esc == 't') val.push_back('\t');
                else val.push_back(esc);
            } else {
                val.push_back(c);
            }
        }
    }
    return std::nullopt;
}

struct ReleaseManifest {
    std::string version;
    std::string tag;
    std::string commit;
    std::string coreZipUrl;
    std::string coreSha256;
    std::string shimUrl;
    std::string shimSha256;
    std::string setupUrl;
    std::string setupSha256;
};

ReleaseManifest fetchLatestRelease(const std::string& repo, const std::wstring& proxy) {
    if (repo.empty() || repo.find('/') == std::string::npos) {
        throw std::runtime_error("GitHub repository is not configured (set --repo owner/repo or update_repo in settings.ini)");
    }
    // Zero-rate-limit direct latest.json download from GitHub Releases!
    const std::string manifestUrl = "https://github.com/" + repo + "/releases/latest/download/latest.json";
    const auto resp = httpGetString(manifestUrl, proxy);
    if (resp.status == 200) {
        ReleaseManifest m;
        m.version = ckn::versioning::stripLeadingV(jsonStringField(resp.body, "version").value_or(""));
        m.tag = jsonStringField(resp.body, "tag").value_or("v" + m.version);
        m.commit = jsonStringField(resp.body, "commit").value_or("");
        m.coreZipUrl = jsonStringField(resp.body, "core_zip_url").value_or("");
        m.coreSha256 = toLowerAscii(jsonStringField(resp.body, "core_sha256").value_or(""));
        m.shimUrl = jsonStringField(resp.body, "shim_url").value_or("");
        m.shimSha256 = toLowerAscii(jsonStringField(resp.body, "shim_sha256").value_or(""));
        m.setupUrl = jsonStringField(resp.body, "setup_url").value_or("");
        m.setupSha256 = toLowerAscii(jsonStringField(resp.body, "setup_sha256").value_or(""));
        if (!ckn::versioning::isSafeVersionString(m.version) || m.coreZipUrl.empty()) {
            throw std::runtime_error("Malformed latest.json manifest from " + repo);
        }
        return m;
    }
    throw std::runtime_error("Could not fetch latest release manifest from " + manifestUrl +
                             " (HTTP " + std::to_string(resp.status) + ")");
}

void updateUserOfxPluginPath(const fs::path& ofxDir, bool removeInstead, bool quiet) {
    HKEY key = nullptr;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, L"Environment", 0, KEY_READ | KEY_WRITE, &key) != ERROR_SUCCESS) {
        throw std::runtime_error("Cannot open HKCU\\Environment registry key");
    }
    struct KeyCloser { HKEY k; ~KeyCloser() { if (k) RegCloseKey(k); } } closer{key};

    std::wstring existing;
    DWORD type = 0, bytes = 0;
    if (RegQueryValueExW(key, L"OFX_PLUGIN_PATH", nullptr, &type, nullptr, &bytes) == ERROR_SUCCESS &&
        (type == REG_SZ || type == REG_EXPAND_SZ) && bytes >= sizeof(wchar_t)) {
        existing.resize(bytes / sizeof(wchar_t));
        if (RegQueryValueExW(key, L"OFX_PLUGIN_PATH", nullptr, &type,
                             reinterpret_cast<LPBYTE>(existing.data()), &bytes) == ERROR_SUCCESS) {
            while (!existing.empty() && existing.back() == L'\0') existing.pop_back();
        } else {
            existing.clear();
        }
    }

    const std::wstring merged = ckn::versioning::mergeOfxPluginPath(existing, ofxDir.wstring(), removeInstead);
    if (merged.empty() && removeInstead) {
        RegDeleteValueW(key, L"OFX_PLUGIN_PATH");
    } else {
        const DWORD writeBytes = DWORD((merged.size() + 1) * sizeof(wchar_t));
        if (RegSetValueExW(key, L"OFX_PLUGIN_PATH", 0, REG_EXPAND_SZ,
                           reinterpret_cast<const BYTE*>(merged.c_str()), writeBytes) != ERROR_SUCCESS) {
            throw std::runtime_error("Failed writing HKCU\\Environment\\OFX_PLUGIN_PATH");
        }
    }
    DWORD_PTR result = 0;
    SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0,
                        reinterpret_cast<LPARAM>(L"Environment"), SMTO_ABORTIFHUNG, 2000, &result);
    if (!quiet) {
        std::cout << (removeInstead ? "Removed from " : "Registered in ")
                  << "user OFX_PLUGIN_PATH: " << ofxDir.string() << "\n";
    }
}

void installShimFile(const fs::path& srcShim, const fs::path& installRoot, bool quiet) {
    const fs::path win64Dir = installRoot / L"ofx" / L"CorridorKeyNative.ofx.bundle" / L"Contents" / L"Win64";
    std::error_code ec;
    fs::create_directories(win64Dir, ec);
    const fs::path dstShim = win64Dir / L"CorridorKeyNative.ofx";

    // Remove any legacy sibling CorridorKeyCore.dll so installed shim always loads from core\active_version.txt.
    const fs::path staleSibling = win64Dir / L"CorridorKeyCore.dll";
    if (fs::exists(staleSibling, ec)) fs::remove(staleSibling, ec);

    if (fs::is_regular_file(dstShim, ec)) {
        // Avoid error if Resolve currently holds the eternal shim open and bytes are identical.
        if (sha256FileHex(srcShim) == sha256FileHex(dstShim)) {
            if (!quiet) std::cout << "OFX loader shim is already up to date.\n";
            return;
        }
    }
    if (!CopyFileW(srcShim.c_str(), dstShim.c_str(), FALSE)) {
        const DWORD err = GetLastError();
        if (fs::is_regular_file(dstShim, ec)) {
            // Existing eternal shim is locked by running Resolve; keeping it is completely safe!
            if (!quiet) std::cout << "Note: OFX shim is currently in use by Resolve (kept existing shim).\n";
            return;
        }
        throw std::runtime_error("Cannot install CorridorKeyNative.ofx (Win32 error " + std::to_string(err) + ")");
    }
    if (!quiet) std::cout << "Installed OFX loader shim: " << dstShim.string() << "\n";
}

void activateCoreVersion(const fs::path& installRoot, const std::string& version, const fs::path& coreDllSrc, bool quiet) {
    if (!ckn::versioning::isSafeVersionString(version))
        throw std::runtime_error("Unsafe version string: " + version);
    const fs::path coreDir = installRoot / L"core";
    const fs::path verDir = coreDir / ("v" + version);
    std::error_code ec;
    fs::create_directories(verDir, ec);
    const fs::path dstDll = verDir / L"CorridorKeyCore.dll";

    std::error_code eqEc;
    const bool sameFile = fs::exists(dstDll, eqEc) && fs::equivalent(coreDllSrc, dstDll, eqEc);
    if (!sameFile) {
        const fs::path tmpDll = verDir / L"CorridorKeyCore.dll.tmp";
        if (!CopyFileW(coreDllSrc.c_str(), tmpDll.c_str(), FALSE))
            throw std::runtime_error("Cannot copy CorridorKeyCore.dll into " + verDir.string());
        if (!MoveFileExW(tmpDll.c_str(), dstDll.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            fs::remove(tmpDll, ec);
            throw std::runtime_error("Cannot finalize CorridorKeyCore.dll (version v" + version + " may be in use)");
        }
    }

    const auto activeFile = coreDir / L"active_version.txt";
    const auto prevFile = coreDir / L"previous_version.txt";
    const auto oldActive = ckn::versioning::readVersionFile(activeFile);
    if (oldActive && *oldActive != version) {
        writeTextFileAtomic(prevFile, *oldActive + "\n");
    }
    if (!writeTextFileAtomic(activeFile, version + "\n")) {
        throw std::runtime_error("Failed updating active_version.txt");
    }
    if (!quiet) std::cout << "Activated CorridorKeyCore v" << version << " -> " << dstDll.string() << "\n";
}

void installUpdaterBinary(const fs::path& srcExe, const fs::path& installRoot) {
    const fs::path target = installRoot / L"CorridorKeyUpdater.exe";
    const fs::path oldTarget = installRoot / L"CorridorKeyUpdater.exe.old";
    std::error_code ec;
    fs::create_directories(installRoot, ec);
    DeleteFileW(oldTarget.c_str()); // Clean up any leftover from a previous self-update.
    if (fs::is_regular_file(target, ec)) {
        if (fs::equivalent(srcExe, target, ec)) return;
        if (sha256FileHex(srcExe) == sha256FileHex(target)) return;
        // Rename running updater aside (Windows allows renaming a running .exe, then writing the new one in place).
        MoveFileExW(target.c_str(), oldTarget.c_str(), MOVEFILE_REPLACE_EXISTING);
    }
    if (!CopyFileW(srcExe.c_str(), target.c_str(), FALSE)) {
        // Restore old binary if copy failed.
        if (fs::is_regular_file(oldTarget, ec) && !fs::is_regular_file(target, ec)) {
            MoveFileExW(oldTarget.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
    }
}

void copySelfAsUpdater(const fs::path& installRoot) {
    installUpdaterBinary(exePath(), installRoot);
}

bool ownsDedicatedConsole() {
    DWORD pids[2]{};
    return GetConsoleProcessList(pids, 2) == 1;
}

struct UpstreamWeight {
    const char* name;
    const char* url;
    uint64_t bytes;
    const char* sha256;
};

constexpr UpstreamWeight kCorridorKeyUpstream{
    "corridorkey_v2.safetensors",
    "https://huggingface.co/nikopueringer/CorridorKey2.0/resolve/main/corridorkey_v2.safetensors?download=true",
    2661698720ull,
    "c43596de98cc8866d577c8a9f9ea239acdf3f7a130ff24e25db4375a50590436"
};

constexpr std::array<UpstreamWeight, 4> kFoundationUpstreams{{
    {
        "foundation_stats.safetensors",
        "https://huggingface.co/nikopueringer/CorridorKey2.0/resolve/main/foundation_stats.safetensors",
        18864ull,
        "924783ceddd293fd470126332ce328166faea6c4c8d2f36402d5b95187166af3"
    },
    {
        "cradio.safetensors",
        "https://huggingface.co/nvidia/C-RADIOv4-SO400M/resolve/c0457f5dc26ca145f954cd4fc5bb6114e5705ad8/model.safetensors",
        1724986512ull,
        "23e0c117de49d4ce909150fe6658d470829e6639647c7a5b035ce82e0d5b763c"
    },
    {
        "moge.pt",
        "https://huggingface.co/Ruicheng/moge-2-vitb-normal/resolve/ca5f0e07ff01d3e5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6/model.pt",
        419110160ull,
        "16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6"
    },
    {
        "rvm.npz",
        "https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_small16_256_204031069.npz",
        270086372ull,
        "8821ba9f5d983b9a3746bb5fe86b9c2ea834fe9985ab7b02438b917438bf2ede"
    }
}};

void downloadAndVerifyUpstream(const UpstreamWeight& w, const fs::path& dir, const std::wstring& proxy, bool quiet) {
    const fs::path dst = dir / w.name;
    std::error_code ec;
    if (fs::is_regular_file(dst, ec) && fs::file_size(dst, ec) == w.bytes) {
        if (!quiet) std::cout << "  Verifying existing " << w.name << "...\n";
        if (sha256FileHex(dst) == w.sha256) {
            if (!quiet) std::cout << "  OK (SHA-256 verified): " << w.name << "\n";
            return;
        }
        fs::remove(dst, ec);
    }
    httpDownloadFile(w.url, dst, w.bytes, proxy, w.name, quiet);
    if (!quiet) std::cout << "  Verifying SHA-256 for " << w.name << "...\n";
    const auto actual = sha256FileHex(dst);
    if (actual != w.sha256) {
        fs::remove(dst, ec);
        throw std::runtime_error(std::string("SHA-256 mismatch for ") + w.name + " (got " + actual + ")");
    }
    if (!quiet) std::cout << "  SHA-256 OK: " << w.name << "\n";
}

bool hasReadyModels(const fs::path& modelsDir) {
    std::error_code ec;
    const auto ck = modelsDir / L"corridorkey_v2.safetensors";
    const auto fn = modelsDir / L"foundations.safetensors";
    return fs::is_regular_file(ck, ec) && fs::file_size(ck, ec) > (size_t(100) << 20) &&
           fs::is_regular_file(fn, ec) && fs::file_size(fn, ec) > (size_t(100) << 20);
}

void installAndOptimizeModels(const fs::path& modelsDir, const std::wstring& proxy,
                              bool force, bool keepRaw, bool quiet) {
    std::error_code ec;
    fs::create_directories(modelsDir, ec);
    const fs::path ckOut = modelsDir / L"corridorkey_v2.safetensors";
    const fs::path fnOut = modelsDir / L"foundations.safetensors";
    const fs::path rawDir = modelsDir / L"_raw_downloads";

    auto logFn = [quiet](const std::string& msg) {
        if (quiet) std::cout << "PROGRESS=" << msg << "\n" << std::flush;
        else std::cout << "  " << msg << "\n" << std::flush;
    };

    // Phase 1: CorridorKey v2 (download 2.66 GB -> native C++ BF16 1.26 GiB -> delete raw to save disk space!)
    if (force || !fs::is_regular_file(ckOut, ec) || fs::file_size(ckOut, ec) < (size_t(100) << 20)) {
        if (!quiet) std::cout << "\n[Models 1/2] Downloading & optimizing CorridorKey 2.0 (BF16)...\n";
        downloadAndVerifyUpstream(kCorridorKeyUpstream, rawDir, proxy, quiet);
        ckn::weights_tool::optimizeSafetensorsToBf16(rawDir / kCorridorKeyUpstream.name, ckOut, true, logFn);
        if (!keepRaw) fs::remove(rawDir / kCorridorKeyUpstream.name, ec);
    } else if (!quiet) {
        std::cout << "[Models 1/2] corridorkey_v2.safetensors already present.\n";
    }

    // Phase 2: Foundations (download C-RADIO + MoGe + RVM + stats -> native C++ BF16 1.07 GiB in one pass -> delete raw!)
    if (force || !fs::is_regular_file(fnOut, ec) || fs::file_size(fnOut, ec) < (size_t(100) << 20)) {
        if (!quiet) std::cout << "\n[Models 2/2] Downloading & optimizing Foundations (RADIO + MoGe + RVM -> BF16)...\n";
        for (const auto& w : kFoundationUpstreams) {
            downloadAndVerifyUpstream(w, rawDir, proxy, quiet);
        }
        ckn::weights_tool::buildFoundations(rawDir, fnOut, /*packBf16=*/true, /*overwrite=*/true, logFn);
        if (!keepRaw) {
            for (const auto& w : kFoundationUpstreams) fs::remove(rawDir / w.name, ec);
        }
    } else if (!quiet) {
        std::cout << "[Models 2/2] foundations.safetensors already present.\n";
    }

    if (!keepRaw) fs::remove_all(rawDir, ec);
    if (!quiet) std::cout << "\nModels ready in: " << modelsDir.string() << " (~2.38 GiB BF16)\n";
}

void warnIfDuplicateExists(bool quiet) {
    if (quiet) return;
    std::error_code ec;
    const fs::path systemBundle = L"C:\\Program Files\\Common Files\\OFX\\Plugins\\CorridorKeyNative.ofx.bundle";
    if (fs::exists(systemBundle, ec)) {
        std::cout << "\nNote: another copy exists at:\n  "
                  << systemBundle.string()
                  << "\nRemove it to avoid duplicate plugins in DaVinci Resolve.\n";
    }
}

void printUsage() {
    std::cout << "CorridorKey Native Setup v" << CKN_VERSION_STR << "\n"
              << "Usage:\n"
              << "  CorridorKeySetup.exe                         Install or update\n"
              << "  CorridorKeySetup.exe --check                 Check for updates\n"
              << "  CorridorKeySetup.exe --update                Download and install the latest version\n"
              << "  CorridorKeySetup.exe --install-local <dir>   Install from a local build folder\n"
              << "  CorridorKeySetup.exe --install-models        Download and pack model weights (BF16)\n"
              << "  CorridorKeySetup.exe --uninstall             Remove from OFX_PLUGIN_PATH\n"
              << "Options:\n"
              << "  --repo <owner/repo>    GitHub repository\n"
              << "  --version <X.Y.Z>      Version tag for --install-local\n"
              << "  --install-dir <dir>    Install folder (default: %LOCALAPPDATA%\\CorridorKeyNative)\n"
              << "  --models-dir <dir>     Models folder\n"
              << "  --proxy <url>          HTTP/HTTPS proxy (e.g. http://127.0.0.1:7890)\n"
              << "  --skip-models          Skip model check during install\n"
              << "  --force-models         Re-download and re-pack models\n"
              << "  --keep-raw             Keep original FP32 files after packing\n"
              << "  --purge-models         Also remove models/ during --uninstall\n"
              << "  --quiet                Machine-readable output\n";
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    bool interactive = (argc == 1);
    bool quiet = false;
    bool pauseOnExit = false;
    bool doCheck = false, doUpdate = false, doInstallModels = false, doUninstall = false;
    bool skipModels = false, forceModels = false, keepRaw = false, purgeModels = false, noEnv = false;
    std::string repoOverride, versionOverride, currentVersionOverride;
    std::wstring proxy;
    fs::path installDir, localSourceDir, modelsDirOverride;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::wstring_view arg(argv[i]);
            auto nextArg = [&]() -> std::wstring {
                if (++i >= argc) throw std::runtime_error("Missing value after " + wideToUtf8(arg));
                return argv[i];
            };
            if (arg == L"--help" || arg == L"-h") { printUsage(); return 0; }
            else if (arg == L"--check") doCheck = true;
            else if (arg == L"--update") doUpdate = true;
            else if (arg == L"--install-models") doInstallModels = true;
            else if (arg == L"--uninstall") doUninstall = true;
            else if (arg == L"--skip-models") skipModels = true;
            else if (arg == L"--force-models") forceModels = true;
            else if (arg == L"--keep-raw") keepRaw = true;
            else if (arg == L"--purge-models") purgeModels = true;
            else if (arg == L"--no-env") noEnv = true;
            else if (arg == L"--quiet") quiet = true;
            else if (arg == L"--pause") pauseOnExit = true;
            else if (arg == L"--repo") repoOverride = wideToUtf8(nextArg());
            else if (arg == L"--version") versionOverride = ckn::versioning::stripLeadingV(wideToUtf8(nextArg()));
            else if (arg == L"--current-version") currentVersionOverride = ckn::versioning::stripLeadingV(wideToUtf8(nextArg()));
            else if (arg == L"--install-dir") installDir = nextArg();
            else if (arg == L"--install-local") localSourceDir = nextArg();
            else if (arg == L"--models-dir") modelsDirOverride = nextArg();
            else if (arg == L"--proxy") proxy = nextArg();
            else throw std::runtime_error("Unknown option: " + wideToUtf8(arg));
        }

        const fs::path root = installDir.empty() ? defaultInstallRoot() : installDir;
        DeleteFileW((root / L"CorridorKeyUpdater.exe.old").c_str());
        const fs::path settingsFile = root / L"settings.ini";
        auto ini = SettingsIni::load(settingsFile);

        std::string repo = repoOverride;
        if (repo.empty()) repo = ini.get("update_repo");
        if (repo.empty()) repo = CKN_GITHUB_REPO;
        if (!repoOverride.empty()) {
            ini.set("update_repo", repoOverride);
            ini.save(settingsFile);
        }

        fs::path modelsDir = modelsDirOverride;
        if (modelsDir.empty()) {
            const auto savedModels = ini.get("models_folder");
            if (!savedModels.empty()) modelsDir = fs::path(utf8ToWide(savedModels));
            else modelsDir = root / L"models";
        }

        const auto activeVer = ckn::versioning::readVersionFile(root / L"core" / L"active_version.txt").value_or("");

        if (doUninstall) {
            updateUserOfxPluginPath(root / L"ofx", /*removeInstead=*/true, quiet);
            std::error_code ec;
            fs::remove_all(root / L"ofx", ec);
            fs::remove_all(root / L"core", ec);
            if (purgeModels) fs::remove_all(root / L"models", ec);
            if (!quiet) std::cout << "Uninstalled CorridorKey Native (restart DaVinci Resolve).\n";
            return 0;
        }

        if (doCheck) {
            const auto latest = fetchLatestRelease(repo, proxy);
            const std::string running = !currentVersionOverride.empty() ? currentVersionOverride
                : (!activeVer.empty() ? activeVer : std::string(CKN_VERSION_STR));
            if (!activeVer.empty() &&
                ckn::versioning::compareVersionStrings(running, activeVer) < 0 &&
                ckn::versioning::compareVersionStrings(activeVer, latest.version) >= 0) {
                std::cout << "STATUS=RESTART_REQUIRED\nCURRENT=" << running << "\nPENDING=" << activeVer
                          << "\nLATEST=" << latest.version << "\n";
                return 0;
            }
            const int cmp = ckn::versioning::compareVersionStrings(running, latest.version);
            if (cmp < 0) {
                std::cout << "STATUS=UPDATE_AVAILABLE\nCURRENT=" << running << "\nLATEST=" << latest.version
                          << "\nTAG=" << latest.tag << "\n";
            } else {
                std::cout << "STATUS=UP_TO_DATE\nCURRENT=" << running << "\nLATEST=" << latest.version << "\n";
            }
            return 0;
        }

        if (!localSourceDir.empty()) {
            // Find CorridorKeyNative.ofx and CorridorKeyCore.dll inside localSourceDir (directly or in bundle).
            auto findFile = [&](const wchar_t* name) -> fs::path {
                std::error_code ec;
                const std::array<fs::path, 3> probes{
                    localSourceDir / name,
                    localSourceDir / L"CorridorKeyNative.ofx.bundle" / L"Contents" / L"Win64" / name,
                    localSourceDir / L"ofx" / L"CorridorKeyNative.ofx.bundle" / L"Contents" / L"Win64" / name
                };
                for (const auto& p : probes) if (fs::is_regular_file(p, ec)) return p;
                throw std::runtime_error(std::string("Cannot find ") + wideToUtf8(name) + " in " + localSourceDir.string());
            };
            const fs::path shimSrc = findFile(L"CorridorKeyNative.ofx");
            const fs::path coreSrc = findFile(L"CorridorKeyCore.dll");
            const std::string ver = versionOverride.empty() ? std::string(CKN_VERSION_STR) : versionOverride;

            installShimFile(shimSrc, root, quiet);
            activateCoreVersion(root, ver, coreSrc, quiet);
            copySelfAsUpdater(root);
            if (!noEnv) updateUserOfxPluginPath(root / L"ofx", false, quiet);
            warnIfDuplicateExists(quiet);
            if (doInstallModels) installAndOptimizeModels(modelsDir, proxy, forceModels, keepRaw, quiet);
            if (quiet) std::cout << "STATUS=INSTALLED\nVERSION=" << ver << "\n";
            else std::cout << "\nInstalled v" << ver << " into " << root.string() << "\n";
            return 0;
        }

        if (doUpdate) {
            const auto latest = fetchLatestRelease(repo, proxy);
            const std::string running = !currentVersionOverride.empty() ? currentVersionOverride
                : (!activeVer.empty() ? activeVer : std::string(CKN_VERSION_STR));
            if (!activeVer.empty() && ckn::versioning::compareVersionStrings(activeVer, latest.version) >= 0) {
                if (ckn::versioning::compareVersionStrings(running, activeVer) < 0) {
                    std::cout << "STATUS=RESTART_REQUIRED\nCURRENT=" << running << "\nPENDING=" << activeVer
                              << "\nLATEST=" << latest.version << "\n";
                } else {
                    std::cout << "STATUS=UP_TO_DATE\nCURRENT=" << running << "\nLATEST=" << latest.version << "\n";
                }
                return 0;
            }
            if (activeVer.empty() && ckn::versioning::compareVersionStrings(running, latest.version) >= 0) {
                std::cout << "STATUS=UP_TO_DATE\nCURRENT=" << running << "\nLATEST=" << latest.version << "\n";
                return 0;
            }
            const fs::path tmpDir = root / L"core" / L"_staging";
            std::error_code ec;
            fs::remove_all(tmpDir, ec);
            fs::create_directories(tmpDir, ec);
            const fs::path zipPath = tmpDir / L"core.zip";
            httpDownloadFile(latest.coreZipUrl, zipPath, 0, proxy, "CorridorKeyCore v" + latest.version, quiet);
            if (!latest.coreSha256.empty()) {
                const auto actual = sha256FileHex(zipPath);
                if (actual != latest.coreSha256) {
                    fs::remove_all(tmpDir, ec);
                    throw std::runtime_error("SHA-256 verification failed for core update (got " + actual + ")");
                }
            }
            const fs::path extractDir = tmpDir / L"extracted";
            ckn::minizip::ZipArchive zip(zipPath);
            zip.extractAll(extractDir);
            const fs::path coreDll = extractDir / L"CorridorKeyCore.dll";
            if (!fs::is_regular_file(coreDll, ec)) {
                fs::remove_all(tmpDir, ec);
                throw std::runtime_error("CorridorKeyCore.dll missing inside downloaded release zip");
            }
            // Also install shim if missing (first-time online bootstrap).
            const fs::path installedShim = root / L"ofx" / L"CorridorKeyNative.ofx.bundle" / L"Contents" / L"Win64" / L"CorridorKeyNative.ofx";
            if (!fs::is_regular_file(installedShim, ec) && !latest.shimUrl.empty()) {
                const fs::path shimTmp = tmpDir / L"CorridorKeyNative.ofx";
                httpDownloadFile(latest.shimUrl, shimTmp, 0, proxy, "CorridorKeyNative.ofx", quiet);
                if (!latest.shimSha256.empty() && sha256FileHex(shimTmp) != latest.shimSha256)
                    throw std::runtime_error("SHA-256 verification failed for OFX shim");
                installShimFile(shimTmp, root, quiet);
                if (!noEnv) updateUserOfxPluginPath(root / L"ofx", false, quiet);
            }
            activateCoreVersion(root, latest.version, coreDll, quiet);
            // Self-update CorridorKeyUpdater.exe if the release ships a newer setup binary.
            if (!latest.setupUrl.empty()) {
                const fs::path installedUpdater = root / L"CorridorKeyUpdater.exe";
                const bool needUpdater = !fs::is_regular_file(installedUpdater, ec) ||
                                         latest.setupSha256.empty() ||
                                         sha256FileHex(installedUpdater) != latest.setupSha256;
                if (needUpdater) {
                    try {
                        const fs::path setupTmp = tmpDir / L"CorridorKeySetup.exe";
                        httpDownloadFile(latest.setupUrl, setupTmp, 0, proxy, "CorridorKeyUpdater v" + latest.version, quiet);
                        if (latest.setupSha256.empty() || sha256FileHex(setupTmp) == latest.setupSha256) {
                            installUpdaterBinary(setupTmp, root);
                        }
                    } catch (...) {
                        // Non-fatal: core update already succeeded; keep existing updater.
                    }
                }
            } else {
                copySelfAsUpdater(root);
            }
            fs::remove_all(tmpDir, ec);
            std::cout << "STATUS=UPDATED\nVERSION=" << latest.version << "\n";
            return 0;
        }

        if (doInstallModels) {
            installAndOptimizeModels(modelsDir, proxy, forceModels, keepRaw, quiet);
            if (quiet) std::cout << "STATUS=MODELS_READY\n";
            else if (pauseOnExit || ownsDedicatedConsole()) {
                std::cout << "\nModels are ready. Press Enter to close...";
                std::string dummy;
                std::getline(std::cin, dummy);
            }
            return 0;
        }

        // Default interactive install / update flow.
        std::cout << "CorridorKey Native v" << CKN_VERSION_STR << "\n"
                  << "Install folder: " << root.string() << "\n\n";

        const fs::path selfDir = exePath().parent_path();
        std::error_code ec;
        const bool hasLocalBundle = fs::is_regular_file(selfDir / L"CorridorKeyNative.ofx", ec) &&
                                    fs::is_regular_file(selfDir / L"CorridorKeyCore.dll", ec);
        if (hasLocalBundle) {
            const std::string ver = versionOverride.empty() ? std::string(CKN_VERSION_STR) : versionOverride;
            installShimFile(selfDir / L"CorridorKeyNative.ofx", root, false);
            activateCoreVersion(root, ver, selfDir / L"CorridorKeyCore.dll", false);
            copySelfAsUpdater(root);
            if (!noEnv) updateUserOfxPluginPath(root / L"ofx", false, false);
        } else if (!repo.empty()) {
            const auto latest = fetchLatestRelease(repo, proxy);
            const fs::path tmpDir = root / L"core" / L"_staging";
            fs::remove_all(tmpDir, ec);
            fs::create_directories(tmpDir, ec);
            const fs::path zipPath = tmpDir / L"core.zip";
            httpDownloadFile(latest.coreZipUrl, zipPath, 0, proxy, "CorridorKeyCore v" + latest.version, false);
            if (!latest.coreSha256.empty() && sha256FileHex(zipPath) != latest.coreSha256)
                throw std::runtime_error("SHA-256 verification failed for core zip");
            const fs::path extractDir = tmpDir / L"extracted";
            ckn::minizip::ZipArchive(zipPath).extractAll(extractDir);
            if (!latest.shimUrl.empty()) {
                const fs::path shimTmp = tmpDir / L"CorridorKeyNative.ofx";
                httpDownloadFile(latest.shimUrl, shimTmp, 0, proxy, "CorridorKeyNative.ofx", false);
                if (!latest.shimSha256.empty() && sha256FileHex(shimTmp) != latest.shimSha256)
                    throw std::runtime_error("SHA-256 verification failed for shim");
                installShimFile(shimTmp, root, false);
            }
            activateCoreVersion(root, latest.version, extractDir / L"CorridorKeyCore.dll", false);
            copySelfAsUpdater(root);
            if (!noEnv) updateUserOfxPluginPath(root / L"ofx", false, false);
            fs::remove_all(tmpDir, ec);
        } else {
            throw std::runtime_error("Place CorridorKeyNative.ofx & CorridorKeyCore.dll beside Setup, or pass --repo owner/repo");
        }

        if (!skipModels) {
            if (hasReadyModels(modelsDir) && !forceModels) {
                std::cout << "\nModels found in: " << modelsDir.string() << "\n";
            } else if (interactive) {
                std::cout << "\nModel weights were not found in " << modelsDir.string() << "\n"
                          << "  [1] Download and pack models to BF16 (~4.9 GB download -> ~2.4 GB on disk)\n"
                          << "  [2] Use an existing models folder\n"
                          << "  [3] Skip (set Models Folder or download later inside Resolve)\n"
                          << "Choice [3]: " << std::flush;
                std::string ans;
                std::getline(std::cin, ans);
                ans = toLowerAscii(ckn::versioning::trimAscii(ans));
                if (ans == "1") {
                    installAndOptimizeModels(modelsDir, proxy, forceModels, keepRaw, false);
                } else if (ans == "2") {
                    std::cout << "Path to folder with corridorkey_v2.safetensors & foundations.safetensors: " << std::flush;
                    std::string folder;
                    std::getline(std::cin, folder);
                    folder = ckn::versioning::trimAscii(folder);
                    if (folder.size() >= 2 && folder.front() == '"' && folder.back() == '"')
                        folder = folder.substr(1, folder.size() - 2);
                    const fs::path chosen = fs::path(utf8ToWide(folder));
                    if (!folder.empty() && fs::is_directory(chosen, ec)) {
                        ini.set("models_folder", folder);
                        ini.save(settingsFile);
                        std::cout << "Saved models folder: " << folder << "\n";
                        if (!hasReadyModels(chosen)) {
                            std::cout << "Note: expected model files were not found there yet.\n";
                        }
                    } else {
                        std::cout << "Folder not found, skipped.\n";
                    }
                } else {
                    std::cout << "Skipped models.\n";
                }
            } else {
                installAndOptimizeModels(modelsDir, proxy, forceModels, keepRaw, false);
            }
        }

        warnIfDuplicateExists(false);
        std::cout << "\nDone. Restart DaVinci Resolve to use CorridorKey Native.\n";
        if (interactive) {
            std::cout << "\nPress Enter to close...";
            std::string dummy;
            std::getline(std::cin, dummy);
        }
        return 0;
    } catch (const std::exception& err) {
        if (quiet) std::cout << "STATUS=ERROR\nMESSAGE=" << err.what() << "\n";
        else std::cerr << "\nERROR: " << err.what() << "\n";
        if ((interactive || pauseOnExit || ownsDedicatedConsole()) && !quiet) {
            std::cout << "\nPress Enter to close...";
            std::string dummy;
            std::getline(std::cin, dummy);
        }
        return 1;
    }
}

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <winhttp.h>
#include <bcrypt.h>
#include "Core/Version.h"
#include "Engine/Common/FastHash.h"
#include "Engine/Common/Parallel.h"
#include "Features/Keying/Keyer.h"
#include "Features/Keying/ShotCache.h"
#include <ofxCore.h>
#include <ofxGPURender.h>
#include <ofxImageEffect.h>
#include <ofxParam.h>
#include <ofxProperty.h>
#include <ofxMessage.h>
#include <ofxProgress.h>
#include <ofxTimeLine.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
OfxHost* host = nullptr;
const OfxPropertySuiteV1* prop = nullptr;
const OfxImageEffectSuiteV1* fx = nullptr;
const OfxParameterSuiteV1* param = nullptr;
const OfxMessageSuiteV2* message = nullptr;
const OfxProgressSuiteV2* progress = nullptr;
const OfxTimeLineSuiteV1* timeline = nullptr;
int moduleAnchor;
std::atomic<uint64_t> nodeIdCounter{1};

constexpr float kEmptyCarryMax = 0.05f;
constexpr int kDefaultIdleParkSeconds = 60;

void check(OfxStatus status, const char* operation) {
    if (status != kOfxStatOK) throw std::runtime_error(std::string(operation) + " (OFX " + std::to_string(status) + ")");
}
std::filesystem::path localAppDataInstallRoot() {
    wchar_t buf[32768]{};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, 32768);
    if (n > 0 && n < 32768) return std::filesystem::path(buf) / L"CorridorKeyNative";
    return {};
}

std::optional<std::filesystem::path> tryProjectRoot() {
    HMODULE module = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                      reinterpret_cast<const wchar_t*>(&moduleAnchor), &module);
    wchar_t file[32768]{};
    if (module && GetModuleFileNameW(module, file, 32768)) {
        auto dir = std::filesystem::path(file).parent_path();
        for (int level = 0; level < 8 && !dir.empty(); ++level, dir = dir.parent_path()) {
            std::error_code ec;
            if (std::filesystem::is_directory(dir / "models", ec)) return dir;
        }
    }
    if (const auto appRoot = localAppDataInstallRoot(); !appRoot.empty()) {
        std::error_code ec;
        if (std::filesystem::is_directory(appRoot / "models", ec)) return appRoot;
    }
    return std::nullopt;
}

std::filesystem::path projectRoot() {
    if (auto root = tryProjectRoot()) return *root;
    throw std::runtime_error("Models not found. Use Download Models under Updates or set Models Folder.");
}

void logPluginError(const char* action, const char* detail) noexcept {
    try {
        static std::mutex logMutex;
        std::lock_guard lock(logMutex);
        const auto appRoot = localAppDataInstallRoot();
        const auto logPath = appRoot.empty()
            ? (std::filesystem::temp_directory_path() / L"CorridorKeyNative" / L"last_error.log")
            : (appRoot / L"last_error.log");
        std::error_code ec;
        std::filesystem::create_directories(logPath.parent_path(), ec);
        auto openMode = std::ios::binary | std::ios::app;
        if (std::filesystem::is_regular_file(logPath, ec) && std::filesystem::file_size(logPath, ec) > 65536) {
            openMode = std::ios::binary | std::ios::trunc;
        }
        std::ofstream out(logPath, openMode);
        if (!out) return;
        SYSTEMTIME st{};
        GetLocalTime(&st);
        char ts[48];
        std::snprintf(ts, sizeof(ts), "%04u-%02u-%02u %02u:%02u:%02u",
                      st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
        out << ts << " [v" CKN_VERSION_STR "] " << (action ? action : "?") << ": "
            << (detail ? detail : "unknown error") << "\n";
        out.flush();
    } catch (...) {}
}

std::optional<std::filesystem::path> locateUpdaterExe() {
    std::error_code ec;
    if (const auto appRoot = localAppDataInstallRoot(); !appRoot.empty()) {
        const auto p = appRoot / L"CorridorKeyUpdater.exe";
        if (std::filesystem::is_regular_file(p, ec)) return p;
    }
    HMODULE module = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                      reinterpret_cast<const wchar_t*>(&moduleAnchor), &module);
    wchar_t file[32768]{};
    if (module && GetModuleFileNameW(module, file, 32768)) {
        auto dir = std::filesystem::path(file).parent_path();
        for (int level = 0; level < 6 && !dir.empty(); ++level, dir = dir.parent_path()) {
            for (const wchar_t* name : {L"CorridorKeyUpdater.exe", L"CorridorKeySetup.exe"}) {
                const auto p = dir / name;
                if (std::filesystem::is_regular_file(p, ec)) return p;
                const auto b = dir / L"bin" / name;
                if (std::filesystem::is_regular_file(b, ec)) return b;
            }
        }
    }
    return std::nullopt;
}

struct UpdaterProcessResult {
    DWORD exitCode = 1;
    std::string output;
};

UpdaterProcessResult runUpdaterHidden(const std::filesystem::path& exe, const std::wstring& args, DWORD timeoutMs = 30000) {
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE readPipe = nullptr, writePipe = nullptr;
    if (!CreatePipe(&readPipe, &writePipe, &sa, 0)) {
        throw std::runtime_error("Cannot create updater pipe");
    }
    SetHandleInformation(readPipe, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput = writePipe;
    si.hStdError = writePipe;
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + exe.wstring() + L"\" " + args;
    const BOOL ok = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                                   CREATE_NO_WINDOW, nullptr, exe.parent_path().c_str(), &si, &pi);
    CloseHandle(writePipe);
    if (!ok) {
        CloseHandle(readPipe);
        throw std::runtime_error("Cannot launch CorridorKeyUpdater.exe");
    }

    std::string captured;
    const ULONGLONG deadline = GetTickCount64() + timeoutMs;
    bool timedOut = false;
    while (true) {
        DWORD avail = 0;
        if (!PeekNamedPipe(readPipe, nullptr, 0, nullptr, &avail, nullptr)) break;
        if (avail > 0) {
            char buf[1024];
            DWORD bytesRead = 0;
            if (!ReadFile(readPipe, buf, std::min<DWORD>(avail, sizeof(buf)), &bytesRead, nullptr) || bytesRead == 0) break;
            captured.append(buf, bytesRead);
            continue;
        }
        const DWORD waitRes = WaitForSingleObject(pi.hProcess, 40);
        if (waitRes == WAIT_OBJECT_0) {
            // Drain any remaining bytes buffered in the pipe after process exit.
            while (PeekNamedPipe(readPipe, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                char buf[1024];
                DWORD bytesRead = 0;
                if (!ReadFile(readPipe, buf, std::min<DWORD>(avail, sizeof(buf)), &bytesRead, nullptr) || bytesRead == 0) break;
                captured.append(buf, bytesRead);
            }
            break;
        }
        if (GetTickCount64() >= deadline) {
            timedOut = true;
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            break;
        }
    }
    CloseHandle(readPipe);
    DWORD exitCode = 1;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (timedOut) throw std::runtime_error("Timed out contacting GitHub");
    return {exitCode, std::move(captured)};
}

int showNativeDialog(const std::string& bodyUtf8, UINT flags) {
    // Load user32.dll dynamically to keep static imports strictly KERNEL32.dll only.
    static HMODULE user32 = LoadLibraryExW(L"user32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!user32) return 0;
    using MsgBoxFn = int (WINAPI*)(HWND, LPCWSTR, LPCWSTR, UINT);
    using GetFgFn = HWND (WINAPI*)();
    const auto msgBox = reinterpret_cast<MsgBoxFn>(GetProcAddress(user32, "MessageBoxW"));
    const auto getFg = reinterpret_cast<GetFgFn>(GetProcAddress(user32, "GetForegroundWindow"));
    if (!msgBox) return 0;
    const int n = MultiByteToWideChar(CP_UTF8, 0, bodyUtf8.data(), int(bodyUtf8.size()), nullptr, 0);
    std::wstring wide(size_t(std::max(n, 0)), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, bodyUtf8.data(), int(bodyUtf8.size()), wide.data(), n);
    HWND owner = getFg ? getFg() : nullptr;
    return msgBox(owner, wide.c_str(), L"CorridorKey Native", flags | MB_SETFOREGROUND);
}

std::wstring wideAscii(std::string_view s) {
    return std::wstring(s.begin(), s.end());
}

std::wstring utf8ToWidePlugin(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::optional<std::string> extractJsonString(std::string_view json, std::string_view key) {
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

// Dynamic WinHTTP download + BCrypt SHA-256 so CorridorKeyCore.dll keeps static imports strictly KERNEL32.dll only.
std::string dynamicHttpsGet(const std::string& urlUtf8, size_t maxBytes, int maxAttempts = 3, int timeoutMs = 15000) {
    static HMODULE wh = LoadLibraryExW(L"winhttp.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!wh) throw std::runtime_error("winhttp.dll unavailable");
    auto load = [&](auto& fn, const char* nm) -> bool {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(wh, nm));
        return fn != nullptr;
    };
    decltype(&WinHttpCrackUrl) crackFn = nullptr;
    decltype(&WinHttpOpen) openFn = nullptr;
    decltype(&WinHttpConnect) connectFn = nullptr;
    decltype(&WinHttpOpenRequest) openReqFn = nullptr;
    decltype(&WinHttpSetOption) setOptFn = nullptr;
    decltype(&WinHttpSetTimeouts) setToFn = nullptr;
    decltype(&WinHttpSendRequest) sendFn = nullptr;
    decltype(&WinHttpReceiveResponse) recvFn = nullptr;
    decltype(&WinHttpQueryHeaders) queryHdrFn = nullptr;
    decltype(&WinHttpQueryDataAvailable) queryAvailFn = nullptr;
    decltype(&WinHttpReadData) readFn = nullptr;
    decltype(&WinHttpCloseHandle) closeFn = nullptr;
    if (!load(crackFn, "WinHttpCrackUrl") || !load(openFn, "WinHttpOpen") || !load(connectFn, "WinHttpConnect") ||
        !load(openReqFn, "WinHttpOpenRequest") || !load(setOptFn, "WinHttpSetOption") || !load(setToFn, "WinHttpSetTimeouts") ||
        !load(sendFn, "WinHttpSendRequest") || !load(recvFn, "WinHttpReceiveResponse") || !load(queryHdrFn, "WinHttpQueryHeaders") ||
        !load(queryAvailFn, "WinHttpQueryDataAvailable") || !load(readFn, "WinHttpReadData") || !load(closeFn, "WinHttpCloseHandle")) {
        throw std::runtime_error("winhttp.dll exports missing");
    }

    const std::wstring urlW = utf8ToWidePlugin(urlUtf8);
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof(uc);
    uc.dwHostNameLength = DWORD(-1);
    uc.dwUrlPathLength = DWORD(-1);
    uc.dwExtraInfoLength = DWORD(-1);
    if (!crackFn(urlW.c_str(), DWORD(urlW.size()), 0, &uc) || !uc.lpszHostName || !uc.dwHostNameLength)
        throw std::runtime_error("Invalid update URL");
    const std::wstring hostName(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path = (uc.lpszUrlPath && uc.dwUrlPathLength) ? std::wstring(uc.lpszUrlPath, uc.dwUrlPathLength) : L"/";
    if (uc.lpszExtraInfo && uc.dwExtraInfoLength) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    const bool https = (uc.nScheme == INTERNET_SCHEME_HTTPS);
    const INTERNET_PORT port = uc.nPort ? uc.nPort : (https ? INTERNET_DEFAULT_HTTPS_PORT : INTERNET_DEFAULT_HTTP_PORT);
    const std::wstring userAgent = L"CorridorKeyNative/" + wideAscii(CKN_VERSION_STR);

    struct HandleGuard {
        HINTERNET h = nullptr;
        decltype(&WinHttpCloseHandle) close = nullptr;
        ~HandleGuard() { if (h && close) close(h); }
    };

    const int attempts = std::max(1, maxAttempts);
    const int resolveTo = std::min(timeoutMs, 8000);
    const int connectTo = std::min(timeoutMs, 8000);
    const int sendTo = timeoutMs;
    const int recvTo = timeoutMs <= 5000 ? timeoutMs : std::max(timeoutMs, 20000);

    for (int attempt = 0; attempt < attempts; ++attempt) {
        try {
            HINTERNET hSess = openFn(userAgent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
            if (!hSess) hSess = openFn(userAgent.c_str(), WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                       WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
            HandleGuard sess{hSess, closeFn};
            if (!sess.h) throw std::runtime_error("WinHttpOpen failed");
            setToFn(sess.h, resolveTo, connectTo, sendTo, recvTo);
            DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
            if (!setOptFn(sess.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols))) {
                protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
                setOptFn(sess.h, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof(protocols));
            }
            HandleGuard conn{connectFn(sess.h, hostName.c_str(), port, 0), closeFn};
            if (!conn.h) throw std::runtime_error("WinHttpConnect failed");
            HandleGuard req{openReqFn(conn.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                      WINHTTP_DEFAULT_ACCEPT_TYPES, https ? WINHTTP_FLAG_SECURE : 0), closeFn};
            if (!req.h) throw std::runtime_error("WinHttpOpenRequest failed");
            DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
            setOptFn(req.h, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));
            if (!sendFn(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
                !recvFn(req.h, nullptr)) {
                throw std::runtime_error("HTTPS request failed (" + std::to_string(GetLastError()) + ")");
            }
            DWORD status = 0, stSz = sizeof(status);
            queryHdrFn(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                       WINHTTP_HEADER_NAME_BY_INDEX, &status, &stSz, WINHTTP_NO_HEADER_INDEX);
            if (status >= 500 || status == 429) throw std::runtime_error("HTTP " + std::to_string(status));
            if (status != 200) throw std::runtime_error("HTTP " + std::to_string(status) + " fetching updater");
            std::string body;
            std::vector<char> chunk(65536);
            while (true) {
                DWORD avail = 0;
                if (!queryAvailFn(req.h, &avail)) throw std::runtime_error("WinHttpQueryDataAvailable failed");
                if (avail == 0) break;
                DWORD rd = 0;
                if (!readFn(req.h, chunk.data(), std::min<DWORD>(avail, DWORD(chunk.size())), &rd))
                    throw std::runtime_error("WinHttpReadData failed");
                if (rd == 0) break;
                if (body.size() + rd > maxBytes) throw std::runtime_error("Downloaded file exceeds size limit");
                body.append(chunk.data(), rd);
            }
            return body;
        } catch (const std::exception&) {
            if (attempt + 1 >= attempts) throw;
            Sleep(350 * DWORD(attempt + 1));
        }
    }
    throw std::runtime_error("HTTPS download failed");
}

std::string dynamicSha256Hex(std::string_view bytes) {
    static HMODULE bc = LoadLibraryExW(L"bcrypt.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!bc) throw std::runtime_error("bcrypt.dll unavailable");
    auto load = [&](auto& fn, const char* nm) -> bool {
        fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(GetProcAddress(bc, nm));
        return fn != nullptr;
    };
    decltype(&BCryptOpenAlgorithmProvider) openAlg = nullptr;
    decltype(&BCryptCloseAlgorithmProvider) closeAlg = nullptr;
    decltype(&BCryptCreateHash) createHash = nullptr;
    decltype(&BCryptHashData) hashData = nullptr;
    decltype(&BCryptFinishHash) finishHash = nullptr;
    decltype(&BCryptDestroyHash) destroyHash = nullptr;
    if (!load(openAlg, "BCryptOpenAlgorithmProvider") || !load(closeAlg, "BCryptCloseAlgorithmProvider") ||
        !load(createHash, "BCryptCreateHash") || !load(hashData, "BCryptHashData") ||
        !load(finishHash, "BCryptFinishHash") || !load(destroyHash, "BCryptDestroyHash")) {
        throw std::runtime_error("bcrypt.dll exports missing");
    }
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    struct Guard {
        BCRYPT_ALG_HANDLE& a; BCRYPT_HASH_HANDLE& h;
        decltype(&BCryptCloseAlgorithmProvider) ca; decltype(&BCryptDestroyHash) dh;
        ~Guard() { if (h) dh(h); if (a) ca(a, 0); }
    } g{alg, hash, closeAlg, destroyHash};
    if (openAlg(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0) throw std::runtime_error("BCryptOpenAlgorithmProvider failed");
    if (createHash(alg, &hash, nullptr, 0, nullptr, 0, 0) < 0) throw std::runtime_error("BCryptCreateHash failed");
    if (!bytes.empty() && hashData(hash, reinterpret_cast<PUCHAR>(const_cast<char*>(bytes.data())), ULONG(bytes.size()), 0) < 0)
        throw std::runtime_error("BCryptHashData failed");
    std::array<uint8_t, 32> digest{};
    if (finishHash(hash, digest.data(), ULONG(digest.size()), 0) < 0) throw std::runtime_error("BCryptFinishHash failed");
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = kHex[digest[i] >> 4];
        out[i * 2 + 1] = kHex[digest[i] & 0x0f];
    }
    return out;
}

std::string configuredUpdateRepo();

// Downloads and SHA-256 verifies the latest CorridorKeyUpdater.exe into %LOCALAPPDATA%\CorridorKeyNative\.
std::optional<std::filesystem::path> bootstrapUpdaterExe(int maxAttempts = 3, int timeoutMs = 15000) {
    const auto appRoot = localAppDataInstallRoot();
    if (appRoot.empty()) return std::nullopt;
    const std::string repo = configuredUpdateRepo();
    if (repo.empty() || repo.find('/') == std::string::npos) return std::nullopt;
    const std::string manifest = dynamicHttpsGet("https://github.com/" + repo + "/releases/latest/download/latest.json",
                                                 size_t(2) << 20, maxAttempts, timeoutMs);
    const auto setupUrl = extractJsonString(manifest, "setup_url");
    if (!setupUrl || setupUrl->empty()) return std::nullopt;
    auto setupSha = extractJsonString(manifest, "setup_sha256").value_or("");
    for (char& c : setupSha) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    std::error_code ec;
    const auto target = appRoot / L"CorridorKeyUpdater.exe";
    if (!setupSha.empty() && std::filesystem::is_regular_file(target, ec)) {
        std::ifstream in(target, std::ios::binary);
        if (in) {
            std::string cur((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (cur.size() >= 65536 && dynamicSha256Hex(cur) == setupSha) return target;
        }
    }
    const std::string exeBytes = dynamicHttpsGet(*setupUrl, size_t(16) << 20, maxAttempts, timeoutMs);
    if (exeBytes.size() < 65536 || exeBytes[0] != 'M' || exeBytes[1] != 'Z') return std::nullopt;
    if (!setupSha.empty() && dynamicSha256Hex(exeBytes) != setupSha) {
        throw std::runtime_error("SHA-256 mismatch downloading CorridorKeyUpdater.exe");
    }
    std::filesystem::create_directories(appRoot, ec);
    const auto tmp = appRoot / L"CorridorKeyUpdater.exe.tmp";
    const auto old = appRoot / L"CorridorKeyUpdater.exe.old";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return std::nullopt;
        out.write(exeBytes.data(), std::streamsize(exeBytes.size()));
        out.flush();
        if (!out) return std::nullopt;
    }
    DeleteFileW(old.c_str());
    if (std::filesystem::is_regular_file(target, ec)) {
        MoveFileExW(target.c_str(), old.c_str(), MOVEFILE_REPLACE_EXISTING);
    }
    if (!MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(tmp.c_str());
        if (std::filesystem::is_regular_file(old, ec) && !std::filesystem::is_regular_file(target, ec)) {
            MoveFileExW(old.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING);
        }
        return std::nullopt;
    }
    DeleteFileW(old.c_str());
    return target;
}

UpdaterProcessResult runUpdaterCompat(std::filesystem::path& exe, const std::wstring& baseArgs,
                                      const std::wstring& curVerArg, DWORD timeoutMs) {
    auto res = runUpdaterHidden(exe, baseArgs + curVerArg, timeoutMs);
    if (res.exitCode != 0 && res.output.find("Unknown option") != std::string::npos) {
        // Older CorridorKeyUpdater.exe installed — try upgrading it automatically from GitHub first.
        try {
            if (auto upgraded = bootstrapUpdaterExe()) {
                exe = *upgraded;
                return runUpdaterHidden(exe, baseArgs + curVerArg, timeoutMs);
            }
        } catch (...) {}
        return runUpdaterHidden(exe, baseArgs, timeoutMs);
    }
    return res;
}

bool launchUpdaterConsole(const std::filesystem::path& exe, const std::wstring& args) {
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"\"" + exe.wstring() + L"\" " + args;
    const BOOL ok = CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, FALSE,
                                   CREATE_NEW_CONSOLE, nullptr, exe.parent_path().c_str(), &si, &pi);
    if (!ok) return false;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
}

std::string parseKeyValue(std::string_view text, std::string_view key) {
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t eol = text.find('\n', pos);
        auto line = (eol == std::string_view::npos) ? text.substr(pos) : text.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.size() > key.size() + 1 && line.starts_with(key) && line[key.size()] == '=') {
            return std::string(line.substr(key.size() + 1));
        }
        if (eol == std::string_view::npos) break;
        pos = eol + 1;
    }
    return {};
}

std::string trimPathUtf8(std::string s) {
    auto isSpace = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && isSpace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1, s.size() - 2);
        while (!s.empty() && isSpace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && isSpace(static_cast<unsigned char>(s.back()))) s.pop_back();
    }
    return s;
}

std::filesystem::path pathFromUtf8(const std::string& s) {
    return std::filesystem::path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::filesystem::path userPrefsFilePath() {
    wchar_t buf[32768]{};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, 32768);
    if (n > 0 && n < 32768) return std::filesystem::path(buf) / L"CorridorKeyNative" / L"settings.ini";
    return std::filesystem::temp_directory_path() / L"CorridorKeyNative" / L"settings.ini";
}

struct UserPrefs {
    std::string modelsFolder;
    std::string cacheFolder;
    std::vector<std::pair<std::string, std::string>> extras;
};

std::mutex& prefsMutex() {
    static std::mutex m;
    return m;
}

UserPrefs loadUserPrefs() {
    std::lock_guard lock(prefsMutex());
    UserPrefs prefs;
    std::error_code ec;
    const auto file = userPrefsFilePath();
    if (!std::filesystem::is_regular_file(file, ec)) return prefs;
    std::ifstream in(file, std::ios::binary);
    if (!in) return prefs;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const auto key = line.substr(0, eq);
        const auto val = trimPathUtf8(line.substr(eq + 1));
        if (key == "models_folder") prefs.modelsFolder = val;
        else if (key == "cache_folder") prefs.cacheFolder = val;
        else if (!key.empty() && !val.empty()) prefs.extras.emplace_back(key, val);
    }
    return prefs;
}

std::string configuredUpdateRepo() {
    const auto prefs = loadUserPrefs();
    for (const auto& [k, v] : prefs.extras) {
        if (k == "update_repo" && !v.empty()) return v;
    }
    return CKN_GITHUB_REPO;
}

bool autoUpdateCheckEnabled() {
    const auto prefs = loadUserPrefs();
    for (const auto& [k, v] : prefs.extras) {
        if (k == "auto_update_check") {
            return !(v == "0" || v == "false" || v == "False" || v == "FALSE" || v == "off" || v == "no");
        }
    }
    return true;
}

std::optional<std::array<int, 3>> parseSemverTuple(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == 'v' || s.front() == 'V')) s.remove_prefix(1);
    if (s.empty() || s.front() < '0' || s.front() > '9') return std::nullopt;
    std::array<int, 3> parts{0, 0, 0};
    size_t pos = 0;
    for (int idx = 0; idx < 3; ++idx) {
        if (pos >= s.size()) break;
        if (s[pos] < '0' || s[pos] > '9') {
            if (idx == 0) return std::nullopt;
            break;
        }
        int val = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            val = val * 10 + (s[pos] - '0');
            if (val > 1000000) return std::nullopt;
            ++pos;
        }
        parts[idx] = val;
        if (pos < s.size() && s[pos] == '.') ++pos;
        else break;
    }
    return parts;
}

bool isVersionNewer(std::string_view candidate, std::string_view current) {
    const auto a = parseSemverTuple(candidate);
    const auto b = parseSemverTuple(current);
    return a && b && *a > *b;
}

std::string readActiveInstalledVersion() {
    try {
        const auto appRoot = localAppDataInstallRoot();
        if (appRoot.empty()) return {};
        const auto file = appRoot / L"core" / L"active_version.txt";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file, ec)) return {};
        std::ifstream in(file, std::ios::binary);
        std::string line;
        if (!std::getline(in, line)) return {};
        return trimPathUtf8(line);
    } catch (...) {
        return {};
    }
}

enum class StartupUpdateKind { None, UpToDate, UpdateAvailable, RestartRequired };

struct StartupUpdateSnapshot {
    StartupUpdateKind kind = StartupUpdateKind::None;
    std::string version;
};

struct StartupUpdateState {
    std::mutex mutex;
    StartupUpdateKind kind = StartupUpdateKind::None;
    std::string version;
    std::atomic<bool> started{false};
};

StartupUpdateState& startupUpdateState() {
    static StartupUpdateState s;
    return s;
}

void recordUpdateState(StartupUpdateKind kind, std::string version) {
    auto& st = startupUpdateState();
    std::lock_guard lock(st.mutex);
    st.kind = kind;
    st.version = std::move(version);
}

StartupUpdateSnapshot currentUpdateSnapshot() {
    auto& st = startupUpdateState();
    std::lock_guard lock(st.mutex);
    return {st.kind, st.version};
}

DWORD WINAPI startupUpdateThreadProc(LPVOID ctx) {
    HMODULE selfMod = static_cast<HMODULE>(ctx);
    try {
        if (const auto active = readActiveInstalledVersion(); !active.empty() && isVersionNewer(active, CKN_VERSION_STR)) {
            recordUpdateState(StartupUpdateKind::RestartRequired, active);
        } else if (const auto repo = configuredUpdateRepo(); !repo.empty() && repo.find('/') != std::string::npos) {
            const std::string url = "https://github.com/" + repo + "/releases/latest/download/latest.json";
            const std::string manifest = dynamicHttpsGet(url, size_t(256) << 10, 1, 4500);
            if (const auto latest = extractJsonString(manifest, "version"); latest && !latest->empty()) {
                if (isVersionNewer(*latest, CKN_VERSION_STR)) {
                    recordUpdateState(StartupUpdateKind::UpdateAvailable, *latest);
                } else {
                    recordUpdateState(StartupUpdateKind::UpToDate, CKN_VERSION_STR);
                }
            }
        }
    } catch (...) {
        // Silent on offline hosts or transient network issues.
    }
    if (selfMod) FreeLibraryAndExitThread(selfMod, 0);
    return 0;
}

void maybeStartBackgroundUpdateCheck() {
    // Immediate local check (no network) in case a newer version is already staged on disk.
    if (const auto active = readActiveInstalledVersion(); !active.empty() && isVersionNewer(active, CKN_VERSION_STR)) {
        recordUpdateState(StartupUpdateKind::RestartRequired, active);
        startupUpdateState().started.store(true, std::memory_order_relaxed);
        return;
    }
    if (!autoUpdateCheckEnabled()) return;
    const auto repo = configuredUpdateRepo();
    if (repo.empty() || repo.find('/') == std::string::npos) return;
    if (startupUpdateState().started.exchange(true)) return;

    // Pin DLL refcount for the thread lifetime so unload can never unmap code while the thread runs.
    HMODULE selfMod = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                            reinterpret_cast<LPCWSTR>(&moduleAnchor), &selfMod)) {
        selfMod = nullptr;
    }
    HANDLE hThread = CreateThread(nullptr, 0, startupUpdateThreadProc, selfMod, 0, nullptr);
    if (hThread) {
        CloseHandle(hThread);
    } else if (selfMod) {
        FreeLibrary(selfMod);
    }
}

void saveUserPrefs(const UserPrefs& prefs) {
    std::lock_guard lock(prefsMutex());
    std::error_code ec;
    const auto file = userPrefsFilePath();
    std::filesystem::create_directories(file.parent_path(), ec);
    const auto tmp = file.parent_path() / (file.filename().wstring() + L".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        if (!prefs.modelsFolder.empty()) out << "models_folder=" << prefs.modelsFolder << "\n";
        if (!prefs.cacheFolder.empty()) out << "cache_folder=" << prefs.cacheFolder << "\n";
        for (const auto& [k, v] : prefs.extras) {
            if (!k.empty() && !v.empty()) out << k << "=" << v << "\n";
        }
        out.flush();
        if (!out) return;
    }
    MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

void updateSavedModelsFolder(const std::string& folder) {
    auto prefs = loadUserPrefs();
    if (prefs.modelsFolder == folder) return;
    prefs.modelsFolder = folder;
    saveUserPrefs(prefs);
}

void updateSavedCacheFolder(const std::string& folder) {
    auto prefs = loadUserPrefs();
    if (prefs.cacheFolder == folder) return;
    prefs.cacheFolder = folder;
    saveUserPrefs(prefs);
}
std::string mintNodeId() {
    LARGE_INTEGER pc{};
    QueryPerformanceCounter(&pc);
    const uint64_t seq = nodeIdCounter.fetch_add(1, std::memory_order_relaxed);
    const uint64_t v = (uint64_t(pc.QuadPart) * 0x9e3779b97f4a7c15ull)
        ^ (uint64_t(GetCurrentProcessId()) << 32) ^ (seq * 0xbf58476d1ce4e5b9ull);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "node-%016llx", static_cast<unsigned long long>(v));
    return buf;
}
bool isSafeNodeId(std::string_view id) {
    if (id.empty() || id.size() > 64) return false;
    for (char ch : id) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')
            || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_';
        if (!ok) return false;
    }
    return true;
}
int vramLimitChoiceToPercent(int choice) {
    switch (choice) {
        case 1: return 50;
        case 2: return 60;
        case 3: return 70;
        case 4: return 80;
        case 5: return 90;
        default: return 0; // Auto
    }
}
void setHost(OfxHost* value) { host = value; }
bool loadSuites() {
    if (!host) return false;
    prop = static_cast<const OfxPropertySuiteV1*>(host->fetchSuite(host->host, kOfxPropertySuite, 1));
    fx = static_cast<const OfxImageEffectSuiteV1*>(host->fetchSuite(host->host, kOfxImageEffectSuite, 1));
    param = static_cast<const OfxParameterSuiteV1*>(host->fetchSuite(host->host, kOfxParameterSuite, 1));
    message = static_cast<const OfxMessageSuiteV2*>(host->fetchSuite(host->host, kOfxMessageSuite, 2));
    progress = static_cast<const OfxProgressSuiteV2*>(host->fetchSuite(host->host, kOfxProgressSuite, 2));
    timeline = static_cast<const OfxTimeLineSuiteV1*>(host->fetchSuite(host->host, kOfxTimeLineSuite, 1));
    return prop && fx && param;
}

struct Instance {
    OfxImageEffectHandle effect = nullptr;
    OfxImageClipHandle source = nullptr, output = nullptr, hint = nullptr;
    OfxParamHandle outputMode = nullptr, inputLinear = nullptr, outputLinear = nullptr;
    OfxParamHandle internalResolution = nullptr, alphaWhitePoint = nullptr, preserveOriginal = nullptr;
    OfxParamHandle timeAwareness = nullptr, temporal = nullptr, hintMode = nullptr;
    OfxParamHandle useReferenceFrame = nullptr, referenceFrame = nullptr;
    OfxParamHandle strength = nullptr, internalStrength = nullptr;
    OfxParamHandle despill = nullptr, despillMethod = nullptr, screenColorMode = nullptr, screenColor = nullptr;
    OfxParamHandle sampleAutoBtn = nullptr;
    OfxParamHandle modelFolder = nullptr, cacheFolder = nullptr, persistCache = nullptr, nodeIdParam = nullptr;
    OfxParamHandle mode = nullptr, performance = nullptr, vramLimit = nullptr, status = nullptr, refresh = nullptr;
    OfxParamHandle processBtn = nullptr, cancelBtn = nullptr;
    OfxParamHandle customRange = nullptr, startFrame = nullptr, endFrame = nullptr;
    OfxParamHandle updatesGroup = nullptr, updateStatus = nullptr;

    StartupUpdateKind appliedUpdateKind = StartupUpdateKind::None;
    std::string appliedUpdateVersion;

    std::shared_ptr<ckn::Keyer> engine;
    std::filesystem::path lastModels;
    std::shared_ptr<ckn::ShotCache> shot;
    bool diskReloadAttempted = false;
    std::mutex mutex;
    std::mutex gpuLookMutex;
    std::shared_ptr<ckn::GpuContext> lookGpu;
    std::weak_ptr<ckn::GpuContext> lastGpuCtx;
    std::weak_ptr<ckn::ShotCache> lastGpuShot;
    int64_t lastGpuTime = INT64_MIN;
    ckn::SourceStamp lastGpuStamp{};
    int lastGpuW = 0, lastGpuH = 0;
    ckn::GpuTensor lastGpuPredHalf4;
    std::condition_variable processCv;
    std::atomic<bool> armedProcess{false};
    std::atomic<bool> processing{false};
    std::atomic<bool> cancelRequested{false};
    std::atomic<bool> initializing{true};

    ~Instance() = default;

    explicit Instance(OfxImageEffectHandle value) : effect(value) {
        check(fx->clipGetHandle(effect, "Source", &source, nullptr), "Source clip");
        check(fx->clipGetHandle(effect, "Output", &output, nullptr), "Output clip");
        if (fx->clipGetHandle(effect, "AlphaHint", &hint, nullptr) != kOfxStatOK) hint = nullptr;
        OfxParamSetHandle set = nullptr; check(fx->getParamSet(effect, &set), "Parameter set");
        for (const auto& item : {
             std::pair{"output", &outputMode}, {"inputLinear", &inputLinear}, {"outputLinear", &outputLinear},
             {"internalResolution", &internalResolution}, {"alphaWhitePoint", &alphaWhitePoint},
             {"preserveOriginal", &preserveOriginal}, {"timeAwareness", &timeAwareness}, {"temporal", &temporal},
             {"hintMode", &hintMode}, {"useReferenceFrame", &useReferenceFrame}, {"referenceFrame", &referenceFrame},
             {"hintStrength", &strength}, {"internalHintStrength", &internalStrength},
             {"despill", &despill}, {"despillMethod", &despillMethod},
             {"screenColorMode", &screenColorMode}, {"screenColor", &screenColor},
             {"sampleAutoColor", &sampleAutoBtn},
             {"modelFolder", &modelFolder}, {"cacheFolder", &cacheFolder},
             {"persistCache", &persistCache}, {"nodeId", &nodeIdParam},
             {"mode", &mode}, {"performance", &performance}, {"vramLimit", &vramLimit},
             {"process", &processBtn}, {"cancelProcess", &cancelBtn},
             {"status", &status}, {"refresh", &refresh},
             {"customRange", &customRange}, {"startFrame", &startFrame}, {"endFrame", &endFrame},
             {"updateStatus", &updateStatus}})
            check(param->paramGetHandle(set, item.first, item.second, nullptr), "Parameter handle");
        if (param->paramGetHandle(set, "updatesGroup", &updatesGroup, nullptr) != kOfxStatOK) updatesGroup = nullptr;

        const auto prefs = loadUserPrefs();
        std::error_code ec;
        if (!prefs.modelsFolder.empty() && text(modelFolder, 0.0).empty() &&
            std::filesystem::is_directory(pathFromUtf8(prefs.modelsFolder), ec)) {
            param->paramSetValue(modelFolder, prefs.modelsFolder.c_str());
        }
        if (!prefs.cacheFolder.empty() && text(cacheFolder, 0.0).empty()) {
            param->paramSetValue(cacheFolder, prefs.cacheFolder.c_str());
        }
        maybeStartBackgroundUpdateCheck();
        syncUpdateNotice(0.0);
        initializing.store(false);
    }
    void syncUpdateNotice(double time) {
        const auto snap = currentUpdateSnapshot();
        if (snap.kind != StartupUpdateKind::UpdateAvailable && snap.kind != StartupUpdateKind::RestartRequired) return;
        if (appliedUpdateKind == snap.kind && appliedUpdateVersion == snap.version) return;
        appliedUpdateKind = snap.kind;
        appliedUpdateVersion = snap.version;

        if (snap.kind == StartupUpdateKind::UpdateAvailable) {
            param->paramSetValue(updateStatus, ("Update available: v" + snap.version + " (installed v" CKN_VERSION_STR ")").c_str());
            const auto curStatus = text(status, time);
            if (curStatus.empty() || curStatus == "Ready") {
                param->paramSetValue(status, ("Update available: v" + snap.version + " — open Updates to install").c_str());
            }
        } else if (snap.kind == StartupUpdateKind::RestartRequired) {
            param->paramSetValue(updateStatus, ("v" + snap.version + " ready — restart Resolve").c_str());
            const auto curStatus = text(status, time);
            if (curStatus.empty() || curStatus == "Ready" || curStatus.starts_with("Update available:")) {
                param->paramSetValue(status, ("Update v" + snap.version + " ready — restart Resolve").c_str());
            }
        }
        if (updatesGroup) {
            OfxPropertySetHandle gp = nullptr;
            if (param->paramGetPropertySet(updatesGroup, &gp) == kOfxStatOK && gp) {
                prop->propSetInt(gp, kOfxParamPropGroupOpen, 0, 1);
            }
        }
    }
    int integer(OfxParamHandle handle, double time) const { int value = 0; check(param->paramGetValueAtTime(handle, time, &value), "Read parameter"); return value; }
    double real(OfxParamHandle handle, double time) const { double value = 0; check(param->paramGetValueAtTime(handle, time, &value), "Read parameter"); return value; }
    std::array<float, 3> rgb(OfxParamHandle handle, double time) const {
        double r = 0, g = 1, b = 0;
        check(param->paramGetValueAtTime(handle, time, &r, &g, &b), "Read RGB parameter");
        return {float(r), float(g), float(b)};
    }
    std::string text(OfxParamHandle handle, double time) const {
        char* value = nullptr;
        check(param->paramGetValueAtTime(handle, time, &value), "Read string parameter");
        return value ? std::string(value) : std::string{};
    }
    ckn::Settings settings(double time) const {
        ckn::Settings s;
        s.inputLinear = integer(inputLinear, time) != 0;
        s.outputLinear = integer(outputLinear, time) != 0;
        s.alphaWhitePoint = integer(alphaWhitePoint, time) != 0;
        s.preserveOriginal = integer(preserveOriginal, time) != 0;
        s.hintStrength = float(real(strength, time));
        s.internalHintStrength = float(real(internalStrength, time));
        s.despill = float(real(despill, time));
        s.despillMethod = static_cast<ckn::DespillMethod>(std::clamp(integer(despillMethod, time), 0, 2));
        s.screenColorMode = static_cast<ckn::ScreenColorMode>(std::clamp(integer(screenColorMode, time), 0, 3));
        s.screenColor = rgb(screenColor, time);
        s.output = static_cast<ckn::Output>(std::clamp(integer(outputMode, time), 0, 4));
        s.performance = static_cast<ckn::PerformanceMode>(std::clamp(integer(performance, time), 0, 2));
        s.internalResolution = static_cast<ckn::InternalResolution>(std::clamp(integer(internalResolution, time), 0, 3));
        s.gpuMemoryPercent = vramLimitChoiceToPercent(integer(vramLimit, time));
        return s;
    }
    std::optional<std::filesystem::path> tryWeightsFolder(double time) const {
        const auto val = trimPathUtf8(text(modelFolder, time));
        if (!val.empty()) return pathFromUtf8(val);
        const auto prefs = loadUserPrefs();
        std::error_code ec;
        if (!prefs.modelsFolder.empty()) {
            const auto saved = pathFromUtf8(prefs.modelsFolder);
            if (std::filesystem::is_directory(saved, ec)) return saved;
        }
        if (auto root = tryProjectRoot()) return *root / "models";
        return std::nullopt;
    }
    std::filesystem::path weightsFolder(double time) const {
        if (auto dir = tryWeightsFolder(time)) return *dir;
        throw std::runtime_error("Models not found. Use Download Models under Updates or set Models Folder.");
    }
    std::filesystem::path cacheRootFolder(double time) const {
        const auto val = trimPathUtf8(text(cacheFolder, time));
        if (!val.empty()) return pathFromUtf8(val);
        const auto prefs = loadUserPrefs();
        if (!prefs.cacheFolder.empty()) return pathFromUtf8(prefs.cacheFolder);
        return ckn::defaultCacheRoot();
    }
    std::string ensureNodeId(double time) const {
        auto id = text(nodeIdParam, time);
        if (isSafeNodeId(id)) return id;
        id = mintNodeId();
        param->paramSetValue(nodeIdParam, id.c_str());
        return id;
    }
    std::filesystem::path nodeCacheDir(double time, bool createIdIfMissing) const {
        if (integer(persistCache, time) == 0) return {};
        std::string id = createIdIfMissing ? ensureNodeId(time) : text(nodeIdParam, time);
        if (!isSafeNodeId(id)) return {};
        return cacheRootFolder(time) / id;
    }
    std::shared_ptr<ckn::Keyer> keyer(const std::filesystem::path& models) {
        std::lock_guard lock(mutex);
        if (!engine || lastModels != models) {
            engine = ckn::sharedKeyer(models);
            engine->setIdleParkSeconds(kDefaultIdleParkSeconds);
            lastModels = models;
        }
        return engine;
    }
    std::shared_ptr<ckn::ShotCache> cachedShot() {
        std::lock_guard lock(mutex);
        return shot;
    }
    void releaseGpuLookResources() {
        std::lock_guard lock(gpuLookMutex);
        lastGpuPredHalf4 = {};
        lastGpuCtx.reset();
        lastGpuShot.reset();
        lastGpuTime = INT64_MIN;
        lastGpuW = lastGpuH = 0;
        lookGpu.reset();
    }
    std::shared_ptr<ckn::GpuContext> ensureLookGpu() {
        std::shared_ptr<ckn::Keyer> eng;
        { std::lock_guard lock(mutex); eng = engine; }
        if (eng) {
            if (auto eg = eng->gpuContext()) return eg;
        }
        std::lock_guard lock(gpuLookMutex);
        if (!lookGpu) lookGpu = ckn::GpuContext::open(size_t(512) << 20);
        return lookGpu;
    }
    void replaceShot(std::shared_ptr<ckn::ShotCache> value) {
        {
            std::lock_guard lock(mutex);
            shot = std::move(value);
            diskReloadAttempted = shot != nullptr;
        }
        std::lock_guard glock(gpuLookMutex);
        lastGpuPredHalf4 = {};
        lastGpuShot.reset();
        lastGpuTime = INT64_MIN;
    }
    std::shared_ptr<ckn::ShotCache> loadOrGetShot(double time, const ckn::ShotSettings& key) {
        std::lock_guard lock(mutex);
        if (shot && shot->settings() == key) return shot;
        if (diskReloadAttempted) return shot;
        diskReloadAttempted = true;
        const auto dir = nodeCacheDir(time, false);
        if (dir.empty()) return shot;
        if (auto loaded = ckn::ShotCache::loadPersistent(dir, key)) {
            shot = std::move(loaded);
        }
        return shot;
    }
    void setActionButtons(bool busy) const {
        auto setEnabled = [](OfxParamHandle h, bool enabled) {
            if (!h) return;
            OfxPropertySetHandle p = nullptr;
            if (param->paramGetPropertySet(h, &p) == kOfxStatOK && p)
                prop->propSetInt(p, kOfxParamPropEnabled, 0, enabled ? 1 : 0);
        };
        setEnabled(processBtn, !busy);
        setEnabled(cancelBtn, busy);
    }
    void setStatus(const std::string& value, bool invalidate = false) const {
        param->paramSetValue(status, value.c_str());
        if (!invalidate) return;
        int generation = 0;
        param->paramGetValue(refresh, &generation);
        param->paramSetValue(refresh, generation == INT_MAX ? 0 : generation + 1);
    }
    bool isSourceConnected() const {
        OfxPropertySetHandle properties = nullptr;
        if (fx->clipGetPropertySet(source, &properties) != kOfxStatOK) return false;
        int connected = 0;
        prop->propGetInt(properties, kOfxImageClipPropConnected, 0, &connected);
        return connected != 0;
    }
    bool isThumbnailClip() const {
        OfxPropertySetHandle properties = nullptr;
        if (fx->clipGetPropertySet(source, &properties) != kOfxStatOK) return false;
        int thumb = 0;
        if (prop->propGetInt(properties, "kOfxImageClipPropThumbnail", 0, &thumb) == kOfxStatOK)
            return thumb != 0;
        return false;
    }
    bool hasHint() const {
        if (!hint) return false;
        OfxPropertySetHandle properties = nullptr;
        if (fx->clipGetPropertySet(hint, &properties) != kOfxStatOK) return false;
        int connected = 0; prop->propGetInt(properties, kOfxImageClipPropConnected, 0, &connected);
        return connected != 0;
    }
    std::optional<std::array<double, 2>> sourceRange() const {
        OfxPropertySetHandle properties = nullptr; double range[2]{};
        if (fx->clipGetPropertySet(source, &properties) == kOfxStatOK &&
            prop->propGetDoubleN(properties, kOfxImageEffectPropFrameRange, 2, range) == kOfxStatOK &&
            std::isfinite(range[0]) && std::isfinite(range[1]) && range[0] <= range[1]) return std::array{range[0], range[1]};
        return std::nullopt;
    }
    double frameTime(double time) const {
        if (const auto range = sourceRange()) return std::clamp(time, (*range)[0], (*range)[1]);
        return time;
    }
};
Instance* tryInstance(OfxImageEffectHandle effect) noexcept {
    if (!effect || !fx || !prop) return nullptr;
    OfxPropertySetHandle properties = nullptr; void* pointer = nullptr;
    if (fx->getPropertySet(effect, &properties) != kOfxStatOK || !properties) return nullptr;
    if (prop->propGetPointer(properties, kOfxPropInstanceData, 0, &pointer) != kOfxStatOK) return nullptr;
    return static_cast<Instance*>(pointer);
}
Instance& instance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle properties = nullptr; void* pointer = nullptr;
    check(fx->getPropertySet(effect, &properties), "Effect properties");
    check(prop->propGetPointer(properties, kOfxPropInstanceData, 0, &pointer), "Effect instance");
    if (!pointer) throw std::runtime_error("Effect instance is missing");
    return *static_cast<Instance*>(pointer);
}

struct Image {
    OfxPropertySetHandle handle = nullptr;
    int bounds[4]{}, rowBytes = 0, channels = 0;
    bool empty = false;
    bool isCuda = false;
    uint64_t devPtr = 0;
    size_t byteSize = 0;
    float* data = nullptr;
    Image(OfxImageClipHandle clip, double time, bool cuda = false, ckn::GpuContext* gpu = nullptr, bool allowEmpty = false) {
        const OfxStatus fetchStatus = fx->clipGetImage(clip, time, nullptr, &handle);
        if (fetchStatus != kOfxStatOK) {
            if (allowEmpty && fetchStatus == kOfxStatFailed) {
                empty = true;
                return;
            }
            check(fetchStatus, "Fetch frame");
        }
        try {
            char* depth = nullptr; char* components = nullptr; void* pointer = nullptr;
            check(prop->propGetString(handle, kOfxImageEffectPropPixelDepth, 0, &depth), "Frame depth");
            check(prop->propGetString(handle, kOfxImageEffectPropComponents, 0, &components), "Frame components");
            if (!depth || std::strcmp(depth, kOfxBitDepthFloat)) throw std::runtime_error("Host must supply float32 frames");
            if (!components) throw std::runtime_error("Host did not describe the image components");
            channels = !std::strcmp(components, kOfxImageComponentRGBA) ? 4 : !std::strcmp(components, kOfxImageComponentRGB) ? 3 :
                       !std::strcmp(components, kOfxImageComponentAlpha) ? 1 : 0;
            check(prop->propGetIntN(handle, kOfxImagePropBounds, 4, bounds), "Frame bounds");
            check(prop->propGetInt(handle, kOfxImagePropRowBytes, 0, &rowBytes), "Frame stride");
            check(prop->propGetPointer(handle, kOfxImagePropData, 0, &pointer), "Frame pixels");
            if (allowEmpty && (!pointer || width() <= 0 || height() <= 0)) {
                fx->clipReleaseImage(handle);
                handle = nullptr;
                empty = true;
                return;
            }
            if (!channels || !pointer || width() <= 0 || height() <= 0 || width() > 16384 || height() > 16384 ||
                std::abs(int64_t(rowBytes)) < int64_t(width()) * channels * 4) throw std::runtime_error("Invalid host image layout");
            if (cuda) {
                if (!gpu) throw std::runtime_error("CUDA image requires an active GPU context");
                const auto addr = reinterpret_cast<uintptr_t>(pointer);
                const auto loc = gpu->classifyPointer(addr);
                if (loc == ckn::GpuContext::PointerLocation::SameDevice) {
                    if (rowBytes <= 0) throw std::runtime_error("Invalid CUDA image stride");
                    isCuda = true;
                    devPtr = addr;
                    byteSize = size_t(rowBytes) * size_t(height());
                } else if (loc == ckn::GpuContext::PointerLocation::OtherDevice) {
                    throw std::runtime_error("Host CUDA buffer belongs to a different GPU");
                } else {
                    isCuda = false;
                    data = static_cast<float*>(pointer);
                }
            } else {
                isCuda = false;
                data = static_cast<float*>(pointer);
            }
        } catch (...) { fx->clipReleaseImage(handle); handle = nullptr; throw; }
    }
    ~Image() { if (handle) fx->clipReleaseImage(handle); }
    Image(const Image&) = delete;
    int width() const { return bounds[2] - bounds[0]; }
    int height() const { return bounds[3] - bounds[1]; }
    float* pixel(int x, int y) const {
        return reinterpret_cast<float*>(reinterpret_cast<char*>(data) + ptrdiff_t(y - bounds[1]) * rowBytes) + ptrdiff_t(x - bounds[0]) * channels;
    }
    ckn::Frame read(bool premultiplied, ckn::GpuContext* gpu = nullptr) const {
        if (channels < 3) throw std::runtime_error("Source must be RGB or RGBA");
        const int w = width(), h = height();
        ckn::Frame frame{w, h, std::vector<float>(size_t(w) * h * 4)};
        if (isCuda) {
            if (!gpu) throw std::runtime_error("CUDA image requires an active GPU context");
            auto unpacked = gpu->empty({size_t(h), size_t(w), 4}, ckn::ScalarType::Float32);
            ckn::gpuUnpackOfxSource(*gpu, devPtr, byteSize, rowBytes, w, h, channels, premultiplied, unpacked);
            gpu->downloadBytes(unpacked, std::as_writable_bytes(std::span<float>(frame.rgba)));
            return frame;
        }
        ckn::parallelFor(size_t(h), 32, [&](size_t yb, size_t ye) {
            for (size_t y = yb; y < ye; ++y) {
                const float* srcRow = pixel(bounds[0], bounds[3] - 1 - int(y));
                float* dstRow = frame.rgba.data() + y * size_t(w) * 4;
                if (channels == 4 && !premultiplied) {
                    for (int x = 0; x < w; ++x) {
                        const float* s = srcRow + size_t(x) * 4;
                        float* d = dstRow + size_t(x) * 4;
                        const float a = s[3];
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                        d[3] = std::isfinite(a) ? std::clamp(a, 0.f, 1.f) : 0.f;
                    }
                } else {
                    for (int x = 0; x < w; ++x) {
                        const float* s = srcRow + size_t(x) * channels;
                        float* d = dstRow + size_t(x) * 4;
                        const float alpha = channels == 4
                            ? (std::isfinite(s[3]) ? std::clamp(s[3], 0.f, 1.f) : 0.f)
                            : 1.f;
                        const float inv = premultiplied ? (alpha > 1e-8f ? 1.f / alpha : 0.f) : 1.f;
                        d[0] = s[0] * inv;
                        d[1] = s[1] * inv;
                        d[2] = s[2] * inv;
                        d[3] = alpha;
                    }
                }
            }
        });
        return frame;
    }
    std::vector<float> readHint(const int srcBounds[4], ckn::GpuContext* gpu = nullptr) const {
        const int dstW = srcBounds[2] - srcBounds[0];
        const int dstH = srcBounds[3] - srcBounds[1];
        if (dstW <= 0 || dstH <= 0) throw std::runtime_error("Invalid source bounds for Alpha Hint");
        std::vector<float> result(size_t(dstW) * dstH, 0.f);
        if (empty) return result;
        const int interX0 = std::max(srcBounds[0], bounds[0]);
        const int interY0 = std::max(srcBounds[1], bounds[1]);
        const int interX1 = std::min(srcBounds[2], bounds[2]);
        const int interY1 = std::min(srcBounds[3], bounds[3]);
        if (interX0 >= interX1 || interY0 >= interY1) return result;
        if (isCuda) {
            if (!gpu) throw std::runtime_error("CUDA hint image requires an active GPU context");
            auto unpacked = gpu->empty({size_t(dstH), size_t(dstW)}, ckn::ScalarType::Float32);
            ckn::gpuUnpackOfxHint(*gpu, devPtr, byteSize, rowBytes, bounds, channels, srcBounds, unpacked);
            gpu->downloadBytes(unpacked, std::as_writable_bytes(std::span<float>(result)));
            return result;
        }
        int channelIdx = 0;
        if (channels == 4) {
            const bool coversAll = bounds[0] <= srcBounds[0] && bounds[1] <= srcBounds[1]
                                && bounds[2] >= srcBounds[2] && bounds[3] >= srcBounds[3];
            if (!coversAll) {
                channelIdx = 3;
            } else {
                bool nonOpaque = false;
                bool nonWhiteRed = false;
                for (int y = interY0; y < interY1 && !(nonOpaque && nonWhiteRed); ++y) {
                    const float* row = pixel(interX0, y);
                    const int count = interX1 - interX0;
                    for (int i = 0; i < count; ++i) {
                        const float r = row[size_t(i) * 4 + 0];
                        const float a = row[size_t(i) * 4 + 3];
                        if (!(std::isfinite(a) && a >= 0.999f && a <= 1.001f)) nonOpaque = true;
                        if (std::isfinite(r) && r < 0.999f) nonWhiteRed = true;
                        if (nonOpaque && nonWhiteRed) break;
                    }
                }
                channelIdx = (!nonOpaque && nonWhiteRed) ? 0 : 3;
            }
        }
        const int outYBegin = srcBounds[3] - interY1;
        const int outYEnd = srcBounds[3] - interY0;
        const int outXOffset = interX0 - srcBounds[0];
        const int copyW = interX1 - interX0;
        ckn::parallelFor(size_t(outYEnd - outYBegin), 32, [&](size_t rb, size_t re) {
            for (size_t r = rb; r < re; ++r) {
                const int outY = outYBegin + int(r);
                const int ofxY = srcBounds[3] - 1 - outY;
                const float* srcRow = pixel(interX0, ofxY);
                float* dstRow = result.data() + size_t(outY) * dstW + outXOffset;
                if (channels == 1) {
                    std::memcpy(dstRow, srcRow, size_t(copyW) * sizeof(float));
                } else {
                    for (int x = 0; x < copyW; ++x) dstRow[x] = srcRow[size_t(x) * channels + channelIdx];
                }
            }
        });
        return result;
    }
};
bool premultiplied(OfxImageClipHandle clip) {
    OfxPropertySetHandle properties = nullptr; char* value = nullptr;
    return fx->clipGetPropertySet(clip, &properties) == kOfxStatOK &&
           prop->propGetString(properties, kOfxImageEffectPropPreMultiplication, 0, &value) == kOfxStatOK &&
           value && !std::strcmp(value, kOfxImagePreMultiplied);
}

OfxStatus describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle properties = nullptr; check(fx->getPropertySet(effect, &properties), "Descriptor properties");
    prop->propSetString(properties, kOfxPropLabel, 0, "CorridorKey Native");
    prop->propSetString(properties, kOfxPropPluginDescription, 0, "CorridorKey 2.0 green/blue screen keyer.");
    prop->propSetString(properties, kOfxImageEffectPluginPropGrouping, 0, "CorridorKey Native");
    prop->propSetString(properties, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    prop->propSetString(properties, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    prop->propSetString(properties, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    prop->propSetInt(properties, kOfxImageEffectPluginPropSingleInstance, 0, 0);
    prop->propSetInt(properties, kOfxImageEffectPropSupportsTiles, 0, 0);
    prop->propSetInt(properties, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
    prop->propSetInt(properties, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    prop->propSetInt(properties, kOfxImageEffectPluginPropFieldRenderTwiceAlways, 0, 0);
    prop->propSetInt(properties, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    prop->propSetInt(properties, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
    prop->propSetString(properties, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderInstanceSafe);
    prop->propSetString(properties, kOfxImageEffectPropClipPreferencesSlaveParam, 0, "output");
    prop->propSetString(properties, kOfxImageEffectPropCudaRenderSupported, 0, "true");
    prop->propSetString(properties, kOfxImageEffectPropCudaStreamSupported, 0, "false");
    return kOfxStatOK;
}
OfxStatus describeContext(OfxImageEffectHandle effect) {
    for (const char* name : {"Source", "Output", "AlphaHint"}) {
        OfxPropertySetHandle clip = nullptr; check(fx->clipDefine(effect, name, &clip), "Define clip");
        prop->propSetString(clip, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
        if (std::strcmp(name, "Output")) prop->propSetString(clip, kOfxImageEffectPropSupportedComponents, 1, kOfxImageComponentRGB);
        if (!std::strcmp(name, "AlphaHint")) {
            prop->propSetString(clip, kOfxImageEffectPropSupportedComponents, 2, kOfxImageComponentAlpha);
            prop->propSetInt(clip, kOfxImageClipPropOptional, 0, 1);
            prop->propSetInt(clip, kOfxImageClipPropIsMask, 0, 1);
            prop->propSetString(clip, kOfxPropLabel, 0, "Alpha Hint");
        }
        prop->propSetInt(clip, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    }
    OfxParamSetHandle set = nullptr; check(fx->getParamSet(effect, &set), "Descriptor parameters");
    auto define = [&](const char* type, const char* name, const char* label, const char* hint, const char* parent = nullptr) {
        OfxPropertySetHandle p = nullptr; check(param->paramDefine(set, type, name, &p), "Define parameter");
        prop->propSetString(p, kOfxPropLabel, 0, label);
        prop->propSetString(p, kOfxParamPropScriptName, 0, name);
        prop->propSetString(p, kOfxParamPropHint, 0, hint);
        if (parent) prop->propSetString(p, kOfxParamPropParent, 0, parent);
        return p;
    };

    // Main controls
    auto p = define(kOfxParamTypeChoice, "mode", "Mode", "Process caches the whole shot. Live keys frames as you scrub.");
    prop->propSetString(p, kOfxParamPropChoiceOption, 0, "Process");
    prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Live");
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    define(kOfxParamTypePushButton, "process", "Process Shot", "Process the clip or selected frame range.");
    p = define(kOfxParamTypePushButton, "cancelProcess", "Cancel", "Stop processing. Completed frames are kept.");
    prop->propSetInt(p, kOfxParamPropEnabled, 0, 0);
    p = define(kOfxParamTypeString, "status", "Status", "Processing status and cache info.");
    prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsLabel);
    prop->propSetString(p, kOfxParamPropDefault, 0, "Ready");
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeBoolean, "inputLinear", "Linear Input", "Enable for scene-linear footage. Leave off for sRGB/Rec.709.");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeChoice, "internalResolution", "Internal Resolution", "Processing resolution. Lower is faster.");
    for (int i = 0; const char* opt : {"Full", "Two Thirds", "Half", "Quarter"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, opt);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // Time Awareness group
    p = define(kOfxParamTypeGroup, "timeGroup", "Temporal", "Temporal consistency and hint propagation.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);

    p = define(kOfxParamTypeBoolean, "timeAwareness", "Temporal Stability", "Use neighboring frames for a steadier matte.", "timeGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeInteger, "temporal", "Temporal Radius", "Neighboring frames before and after each frame.", "timeGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 1); prop->propSetInt(p, kOfxParamPropMin, 0, 0); prop->propSetInt(p, kOfxParamPropMax, 0, 8);
    prop->propSetInt(p, kOfxParamPropDisplayMin, 0, 0); prop->propSetInt(p, kOfxParamPropDisplayMax, 0, 4);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeChoice, "hintMode", "Hint Frames", "All Frames reads Alpha Hint on every frame. Single Frame reads it at Reference Frame only.", "timeGroup");
    prop->propSetString(p, kOfxParamPropChoiceOption, 0, "All Frames");
    prop->propSetString(p, kOfxParamPropChoiceOption, 1, "Single Frame");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeBoolean, "useReferenceFrame", "Use Reference Frame", "Start temporal propagation from the Reference Frame below.", "timeGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeInteger, "referenceFrame", "Reference Frame", "Starting frame for bidirectional propagation.", "timeGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeDouble, "hintStrength", "Alpha Hint Strength", "How strongly the Alpha Hint mask guides the key.", "timeGroup");
    prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.75); prop->propSetDouble(p, kOfxParamPropMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropMax, 0, 1.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropDisplayMax, 0, 1.0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeDouble, "internalHintStrength", "Carry Strength", "Weight of the previous frame's matte during shot processing (0 disables carry).", "timeGroup");
    prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.95); prop->propSetDouble(p, kOfxParamPropMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropMax, 0, 1.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropDisplayMax, 0, 1.0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // Despill group
    p = define(kOfxParamTypeGroup, "despillGroup", "Despill", "Screen spill removal.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);

    p = define(kOfxParamTypeChoice, "screenColorMode", "Screen Color", "Auto detects screen color; Picked uses Picked Color below.", "despillGroup");
    for (int i = 0; const char* opt : {"Auto", "Green", "Blue", "Picked"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, opt);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeRGB, "screenColor", "Picked Color",
               "Custom screen color. Editing switches Screen Color to Picked.",
               "despillGroup");
    prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.0);
    prop->propSetDouble(p, kOfxParamPropDefault, 1, 1.0);
    prop->propSetDouble(p, kOfxParamPropDefault, 2, 0.0);
    prop->propSetDouble(p, kOfxParamPropMin, 0, -DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropMin, 1, -DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropMin, 2, -DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropMax, 0, DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropMax, 1, DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropMax, 2, DBL_MAX);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 0, 0.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 1, 0.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 2, 0.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMax, 0, 1.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMax, 1, 1.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMax, 2, 1.0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);

    define(kOfxParamTypePushButton, "sampleAutoColor", "Sample Auto Color",
           "Copy the auto-detected screen color into Picked Color.",
           "despillGroup");

    p = define(kOfxParamTypeChoice, "despillMethod", "Despill Method", "Average neutralizes evenly; Double Limit preserves bright tones; Neutral fills toward grey.", "despillGroup");
    for (int i = 0; const char* opt : {"Average", "Double Limit", "Neutral"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, opt);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeDouble, "despill", "Despill Amount", "Spill removal strength (0 = off, 1 = full).", "despillGroup");
    prop->propSetDouble(p, kOfxParamPropDefault, 0, 0.0); prop->propSetDouble(p, kOfxParamPropMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropMax, 0, 1.0);
    prop->propSetDouble(p, kOfxParamPropDisplayMin, 0, 0.0); prop->propSetDouble(p, kOfxParamPropDisplayMax, 0, 1.0);

    // Output group
    p = define(kOfxParamTypeGroup, "outputGroup", "Output", "Output mode and color space.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 1);

    p = define(kOfxParamTypeChoice, "output", "Output", "Premultiplied cutout, alpha matte, Straight FG, Original, or Source + Matte.", "outputGroup");
    for (int i = 0; const char* name : {"Premultiplied", "Matte", "Straight FG", "Original", "Source + Matte"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, name);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeBoolean, "outputLinear", "Linear Output", "Output scene-linear RGB instead of sRGB.", "outputGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeBoolean, "alphaWhitePoint", "Alpha White Point", "Remap near-white matte values (255/256) to 1.0.", "outputGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeBoolean, "preserveOriginal", "Preserve Original (Opaque)", "Keep original source pixels where alpha > 0.95.", "outputGroup");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // Performance & Memory group
    p = define(kOfxParamTypeGroup, "perfGroup", "Performance", "VRAM limit and memory settings.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 0);

    p = define(kOfxParamTypeChoice, "performance", "Memory Mode", "Auto adapts to free VRAM. Max Speed keeps models pinned in VRAM. Low Memory streams layers to save VRAM.", "perfGroup");
    for (int i = 0; const char* opt : {"Auto", "Max Speed", "Low Memory"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, opt);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeChoice, "vramLimit", "VRAM Limit", "Cap VRAM usage to leave memory for Resolve.", "perfGroup");
    for (int i = 0; const char* opt : {"Auto", "50%", "60%", "70%", "80%", "90%"}) prop->propSetString(p, kOfxParamPropChoiceOption, i++, opt);
    prop->propSetInt(p, kOfxParamPropDefault, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    define(kOfxParamTypePushButton, "parkVram", "Release VRAM", "Free GPU memory used by this plugin.", "perfGroup");

    // Frame Range group
    p = define(kOfxParamTypeGroup, "range", "Frame Range", "Limit Process Shot to a frame range.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 0);
    p = define(kOfxParamTypeBoolean, "customRange", "Custom Range", "Process only between First Frame and Last Frame.", "range");
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    for (const auto& [name, label] : {std::pair{"startFrame", "First Frame"}, {"endFrame", "Last Frame"}}) {
        p = define(kOfxParamTypeInteger, name, label, "Timeline frame number.", "range");
        prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    }

    // Files & Cache group
    p = define(kOfxParamTypeGroup, "files", "Files & Cache", "Disk cache and model folders.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 0);

    p = define(kOfxParamTypeBoolean, "persistCache", "Disk Cache (EXR)", "Save processed frames as OpenEXR so cache survives project reopen.", "files");
    prop->propSetInt(p, kOfxParamPropDefault, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    p = define(kOfxParamTypeString, "cacheFolder", "Cache Folder", "Leave empty to use Resolve's CacheClip folder.", "files");
    prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    prop->propSetString(p, kOfxParamPropDefault, 0, "");
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    define(kOfxParamTypePushButton, "clearCache", "Clear Node Cache", "Delete cached frames for this node.", "files");

    p = define(kOfxParamTypeString, "modelFolder", "Models Folder", "Leave empty to use the default models folder.", "files");
    prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsDirectoryPath);
    prop->propSetString(p, kOfxParamPropDefault, 0, "");
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);

    // Updates group
    p = define(kOfxParamTypeGroup, "updatesGroup", "Updates", "Plugin updates and model downloads.");
    prop->propSetInt(p, kOfxParamPropGroupOpen, 0, 0);

    p = define(kOfxParamTypeString, "updateStatus", "Version", "Current version and update status.", "updatesGroup");
    prop->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsLabel);
    prop->propSetString(p, kOfxParamPropDefault, 0, "v" CKN_VERSION_STR " (" CKN_COMMIT_SHA ")");
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);

    define(kOfxParamTypePushButton, "checkUpdate", "Check for Updates", "Check GitHub for a newer version.", "updatesGroup");
    define(kOfxParamTypePushButton, "installUpdate", "Update", "Download the latest version (applies after restarting Resolve).", "updatesGroup");
    define(kOfxParamTypePushButton, "downloadModels", "Download Models", "Download and pack model weights (~2.4 GB).", "updatesGroup");

    // Hidden internal parameters
    p = define(kOfxParamTypeInteger, "refresh", "Cache generation", "Refreshes the host when cached frames change.");
    prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 0);
    prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 1);
    prop->propSetString(p, kOfxParamPropCacheInvalidation, 0, kOfxParamInvalidateAll);

    p = define(kOfxParamTypeString, "nodeId", "Node Cache ID", "Persistent per-node identifier for isolated disk cache storage.");
    prop->propSetInt(p, kOfxParamPropSecret, 0, 1);
    prop->propSetInt(p, kOfxParamPropAnimates, 0, 0);
    prop->propSetInt(p, kOfxParamPropPersistant, 0, 1);
    prop->propSetInt(p, kOfxParamPropEvaluateOnChange, 0, 0);
    prop->propSetString(p, kOfxParamPropDefault, 0, "");

    OfxPropertySetHandle page = nullptr; check(param->paramDefine(set, kOfxParamTypePage, "Controls", &page), "Controls page");
    int i = 0;
    for (const char* name : {"mode", "process", "cancelProcess", "status", "inputLinear", "internalResolution",
                             "timeGroup", "despillGroup", "outputGroup", "perfGroup", "range", "files", "updatesGroup"})
        prop->propSetString(page, kOfxParamPropPageChild, i++, name);
    return kOfxStatOK;
}

using Bounds = std::array<int, 4>;

struct InputFrame {
    ckn::Frame image;
    std::vector<float> hint;
    Bounds bounds;
};

InputFrame readFrame(const Instance& inst, double time, bool premult, bool useHint,
                     bool cuda = false, ckn::GpuContext* gpu = nullptr) {
    Image image(inst.source, time, cuda, gpu, false);
    InputFrame result;
    result.image = image.read(premult, gpu);
    std::copy_n(image.bounds, 4, result.bounds.begin());
    if (useHint) {
        Image hint(inst.hint, time, cuda, gpu, true);
        result.hint = hint.readHint(image.bounds, gpu);
    }
    return result;
}

ckn::ShotSettings shotSettings(const Instance& inst, double time, const ckn::Settings& settings, bool allowMissingModels = false) {
    ckn::ShotSettings s;
    s.models = allowMissingModels ? inst.tryWeightsFolder(time).value_or(std::filesystem::path{}) : inst.weightsFolder(time);
    s.linear = settings.inputLinear;
    s.hintConnected = inst.hasHint();
    s.hintStrength = settings.hintStrength;
    s.timeAwareness = inst.integer(inst.timeAwareness, time) != 0;
    s.temporalRadius = s.timeAwareness ? std::clamp(inst.integer(inst.temporal, time), 0, 8) : 0;
    s.singleFrameHint = s.timeAwareness && inst.integer(inst.hintMode, time) == 1;
    s.useReferenceFrame = s.timeAwareness && inst.integer(inst.useReferenceFrame, time) != 0;
    if (s.useReferenceFrame) {
        s.referenceFrame = int64_t(inst.integer(inst.referenceFrame, time));
    } else if (s.singleFrameHint) {
        if (const auto r = inst.sourceRange()) {
            int64_t first = int64_t(std::ceil((*r)[0]));
            if (inst.integer(inst.customRange, time)) first = std::max(first, int64_t(inst.integer(inst.startFrame, time)));
            s.referenceFrame = first;
        }
    }
    s.internalHintStrength = s.timeAwareness ? settings.internalHintStrength : 0.f;
    s.internalResolution = settings.internalResolution;
    return s;
}

std::pair<int64_t, int64_t> frameRange(const Instance& inst, double time) {
    const auto range = inst.sourceRange();
    if (!range || (*range)[0] < INT32_MIN || (*range)[1] > INT32_MAX)
        throw std::runtime_error("Host did not provide the source frame range");
    int64_t first = int64_t(std::ceil((*range)[0])), last = int64_t(std::floor((*range)[1]));
    if (timeline) {
        double begin = 0, end = 0;
        if (timeline->getTimeBounds(inst.effect, &begin, &end) == kOfxStatOK &&
            std::isfinite(begin) && std::isfinite(end) && begin >= INT32_MIN && end <= INT32_MAX &&
            begin <= end && begin <= double(last) && end >= double(first)) {
            first = std::max(first, int64_t(std::ceil(begin)));
            last = std::min(last, int64_t(std::floor(end)));
        }
    }
    if (inst.integer(inst.customRange, time)) {
        first = std::max(first, int64_t(inst.integer(inst.startFrame, time)));
        last = std::min(last, int64_t(inst.integer(inst.endFrame, time)));
    }
    if (last < first) throw std::runtime_error("Selected range has no source frames");
    return {first, last};
}

struct ShotCancelled {};

struct Progress {
    const Instance& inst;
    OfxImageEffectHandle effect;
    std::chrono::steady_clock::time_point started;
    bool active;
    bool cancelled = false;
    std::chrono::steady_clock::time_point lastUpdate{};
    std::chrono::steady_clock::time_point lastStatus{};
    std::string lastStatusText;
    Progress(const Instance& owner, std::chrono::steady_clock::time_point startTime)
        : inst(owner), effect(owner.effect), started(startTime),
          active(progress && progress->progressStart(owner.effect, "CorridorKey Native — processing shot", "processShot") == kOfxStatOK) {}
    ~Progress() { if (active) progress->progressEnd(effect); }
    void report(size_t done, size_t total, bool force = false) {
        if (cancelled || inst.cancelRequested.load(std::memory_order_relaxed)) return;
        const auto now = std::chrono::steady_clock::now();
        if (!force && now - lastStatus < std::chrono::milliseconds(350)) return;
        lastStatus = now;
        const size_t denom = std::max<size_t>(1, total);
        const int pct = int(std::min<size_t>(100, (done * 100) / denom));
        const int sec = int(std::lround(std::chrono::duration<double>(now - started).count()));
        std::string text = "Processing " + std::to_string(done) + " / " + std::to_string(total)
            + " (" + std::to_string(pct) + "%) · " + std::to_string(sec) + " s";
        if (text != lastStatusText) {
            lastStatusText = std::move(text);
            inst.setStatus(lastStatusText, false);
        }
    }
    bool aborted(size_t done, size_t total) {
        if (inst.cancelRequested.load(std::memory_order_relaxed)) {
            cancelled = true;
            return true;
        }
        report(done, total, false);
        const auto now = std::chrono::steady_clock::now();
        if (now - lastUpdate < std::chrono::milliseconds(150)) return cancelled;
        lastUpdate = now;
        const double ratio = double(done) / double(std::max<size_t>(1, total));
        cancelled = cancelled || fx->abort(effect) || (active && progress->progressUpdate(effect, ratio) == kOfxStatReplyNo);
        return cancelled;
    }
};

struct LoadedFrame {
    int64_t time = 0;
    ckn::Frame image;
    std::vector<float> hint;
    ckn::SourceStamp stamp{};
};

void processShot(Instance& inst, double time, bool cudaEnabled) {
    if (inst.processing.exchange(true)) return;
    struct Guard {
        Instance& inst;
        ~Guard() {
            {
                std::lock_guard lock(inst.mutex);
                inst.processing.store(false);
                inst.cancelRequested.store(false);
            }
            inst.processCv.notify_all();
            inst.setActionButtons(false);
        }
    } guard{inst};
    inst.setActionButtons(true);
    std::shared_ptr<ckn::ShotCache> cache;
    size_t frameCount = 0;
    bool wasCancelled = false;
    try {
        const auto settings = inst.settings(time);
        const auto key = shotSettings(inst, time, settings);
        const auto keyer = inst.keyer(key.models);
        keyer->checkWeights();
        const auto [first, last] = frameRange(inst, time);
        const auto sourceLimits = *inst.sourceRange();
        const auto sourceFirst = int64_t(std::ceil(sourceLimits[0]));
        const auto sourceLast = int64_t(std::floor(sourceLimits[1]));
        frameCount = size_t(last - first + 1);
        const bool premult = premultiplied(inst.source);
        const auto nodeDir = inst.nodeCacheDir(time, true);

        // Reuse existing valid cache for incremental re-renders when settings match.
        cache = inst.loadOrGetShot(time, key);
        if (!cache || cache->settings() != key || cache->persistentDirectory() != nodeDir) {
            if (!nodeDir.empty()) ckn::clearPersistentNodeCache(nodeDir);
            cache = std::make_shared<ckn::ShotCache>(key, 0, nodeDir);
        }

        const auto started = std::chrono::steady_clock::now();
        std::optional<Bounds> shotBounds;
        bool autoScreenRecorded = cache->autoScreenColor().has_value();

        auto loadHostFrame = [&](int64_t frame, bool needHint, bool computeStamp) -> LoadedFrame {
            std::shared_ptr<ckn::GpuContext> ioGpu = cudaEnabled ? inst.ensureLookGpu() : nullptr;
            InputFrame src;
            if (cudaEnabled) {
                std::lock_guard glock(inst.gpuLookMutex);
                src = readFrame(inst, double(frame), premult, needHint, true, ioGpu.get());
            } else {
                src = readFrame(inst, double(frame), premult, needHint);
            }
            if (!shotBounds) {
                cache->checkFit(frameCount, src.image.width, src.image.height);
                shotBounds = src.bounds;
            } else if (*shotBounds != src.bounds) {
                throw std::runtime_error("Source bounds changed inside the shot");
            }
            ckn::SourceStamp st{};
            if (computeStamp) st = ckn::sourceStamp(src.image, src.hint);
            return {frame, std::move(src.image), std::move(src.hint), st};
        };

        auto recordAutoScreen = [&](const ckn::Prediction& pred, const ckn::Frame& srcFrame) {
            if (autoScreenRecorded) return;
            cache->setAutoScreenColor(ckn::detectScreenColor(pred, srcFrame, settings.inputLinear));
            autoScreenRecorded = true;
        };

        const bool usePropagation = key.timeAwareness && (key.singleFrameHint || key.internalHintStrength > 0.f) && frameCount > 1;
        {
            Progress ui(inst, started);
            size_t completed = 0;
            const int64_t anchor = key.useReferenceFrame ? std::clamp(key.referenceFrame, first, last) : first;
            const size_t totalWork = (usePropagation && anchor > first && anchor < last) ? (frameCount + 1) : frameCount;
            ui.report(0, totalWork, true);
            auto abort = [&] {
                const bool stop = ui.aborted(completed, totalWork);
                if (stop) wasCancelled = true;
                return stop;
            };

            if (!usePropagation) {
                // Sliding host window batch pass (independent or symmetric temporal window, skipping already-cached batches).
                const int64_t batchSize = std::max(1, key.temporalRadius);
                const int64_t context = (key.temporalRadius + 1) / 2;
                std::deque<LoadedFrame> window;
                for (int64_t start = first; start <= last; start += batchSize) {
                    if (abort()) throw ShotCancelled{};
                    const auto end = std::min(last, start + batchSize - 1);
                    const auto begin = std::max(sourceFirst, start - context);
                    const auto stop = std::min(sourceLast, end + context);
                    while (!window.empty() && window.front().time < begin) window.pop_front();
                    int64_t nextLoad = window.empty() ? begin : window.back().time + 1;
                    for (int64_t frame = nextLoad; frame <= stop; ++frame) {
                        if (abort()) throw ShotCancelled{};
                        window.push_back(loadHostFrame(frame, key.hintConnected, frame >= first && frame <= last));
                    }

                    bool allCached = true;
                    for (const auto& item : window) {
                        if (item.time >= start && item.time <= end && !cache->hasFrame(item.time, key, item.stamp)) {
                            allCached = false;
                            break;
                        }
                    }
                    if (allCached) {
                        completed += size_t(end - start + 1);
                        ui.report(completed, totalWork);
                        continue;
                    }

                    std::vector<ckn::Frame> frames;
                    std::vector<std::vector<float>> hints;
                    std::vector<ckn::SourceStamp> stamps;
                    frames.reserve(window.size());
                    if (key.hintConnected) hints.reserve(window.size());
                    stamps.reserve(size_t(end - start + 1));
                    for (auto& item : window) {
                        if (item.time >= start && item.time <= end) stamps.push_back(item.stamp);
                        frames.push_back(std::move(item.image));
                        if (key.hintConnected) hints.push_back(std::move(item.hint));
                    }
                    auto results = keyer->predictWindow(frames, size_t(start - begin), size_t(end - start + 1), hints, settings, abort);
                    if (!autoScreenRecorded && !results.empty()) recordAutoScreen(results.front(), frames[size_t(start - begin)]);
                    const int64_t nextBegin = std::max(sourceFirst, (start + batchSize) - context);
                    for (size_t i = 0; i < window.size(); ++i) {
                        if (window[i].time >= nextBegin) {
                            window[i].image = std::move(frames[i]);
                            if (key.hintConnected) window[i].hint = std::move(hints[i]);
                        }
                    }
                    for (size_t i = 0; i < results.size(); ++i) cache->addOrReplace(start + int64_t(i), stamps[i], std::move(results[i]));
                    completed += results.size();
                    ui.report(completed, totalWork);
                }
            } else {
                // Bidirectional temporal propagation pass from Reference Frame (anchor -> first backward, then anchor -> last forward).
                // Each segment threads carried model mattes into subsequent windows at internalHintStrength,
                // skipping empty mattes (< 0.05 max) so late-entering subjects are never suppressed.
                std::vector<float> anchorUserHint;
                if (key.hintConnected && key.singleFrameHint) {
                    if (abort()) throw ShotCancelled{};
                    auto fAnchor = loadHostFrame(anchor, true, false);
                    anchorUserHint = std::move(fAnchor.hint);
                }

                auto runSegment = [&](int64_t segStart, int64_t segEnd, int64_t dir) {
                    const int64_t rad = key.temporalRadius;
                    std::map<int64_t, LoadedFrame> loadedPool;
                    std::map<int64_t, std::vector<float>> carriedAlphas;

                    for (int64_t cur = segStart; dir > 0 ? cur <= segEnd : cur >= segEnd; cur += dir) {
                        if (abort()) throw ShotCancelled{};
                        std::vector<int64_t> winTimes;
                        for (int64_t off = -rad; off <= rad; ++off) {
                            const int64_t t = std::clamp(cur + off * dir, sourceFirst, sourceLast);
                            if (winTimes.empty() || winTimes.back() != t) winTimes.push_back(t);
                        }
                        const auto centerIt = std::find(winTimes.begin(), winTimes.end(), cur);
                        const size_t centerIdx = size_t(centerIt - winTimes.begin());

                        // Evict frames outside the current directional window from host RAM pool.
                        for (auto it = loadedPool.begin(); it != loadedPool.end();) {
                            if (std::find(winTimes.begin(), winTimes.end(), it->first) == winTimes.end()) it = loadedPool.erase(it);
                            else ++it;
                        }
                        for (int64_t t : winTimes) {
                            if (!loadedPool.contains(t)) {
                                if (abort()) throw ShotCancelled{};
                                const bool readUserHint = key.hintConnected && (!key.singleFrameHint || t == anchor);
                                loadedPool.emplace(t, loadHostFrame(t, readUserHint, t >= first && t <= last));
                            }
                        }

                        const auto& centerLoaded = loadedPool.at(cur);
                        // Reuse already-cached frame if valid (and extract its alpha for carry chain).
                        if (auto existing = cache->find(cur, key, centerLoaded.stamp)) {
                            if (key.internalHintStrength > 0.f) {
                                float maxA = 0.f;
                                auto alpha = ckn::extractAlphaHint(*existing, &maxA);
                                if (maxA >= kEmptyCarryMax) carriedAlphas[cur] = std::move(alpha);
                                else carriedAlphas.erase(cur);
                            }
                            ++completed;
                            ui.report(completed, totalWork);
                            continue;
                        }

                        std::vector<ckn::Frame> frames;
                        std::vector<std::vector<float>> hints(winTimes.size());
                        std::vector<float> strengths(winTimes.size(), 0.f);
                        frames.reserve(winTimes.size());
                        bool anyHint = false;

                        for (size_t wi = 0; wi < winTimes.size(); ++wi) {
                            const int64_t t = winTimes[wi];
                            const auto& lf = loadedPool.at(t);
                            frames.push_back(lf.image);
                            if (key.hintConnected && key.singleFrameHint && t == anchor && !anchorUserHint.empty()) {
                                hints[wi] = anchorUserHint;
                                strengths[wi] = key.hintStrength;
                                anyHint = true;
                            } else if (key.hintConnected && !key.singleFrameHint && !lf.hint.empty()) {
                                hints[wi] = lf.hint;
                                strengths[wi] = key.hintStrength;
                                anyHint = true;
                            } else if (key.internalHintStrength > 0.f) {
                                // Feed previous frame's carried matte (direct frame or immediately preceding solved step).
                                auto cit = carriedAlphas.find(t);
                                if (cit == carriedAlphas.end() && t == cur) cit = carriedAlphas.find(cur - dir);
                                if (cit != carriedAlphas.end()) {
                                    hints[wi] = cit->second;
                                    strengths[wi] = key.internalHintStrength;
                                    anyHint = true;
                                }
                            }
                        }

                        if (!anyHint) hints.clear();
                        auto results = keyer->predictWindow(frames, centerIdx, 1, hints, settings, abort,
                                                            anyHint ? std::span<const float>(strengths) : std::span<const float>{});
                        if (!autoScreenRecorded) recordAutoScreen(results.front(), centerLoaded.image);
                        if (key.internalHintStrength > 0.f) {
                            float maxA = 0.f;
                            auto alpha = ckn::extractAlphaHint(results.front(), &maxA);
                            if (maxA >= kEmptyCarryMax) carriedAlphas[cur] = std::move(alpha);
                            else carriedAlphas.erase(cur);
                            // Keep carry cache bounded to active window radius.
                            for (auto it = carriedAlphas.begin(); it != carriedAlphas.end();) {
                                if (std::abs(it->first - cur) > rad + 2) it = carriedAlphas.erase(it);
                                else ++it;
                            }
                        }
                        cache->addOrReplace(cur, centerLoaded.stamp, std::move(results.front()));
                        ++completed;
                        ui.report(completed, totalWork);
                    }
                };

                if (anchor > first) runSegment(anchor, first, -1);
                runSegment(anchor, last, +1);
            }
        }

        cache->saveManifest();
        inst.replaceShot(cache);
        if (message) message->clearPersistentMessage(inst.effect);
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        const auto st = keyer->statistics();
        std::string statusText = std::to_string(cache->frames()) + " frames · "
            + std::to_string(int(std::lround(seconds))) + " s · " + st.residencyMode;
        if (cache->diskBytes() > 0) statusText += " · " + ckn::formatByteSize(cache->diskBytes());
        inst.setStatus(statusText, false);
    } catch (const ShotCancelled&) {
        if (cache && cache->frames() > 0) {
            try { cache->saveManifest(); } catch (...) {}
            inst.replaceShot(cache);
            inst.setStatus("Cancelled · kept " + std::to_string(cache->frames()) + " / " + std::to_string(frameCount) + " frames", false);
        } else {
            inst.setStatus("Cancelled", false);
        }
    } catch (const std::exception& error) {
        if (wasCancelled || inst.cancelRequested.load(std::memory_order_relaxed)) {
            if (cache && cache->frames() > 0) {
                try { cache->saveManifest(); } catch (...) {}
                inst.replaceShot(cache);
                inst.setStatus("Cancelled · kept " + std::to_string(cache->frames()) + " / " + std::to_string(frameCount) + " frames", false);
            } else {
                inst.setStatus("Cancelled", false);
            }
        } else {
            inst.setStatus(error.what(), false);
        }
    }
}

bool outputIsPremultiplied(ckn::Output output, bool sourcePremult) {
    if (output == ckn::Output::Original) return sourcePremult;
    return output == ckn::Output::Cutout || output == ckn::Output::Matte;
}

OfxStatus render(OfxImageEffectHandle effect, OfxPropertySetHandle input) {
    auto& inst = instance(effect);
    double time = 0;
    check(prop->propGetDouble(input, kOfxPropTime, 0, &time), "Render time");
    if (!std::isfinite(time)) throw std::runtime_error("Invalid render time");
    int cudaFlag = 0;
    prop->propGetInt(input, kOfxImageEffectPropCudaEnabled, 0, &cudaFlag);
    const bool cudaEnabled = cudaFlag != 0;

    const bool thumbnail = inst.isThumbnailClip();
    if (!thumbnail) inst.syncUpdateNotice(time);
    if (!thumbnail && inst.armedProcess.exchange(false)) {
        processShot(inst, time, cudaEnabled);
    } else if (!thumbnail && inst.processing.load()) {
        // Avoid caching stale passthrough frames on concurrent prefetch threads while Process Shot runs.
        std::unique_lock lock(inst.mutex);
        while (inst.processing.load() && !fx->abort(effect)) {
            inst.processCv.wait_for(lock, std::chrono::milliseconds(50));
        }
        if (fx->abort(effect)) return kOfxStatOK;
    }
    const auto settings = inst.settings(time);
    const bool premult = premultiplied(inst.source);
    const bool original = settings.output == ckn::Output::Original;
    const bool live = !thumbnail && !original && inst.integer(inst.mode, time) == 1 && !inst.processing.load();
    const auto key = shotSettings(inst, time, settings, !live);
    if (!thumbnail && !live && key.models.empty()) {
        const auto curStatus = inst.text(inst.status, time);
        if (curStatus.empty() || curStatus == "Ready") {
            inst.setStatus("Models not found — open Updates → Download Models", false);
        }
    }
    const auto cache = (!original && !live && !key.models.empty()) ? inst.loadOrGetShot(time, key) : nullptr;
    const bool isAnchorTime = std::trunc(time) == time && int64_t(time) == key.referenceFrame;
    const bool usesHint = live ? key.hintConnected
                               : (cache && key.hintConnected && (!key.singleFrameHint || isAnchorTime));

    // Fast GPU Zero-Copy path for DaVinci Resolve CUDA Render (cached playback, live Look/Despill tweaks, passthrough).
    if (cudaEnabled && !live) {
        auto gpu = inst.ensureLookGpu();
        Image srcImg(inst.source, time, true, gpu.get(), false);
        if (srcImg.isCuda) {
            if (fx->abort(effect)) return kOfxStatOK;
            Image outImg(inst.output, time, true, gpu.get(), false);
            if (outImg.channels != 4) throw std::runtime_error("Host must supply an RGBA output");
            if (outImg.isCuda) {
                int window[4]{}; check(prop->propGetIntN(input, kOfxImageEffectPropRenderWindow, 4, window), "Render window");

                const bool canLookup = cache && !original && time >= INT32_MIN && time <= INT32_MAX && std::trunc(time) == time;
                bool keyedGpu = false;
                if (canLookup) {
                    std::lock_guard glock(inst.gpuLookMutex);
                    const int w = srcImg.width(), h = srcImg.height();
                    auto unpacked = gpu->empty({size_t(h), size_t(w), 4}, ckn::ScalarType::Float32);
                    ckn::gpuUnpackOfxSource(*gpu, srcImg.devPtr, srcImg.byteSize, srcImg.rowBytes, w, h, srcImg.channels, premult, unpacked);
                    const uint64_t geom = (uint64_t(w) << 32) | uint32_t(h);
                    const uint64_t imgHash = ckn::gpuFastHash64(*gpu, unpacked.address, unpacked.bytes(), 14695981039346656037ull ^ geom);
                    unpacked = {};
                    uint64_t hintHash = 0;
                    if (usesHint) {
                        Image hintImg(inst.hint, time, true, gpu.get(), true);
                        if (hintImg.empty) {
                            auto hintBuf = gpu->zeros({size_t(h), size_t(w)}, ckn::ScalarType::Float32);
                            hintHash = ckn::gpuFastHash64(*gpu, hintBuf.address, hintBuf.bytes(), size_t(w) * size_t(h));
                        } else if (hintImg.isCuda) {
                            auto hintBuf = gpu->empty({size_t(h), size_t(w)}, ckn::ScalarType::Float32);
                            ckn::gpuUnpackOfxHint(*gpu, hintImg.devPtr, hintImg.byteSize, hintImg.rowBytes,
                                                  hintImg.bounds, hintImg.channels, srcImg.bounds, hintBuf);
                            hintHash = ckn::gpuFastHash64(*gpu, hintBuf.address, hintBuf.bytes(), size_t(w) * size_t(h));
                        } else {
                            auto hintCpu = hintImg.readHint(srcImg.bounds, nullptr);
                            hintHash = ckn::fastHash64(std::as_bytes(std::span<const float>(hintCpu)), size_t(w) * size_t(h));
                        }
                    }
                    const ckn::SourceStamp stamp{imgHash, hintHash};
                    const int64_t fTime = int64_t(time);
                    if (cache->hasFrame(fTime, key, stamp)) {
                        const bool gpuCacheHit = inst.lastGpuPredHalf4.storage
                            && inst.lastGpuCtx.lock() == gpu
                            && inst.lastGpuShot.lock() == cache
                            && inst.lastGpuTime == fTime
                            && inst.lastGpuStamp == stamp
                            && inst.lastGpuW == w && inst.lastGpuH == h;
                        std::optional<ckn::Prediction> loadedPred;
                        if (!gpuCacheHit) {
                            loadedPred = cache->find(fTime, key, stamp);
                            if (loadedPred && loadedPred->width == w && loadedPred->height == h) {
                                inst.lastGpuPredHalf4 = gpu->uploadBytes(
                                    std::as_bytes(std::span<const uint16_t>(loadedPred->rgba)),
                                    {size_t(h), size_t(w), 4}, ckn::ScalarType::Float16);
                                inst.lastGpuCtx = gpu;
                                inst.lastGpuShot = cache;
                                inst.lastGpuTime = fTime;
                                inst.lastGpuStamp = stamp;
                                inst.lastGpuW = w;
                                inst.lastGpuH = h;
                            }
                        }
                        if (inst.lastGpuPredHalf4.storage && inst.lastGpuTime == fTime && inst.lastGpuStamp == stamp) {
                            auto autoCol = cache->autoScreenColor();
                            if (!autoCol && settings.screenColorMode == ckn::ScreenColorMode::Auto && settings.despill > 0.f) {
                                if (!loadedPred) loadedPred = cache->find(fTime, key, stamp);
                                if (loadedPred) {
                                    auto srcCpu = srcImg.read(premult, gpu.get());
                                    autoCol = ckn::detectScreenColor(*loadedPred, srcCpu, settings.inputLinear);
                                    cache->setAutoScreenColor(*autoCol);
                                }
                            }
                            ckn::gpuApplyLookToOfx(*gpu, srcImg.devPtr, srcImg.byteSize, srcImg.rowBytes, srcImg.channels, premult,
                                                   srcImg.bounds, inst.lastGpuPredHalf4,
                                                   outImg.devPtr, outImg.byteSize, outImg.rowBytes, outImg.bounds, window,
                                                   settings, autoCol ? &*autoCol : nullptr);
                            gpu->synchronize();
                            keyedGpu = true;
                        }
                    }
                }
                if (!keyedGpu) {
                    std::lock_guard glock(inst.gpuLookMutex);
                    ckn::gpuPassthroughToOfx(*gpu, srcImg.devPtr, srcImg.byteSize, srcImg.rowBytes, srcImg.channels, premult,
                                             srcImg.bounds, outImg.devPtr, outImg.byteSize, outImg.rowBytes, outImg.bounds,
                                             window, outputIsPremultiplied(settings.output, premult));
                    gpu->synchronize();
                }
                if (message) message->clearPersistentMessage(effect);
                return kOfxStatOK;
            }
        }
    }

    std::shared_ptr<ckn::GpuContext> ioGpu = cudaEnabled ? inst.ensureLookGpu() : nullptr;
    auto readMaybeCuda = [&](double t, bool useH) {
        if (!cudaEnabled) return readFrame(inst, t, premult, useH);
        std::lock_guard glock(inst.gpuLookMutex);
        return readFrame(inst, t, premult, useH, true, ioGpu.get());
    };
    auto source = readMaybeCuda(time, usesHint);
    const auto sourceBounds = source.bounds;
    ckn::Frame result;
    bool keyed = false;
    if (live) {
        auto engine = inst.keyer(key.models);
        engine->checkWeights();
        std::vector<ckn::Frame> frames;
        std::vector<std::vector<float>> hints;
        for (int offset = -key.temporalRadius; offset <= key.temporalRadius; ++offset) {
            if (fx->abort(effect)) return kOfxStatOK;
            auto frame = offset ? readMaybeCuda(inst.frameTime(time + offset), key.hintConnected) : std::move(source);
            if (frame.bounds != sourceBounds) throw std::runtime_error("Source bounds change inside the temporal window");
            frames.push_back(std::move(frame.image));
            if (key.hintConnected) hints.push_back(std::move(frame.hint));
        }
        result = engine->process(frames, size_t(key.temporalRadius), hints, settings, [&] { return fx->abort(effect) != 0; });
        keyed = true;
    } else if (cache && time >= INT32_MIN && time <= INT32_MAX && std::trunc(time) == time) {
        if (const auto prediction = cache->find(int64_t(time), key, ckn::sourceStamp(source.image, source.hint))) {
            const auto autoCol = cache->autoScreenColor();
            result = ckn::applyLook(*prediction, source.image, settings, autoCol ? &*autoCol : nullptr);
            keyed = true;
        }
    }
    if (!keyed) {
        result = std::move(source.image);
        if (outputIsPremultiplied(settings.output, premult)) {
            for (size_t i = 0; i < result.rgba.size(); i += 4)
                for (size_t c = 0; c < 3; ++c) result.rgba[i + c] *= result.rgba[i + 3];
        }
    }
    if (fx->abort(effect)) return kOfxStatOK;
    if (cudaEnabled && !ioGpu) ioGpu = inst.ensureLookGpu();
    Image output(inst.output, time, cudaEnabled, ioGpu.get(), false);
    if (output.channels != 4) throw std::runtime_error("Host must supply an RGBA output");
    int window[4]{}; check(prop->propGetIntN(input, kOfxImageEffectPropRenderWindow, 4, window), "Render window");
    if (output.isCuda) {
        std::lock_guard glock(inst.gpuLookMutex);
        ckn::gpuWriteFrameToOfx(*ioGpu, result, sourceBounds.data(), output.devPtr, output.byteSize, output.rowBytes, output.bounds, window);
        ioGpu->synchronize();
        if (message) message->clearPersistentMessage(effect);
        return kOfxStatOK;
    }
    int left = std::max(output.bounds[0], window[0]), right = std::min(output.bounds[2], window[2]);
    int bottom = std::max(output.bounds[1], window[1]), top = std::min(output.bounds[3], window[3]);
    if (left < right && bottom < top && left >= sourceBounds[0] && right <= sourceBounds[2] &&
        bottom >= sourceBounds[1] && top <= sourceBounds[3]) {
        for (int y = bottom; y < top; ++y) {
            const size_t index = (size_t(sourceBounds[3] - 1 - y) * result.width + (left - sourceBounds[0])) * 4;
            std::memcpy(output.pixel(left, y), result.rgba.data() + index, size_t(right - left) * 4 * sizeof(float));
        }
        if (message) message->clearPersistentMessage(effect);
        return kOfxStatOK;
    }
    for (int y = bottom; y < top; ++y) for (int x = left; x < right; ++x) {
        float* pixel = output.pixel(x, y);
        if (x < sourceBounds[0] || x >= sourceBounds[2] || y < sourceBounds[1] || y >= sourceBounds[3]) std::fill_n(pixel, 4, 0.f);
        else {
            size_t index = (size_t(sourceBounds[3] - 1 - y) * result.width + (x - sourceBounds[0])) * 4;
            std::copy_n(result.rgba.data() + index, 4, pixel);
        }
    }
    if (message) message->clearPersistentMessage(effect);
    return kOfxStatOK;
}

OfxStatus dispatch(const char* action, OfxImageEffectHandle effect, OfxPropertySetHandle input, OfxPropertySetHandle output) {
    if (!std::strcmp(action, kOfxActionLoad)) return loadSuites() ? kOfxStatOK : kOfxStatErrMissingHostFeature;
    if (!prop || !fx || !param) return kOfxStatErrMissingHostFeature;
    if (!std::strcmp(action, kOfxActionDescribe)) return describe(effect);
    if (!std::strcmp(action, kOfxImageEffectActionDescribeInContext)) return describeContext(effect);
    if (!std::strcmp(action, kOfxActionCreateInstance)) {
        auto value = std::make_unique<Instance>(effect);
        value->setActionButtons(false);
        OfxPropertySetHandle properties = nullptr; check(fx->getPropertySet(effect, &properties), "Instance properties");
        check(prop->propSetPointer(properties, kOfxPropInstanceData, 0, value.get()), "Save instance");
        value.release(); return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxActionDestroyInstance)) {
        auto& value = instance(effect);
        value.armedProcess.store(false);
        value.cancelRequested.store(true);
        value.processCv.notify_all();
        value.releaseGpuLookResources();
        OfxPropertySetHandle properties = nullptr; check(fx->getPropertySet(effect, &properties), "Instance properties");
        prop->propSetPointer(properties, kOfxPropInstanceData, 0, nullptr); delete &value; return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxImageEffectActionRender)) return render(effect, input);
    if (!std::strcmp(action, kOfxImageEffectActionIsIdentity)) {
        auto& inst = instance(effect);
        if (inst.armedProcess.load() || inst.processing.load()) return kOfxStatReplyDefault;
        double time = 0; check(prop->propGetDouble(input, kOfxPropTime, 0, &time), "Identity time");
        if (inst.integer(inst.outputMode, time) != 3) return kOfxStatReplyDefault;
        prop->propSetString(output, kOfxPropName, 0, "Source"); prop->propSetDouble(output, kOfxPropTime, 0, time); return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxImageEffectActionGetFramesNeeded)) {
        auto& inst = instance(effect); double time = 0; check(prop->propGetDouble(input, kOfxPropTime, 0, &time), "Frame request time");
        const bool live = inst.integer(inst.mode, time) == 1 && inst.integer(inst.outputMode, time) != 3;
        const bool ta = inst.integer(inst.timeAwareness, time) != 0;
        int radius = (live && ta) ? std::clamp(inst.integer(inst.temporal, time), 0, 8) : 0;
        double range[2]{inst.frameTime(time - radius), inst.frameTime(time + radius)};
        prop->propSetDoubleN(output, "OfxImageClipPropFrameRange_Source", 2, range);
        if (inst.hasHint()) prop->propSetDoubleN(output, "OfxImageClipPropFrameRange_AlphaHint", 2, range);
        return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxImageEffectActionGetRegionOfDefinition)) {
        double time = 0; check(prop->propGetDouble(input, kOfxPropTime, 0, &time), "Region time");
        OfxRectD region{}; check(fx->clipGetRegionOfDefinition(instance(effect).source, time, &region), "Source region");
        double rectangle[4]{region.x1, region.y1, region.x2, region.y2};
        prop->propSetDoubleN(output, kOfxImageEffectPropRegionOfDefinition, 4, rectangle); return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxImageEffectActionGetRegionsOfInterest)) {
        double time = 0; check(prop->propGetDouble(input, kOfxPropTime, 0, &time), "ROI time");
        auto& inst = instance(effect); OfxRectD region{}; check(fx->clipGetRegionOfDefinition(inst.source, time, &region), "Source ROI");
        double rectangle[4]{region.x1, region.y1, region.x2, region.y2};
        prop->propSetDoubleN(output, "OfxImageClipPropRoI_Source", 4, rectangle);
        if (inst.hasHint()) prop->propSetDoubleN(output, "OfxImageClipPropRoI_AlphaHint", 4, rectangle);
        return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxImageEffectActionGetClipPreferences)) {
        auto& inst = instance(effect); double time = 0;
        if (input) prop->propGetDouble(input, kOfxPropTime, 0, &time);
        const auto mode = static_cast<ckn::Output>(std::clamp(inst.integer(inst.outputMode, time), 0, 4));
        prop->propSetString(output, "OfxImageClipPropComponents_Output", 0, kOfxImageComponentRGBA);
        prop->propSetString(output, "OfxImageClipPropDepth_Output", 0, kOfxBitDepthFloat);
        prop->propSetString(output, kOfxImageEffectPropPreMultiplication, 0,
            outputIsPremultiplied(mode, premultiplied(inst.source)) ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied);
        return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxActionBeginInstanceChanged) || !std::strcmp(action, kOfxActionEndInstanceChanged)) {
        return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxActionInstanceChanged)) {
        char* name = nullptr;
        prop->propGetString(input, kOfxPropName, 0, &name);
        if (!name) return kOfxStatReplyDefault;
        char* reason = nullptr;
        prop->propGetString(input, kOfxPropChangeReason, 0, &reason);
        const bool userEdited = !reason || !std::strcmp(reason, kOfxChangeUserEdited);
        auto& inst = instance(effect);
        double time = 0;
        prop->propGetDouble(input, kOfxPropTime, 0, &time);
        inst.syncUpdateNotice(time);
        if (!std::strcmp(name, "process")) {
            if (inst.processing.load() || inst.armedProcess.load()) return kOfxStatOK;
            if (!inst.isSourceConnected()) {
                inst.setStatus("Connect a source clip first");
                return kOfxStatOK;
            }
            if (inst.integer(inst.mode, time) != 0) param->paramSetValue(inst.mode, 0);
            if (inst.integer(inst.persistCache, time) != 0) inst.ensureNodeId(time);
            inst.cancelRequested.store(false);
            inst.armedProcess.store(true);
            inst.setActionButtons(true);
            inst.setStatus("Starting shot...", true);
        } else if (!std::strcmp(name, "cancelProcess")) {
            if (inst.armedProcess.exchange(false)) {
                inst.cancelRequested.store(false);
                inst.setActionButtons(false);
                inst.setStatus("Cancelled");
            } else if (inst.processing.load()) {
                inst.cancelRequested.store(true);
                inst.setStatus("Cancelling...");
            }
        } else if (!std::strcmp(name, "screenColor")) {
            if (userEdited && inst.integer(inst.screenColorMode, time) != 3) {
                param->paramSetValue(inst.screenColorMode, 3);
            }
        } else if (!std::strcmp(name, "sampleAutoColor")) {
            std::optional<std::array<float, 3>> autoCol;
            if (auto cached = inst.cachedShot()) autoCol = cached->autoScreenColor();
            if (!autoCol && !inst.processing.load()) {
                const auto settings = inst.settings(time);
                const auto key = shotSettings(inst, time, settings, true);
                if (!key.models.empty()) {
                    if (auto loaded = inst.loadOrGetShot(time, key)) autoCol = loaded->autoScreenColor();
                }
            }
            if (!autoCol) {
                std::shared_ptr<ckn::Keyer> eng;
                { std::lock_guard lock(inst.mutex); eng = inst.engine; }
                if (eng) autoCol = eng->lastAutoScreenColor();
            }
            if (autoCol) {
                param->paramSetValue(inst.screenColor, double((*autoCol)[0]), double((*autoCol)[1]), double((*autoCol)[2]));
                if (inst.integer(inst.screenColorMode, time) != 3) param->paramSetValue(inst.screenColorMode, 3);
            } else {
                inst.setStatus("Process shot or preview a Live frame first to sample Auto screen color");
            }
        } else if (!std::strcmp(name, "modelFolder")) {
            if (userEdited && !inst.initializing.load()) {
                const auto val = trimPathUtf8(inst.text(inst.modelFolder, time));
                if (val.empty()) {
                    updateSavedModelsFolder("");
                    inst.setStatus("Models folder reset to plugin default");
                } else {
                    std::error_code ec;
                    const auto dir = pathFromUtf8(val);
                    if (std::filesystem::is_directory(dir, ec)) {
                        updateSavedModelsFolder(val);
                        const bool hasCk = std::filesystem::is_regular_file(dir / "corridorkey_v2.safetensors", ec);
                        const bool hasFn = std::filesystem::is_regular_file(dir / "foundations.safetensors", ec);
                        inst.setStatus((hasCk && hasFn)
                            ? "Models folder saved"
                            : "Models folder saved (waiting for .safetensors files)");
                    }
                }
            }
        } else if (!std::strcmp(name, "cacheFolder")) {
            if (userEdited && !inst.initializing.load()) {
                const auto val = trimPathUtf8(inst.text(inst.cacheFolder, time));
                if (val.empty()) {
                    updateSavedCacheFolder("");
                } else {
                    std::error_code ec;
                    const auto dir = pathFromUtf8(val);
                    if (std::filesystem::is_directory(dir, ec) ||
                        (!dir.parent_path().empty() && std::filesystem::is_directory(dir.parent_path(), ec))) {
                        updateSavedCacheFolder(val);
                    }
                }
            }
        } else if (!std::strcmp(name, "parkVram") && !inst.processing.load() && !inst.armedProcess.load()) {
            inst.releaseGpuLookResources();
            std::shared_ptr<ckn::Keyer> eng;
            { std::lock_guard lock(inst.mutex); eng = inst.engine; }
            if (eng) eng->park();
            inst.setStatus("VRAM released");
        } else if (!std::strcmp(name, "clearCache") && !inst.processing.load() && !inst.armedProcess.load()) {
            const auto nodeDir = inst.nodeCacheDir(time, false);
            inst.replaceShot(nullptr);
            if (!nodeDir.empty()) ckn::clearPersistentNodeCache(nodeDir);
            const auto usage = ckn::measureCacheFolder(inst.cacheRootFolder(time));
            std::string msg = "Node cache cleared";
            if (usage.shots > 0) msg += " · folder: " + std::to_string(usage.shots) + " shots, " + ckn::formatByteSize(usage.bytes);
            inst.setStatus(msg, true);
        } else if (!std::strcmp(name, "checkUpdate") || !std::strcmp(name, "installUpdate")) {
            const bool doInstall = !std::strcmp(name, "installUpdate");
            auto updater = locateUpdaterExe();
            if (!updater) {
                param->paramSetValue(inst.updateStatus, "Downloading updater...");
                try {
                    updater = bootstrapUpdaterExe();
                } catch (const std::exception& err) {
                    param->paramSetValue(inst.updateStatus, err.what());
                    showNativeDialog(std::string("Could not download CorridorKeyUpdater.exe:\n\n") + err.what(),
                                     MB_OK | MB_ICONWARNING);
                    return kOfxStatOK;
                }
            }
            if (!updater) {
                const char* msg = "Run CorridorKeySetup.exe to enable updates";
                param->paramSetValue(inst.updateStatus, msg);
                showNativeDialog(
                    "CorridorKeyUpdater.exe was not found and could not be downloaded.\n\nRun CorridorKeySetup.exe once to install the updater.",
                    MB_OK | MB_ICONWARNING);
                return kOfxStatOK;
            }
            const std::wstring curVerArg = L" --current-version " + wideAscii(CKN_VERSION_STR);
            auto runInstallNow = [&] {
                param->paramSetValue(inst.updateStatus, "Downloading update...");
                try {
                    const auto res = runUpdaterCompat(*updater, L"--update --quiet", curVerArg, 60000);
                    const auto st = parseKeyValue(res.output, "STATUS");
                    if (st == "UPDATED") {
                        const auto ver = parseKeyValue(res.output, "VERSION");
                        recordUpdateState(StartupUpdateKind::RestartRequired, ver);
                        inst.appliedUpdateKind = StartupUpdateKind::RestartRequired;
                        inst.appliedUpdateVersion = ver;
                        param->paramSetValue(inst.updateStatus, ("Updated to v" + ver + " — restart Resolve").c_str());
                        showNativeDialog(
                            "Updated CorridorKey Native to v" + ver + ".\n\nRestart DaVinci Resolve to load the new version.",
                            MB_OK | MB_ICONINFORMATION);
                    } else if (st == "RESTART_REQUIRED") {
                        const auto pending = parseKeyValue(res.output, "PENDING");
                        recordUpdateState(StartupUpdateKind::RestartRequired, pending);
                        inst.appliedUpdateKind = StartupUpdateKind::RestartRequired;
                        inst.appliedUpdateVersion = pending;
                        param->paramSetValue(inst.updateStatus, ("v" + pending + " ready — restart Resolve").c_str());
                        showNativeDialog(
                            "Version v" + pending + " is already downloaded.\n\nRestart DaVinci Resolve to apply it.",
                            MB_OK | MB_ICONINFORMATION);
                    } else if (st == "UP_TO_DATE") {
                        recordUpdateState(StartupUpdateKind::UpToDate, CKN_VERSION_STR);
                        inst.appliedUpdateKind = StartupUpdateKind::UpToDate;
                        inst.appliedUpdateVersion = CKN_VERSION_STR;
                        param->paramSetValue(inst.updateStatus, "v" CKN_VERSION_STR " (up to date)");
                        showNativeDialog("CorridorKey Native v" CKN_VERSION_STR " is already up to date.",
                                         MB_OK | MB_ICONINFORMATION);
                    } else {
                        const auto errMsg = parseKeyValue(res.output, "MESSAGE");
                        const std::string detail = errMsg.empty() ? ("Update failed (code " + std::to_string(res.exitCode) + ")") : errMsg;
                        param->paramSetValue(inst.updateStatus, detail.c_str());
                        showNativeDialog("Could not install update:\n\n" + detail, MB_OK | MB_ICONERROR);
                    }
                } catch (const std::exception& err) {
                    param->paramSetValue(inst.updateStatus, err.what());
                    showNativeDialog(std::string("Could not install update:\n\n") + err.what(), MB_OK | MB_ICONERROR);
                }
            };

            if (doInstall) {
                runInstallNow();
            } else {
                param->paramSetValue(inst.updateStatus, "Checking for updates...");
                try {
                    const auto res = runUpdaterCompat(*updater, L"--check --quiet", curVerArg, 20000);
                    const auto st = parseKeyValue(res.output, "STATUS");
                    if (st == "UP_TO_DATE") {
                        recordUpdateState(StartupUpdateKind::UpToDate, CKN_VERSION_STR);
                        inst.appliedUpdateKind = StartupUpdateKind::UpToDate;
                        inst.appliedUpdateVersion = CKN_VERSION_STR;
                        param->paramSetValue(inst.updateStatus, "v" CKN_VERSION_STR " (up to date)");
                        showNativeDialog("CorridorKey Native v" CKN_VERSION_STR " is up to date.",
                                         MB_OK | MB_ICONINFORMATION);
                    } else if (st == "RESTART_REQUIRED") {
                        const auto pending = parseKeyValue(res.output, "PENDING");
                        recordUpdateState(StartupUpdateKind::RestartRequired, pending);
                        inst.appliedUpdateKind = StartupUpdateKind::RestartRequired;
                        inst.appliedUpdateVersion = pending;
                        param->paramSetValue(inst.updateStatus, ("v" + pending + " ready — restart Resolve").c_str());
                        showNativeDialog(
                            "Version v" + pending + " is already installed (running v" CKN_VERSION_STR ").\n\nRestart DaVinci Resolve to load the new version.",
                            MB_OK | MB_ICONINFORMATION);
                    } else if (st == "UPDATE_AVAILABLE") {
                        const auto lat = parseKeyValue(res.output, "LATEST");
                        recordUpdateState(StartupUpdateKind::UpdateAvailable, lat);
                        inst.appliedUpdateKind = StartupUpdateKind::UpdateAvailable;
                        inst.appliedUpdateVersion = lat;
                        param->paramSetValue(inst.updateStatus, ("v" + lat + " available").c_str());
                        const int choice = showNativeDialog(
                            "Update available: v" + lat + " (installed: v" CKN_VERSION_STR ").\n\nDownload and install now?",
                            MB_YESNO | MB_ICONINFORMATION);
                        if (choice == IDYES) {
                            runInstallNow();
                        }
                    } else {
                        const auto errMsg = parseKeyValue(res.output, "MESSAGE");
                        const std::string detail = errMsg.empty() ? ("Check failed (code " + std::to_string(res.exitCode) + ")") : errMsg;
                        param->paramSetValue(inst.updateStatus, detail.c_str());
                        showNativeDialog("Could not check for updates:\n\n" + detail, MB_OK | MB_ICONWARNING);
                    }
                } catch (const std::exception& err) {
                    param->paramSetValue(inst.updateStatus, err.what());
                    showNativeDialog(std::string("Could not check for updates:\n\n") + err.what(), MB_OK | MB_ICONWARNING);
                }
            }
        } else if (!std::strcmp(name, "downloadModels")) {
            auto updater = locateUpdaterExe();
            param->paramSetValue(inst.updateStatus, updater ? "Checking updater..." : "Downloading updater...");
            try {
                if (auto fresh = bootstrapUpdaterExe(updater ? 1 : 3, updater ? 5000 : 15000)) {
                    updater = fresh;
                }
            } catch (...) {}
            if (!updater) {
                param->paramSetValue(inst.updateStatus, "Updater not found (run CorridorKeySetup.exe)");
                showNativeDialog(
                    "CorridorKeyUpdater.exe was not found.\n\nRun CorridorKeySetup.exe to download models.",
                    MB_OK | MB_ICONWARNING);
            } else if (launchUpdaterConsole(*updater, L"--install-models")) {
                param->paramSetValue(inst.updateStatus, "Downloading models in console window...");
            } else {
                param->paramSetValue(inst.updateStatus, "Could not launch updater");
                showNativeDialog("Could not launch CorridorKeyUpdater.exe.", MB_OK | MB_ICONERROR);
            }
        } else if (!std::strcmp(name, "Source") || !std::strcmp(name, "AlphaHint")) {
            inst.replaceShot(nullptr);
        }
        return kOfxStatOK;
    }
    if (!std::strcmp(action, kOfxActionUnload) ||
        !std::strcmp(action, kOfxImageEffectActionBeginSequenceRender) || !std::strcmp(action, kOfxImageEffectActionEndSequenceRender)) return kOfxStatOK;
    return kOfxStatReplyDefault;
}
OfxStatus entry(const char* action, const void* handle, OfxPropertySetHandle input, OfxPropertySetHandle output) noexcept {
    auto effect = reinterpret_cast<OfxImageEffectHandle>(const_cast<void*>(handle));
    try { return dispatch(action, effect, input, output); }
    catch (const std::bad_alloc&) {
        logPluginError(action, "Out of memory");
        if (auto* inst = tryInstance(effect)) {
            try { inst->setStatus("Error: Out of memory", false); } catch (...) {}
        }
        return kOfxStatErrMemory;
    } catch (const std::exception& error) {
        logPluginError(action, error.what());
        if (auto* inst = tryInstance(effect)) {
            try { inst->setStatus(std::string("Error: ") + error.what(), false); } catch (...) {}
        }
        if (message && effect) message->setPersistentMessage(effect, kOfxMessageError, "CorridorKeyNative", "%s", error.what());
        OutputDebugStringA((std::string("CorridorKey Native: ") + error.what() + "\n").c_str());
        return kOfxStatFailed;
    } catch (...) {
        logPluginError(action, "Unknown fatal error");
        return kOfxStatErrFatal;
    }
}
OfxPlugin plugin{kOfxImageEffectPluginApi, 1, "dev.corridorkey.native", CKN_VERSION_MAJOR, CKN_VERSION_MINOR, setHost, entry};
}
extern "C" __declspec(dllexport) int OfxGetNumberOfPlugins() { return 1; }
extern "C" __declspec(dllexport) OfxPlugin* OfxGetPlugin(int index) { return index == 0 ? &plugin : nullptr; }

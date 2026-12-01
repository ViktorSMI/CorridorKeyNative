#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <Windows.h>
#include <ofxCore.h>
#include "Core/ShimSupport.h"
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using GetNumberFn = int (*)();
using GetPluginFn = OfxPlugin* (*)(int);

struct LoadedCore {
    HMODULE module = nullptr;
    GetNumberFn getNumber = nullptr;
    GetPluginFn getPlugin = nullptr;
};

int shimAnchor = 0;
INIT_ONCE initOnce = INIT_ONCE_STATIC_INIT;
LoadedCore core{};

void debugLog(const std::string& msg) {
    OutputDebugStringA(("CorridorKeyNative shim: " + msg + "\n").c_str());
}

std::filesystem::path shimDirectory() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<const wchar_t*>(&shimAnchor), &self);
    wchar_t pathBuf[32768]{};
    if (!self || !GetModuleFileNameW(self, pathBuf, 32768)) return {};
    return std::filesystem::path(pathBuf).parent_path();
}

std::filesystem::path localAppDataRoot() {
    wchar_t buf[32768]{};
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, 32768);
    if (n > 0 && n < 32768) return std::filesystem::path(buf) / L"CorridorKeyNative";
    return {};
}

bool writeVersionFileAtomic(const std::filesystem::path& file, const std::string& ver) {
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(), ec);
    const auto tmp = file.parent_path() / (file.filename().wstring() + L".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out << ver << "\n";
        out.flush();
        if (!out) return false;
    }
    return MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

bool tryLoadDll(const std::filesystem::path& dllPath, LoadedCore& out) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(dllPath, ec)) return false;
    HMODULE mod = LoadLibraryExW(dllPath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!mod) {
        debugLog("LoadLibraryExW failed (" + std::to_string(GetLastError()) + ") for " + dllPath.string());
        return false;
    }
    auto getNum = reinterpret_cast<GetNumberFn>(GetProcAddress(mod, "OfxGetNumberOfPlugins"));
    auto getPlug = reinterpret_cast<GetPluginFn>(GetProcAddress(mod, "OfxGetPlugin"));
    if (!getNum || !getPlug || getNum() <= 0 || !getPlug(0)) {
        debugLog("Core DLL missing valid OFX exports: " + dllPath.string());
        FreeLibrary(mod);
        return false;
    }
    out.module = mod;
    out.getNumber = getNum;
    out.getPlugin = getPlug;
    return true;
}

void pruneOldVersions(const std::filesystem::path& coreDir, const std::string& activeVer, const std::string& prevVer) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(coreDir, ec)) {
        if (!entry.is_directory(ec)) continue;
        const auto name = entry.path().filename().string();
        if (name.size() < 2 || (name[0] != 'v' && name[0] != 'V')) continue;
        const auto ver = name.substr(1);
        if (ver == activeVer || (!prevVer.empty() && ver == prevVer)) continue;
        std::filesystem::remove_all(entry.path(), ec); // Silently ignored if locked by another Resolve process.
    }
}

BOOL CALLBACK loadCoreOnce(PINIT_ONCE, PVOID, PVOID*) {
    const auto selfDir = shimDirectory();

    // 1. Portable / dev mode: load sibling CorridorKeyCore.dll directly if present.
    if (!selfDir.empty() && tryLoadDll(selfDir / L"CorridorKeyCore.dll", core)) {
        debugLog("Loaded sibling CorridorKeyCore.dll");
        return TRUE;
    }

    // 2. Installed mode: locate core\ directory relative to bundle root, then %LOCALAPPDATA%\CorridorKeyNative\core.
    std::vector<std::filesystem::path> coreRoots;
    if (!selfDir.empty()) {
        auto dir = selfDir;
        for (int level = 0; level < 6 && !dir.empty(); ++level, dir = dir.parent_path()) {
            std::error_code ec;
            if (std::filesystem::is_directory(dir / L"core", ec)) {
                coreRoots.push_back(dir / L"core");
                break;
            }
        }
    }
    if (const auto appRoot = localAppDataRoot(); !appRoot.empty()) {
        const auto appCore = appRoot / L"core";
        std::error_code ec;
        if (std::filesystem::is_directory(appCore, ec)) {
            if (coreRoots.empty() || coreRoots.front() != appCore) coreRoots.push_back(appCore);
        }
    }

    for (const auto& coreDir : coreRoots) {
        const auto activeFile = coreDir / L"active_version.txt";
        const auto prevFile = coreDir / L"previous_version.txt";
        const auto prevVer = ckn::versioning::readVersionFile(prevFile).value_or("");
        const auto candidates = ckn::versioning::listCoreCandidates(coreDir);
        for (const auto& cand : candidates) {
            if (tryLoadDll(cand.dllPath, core)) {
                debugLog("Loaded versioned core v" + cand.version);
                if (!cand.fromActive) {
                    // Auto-rollback: active_version.txt pointed to a missing/broken core; restore working version.
                    writeVersionFileAtomic(activeFile, cand.version);
                    debugLog("Rolled back active_version.txt to v" + cand.version);
                }
                pruneOldVersions(coreDir, cand.version, prevVer);
                return TRUE;
            }
        }
    }

    debugLog("No usable CorridorKeyCore.dll found");
    return TRUE;
}

void ensureCoreLoaded() {
    InitOnceExecuteOnce(&initOnce, loadCoreOnce, nullptr, nullptr);
}

} // namespace

extern "C" __declspec(dllexport) int OfxGetNumberOfPlugins() {
    ensureCoreLoaded();
    return core.getNumber ? core.getNumber() : 0;
}

extern "C" __declspec(dllexport) OfxPlugin* OfxGetPlugin(int index) {
    ensureCoreLoaded();
    return core.getPlugin ? core.getPlugin(index) : nullptr;
}

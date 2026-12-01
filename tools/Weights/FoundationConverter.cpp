#include "WeightOptimizer.h"
#include <iostream>
#include <stdexcept>
#include <string_view>

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc == 4 && std::wstring_view(argv[1]) == L"--pack-bf16") {
            ckn::weights_tool::optimizeSafetensorsToBf16(argv[2], argv[3], false);
            return 0;
        }
        if (argc == 4 && std::wstring_view(argv[1]) == L"--foundations-bf16") {
            ckn::weights_tool::buildFoundations(argv[2], argv[3], true, false);
            return 0;
        }
        if (argc == 3) {
            ckn::weights_tool::buildFoundations(argv[1], argv[2], false, false);
            return 0;
        }
        throw std::runtime_error(
            "Usage:\n"
            "  FoundationConverter.exe SOURCE_DIR OUTPUT.safetensors\n"
            "  FoundationConverter.exe --foundations-bf16 SOURCE_DIR OUTPUT.safetensors\n"
            "  FoundationConverter.exe --pack-bf16 INPUT.safetensors OUTPUT.safetensors");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

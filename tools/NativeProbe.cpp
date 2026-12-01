#include "Features/Keying/Keyer.h"
#include "Images/ImageFile.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void benchmark(ckn::Keyer& keyer, const std::vector<std::filesystem::path>& input, size_t radius,
               const ckn::Settings& baseSettings, size_t repeat, const std::filesystem::path& outputPath) {
    if (input.size() <= 2 * radius) throw std::runtime_error("Supply enough consecutive input frames for the temporal radius");
    std::vector<ckn::Frame> frames;
    for (const auto& path : input) frames.push_back(ckn::image_file::read(path));
    ckn::Settings settings = baseSettings;
    for (size_t pass = 0; pass < std::max<size_t>(1, repeat); ++pass) {
        for (size_t i = radius; i < frames.size() - radius; ++i) {
            const auto window = std::span(frames).subspan(i - radius, 2 * radius + 1);
            const auto result = keyer.predictWindow(window, radius, 1, {}, settings);
            const auto stats = keyer.statistics();
            uint64_t alpha = 14695981039346656037ull;
            for (size_t pixel = 3; pixel < result[0].rgba.size(); pixel += 4)
                alpha = (alpha ^ result[0].rgba[pixel]) * 1099511628211ull;
            std::cout << "Frame " << i;
            if (repeat > 1) std::cout << " (pass " << pass << ')';
            std::cout << ": " << stats.inferenceSeconds << " s, "
                      << stats.inferenceWidth << 'x' << stats.inferenceHeight << ", window " << stats.windowFrames
                      << ", reused " << stats.reusedFrames << ", mode " << stats.residencyMode
                      << ", graph " << (stats.graphUsed ? "on" : "off")
                      << ", live peak " << (stats.gpuPeakLiveBytes >> 20)
                      << " MiB, reserved peak " << (stats.gpuPeakBytes >> 20) << " MiB, budget "
                      << (stats.gpuBudgetBytes >> 20) << " MiB, alpha " << std::hex << alpha << std::dec << '\n';
            if (!outputPath.empty() && pass == 0 && i == radius) {
                ckn::image_file::write(outputPath, ckn::applyLook(result[0], frames[i], settings), true);
            }
        }
    }
}
}

int wmain(int argc, wchar_t** argv) {
    try {
        std::filesystem::path models, output, hint;
        std::vector<std::filesystem::path> input;
        bool checkModes = false, measure = false, testPark = false;
        size_t radius = 0, gpuLimit = 0, repeat = 1;
        ckn::Settings settings;
        for (int i = 1; i < argc; ++i) {
            std::wstring option = argv[i];
            auto argument = [&]() -> std::filesystem::path { if (++i >= argc) throw std::runtime_error("Missing command argument"); return argv[i]; };
            if (option == L"--models") models = argument();
            else if (option == L"--input") input.push_back(argument());
            else if (option == L"--output") output = argument();
            else if (option == L"--hint") hint = argument();
            else if (option == L"--linear") { settings.inputLinear = true; settings.outputLinear = true; }
            else if (option == L"--white-point") settings.alphaWhitePoint = true;
            else if (option == L"--preserve-orig") settings.preserveOriginal = true;
            else if (option == L"--check-modes") checkModes = true;
            else if (option == L"--test-park") testPark = true;
            else if (option == L"--benchmark") measure = true;
            else if (option == L"--radius") {
                radius = std::stoul(argument().wstring());
                if (radius > 8) throw std::runtime_error("Temporal radius must be in 0..8");
            }
            else if (option == L"--repeat") {
                repeat = std::stoul(argument().wstring());
            }
            else if (option == L"--mode") {
                const auto val = argument().wstring();
                if (val == L"auto") settings.performance = ckn::PerformanceMode::Auto;
                else if (val == L"max-speed") settings.performance = ckn::PerformanceMode::MaxSpeed;
                else if (val == L"low-memory") settings.performance = ckn::PerformanceMode::LowMemory;
                else throw std::runtime_error("Unknown --mode (expected auto, max-speed, or low-memory)");
            }
            else if (option == L"--res") {
                const auto val = argument().wstring();
                if (val == L"full") settings.internalResolution = ckn::InternalResolution::Full;
                else if (val == L"two-thirds") settings.internalResolution = ckn::InternalResolution::TwoThirds;
                else if (val == L"half") settings.internalResolution = ckn::InternalResolution::Half;
                else if (val == L"quarter") settings.internalResolution = ckn::InternalResolution::Quarter;
                else throw std::runtime_error("Unknown --res (expected full, two-thirds, half, or quarter)");
            }
            else if (option == L"--vram-pct") {
                settings.gpuMemoryPercent = std::stoi(argument().wstring());
            }
            else if (option == L"--despill") {
                settings.despill = std::stof(argument().wstring());
            }
            else if (option == L"--despill-method") {
                const auto val = argument().wstring();
                if (val == L"average") settings.despillMethod = ckn::DespillMethod::Average;
                else if (val == L"double-limit") settings.despillMethod = ckn::DespillMethod::DoubleLimit;
                else if (val == L"neutral") settings.despillMethod = ckn::DespillMethod::Neutral;
                else throw std::runtime_error("Unknown --despill-method");
            }
            else if (option == L"--gpu-limit-mib") {
                gpuLimit = std::stoull(argument().wstring());
                if (gpuLimit > SIZE_MAX / (1u << 20)) throw std::runtime_error("GPU budget is too large");
                gpuLimit <<= 20;
            }
            else throw std::runtime_error("Unknown command option");
        }
        if (models.empty() || input.empty() || (!measure && (input.size() != 1 || output.empty())))
            throw std::runtime_error("Usage: NativeProbe.exe --models DIR --input IMAGE --output PNG [--hint IMAGE] [--linear] [--res full|two-thirds|half|quarter] [--white-point] [--preserve-orig] [--despill F] [--despill-method average|double-limit|neutral] [--vram-pct 50..90] [--check-modes] [--test-park] [--mode auto|max-speed|low-memory], or --benchmark ...");
        ckn::Keyer keyer(models, gpuLimit);
        if (measure) {
            benchmark(keyer, input, radius, settings, repeat, output);
            return 0;
        }
        auto source = ckn::image_file::read(input.front());
        std::vector<ckn::Frame> frames{source};
        std::vector<std::vector<float>> hints;
        if (!hint.empty()) {
            auto mask = ckn::image_file::read(hint);
            if (mask.width != source.width || mask.height != source.height) throw std::runtime_error("Hint dimensions differ");
            hints.emplace_back(size_t(mask.width) * mask.height);
            for (size_t i = 0; i < hints[0].size(); ++i) hints[0][i] = mask.rgba[i * 4];
        }
        auto start = std::chrono::steady_clock::now();
        auto cutout = keyer.process(frames, 0, hints, settings);
        auto stats = keyer.statistics();
        size_t bad = 0; float low = 1, high = 0; double mean = 0;
        for (size_t i = 0; i < cutout.rgba.size(); ++i) {
            if (!std::isfinite(cutout.rgba[i])) ++bad;
            if (i % 4 == 3) { low = std::min(low, cutout.rgba[i]); high = std::max(high, cutout.rgba[i]); mean += cutout.rgba[i]; }
        }
        if (bad) throw std::runtime_error("Neural output contains non-finite pixels");
        ckn::image_file::write(output, cutout, true);
        std::cout << "Backend: " << stats.backend << "\nMode: " << stats.residencyMode
                  << "\nInference size: " << stats.inferenceWidth << 'x' << stats.inferenceHeight
                  << "\nLoad seconds: " << stats.loadSeconds << "\nInference seconds: " << stats.inferenceSeconds
                  << "\nGPU allocation peak: " << stats.gpuPeakBytes << "\nAlpha: min=" << low << " max=" << high << " mean=" << mean / (source.width * source.height) << '\n';
        if (checkModes) {
            settings.output = ckn::Output::Matte;
            auto matte = keyer.process(frames, 0, hints, settings);
            auto cache = keyer.statistics();
            if (!cache.cacheHit) throw std::runtime_error("Changing output mode recomputed the neural graph");
            float difference = 0;
            for (size_t i = 0; i < matte.rgba.size(); i += 4) difference = std::max(difference, std::abs(matte.rgba[i] - cutout.rgba[i + 3]));
            if (difference != 0) throw std::runtime_error("Matte and cutout alpha differ");
            auto matteFile = output.parent_path() / (output.stem().wstring() + L"-matte.png");
            ckn::image_file::write(matteFile, matte, false);
            std::cout << "PASS: output mode cache; matte/cutout alpha max difference=" << difference << '\n';
        }
        if (testPark) {
            const size_t before = keyer.gpuAllocatedBytes();
            keyer.park();
            const size_t after = keyer.gpuAllocatedBytes();
            if (!keyer.isParked() || after != 0)
                throw std::runtime_error("Keyer::park did not release all GPU VRAM (remaining " + std::to_string(after) + " bytes)");
            settings.output = ckn::Output::Cutout;
            auto resumed = keyer.predictWindow(frames, 0, 1, hints, settings);
            const auto resumedFrame = ckn::applyLook(resumed[0], source, settings);
            float maxDiff = 0.f;
            for (size_t i = 3; i < cutout.rgba.size(); i += 4)
                maxDiff = std::max(maxDiff, std::abs(cutout.rgba[i] - resumedFrame.rgba[i]));
            if (maxDiff != 0.f) throw std::runtime_error("Resumed output after park() differed from pre-park output");
            std::cout << "PASS: session park released " << (before >> 20) << " MiB -> 0 MiB and resumed bit-exact\n";
        }
        std::cout << "Total seconds: " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << '\n';
        return 0;
    } catch (const std::exception& error) { std::cerr << "FAIL: " << error.what() << '\n'; return 1; }
}

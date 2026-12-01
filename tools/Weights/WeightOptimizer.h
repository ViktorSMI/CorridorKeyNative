#pragma once
#include <filesystem>
#include <functional>
#include <string>

namespace ckn::weights_tool {

using LogCallback = std::function<void(const std::string&)>;

// Converts cradio.safetensors + foundation_stats.safetensors + moge.pt + rvm.npz into foundations.safetensors.
// When packBf16 is true, writes BF16 weights with pre-baked LayerScale gammas directly in one pass (no huge temp file).
void buildFoundations(const std::filesystem::path& sourceDir,
                      const std::filesystem::path& outputPath,
                      bool packBf16 = true,
                      bool overwrite = false,
                      const LogCallback& log = {});

// Optimizes an existing safetensors file (e.g. corridorkey_v2.safetensors) to BF16 while keeping sensitive
// 1D/norm/position/depthwise tensors in F32 and pre-baking timm LayerScale gammas.
void optimizeSafetensorsToBf16(const std::filesystem::path& inputPath,
                               const std::filesystem::path& outputPath,
                               bool overwrite = false,
                               const LogCallback& log = {});

} // namespace ckn::weights_tool

#pragma once
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace ckn {

// Scene-linear Half-Float RGBA image for OpenEXR 2.0 scanline storage (RLE compressed).
// Channels on disk are standard alphabetical A, B, G, R (HALF) readable by Resolve, Nuke, Fusion, Blender.
struct HalfRgbaImage {
    int width = 0;
    int height = 0;
    // Interleaved [R, G, B, A] IEEE-754 binary16 values, top-to-bottom scanline order.
    std::vector<uint16_t> rgba;
};

// Writes an OpenEXR 2.0 RLE-compressed HALF RGBA scanline image atomically (write temp + MoveFileExW replace).
void writeExrHalfRgba(const std::filesystem::path& path, const HalfRgbaImage& image);

// Reads an OpenEXR 2.0 HALF RGBA scanline image (supports NO_COMPRESSION and RLE_COMPRESSION).
HalfRgbaImage readExrHalfRgba(const std::filesystem::path& path);

// Converts CorridorKey model-space FP16 RGBA [hdrR, hdrG, hdrB, alpha] <-> scene-linear FP16 RGBA for EXR.
HalfRgbaImage predictionToLinearExr(int width, int height, std::span<const uint16_t> modelRgba);
std::vector<uint16_t> linearExrToPrediction(const HalfRgbaImage& linearExr);

} // namespace ckn

// Minimal PNG writer for previews (8-bit sRGB, uncompressed deflate blocks).
// Data files use EXR; PNG is only for looking at results.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lumen {

// Writes an 8-bit RGB image. Returns false on I/O error.
bool write_png_rgb8(const std::string& path, int width, int height, const uint8_t* rgb);

// Linear RGB float -> 8-bit sRGB with exposure (in stops) and clamping.
std::vector<uint8_t> tonemap_srgb8(const float* rgb, size_t pixel_count, float exposure_stops = 0.f);

// Single channel (e.g. depth) -> grey RGB, normalized to [0, max].
std::vector<uint8_t> grey_to_rgb8(const float* values, size_t pixel_count);

// Camera-space normals in [-1, 1] -> RGB in [0, 255].
std::vector<uint8_t> normals_to_rgb8(const float* xyz, size_t pixel_count);

}  // namespace lumen

// Dependency-free OpenEXR I/O for the data pipeline (FR-6, PDD §5.3).
//
// Writes single-part scanline files with uncompressed HALF channels, which
// every EXR reader (OpenEXR, tinyexr, OIIO, tev, ...) accepts. Reads the same
// subset plus FLOAT and UINT channels. Compressed files are rejected with a
// clear message.
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "lumen/render/framebuffer.h"

namespace lumen {

struct ExrImage {
  int width = 0;
  int height = 0;
  // Channel name -> row-major float values (width * height).
  std::map<std::string, std::vector<float>> channels;
  // String attributes (custom metadata such as scene, spp, seed).
  std::map<std::string, std::string> attributes;

  bool has(const std::string& name) const { return channels.count(name) != 0; }
  // Interleaves the named channels, e.g. {"R", "G", "B"}.
  std::vector<float> interleave(const std::vector<std::string>& names) const;
};

struct ExrChannelView {
  std::string name;
  const float* data;  // pixel (x, y) at data[(y * width + x) * stride]
  int stride;
};

// Writes HALF channels (sorted by name as the format requires). Values are
// clamped to the finite half range so the file never contains Inf.
// Throws std::runtime_error on failure.
void write_exr(const std::string& path, int width, int height, std::vector<ExrChannelView> channels,
               const std::map<std::string, std::string>& attributes = {});

// Interleaved RGB -> channels R, G, B.
void write_exr_rgb(const std::string& path, int width, int height, const float* rgb,
                   const std::map<std::string, std::string>& attributes = {});

// Single channel with the given name (depth uses "Z").
void write_exr_channel(const std::string& path, int width, int height, const float* data, const std::string& name,
                       const std::map<std::string, std::string>& attributes = {});

// Throws std::runtime_error on failure or unsupported files.
ExrImage read_exr(const std::string& path);

// --- data contract layout -----------------------------------------------------
// <frame_dir>/beauty_s<seed>.exr, albedo.exr, normal.exr, depth.exr, ref.exr

std::string frame_beauty_path(const std::string& frame_dir, uint32_t seed_index);
std::string frame_file_path(const std::string& frame_dir, const std::string& name);  // "albedo", "normal", "depth", "ref"

// albedo.exr (R,G,B), normal.exr (R,G,B = camera-space x,y,z), depth.exr (Z).
void write_frame_aovs(const std::string& frame_dir, const Framebuffer& fb,
                      const std::map<std::string, std::string>& attributes = {});
void write_frame_beauty(const std::string& frame_dir, uint32_t seed_index, const Framebuffer& fb,
                        const std::map<std::string, std::string>& attributes = {});
void write_frame_reference(const std::string& frame_dir, const Framebuffer& fb,
                           const std::map<std::string, std::string>& attributes = {});

// Convenience for single renders: <dir>/beauty.exr, albedo.exr, normal.exr, depth.exr.
void write_render_outputs(const std::string& dir, const Framebuffer& fb,
                          const std::map<std::string, std::string>& attributes = {});

}  // namespace lumen

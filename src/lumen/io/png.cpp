#include "lumen/io/png.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace lumen {

namespace {

uint32_t crc32(const uint8_t* data, size_t n, uint32_t crc = 0) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    init = true;
  }
  crc = ~crc;
  for (size_t i = 0; i < n; ++i) crc = table[(crc ^ data[i]) & 0xff] ^ (crc >> 8);
  return ~crc;
}

void put_u32_be(std::vector<uint8_t>& v, uint32_t x) {
  v.push_back(uint8_t(x >> 24));
  v.push_back(uint8_t(x >> 16));
  v.push_back(uint8_t(x >> 8));
  v.push_back(uint8_t(x));
}

void write_chunk(FILE* f, const char* type, const std::vector<uint8_t>& data) {
  std::vector<uint8_t> buf;
  put_u32_be(buf, static_cast<uint32_t>(data.size()));
  buf.insert(buf.end(), type, type + 4);
  buf.insert(buf.end(), data.begin(), data.end());
  put_u32_be(buf, crc32(buf.data() + 4, buf.size() - 4));
  std::fwrite(buf.data(), 1, buf.size(), f);
}

float srgb_encode(float x) {
  x = std::min(std::max(x, 0.f), 1.f);
  return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
}

}  // namespace

bool write_png_rgb8(const std::string& path, int width, int height, const uint8_t* rgb) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  std::fwrite(sig, 1, 8, f);

  std::vector<uint8_t> ihdr;
  put_u32_be(ihdr, static_cast<uint32_t>(width));
  put_u32_be(ihdr, static_cast<uint32_t>(height));
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // 8-bit, RGB, deflate, no filter method, no interlace
  write_chunk(f, "IHDR", ihdr);

  // Raw scanlines with filter byte 0, wrapped in a zlib stream of stored blocks.
  const size_t row = static_cast<size_t>(width) * 3 + 1;
  std::vector<uint8_t> raw(row * height);
  for (int y = 0; y < height; ++y) {
    raw[y * row] = 0;
    std::copy(rgb + static_cast<size_t>(y) * width * 3, rgb + static_cast<size_t>(y + 1) * width * 3, raw.begin() + y * row + 1);
  }
  std::vector<uint8_t> z = {0x78, 0x01};
  uint32_t a = 1, b = 0;
  for (uint8_t c : raw) {
    a = (a + c) % 65521;
    b = (b + a) % 65521;
  }
  for (size_t pos = 0; pos < raw.size() || raw.empty();) {
    const size_t len = std::min<size_t>(65535, raw.size() - pos);
    const bool last = pos + len >= raw.size();
    z.push_back(last ? 1 : 0);
    z.push_back(uint8_t(len));
    z.push_back(uint8_t(len >> 8));
    z.push_back(uint8_t(~len));
    z.push_back(uint8_t(~len >> 8));
    z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + len);
    pos += len;
    if (last) break;
  }
  put_u32_be(z, (b << 16) | a);
  write_chunk(f, "IDAT", z);
  write_chunk(f, "IEND", {});
  const bool ok = std::ferror(f) == 0;
  std::fclose(f);
  return ok;
}

std::vector<uint8_t> tonemap_srgb8(const float* rgb, size_t n, float exposure_stops) {
  const float scale = std::pow(2.f, exposure_stops);
  std::vector<uint8_t> out(3 * n);
  for (size_t i = 0; i < 3 * n; ++i) out[i] = static_cast<uint8_t>(std::lround(255.f * srgb_encode(rgb[i] * scale)));
  return out;
}

std::vector<uint8_t> grey_to_rgb8(const float* values, size_t n) {
  // Normalize by the 98th percentile so a far-away horizon does not crush the range.
  std::vector<float> sorted(values, values + n);
  float hi = 0.f;
  if (n > 0) {
    const size_t k = static_cast<size_t>(0.98 * static_cast<double>(n - 1));
    std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end());
    hi = sorted[k];
  }
  std::vector<uint8_t> out(3 * n);
  for (size_t i = 0; i < n; ++i) {
    const uint8_t g = static_cast<uint8_t>(std::lround(255.f * (hi > 0.f ? std::min(values[i] / hi, 1.f) : 0.f)));
    out[3 * i] = out[3 * i + 1] = out[3 * i + 2] = g;
  }
  return out;
}

std::vector<uint8_t> normals_to_rgb8(const float* xyz, size_t n) {
  std::vector<uint8_t> out(3 * n);
  for (size_t i = 0; i < 3 * n; ++i)
    out[i] = static_cast<uint8_t>(std::lround(255.f * std::min(std::max(0.5f * xyz[i] + 0.5f, 0.f), 1.f)));
  return out;
}

}  // namespace lumen

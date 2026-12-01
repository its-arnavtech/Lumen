#include "lumen/io/exr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "lumen/io/half.h"

namespace lumen {

namespace {

constexpr uint32_t kMagic = 20000630u;
constexpr int kPixelUint = 0, kPixelHalf = 1, kPixelFloat = 2;

class Writer {
 public:
  void u8(uint8_t v) { buf.push_back(v); }
  void i32(int32_t v) { raw(&v, 4); }
  void u32(uint32_t v) { raw(&v, 4); }
  void u64(uint64_t v) { raw(&v, 8); }
  void f32(float v) { raw(&v, 4); }
  void cstr(const std::string& s) {
    buf.insert(buf.end(), s.begin(), s.end());
    buf.push_back(0);
  }
  void raw(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
  }
  void attr_header(const std::string& name, const std::string& type, int32_t size) {
    cstr(name);
    cstr(type);
    i32(size);
  }
  std::vector<uint8_t> buf;  // little-endian host assumed (x86-64, ARM64)
};

class Reader {
 public:
  Reader(const std::vector<uint8_t>& d, const std::string& path) : data(d), path(path) {}
  void need(size_t n) const {
    if (pos + n > data.size()) throw std::runtime_error(path + ": truncated EXR file");
  }
  template <typename T>
  T get() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, data.data() + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  std::string cstr() {
    const size_t start = pos;
    while (pos < data.size() && data[pos] != 0) ++pos;
    if (pos >= data.size()) throw std::runtime_error(path + ": unterminated string in EXR header");
    std::string s(reinterpret_cast<const char*>(data.data() + start), pos - start);
    ++pos;
    return s;
  }
  const std::vector<uint8_t>& data;
  const std::string& path;
  size_t pos = 0;
};

const char* compression_name(int c) {
  static const char* names[] = {"NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB"};
  return (c >= 0 && c < 10) ? names[c] : "unknown";
}

}  // namespace

std::vector<float> ExrImage::interleave(const std::vector<std::string>& names) const {
  const size_t n = static_cast<size_t>(width) * height, k = names.size();
  std::vector<float> out(n * k);
  for (size_t c = 0; c < k; ++c) {
    auto it = channels.find(names[c]);
    if (it == channels.end()) throw std::runtime_error("EXR has no channel " + names[c]);
    for (size_t i = 0; i < n; ++i) out[i * k + c] = it->second[i];
  }
  return out;
}

void write_exr(const std::string& path, int width, int height, std::vector<ExrChannelView> channels,
               const std::map<std::string, std::string>& attributes) {
  if (width <= 0 || height <= 0 || channels.empty()) throw std::runtime_error("write_exr: empty image " + path);
  std::sort(channels.begin(), channels.end(),
            [](const ExrChannelView& a, const ExrChannelView& b) { return a.name < b.name; });

  Writer w;
  w.u32(kMagic);
  w.u32(2);  // version 2, single-part scanline, short names

  int32_t chlist_size = 1;
  for (const auto& c : channels) chlist_size += static_cast<int32_t>(c.name.size()) + 1 + 16;
  w.attr_header("channels", "chlist", chlist_size);
  for (const auto& c : channels) {
    w.cstr(c.name);
    w.i32(kPixelHalf);
    w.u8(0);  // pLinear
    w.u8(0);
    w.u8(0);
    w.u8(0);  // reserved
    w.i32(1);  // x sampling
    w.i32(1);  // y sampling
  }
  w.u8(0);
  w.attr_header("compression", "compression", 1);
  w.u8(0);  // NO_COMPRESSION
  for (const char* window : {"dataWindow", "displayWindow"}) {
    w.attr_header(window, "box2i", 16);
    w.i32(0);
    w.i32(0);
    w.i32(width - 1);
    w.i32(height - 1);
  }
  w.attr_header("lineOrder", "lineOrder", 1);
  w.u8(0);  // INCREASING_Y
  w.attr_header("pixelAspectRatio", "float", 4);
  w.f32(1.f);
  w.attr_header("screenWindowCenter", "v2f", 8);
  w.f32(0.f);
  w.f32(0.f);
  w.attr_header("screenWindowWidth", "float", 4);
  w.f32(1.f);
  for (const auto& kv : attributes) {
    if (kv.first.empty() || kv.first.size() > 31) throw std::runtime_error("write_exr: bad attribute name " + kv.first);
    w.attr_header(kv.first, "string", static_cast<int32_t>(kv.second.size()));
    w.raw(kv.second.data(), kv.second.size());
  }
  w.u8(0);  // end of header

  // Offset table: one scanline per block without compression.
  const size_t line_bytes = static_cast<size_t>(width) * channels.size() * 2;
  const size_t table_pos = w.buf.size();
  const size_t first_block = table_pos + 8 * static_cast<size_t>(height);
  for (int y = 0; y < height; ++y) w.u64(first_block + static_cast<size_t>(y) * (8 + line_bytes));
  std::vector<uint16_t> line(static_cast<size_t>(width));
  for (int y = 0; y < height; ++y) {
    w.i32(y);
    w.i32(static_cast<int32_t>(line_bytes));
    for (const auto& c : channels) {
      for (int x = 0; x < width; ++x) {
        float v = c.data[(static_cast<size_t>(y) * width + x) * c.stride];
        if (v > kHalfMax) v = kHalfMax;
        if (v < -kHalfMax) v = -kHalfMax;
        line[x] = float_to_half(v);
      }
      w.raw(line.data(), line.size() * 2);
    }
  }

  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path + " for writing");
  f.write(reinterpret_cast<const char*>(w.buf.data()), static_cast<std::streamsize>(w.buf.size()));
  if (!f) throw std::runtime_error("failed writing " + path);
}

void write_exr_rgb(const std::string& path, int width, int height, const float* rgb,
                   const std::map<std::string, std::string>& attributes) {
  write_exr(path, width, height, {{"R", rgb, 3}, {"G", rgb + 1, 3}, {"B", rgb + 2, 3}}, attributes);
}

void write_exr_channel(const std::string& path, int width, int height, const float* data, const std::string& name,
                       const std::map<std::string, std::string>& attributes) {
  write_exr(path, width, height, {{name, data, 1}}, attributes);
}

ExrImage read_exr(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r(data, path);
  if (r.get<uint32_t>() != kMagic) throw std::runtime_error(path + ": not an OpenEXR file");
  const uint32_t version = r.get<uint32_t>();
  if ((version & 0xff) != 2) throw std::runtime_error(path + ": unsupported EXR version");
  if (version & (0x200u | 0x800u | 0x1000u))
    throw std::runtime_error(path + ": tiled, deep or multi-part EXR files are not supported");

  struct Channel {
    std::string name;
    int type;
  };
  std::vector<Channel> chans;
  int compression = -1;
  int xmin = 0, ymin = 0, xmax = -1, ymax = -1;
  ExrImage img;
  for (;;) {
    const std::string name = r.cstr();
    if (name.empty()) break;
    const std::string type = r.cstr();
    const int32_t size = r.get<int32_t>();
    r.need(static_cast<size_t>(size));
    const size_t end = r.pos + static_cast<size_t>(size);
    if (name == "channels" && type == "chlist") {
      for (;;) {
        const std::string cname = r.cstr();
        if (cname.empty()) break;
        const int32_t ptype = r.get<int32_t>();
        r.pos += 4;  // pLinear + reserved
        const int32_t xs = r.get<int32_t>(), ys = r.get<int32_t>();
        if (xs != 1 || ys != 1) throw std::runtime_error(path + ": subsampled channels are not supported");
        chans.push_back({cname, ptype});
      }
    } else if (name == "compression") {
      compression = r.get<uint8_t>();
    } else if (name == "dataWindow" && type == "box2i") {
      xmin = r.get<int32_t>();
      ymin = r.get<int32_t>();
      xmax = r.get<int32_t>();
      ymax = r.get<int32_t>();
    } else if (type == "string") {
      img.attributes[name] = std::string(reinterpret_cast<const char*>(data.data() + r.pos), static_cast<size_t>(size));
    }
    r.pos = end;
  }
  if (chans.empty()) throw std::runtime_error(path + ": no channels");
  if (compression != 0)
    throw std::runtime_error(path + ": compression " + compression_name(compression) +
                             " is not supported (Lumen writes uncompressed EXR)");
  img.width = xmax - xmin + 1;
  img.height = ymax - ymin + 1;
  if (img.width <= 0 || img.height <= 0) throw std::runtime_error(path + ": empty data window");

  size_t pixel_bytes = 0;
  for (const auto& c : chans) {
    if (c.type != kPixelHalf && c.type != kPixelFloat && c.type != kPixelUint)
      throw std::runtime_error(path + ": unknown pixel type");
    pixel_bytes += c.type == kPixelHalf ? 2 : 4;
    img.channels[c.name].assign(static_cast<size_t>(img.width) * img.height, 0.f);
  }
  std::vector<uint64_t> offsets(static_cast<size_t>(img.height));
  for (auto& o : offsets) o = r.get<uint64_t>();
  for (int line = 0; line < img.height; ++line) {
    r.pos = static_cast<size_t>(offsets[line]);
    const int32_t y = r.get<int32_t>() - ymin;
    const int32_t size = r.get<int32_t>();
    if (y < 0 || y >= img.height || static_cast<size_t>(size) != pixel_bytes * img.width)
      throw std::runtime_error(path + ": corrupt scanline block");
    r.need(static_cast<size_t>(size));
    for (const auto& c : chans) {
      float* dst = img.channels[c.name].data() + static_cast<size_t>(y) * img.width;
      for (int x = 0; x < img.width; ++x) {
        if (c.type == kPixelHalf) {
          dst[x] = half_to_float(r.get<uint16_t>());
        } else if (c.type == kPixelFloat) {
          dst[x] = r.get<float>();
        } else {
          dst[x] = static_cast<float>(r.get<uint32_t>());
        }
      }
    }
  }
  return img;
}

std::string frame_beauty_path(const std::string& frame_dir, uint32_t seed_index) {
  return (std::filesystem::path(frame_dir) / ("beauty_s" + std::to_string(seed_index) + ".exr")).string();
}

std::string frame_file_path(const std::string& frame_dir, const std::string& name) {
  return (std::filesystem::path(frame_dir) / (name + ".exr")).string();
}

void write_frame_aovs(const std::string& frame_dir, const Framebuffer& fb,
                      const std::map<std::string, std::string>& attributes) {
  std::filesystem::create_directories(frame_dir);
  write_exr_rgb(frame_file_path(frame_dir, "albedo"), fb.width, fb.height, fb.albedo.data(), attributes);
  write_exr_rgb(frame_file_path(frame_dir, "normal"), fb.width, fb.height, fb.normal.data(), attributes);
  write_exr_channel(frame_file_path(frame_dir, "depth"), fb.width, fb.height, fb.depth.data(), "Z", attributes);
}

void write_frame_beauty(const std::string& frame_dir, uint32_t seed_index, const Framebuffer& fb,
                        const std::map<std::string, std::string>& attributes) {
  std::filesystem::create_directories(frame_dir);
  write_exr_rgb(frame_beauty_path(frame_dir, seed_index), fb.width, fb.height, fb.beauty.data(), attributes);
}

void write_frame_reference(const std::string& frame_dir, const Framebuffer& fb,
                           const std::map<std::string, std::string>& attributes) {
  std::filesystem::create_directories(frame_dir);
  write_exr_rgb(frame_file_path(frame_dir, "ref"), fb.width, fb.height, fb.beauty.data(), attributes);
}

void write_render_outputs(const std::string& dir, const Framebuffer& fb,
                          const std::map<std::string, std::string>& attributes) {
  std::filesystem::create_directories(dir);
  write_exr_rgb(frame_file_path(dir, "beauty"), fb.width, fb.height, fb.beauty.data(), attributes);
  write_frame_aovs(dir, fb, attributes);
}

}  // namespace lumen

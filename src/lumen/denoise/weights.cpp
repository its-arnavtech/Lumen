#include "lumen/denoise/weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "lumen/scene/json.h"

namespace lumen {
namespace denoise {

namespace {

[[noreturn]] void fail(const std::string& path, const std::string& what) {
  throw std::runtime_error(path + ": " + what);
}

const json::Value& member(const std::string& path, const json::Value& obj, const char* key) {
  const json::Value* v = obj.find(key);
  if (!v) fail(path, std::string("weight header has no \"") + key + "\"");
  return *v;
}

int get_int(const std::string& path, const json::Value& obj, const char* key) {
  const json::Value& v = member(path, obj, key);
  if (!v.is_number() || v.number != std::floor(v.number)) fail(path, std::string("\"") + key + "\" must be an integer");
  return static_cast<int>(v.number);
}

bool get_bool(const json::Value& obj, const char* key, bool fallback) {
  const json::Value* v = obj.find(key);
  return v && v->is_bool() ? v->boolean : fallback;
}

float get_float(const json::Value& obj, const char* key, float fallback) {
  const json::Value* v = obj.find(key);
  return v && v->is_number() ? static_cast<float>(v->number) : fallback;
}

// Convolution names in execution order, as python/src/lumen/export.py conv_order().
std::vector<std::string> conv_order(int depth) {
  std::vector<std::string> names = {"inc.block.0", "inc.block.2"};
  for (int l = 0; l < depth - 1; ++l) {
    names.push_back("downs." + std::to_string(l) + ".block.1.block.0");
    names.push_back("downs." + std::to_string(l) + ".block.1.block.2");
  }
  for (int i = 0; i < depth - 1; ++i) {
    names.push_back("ups." + std::to_string(i) + ".conv.block.0");
    names.push_back("ups." + std::to_string(i) + ".conv.block.2");
  }
  names.push_back("outc");
  return names;
}

}  // namespace

int64_t Network::parameter_count() const {
  int64_t n = 0;
  for (const Conv& c : convs) n += static_cast<int64_t>(c.weight.size() + c.bias.size());
  return n;
}

Network load_weights(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail(path, "cannot open weight file");
  std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (data.size() < 12 || std::memcmp(data.data(), "LUMENWT1", 8) != 0)
    fail(path, "not a Lumen weight file (expected magic LUMENWT1; export with lumen-export-weights)");
  uint32_t header_len = 0;
  std::memcpy(&header_len, data.data() + 8, 4);
  if (12 + static_cast<size_t>(header_len) > data.size()) fail(path, "truncated header");
  json::Value h;
  try {
    h = json::parse(std::string(data.data() + 12, header_len));
  } catch (const json::ParseError& e) {
    fail(path, std::string("bad header JSON: ") + e.what());
  }
  if (get_int(path, h, "format") != 1) fail(path, "unsupported weight format version");
  const json::Value& arch = member(path, h, "arch");
  if (!arch.is_string() || arch.string != "unet") fail(path, "unsupported architecture");

  Network net;
  net.input_channels = get_int(path, h, "input_channels");
  net.base_width = get_int(path, h, "base_width");
  net.depth = get_int(path, h, "depth");
  net.leaky_slope = get_float(h, "leaky_slope", 0.1f);
  net.use_normal = get_bool(h, "use_normal", true);
  net.use_depth = get_bool(h, "use_depth", true);
  net.demodulate = get_bool(h, "demodulate", true);
  net.albedo_eps = get_float(h, "albedo_eps", 1e-3f);
  net.firefly_clamp = get_float(h, "firefly_clamp", 10.f);
  const json::Value* tr = h.find("input_transform");
  net.log1p_input = tr && tr->is_string() && tr->string == "log1p";
  net.depth_normalize = get_bool(h, "depth_normalize", false);
  if (net.depth < 2 || net.depth > 6) fail(path, "depth must be 2..6");
  if (net.input_channels != feature_count(net))
    fail(path, "input_channels does not match use_normal/use_depth");
  if (get_int(path, h, "output_channels") != 3) fail(path, "output_channels must be 3");
  if (const json::Value* src = h.find("source"); src && src->is_object()) {
    std::ostringstream s;
    for (const auto& kv : src->object) {
      if (kv.second.is_null()) continue;
      s << (s.tellp() > 0 ? ", " : "") << kv.first << "=";
      if (kv.second.is_string()) s << kv.second.string;
      else if (kv.second.is_number()) s << kv.second.number;
    }
    net.source = s.str();
  }

  // Tensor table must be exactly (weight, bias) per convolution in execution order.
  const json::Value& tensors = member(path, h, "tensors");
  const std::vector<std::string> order = conv_order(net.depth);
  if (!tensors.is_array() || tensors.array.size() != 2 * order.size())
    fail(path, "tensor list does not match a depth-" + std::to_string(net.depth) + " U-Net");
  size_t offset = 12 + header_len;
  offset += (16 - offset % 16) % 16;
  auto read_tensor = [&](const json::Value& t, const std::string& expect, std::vector<int>& shape) {
    const json::Value& name = member(path, t, "name");
    if (!name.is_string() || name.string != expect) fail(path, "expected tensor " + expect);
    const json::Value& sh = member(path, t, "shape");
    size_t count = 1;
    shape.clear();
    for (const json::Value& d : sh.array) {
      shape.push_back(static_cast<int>(d.number));
      count *= static_cast<size_t>(d.number);
    }
    if (offset + 4 * count > data.size()) fail(path, "truncated tensor data at " + expect);
    std::vector<float> out(count);
    std::memcpy(out.data(), data.data() + offset, 4 * count);
    offset += 4 * count;
    for (float v : out)
      if (!std::isfinite(v)) fail(path, "non-finite value in " + expect);
    return out;
  };

  for (size_t i = 0; i < order.size(); ++i) {
    Conv c;
    c.name = order[i];
    std::vector<int> ws, bs;
    c.weight = read_tensor(tensors.array[2 * i], order[i] + ".weight", ws);
    c.bias = read_tensor(tensors.array[2 * i + 1], order[i] + ".bias", bs);
    if (ws.size() != 4 || bs.size() != 1 || ws[2] != ws[3] || bs[0] != ws[0]) fail(path, "bad shape for " + c.name);
    c.out = ws[0];
    c.in = ws[1];
    c.k = ws[2];
    net.convs.push_back(std::move(c));
  }
  if (offset != data.size()) fail(path, "trailing bytes after the last tensor");

  // Shape check against the architecture (catches a header that lies about base_width/depth).
  const int d = net.depth;
  auto expect = [&](size_t idx, int out, int in, int k) {
    const Conv& c = net.convs[idx];
    if (c.out != out || c.in != in || c.k != k)
      fail(path, c.name + " has shape [" + std::to_string(c.out) + "," + std::to_string(c.in) + "," +
                     std::to_string(c.k) + "], expected [" + std::to_string(out) + "," + std::to_string(in) + "," +
                     std::to_string(k) + "]");
  };
  size_t idx = 0;
  expect(idx++, net.width(0), net.input_channels, 3);
  expect(idx++, net.width(0), net.width(0), 3);
  for (int l = 0; l < d - 1; ++l) {
    expect(idx++, net.width(l + 1), net.width(l), 3);
    expect(idx++, net.width(l + 1), net.width(l + 1), 3);
  }
  for (int l = d - 2; l >= 0; --l) {
    expect(idx++, net.width(l), net.width(l) + net.width(l + 1), 3);
    expect(idx++, net.width(l), net.width(l), 3);
  }
  expect(idx++, 3, net.width(0), 1);
  return net;
}

int feature_count(const Network& net) { return 3 + (net.use_normal ? 3 : 0) + (net.use_depth ? 1 : 0); }

void pixel_features(const Network& net, const float* beauty, const float* albedo, const float* normal,
                    const float* depth, size_t i, float depth_scale, float* out) {
  int c = 0;
  for (int k = 0; k < 3; ++k) {
    float v = std::min(beauty[3 * i + k], net.firefly_clamp);
    if (net.demodulate) v = v / (albedo[3 * i + k] + net.albedo_eps);
    if (net.log1p_input) v = std::log1p(std::max(v, 0.f));
    out[c++] = v;
  }
  if (net.use_normal)
    for (int k = 0; k < 3; ++k) out[c++] = normal[3 * i + k];
  if (net.use_depth) out[c++] = net.depth_normalize ? depth[i] / depth_scale : depth[i];
}

void decode_pixel(const Network& net, const float* encoded, const float* albedo, size_t i, float* rgb) {
  for (int k = 0; k < 3; ++k) {
    float v = encoded[k];
    if (net.log1p_input) v = std::expm1(std::min(v, kLogOutputMax));
    if (net.demodulate) v *= albedo[3 * i + k];
    rgb[k] = std::max(v, 0.f);
  }
}

}  // namespace denoise
}  // namespace lumen

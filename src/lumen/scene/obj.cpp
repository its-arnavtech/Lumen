#include "lumen/scene/obj.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace lumen {

namespace {

[[noreturn]] void fail(const std::string& source, size_t line, const std::string& msg) {
  throw std::runtime_error(source + ":" + std::to_string(line) + ": " + msg);
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f'; }

// Splits a line into whitespace-separated tokens.
std::vector<std::string> tokens_of(const std::string& line) {
  std::vector<std::string> t;
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && is_space(line[i])) ++i;
    const size_t start = i;
    while (i < line.size() && !is_space(line[i])) ++i;
    if (i > start) t.push_back(line.substr(start, i - start));
  }
  return t;
}

float parse_float(const std::string& tok, const std::string& source, size_t line) {
  char* end = nullptr;
  const float v = std::strtof(tok.c_str(), &end);
  if (end == tok.c_str() || *end != '\0') fail(source, line, "expected a number, got \"" + tok + "\"");
  if (!std::isfinite(v)) fail(source, line, "number out of range: \"" + tok + "\"");
  return v;
}

// First component of a face corner ("7", "7/2", "7//3", "7/2/3"): a signed 1-based index.
long parse_index(const std::string& corner, const std::string& source, size_t line) {
  const size_t slash = corner.find('/');
  const std::string head = corner.substr(0, slash);
  char* end = nullptr;
  const long v = std::strtol(head.c_str(), &end, 10);
  if (head.empty() || end == head.c_str() || *end != '\0')
    fail(source, line, "bad face corner \"" + corner + "\" (expected v, v/vt, v//vn or v/vt/vn)");
  return v;
}

// Triangulates a simple polygon by ear clipping in the plane of its Newell
// normal. Falls back to a fan if the polygon is degenerate or self-intersecting.
void triangulate(const std::vector<Vec3>& pos, const std::vector<uint32_t>& poly, std::vector<uint32_t>& out) {
  const size_t n = poly.size();
  if (n == 3) {
    out.insert(out.end(), poly.begin(), poly.end());
    return;
  }
  // Newell normal.
  Vec3 nrm(0.f);
  for (size_t i = 0; i < n; ++i) {
    const Vec3& a = pos[poly[i]];
    const Vec3& b = pos[poly[(i + 1) % n]];
    nrm.x += (a.y - b.y) * (a.z + b.z);
    nrm.y += (a.z - b.z) * (a.x + b.x);
    nrm.z += (a.x - b.x) * (a.y + b.y);
  }
  auto fan = [&]() {
    for (size_t i = 1; i + 1 < n; ++i) {
      out.push_back(poly[0]);
      out.push_back(poly[i]);
      out.push_back(poly[i + 1]);
    }
  };
  if (!(length(nrm) > 0.f)) {
    fan();
    return;
  }
  nrm = normalize(nrm);
  std::vector<size_t> idx(n);
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  auto convex = [&](size_t a, size_t b, size_t c) {
    return dot(cross(pos[poly[b]] - pos[poly[a]], pos[poly[c]] - pos[poly[b]]), nrm) > 0.f;
  };
  auto inside = [&](size_t a, size_t b, size_t c, const Vec3& p) {
    const Vec3 pa = pos[poly[a]], pb = pos[poly[b]], pc = pos[poly[c]];
    return dot(cross(pb - pa, p - pa), nrm) >= 0.f && dot(cross(pc - pb, p - pb), nrm) >= 0.f &&
           dot(cross(pa - pc, p - pc), nrm) >= 0.f;
  };
  std::vector<uint32_t> result;
  size_t guard = 0;
  while (idx.size() > 3) {
    bool clipped = false;
    const size_t m = idx.size();
    for (size_t i = 0; i < m && !clipped; ++i) {
      const size_t a = idx[(i + m - 1) % m], b = idx[i], c = idx[(i + 1) % m];
      if (!convex(a, b, c)) continue;
      bool ear = true;
      for (size_t k = 0; k < m && ear; ++k) {
        const size_t o = idx[k];
        if (o == a || o == b || o == c) continue;
        if (inside(a, b, c, pos[poly[o]])) ear = false;
      }
      if (!ear) continue;
      result.push_back(poly[a]);
      result.push_back(poly[b]);
      result.push_back(poly[c]);
      idx.erase(idx.begin() + static_cast<long>(i));
      clipped = true;
    }
    if (!clipped || ++guard > n * n) {
      fan();  // not a simple polygon: keep every corner, accept the fan
      return;
    }
  }
  result.push_back(poly[idx[0]]);
  result.push_back(poly[idx[1]]);
  result.push_back(poly[idx[2]]);
  out.insert(out.end(), result.begin(), result.end());
}

}  // namespace

MeshData parse_obj(const std::string& text, const std::string& source, ObjStats* stats) {
  MeshData mesh;
  ObjStats st;
  std::istringstream in(text);
  std::string raw, line;
  size_t line_no = 0;
  while (std::getline(in, raw)) {
    ++line_no;
    // Backslash at the end of a line continues it on the next one.
    line = raw;
    while (!line.empty() && (line.back() == '\r')) line.pop_back();
    while (!line.empty() && line.back() == '\\') {
      line.pop_back();
      std::string next;
      if (!std::getline(in, next)) break;
      ++line_no;
      while (!next.empty() && next.back() == '\r') next.pop_back();
      line += " " + next;
    }
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line.resize(hash);
    const std::vector<std::string> tok = tokens_of(line);
    if (tok.empty()) continue;
    const std::string& cmd = tok[0];
    if (cmd == "v") {
      if (tok.size() < 4) fail(source, line_no, "a vertex needs x y z");
      mesh.positions.emplace_back(parse_float(tok[1], source, line_no), parse_float(tok[2], source, line_no),
                                  parse_float(tok[3], source, line_no));
    } else if (cmd == "vn") {
      if (tok.size() < 4) fail(source, line_no, "a normal needs x y z");
      for (size_t k = 1; k < 4; ++k) parse_float(tok[k], source, line_no);
      ++st.normals;
    } else if (cmd == "f") {
      if (tok.size() < 4) fail(source, line_no, "a face needs at least 3 vertices, got " + std::to_string(tok.size() - 1));
      std::vector<uint32_t> poly;
      const long have = static_cast<long>(mesh.positions.size());
      for (size_t k = 1; k < tok.size(); ++k) {
        const long raw_index = parse_index(tok[k], source, line_no);
        long index;
        if (raw_index > 0) index = raw_index - 1;
        else if (raw_index < 0) index = have + raw_index;
        else fail(source, line_no, "vertex index 0 is invalid (OBJ indices start at 1)");
        if (index < 0 || index >= have)
          fail(source, line_no, "face uses vertex " + std::to_string(raw_index) + " but only " + std::to_string(have) +
                                    " vertices are defined before it");
        poly.push_back(static_cast<uint32_t>(index));
      }
      ++st.faces;
      if (poly.size() > 3) ++st.polygons_triangulated;
      triangulate(mesh.positions, poly, mesh.indices);
    } else {
      ++st.ignored_lines;  // vt, vp, o, g, s, usemtl, mtllib, l, p, ...
    }
  }
  if (mesh.indices.empty()) fail(source, line_no, "the file contains no faces");
  st.vertices = mesh.positions.size();
  st.triangles = mesh.indices.size() / 3;
  if (stats) *stats = st;
  return mesh;
}

MeshData load_obj(const std::string& path, ObjStats* stats) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open OBJ file " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return parse_obj(ss.str(), path, stats);
}

}  // namespace lumen

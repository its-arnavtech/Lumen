// OBJ import (#32): parser, triangulation, JSON binding, and rendering through the BVH.
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "lumen/render/cpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/obj.h"
#include "lumen/scene/scene_json.h"
#include "obj_fixtures.h"
#include "test_framework.h"

using namespace lumen;

namespace {

std::string temp_dir() {
  const auto dir = std::filesystem::temp_directory_path() / "lumen_tests" / "obj";
  std::filesystem::create_directories(dir);
  return dir.string();
}

std::string load_error(const std::string& text) {
  try {
    parse_obj(text, "mesh.obj");
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

double mesh_area(const MeshData& m) {
  double area = 0;
  for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
    const Vec3 a = m.positions[m.indices[t]], b = m.positions[m.indices[t + 1]], c = m.positions[m.indices[t + 2]];
    area += 0.5 * length(cross(b - a, c - a));
  }
  return area;
}

// Unit cube from six quads, the way most exporters write one.
const char* kCube = R"(# cube
v -1 -1 -1
v  1 -1 -1
v  1  1 -1
v -1  1 -1
v -1 -1  1
v  1 -1  1
v  1  1  1
v -1  1  1
f 1 4 3 2
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
)";

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

TEST(obj, quads_are_triangulated_and_vertices_kept) {
  ObjStats st;
  const MeshData m = parse_obj(kCube, "cube.obj", &st);
  CHECK(m.positions.size() == 8);
  CHECK(m.triangle_count() == 12);
  CHECK(st.faces == 6 && st.polygons_triangulated == 6 && st.triangles == 12 && st.vertices == 8);
  CHECK_NEAR(mesh_area(m), 24.0, 1e-5);  // 6 faces of 2x2
}

TEST(obj, outward_winding_is_preserved) {
  const MeshData m = parse_obj(kCube, "cube.obj");
  // Every triangle normal must point away from the cube centre (the origin).
  for (size_t t = 0; t < m.indices.size(); t += 3) {
    const Vec3 a = m.positions[m.indices[t]], b = m.positions[m.indices[t + 1]], c = m.positions[m.indices[t + 2]];
    const Vec3 centroid = (a + b + c) / 3.f;
    CHECK(dot(cross(b - a, c - a), centroid) > 0.f);
  }
}

TEST(obj, all_face_corner_syntaxes_and_negative_indices) {
  const char* text = R"(v 0 0 0
v 1 0 0
v 0 1 0
v 1 1 0
vt 0 0
vt 1 0
vt 0 1
vn 0 0 1
f 1 2 3
f 1/1 2/2 3/3
f 1//1 2//1 3//1
f 1/1/1 2/2/1 3/3/1
f -4 -3 -2
)";
  ObjStats st;
  const MeshData m = parse_obj(text, "x.obj", &st);
  CHECK(m.triangle_count() == 5);
  CHECK(st.normals == 1);
  CHECK(st.ignored_lines == 3);  // the three vt lines
  for (size_t t = 0; t < m.indices.size(); t += 3) {
    CHECK(m.indices[t] == 0 && m.indices[t + 1] == 1 && m.indices[t + 2] == 2);
  }
}

TEST(obj, negative_indices_are_relative_to_the_vertices_defined_so_far) {
  const char* text = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 5 5 5\nv 6 5 5\nv 5 6 5\nf -3 -2 -1\n";
  const MeshData m = parse_obj(text, "x.obj");
  CHECK(m.triangle_count() == 2);
  CHECK(m.indices[3] == 3 && m.indices[4] == 4 && m.indices[5] == 5);
}

TEST(obj, concave_polygons_triangulate_without_adding_area) {
  // L-shaped hexagon, area 3.
  const char* text = R"(v 0 0 0
v 2 0 0
v 2 1 0
v 1 1 0
v 1 2 0
v 0 2 0
f 1 2 3 4 5 6
)";
  const MeshData m = parse_obj(text, "l.obj");
  CHECK(m.triangle_count() == 4);
  CHECK_NEAR(mesh_area(m), 3.0, 1e-6);
  for (size_t t = 0; t < m.indices.size(); t += 3) {  // every triangle keeps the polygon's +z orientation
    const Vec3 a = m.positions[m.indices[t]], b = m.positions[m.indices[t + 1]], c = m.positions[m.indices[t + 2]];
    CHECK(cross(b - a, c - a).z > 0.f);
  }
}

TEST(obj, large_polygon_becomes_n_minus_two_triangles) {
  std::string text;
  const int n = 12;
  for (int i = 0; i < n; ++i)
    text += "v " + std::to_string(std::cos(6.2831853 * i / n)) + " " + std::to_string(std::sin(6.2831853 * i / n)) + " 0\n";
  text += "f";
  for (int i = 1; i <= n; ++i) text += " " + std::to_string(i);
  const MeshData m = parse_obj(text + "\n", "p.obj");
  CHECK(m.triangle_count() == static_cast<size_t>(n - 2));
}

TEST(obj, comments_blank_lines_crlf_and_continuations) {
  const char* text = "# header\r\n\r\nv 0 0 0 # origin\r\nv 1 0 0\r\nv 0 1 0\r\no thing\r\ng group\r\ns off\r\nusemtl wood\r\n"
                     "mtllib scene.mtl\r\nf 1 \\\r\n  2 \\\r\n  3\r\n";
  ObjStats st;
  const MeshData m = parse_obj(text, "x.obj", &st);
  CHECK(m.triangle_count() == 1);
  CHECK(st.ignored_lines == 5);  // o, g, s, usemtl, mtllib
}

TEST(obj, homogeneous_w_and_extra_columns_are_tolerated) {
  const MeshData m = parse_obj("v 0 0 0 1\nv 1 0 0 1\nv 0 1 0 1 0.5 0.5 0.5\nf 1 2 3\n", "x.obj");
  CHECK(m.triangle_count() == 1);
}

TEST(obj, errors_carry_file_and_line) {
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nf 1 2 3\n"), "mesh.obj:3: face uses vertex 3 but only 2 vertices"));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 0\n"), "mesh.obj:4: vertex index 0 is invalid"));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -4\n"), "mesh.obj:4: face uses vertex -4"));
  CHECK(contains(load_error("v 0 0 zero\n"), "mesh.obj:1: expected a number, got \"zero\""));
  CHECK(contains(load_error("v 0 0\n"), "mesh.obj:1: a vertex needs x y z"));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nf 1 2\n"), "mesh.obj:3: a face needs at least 3 vertices, got 2"));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 x 3\n"), "mesh.obj:4: bad face corner \"x\""));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nv 0 1 0\nf /1 2 3\n"), "bad face corner"));
  CHECK(contains(load_error("v 0 0 0\nv 1 0 0\nv 0 1 0\n"), "the file contains no faces"));
  CHECK(contains(load_error("vn 0 1\n"), "mesh.obj:1: a normal needs x y z"));
  CHECK(contains(load_error("v 1e999 0 0\n"), "out of range"));
  CHECK(!load_error("").empty());
}

TEST(obj, missing_file_is_a_clean_error) {
  bool threw = false;
  try {
    load_obj("definitely/not/here.obj");
  } catch (const std::runtime_error& e) {
    threw = contains(e.what(), "cannot open OBJ file");
  }
  CHECK(threw);
}

// ----------------------------------------------------------------------------- scene binding

TEST(obj, scene_file_binds_a_material_and_a_transform) {
  const std::string dir = temp_dir();
  std::ofstream(dir + "/cube.obj") << kCube;
  const std::string scene = R"({
    "name": "obj_scene",
    "camera": {"position": [0, 2, 8], "look_at": [0, 0.5, 0], "vfov": 40},
    "materials": [{"name": "red", "type": "diffuse", "albedo": [0.8, 0.1, 0.1]},
                  {"name": "glass", "type": "glass"}],
    "meshes": [{"obj": "cube.obj", "material": "red", "scale": 0.5, "translate": [-2, 0.5, 0]},
               {"obj": "cube.obj", "material": "glass", "scale": [0.5, 1, 0.5], "rotate": [0, 30, 0], "translate": [2, 1, 0]}],
    "lights": [{"corner": [-1, 5, -1], "u": [2, 0, 0], "v": [0, 0, 2], "emission": [10, 10, 10]}]
  })";
  std::ofstream(dir + "/scene.json") << scene;
  const Scene s = load_scene_json(dir + "/scene.json");
  CHECK(s.triangles.size() == 24);
  uint32_t red = 0, glass = 0;
  for (const Triangle& t : s.triangles) (t.material == 0 ? red : glass)++;
  CHECK(red == 12 && glass == 12);
  // First cube: scaled by 0.5 and moved to x = -2: its vertices span x in [-2.5, -1.5].
  float lo = 1e9f, hi = -1e9f;
  for (size_t i = 0; i < 12; ++i) {
    lo = std::fmin(lo, s.triangles[i].v0.x);
    hi = std::fmax(hi, s.triangles[i].v0.x);
  }
  CHECK_NEAR(lo, -2.5, 1e-5);
  CHECK_NEAR(hi, -1.5, 1e-5);
}

TEST(obj, obj_errors_inside_a_scene_name_the_json_path_and_the_obj_line) {
  const std::string dir = temp_dir();
  std::ofstream(dir + "/bad.obj") << "v 0 0 0\nv 1 0 0\nf 1 2 3\n";
  const std::string scene = R"({
    "camera": {"position": [0, 2, 8], "look_at": [0, 0.5, 0]},
    "materials": [{"type": "diffuse", "albedo": [0.5, 0.5, 0.5]}],
    "meshes": [{"obj": "bad.obj", "material": 0}]
  })";
  std::ofstream(dir + "/bad_scene.json") << scene;
  std::string err;
  try {
    load_scene_json(dir + "/bad_scene.json");
  } catch (const std::exception& e) {
    err = e.what();
  }
  CHECK_MSG(contains(err, "$.meshes[0].obj"), err);
  CHECK_MSG(contains(err, "bad.obj:3: face uses vertex 3"), err);
}

// ----------------------------------------------------------------------------- rendering

TEST(obj, mesh_renders_on_the_host_and_cpu_back_ends_through_the_bvh) {
  const std::string dir = temp_dir();
  std::ofstream(dir + "/ball.obj") << lumen_test::sphere_obj(14, 20, 1.f);
  ObjStats st;
  const MeshData ball = load_obj(dir + "/ball.obj", &st);
  // 2 caps of 20 triangles and 12 bands of 20 quads (2 triangles each).
  CHECK(st.triangles == static_cast<size_t>(2 * 20 + 12 * 20 * 2));
  const std::string scene = R"({
    "name": "ball",
    "environment": [0.2, 0.2, 0.25],
    "camera": {"position": [0, 1, 4], "look_at": [0, 0, 0], "vfov": 40},
    "materials": [{"name": "m", "type": "diffuse", "albedo": [0.7, 0.3, 0.2]},
                  {"name": "floor", "type": "diffuse", "albedo": [0.6, 0.6, 0.6]}],
    "planes": [{"normal": [0, 1, 0], "point": [0, -1, 0], "material": "floor"}],
    "meshes": [{"obj": "ball.obj", "material": "m"}],
    "lights": [{"corner": [-1, 4, -1], "u": [2, 0, 0], "v": [0, 0, 2], "emission": [12, 12, 12]}]
  })";
  std::ofstream(dir + "/ball.json") << scene;
  Scene s = load_scene_json(dir + "/ball.json");
  s.build_bvh();
  CHECK(s.has_bvh());
  CHECK(s.triangles.size() == ball.triangle_count());

  RenderSettings rs;
  rs.width = rs.height = 48;
  rs.spp = 8;
  Framebuffer host_bvh, host_brute, cpu_bvh;
  render_host(s.view(true), rs, host_bvh);
  render_host(s.view(false), rs, host_brute);  // brute force
  CpuOptions co;
  co.threads = 3;
  render_cpu(s.view(true), rs, cpu_bvh, co);
  CHECK(same_bits(host_bvh.beauty, host_brute.beauty));  // the BVH finds the same hits as brute force
  CHECK(same_bits(host_bvh.beauty, cpu_bvh.beauty));
  // The ball is actually in the picture: the centre pixel is lit surface, not the floor or background.
  const size_t centre = (24 * 48 + 24) * 3;
  CHECK(host_bvh.depth[24 * 48 + 24] > 0.f && host_bvh.depth[24 * 48 + 24] < 4.2f);
  CHECK(host_bvh.beauty[centre] > host_bvh.beauty[centre + 2]);  // reddish albedo shows through
}

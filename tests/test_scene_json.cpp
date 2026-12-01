// JSON reader, scene loader and exporter (#9).
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "lumen/scene/json.h"
#include "lumen/scene/loader.h"
#include "lumen/scene/mesh.h"
#include "lumen/scene/scene_json.h"
#include "test_framework.h"

using namespace lumen;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

// Renders both scenes the same way and compares every buffer bit for bit.
bool renders_identically(const Scene& a, const Scene& b, uint32_t res = 24, uint32_t spp = 4) {
  RenderSettings s;
  s.width = s.height = res;
  s.spp = spp;
  s.seed = 7;
  Framebuffer fa, fb;
  render_host(a.view(), s, fa);
  render_host(b.view(), s, fb);
  return same_bits(fa.beauty, fb.beauty) && same_bits(fa.albedo, fb.albedo) && same_bits(fa.normal, fb.normal) &&
         same_bits(fa.depth, fb.depth);
}

// Returns the error text of a failed load, or "" if the text loaded.
std::string load_error(const std::string& text) {
  try {
    parse_scene_json(text, "test.json");
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

std::string temp_path(const std::string& name) {
  const auto dir = std::filesystem::temp_directory_path() / "lumen_tests";
  std::filesystem::create_directories(dir);
  return (dir / name).string();
}

// A complete minimal scene to mutate in the error tests.
const char* kMinimal = R"({
  "name": "minimal",
  "camera": {"position": [0, 1, 4], "look_at": [0, 1, 0], "vfov": 40},
  "materials": [{"name": "white", "type": "diffuse", "albedo": [0.7, 0.7, 0.7]}],
  "spheres": [{"center": [0, 1, 0], "radius": 1, "material": "white"}],
  "lights": [{"corner": [-1, 3, -1], "u": [2, 0, 0], "v": [0, 0, 2], "emission": [4, 4, 4]}]
})";

std::string replace_first(std::string s, const std::string& from, const std::string& to) {
  const size_t p = s.find(from);
  if (p != std::string::npos) s.replace(p, from.size(), to);
  return s;
}

}  // namespace

// ----------------------------------------------------------------------------- JSON reader

TEST(scene_json, parser_reads_all_value_types) {
  const json::Value v = json::parse(R"({"a": [1, -2.5e2, true, false, null, "x\n\u00e9\ud83d\ude00"], "b": {}})");
  CHECK(v.is_object());
  const json::Value* a = v.find("a");
  CHECK(a && a->is_array() && a->array.size() == 6);
  CHECK_NEAR(a->array[0].number, 1.0, 0);
  CHECK_NEAR(a->array[1].number, -250.0, 0);
  CHECK(a->array[2].is_bool() && a->array[2].boolean);
  CHECK(a->array[3].is_bool() && !a->array[3].boolean);
  CHECK(a->array[4].is_null());
  CHECK(a->array[5].string == "x\n\xC3\xA9\xF0\x9F\x98\x80");
  CHECK(v.find("b") && v.find("b")->is_object());
  CHECK(v.find("missing") == nullptr);
}

TEST(scene_json, parser_records_positions) {
  const json::Value v = json::parse("{\n  \"a\": 1,\n  \"b\": [2]\n}");
  CHECK(v.find("b")->line == 3);
  CHECK(v.find("b")->column == 8);
}

TEST(scene_json, parser_rejects_malformed_documents) {
  const char* bad[] = {"",          "   ",         "{",           "[1, 2",      "{\"a\": }",  "{\"a\" 1}",
                       "[1,]",      "{\"a\": 1,}", "{'a': 1}",    "[01]",       "[1.]",       "[.5]",
                       "[1e]",      "[+1]",        "tru",         "nul",        "\"abc",      "\"a\\q\"",
                       "[1] [2]",   "{\"a\": 1, \"a\": 2}",       "\"\\ud800\"", "\"\\udc00\"", "[1e999]",
                       "\"tab\there\""};
  for (const char* text : bad) {
    bool threw = false;
    try {
      json::parse(text);
    } catch (const json::ParseError&) {
      threw = true;
    }
    CHECK_MSG(threw, std::string("accepted: ") + text);
  }
  std::string deep(100, '[');
  deep += std::string(100, ']');
  bool threw = false;
  try {
    json::parse(deep);
  } catch (const json::ParseError&) {
    threw = true;
  }
  CHECK_MSG(threw, "accepted 100 levels of nesting");
}

TEST(scene_json, parser_accepts_a_byte_order_mark) {
  CHECK(json::parse("\xEF\xBB\xBF{\"a\": 1}").is_object());
}

TEST(scene_json, float_format_round_trips_exactly) {
  const float values[] = {0.f, -0.f, 1.f, 0.1f, 0.73f, 1.0f / 3.0f, 3.14159274f, 1e-7f, 123456.789f, 1.17549435e-38f,
                          3.40282347e38f, -2.5f};
  for (float v : values) {
    const float back = static_cast<float>(std::strtod(json::format_float(v).c_str(), nullptr));
    CHECK_MSG(std::memcmp(&back, &v, sizeof(float)) == 0, json::format_float(v));
  }
  bool threw = false;
  try {
    json::format_float(INFINITY);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

// ----------------------------------------------------------------------------- loading

TEST(scene_json, loads_a_minimal_scene) {
  const Scene s = parse_scene_json(kMinimal, "test.json");
  CHECK(s.name == "minimal");
  CHECK(s.materials.size() == 1 && s.spheres.size() == 1 && s.lights.size() == 1);
  CHECK(s.triangles.empty() && s.planes.empty());
  CHECK_NEAR(s.camera.tan_half_fov, std::tan(0.5f * 40.f * kPi / 180.f), 1e-6);
  CHECK_NEAR(s.camera.focus_distance, 4.0, 1e-6);  // default focus = distance to look_at
}

TEST(scene_json, loads_every_primitive_and_material_type) {
  const char* text = R"({
    "name": "all",
    "environment": [0.1, 0.2, 0.3],
    "camera": {"position": [0, 2, 6], "look_at": [0, 1, 0], "up": [0, 1, 0], "vfov": 35,
               "aperture_radius": 0.05, "focus_distance": 5.5},
    "orbit": {"target": [0, 1, 0], "radius": 6, "height": 1, "start_degrees": -30, "sweep_degrees": 60, "vfov_degrees": 35},
    "materials": [
      {"name": "d", "type": "diffuse", "albedo": [0.5, 0.5, 0.5]},
      {"name": "c", "type": "diffuse", "albedo": [0.9, 0.9, 0.9], "albedo2": [0.1, 0.1, 0.1], "checker_scale": 2},
      {"name": "m", "type": "mirror"},
      {"name": "g", "type": "glass", "ior": 1.45, "albedo": [0.9, 1, 0.9]},
      {"name": "e", "type": "emissive", "emission": [5, 5, 5]},
      {"name": "x", "type": "glossy", "albedo": [1, 0.8, 0.3], "roughness": 0.4}
    ],
    "spheres": [{"center": [0, 1, 0], "radius": 1, "material": "m"}, {"center": [2, 0.5, 0], "radius": 0.5, "material": 3}],
    "planes": [{"normal": [0, 1, 0], "point": [0, 0, 0], "material": "c"}],
    "triangles": [{"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "material": "d"},
                  {"v0": [0, 0, 1], "e1": [1, 0, 0], "e2": [0, 1, 0], "material": "d"}],
    "quads": [{"corner": [-3, 0, -3], "u": [6, 0, 0], "v": [0, 0, 6], "material": "d"}],
    "boxes": [{"min": [1, 0, 1], "max": [2, 1, 2], "rotate_y": 20, "material": "x"}],
    "meshes": [{"vertices": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]], "triangles": [[0,2,1],[0,1,3],[0,3,2],[1,2,3]],
                "material": "g", "scale": 0.5, "rotate": [0, 45, 0], "translate": [-2, 0, 2]}],
    "lights": [{"corner": [-1, 3, -1], "u": [2, 0, 0], "v": [0, 0, 2], "emission": [8, 8, 8]}]
  })";
  const Scene s = parse_scene_json(text, "all.json");
  CHECK(s.materials.size() == 6);
  CHECK(s.materials[1].checker_scale == 2.f && s.materials[2].type == kMatMirror && s.materials[5].type == kMatGlossy);
  CHECK(s.spheres.size() == 2 && s.spheres[1].material == 3);
  CHECK(s.planes.size() == 1);
  CHECK(s.triangles.size() == 2 + 2 + 12 + 4);  // 2 inline + quad + box + tetrahedron
  CHECK(s.lights.size() == 1);
  CHECK_NEAR(s.camera.lens_radius, 0.05, 1e-7);
  CHECK_NEAR(s.camera.focus_distance, 5.5, 1e-7);
  CHECK_NEAR(s.orbit.sweep_degrees, 60.0, 0);
  CHECK_NEAR(s.environment.z, 0.3, 1e-7);
}

TEST(scene_json, hand_authored_scene_matches_the_builder) {
  const char* text = R"({
    "name": "hand",
    "environment": [0.05, 0.05, 0.05],
    "camera": {"position": [0, 1, 4], "look_at": [0, 0.5, 0], "vfov": 42},
    "materials": [{"name": "a", "type": "diffuse", "albedo": [0.6, 0.5, 0.4]},
                  {"name": "b", "type": "glass", "ior": 1.45}],
    "spheres": [{"center": [0.5, 0.5, 0], "radius": 0.5, "material": "b"}],
    "planes": [{"normal": [0, 2, 0], "point": [0, 0, 0], "material": "a"}],
    "quads": [{"corner": [-2, 0, -2], "u": [0, 0, 4], "v": [0, 2, 0], "material": "a"}],
    "boxes": [{"min": [-1, 0, -0.5], "max": [-0.4, 0.8, 0.1], "rotate_y": 15, "material": "a"}],
    "lights": [{"corner": [-1, 3, -1], "u": [2, 0, 0], "v": [0, 0, 2], "emission": [6, 6, 6]}]
  })";
  SceneBuilder b("hand");
  const uint32_t a = b.add_material(make_diffuse(Vec3(0.6f, 0.5f, 0.4f)));
  const uint32_t g = b.add_material(make_glass(1.45f));
  b.add_sphere(Vec3(0.5f, 0.5f, 0.f), 0.5f, g);
  b.add_plane(Vec3(0, 2, 0), Vec3(0, 0, 0), a);
  b.add_quad(Vec3(-2, 0, -2), Vec3(0, 0, 4), Vec3(0, 2, 0), a);
  b.add_box(Vec3(-1, 0, -0.5f), Vec3(-0.4f, 0.8f, 0.1f), a, 15.f);
  b.add_quad_light(Vec3(-1, 3, -1), Vec3(2, 0, 0), Vec3(0, 0, 2), Vec3(6.f));
  b.set_environment(Vec3(0.05f));
  b.set_camera(Camera::look_at(Vec3(0, 1, 4), Vec3(0, 0.5f, 0), Vec3(0, 1, 0), 42.f));
  const Scene expected = b.build();
  const Scene loaded = parse_scene_json(text, "hand.json");
  CHECK(renders_identically(loaded, expected));
}

// ----------------------------------------------------------------------------- round trips

TEST(scene_json, builtin_scenes_export_and_reload_to_identical_renders) {
  // Acceptance criterion of #9: S0-S4 (and the demo) reload to an identical host render.
  BuiltinOptions bo;
  bo.triangles = 150;  // S3 at test size
  for (const std::string& name : builtin_scene_names()) {
    Scene original = make_builtin_scene(name, bo);
    const std::string text = scene_to_json(original);
    const Scene reloaded = parse_scene_json(text, name + ".json");
    CHECK_MSG(renders_identically(original, reloaded), name + ": render differs after export and reload");
    CHECK_MSG(scene_to_json(reloaded) == text, name + ": export is not idempotent");
    CHECK(reloaded.name == original.name);
    CHECK(reloaded.materials.size() == original.materials.size());
    CHECK(reloaded.triangles.size() == original.triangles.size());
    CHECK_NEAR(reloaded.orbit.radius, original.orbit.radius, 0);
  }
}

TEST(scene_json, export_after_bvh_build_uses_authoring_order) {
  BuiltinOptions bo;
  bo.triangles = 300;
  Scene plain = make_builtin_scene("s3_triangles", bo);
  Scene with_bvh = plain;
  with_bvh.build_bvh();  // reorders the triangle array
  CHECK(scene_to_json(with_bvh) == scene_to_json(plain));
}

TEST(scene_json, orbit_camera_survives_the_round_trip) {
  const Scene original = make_builtin_scene("s4_unseen");
  const Scene reloaded = parse_scene_json(scene_to_json(original), "s4.json");
  for (int f : {0, 5, 11}) {
    const Camera a = original.orbit.camera_at(f, 12), b = reloaded.orbit.camera_at(f, 12);
    CHECK(std::memcmp(&a, &b, sizeof(Camera)) == 0);
  }
}

TEST(scene_json, save_and_load_through_files_and_the_scene_hook) {
  const Scene original = make_builtin_scene("s2_mirror_glass");
  const std::string path = temp_path("s2_round_trip.json");
  save_scene_json(original, path);
  CHECK(is_scene_file(path));
  const Scene via_hook = load_scene(path);
  CHECK(renders_identically(original, via_hook));
  // The exported file names itself, so the original name survives.
  CHECK(via_hook.name == "s2_mirror_glass");
}

TEST(scene_json, unnamed_scene_takes_the_file_name) {
  std::string text = kMinimal;
  text = replace_first(text, "\"name\": \"minimal\",", "");
  const std::string path = temp_path("my_room.json");
  std::ofstream(path) << text;
  CHECK(load_scene_json(path).name == "my_room");
}

// ----------------------------------------------------------------------------- meshes

TEST(scene_json, mesh_transform_and_winding) {
  SceneBuilder b("t");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  MeshData tri;
  tri.positions = {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(0, 1, 0)};
  tri.indices = {0, 1, 2};
  MeshTransform plain;
  plain.translate = Vec3(0, 0, 3);
  MeshTransform mirrored;
  mirrored.scale = Vec3(-1.f, 1.f, 1.f);
  const MeshAddResult r1 = add_mesh(b, tri, m, plain);
  const MeshAddResult r2 = add_mesh(b, tri, m, mirrored);
  CHECK(r1.added == 1 && r2.added == 1);
  const Scene s = b.build();
  // Counter-clockwise triangle in the xy plane faces +z; the mirrored copy must still face +z.
  const Vec3 n0 = cross(s.triangles[0].e1, s.triangles[0].e2);
  const Vec3 n1 = cross(s.triangles[1].e1, s.triangles[1].e2);
  CHECK(n0.z > 0.f);
  CHECK(n1.z > 0.f);
  CHECK_NEAR(s.triangles[0].v0.z, 3.0, 0);
}

TEST(scene_json, mesh_skips_degenerate_triangles_and_checks_indices) {
  SceneBuilder b("t");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  MeshData mesh;
  mesh.positions = {Vec3(0, 0, 0), Vec3(1, 0, 0), Vec3(2, 0, 0), Vec3(0, 1, 0)};
  mesh.indices = {0, 1, 2,   // collinear: degenerate
                  0, 1, 3};
  const MeshAddResult r = add_mesh(b, mesh, m);
  CHECK(r.added == 1 && r.degenerate == 1);
  mesh.indices = {0, 1, 9};
  bool threw = false;
  try {
    add_mesh(b, mesh, m);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  mesh.indices = {0, 1};
  threw = false;
  try {
    add_mesh(b, mesh, m);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

// ----------------------------------------------------------------------------- malformed files

TEST(scene_json, errors_name_the_file_the_position_and_the_json_path) {
  struct Case {
    std::string from, to, expect;
  };
  const std::vector<Case> cases = {
      {"\"radius\": 1", "\"radius\": -1", "$.spheres[0].radius: must be greater than 0"},
      {"\"radius\": 1", "\"radius\": \"big\"", "$.spheres[0].radius: expected a number, got a string"},
      {"\"radius\": 1", "\"radius\": 1, \"raduis\": 2", "$.spheres[0].raduis: unknown field"},
      {"\"center\": [0, 1, 0]", "\"center\": [0, 1]", "$.spheres[0].center: expected an array of 3 numbers"},
      {"\"material\": \"white\"}],\n  \"lights\"", "\"material\": \"whte\"}],\n  \"lights\"",
       "$.spheres[0].material: unknown material \"whte\""},
      {"\"material\": \"white\"}],\n  \"lights\"", "\"material\": 4}],\n  \"lights\"",
       "$.spheres[0].material: material index 4 is out of range"},
      {"\"albedo\": [0.7, 0.7, 0.7]", "\"albedo\": [0.7, 1.7, 0.7]", "$.materials[0].albedo[1]: reflectance must be in [0, 1]"},
      {"\"albedo\": [0.7, 0.7, 0.7]", "\"albedo\": [0.7, -0.1, 0.7]", "$.materials[0].albedo[1]: colour components must not be negative"},
      {"\"type\": \"diffuse\"", "\"type\": \"plastic\"", "$.materials[0].type: unknown material type \"plastic\""},
      {"\"emission\": [4, 4, 4]", "\"emission\": [4, 4]", "$.lights[0].emission: expected an array of 3 numbers"},
      {"\"vfov\": 40", "\"vfov\": 200", "$.camera.vfov: vertical field of view must be between 0 and 180"},
      {"\"look_at\": [0, 1, 0]", "\"look_at\": [0, 1, 4]", "$.camera.look_at: must differ from \"position\""},
      {"\"look_at\": [0, 1, 0]", "\"look_at\": [0, 9, 4]", "$.camera.up: must not be parallel"},
      {"\"look_at\": [0, 1, 0],", "", "$.camera: give \"look_at\""},
      {"\"camera\": {\"position\": [0, 1, 4], \"look_at\": [0, 1, 0], \"vfov\": 40},", "", "missing required field \"camera\""},
      {"\"name\": \"minimal\",", "\"name\": 3,", "$.name: expected a string"},
      {"\"name\": \"minimal\",", "\"name\": \"x\", \"colour\": 1,", "$.colour: unknown field"},
      {"\"name\": \"minimal\",", "\"version\": 2,", "$.version: unsupported scene version"},
      {"\"name\": \"minimal\",", "\"format\": \"other\",", "$.format: must be the string"},
      {"\"u\": [2, 0, 0], \"v\": [0, 0, 2]", "\"u\": [2, 0, 0], \"v\": [4, 0, 0]", "$.lights[0]: \"u\" and \"v\" must not be parallel"},
  };
  for (const Case& c : cases) {
    const std::string text = replace_first(kMinimal, c.from, c.to);
    CHECK_MSG(text != kMinimal, "test case did not modify the scene: " + c.from);
    const std::string err = load_error(text);
    CHECK_MSG(contains(err, c.expect), "expected \"" + c.expect + "\" in: " + err);
    CHECK_MSG(contains(err, "test.json:"), "error does not start with the file name: " + err);
  }
}

TEST(scene_json, error_positions_point_at_the_bad_value) {
  const std::string text = "{\n  \"camera\": {\"position\": [0, 1, 4], \"look_at\": [0, 1, 0]},\n"
                           "  \"materials\": [{\"name\": \"w\", \"type\": \"diffuse\", \"albedo\": [0.5, 0.5, 0.5]}],\n"
                           "  \"spheres\": [\n    {\"center\": [0, 0, 0], \"radius\": 0, \"material\": \"w\"}\n  ]\n}";
  const std::string err = load_error(text);
  CHECK_MSG(contains(err, "test.json:5:"), err);  // the radius value is on line 5
  CHECK_MSG(contains(err, "$.spheres[0].radius"), err);
}

TEST(scene_json, syntax_errors_report_file_line_and_column) {
  const std::string err = load_error("{\n  \"camera\": [1, 2,]\n}");
  CHECK_MSG(contains(err, "test.json:2:"), err);
}

TEST(scene_json, structural_errors_fail_cleanly) {
  CHECK(!load_error("[1, 2]").empty());
  CHECK(!load_error("{}").empty());
  CHECK(!load_error("null").empty());
  CHECK(!load_error("").empty());
  CHECK(contains(load_error(replace_first(
                     kMinimal, "\"spheres\": [{\"center\": [0, 1, 0], \"radius\": 1, \"material\": \"white\"}],",
                     "\"spheres\": 5,")),
                 "$.spheres: expected an array, got a number"));
  // Both plane forms, or neither, is an error; so is a non-unit normal with an offset.
  const std::string with_plane = replace_first(kMinimal, "\"lights\"",
                                               "\"planes\": [PLANE],\n  \"lights\"");
  CHECK(contains(load_error(replace_first(with_plane, "PLANE", "{\"normal\": [0, 1, 0], \"material\": \"white\"}")),
                 "exactly one of \"point\" and \"offset\""));
  CHECK(contains(load_error(replace_first(with_plane, "PLANE",
                                          "{\"normal\": [0, 2, 0], \"offset\": 1, \"material\": \"white\"}")),
                 "unit vector"));
  // Mesh problems.
  const std::string with_mesh = replace_first(kMinimal, "\"lights\"", "\"meshes\": [MESH],\n  \"lights\"");
  CHECK(contains(load_error(replace_first(with_mesh, "MESH", "{\"material\": \"white\"}")), "\"obj\" or inline"));
  CHECK(contains(load_error(replace_first(
                     with_mesh, "MESH",
                     "{\"vertices\": [[0,0,0],[1,0,0],[0,1,0]], \"triangles\": [[0,1,5]], \"material\": \"white\"}")),
                 "$.meshes[0].triangles[0][2]: vertex index out of range"));
  CHECK(contains(load_error(replace_first(
                     with_mesh, "MESH",
                     "{\"vertices\": [[0,0,0],[1,0,0],[0,1,0]], \"triangles\": [[0,1,2]], \"scale\": 0, \"material\": \"white\"}")),
                 "scale factors must not be zero"));
  // Duplicate material names.
  CHECK(contains(load_error(replace_first(
                     kMinimal, "\"materials\": [", "\"materials\": [{\"name\": \"white\", \"type\": \"mirror\"},")),
                 "duplicate material name"));
}

TEST(scene_json, missing_file_is_a_clean_error) {
  bool threw = false;
  try {
    load_scene_json("definitely/not/here.json");
  } catch (const std::runtime_error& e) {
    threw = contains(e.what(), "cannot open scene file");
  }
  CHECK(threw);
}

TEST(scene_json, unknown_builtin_name_still_lists_the_scenes) {
  bool threw = false;
  try {
    load_scene("no_such_scene");
  } catch (const std::runtime_error& e) {
    threw = contains(e.what(), "s1_cornell");
  }
  CHECK(threw);
}

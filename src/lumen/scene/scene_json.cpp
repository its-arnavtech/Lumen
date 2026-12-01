#include "lumen/scene/scene_json.h"

#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lumen/scene/json.h"
#include "lumen/scene/mesh.h"
#include "lumen/scene/obj.h"

namespace lumen {

namespace {

using json::Value;

// --------------------------------------------------------------------------- reading

class SceneReader {
 public:
  SceneReader(std::string source, std::string base_dir, std::string default_name)
      : source_(std::move(source)), base_dir_(std::move(base_dir)), default_name_(std::move(default_name)) {}

  Scene read(const Value& root) {
    if (!root.is_object()) fail("$", root, std::string("the scene must be a JSON object, got ") + json::type_name(root.type));
    check_keys(root, "$",
               {"format", "version", "name", "description", "environment", "camera", "orbit", "materials", "spheres",
                "planes", "triangles", "quads", "boxes", "meshes", "lights"});
    if (const Value* f = root.find("format")) {
      if (!f->is_string() || f->string != "lumen-scene")
        fail("$.format", *f, "must be the string \"lumen-scene\"");
    }
    if (const Value* v = root.find("version")) {
      if (!v->is_number() || v->number != 1.0) fail("$.version", *v, "unsupported scene version (this build reads version 1)");
    }
    std::string name = default_name_;
    if (const Value* n = root.find("name")) name = string_value(*n, "$.name");
    builder_ = std::make_unique<SceneBuilder>(name);

    read_materials(root);
    read_spheres(root);
    read_planes(root);
    read_triangles(root);
    read_quads(root);
    read_boxes(root);
    read_meshes(root);
    read_lights(root);

    if (const Value* e = root.find("environment")) builder_->set_environment(color(*e, "$.environment", false));
    const Value* cam = root.find("camera");
    if (!cam) fail("$", root, "missing required field \"camera\"");
    builder_->set_camera(read_camera(*cam));
    if (const Value* o = root.find("orbit")) builder_->set_orbit(read_orbit(*o));

    try {
      return builder_->build();
    } catch (const std::exception& e) {
      throw std::runtime_error(source_ + ": " + e.what());
    }
  }

 private:
  std::string source_;
  std::string base_dir_;
  std::string default_name_;
  std::unique_ptr<SceneBuilder> builder_;
  std::map<std::string, uint32_t> material_ids_;
  std::map<std::string, MeshData> obj_cache_;
  uint32_t material_count_ = 0;

  [[noreturn]] void fail(const std::string& path, const Value& at, const std::string& msg) const {
    std::ostringstream os;
    os << source_ << ":" << at.line << ":" << at.column << ": " << path << ": " << msg;
    throw std::runtime_error(os.str());
  }

  static std::string join(const std::string& path, const std::string& key) { return path + "." + key; }
  static std::string at(const std::string& path, size_t i) { return path + "[" + std::to_string(i) + "]"; }

  void check_keys(const Value& obj, const std::string& path, const std::vector<std::string>& allowed) const {
    for (const auto& kv : obj.object) {
      bool ok = false;
      for (const auto& a : allowed) ok = ok || a == kv.first;
      if (!ok) {
        std::string list;
        for (const auto& a : allowed) list += (list.empty() ? "" : ", ") + a;
        fail(join(path, kv.first), kv.second, "unknown field (allowed here: " + list + ")");
      }
    }
  }

  const Value& require(const Value& obj, const std::string& path, const char* key) const {
    const Value* v = obj.find(key);
    if (!v) fail(path, obj, std::string("missing required field \"") + key + "\"");
    return *v;
  }

  double number_value(const Value& v, const std::string& path) const {
    if (!v.is_number()) fail(path, v, std::string("expected a number, got ") + json::type_name(v.type));
    return v.number;
  }

  float float_value(const Value& v, const std::string& path) const { return static_cast<float>(number_value(v, path)); }

  std::string string_value(const Value& v, const std::string& path) const {
    if (!v.is_string()) fail(path, v, std::string("expected a string, got ") + json::type_name(v.type));
    return v.string;
  }

  Vec3 vec3(const Value& v, const std::string& path) const {
    if (!v.is_array() || v.array.size() != 3)
      fail(path, v, std::string("expected an array of 3 numbers, got ") +
                        (v.is_array() ? "an array of " + std::to_string(v.array.size()) : json::type_name(v.type)));
    return Vec3(float_value(v.array[0], at(path, 0)), float_value(v.array[1], at(path, 1)),
                float_value(v.array[2], at(path, 2)));
  }

  // RGB triple; reflectances must stay in [0, 1], radiance only needs to be non-negative.
  Vec3 color(const Value& v, const std::string& path, bool reflectance) const {
    const Vec3 c = vec3(v, path);
    for (int i = 0; i < 3; ++i) {
      const Value& comp = v.array[static_cast<size_t>(i)];
      if (c[i] < 0.f) fail(at(path, static_cast<size_t>(i)), comp, "colour components must not be negative");
      if (reflectance && c[i] > 1.f)
        fail(at(path, static_cast<size_t>(i)), comp, "reflectance must be in [0, 1] (a value above 1 would create energy)");
    }
    return c;
  }

  Vec3 required_vec(const Value& obj, const std::string& path, const char* key) const {
    return vec3(require(obj, path, key), join(path, key));
  }

  const Value& array_of_objects(const Value& root, const char* key, std::string& path) const {
    path = std::string("$.") + key;
    static const Value empty = [] {
      Value v;
      v.type = Value::Type::Array;
      return v;
    }();
    const Value* a = root.find(key);
    if (!a) return empty;
    if (!a->is_array()) fail(path, *a, std::string("expected an array, got ") + json::type_name(a->type));
    return *a;
  }

  const Value& element_object(const Value& e, const std::string& path) const {
    if (!e.is_object()) fail(path, e, std::string("expected an object, got ") + json::type_name(e.type));
    return e;
  }

  // ---- materials

  void read_materials(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "materials", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& m = element_object(arr.array[i], p);
      const std::string type = string_value(require(m, p, "type"), join(p, "type"));
      std::vector<std::string> allowed = {"name", "type"};
      Material mat;
      if (type == "diffuse") {
        allowed.insert(allowed.end(), {"albedo", "albedo2", "checker_scale"});
        check_keys(m, p, allowed);
        mat = make_diffuse(color(require(m, p, "albedo"), join(p, "albedo"), true));
        const Value* a2 = m.find("albedo2");
        const Value* cs = m.find("checker_scale");
        if ((a2 != nullptr) != (cs != nullptr))
          fail(p, m, "\"albedo2\" and \"checker_scale\" make a checker pattern and must be given together");
        if (a2) {
          mat.albedo2 = color(*a2, join(p, "albedo2"), true);
          mat.checker_scale = float_value(*cs, join(p, "checker_scale"));
          if (!(mat.checker_scale > 0.f)) fail(join(p, "checker_scale"), *cs, "must be greater than 0");
        }
      } else if (type == "mirror") {
        allowed.push_back("albedo");
        check_keys(m, p, allowed);
        mat = make_mirror(m.find("albedo") ? color(*m.find("albedo"), join(p, "albedo"), true) : Vec3(1.f));
      } else if (type == "glass") {
        allowed.insert(allowed.end(), {"albedo", "ior"});
        check_keys(m, p, allowed);
        float ior = 1.5f;
        if (const Value* v = m.find("ior")) {
          ior = float_value(*v, join(p, "ior"));
          if (!(ior >= 1.f && ior <= 3.f)) fail(join(p, "ior"), *v, "index of refraction must be between 1 and 3");
        }
        mat = make_glass(ior, m.find("albedo") ? color(*m.find("albedo"), join(p, "albedo"), true) : Vec3(1.f));
      } else if (type == "emissive") {
        allowed.push_back("emission");
        check_keys(m, p, allowed);
        mat = make_emissive(color(require(m, p, "emission"), join(p, "emission"), false));
      } else if (type == "glossy") {
        allowed.insert(allowed.end(), {"albedo", "roughness"});
        check_keys(m, p, allowed);
        const Value& r = require(m, p, "roughness");
        const float rough = float_value(r, join(p, "roughness"));
        if (!(rough >= 0.f && rough <= 1.f)) fail(join(p, "roughness"), r, "must be between 0 and 1");
        mat = make_glossy(color(require(m, p, "albedo"), join(p, "albedo"), true), rough);
      } else {
        fail(join(p, "type"), *m.find("type"),
             "unknown material type \"" + type + "\" (use diffuse, mirror, glass, emissive or glossy)");
      }
      if (const Value* n = m.find("name")) {
        const std::string name = string_value(*n, join(p, "name"));
        if (name.empty()) fail(join(p, "name"), *n, "must not be empty");
        if (material_ids_.count(name)) fail(join(p, "name"), *n, "duplicate material name \"" + name + "\"");
        material_ids_[name] = builder_->add_material(mat);
      } else {
        builder_->add_material(mat);
      }
      ++material_count_;
    }
  }

  uint32_t material_ref(const Value& obj, const std::string& path) const {
    const Value& v = require(obj, path, "material");
    const std::string p = join(path, "material");
    if (v.is_string()) {
      auto it = material_ids_.find(v.string);
      if (it == material_ids_.end()) fail(p, v, "unknown material \"" + v.string + "\" (define it in \"materials\")");
      return it->second;
    }
    if (v.is_number()) {
      const double d = v.number;
      if (d < 0 || d != std::floor(d) || d >= material_count_)
        fail(p, v, "material index " + json::format_float(static_cast<float>(d)) + " is out of range (" +
                       std::to_string(material_count_) + " materials defined)");
      return static_cast<uint32_t>(d);
    }
    fail(p, v, std::string("expected a material name or index, got ") + json::type_name(v.type));
  }

  // ---- geometry

  void read_spheres(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "spheres", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& s = element_object(arr.array[i], p);
      check_keys(s, p, {"center", "radius", "material"});
      const Vec3 c = required_vec(s, p, "center");
      const Value& r = require(s, p, "radius");
      const float radius = float_value(r, join(p, "radius"));
      if (!(radius > 0.f)) fail(join(p, "radius"), r, "must be greater than 0");
      builder_->add_sphere(c, radius, material_ref(s, p));
    }
  }

  void read_planes(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "planes", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& pl = element_object(arr.array[i], p);
      check_keys(pl, p, {"normal", "point", "offset", "material"});
      const Value& nv = require(pl, p, "normal");
      const Vec3 n = vec3(nv, join(p, "normal"));
      const float len = length(n);
      if (!(len > 0.f)) fail(join(p, "normal"), nv, "must not be the zero vector");
      const Value* pt = pl.find("point");
      const Value* off = pl.find("offset");
      if ((pt != nullptr) == (off != nullptr)) fail(p, pl, "give exactly one of \"point\" and \"offset\"");
      const uint32_t mat = material_ref(pl, p);
      if (pt) {
        builder_->add_plane(n, vec3(*pt, join(p, "point")), mat);
      } else {
        if (std::fabs(len - 1.f) > 1e-3f) fail(join(p, "normal"), nv, "must be a unit vector when \"offset\" is used");
        builder_->add_plane_offset(n, float_value(*off, join(p, "offset")), mat);
      }
    }
  }

  void read_triangles(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "triangles", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& t = element_object(arr.array[i], p);
      check_keys(t, p, {"vertices", "v0", "e1", "e2", "material"});
      const Value* verts = t.find("vertices");
      const bool has_edges = t.find("v0") || t.find("e1") || t.find("e2");
      if ((verts != nullptr) == has_edges) fail(p, t, "give either \"vertices\" or \"v0\", \"e1\" and \"e2\"");
      const uint32_t mat = material_ref(t, p);
      if (verts) {
        const std::string vp = join(p, "vertices");
        if (!verts->is_array() || verts->array.size() != 3) fail(vp, *verts, "expected an array of 3 points");
        builder_->add_triangle(vec3(verts->array[0], at(vp, 0)), vec3(verts->array[1], at(vp, 1)),
                               vec3(verts->array[2], at(vp, 2)), mat);
      } else {
        builder_->add_triangle_edges(required_vec(t, p, "v0"), required_vec(t, p, "e1"), required_vec(t, p, "e2"), mat);
      }
    }
  }

  void read_quads(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "quads", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& q = element_object(arr.array[i], p);
      check_keys(q, p, {"corner", "u", "v", "material"});
      const Vec3 corner = required_vec(q, p, "corner"), u = required_vec(q, p, "u"), v = required_vec(q, p, "v");
      if (!(length(cross(u, v)) > 0.f)) fail(p, q, "\"u\" and \"v\" must not be parallel");
      builder_->add_quad(corner, u, v, material_ref(q, p));
    }
  }

  void read_boxes(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "boxes", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& b = element_object(arr.array[i], p);
      check_keys(b, p, {"min", "max", "rotate_y", "material"});
      const Vec3 lo = required_vec(b, p, "min"), hi = required_vec(b, p, "max");
      if (!(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z)) fail(p, b, "\"min\" must be smaller than \"max\" on every axis");
      float rot = 0.f;
      if (const Value* r = b.find("rotate_y")) rot = float_value(*r, join(p, "rotate_y"));
      builder_->add_box(lo, hi, material_ref(b, p), rot);
    }
  }

  MeshTransform read_transform(const Value& m, const std::string& p) const {
    MeshTransform t;
    if (const Value* s = m.find("scale")) {
      if (s->is_number()) {
        t.scale = Vec3(float_value(*s, join(p, "scale")));
      } else {
        t.scale = vec3(*s, join(p, "scale"));
      }
      for (int k = 0; k < 3; ++k)
        if (t.scale[k] == 0.f) fail(join(p, "scale"), *s, "scale factors must not be zero");
    }
    if (const Value* r = m.find("rotate")) t.rotate_degrees = vec3(*r, join(p, "rotate"));
    if (const Value* tr = m.find("translate")) t.translate = vec3(*tr, join(p, "translate"));
    return t;
  }

  void read_meshes(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "meshes", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& m = element_object(arr.array[i], p);
      check_keys(m, p, {"obj", "vertices", "triangles", "material", "scale", "rotate", "translate"});
      const Value* obj = m.find("obj");
      const Value* verts = m.find("vertices");
      const Value* tris = m.find("triangles");
      if (obj && (verts || tris)) fail(p, m, "give either \"obj\" or inline \"vertices\" and \"triangles\", not both");
      if (!obj && !(verts && tris)) fail(p, m, "give either \"obj\" or inline \"vertices\" and \"triangles\"");
      const uint32_t mat = material_ref(m, p);
      const MeshTransform tf = read_transform(m, p);
      MeshData mesh;
      if (obj) {
        mesh = load_obj_reference(*obj, join(p, "obj"));
      } else {
        const std::string vp = join(p, "vertices"), tp = join(p, "triangles");
        if (!verts->is_array()) fail(vp, *verts, "expected an array of points");
        if (!tris->is_array()) fail(tp, *tris, "expected an array of [i, j, k] triples");
        for (size_t k = 0; k < verts->array.size(); ++k) mesh.positions.push_back(vec3(verts->array[k], at(vp, k)));
        for (size_t k = 0; k < tris->array.size(); ++k) {
          const Value& tri = tris->array[k];
          const std::string tpk = at(tp, k);
          if (!tri.is_array() || tri.array.size() != 3) fail(tpk, tri, "expected 3 vertex indices");
          for (size_t c = 0; c < 3; ++c) {
            const Value& idx = tri.array[c];
            const double d = number_value(idx, at(tpk, c));
            if (d < 0 || d != std::floor(d) || d >= static_cast<double>(mesh.positions.size()))
              fail(at(tpk, c), idx, "vertex index out of range (" + std::to_string(mesh.positions.size()) + " vertices)");
            mesh.indices.push_back(static_cast<uint32_t>(d));
          }
        }
      }
      add_mesh(*builder_, mesh, mat, tf);
    }
  }

  // OBJ files are read once per scene and reused when several meshes share one.
  MeshData load_obj_reference(const Value& v, const std::string& path) {
    const std::string rel = string_value(v, path);
    if (rel.empty()) fail(path, v, "the OBJ path must not be empty");
    const bool absolute = rel[0] == '/' || rel[0] == '\\' || (rel.size() > 1 && rel[1] == ':');
    const std::string full = (absolute || base_dir_.empty()) ? rel : base_dir_ + "/" + rel;
    auto it = obj_cache_.find(full);
    if (it != obj_cache_.end()) return it->second;
    try {
      MeshData mesh = load_obj(full);
      obj_cache_[full] = mesh;
      return mesh;
    } catch (const std::exception& e) {
      fail(path, v, e.what());
    }
  }

  void read_lights(const Value& root) {
    std::string path;
    const Value& arr = array_of_objects(root, "lights", path);
    for (size_t i = 0; i < arr.array.size(); ++i) {
      const std::string p = at(path, i);
      const Value& l = element_object(arr.array[i], p);
      check_keys(l, p, {"corner", "u", "v", "emission"});
      const Vec3 corner = required_vec(l, p, "corner"), u = required_vec(l, p, "u"), v = required_vec(l, p, "v");
      if (!(length(cross(u, v)) > 0.f)) fail(p, l, "\"u\" and \"v\" must not be parallel");
      const Vec3 e = color(require(l, p, "emission"), join(p, "emission"), false);
      builder_->add_quad_light(corner, u, v, e);
    }
  }

  // ---- camera and orbit

  Camera read_camera(const Value& c) const {
    const std::string p = "$.camera";
    if (!c.is_object()) fail(p, c, std::string("expected an object, got ") + json::type_name(c.type));
    const bool authoring = c.find("look_at") != nullptr;
    const bool raw = c.find("forward") != nullptr;
    if (authoring == raw) fail(p, c, "give \"look_at\" (with \"up\", \"vfov\") or the full basis (\"forward\", \"right\", \"camera_up\", \"tan_half_fov\")");
    Camera cam;
    if (authoring) {
      check_keys(c, p, {"position", "look_at", "up", "vfov", "aperture_radius", "focus_distance"});
      const Vec3 pos = required_vec(c, p, "position"), target = required_vec(c, p, "look_at");
      Vec3 up(0.f, 1.f, 0.f);
      if (const Value* u = c.find("up")) up = vec3(*u, join(p, "up"));
      float vfov = 40.f;
      if (const Value* f = c.find("vfov")) {
        vfov = float_value(*f, join(p, "vfov"));
        if (!(vfov > 0.f && vfov < 180.f)) fail(join(p, "vfov"), *f, "vertical field of view must be between 0 and 180 degrees");
      }
      const Vec3 dir = target - pos;
      if (!(length(dir) > 0.f)) fail(join(p, "look_at"), *c.find("look_at"), "must differ from \"position\"");
      if (!(length(cross(normalize(dir), up)) > 1e-6f))
        fail(join(p, "up"), c.find("up") ? *c.find("up") : c, "must not be parallel to the viewing direction");
      cam = Camera::look_at(pos, target, up, vfov);
    } else {
      check_keys(c, p, {"position", "forward", "right", "camera_up", "tan_half_fov", "aperture_radius", "focus_distance"});
      cam.position = required_vec(c, p, "position");
      cam.forward = required_vec(c, p, "forward");
      cam.right = required_vec(c, p, "right");
      cam.up = required_vec(c, p, "camera_up");
      const Value& t = require(c, p, "tan_half_fov");
      cam.tan_half_fov = float_value(t, join(p, "tan_half_fov"));
      if (!(cam.tan_half_fov > 0.f)) fail(join(p, "tan_half_fov"), t, "must be greater than 0");
      for (const char* key : {"forward", "right", "camera_up"}) {
        const Vec3 v = required_vec(c, p, key);
        if (std::fabs(length(v) - 1.f) > 1e-3f) fail(join(p, key), *c.find(key), "must be a unit vector");
      }
    }
    if (const Value* a = c.find("aperture_radius")) {
      cam.lens_radius = float_value(*a, join(p, "aperture_radius"));
      if (cam.lens_radius < 0.f) fail(join(p, "aperture_radius"), *a, "must not be negative");
    }
    if (const Value* f = c.find("focus_distance")) {
      cam.focus_distance = float_value(*f, join(p, "focus_distance"));
      if (!(cam.focus_distance > 0.f)) fail(join(p, "focus_distance"), *f, "must be greater than 0");
    }
    return cam;
  }

  OrbitSpec read_orbit(const Value& o) const {
    const std::string p = "$.orbit";
    if (!o.is_object()) fail(p, o, std::string("expected an object, got ") + json::type_name(o.type));
    check_keys(o, p, {"target", "radius", "height", "start_degrees", "sweep_degrees", "vfov_degrees"});
    OrbitSpec s;
    if (const Value* v = o.find("target")) s.target = vec3(*v, join(p, "target"));
    if (const Value* v = o.find("radius")) {
      s.radius = float_value(*v, join(p, "radius"));
      if (!(s.radius > 0.f)) fail(join(p, "radius"), *v, "must be greater than 0");
    }
    if (const Value* v = o.find("height")) s.height = float_value(*v, join(p, "height"));
    if (const Value* v = o.find("start_degrees")) s.start_degrees = float_value(*v, join(p, "start_degrees"));
    if (const Value* v = o.find("sweep_degrees")) {
      s.sweep_degrees = float_value(*v, join(p, "sweep_degrees"));
      if (!(s.sweep_degrees > 0.f && s.sweep_degrees <= 360.f)) fail(join(p, "sweep_degrees"), *v, "must be in (0, 360]");
    }
    if (const Value* v = o.find("vfov_degrees")) {
      s.vfov_degrees = float_value(*v, join(p, "vfov_degrees"));
      if (!(s.vfov_degrees > 0.f && s.vfov_degrees < 180.f)) fail(join(p, "vfov_degrees"), *v, "must be between 0 and 180");
    }
    return s;
  }
};

// --------------------------------------------------------------------------- writing

std::string vec(const Vec3& v) {
  return "[" + json::format_float(v.x) + ", " + json::format_float(v.y) + ", " + json::format_float(v.z) + "]";
}

std::string material_json(const Material& m, size_t index) {
  std::ostringstream os;
  os << "{\"name\": " << json::quote("m" + std::to_string(index)) << ", ";
  switch (m.type) {
    case kMatDiffuse:
      os << "\"type\": \"diffuse\", \"albedo\": " << vec(m.albedo);
      if (m.checker_scale > 0.f)
        os << ", \"albedo2\": " << vec(m.albedo2) << ", \"checker_scale\": " << json::format_float(m.checker_scale);
      break;
    case kMatMirror: os << "\"type\": \"mirror\", \"albedo\": " << vec(m.albedo); break;
    case kMatGlass:
      os << "\"type\": \"glass\", \"albedo\": " << vec(m.albedo) << ", \"ior\": " << json::format_float(m.ior);
      break;
    case kMatEmissive: os << "\"type\": \"emissive\", \"emission\": " << vec(m.emission); break;
    case kMatGlossy:
      os << "\"type\": \"glossy\", \"albedo\": " << vec(m.albedo) << ", \"roughness\": " << json::format_float(m.roughness);
      break;
    default: throw std::runtime_error("cannot export material type " + std::to_string(m.type));
  }
  os << "}";
  return os.str();
}

std::string mat_ref(uint32_t m) { return json::quote("m" + std::to_string(m)); }

void write_array(std::ostringstream& os, const char* key, const std::vector<std::string>& items, bool& first_section) {
  if (items.empty()) return;
  os << (first_section ? "" : ",\n") << "  " << json::quote(key) << ": [\n";
  for (size_t i = 0; i < items.size(); ++i) os << "    " << items[i] << (i + 1 < items.size() ? ",\n" : "\n");
  os << "  ]";
  first_section = false;
}

}  // namespace

namespace {

Scene parse_impl(const std::string& text, const std::string& source, const std::string& base_dir,
                 const std::string& default_name) {
  Value root;
  try {
    root = json::parse(text);
  } catch (const json::ParseError& e) {
    throw std::runtime_error(source + ":" + e.what());
  }
  SceneReader reader(source, base_dir, default_name);
  return reader.read(root);
}

}  // namespace

Scene parse_scene_json(const std::string& text, const std::string& source, const std::string& base_dir) {
  return parse_impl(text, source, base_dir, "scene");
}

Scene load_scene_json(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open scene file " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string base;
  const size_t slash = path.find_last_of("/\\");
  if (slash != std::string::npos) base = path.substr(0, slash);
  // A scene without an explicit "name" takes its file's name.
  const size_t start = slash == std::string::npos ? 0 : slash + 1;
  const size_t dot = path.find_last_of('.');
  const std::string stem = path.substr(start, (dot == std::string::npos || dot < start ? path.size() : dot) - start);
  return parse_impl(ss.str(), path, base, stem);
}

std::string scene_to_json(const Scene& scene) {
  std::ostringstream os;
  os << "{\n  \"format\": \"lumen-scene\",\n  \"version\": 1,\n  \"name\": " << json::quote(scene.name) << ",\n";
  os << "  \"environment\": " << vec(scene.environment) << ",\n";
  const Camera& c = scene.camera;
  os << "  \"camera\": {\"position\": " << vec(c.position) << ", \"forward\": " << vec(c.forward)
     << ", \"right\": " << vec(c.right) << ", \"camera_up\": " << vec(c.up)
     << ", \"tan_half_fov\": " << json::format_float(c.tan_half_fov)
     << ", \"aperture_radius\": " << json::format_float(c.lens_radius)
     << ", \"focus_distance\": " << json::format_float(c.focus_distance) << "},\n";
  const OrbitSpec& o = scene.orbit;
  os << "  \"orbit\": {\"target\": " << vec(o.target) << ", \"radius\": " << json::format_float(o.radius)
     << ", \"height\": " << json::format_float(o.height) << ", \"start_degrees\": " << json::format_float(o.start_degrees)
     << ", \"sweep_degrees\": " << json::format_float(o.sweep_degrees)
     << ", \"vfov_degrees\": " << json::format_float(o.vfov_degrees) << "}";

  bool first = false;  // a section already precedes the arrays
  std::vector<std::string> items;
  for (size_t i = 0; i < scene.materials.size(); ++i) items.push_back(material_json(scene.materials[i], i));
  write_array(os, "materials", items, first);

  items.clear();
  for (const Sphere& s : scene.spheres)
    items.push_back("{\"center\": " + vec(s.center) + ", \"radius\": " + json::format_float(s.radius) +
                    ", \"material\": " + mat_ref(s.material) + "}");
  write_array(os, "spheres", items, first);

  items.clear();
  for (const Plane& p : scene.planes)
    items.push_back("{\"normal\": " + vec(p.normal) + ", \"offset\": " + json::format_float(p.offset) +
                    ", \"material\": " + mat_ref(p.material) + "}");
  write_array(os, "planes", items, first);

  // Authoring order: triangle_ids[i] is the authoring index of triangles[i] once a BVH exists.
  std::vector<size_t> order(scene.triangles.size());
  if (scene.triangle_ids.size() == scene.triangles.size()) {
    for (size_t i = 0; i < order.size(); ++i) order[scene.triangle_ids[i]] = i;
  } else {
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  }
  items.clear();
  items.reserve(order.size());
  for (size_t k = 0; k < order.size(); ++k) {
    const Triangle& t = scene.triangles[order[k]];
    items.push_back("{\"v0\": " + vec(t.v0) + ", \"e1\": " + vec(t.e1) + ", \"e2\": " + vec(t.e2) +
                    ", \"material\": " + mat_ref(t.material) + "}");
  }
  write_array(os, "triangles", items, first);

  items.clear();
  for (const QuadLight& l : scene.lights)
    items.push_back("{\"corner\": " + vec(l.corner) + ", \"u\": " + vec(l.edge_u) + ", \"v\": " + vec(l.edge_v) +
                    ", \"emission\": " + vec(l.emission) + "}");
  write_array(os, "lights", items, first);
  os << "\n}\n";
  return os.str();
}

void save_scene_json(const Scene& scene, const std::string& path) {
  const std::string text = scene_to_json(scene);
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write scene file " + path);
  f << text;
  if (!f) throw std::runtime_error("error writing scene file " + path);
}

}  // namespace lumen

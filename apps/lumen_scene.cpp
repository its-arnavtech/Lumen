// lumen_scene: check, inspect and export scene files (FR-1).
//
//   lumen_scene validate FILE.json...            load each file; exit code 1 if any is invalid
//   lumen_scene info NAME|FILE.json              primitive counts, bounds, camera, BVH statistics
//   lumen_scene export NAME|FILE.json --out OUT.json [--triangles N --scene-seed K]
//                                                write any built-in or loaded scene as JSON
//
// Format reference: docs/SCENE_FORMAT.md.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>

#include "cli.h"
#include "lumen/scene/loader.h"
#include "lumen/scene/scene_json.h"

using namespace lumen;

namespace {

void usage() {
  std::printf("usage: lumen_scene validate FILE.json...\n"
              "       lumen_scene info NAME|FILE.json [--triangles N --scene-seed K]\n"
              "       lumen_scene export NAME|FILE.json --out OUT.json [--triangles N --scene-seed K]\n");
}

BuiltinOptions builtin_options(const lumen_cli::Args& a) {
  BuiltinOptions bo;
  bo.triangles = static_cast<uint32_t>(a.integer("triangles", 1000));
  bo.seed = static_cast<uint32_t>(a.integer("scene-seed", 1));
  return bo;
}

int validate(const lumen_cli::Args& a) {
  const auto& files = a.positional();
  if (files.size() < 2) {
    usage();
    return 1;
  }
  int bad = 0;
  for (size_t i = 1; i < files.size(); ++i) {
    try {
      const Scene s = load_scene(files[i]);
      std::printf("ok   %s  (%s: %zu materials, %zu spheres, %zu planes, %zu triangles, %zu lights)\n", files[i].c_str(),
                  s.name.c_str(), s.materials.size(), s.spheres.size(), s.planes.size(), s.triangles.size(),
                  s.lights.size());
    } catch (const std::exception& e) {
      ++bad;
      std::printf("FAIL %s\n     %s\n", files[i].c_str(), e.what());
    }
  }
  return bad ? 1 : 0;
}

int info(const lumen_cli::Args& a) {
  if (a.positional().size() != 2) {
    usage();
    return 1;
  }
  Scene s = load_scene(a.positional()[1], builtin_options(a));
  std::printf("scene        %s\n", s.name.c_str());
  std::printf("materials    %zu\nspheres      %zu\nplanes       %zu\ntriangles    %zu\nlights       %zu\n", s.materials.size(),
              s.spheres.size(), s.planes.size(), s.triangles.size(), s.lights.size());
  std::printf("environment  %.3f %.3f %.3f\n", s.environment.x, s.environment.y, s.environment.z);
  if (!s.spheres.empty() || !s.triangles.empty()) {
    Vec3 lo(1e30f), hi(-1e30f);
    auto grow = [&](const Vec3& p) {
      lo = vmin(lo, p);
      hi = vmax(hi, p);
    };
    for (const Sphere& sp : s.spheres) {
      grow(sp.center - Vec3(sp.radius));
      grow(sp.center + Vec3(sp.radius));
    }
    for (const Triangle& t : s.triangles) {
      grow(t.v0);
      grow(t.v0 + t.e1);
      grow(t.v0 + t.e2);
    }
    std::printf("bounds       (%.3f, %.3f, %.3f) to (%.3f, %.3f, %.3f)  (spheres and triangles; planes are infinite)\n",
                lo.x, lo.y, lo.z, hi.x, hi.y, hi.z);
  }
  const Camera& c = s.camera;
  std::printf("camera       position (%.3f, %.3f, %.3f), forward (%.3f, %.3f, %.3f), vfov %.1f deg\n", c.position.x,
              c.position.y, c.position.z, c.forward.x, c.forward.y, c.forward.z,
              2.0 * std::atan(static_cast<double>(c.tan_half_fov)) * 180.0 / 3.14159265358979323846);
  std::printf("orbit        target (%.3f, %.3f, %.3f), radius %.3f, height %.3f, start %.1f, sweep %.1f deg\n",
              s.orbit.target.x, s.orbit.target.y, s.orbit.target.z, s.orbit.radius, s.orbit.height,
              s.orbit.start_degrees, s.orbit.sweep_degrees);
  if (!s.triangles.empty()) {
    s.build_bvh();
    const BvhStats& b = s.bvh_stats;
    std::printf("bvh          %u nodes, %u leaves, depth %u, max leaf %u, SAH cost %.1f, built in %.1f ms, %.2f MB\n",
                b.nodes, b.leaves, b.max_depth, b.max_leaf_size, b.sah_cost, b.build_ms, b.bytes / 1e6);
  }
  return 0;
}

int export_scene(const lumen_cli::Args& a) {
  if (a.positional().size() != 2 || !a.has("out")) {
    usage();
    return 1;
  }
  const Scene s = load_scene(a.positional()[1], builtin_options(a));
  save_scene_json(s, a.str("out"));
  std::printf("wrote %s (%s: %zu triangles, %zu spheres)\n", a.str("out").c_str(), s.name.c_str(), s.triangles.size(),
              s.spheres.size());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    lumen_cli::Args a(argc, argv, {"help"});
    if (a.has("help") || a.positional().empty()) {
      usage();
      return a.has("help") ? 0 : 1;
    }
    const std::string& cmd = a.positional()[0];
    if (cmd == "validate") return validate(a);
    if (cmd == "info") return info(a);
    if (cmd == "export") return export_scene(a);
    usage();
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}

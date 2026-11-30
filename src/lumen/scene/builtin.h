// Procedural PoC scenes S0-S4 (PoC §5).
//
// These live in code so the week-2 experiments do not wait on the JSON scene
// loader (#9); the scene library issue (#18) exports them to JSON.
#pragma once

#include <string>
#include <vector>

#include "lumen/scene/scene.h"

namespace lumen {

struct BuiltinOptions {
  uint32_t triangles = 1000;  // S3 triangle count
  uint32_t seed = 1;          // S3 layout seed
};

// Names accepted by make_builtin_scene: the PoC scenes in order, then the demo.
std::vector<std::string> builtin_scene_names();

bool is_builtin_scene(const std::string& name);

// Throws std::runtime_error for an unknown name.
Scene make_builtin_scene(const std::string& name, const BuiltinOptions& opts = {});

// Individual scenes.
Scene make_s0_furnace();
Scene make_s1_cornell();
Scene make_s2_mirror_glass();
Scene make_s3_triangles(uint32_t count, uint32_t seed);
Scene make_s4_unseen();
// Final demo (G5, #40): mirror ball, glass ball, coloured objects, glossy gold sphere.
Scene make_demo();

// Fixed probe rays for the S3 box (PoC E4): half start on a sphere of radius 3
// and aim at random points inside [-1, 1]^3, half start inside the box.
std::vector<Ray> make_s3_probe_rays(uint32_t count, uint32_t seed);

}  // namespace lumen

// JSON scene files (FR-1): load into a lumen::Scene through SceneBuilder, and
// export any Scene back to JSON. The format is documented in
// docs/SCENE_FORMAT.md.
#pragma once

#include <string>

#include "lumen/scene/scene.h"

namespace lumen {

// Loads a scene file. Relative OBJ paths resolve against the file's folder.
// Throws std::runtime_error; the message starts with "<file>:<line>:<column>:
// <json path>: " and names the offending field (for example
// "room.json:14:22: $.spheres[2].radius: must be greater than 0").
Scene load_scene_json(const std::string& path);

// Same from memory. `source` labels error messages (a file name or "<string>");
// `base_dir` is where relative OBJ paths resolve ("" = the working directory).
Scene parse_scene_json(const std::string& text, const std::string& source = "<string>",
                       const std::string& base_dir = "");

// Exports a scene. The output reloads to a scene that renders bit for bit like
// the original: floats are written with 9 significant digits, triangles keep
// their stored edges, planes their offset, the camera its full basis. If the
// scene has a BVH the triangles are written in authoring order.
std::string scene_to_json(const Scene& scene);

// scene_to_json() to a file. Throws std::runtime_error on I/O failure.
void save_scene_json(const Scene& scene, const std::string& path);

}  // namespace lumen

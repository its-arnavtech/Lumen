// Resolves a scene argument used by every app and by the dataset driver.
#pragma once

#include <string>

#include "lumen/scene/builtin.h"

namespace lumen {

// A built-in scene name (lumen_render --list-scenes) or a path to a .json scene
// file. JSON files are handled by the scene loader (#9); until it is merged a
// .json path raises a clear error. This is the single hook the loader plugs into.
Scene load_scene(const std::string& name_or_path, const BuiltinOptions& opts = {});

bool is_scene_file(const std::string& name_or_path);

}  // namespace lumen

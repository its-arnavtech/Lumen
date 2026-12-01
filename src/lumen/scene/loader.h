// Resolves a scene argument used by every app and by the dataset driver.
#pragma once

#include <string>

#include "lumen/scene/builtin.h"

namespace lumen {

// A built-in scene name (lumen_render --list-scenes) or a path to a .json scene
// file (docs/SCENE_FORMAT.md). Throws std::runtime_error with a message that
// names the file and the bad field.
Scene load_scene(const std::string& name_or_path, const BuiltinOptions& opts = {});

bool is_scene_file(const std::string& name_or_path);

}  // namespace lumen

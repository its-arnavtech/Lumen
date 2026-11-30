#include "lumen/scene/loader.h"

#include <stdexcept>

namespace lumen {

bool is_scene_file(const std::string& s) { return s.size() > 5 && s.compare(s.size() - 5, 5, ".json") == 0; }

Scene load_scene(const std::string& name_or_path, const BuiltinOptions& opts) {
  if (is_scene_file(name_or_path))
    throw std::runtime_error("cannot load " + name_or_path +
                             ": JSON scene files need the scene loader (issue #9), which is not merged yet");
  return make_builtin_scene(name_or_path, opts);
}

}  // namespace lumen

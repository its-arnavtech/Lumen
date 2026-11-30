#include "lumen/scene/loader.h"

#include "lumen/scene/scene_json.h"

namespace lumen {

bool is_scene_file(const std::string& s) { return s.size() > 5 && s.compare(s.size() - 5, 5, ".json") == 0; }

Scene load_scene(const std::string& name_or_path, const BuiltinOptions& opts) {
  if (is_scene_file(name_or_path)) return load_scene_json(name_or_path);
  return make_builtin_scene(name_or_path, opts);
}

}  // namespace lumen

#pragma once

namespace lumen {

// Semantic version of the renderer and the build configuration it was compiled with.
const char* version_string();
bool built_with_cuda();

}  // namespace lumen

#include "lumen/version.h"

namespace lumen {

const char* version_string() { return "0.1.0"; }

bool built_with_cuda() {
#if defined(LUMEN_HAS_CUDA)
  return true;
#else
  return false;
#endif
}

}  // namespace lumen

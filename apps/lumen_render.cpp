// lumen_render: command-line front end for the Lumen renderer.
// The rendering back ends are added by the shared-core and GPU issues; this
// bootstrap version only reports the build configuration.
#include <cstdio>
#include <cstring>

#include "lumen/version.h"

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--version") == 0) {
      std::printf("lumen %s (cuda: %s)\n", lumen::version_string(), lumen::built_with_cuda() ? "yes" : "no");
      return 0;
    }
  }
  std::printf("lumen %s\nusage: lumen_render --version\n", lumen::version_string());
  return 0;
}

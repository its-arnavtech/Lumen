#include <cstring>

#include "lumen/version.h"
#include "test_framework.h"

TEST(smoke, version_string) {
  CHECK(lumen::version_string() != nullptr);
  CHECK(std::strlen(lumen::version_string()) > 0);
}

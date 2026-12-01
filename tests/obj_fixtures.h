// OBJ text generated for tests (shared by the CPU and GPU test targets).
#pragma once

#include <cmath>
#include <string>

namespace lumen_test {

// UV sphere (poles plus rings) written as an OBJ: caps are triangles, bands are quads.
inline std::string sphere_obj(int stacks, int slices, float radius) {
  std::string s;
  auto num = [](float v) { return std::to_string(v); };
  s += "v 0 " + num(radius) + " 0\n";
  for (int i = 1; i < stacks; ++i) {
    const float phi = 3.14159265f * i / stacks;
    for (int j = 0; j < slices; ++j) {
      const float th = 2.f * 3.14159265f * j / slices;
      s += "v " + num(radius * std::sin(phi) * std::cos(th)) + " " + num(radius * std::cos(phi)) + " " +
           num(radius * std::sin(phi) * std::sin(th)) + "\n";
    }
  }
  s += "v 0 " + num(-radius) + " 0\n";
  const int bottom = 1 + (stacks - 1) * slices + 1;
  for (int j = 0; j < slices; ++j) {  // top fan, counter-clockwise from outside
    const int a = 2 + j, b = 2 + (j + 1) % slices;
    s += "f 1 " + std::to_string(b) + " " + std::to_string(a) + "\n";
  }
  for (int i = 0; i + 2 < stacks; ++i)
    for (int j = 0; j < slices; ++j) {
      const int a = 2 + i * slices + j, b = 2 + i * slices + (j + 1) % slices;
      const int c = a + slices, d = b + slices;
      s += "f " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(d) + " " + std::to_string(c) + "\n";
    }
  for (int j = 0; j < slices; ++j) {
    const int a = 2 + (stacks - 2) * slices + j, b = 2 + (stacks - 2) * slices + (j + 1) % slices;
    s += "f " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(bottom) + "\n";
  }
  return s;
}

}  // namespace lumen_test

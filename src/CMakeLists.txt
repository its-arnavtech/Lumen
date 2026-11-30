# Header-only shared core: compiled as plain C++ on the host and as
# __host__ __device__ code by nvcc (PDD decision D2).
add_library(lumen_core INTERFACE)
target_include_directories(lumen_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(lumen_core INTERFACE lumen_options)

# Host-side library: scene building, BVH construction, image I/O, host renderer.
add_library(lumen STATIC
  lumen/version.cpp
  lumen/scene/scene.cpp
  lumen/scene/builtin.cpp
  lumen/render/host_render.cpp
  lumen/io/png.cpp
)
target_link_libraries(lumen PUBLIC lumen_core)

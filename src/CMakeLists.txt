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
  lumen/scene/loader.cpp
  lumen/bvh/bvh.cpp
  lumen/render/host_render.cpp
  lumen/io/png.cpp
  lumen/io/exr.cpp
)
target_link_libraries(lumen PUBLIC lumen_core)

# CUDA back end (FR-4): same shared core, compiled by nvcc.
if(LUMEN_HAS_CUDA)
  option(LUMEN_CUDA_FMAD "Allow nvcc to contract multiply-add into FMA (faster; host/device results differ in the last bits)" ON)
  option(LUMEN_CUDA_FAST_MATH "Compile the CUDA back end with -use_fast_math" OFF)
  add_library(lumen_gpu STATIC
    lumen/gpu/gpu_render.cu
    lumen/gpu/gpu_kernels_tuned.cu
    lumen/gpu/gpu_kernels_simple.cu
  )
  target_link_libraries(lumen_gpu PUBLIC lumen CUDA::cudart_static)
  target_compile_options(lumen_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<BOOL:${LUMEN_CUDA_FMAD}>>>:--fmad=false>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${LUMEN_CUDA_FAST_MATH}>>:-use_fast_math>)
endif()

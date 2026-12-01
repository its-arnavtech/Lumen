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
  lumen/scene/json.cpp
  lumen/scene/mesh.cpp
  lumen/scene/obj.cpp
  lumen/scene/scene_json.cpp
  lumen/bvh/bvh.cpp
  lumen/render/host_render.cpp
  lumen/render/cpu_render.cpp
  lumen/io/png.cpp
  lumen/io/exr.cpp
  lumen/denoise/weights.cpp
  lumen/denoise/denoise_cpu.cpp
)
target_link_libraries(lumen PUBLIC lumen_core)

# Multithreaded CPU back end (FR-3): OpenMP when available, std::thread otherwise.
option(LUMEN_OPENMP "Use OpenMP for the CPU back end (falls back to std::thread when not found)" ON)
if(LUMEN_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(lumen PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "Lumen: CPU back end uses OpenMP")
else()
  find_package(Threads REQUIRED)
  target_link_libraries(lumen PUBLIC Threads::Threads)
  message(STATUS "Lumen: CPU back end uses std::thread")
endif()

# CUDA back end (FR-4): same shared core, compiled by nvcc.
if(LUMEN_HAS_CUDA_EMU)
  # Checking build: the same sources as plain C++ against a CPU emulation of
  # the CUDA runtime (src/lumen/gpu/emu/README.md). No GPU involved.
  lumen_cuda_emu_rewrite(LUMEN_GPU_EMU_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}
    lumen/gpu/gpu_render.cu
    lumen/gpu/gpu_kernels_tuned.cu
    lumen/gpu/gpu_kernels_simple.cu
    lumen/gpu/kernels.cuh)
  add_library(lumen_gpu STATIC ${LUMEN_GPU_EMU_SOURCES})
  target_include_directories(lumen_gpu PUBLIC ${LUMEN_CUDA_EMU_GEN} ${LUMEN_CUDA_EMU_DIR})
  target_link_libraries(lumen_gpu PUBLIC lumen)
  # nvcc does not diagnose the anonymous-namespace member types in GpuRenderer::Impl; gcc does.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(lumen_gpu PRIVATE -Wno-subobject-linkage)
  endif()
elseif(LUMEN_HAS_CUDA)
  option(LUMEN_CUDA_FMAD "Allow nvcc to contract multiply-add into FMA (faster; host/device results differ in the last bits)" ON)
  option(LUMEN_CUDA_FAST_MATH "Compile the CUDA back end with -use_fast_math" OFF)
  add_library(lumen_gpu STATIC
    lumen/gpu/gpu_render.cu
    lumen/gpu/gpu_kernels_tuned.cu
    lumen/gpu/gpu_kernels_simple.cu
    lumen/gpu/denoise_gpu.cu
  )
  target_link_libraries(lumen_gpu PUBLIC lumen CUDA::cudart_static)
  # The tensor-core denoiser needs real hardware (WMMA, shared memory): not in the emulation build.
  target_compile_definitions(lumen_gpu PUBLIC LUMEN_HAS_GPU_DENOISER=1)
  target_compile_options(lumen_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<BOOL:${LUMEN_CUDA_FMAD}>>>:--fmad=false>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${LUMEN_CUDA_FAST_MATH}>>:-use_fast_math>)
endif()

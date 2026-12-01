cmake_minimum_required(VERSION 3.24)

# Default to an optimized build for single-config generators. This has to be
# set before project(): some toolchains (MSVC) otherwise initialize it to Debug.
if(NOT DEFINED CMAKE_BUILD_TYPE AND NOT DEFINED ENV{CMAKE_BUILD_TYPE})
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo, MinSizeRel)")
endif()

project(Lumen
  VERSION 0.1.0
  DESCRIPTION "GPU Monte Carlo path tracer with a learned denoiser"
  LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
# LUMEN_CUDA: AUTO builds the CUDA back end when a CUDA compiler is found,
# ON requires it, OFF skips it. CPU-only machines always get a working build.
set(LUMEN_CUDA "AUTO" CACHE STRING "Build the CUDA back end (AUTO, ON, OFF)")
set_property(CACHE LUMEN_CUDA PROPERTY STRINGS AUTO ON OFF)
option(LUMEN_BUILD_TESTS "Build the unit tests" ON)
# LUMEN_CUDA_EMU: when no CUDA compiler is used, compile the CUDA back end as
# plain C++ against a CPU emulation of the CUDA runtime (src/lumen/gpu/emu).
# For checking the GPU code on machines and CI runners without a GPU; the
# "device" is host threads and is never a source of timings.
option(LUMEN_CUDA_EMU "Build the CUDA back end against the CPU emulation (checking only, no GPU needed)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# CUDA detection
# ---------------------------------------------------------------------------
set(LUMEN_HAS_CUDA OFF)
set(LUMEN_HAS_CUDA_EMU OFF)
if(LUMEN_CUDA_EMU)
  if(LUMEN_CUDA STREQUAL "ON")
    message(FATAL_ERROR "Lumen: LUMEN_CUDA_EMU and LUMEN_CUDA=ON are mutually exclusive (use LUMEN_CUDA=OFF or AUTO)")
  endif()
  set(LUMEN_HAS_CUDA ON)
  set(LUMEN_HAS_CUDA_EMU ON)
  message(STATUS "Lumen: CUDA back end built against the CPU emulation (no GPU is used; do not benchmark)")
elseif(NOT LUMEN_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      # sm_89 = Ada (RTX 4070 Ti SUPER target, RTX 40-series laptops).
      set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    set(LUMEN_HAS_CUDA ON)
    message(STATUS "Lumen: CUDA back end enabled (${CMAKE_CUDA_COMPILER_VERSION}, arch ${CMAKE_CUDA_ARCHITECTURES})")
  elseif(LUMEN_CUDA STREQUAL "ON")
    message(FATAL_ERROR "Lumen: LUMEN_CUDA=ON but no CUDA compiler was found")
  else()
    message(STATUS "Lumen: no CUDA compiler found, building the CPU-only targets (GPU back end skipped)")
  endif()
endif()

# ---------------------------------------------------------------------------
# Common compile settings
# ---------------------------------------------------------------------------
add_library(lumen_options INTERFACE)
if(MSVC)
  target_compile_options(lumen_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:/W3 /permissive- /utf-8 /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc>)
  target_compile_definitions(lumen_options INTERFACE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  # -ffp-contract=off: the host reference and the CPU back end inline the same
  # integrator into different functions; GCC -O3 on an FMA-capable default
  # target fused multiply-adds differently in each, breaking their bit-identity
  # (ubuntu CI, GCC 15). MSVC /fp:precise does not contract by default.
  target_compile_options(lumen_options INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -ffp-contract=off>)
endif()
if(LUMEN_HAS_CUDA)
  target_compile_definitions(lumen_options INTERFACE LUMEN_HAS_CUDA=1)
endif()
if(LUMEN_HAS_CUDA_EMU)
  target_compile_definitions(lumen_options INTERFACE LUMEN_HAS_CUDA_EMU=1)
endif()

if(LUMEN_HAS_CUDA_EMU)
  include(src/lumen/gpu/emu/cuda_emu.cmake)  # lumen_cuda_emu_rewrite(), used by src/ and tests/
endif()

enable_testing()

add_subdirectory(src)
add_subdirectory(apps)
if(LUMEN_BUILD_TESTS)
  add_subdirectory(tests)
endif()

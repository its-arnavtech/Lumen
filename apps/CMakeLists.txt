add_executable(lumen_render lumen_render.cpp)
target_link_libraries(lumen_render PRIVATE lumen)
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_render PRIVATE lumen_gpu)
endif()

add_executable(lumen_exr lumen_exr.cpp)
target_link_libraries(lumen_exr PRIVATE lumen)

add_executable(lumen_compare lumen_compare.cpp)
target_link_libraries(lumen_compare PRIVATE lumen)

add_executable(lumen_bench lumen_bench.cpp)
target_link_libraries(lumen_bench PRIVATE lumen)
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_bench PRIVATE lumen_gpu)
endif()

add_executable(lumen_dataset lumen_dataset.cpp)
target_link_libraries(lumen_dataset PRIVATE lumen)
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_dataset PRIVATE lumen_gpu)
endif()

add_executable(lumen_scene lumen_scene.cpp)
target_link_libraries(lumen_scene PRIVATE lumen)

add_executable(lumen_denoise lumen_denoise.cpp)
target_link_libraries(lumen_denoise PRIVATE lumen)
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_denoise PRIVATE lumen_gpu)
endif()

# Interactive viewer with in-process denoising (Windows: Win32 + GDI; needs the CUDA denoiser).
if(WIN32 AND LUMEN_HAS_CUDA AND NOT LUMEN_HAS_CUDA_EMU)
  add_executable(lumen_live lumen_live.cpp)
  target_link_libraries(lumen_live PRIVATE lumen lumen_gpu)
endif()

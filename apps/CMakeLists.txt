add_executable(lumen_render lumen_render.cpp)
target_link_libraries(lumen_render PRIVATE lumen)
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_render PRIVATE lumen_gpu)
endif()

add_executable(lumen_exr lumen_exr.cpp)
target_link_libraries(lumen_exr PRIVATE lumen)

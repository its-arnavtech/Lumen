add_executable(lumen_tests
  test_main.cpp
  test_smoke.cpp
  test_core.cpp
  test_integrator.cpp
  test_bvh.cpp
)
target_link_libraries(lumen_tests PRIVATE lumen)
target_include_directories(lumen_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# One ctest entry per test group (the runner filters by "group." prefix).
foreach(group smoke core bsdf integrator bvh)
  add_test(NAME ${group} COMMAND lumen_tests ${group}.)
endforeach()

if(LUMEN_HAS_CUDA)
  add_executable(lumen_gpu_tests
    test_main.cpp
    test_core_cuda.cu
    test_gpu.cpp
  )
  target_link_libraries(lumen_gpu_tests PRIVATE lumen_gpu)
  target_include_directories(lumen_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  foreach(group core_cuda gpu)
    add_test(NAME ${group} COMMAND lumen_gpu_tests ${group}.)
  endforeach()
endif()

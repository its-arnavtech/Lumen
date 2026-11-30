add_executable(lumen_tests
  test_main.cpp
  test_smoke.cpp
  test_core.cpp
  test_integrator.cpp
  test_bvh.cpp
  test_io.cpp
  test_golden.cpp
  test_ggx_dof.cpp
  test_cpu.cpp
  test_scene_json.cpp
  test_obj.cpp
  test_scene_library.cpp
)
target_link_libraries(lumen_tests PRIVATE lumen)
target_include_directories(lumen_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(lumen_tests PRIVATE LUMEN_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
  LUMEN_SCENES_DIR="${PROJECT_SOURCE_DIR}/scenes")

# One ctest entry per test group (the runner filters by "group." prefix).
foreach(group smoke core bsdf integrator bvh io golden ggx dof cpu scene_json obj scene_library)
  add_test(NAME ${group} COMMAND lumen_tests ${group}.)
endforeach()

if(LUMEN_HAS_CUDA_EMU)
  lumen_cuda_emu_rewrite(LUMEN_GPU_TEST_EMU_SOURCES ${CMAKE_CURRENT_SOURCE_DIR} test_core_cuda.cu)
  add_executable(lumen_gpu_tests
    test_main.cpp
    ${LUMEN_GPU_TEST_EMU_SOURCES}
    test_gpu.cpp
    test_golden_gpu.cpp
  )
elseif(LUMEN_HAS_CUDA)
  add_executable(lumen_gpu_tests
    test_main.cpp
    test_core_cuda.cu
    test_gpu.cpp
    test_golden_gpu.cpp
  )
endif()
if(LUMEN_HAS_CUDA)
  target_link_libraries(lumen_gpu_tests PRIVATE lumen_gpu)
  target_include_directories(lumen_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(lumen_gpu_tests PRIVATE LUMEN_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden")
  foreach(group core_cuda gpu golden_gpu)
    add_test(NAME ${group} COMMAND lumen_gpu_tests ${group}.)
  endforeach()
endif()

# Python side of the data pipeline (NumPy EXR reader/writer), including
# C++ <-> Python round trips through the lumen_exr and lumen_render binaries.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                  RESULT_VARIABLE LUMEN_NUMPY_MISSING OUTPUT_QUIET ERROR_QUIET)
  if(LUMEN_NUMPY_MISSING EQUAL 0)
    add_test(NAME python_tools
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${PROJECT_SOURCE_DIR}/tools/tests -v)
    set_tests_properties(python_tools PROPERTIES
      ENVIRONMENT "LUMEN_BIN_DIR=$<TARGET_FILE_DIR:lumen_render>")
  else()
    message(STATUS "Lumen: NumPy not found, skipping the Python tool tests")
  endif()
endif()

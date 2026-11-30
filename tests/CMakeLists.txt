add_executable(lumen_tests
  test_main.cpp
  test_smoke.cpp
)
target_link_libraries(lumen_tests PRIVATE lumen)
target_include_directories(lumen_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# One ctest entry per test group (the runner filters by "group." prefix).
foreach(group smoke)
  add_test(NAME ${group} COMMAND lumen_tests ${group}.)
endforeach()

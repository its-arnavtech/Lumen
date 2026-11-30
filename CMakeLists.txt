cmake_minimum_required(VERSION 3.20)
project(Lumen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(lumen_cpp_smoke cpp/smoke.cpp)
enable_testing()
add_test(NAME cpp_smoke COMMAND lumen_cpp_smoke)

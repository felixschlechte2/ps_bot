cmake_minimum_required(VERSION 3.24)
project(ps_bot LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PS_NATIVE "Optimize for the build machine (-march=native)" ON)

add_compile_options(-Wall -Wextra -Wpedantic)
if(PS_NATIVE)
  add_compile_options(-march=native)
endif()

add_library(ps_engine INTERFACE)
target_include_directories(ps_engine INTERFACE engine/include)

enable_testing()
add_subdirectory(tests/cpp)

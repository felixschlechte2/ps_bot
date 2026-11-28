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

add_library(ps_engine STATIC engine/src/state.cpp engine/src/actions.cpp engine/src/mcts.cpp
  engine/src/features.cpp engine/src/eval.cpp engine/src/encode.cpp engine/src/az.cpp)
target_include_directories(ps_engine PUBLIC engine/include)
set_target_properties(ps_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

enable_testing()
add_subdirectory(tests/cpp)

# Python bindings (needs nanobind, e.g. from the project venv:
# cmake -DPython_EXECUTABLE=.venv/bin/python ...).
option(PS_PYTHON "Build the Python bindings" ON)
if(PS_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(ps_engine_py NB_STATIC bindings/ps_engine.cpp)
  set_target_properties(ps_engine_py PROPERTIES OUTPUT_NAME ps_engine)
  target_link_libraries(ps_engine_py PRIVATE ps_engine)
endif()

add_executable(bench_random bench/bench_random.cpp)
target_link_libraries(bench_random PRIVATE ps_engine)

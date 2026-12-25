# srl/component/rollout/engine_cpp/CMakeLists.txt
cmake_minimum_required(VERSION 3.15)
project(srl_engine_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_engine_cpp
  src/smoke.cc
  src/request.cc
  src/undo.cc
  src/free_list.cc
  src/pool.cc
  src/kv_manager.cc
  src/linear_state.cc
  src/queue.cc
  src/decode_bound.cc
  src/replay.cc
  src/cost_model.cc
  src/instance.cc
  bindings.cc
)

target_include_directories(_engine_cpp PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(_engine_cpp SYSTEM PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(_engine_cpp PRIVATE -O2 -Wall -Wextra -Wpedantic)

# Keep each product rounded before summation, as in the Python replay evaluator.
set_source_files_properties(src/replay.cc PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

cmake_minimum_required(VERSION 3.20)
project(simulation LANGUAGES CXX)

find_package(Threads REQUIRED)

add_library(simulation INTERFACE)
target_include_directories(simulation INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(simulation INTERFACE cxx_std_23)
target_link_libraries(simulation INTERFACE Threads::Threads)

set(SIM_BENCH_WORKERS 8 CACHE STRING "Number of benchmark workers")
add_executable(benchmark benchmark.cpp)
target_compile_definitions(benchmark PRIVATE SIM_BENCH_WORKERS=${SIM_BENCH_WORKERS})
target_link_libraries(benchmark PRIVATE simulation)

add_executable(adaptive examples/adaptive.cpp)
target_link_libraries(adaptive PRIVATE simulation)

add_executable(partition examples/partition.cpp)
target_link_libraries(partition PRIVATE simulation)

cmake_minimum_required(VERSION 3.18)

project(cuda_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# GPU architecture (Tesla T4 sm_75 by default)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA target architectures")
endif()

find_package(CUDAToolkit REQUIRED)

# Benchmark execution (src/main.cu)
add_executable(gemm_bench src/main.cu)
target_include_directories(gemm_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gemm_bench PRIVATE CUDA::cublas)
target_compile_options(gemm_bench PRIVATE
  $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:-O3 -march=native>
  $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-O3 -Xcompiler=-march=native>
)

# Tests with GoogleTest
option(BUILD_TESTS "Build unit tests with GoogleTest" ON)
if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
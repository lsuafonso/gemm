/**
 * @file cuda_utils.cuh
 * @author lsuafonso
 * @brief Utils for cuda kernels
 * @version 1.0
 * @date 2026-12-24
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cassert>
#include <cstdlib>

/**
 * @brief Macro that checks if the cuda call got an error.
 * @param call CUDA runtime expression returning cudaError_t.
 */
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error in %s:%d -> %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

/**
 * @brief Calculates the ceiling of integer division (a / b) on host or device.
 * @tparam T Integral type.
 * @param a Dividend.
 * @param b Divisor (must be > 0).
 * @return Ceiling of a divided by b.
 */
template<typename T>
__host__ __device__ constexpr T ceil_div(T a, T b) {
  assert(b != 0 && "ceil_div divisor must be non-zero");
  return a == 0 ? 0 : (a - 1) / b + 1;
}


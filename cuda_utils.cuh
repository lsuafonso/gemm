#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA error in %s:%d -> %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

template<typename T>
__host__ __device__ constexpr T ceil_div(T a, T b) {
  return a == 0 ? 0 : (a - 1) / b + 1;
}
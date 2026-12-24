#include <cstddef>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include "cuda_utils.cuh"

template<typename T, bool HasBeta>
__global__ void gemm(uint M, uint N, uint K, float alpha, const T* __restrict__ A,
                     const T* __restrict__ B, float beta, T* __restrict__ C) {

  const uint col = blockIdx.x * blockDim.x + threadIdx.x;
  const uint row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row < M && col < N) {
    float tmp = 0.0f;
    for (uint i = 0; i < K; ++i) {
      tmp += A[row * K + i] * B[i * N + col];
    }

    if constexpr (HasBeta) {
      C[row * N + col] = alpha * tmp + beta * C[row * N + col];
    } else {
      C[row * N + col] = alpha * tmp;
    }
  }
}

template<typename T>
void launch_gemm(uint M, uint N, uint K, float alpha, const T* A, const T* B, float beta, T* C) {
  dim3 gridDim(ceil_div<uint>(N, 32), ceil_div<uint>(M, 32), 1);
  dim3 blockDim(32, 32, 1);

  if (beta == 0.0f) {
    gemm<T, false><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  } else {
    gemm<T, true><<<gridDim, blockDim>>>(M, N, K, alpha, A, B, beta, C);
  }
}

int main() {
  constexpr size_t M = 10000;
  constexpr size_t N = 10000;
  constexpr size_t K = 5000;
  constexpr size_t A_SIZE = M * K;
  constexpr size_t B_SIZE = N * K;
  constexpr size_t C_SIZE = M * N;

  constexpr float EXPECTED_VALUE = 10000.0f;

  std::vector<float> h_A(A_SIZE, 1.0f);
  std::vector<float> h_B(B_SIZE, 2.0f);
  std::vector<float> h_C(C_SIZE, 0.0f);

  float *d_A, *d_B, *d_C;

  CUDA_CHECK(cudaMalloc(&d_A, A_SIZE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, B_SIZE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, C_SIZE * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), A_SIZE * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), B_SIZE * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t start, end;
  cudaEventCreate(&start);
  cudaEventCreate(&end);

  
  cudaEventRecord(start);
  launch_gemm(M, N, K, 1.0f, d_A, d_B, 0.0f, d_C);
  CUDA_CHECK(cudaGetLastError());
  cudaEventRecord(end);

  CUDA_CHECK(cudaEventSynchronize(end));

  CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, C_SIZE * sizeof(float), cudaMemcpyDeviceToHost));

  float ms = 0.0f;

  cudaEventElapsedTime(&ms, start, end);

  bool ok = true;
  for (size_t i = 0; i < C_SIZE; ++i) {
    if (std::abs(h_C[i] - EXPECTED_VALUE) > 1e-5f) {
      ok = false;
      break;
    }
  }

  printf("The result was: %s\n", ok ? "correct" : "incorrect");
  printf("Time of use in GPU: %.2fms\n", ms);
  double gflops = (2.0 * M * N * K) / (ms * 1e6);
  printf("Performance: %.2f GFLOPS\n", gflops);

  cudaEventDestroy(start);
  cudaEventDestroy(end);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return EXIT_SUCCESS;
}
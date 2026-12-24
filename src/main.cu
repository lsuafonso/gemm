/**
 * @file main.cu
 * @author lsuafonso
 * @brief Main of the program that makes the benchmarking
 * @version 1.0
 * @date 2026-12-24
 */

#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../include/cuda_utils.cuh"
#include "../include/kernels/01_naive.cuh"

/**
 * @brief Macro that checks if CUBLAS got an error.
 */
#define CUBLAS_CHECK(call)                                                     \
  do {                                                                         \
    cublasStatus_t status = (call);                                            \
    if (status != CUBLAS_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuBLAS error in %s:%d -> code %d\n", __FILE__,          \
              __LINE__, static_cast<int>(status));                             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)


/**
 * @brief Make a benchmark of the kernel using warmup and repition.
 * @param launch The kernel to launch.
 * @param warmup The amount of launches to warmup the GPU.
 * @param repeat The launch repitions of the kernels after the warmup.
 * @return float The ms mean of the launches. 
 */
float benchmark_kernel(const std::function<void()>& launch, int warmup,
                       int repeat) {
  for (int i = 0; i < warmup; ++i) {
    launch();
  }

  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < repeat; ++i) {
    launch();
  }
  
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));

  return total_ms / static_cast<float>(repeat);
}

int main() {
  constexpr size_t M = 4096;
  constexpr size_t N = 4096;
  constexpr size_t K = 4096;

  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;

  constexpr int warmup = 2;
  constexpr int repeat = 5;

  const size_t size_A = M * K;
  const size_t size_B = K * N;
  const size_t size_C = M * N;

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_A(size_A);
  std::vector<float> h_B(size_B);
  for (float& v : h_A) v = dist(rng);
  for (float& v : h_B) v = dist(rng);

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(float),
                        cudaMemcpyHostToDevice));

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));

  auto run_cublas = [&]() {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             static_cast<int>(N), static_cast<int>(M),
                             static_cast<int>(K), &alpha, d_B,
                             static_cast<int>(N), d_A, static_cast<int>(K),
                             &beta, d_C, static_cast<int>(N)));
  };

  const double flops = 2.0 * M * N * K;

  float cublas_ms = benchmark_kernel(run_cublas, warmup, repeat);
  double cublas_gflops = flops / (cublas_ms * 1e6);

  printf("Matrix size: M=%zu, N=%zu, K=%zu (warmup=%d, repeat=%d)\n", M, N, K,
         warmup, repeat);
  printf("------------------------------------------------------\n");
  printf("%-18s %10s %12s %11s\n", "Kernel", "Time (ms)", "GFLOPS", "% cuBLAS");
  printf("------------------------------------------------------\n");
  printf("%-18s %10.2f %12.2f %10.2f%%\n", "cuBLAS", cublas_ms, cublas_gflops,
         100.0);

  struct KernelEntry {
    std::string name;
    std::function<void()> launch;
  };

  std::vector<KernelEntry> kernels = {
      {"01_naive",
       [&]() {
         launch_naive_gemm<float>(static_cast<uint>(M), static_cast<uint>(N),
                                  static_cast<uint>(K), alpha, d_A, d_B, beta,
                                  d_C);
       }},
  };

  for (const auto& k : kernels) {
    float ms = benchmark_kernel(k.launch, warmup, repeat);
    double gflops = flops / (ms * 1e6);
    double pct = (gflops / cublas_gflops) * 100.0;

    printf("%-18s %10.2f %12.2f %10.2f%%\n", k.name.c_str(), ms, gflops, pct);
  }

  printf("------------------------------------------------------\n");

  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  return EXIT_SUCCESS;
}
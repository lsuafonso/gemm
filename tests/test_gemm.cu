/**
 * @file test_gemm.cu
 * @author lsuafonso
 * @brief Suit of tests using GTest
 * @version 1.0
 * @date 2026-12-24
 */

#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <random>
#include <vector>

#include "../include/cuda_utils.cuh"
#include "../include/kernels/01_naive.cuh"

struct GemmCase {
  const char* name;
  uint M, N, K;
  float alpha;
  float beta;
  float tol;
};

using KernelFn = void (*)(uint, uint, uint, float, const float*, const float*,
                          float, float*);

static void check_against_cublas(KernelFn kernel, const GemmCase& tc) {
  const size_t size_A = static_cast<size_t>(tc.M) * tc.K;
  const size_t size_B = static_cast<size_t>(tc.K) * tc.N;
  const size_t size_C = static_cast<size_t>(tc.M) * tc.N;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> h_A(size_A), h_B(size_B), h_C_init(size_C);
  std::vector<float> h_C_ref(size_C), h_C_out(size_C);

  for (float& v : h_A) v = dist(rng);
  for (float& v : h_B) v = dist(rng);
  for (float& v : h_C_init) v = dist(rng);

  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, size_A * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, size_B * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, size_C * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B * sizeof(float),
                        cudaMemcpyHostToDevice));

  // Referencia cuBLAS (partiendo de h_C_init)
  CUDA_CHECK(cudaMemcpy(d_C, h_C_init.data(), size_C * sizeof(float),
                        cudaMemcpyHostToDevice));
  cublasHandle_t handle;
  ASSERT_EQ(cublasCreate(&handle), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                        static_cast<int>(tc.N), static_cast<int>(tc.M),
                        static_cast<int>(tc.K), &tc.alpha, d_B,
                        static_cast<int>(tc.N), d_A, static_cast<int>(tc.K),
                        &tc.beta, d_C, static_cast<int>(tc.N)),
            CUBLAS_STATUS_SUCCESS);
  CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C, size_C * sizeof(float),
                        cudaMemcpyDeviceToHost));
  cublasDestroy(handle);

  CUDA_CHECK(cudaMemcpy(d_C, h_C_init.data(), size_C * sizeof(float),
                        cudaMemcpyHostToDevice));
  kernel(tc.M, tc.N, tc.K, tc.alpha, d_A, d_B, tc.beta, d_C);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_C_out.data(), d_C, size_C * sizeof(float),
                        cudaMemcpyDeviceToHost));

  float max_err = 0.0f;
  for (size_t i = 0; i < size_C; ++i) {
    max_err = std::max(max_err, std::abs(h_C_ref[i] - h_C_out[i]));
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));

  EXPECT_LT(max_err, tc.tol) << "Fallo en caso " << tc.name
                             << " (max_err=" << max_err << ")";
}

class GemmTest : public ::testing::TestWithParam<GemmCase> {};

TEST_P(GemmTest, Naive) {
  check_against_cublas(launch_naive_gemm<float>, GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    StandardCases, GemmTest,
    ::testing::Values(
        GemmCase{"Scalar_1x1x1", 1, 1, 1, 1.0f, 0.0f, 1e-5f},
        GemmCase{"NonMultiple_127x65x33", 127, 65, 33, 1.0f, 0.0f, 1e-4f},
        GemmCase{"Square_256", 256, 256, 256, 1.0f, 0.0f, 1e-3f},
        GemmCase{"AlphaBeta", 129, 97, 63, 0.5f, 2.0f, 1e-4f},
        GemmCase{"Rectangular_512x1024x300", 512, 1024, 300, 1.2f, -0.7f, 1e-3f}),
    [](const ::testing::TestParamInfo<GemmCase>& info) {
      return info.param.name;
    });
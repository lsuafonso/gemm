# GEMM Kernels benchmarking and testing

**Setup:** NVIDIA Tesla T4 (`sm_75`) · `M = N = K = 4096` · `FP32` · `alpha = 1.0, beta = 0.0` · `warmup = 2, repeat = 5`

| Kernel | Time (ms) | GFLOPS | % cuBLAS| Notes |
| :--- | :---: | :---: | :---: | :---: |
| cuBLAS | 32.75 | 4196.10 | 100.00% | Reference (cublasSgemm) |
| 01_naive | 254.29 | 540.48 | 12.88% | Global memory only, 32x32 blocks |


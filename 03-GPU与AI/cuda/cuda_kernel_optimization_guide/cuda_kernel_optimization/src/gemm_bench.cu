// GEMM 逐步优化的测试脚手架：正确性校验 + 计时。
//
// 输入：先生成标准正态分布的随机数并舍入到 FP16，再把舍入后的值转回 FP32 作为 FP32 输入。
//       这样 FP32 路径的 kernel 和 FP16 路径的 kernel 面对的是完全相同的数学输入。
// 参考：cuBLAS 的 FP32 GEMM。
//
// 编译（-arch 换成目标设备的计算能力，Orin 为 sm_87）：
//   nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo --ptxas-options=-v gemm_bench.cu -o gemm_bench -lcublas
// 运行：
//   ./gemm_bench [N]              规模 N x N x N，默认 4096
//   ./gemm_bench [M] [N] [K]
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include "gemm_fp16_mma.cuh"
#include "gemm_kernels.cuh"

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    const cudaError_t err__ = (expr);                                           \
    if (err__ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), \
                   __FILE__, __LINE__);                                         \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define CUBLAS_CHECK(expr)                                                      \
  do {                                                                          \
    const cublasStatus_t st__ = (expr);                                         \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                        \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(st__), \
                   __FILE__, __LINE__);                                         \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

namespace {

constexpr int kNaiveTile = 32;

// 两个数组逐元素差的绝对值的最大值，以及含非有限值（NaN / Inf）的元素个数。
// 各线程先求局部最大值，再通过浮点数的位模式做原子比较（只对非负数有效）。
// NaN 不会参与最大值的比较，所以单独统计，避免差值为 NaN 时被悄悄忽略
__global__ void max_abs_diff_kernel(const float* x, const float* y, long long n, unsigned int* out,
                                    int* bad) {
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  float local_max = 0.0f;
  int local_bad = 0;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    const float diff = fabsf(x[i] - y[i]);
    if (isfinite(diff)) {
      local_max = fmaxf(local_max, diff);
    } else {
      ++local_bad;
    }
  }
  if (local_max > 0.0f) {
    atomicMax(out, __float_as_uint(local_max));
  }
  if (local_bad != 0) {
    atomicAdd(bad, local_bad);
  }
}

float max_abs_diff(const float* x, const float* y, long long n, int* bad_count) {
  unsigned int* d_out = nullptr;
  int* d_bad = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
  CUDA_CHECK(cudaMemset(d_out, 0, sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(int)));
  max_abs_diff_kernel<<<256, 256>>>(x, y, n, d_out, d_bad);
  unsigned int h_out = 0;
  CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bad_count, d_bad, sizeof(*bad_count), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_bad));
  float result = 0.0f;
  std::memcpy(&result, &h_out, sizeof(result));
  return result;
}

// 返回平均耗时（毫秒）
template <typename Launch>
float bench(Launch launch, cudaStream_t stream, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) {
    launch(stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaEvent_t beg = nullptr;
  cudaEvent_t end = nullptr;
  CUDA_CHECK(cudaEventCreate(&beg));
  CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(beg, stream));
  for (int i = 0; i < iters; ++i) {
    launch(stream);
  }
  CUDA_CHECK(cudaEventRecord(end, stream));
  CUDA_CHECK(cudaEventSynchronize(end));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
  CUDA_CHECK(cudaEventDestroy(beg));
  CUDA_CHECK(cudaEventDestroy(end));
  return ms / iters;
}

void cublas_gemm_ex_fp16(cublasHandle_t handle, const __half* A, const __half* B, float* C, int M, int N,
                         int K) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F,
                           K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

struct CaseResult {
  bool ok = false;
  int bad_count = 0;        // 差值不是有限值的元素个数
  float max_abs_err = 0.0f;
  float ms = 0.0f;
};

// 校验并计时一个 kernel。tol 是"最大绝对误差 / K"的上限。
// 输入为 N(0, 1) 时，部分和的量级约为 sqrt(k)，每一步加法的舍入误差约为 eps * sqrt(k)，
// 累计 K 步后的误差量级为 eps * K（随机游走），所以按 K 归一化后容差不随 K 变化。
// 实测 FP32 路径约为 3e-7 * K，FP16 输入路径（本 kernel 与 cuBLAS 参考各有误差）约为 1e-6 * K
template <typename Launch>
CaseResult run_case(Launch launch, const float* d_ref, const float* d_C, long long n, int K,
                    cudaStream_t stream, double tol, int iters) {
  CUDA_CHECK(cudaMemsetAsync(const_cast<float*>(d_C), 0, static_cast<size_t>(n) * sizeof(float), stream));
  launch(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CaseResult r;
  r.max_abs_err = max_abs_diff(d_C, d_ref, n, &r.bad_count);
  r.ok = r.bad_count == 0 && static_cast<double>(r.max_abs_err) / K < tol;
  if (r.ok) {
    r.ms = bench(launch, stream, 3, iters);
  }
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  int M = 4096;
  int N = 4096;
  int K = 4096;
  if (argc == 2) {
    M = N = K = std::atoi(argv[1]);
  } else if (argc == 4) {
    M = std::atoi(argv[1]);
    N = std::atoi(argv[2]);
    K = std::atoi(argv[3]);
  } else if (argc > 1) {
    std::fprintf(stderr, "用法：%s [N] 或 %s [M] [N] [K]\n", argv[0], argv[0]);
    return 1;
  }

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop = {};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("设备：%s，SM %d 个，计算能力 %d.%d，每 SM 最大驻留线程 %d\n", prop.name,
              prop.multiProcessorCount, prop.major, prop.minor, prop.maxThreadsPerMultiProcessor);
  std::printf("问题规模：M = %d，N = %d，K = %d\n", M, N, K);

  if (prop.major < 8) {
    std::fprintf(stderr, "v6（cp.async）和 v8（mma.sync + ldmatrix）需要 sm_80 及以上\n");
    return 1;
  }
  // v3 ~ v8 不处理边界，要求各维度能被对应的分块整除（其中 v8 的分块最大）
  if (M % 128 != 0 || N % 256 != 0 || K % 128 != 0) {
    std::fprintf(stderr, "要求 M 是 128 的倍数，N 是 256 的倍数，K 是 128 的倍数\n");
    return 1;
  }

  // ---- 准备输入：先舍入到 FP16，再转回 FP32 ----
  const long long size_A = static_cast<long long>(M) * K;
  const long long size_B = static_cast<long long>(K) * N;
  const long long size_C = static_cast<long long>(M) * N;
  std::vector<float> h_A(static_cast<size_t>(size_A));
  std::vector<float> h_B(static_cast<size_t>(size_B));
  std::vector<__half> h_Ah(static_cast<size_t>(size_A));
  std::vector<__half> h_Bh(static_cast<size_t>(size_B));
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (long long i = 0; i < size_A; ++i) {
    h_Ah[static_cast<size_t>(i)] = __float2half(dist(rng));
    h_A[static_cast<size_t>(i)] = __half2float(h_Ah[static_cast<size_t>(i)]);
  }
  for (long long i = 0; i < size_B; ++i) {
    h_Bh[static_cast<size_t>(i)] = __float2half(dist(rng));
    h_B[static_cast<size_t>(i)] = __half2float(h_Bh[static_cast<size_t>(i)]);
  }

  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  float* d_ref = nullptr;
  __half* d_Ah = nullptr;
  __half* d_Bh = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(size_A) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, static_cast<size_t>(size_B) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(size_C) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(size_C) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Ah, static_cast<size_t>(size_A) * sizeof(__half)));
  CUDA_CHECK(cudaMalloc(&d_Bh, static_cast<size_t>(size_B) * sizeof(__half)));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), static_cast<size_t>(size_A) * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), static_cast<size_t>(size_B) * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Ah, h_Ah.data(), static_cast<size_t>(size_A) * sizeof(__half), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Bh, h_Bh.data(), static_cast<size_t>(size_B) * sizeof(__half), cudaMemcpyHostToDevice));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cublasHandle_t handle = nullptr;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetStream(handle, stream));

  const float one = 1.0f;
  const float zero = 0.0f;
  // cuBLAS 按列主序解释矩阵。把同一块内存按列主序读入时，A 是 KxM、B 是 NxK、C 是 NxM，
  // 所以计算 C' = B' x A' 正好得到行主序的 C = A x B
  auto cublas_sgemm = [&](float* out) {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d_B, N, d_A, K, &zero,
                             out, N));
  };

  // ---- 参考结果：cuBLAS FP32 ----
  cublas_sgemm(d_ref);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // v8 的 shared memory 用量超过 48 KB，需要先申请
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 256, 32, 3, 2, 4, 8, 1>()));
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 256, 32, 4, 2, 4, 8, 1>()));
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 256, 64, 2, 2, 4, 8, 1>()));
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 128, 32, 4, 2, 2, 8, 1>()));

  const double tflop = 2.0 * static_cast<double>(M) * N * K / 1.0e12;
  const double tol_fp32 = 1.0e-6;         // FP32 乘加，只是求和顺序不同
  const double tol_fp16_in = 4.0e-6;      // FP16 输入、FP32 累加：乘积是精确的，误差来自累加

  std::printf("\n%-28s %-6s %13s %11s %9s\n", "kernel", "校验", "最大绝对误差", "耗时 (ms)", "TFLOPS");

  int failures = 0;
  auto report = [&](const char* name, const CaseResult& r) {
    if (r.ok) {
      std::printf("%-28s %-6s %13.3e %11.3f %9.1f\n", name, "OK", r.max_abs_err, r.ms,
                  tflop / (r.ms * 1.0e-3));
    } else {
      std::printf("%-28s %-6s %13.3e %11s %9s  误差 / K = %.2e，非有限值 %d 个\n", name, "FAIL",
                  r.max_abs_err, "-", "-", static_cast<double>(r.max_abs_err) / K, r.bad_count);
      ++failures;
    }
  };
  auto report_baseline = [&](const char* name, float ms) {
    std::printf("%-28s %-6s %13s %11.3f %9.1f\n", name, "-", "参考", ms, tflop / (ms * 1.0e-3));
  };

  // ---- v0 ~ v6：FP32 数据路径 ----
  {
    const char* name = "v0 naive";
    auto launch = [&](cudaStream_t s) {
      dim3 block(kNaiveTile, kNaiveTile);
      dim3 grid((M + kNaiveTile - 1) / kNaiveTile, (N + kNaiveTile - 1) / kNaiveTile);
      gemm_v0_naive<<<grid, block, 0, s>>>(M, N, K, d_A, d_B, d_C);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 3));
  }
  {
    const char* name = "v1 coalesced";
    auto launch = [&](cudaStream_t s) {
      dim3 block(kNaiveTile, kNaiveTile);
      dim3 grid((N + kNaiveTile - 1) / kNaiveTile, (M + kNaiveTile - 1) / kNaiveTile);
      gemm_v1_coalesced<<<grid, block, 0, s>>>(M, N, K, d_A, d_B, d_C);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 5));
  }
  {
    const char* name = "v2 shared memory";
    auto launch = [&](cudaStream_t s) {
      dim3 block(kNaiveTile, kNaiveTile);
      dim3 grid((N + kNaiveTile - 1) / kNaiveTile, (M + kNaiveTile - 1) / kNaiveTile);
      gemm_v2_smem<<<grid, block, 0, s>>>(M, N, K, d_A, d_B, d_C);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 10));
  }
  {
    const char* name = "v3 reg1d";
    auto launch = [&](cudaStream_t s) {
      dim3 grid(N / 64, M / 128);
      gemm_v3_reg1d<128, 64, 8, 8><<<grid, 1024, 0, s>>>(d_A, d_B, d_C, M, N, K);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 10));
  }
  {
    const char* name = "v4 reg2d";
    auto launch = [&](cudaStream_t s) {
      dim3 grid(N / 128, M / 128);
      gemm_v4_reg2d<128, 128, 8, 4, 4><<<grid, 1024, 0, s>>>(d_A, d_B, d_C, M, N, K);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 10));
  }
  {
    const char* name = "v5 float4";
    auto launch = [&](cudaStream_t s) {
      dim3 grid(N / 128, M / 128);
      gemm_v5_float4<128, 128, 8, 4, 4><<<grid, 1024, 0, s>>>(d_A, d_B, d_C, M, N, K);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 10));
  }
  {
    const char* name = "v6 pipeline (2 级)";
    auto launch = [&](cudaStream_t s) {
      dim3 grid(N / 128, M / 128);
      gemm_v6_pipeline<128, 128, 8, 4, 4><<<grid, 1024, 0, s>>>(d_A, d_B, d_C, M, N, K);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp32, 10));
  }
  // ---- v7、v8：FP16 输入、FP32 累加，使用 Tensor Core ----
  {
    const char* name = "v7 wmma (FP16)";
    auto launch = [&](cudaStream_t s) {
      dim3 grid(N / 128, M / 128);
      gemm_v7_wmma<128, 128, 16><<<grid, 256, 0, s>>>(d_Ah, d_Bh, d_C, M, N, K);
    };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp16_in, 10));
  }

  // v8 的两种流水级数
  {
    const char* name = "v8 mma, 3 级流水";
    auto launch = [&](cudaStream_t s) { gemm_fp16::mma_gemm_launch<128, 256, 32, 3, 2, 4>(d_Ah, d_Bh, d_C, M, N, K, s); };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp16_in, 10));
  }
  {
    const char* name = "v8 mma, 4 级流水";
    auto launch = [&](cudaStream_t s) { gemm_fp16::mma_gemm_launch<128, 256, 32, 4, 2, 4>(d_Ah, d_Bh, d_C, M, N, K, s); };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp16_in, 10));
  }

  // BK = 64：每个 stage 的计算量翻倍，同步和搬运开头空转的时间占比减半
  {
    const char* name = "v8 mma, 128x256x64, 2 级";
    auto launch = [&](cudaStream_t s) { gemm_fp16::mma_gemm_launch<128, 256, 64, 2, 2, 4>(d_Ah, d_Bh, d_C, M, N, K, s); };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp16_in, 10));
  }
  {
    const char* name = "v8 mma, 128x128x32, 4 级";
    auto launch = [&](cudaStream_t s) { gemm_fp16::mma_gemm_launch<128, 128, 32, 4, 2, 2>(d_Ah, d_Bh, d_C, M, N, K, s); };
    report(name, run_case(launch, d_ref, d_C, size_C, K, stream, tol_fp16_in, 10));
  }

  // ---- 参照：cuBLAS ----
  {
    auto launch = [&](cudaStream_t s) { cublas_sgemm(d_C); };
    report_baseline("cuBLAS FP32", bench(launch, stream, 3, 10));
  }
  {
    auto launch = [&](cudaStream_t s) { cublas_sgemm(d_C); };
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));
    const float ms = bench(launch, stream, 3, 10);
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    report_baseline("cuBLAS FP32 (TF32)", ms);
  }
  {
    auto launch = [&](cudaStream_t s) { cublas_gemm_ex_fp16(handle, d_Ah, d_Bh, d_C, M, N, K); };
    report_baseline("cuBLAS FP16 -> FP32", bench(launch, stream, 3, 10));
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUBLAS_CHECK(cublasDestroy(handle));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  CUDA_CHECK(cudaFree(d_ref));
  CUDA_CHECK(cudaFree(d_Ah));
  CUDA_CHECK(cudaFree(d_Bh));

  if (failures != 0) {
    std::fprintf(stderr, "\n有 %d 个 kernel 校验失败\n", failures);
    return 1;
  }
  return 0;
}

// 用 CUTLASS 实现 v8 所做的同一个 GEMM（FP16 输入、FP32 累加和输出），与手写的 v8、cuBLAS 对比。
//
// CUTLASS 的做法是把"分块大小、每个 warp 负责的区域、一条指令的形状、流水级数"作为类型参数交给它，
// 由它在编译期拼出与 v8 结构相同的 kernel：cp.async 多级流水、swizzle 的 shared memory 布局、
// ldmatrix + mma.sync。这里比较两种分块，warp 都负责其中的 64 x 64：
//   128 x 256 x 32（K 方向每级 32），流水 3 级：CUTLASS 为 sm_80 给出的常用配置；
//   128 x 128 x 32，流水 4 级：与实测最快的手写 v8 相同的分块。
//
// 矩阵方向：CUTLASS 把 A 看成 (M, K)、B 看成 (K, N)、C 看成 (M, N)。本仓库的 A 是行主序 (M, K)，
// B 是行主序 (K, N)。把 C = A x B 两边转置得到 C' = B' x A'：
//   A' = B 的转置，尺寸 (N, K)，在内存里每列连续（列主序），行距 N
//   B' = A 的转置，尺寸 (K, M)，在内存里每列连续（列主序），行距 K
//   C' = C 的转置，尺寸 (N, M)，列主序，行距 N，与行主序的 C 是同一块内存
// 所以三个矩阵都选 ColumnMajor，问题规模取 (m, n, k) = (N, M, K)。
//
// 编译（CUTLASS 是纯头文件库，下载 https://github.com/NVIDIA/cutlass 后指定头文件路径）：
//   nvcc -O3 -std=c++17 -arch=sm_80 -I<cutlass>/include -I<cutlass>/tools/util/include \
//        gemm_cutlass.cu -o gemm_cutlass -lcublas
// 运行：
//   ./gemm_cutlass [N] 或 ./gemm_cutlass [M] [N] [K]     默认 4096
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/util/debug.h"

#include "gemm_fp16_mma.cuh"

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    const cudaError_t err__ = (expr);                                           \
    if (err__ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), \
                   __FILE__, __LINE__);                                         \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

namespace {

using ElementA = cutlass::half_t;
using ElementB = cutlass::half_t;
using ElementC = float;
using ElementAccumulator = float;

// 分块 128 x 256 x 32，每个 warp 64 x 64 x 32，一条 mma 指令 16 x 8 x 16，流水 3 级
using Gemm = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::ColumnMajor, ElementB, cutlass::layout::ColumnMajor, ElementC,
    cutlass::layout::ColumnMajor, ElementAccumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 256, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,   // 一条 mma 指令的形状
    cutlass::epilogue::thread::LinearCombination<ElementC, 128 / cutlass::sizeof_bits<ElementC>::value,
                                             ElementAccumulator, ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    3,                        // 流水级数
    8, 8,                     // A、B 指针的对齐粒度（元素数）：16 字节
    false, cutlass::arch::OpMultiplyAdd>;

// 分块 128 x 128 x 32，每个 warp 64 x 64 x 32，流水 4 级
using Gemm128 = cutlass::gemm::device::Gemm<
    ElementA, cutlass::layout::ColumnMajor, ElementB, cutlass::layout::ColumnMajor, ElementC,
    cutlass::layout::ColumnMajor, ElementAccumulator, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, cutlass::epilogue::thread::LinearCombination<
                                             ElementC, 128 / cutlass::sizeof_bits<ElementC>::value,
                                             ElementAccumulator, ElementAccumulator>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    4,
    8, 8,
    false, cutlass::arch::OpMultiplyAdd>;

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

// 两个数组逐元素差的最大值；差不是有限值的元素不参与（单独统计个数）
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
  if (M % 128 != 0 || N % 256 != 0 || K % 32 != 0) {
    std::fprintf(stderr, "要求 M 是 128 的倍数，N 是 256 的倍数，K 是 32 的倍数\n");
    return 1;
  }
  std::printf("问题规模：M = %d，N = %d，K = %d\n", M, N, K);

  // ---- 准备输入：标准正态分布的随机数，舍入到 FP16 ----
  const long long size_A = static_cast<long long>(M) * K;
  const long long size_B = static_cast<long long>(K) * N;
  const long long size_C = static_cast<long long>(M) * N;
  std::vector<cutlass::half_t> h_A(static_cast<size_t>(size_A));
  std::vector<cutlass::half_t> h_B(static_cast<size_t>(size_B));
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (long long i = 0; i < size_A; ++i) {
    h_A[static_cast<size_t>(i)] = cutlass::half_t(dist(rng));
  }
  for (long long i = 0; i < size_B; ++i) {
    h_B[static_cast<size_t>(i)] = cutlass::half_t(dist(rng));
  }

  ElementA* d_A = nullptr;
  ElementB* d_B = nullptr;
  float* d_C = nullptr;
  float* d_ref = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(size_A) * sizeof(ElementA)));
  CUDA_CHECK(cudaMalloc(&d_B, static_cast<size_t>(size_B) * sizeof(ElementB)));
  CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(size_C) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(size_C) * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), static_cast<size_t>(size_A) * sizeof(ElementA), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), static_cast<size_t>(size_B) * sizeof(ElementB), cudaMemcpyHostToDevice));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  cublasSetStream(handle, stream);

  // ---- 参考结果：cuBLAS 的 FP16 GEMM（FP32 累加） ----
  const float alpha = 1.0f;
  const float beta = 0.0f;
  {
    cublasStatus_t st = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, CUDA_R_16F, N,
                                     d_A, CUDA_R_16F, K, &beta, d_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
      std::fprintf(stderr, "cuBLAS error %d\n", static_cast<int>(st));
      return 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // 各实现的结果与参考比较：err / K 应当在 1e-6 量级
  int failures = 0;
  const double tflop = 2.0 * static_cast<double>(M) * N * K / 1.0e12;
  auto report = [&](const char* name, float ms) {
    unsigned int* d_out = nullptr;
    int* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&d_bad, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_bad, 0, sizeof(int)));
    max_abs_diff_kernel<<<256, 256>>>(d_C, d_ref, size_C, d_out, d_bad);
    unsigned int h_out = 0;
    int bad = 0;
    CUDA_CHECK(cudaMemcpy(&h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bad));
    float err = 0.0f;
    std::memcpy(&err, &h_out, sizeof(err));
    const bool ok = bad == 0 && static_cast<double>(err) / K < 4.0e-6;
    std::printf("%-34s %-4s 误差 / K = %.2e  %9.3f ms  %7.1f TFLOPS\n", name, ok ? "OK" : "FAIL",
                static_cast<double>(err) / K, ms, tflop / (ms * 1.0e-3));
    return ok;
  };

  // ---- v8：手写实现 ----
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 256, 32, 3, 2, 4, 8, 1>()));
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 128, 32, 4, 2, 2, 8, 1>()));
  auto run_v8 = [&](const char* name, auto launch) {
    const float ms = bench(launch, stream, 3, 10);
    if (!report(name, ms)) {
      ++failures;
    }
  };
  run_v8("v8 手写（128x256x32, 3 级）", [&](cudaStream_t s) {
    gemm_fp16::mma_gemm_launch<128, 256, 32, 3, 2, 4>(reinterpret_cast<const __half*>(d_A),
                                                     reinterpret_cast<const __half*>(d_B), d_C, M, N, K, s);
  });
  run_v8("v8 手写（128x128x32, 4 级）", [&](cudaStream_t s) {
    gemm_fp16::mma_gemm_launch<128, 128, 32, 4, 2, 2>(reinterpret_cast<const __half*>(d_A),
                                                     reinterpret_cast<const __half*>(d_B), d_C, M, N, K, s);
  });

  // ---- CUTLASS ----
  auto run_cutlass = [&](const char* name, auto gemm, auto args) {
    cutlass::Status status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
      std::fprintf(stderr, "%s：CUTLASS 不支持这组参数：%s\n", name, cutlassGetStatusString(status));
      std::exit(1);
    }
    const size_t workspace_size = decltype(gemm)::get_workspace_size(args);
    void* workspace = nullptr;
    if (workspace_size != 0) {
      CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
    }
    status = gemm.initialize(args, workspace, stream);
    if (status != cutlass::Status::kSuccess) {
      std::fprintf(stderr, "%s：CUTLASS 初始化失败：%s\n", name, cutlassGetStatusString(status));
      std::exit(1);
    }
    // launch() 只是把 kernel 交给 CUDA，启动失败要从 run() 的返回值和 cudaGetLastError() 看，耗时正常不代表它跑过
    auto run = [&](cudaStream_t s) {
      const cutlass::Status st = gemm.run(s);
      if (st != cutlass::Status::kSuccess) {
        std::fprintf(stderr, "%s：CUTLASS 运行失败：%s\n", name, cutlassGetStatusString(st));
        std::exit(1);
      }
    };
    const float ms = bench(run, stream, 3, 10);
    CUDA_CHECK(cudaGetLastError());
    if (!report(name, ms)) {
      ++failures;
    }
    CUDA_CHECK(cudaFree(workspace));
  };
  typename Gemm::Arguments args({N, M, K},             // 问题规模：m = N，n = M，k = K
                                {d_B, N},              // A'：B 的转置，列主序，行距 N
                                {d_A, K},              // B'：A 的转置，列主序，行距 K
                                {d_C, N},              // C'：beta 为 0，不读取
                                {d_C, N},              // D'：C 的转置，列主序，行距 N
                                {1.0f, 0.0f});
  Gemm gemm;
  run_cutlass("CUTLASS（128x256x32, 3 级）", gemm, args);
  typename Gemm128::Arguments args128({N, M, K}, {d_B, N}, {d_A, K}, {d_C, N}, {d_C, N}, {1.0f, 0.0f});
  Gemm128 gemm128;
  run_cutlass("CUTLASS（128x128x32, 4 级）", gemm128, args128);
  // ---- cuBLAS ----
  const float cublas_ms = bench(
      [&](cudaStream_t s) {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, CUDA_R_16F, N, d_A, CUDA_R_16F,
                     K, &beta, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      },
      stream, 3, 10);
  // cuBLAS 自己也可能因为累加顺序不同而有微小差异，用同样的阈值检查。
  // 计时结束前最后一次调用已经把结果写进 d_C，这里直接检查
  if (!report("cuBLAS FP16 -> FP32", cublas_ms)) {
    ++failures;
  }

  cublasDestroy(handle);
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  CUDA_CHECK(cudaFree(d_ref));

  if (failures != 0) {
    std::fprintf(stderr, "\n有 %d 项校验失败\n", failures);
    return 1;
  }
  return 0;
}

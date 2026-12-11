// v8 各配置的正确性校验：对一组 (BM, BN, BK, 流水级数, warp 行数, warp 列数) 运行 kernel，
// 与 cuBLAS 的 FP32 结果比较，统计最大误差和差值非有限的元素个数。
// 性能扫描用的配置都要先在这里过一遍：只测一个配置就改布局，很容易漏掉别的配置上的错误。
//
// 编译：
//   nvcc -O3 -std=c++17 -arch=sm_80 gemm_config_check.cu -o gemm_config_check -lcublas
// 运行：
//   ./gemm_config_check [M] [N] [K]      默认 512 x 512 x 64
// 有配置失败时返回 1
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include "gemm_fp16_mma.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

template <int BM, int BN, int BK, int ST, int WM, int WN>
int check(const char* tag, const __half* da, const __half* db, float* dc, const float* dr, int M, int N, int K) {
  using Config = gemm_fp16::MmaGemm<BM, BN, BK, ST, WM, WN>;
  const cudaError_t e = gemm_fp16::mma_gemm_configure<BM, BN, BK, ST, WM, WN>();
  if (e != cudaSuccess) { std::printf("%-36s 配置失败：%s\n", tag, cudaGetErrorString(e)); return 1; }
  cudaMemset(dc, 0, (size_t)M * N * 4);
  gemm_fp16::mma_gemm_launch<BM, BN, BK, ST, WM, WN>(da, db, dc, M, N, K, 0);
  const cudaError_t re = cudaDeviceSynchronize();
  if (re != cudaSuccess) { std::printf("%-36s 运行失败：%s\n", tag, cudaGetErrorString(re)); return 1; }
  const long long nc = (long long)M * N;
  std::vector<float> hc(nc), ref(nc);
  CK(cudaMemcpy(hc.data(), dc, nc * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref.data(), dr, nc * 4, cudaMemcpyDeviceToHost));
  double err = 0;
  long long bad = 0;
  for (long long i = 0; i < nc; ++i) {
    const double diff = std::fabs((double)hc[i] - ref[i]);
    if (!std::isfinite(diff)) { ++bad; } else { err = std::fmax(err, diff); }
  }
  const bool ok = bad == 0 && err / K < 4e-6;
  std::printf("%-36s 误差 / K = %.2e，非有限值 %lld 个  %s\n", tag, err / K, bad, ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  int M = argc > 1 ? std::atoi(argv[1]) : 512;
  int N = argc > 2 ? std::atoi(argv[2]) : M;
  int K = argc > 3 ? std::atoi(argv[3]) : 64;
  const long long na = (long long)M * K, nb = (long long)K * N, nc = (long long)M * N;
  std::vector<__half> ha(na), hb(nb);
  std::mt19937 rng(7);
  std::normal_distribution<float> d(0.f, 1.f);
  for (long long i = 0; i < na; ++i) { ha[i] = __float2half(d(rng)); }
  for (long long i = 0; i < nb; ++i) { hb[i] = __float2half(d(rng)); }
  __half *da, *db; float *dc, *dr;
  std::vector<float> fa(na), fb(nb);
  for (long long i = 0; i < na; ++i) { fa[i] = __half2float(ha[i]); }
  for (long long i = 0; i < nb; ++i) { fb[i] = __half2float(hb[i]); }
  float *dfa, *dfb;
  CK(cudaMalloc(&da, na * 2)); CK(cudaMalloc(&db, nb * 2)); CK(cudaMalloc(&dc, nc * 4)); CK(cudaMalloc(&dr, nc * 4));
  CK(cudaMalloc(&dfa, na * 4)); CK(cudaMalloc(&dfb, nb * 4));
  CK(cudaMemcpy(da, ha.data(), na * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(db, hb.data(), nb * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dfa, fa.data(), na * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dfb, fb.data(), nb * 4, cudaMemcpyHostToDevice));
  cublasHandle_t h; cublasCreate(&h);
  const float one = 1.f, zero = 0.f;
  cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, dfb, N, dfa, K, &zero, dr, N);
  CK(cudaDeviceSynchronize());
  std::printf("M=%d N=%d K=%d\n", M, N, K);
  int fails = 0;
  fails += check<128, 256, 32, 3, 2, 4>("128x256x32, 3 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<128, 256, 32, 4, 2, 4>("128x256x32, 4 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<128, 256, 64, 2, 2, 4>("128x256x64, 2 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<128, 256, 64, 3, 2, 4>("128x256x64, 3 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 32, 2, 2, 2>("128x128x32, 2 级, warp 2x2", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 32, 4, 2, 2>("128x128x32, 4 级, warp 2x2", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 64, 2, 2, 2>("128x128x64, 2 级, warp 2x2", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 64, 3, 2, 2>("128x128x64, 3 级, warp 2x2", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 32, 4, 2, 4>("128x128x32, 4 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<128, 128, 64, 2, 2, 4>("128x128x64, 2 级, warp 2x4", da, db, dc, dr, M, N, K);
  fails += check<64, 256, 32, 4, 1, 4>("64x256x32, 4 级, warp 1x4", da, db, dc, dr, M, N, K);
  fails += check<64, 256, 64, 2, 1, 4>("64x256x64, 2 级, warp 1x4", da, db, dc, dr, M, N, K);
  fails += check<256, 128, 64, 2, 4, 2>("256x128x64, 2 级, warp 4x2", da, db, dc, dr, M, N, K);
  fails += check<256, 128, 32, 4, 4, 2>("256x128x32, 4 级, warp 4x2", da, db, dc, dr, M, N, K);
  std::printf("失败 %d 个\n", fails);
  return fails != 0;
}

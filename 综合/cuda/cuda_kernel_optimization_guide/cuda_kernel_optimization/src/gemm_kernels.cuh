// GEMM 逐步优化的 kernel：v0 ~ v6（FP32 数据路径），v7（FP16 输入，WMMA 接口）。
// 配套文档：../cuda_kernel_optimization_guide.md 第 3 章
#pragma once

#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <mma.h>

// ---------------------------------------------------------------------------
// v0：朴素实现。x 维度对应行，一个 warp 内各线程读不同的行，访存不合并。
// 启动：block = (32, 32)，grid = ((M + 31) / 32, (N + 31) / 32)
// ---------------------------------------------------------------------------
__global__ void gemm_v0_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}

// ---------------------------------------------------------------------------
// v1：x 维度对应列，B 和 C 的访存合并，A 在 warp 内广播。
// 启动：block = (32, 32)，grid = ((N + 31) / 32, (M + 31) / 32)
// ---------------------------------------------------------------------------
__global__ void gemm_v1_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}

// ---------------------------------------------------------------------------
// v2：shared memory 分块，每个线程计算 C 的一个元素。
// 启动：block = (32, 32)，grid = ((N + 31) / 32, (M + 31) / 32)
// ---------------------------------------------------------------------------
constexpr int GEMM_V2_TILE = 32;

__global__ void gemm_v2_smem(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[GEMM_V2_TILE][GEMM_V2_TILE];
  __shared__ float Bs[GEMM_V2_TILE][GEMM_V2_TILE];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * GEMM_V2_TILE + ty;
  const int col = blockIdx.x * GEMM_V2_TILE + tx;
  float acc = 0.0f;

  for (int t = 0; t < K; t += GEMM_V2_TILE) {
    As[ty][tx] = (row < M && t + tx < K) ? A[row * K + t + tx] : 0.0f;
    Bs[ty][tx] = (t + ty < K && col < N) ? B[(t + ty) * N + col] : 0.0f;
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < GEMM_V2_TILE; ++k) {
      acc += As[ty][k] * Bs[k][tx];
    }
    __syncthreads();
  }

  if (row < M && col < N) {
    C[row * N + col] = acc;
  }
}

// ---------------------------------------------------------------------------
// v3 ~ v6 的共同约束：M % BM == 0，N % BN == 0，K % BK == 0（不处理边界）。
// 每个模板参数的默认值即文档中使用的配置。
// ---------------------------------------------------------------------------

// v3：一维寄存器分块。每个线程负责同一列上的 TM 个元素。启动：block = (BM / TM) * BN
template <int BM, int BN, int BK, int TM>
__global__ void gemm_v3_reg1d(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * BN;
  static_assert(BM * BK == NUM_THREADS, "每个线程恰好搬运一个 A 元素");
  static_assert(BK * BN * 2 == NUM_THREADS, "一半的线程各搬运一个 B 元素");

  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tx = tid % BN;
  const int ty = tid / BN;
  const int row = blockIdx.y * BM + ty * TM;
  const int col = blockIdx.x * BN + tx;

  float acc[TM] = {};
  const float* A_block = A + blockIdx.y * BM * K;
  const float* B_block = B + blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A_block[m * K + t + k];
    }
    if (tid < BK * BN) {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B_block[(t + k) * N + n];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k][tx];
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        acc[m] += As[k][ty * TM + m] * b;
      }
    }
    __syncthreads();
  }

  for (int m = 0; m < TM; ++m) {
    C[(row + m) * N + col] = acc[m];
  }
}

// v4：二维寄存器分块。每个线程负责 C 的一个 TM x TN 小块。启动：block = (BM / TM) * (BN / TN)
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v4_reg2d(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NUM_THREADS, "每个线程恰好搬运一个 A 元素");
  static_assert(BK * BN == NUM_THREADS, "每个线程恰好搬运一个 B 元素");

  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int thread_row = tid / (BN / TN);
  const int thread_col = tid % (BN / TN);

  float acc[TM][TN] = {};
  const float* A_block = A + blockIdx.y * BM * K;
  const float* B_block = B + blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A_block[m * K + t + k];
    }
    {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B_block[(t + k) * N + n];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
          acc[m][n] += As[k][thread_row * TM + m] * Bs[k][thread_col * TN + n];
        }
      }
    }
    __syncthreads();
  }

  float* C_tile = C + (blockIdx.y * BM + thread_row * TM) * N + blockIdx.x * BN + thread_col * TN;
  for (int m = 0; m < TM; ++m) {
    for (int n = 0; n < TN; ++n) {
      C_tile[m * N + n] = acc[m][n];
    }
  }
}

// v5：在 v4 的基础上，操作数先读入寄存器片段，B 用 float4 读取以消除 bank 冲突。
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v5_float4(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NUM_THREADS && BK * BN == NUM_THREADS);
  static_assert(TN % 4 == 0, "TN 需要是 4 的倍数才能用 float4 读取");

  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int thread_row = tid / (BN / TN);
  const int thread_col = tid % (BN / TN);

  float acc[TM][TN] = {};
  const float* A_block = A + blockIdx.y * BM * K;
  const float* B_block = B + blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A_block[m * K + t + k];
    }
    {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B_block[(t + k) * N + n];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a_frag[TM];
      float b_frag[TN];
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        a_frag[m] = As[k][thread_row * TM + m];
      }
      *reinterpret_cast<float4*>(b_frag) = *reinterpret_cast<const float4*>(&Bs[k][thread_col * TN]);
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
          acc[m][n] += a_frag[m] * b_frag[n];
        }
      }
    }
    __syncthreads();
  }

  float* C_tile = C + (blockIdx.y * BM + thread_row * TM) * N + blockIdx.x * BN + thread_col * TN;
  for (int m = 0; m < TM; ++m) {
    *reinterpret_cast<float4*>(C_tile + m * N) = *reinterpret_cast<const float4*>(acc[m]);
  }
}

// v6：在 v5 的基础上，双缓冲 + cp.async，计算当前块的同时搬运下一块。
// 启动：block = (BM / TM) * (BN / TN)
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v6_pipeline(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NUM_THREADS && BK * BN == NUM_THREADS);
  static_assert(TN % 4 == 0);

  __shared__ float As[2][BK][BM];
  __shared__ float Bs[2][BK][BN];

  const int tid = threadIdx.x;
  const int thread_row = tid / (BN / TN);
  const int thread_col = tid % (BN / TN);
  const int a_m = tid / BK;
  const int a_k = tid % BK;
  const int b_k = tid / BN;
  const int b_n = tid % BN;

  float acc[TM][TN] = {};
  const float* A_block = A + blockIdx.y * BM * K;
  const float* B_block = B + blockIdx.x * BN;
  const int num_tiles = K / BK;

  auto load_tile = [&](int tile, int buf) {
    const int offset = tile * BK;
    __pipeline_memcpy_async(&As[buf][a_k][a_m], &A_block[a_m * K + offset + a_k], sizeof(float));
    __pipeline_memcpy_async(&Bs[buf][b_k][b_n], &B_block[(offset + b_k) * N + b_n], sizeof(float));
  };

  auto compute_tile = [&](int buf) {
    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      float a_frag[TM];
      float b_frag[TN];
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        a_frag[m] = As[buf][k][thread_row * TM + m];
      }
      *reinterpret_cast<float4*>(b_frag) =
          *reinterpret_cast<const float4*>(&Bs[buf][k][thread_col * TN]);
      #pragma unroll
      for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
          acc[m][n] += a_frag[m] * b_frag[n];
        }
      }
    }
  };

  load_tile(0, 0);
  __pipeline_commit();

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int cur = tile & 1;

    __pipeline_wait_prior(0);
    __syncthreads();

    if (tile + 1 < num_tiles) {
      load_tile(tile + 1, cur ^ 1);
    }
    __pipeline_commit();

    compute_tile(cur);

    __syncthreads();
  }

  float* C_tile = C + (blockIdx.y * BM + thread_row * TM) * N + blockIdx.x * BN + thread_col * TN;
  for (int m = 0; m < TM; ++m) {
    *reinterpret_cast<float4*>(C_tile + m * N) = *reinterpret_cast<const float4*>(acc[m]);
  }
}

// ---------------------------------------------------------------------------
// v7：Tensor Core（WMMA 接口）。输入为 __half，累加器和输出为 float。
// CUDA 11.4 的 WMMA 片段只支持 FP16 输入；TF32 片段需要更新的 CUDA 版本。
// 启动：block = 256，grid = (N / BN, M / BM)
// ---------------------------------------------------------------------------
template <int BM, int BN, int BK>
__global__ void gemm_v7_wmma(const __half* __restrict__ A, const __half* __restrict__ B,
                             float* __restrict__ C, int M, int N, int K) {
  using namespace nvcuda;
  constexpr int WMMA_M = 16;
  constexpr int WMMA_N = 16;
  constexpr int WMMA_K = 16;
  constexpr int NUM_WARPS = 8;
  constexpr int WARP_ROWS = 2;
  constexpr int WARP_COLS = 4;
  constexpr int WARP_TILE_M = BM / WARP_ROWS;
  constexpr int WARP_TILE_N = BN / WARP_COLS;
  constexpr int FRAG_M = WARP_TILE_M / WMMA_M;
  constexpr int FRAG_N = WARP_TILE_N / WMMA_N;
  constexpr int NUM_THREADS = NUM_WARPS * 32;
  constexpr int A_CHUNKS = BM * BK / 8;   // 以 16 字节（8 个 half）为单位搬运
  constexpr int B_CHUNKS = BK * BN / 8;
  static_assert(A_CHUNKS % NUM_THREADS == 0 && B_CHUNKS % NUM_THREADS == 0);
  static_assert(WARP_TILE_M % WMMA_M == 0 && WARP_TILE_N % WMMA_N == 0 && BK % WMMA_K == 0);
  static_assert(BK % 8 == 0 && BN % 8 == 0);

  __shared__ __align__(16) __half As[BM][BK];
  __shared__ __align__(16) __half Bs[BK][BN];

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int warp_row = warp_id / WARP_COLS;
  const int warp_col = warp_id % WARP_COLS;

  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[FRAG_M][FRAG_N];
  for (int m = 0; m < FRAG_M; ++m) {
    for (int n = 0; n < FRAG_N; ++n) {
      wmma::fill_fragment(acc[m][n], 0.0f);
    }
  }

  const __half* A_block = A + static_cast<long long>(blockIdx.y) * BM * K;
  const __half* B_block = B + static_cast<long long>(blockIdx.x) * BN;

  for (int t = 0; t < K; t += BK) {
    // 搬运：为简洁起见直接从全局内存读入再写入 shared memory，没有使用 cp.async
    for (int c = tid; c < A_CHUNKS; c += NUM_THREADS) {
      const int row = c / (BK / 8);
      const int col = (c % (BK / 8)) * 8;
      *reinterpret_cast<uint4*>(&As[row][col]) =
          *reinterpret_cast<const uint4*>(A_block + static_cast<long long>(row) * K + t + col);
    }
    for (int c = tid; c < B_CHUNKS; c += NUM_THREADS) {
      const int row = c / (BN / 8);
      const int col = (c % (BN / 8)) * 8;
      *reinterpret_cast<uint4*>(&Bs[row][col]) =
          *reinterpret_cast<const uint4*>(B_block + static_cast<long long>(t + row) * N + col);
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; k += WMMA_K) {
      wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> a_frag[FRAG_M];
      wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, wmma::row_major> b_frag[FRAG_N];
      #pragma unroll
      for (int m = 0; m < FRAG_M; ++m) {
        wmma::load_matrix_sync(a_frag[m], &As[warp_row * WARP_TILE_M + m * WMMA_M][k], BK);
      }
      #pragma unroll
      for (int n = 0; n < FRAG_N; ++n) {
        wmma::load_matrix_sync(b_frag[n], &Bs[k][warp_col * WARP_TILE_N + n * WMMA_N], BN);
      }
      #pragma unroll
      for (int m = 0; m < FRAG_M; ++m) {
        #pragma unroll
        for (int n = 0; n < FRAG_N; ++n) {
          wmma::mma_sync(acc[m][n], a_frag[m], b_frag[n], acc[m][n]);
        }
      }
    }
    __syncthreads();
  }

  for (int m = 0; m < FRAG_M; ++m) {
    for (int n = 0; n < FRAG_N; ++n) {
      const long long c_row = blockIdx.y * BM + warp_row * WARP_TILE_M + m * WMMA_M;
      const long long c_col = blockIdx.x * BN + warp_col * WARP_TILE_N + n * WMMA_N;
      wmma::store_matrix_sync(&C[c_row * N + c_col], acc[m][n], N, wmma::mem_row_major);
    }
  }
}

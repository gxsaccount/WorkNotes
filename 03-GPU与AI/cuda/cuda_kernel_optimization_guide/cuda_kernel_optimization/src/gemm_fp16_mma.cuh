// v8：对标 CUTLASS 的 FP16 GEMM（mma.sync + ldmatrix + swizzle + 多级 cp.async 流水）。
// 需要 sm_80 及以上。配套文档：../cuda_kernel_optimization_guide.md 第 3.10 节
//
// 约束：M % BM == 0，N % BN == 0，K % BK == 0。A 为行主序 MxK，B 为行主序 KxN，
//       输入为 __half，累加器和输出为 float。
//
// 结构：
//   block 负责 C 的一个 BM x BN 子块，线程（warp）排成 WARPS_M x WARPS_N 的网格，
//   每个 warp 负责其中 (BM / WARPS_M) x (BN / WARPS_N) 的区域。
//   K 方向按 BK 分块，shared memory 中保留 STAGES 级缓冲区，搬运与计算重叠进行。
// 文档中讲解的配置是 <128, 256, 32, STAGES, 2, 4>：256 个线程（8 个 warp）排成 2 行 x 4 列，
// 每个 warp 负责 64 x 64。实测在这台开发机（A100 的 14 个 SM 的切片）上，
// <128, 128, 32, 4, 2, 2>（128 个线程，4 个 warp）更快，见文档中的实测表。
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace gemm_fp16 {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// 从全局内存向 shared memory 异步拷贝 16 字节，不经过寄存器
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// 等待，直到未完成的拷贝组不超过 N 个
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 一次装载四个 8x8 的 16 位矩阵。地址由各 lane 给出：lane 0~7 对应矩阵 0 的 8 行，依此类推。
// 装入之后，reg[i] 是矩阵 i 在本 lane 上的那一部分
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&reg)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(addr));
}

// 同上，但装入时做转置。用于把行主序的 B（K x N）变成 mma 需要的"沿 k 方向成对"的片段
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&reg)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(addr));
}

// D = A x B + D。A 为 16x16（行主序片段，4 个寄存器），B 为 16x8（2 个寄存器），D 为 16x8（4 个）
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  float d0 = d[0];
  float d1 = d[1];
  float d2 = d[2];
  float d3 = d[3];
  uint32_t a0 = a[0];
  uint32_t a1 = a[1];
  uint32_t a2 = a[2];
  uint32_t a3 = a[3];
  uint32_t b0 = b[0];
  uint32_t b1 = b[1];
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  d[0] = d0;
  d[1] = d1;
  d[2] = d2;
  d[3] = d3;
}

// 一个配置的尺寸、线程排布和 shared memory 布局
template <int BM_, int BN_, int BK_, int STAGES_, int WARPS_M_, int WARPS_N_, int GROUP_ = 8>
struct MmaGemm {
  static_assert(BM_ % (WARPS_M_ * 16) == 0, "每个 warp 在 m 方向负责的行数需要是 16 的倍数");
  static_assert(BN_ % (WARPS_N_ * 16) == 0, "每个 warp 在 n 方向负责的列数需要是 16 的倍数");
  static_assert(BK_ == 32 || BK_ == 64, "BK 取 32 或 64");
  static_assert(STAGES_ >= 2, "至少需要两级流水");

  static constexpr int BM = BM_;
  static constexpr int BN = BN_;
  static constexpr int BK = BK_;
  static constexpr int STAGES = STAGES_;
  static constexpr int WARPS_M = WARPS_M_;
  static constexpr int WARPS_N = WARPS_N_;
  static constexpr int GROUP = GROUP_;               // 遍历顺序中一组包含多少个行方向的 block
  static constexpr int NUM_THREADS = WARPS_M * WARPS_N * 32;
  static constexpr int WARP_TILE_M = BM / WARPS_M;   // 每个 warp 负责的行数
  static constexpr int WARP_TILE_N = BN / WARPS_N;   // 每个 warp 负责的列数
  static constexpr int M_TILES = WARP_TILE_M / 16;   // m 方向的 mma 块数
  static constexpr int N_TILES = WARP_TILE_N / 8;    // n 方向的 mma 块数
  static constexpr int K_STEPS = BK / 16;            // 每级流水的 k 步数，每步做一次 m16n8k16

  // shared memory 以 16 字节（uint4，8 个 half）为单位组织
  static constexpr int A_ROW_CHUNKS = BK / 8;    // A 子块每行的 chunk 数
  static constexpr int B_ROW_CHUNKS = BN / 8;    // B 子块每行的 chunk 数
  static constexpr int A_CHUNKS = BM * A_ROW_CHUNKS;
  static constexpr int B_CHUNKS = BK * B_ROW_CHUNKS;
  static constexpr int STAGE_CHUNKS = A_CHUNKS + B_CHUNKS;
  static constexpr int kSmemBytes = STAGES * STAGE_CHUNKS * static_cast<int>(sizeof(uint4));
  static_assert(A_CHUNKS % NUM_THREADS == 0 && B_CHUNKS % NUM_THREADS == 0);
  static_assert(STAGE_CHUNKS % 8 == 0, "每级缓冲区的起始位置要落在 128 字节的边界上");
  static_assert(BN_ >= 64, "B 的 swizzle 要求每行至少 8 个 chunk");
  static_assert(kSmemBytes <= 160 * 1024, "超出每 block 可用的 shared memory 上限");
  static_assert(NUM_THREADS * 256 <= 64 * 1024, "线程数超过 256 时寄存器不够放累加器");

  // A 子块的 (行, chunk) 对应的 swizzle 后的 chunk 编号。
  // 以 8 行为一组（共 8 * A_ROW_CHUNKS 个 chunk，行号对齐到 8）。同一行的 chunk 连续存放，
  // 所以写入时没有冲突；组内对 chunk 编号做异或，使 ldmatrix 时给出地址的 8 个 lane
  // （8 个相邻行的同一个 chunk）落在 8 个不同的 bank 组上，读取也没有冲突。
  // 每行不足 8 个 chunk 时，不能简单地用行号对 chunk 编号做异或：每 4 行就会重复一次，
  // 第 r 行和第 r + 4 行落到同样的 bank 组上，形成 2 路冲突。改为把相邻的
  // 8 / A_ROW_CHUNKS 行看成一组（共 128 字节），组内每一行占其中连续的一段，
  // 再用"这一行是组内第几行"对 chunk 编号做异或
  __device__ __forceinline__ static int a_smem_chunk(int row, int chunk) {
    if (A_ROW_CHUNKS >= 8) {
      return row * A_ROW_CHUNKS + (chunk ^ (row % 8));
    }
    constexpr int ROWS_PER_LINE = 8 / A_ROW_CHUNKS;   // 一个 128 字节段里放几行
    return (row / ROWS_PER_LINE) * 8 + (row % ROWS_PER_LINE) * A_ROW_CHUNKS +
           (chunk ^ ((row / ROWS_PER_LINE) % A_ROW_CHUNKS));
  }

  // B 子块的 (行 k, chunk) 对应的 swizzle 后的 chunk 编号。
  // 每 8 行为一组，组内对 chunk 编号的低 3 位做异或，效果与 A 相同
  __device__ __forceinline__ static int b_smem_chunk(int k, int chunk) {
    return k * B_ROW_CHUNKS + (chunk ^ (k % 8));
  }
};

// 各配置共用的 kernel
// MIN_BLOCKS 是对编译器的提示：按"每个 SM 至少驻留这么多个 block"来限制寄存器用量。
// 每个线程的累加器越多，寄存器越多，能同时驻留的 warp 越少；两者需要权衡
template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int GROUP, int MIN_BLOCKS>
__global__ void __launch_bounds__(MmaGemm<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP>::NUM_THREADS, MIN_BLOCKS)
    mma_gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                    float* __restrict__ C, int N, int K) {
  using Config = MmaGemm<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP>;
  constexpr int K_STEPS = Config::K_STEPS;
  constexpr int A_ROW_CHUNKS = Config::A_ROW_CHUNKS;
  constexpr int B_ROW_CHUNKS = Config::B_ROW_CHUNKS;
  constexpr int A_CHUNKS = Config::A_CHUNKS;
  constexpr int B_CHUNKS = Config::B_CHUNKS;
  constexpr int STAGE_CHUNKS = Config::STAGE_CHUNKS;
  constexpr int NUM_THREADS = Config::NUM_THREADS;
  constexpr int WARP_TILE_M = Config::WARP_TILE_M;
  constexpr int WARP_TILE_N = Config::WARP_TILE_N;
  constexpr int M_TILES = Config::M_TILES;
  constexpr int N_TILES = Config::N_TILES;
  constexpr int A_ITERS = A_CHUNKS / NUM_THREADS;     // 每个线程每级搬运 A 的次数
  constexpr int B_ITERS = B_CHUNKS / NUM_THREADS;     // 每个线程每级搬运 B 的次数
  constexpr int LDG = A_ITERS + B_ITERS;

  extern __shared__ __align__(16) uint4 smem[];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int warp_row = warp / Config::WARPS_N;
  const int warp_col = warp % Config::WARPS_N;
  const int num_tiles = K / BK;

  // ---------- block 的遍历顺序 ----------
  // 按 block 编号从小到大，GPU 大致按这个顺序把 block 分配给各个 SM。默认顺序（GROUP = 1）是
  // 同一行方向的 block 连续排列：相邻的 block 共用 A，但 B 的每一列条带要被重复读取
  // (M / BM) 次。把 GROUP 行作为一组、组内先走完这一组的所有列再进入下一组，相邻的 block
  // 就共用 B 的同一段，B 的条带只需要从显存读取约 (M / BM) / GROUP 次，其余命中 L2
  const int num_blocks_n = N / BN;
  const int num_blocks_m = gridDim.y;
  const int block_id = blockIdx.x + blockIdx.y * num_blocks_n;
  const int group_rows = GROUP < num_blocks_m ? GROUP : num_blocks_m;
  const int group_first = block_id / (group_rows * num_blocks_n) * group_rows;
  const int in_group = block_id % (group_rows * num_blocks_n);
  const int rows_in_group = group_rows < num_blocks_m - group_first ? group_rows : num_blocks_m - group_first;
  const int block_row = group_first + in_group % rows_in_group;
  const int block_col = in_group / rows_in_group;

  const __half* A_block = A + static_cast<long long>(block_row) * BM * K;
  const __half* B_block = B + static_cast<long long>(block_col) * BN;

  // ---------- 循环中不变的地址 ----------
  // 主循环里每级的操作完全相同，只有"读写哪一级缓冲区"和"读取 K 的哪一段"在变。
  // 所以把与这两者无关的地址计算全部提到循环之外，循环内每条访存指令只剩一次加法。
  // 这样做之后编译器会把"当前级的偏移"放进所有线程共用的寄存器，用整数指令计算地址的
  // 开销基本消失；地址在循环内现算时，这些整数指令会和 mma 抢发射时机
  //
  // 搬运：线程 tid 负责编号为 i * NUM_THREADS + tid 的 chunk（i = 0, 1, ...，先 A 后 B）。
  // 相邻线程的 chunk 编号相邻，所以相邻 lane 的源地址连续，全局访存是合并的
  const int mi = lane / 8;   // ldmatrix 时本 lane 给出的是哪个矩阵的地址
  const int mr = lane % 8;   // 该矩阵内的行号
  uint32_t a_addr[K_STEPS][M_TILES];
  uint32_t b_addr[K_STEPS][N_TILES / 2];
  const __half* ldg_src[LDG];
  uint32_t ldg_dst[LDG];
  #pragma unroll
  for (int ks = 0; ks < K_STEPS; ++ks) {
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
      const int row = warp_row * WARP_TILE_M + m * 16 + mr + 8 * (mi % 2);
      a_addr[ks][m] = smem_u32(smem + Config::a_smem_chunk(row, ks * 2 + mi / 2));
    }
    #pragma unroll
    for (int j = 0; j < N_TILES / 2; ++j) {
      const int k = ks * 16 + mr + 8 * (mi % 2);
      const int chunk = warp_col * (WARP_TILE_N / 8) + j * 2 + mi / 2;
      b_addr[ks][j] = smem_u32(smem + A_CHUNKS + Config::b_smem_chunk(k, chunk));
    }
  }
  #pragma unroll
  for (int i = 0; i < A_ITERS; ++i) {
    const int c = i * NUM_THREADS + tid;
    const int row = c / A_ROW_CHUNKS;
    const int chunk = c % A_ROW_CHUNKS;
    ldg_src[i] = A_block + static_cast<long long>(row) * K + chunk * 8;
    ldg_dst[i] = smem_u32(smem + Config::a_smem_chunk(row, chunk));
  }
  #pragma unroll
  for (int i = 0; i < B_ITERS; ++i) {
    const int c = i * NUM_THREADS + tid;
    const int row = c / B_ROW_CHUNKS;
    const int chunk = c % B_ROW_CHUNKS;
    ldg_src[A_ITERS + i] = B_block + static_cast<long long>(row) * N + chunk * 8;
    ldg_dst[A_ITERS + i] = smem_u32(smem + A_CHUNKS + Config::b_smem_chunk(row, chunk));
  }
  const uint32_t stage_bytes = static_cast<uint32_t>(STAGE_CHUNKS * sizeof(uint4));

  // 发出一条搬运：把第 tile 块中本线程负责的第 i 个 16 字节写到缓冲区 stage
  auto cp_async_one = [&](int i, int tile, int stage) {
    const long long step = i < A_ITERS ? static_cast<long long>(tile) * BK
                                       : static_cast<long long>(tile) * BK * N;
    cp_async_16(ldg_dst[i] + stage * stage_bytes, ldg_src[i] + step);
  };
  auto load_stage = [&](int tile, int stage) {
    #pragma unroll
    for (int i = 0; i < LDG; ++i) {
      cp_async_one(i, tile, stage);
    }
  };

  // 装入第 ks 步的片段
  auto load_frags = [&](int ks, uint32_t off, uint32_t (&a)[M_TILES][4], uint32_t (&b)[N_TILES][2]) {
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
      ldmatrix_x4(a[m], a_addr[ks][m] + off);
    }
    #pragma unroll
    for (int j = 0; j < N_TILES / 2; ++j) {
      uint32_t t[4];
      ldmatrix_x4_trans(t, b_addr[ks][j] + off);
      b[2 * j][0] = t[0];
      b[2 * j][1] = t[1];
      b[2 * j + 1][0] = t[2];
      b[2 * j + 1][1] = t[3];
    }
  };
  auto mma_all = [&](float (&acc)[M_TILES][N_TILES][4], const uint32_t (&a)[M_TILES][4],
                     const uint32_t (&b)[N_TILES][2]) {
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
      #pragma unroll
      for (int n = 0; n < N_TILES; ++n) {
        mma_m16n8k16(acc[m][n], a[m], b[n]);
      }
    }
  };
  // ---------- 主循环：STAGES 级流水 ----------
  float acc[M_TILES][N_TILES][4] = {};
  // 预取前 STAGES - 1 块
  #pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < num_tiles) {
      load_stage(s, s);
    }
    cp_async_commit();
  }

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int cur = tile % STAGES;

    // 此时已提交 STAGES - 1 组；等其中最多 STAGES - 2 组未完成，即第 tile 块已经到达
    cp_async_wait<STAGES - 2>();
    __syncthreads();

    // 接下来要发出的搬运：第 tile + STAGES - 1 块，写入上一轮刚计算完的缓冲区
    const int lt = tile + STAGES - 1;
    const int ls = lt % STAGES;
    const uint32_t off = cur * stage_bytes;
    const bool valid = lt < num_tiles;

    // 片段不做双缓冲：每个 k 步先 ldmatrix 再 mma。搬运写的是上一轮计算用的缓冲区 ls，
    // 同步之后所有线程都已读完它；本轮读的是 cur，两者不是同一块，所以整个循环只需要这一处同步
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      uint32_t a[M_TILES][4];
      uint32_t b[N_TILES][2];
      load_frags(ks, off, a, b);
      // 搬运在同步之后立即发出，越早发出越能藏在计算后面
      if (ks == 0 && valid) {
        load_stage(lt, ls);
      }
      mma_all(acc, a, b);
    }
    cp_async_commit();   // 即使没有搬运也提交，保证每轮提交的组数一致
  }

  // ---------- 写回 ----------
  // m16n8 的累加器布局：lane (g = lane / 4, t = lane % 4) 持有
  //   D[g][2t], D[g][2t + 1] 和 D[g + 8][2t], D[g + 8][2t + 1]
  const int g = lane / 4;
  const int t = lane % 4;
  float* C_warp = C + static_cast<long long>(block_row * BM + warp_row * WARP_TILE_M) * N +
                  block_col * BN + warp_col * WARP_TILE_N;
  #pragma unroll
  for (int m = 0; m < M_TILES; ++m) {
    const long long row0 = static_cast<long long>(m * 16 + g) * N;
    #pragma unroll
    for (int n = 0; n < N_TILES; ++n) {
      const int col = n * 8 + t * 2;
      *reinterpret_cast<float2*>(C_warp + row0 + col) = make_float2(acc[m][n][0], acc[m][n][1]);
      *reinterpret_cast<float2*>(C_warp + row0 + 8 * static_cast<long long>(N) + col) =
          make_float2(acc[m][n][2], acc[m][n][3]);
    }
  }
}

// shared memory 超过 48 KB 时需要先调用 mma_gemm_configure()
template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int GROUP = 8, int MIN_BLOCKS = 1>
cudaError_t mma_gemm_configure() {
  using Config = MmaGemm<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP>;
  if (Config::kSmemBytes > 48 * 1024) {
    return cudaFuncSetAttribute(
        mma_gemm_kernel<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP, MIN_BLOCKS>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, Config::kSmemBytes);
  }
  return cudaSuccess;
}

template <int BM, int BN, int BK, int STAGES, int WARPS_M, int WARPS_N, int GROUP = 8, int MIN_BLOCKS = 1>
void mma_gemm_launch(const __half* A, const __half* B, float* C, int M, int N, int K,
                     cudaStream_t stream) {
  using Config = MmaGemm<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP>;
  dim3 grid(N / BN, M / BM);
  mma_gemm_kernel<BM, BN, BK, STAGES, WARPS_M, WARPS_N, GROUP, MIN_BLOCKS>
      <<<grid, Config::NUM_THREADS, Config::kSmemBytes, stream>>>(A, B, C, N, K);
}

}  // namespace gemm_fp16

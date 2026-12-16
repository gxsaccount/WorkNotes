// 用 CuTe 实现与 v8 相同的 GEMM（FP16 输入、FP32 累加和输出），对照手写的 v8。
// 改写自 CUTLASS 自带的示例 examples/cute/tutorial/sgemm_sm80.cu。
//
// CuTe 是 CUTLASS 的底层：用"布局（layout）"描述一块数据在内存里的排布，再由布局推导出
// "每个线程该从哪里取数、放到哪个寄存器"。v8 里手写的三样东西在这里都变成了类型：
//   swizzle 的 shared memory 布局   -> A 用 64 字节一组、B 用 128 字节一组的 swizzle 原子，再用 tile_to_shape 平铺
//   线程到数据的分工                -> make_tiled_copy（搬运）、make_tiled_mma（计算）
//   mma.sync                        -> SM80_16x8x16_F32F16F16F32_TN，一个指令原子
//   ldmatrix                        -> 直接写汇编指令，地址由布局算出（原因见"shared memory -> 寄存器"一段的注释）
// 搬运指令是 SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>，即 cp.async。
//
// 矩阵方向：A 是行主序 (M, K)，沿 K 连续；B 是行主序 (K, N)，沿 N 连续。
// mma.sync 要求 A 沿 K 连续、B 沿 N 连续（"TN" 布局），所以这里不需要转置，直接用 TN 的指令原子。
//
// 分块 128 x 128 x 32，4 个 warp 排成 2 x 2，每个 warp 负责 64 x 64，流水 4 级，
// 与 v8 实测最快的配置 <128, 128, 32, 4, 2, 2> 相同。
//
// 编译（CUTLASS 是纯头文件库，下载 https://github.com/NVIDIA/cutlass 后指定头文件路径）：
//   nvcc -O3 -std=c++17 -arch=sm_80 -I<cutlass>/include gemm_cute.cu -o gemm_cute -lcublas
// 运行：
//   ./gemm_cute [N] 或 ./gemm_cute [M] [N] [K]     默认 4096
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cute/tensor.hpp>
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

namespace cute_gemm {

using namespace cute;

// ldmatrix 指令，地址直接用 32 位的 shared memory 地址（smem_u32 在 gemm_fp16_mma.cuh 中）。
// CuTe 自带的 SM75_U32x4_LDSM_N / SM75_U16x8_LDSM_T 接收通用指针，每次调用都要做一次地址换算
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

template <class ProblemShape, class CtaTiler, class ASmemLayout, class BSmemLayout, class TiledCopyA,
          class TiledCopyB, class TiledMma>
__global__ static void __launch_bounds__(128)
    gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler, half_t const* A, half_t const* B, float* C,
                ASmemLayout sA_layout, BSmemLayout sB_layout, TiledCopyA copy_a, TiledCopyB copy_b,
                TiledMma mma) {
  using TA = half_t;
  using TB = half_t;

  const auto M = get<0>(shape_MNK);
  const auto N = get<1>(shape_MNK);
  const auto K = get<2>(shape_MNK);

  // CuTe 用"形状 + 步长"描述一块内存。下面三个矩阵都写成 (行数, 列数) 的形状，步长指明
  // 沿每个方向走一步地址加多少个元素：
  //   A: (M, K)，沿 K 连续，步长 (K, 1)       即行主序的 A
  //   B: (N, K)，沿 N 连续，步长 (1, N)       即行主序 (K, N) 的 B，这里把 N 当作第一个维度
  //   C: (M, N)，沿 N 连续，步长 (N, 1)       即行主序的 C
  // 步长的顺序必须和形状的顺序对应，写反了相当于把矩阵转置
  Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(M, K), make_stride(K, Int<1>{}));
  Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(N, K), make_stride(Int<1>{}, N));
  Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), make_stride(N, Int<1>{}));

  // 本 block 负责的那一块。gA 是 (BLK_M, BLK_K, K 方向的块数)
  // block 的遍历顺序（同 v8）：默认按编号从小到大分配时，同一行的 block 是连续的，相邻的 block 共用 A，
  // 但 B 的每一列条带要被重复读取 (M / BLK_M) 次。把 8 行 block 作为一组、组内先走完这一组的所有列，
  // 相邻的 block 就共用 B 的同一段，B 的条带只需要从显存读取约 (M / BLK_M) / 8 次，其余命中 L2。
  // 实测 4096^3 这一分组的影响在测量误差以内（29.0 TFLOPS 左右）：这个规模下带宽还没有成为瓶颈
  const int num_blocks_n = gridDim.x;
  const int num_blocks_m = gridDim.y;
  const int block_id = blockIdx.x + blockIdx.y * num_blocks_n;
  const int group_rows = min(8, num_blocks_m);
  const int group_first = block_id / (group_rows * num_blocks_n) * group_rows;
  const int in_group = block_id % (group_rows * num_blocks_n);
  const int rows_in_group = min(group_rows, num_blocks_m - group_first);
  const int block_row = group_first + in_group % rows_in_group;
  const int block_col = in_group / rows_in_group;
  auto cta_coord = make_coord(block_row, block_col, _);
  Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{});
  Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
  Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

  // shared memory 超过 48 KB，用动态分配的方式申请
  extern __shared__ __align__(128) char smem_raw[];
  TA* smemA = reinterpret_cast<TA*>(smem_raw);
  TB* smemB = reinterpret_cast<TB*>(smem_raw + cosize_v<ASmemLayout> * sizeof(TA));
  Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout);   // (BLK_M, BLK_K, PIPE)
  Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout);   // (BLK_N, BLK_K, PIPE)

  // 搬运的分工：tAgA 是本线程要从全局内存读的数据，tAsA 是写进 shared memory 的位置
  ThrCopy thr_copy_a = copy_a.get_slice(threadIdx.x);
  Tensor tAgA = thr_copy_a.partition_S(gA);   // (CPY, CPY_M, CPY_K, k)
  Tensor tAsA = thr_copy_a.partition_D(sA);   // (CPY, CPY_M, CPY_K, PIPE)
  ThrCopy thr_copy_b = copy_b.get_slice(threadIdx.x);
  Tensor tBgB = thr_copy_b.partition_S(gB);
  Tensor tBsB = thr_copy_b.partition_D(sB);
  // 这两个分工都是以 128 个线程为一组，每个线程每级搬 4 个 16 字节；block 的线程数取自计算的分工
  //（2 x 2 个 warp，也是 128）。如果 block 的线程数多于 128，多出来的线程的切片会整体错到下一级缓冲区，
  // 把别的级覆盖掉，所以两种分工的线程数必须一致

  // 搬运的地址：与"第几块、第几级"无关的部分在循环外算好，循环内每条搬运指令只做一次加法（同 v8）。
  // 如果在循环里直接写 copy(copy_a, tAgA(_, _, _, k), tAsA(_, _, _, s))，每次调用都要按运行期的块号 k
  // 重新计算全部地址（每级约 50 条整数指令，而且排在 mma 前面）。实测这样写对 4096^3 的速度没有影响，
  // 外提只是让循环体更接近 v8
  // 每个线程每级搬运的 16 字节数：切片第 0 个维度是本线程负责的全部值（每 8 个 half 一段）
  constexpr int CPY_A = size<0>(tAgA) / 8;
  constexpr int CPY_B = size<0>(tBgB) / 8;
  const TA* cp_src[CPY_A + CPY_B];         // 第 0 块的源地址
  uint32_t cp_dst[CPY_A + CPY_B];          // 第 0 级的目的地址（32 位的 shared memory 地址）
  CUTE_UNROLL
  for (int i = 0; i < CPY_A + CPY_B; ++i) {
    if (i < CPY_A) {
      cp_src[i] = &tAgA(8 * i, 0, 0, 0);
      cp_dst[i] = gemm_fp16::smem_u32(&tAsA(8 * i, 0, 0, 0));
    } else {
      cp_src[i] = &tBgB(8 * (i - CPY_A), 0, 0, 0);
      cp_dst[i] = gemm_fp16::smem_u32(&tBsB(8 * (i - CPY_A), 0, 0, 0));
    }
  }
  // 块号加 1、级号加 1 时地址各前进多少。各级缓冲区的大小是 2 的幂，不改变 swizzle 的结果，
  // 所以"第 s 级的地址 = 第 0 级的地址 + s * 每级字节数"
  const long long step_a = get<3>(tAgA.stride());   // 单位：元素
  const long long step_b = get<3>(tBgB.stride());
  constexpr int STAGE_BYTES_A = sizeof(TA) * cosize_v<ASmemLayout> / size<2>(sA);
  constexpr int STAGE_BYTES_B = sizeof(TA) * cosize_v<BSmemLayout> / size<2>(sB);
  // 把第 tile 块搬进第 stage 级缓冲区
  auto load_stage = [&](int tile, int stage) {
    CUTE_UNROLL
    for (int i = 0; i < CPY_A + CPY_B; ++i) {
      if (i < CPY_A) {
        gemm_fp16::cp_async_16(cp_dst[i] + stage * STAGE_BYTES_A, cp_src[i] + static_cast<long long>(tile) * step_a);
      } else {
        gemm_fp16::cp_async_16(cp_dst[i] + stage * STAGE_BYTES_B,
                               cp_src[i] + static_cast<long long>(tile) * step_b);
      }
    }
  };

  // 流水线共有 K_PIPE_MAX 级，先搬满前 K_PIPE_MAX - 1 级（K 很短时块数可能更少）
  const int k_tile_count = size<3>(tAgA);
  const int K_PIPE_MAX = size<3>(tAsA);
  CUTE_UNROLL
  for (int k_pipe = 0; k_pipe < K_PIPE_MAX - 1; ++k_pipe) {
    if (k_pipe < k_tile_count) {
      load_stage(k_pipe, k_pipe);
    }
    cp_async_fence();
  }

  // 计算的分工：tCsA 是本线程做 mma 时操作数在 shared memory 中的位置
  ThrMMA thr_mma = mma.get_slice(threadIdx.x);
  Tensor tCsA = thr_mma.partition_A(sA);   // (MMA, MMA_M, MMA_K, PIPE)
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCgC = thr_mma.partition_C(gC);   // (MMA, MMA_M, MMA_N)

  // 寄存器中的操作数片段和累加器
  Tensor tCrA = thr_mma.make_fragment_A(tCsA(_, _, _, 0));   // (MMA, MMA_M, MMA_K)
  Tensor tCrB = thr_mma.make_fragment_B(tCsB(_, _, _, 0));
  Tensor tCrC = thr_mma.make_fragment_C(tCgC);
  clear(tCrC);
  constexpr int K_BLOCK_MAX = size<2>(tCrA);   // 一级缓冲区里分成几个 k 步

  // ---------- shared memory -> 寄存器：ldmatrix ----------
  // 直接 copy(tCsA(...), tCrA(...)) 也能得到正确结果，但 CuTe 看不穿 swizzle，只会生成逐个 16 位的读取。
  // 这里直接调用 CuTe 对 ldmatrix 指令的封装，地址由布局算出。
  //
  // 一条 ldmatrix 需要 32 个 lane 各给出一个 8x8 矩阵某一行的起始地址：lane 0~7 给出第 1 个矩阵的 8 行，
  // lane 8~15 给出第 2 个矩阵，依此类推，一条指令共装 4 个矩阵。记 lane = 8 * mi + mr：
  //   A（16x16，按行装入）：第 mi 个矩阵是 m 方向第 mi % 2 块、k 方向第 mi / 2 块，
  //       起始地址是元素 (m = mr + 8 * (mi % 2), k = 8 * (mi / 2))
  //   B（8 个相邻的 k 行 x 8 列，装入后转置）：第 mi 个矩阵是 n 方向第 mi / 2 块、k 方向第 mi % 2 块，
  //       起始地址是元素 (n = 8 * (mi / 2), k = 8 * (mi % 2) + mr)
  // 这些元素属于别的线程的片段，所以借别的 lane 的分工来算地址。mma 的分工是 lane l 持有
  // m（或 n）= l / 4、k = 2 * (l % 4) 起的值（A 的 8 个值依次是 m、k+1、m+8、m+8&k+1、k+8 这几种偏移）：
  //   A 的行号落在 m 方向，借 lane 编号 4 * mr 的分工，它持有 m = mr、k = 0 起的值
  //   B 的行号落在 k 方向，借 lane 编号 mr / 2 的分工，它持有 n = 0、k = mr - mr % 2 起的值
  const int lane = threadIdx.x % 32;
  const int mi = lane / 8;
  const int mr = lane % 8;
  ThrMMA thr_addr_a = mma.get_slice(threadIdx.x - lane + 4 * mr);
  Tensor tAs = thr_addr_a.partition_A(sA);   // (MMA, MMA_M, MMA_K, PIPE)，值依次是 k、k+1、m+8、m+8&k+1、k+8
  ThrMMA thr_addr_b = mma.get_slice(threadIdx.x - lane + mr / 2);
  Tensor tBs = thr_addr_b.partition_B(sB);

  // 每次读取的地址只在循环外算一遍，并存成 32 位的 shared memory 地址。
  //   各级缓冲区相差的字节数是 2 的幂，不改变 swizzle 的结果，所以第 s 级的地址 = 第 0 级的地址
  //   + s * 每级字节数，这个加数是编译期常量；
  //   CuTe 对 ldmatrix 的封装接收的是 64 位的通用指针，每次调用都要换算成 shared memory 地址，
  //   存成 32 位地址之后循环里只剩一次加法。
  // 一次 ldmatrix.x4 的 4 个矩阵由 4 组 lane 各给出一个地址，每个线程只需要自己的那 1 个，
  // 所以每个（k 步，块）只保存 1 个地址
  constexpr int M_MAX = size<1>(tCrA);
  constexpr int N_MAX = size<1>(tCrB);
  constexpr int kStageBytesA = sizeof(TA) * cosize_v<ASmemLayout> / size<2>(sA);
  constexpr int kStageBytesB = sizeof(TA) * cosize_v<BSmemLayout> / size<2>(sB);
  uint32_t a_src[K_BLOCK_MAX][M_MAX];        // [k 步][m 块]
  uint32_t b_src[K_BLOCK_MAX][N_MAX / 2];    // [k 步][相邻两个 n 块]
  CUTE_UNROLL
  for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
    CUTE_UNROLL
    for (int m = 0; m < M_MAX; ++m) {
      // A 不转置：本 lane 给出第 mi 个矩阵（m 方向第 mi % 2 块，k 方向第 mi / 2 块）第 mr 行的地址
      a_src[k_block][m] = gemm_fp16::smem_u32(&tAs(4 * (mi / 2) + 2 * (mi % 2), m, k_block, 0));
    }
    CUTE_UNROLL
    for (int j = 0; j < N_MAX / 2; ++j) {
      // B 转置：一次读取相邻的两个 n 块（共 4 个 8x8 矩阵）。本 lane 给出其中第 mi 个矩阵
      //（n 方向第 2j + mi / 2 块，k 方向第 mi % 2 块）第 mr 行的地址，即 k = 16 * k_block + 8 * (mi % 2) + mr。
      // 矩阵的顺序与片段中寄存器的顺序一致（同一个 n 块的两个寄存器相邻），装载之后不需要再搬动寄存器
      b_src[k_block][j] = gemm_fp16::smem_u32(&tBs(2 * (mi % 2) + (mr % 2), 2 * j + mi / 2, k_block, 0));
    }
  }

  // 装入第 k_block 步的片段，写进第 0 个 k 步的寄存器（两个 k 步先后共用这一套寄存器）。
  // 片段一共占 96 个寄存器，如果两个 k 步各用一套，就没有足够的寄存器保存循环外算好的地址s 是级号（运行期的值）：各级缓冲区的大小是 2 的幂，不改变 swizzle 的结果，
  // 所以第 s 级的地址 = 第 0 级的地址 + s * 每级字节数
  auto load_frags = [&](int k_block, int s) {
    const uint32_t off_a = static_cast<uint32_t>(s) * kStageBytesA;
    const uint32_t off_b = static_cast<uint32_t>(s) * kStageBytesB;
    CUTE_UNROLL
    for (int m = 0; m < M_MAX; ++m) {
      Tensor a_frag = recast<uint32_t>(tCrA(_, m, 0));   // 4 个 32 位寄存器，顺序与 4 个矩阵一致
      ldmatrix_x4(a_frag(0), a_frag(1), a_frag(2), a_frag(3), a_src[k_block][m] + off_a);
    }
    CUTE_UNROLL
    for (int j = 0; j < N_MAX / 2; ++j) {
      // 转置之后每个 32 位寄存器是 (k 相邻的两个值, 同一列)：第 i 个寄存器属于 n 方向第 2 * j + i / 2 块，
      // 是该块的第 i % 2 个寄存器（k 的前一半或后一半）。直接写进片段的寄存器，不经过临时数组
      Tensor b_lo = recast<uint32_t>(tCrB(_, 2 * j, 0));
      Tensor b_hi = recast<uint32_t>(tCrB(_, 2 * j + 1, 0));
      ldmatrix_x4_trans(b_lo(0), b_lo(1), b_hi(0), b_hi(1), b_src[k_block][j] + off_b);
    }
  };

  // 主循环：每个 K 块对应一级缓冲区，第 tile 块读第 tile % K_PIPE_MAX 级。
  // 搬运和读取的地址都已在循环外算好，循环里只剩"加一个级号的偏移"，所以级号可以是运行期的值，
  // 不需要把循环按级展开
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    const int s = k_tile % K_PIPE_MAX;
    // 第 k_tile 块已经在第 s 级缓冲区里。等它到齐；这道同步同时保证所有线程都已读完
    // 上一轮放在第 (s + K_PIPE_MAX - 1) 级里的数据，下面就可以往那里写
    cp_async_wait<K_PIPE_MAX - 2>();
    __syncthreads();

    // 把第 k_tile + K_PIPE_MAX - 1 块搬进刚读完的那一级
    const int k_tile_next = k_tile + K_PIPE_MAX - 1;
    // 从第 s 级缓冲区用 ldmatrix 读出操作数并累加，每个 k 步读一次、算一次
    CUTE_UNROLL
    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
      load_frags(k_block, s);
      // 搬运放在第一条 ldmatrix 之后发出：ldmatrix 的结果要过一阵才能用，这段时间正好用来发搬运指令
      if (k_block == 0) {
        if (k_tile_next < k_tile_count) {
          load_stage(k_tile_next, (s + K_PIPE_MAX - 1) % K_PIPE_MAX);
        }
        // 即使没有搬运也提交，保证"已提交的组数"与"已处理的块数"始终对应
        cp_async_fence();
      }
      gemm(mma, tCrA(_, _, 0), tCrB(_, _, 0), tCrC);
    }
  }

  // 写回：C = 累加值。累加器的布局是 ((2, 2), m, n)：第 0、1 个值是同一行的相邻两列，第 2、3 个值是
  // 下一组行（行号加 8）的同样两列。直接 copy(tCrC, tCgC) 时，每个值生成一条 32 位的存储（每线程 128 条）；
  // 把相邻两列合成一条 64 位的存储之后是 64 条
  CUTE_UNROLL
  for (int m = 0; m < size<1>(tCrC); ++m) {
    CUTE_UNROLL
    for (int n = 0; n < size<2>(tCrC); ++n) {
      CUTE_UNROLL
      for (int r = 0; r < 2; ++r) {
        const int v = 2 * r;
        *reinterpret_cast<float2*>(&tCgC(v, m, n)) = make_float2(tCrC(v, m, n), tCrC(v + 1, m, n));
      }
    }
  }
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

}  // namespace cute_gemm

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
  if (M % 128 != 0 || N % 128 != 0 || K % 32 != 0) {
    std::fprintf(stderr, "要求 M、N 是 128 的倍数，K 是 32 的倍数\n");
    return 1;
  }

  // ---- 分块、布局、分工：全部是编译期的类型 ----
  using TA = cutlass::half_t;
  using TC = float;
  using namespace cute;
  using namespace cute_gemm;

  auto prob_shape = make_shape(M, N, K);
  auto bM = Int<128>{};
  auto bN = Int<128>{};
  auto bK = Int<32>{};
  auto bP = Int<4>{};                        // 流水级数
  auto cta_tiler = make_shape(bM, bN, bK);

  // shared memory：(BLK_M, BLK_K, PIPE) -> 地址。每个 16 字节的片段在内存里保持连续，
  // 片段的位置做异或重排（swizzle），效果与 v8 里"组内对 chunk 编号做异或"相同。
  // A 沿 K 连续，每行 64 字节，用 CUTLASS 自带的 64 字节 swizzle 原子
  auto sA = tile_to_shape(GMMA::Layout_K_SW64_Atom<TA>{}, make_shape(bM, bK, bP));
  // B 沿 N 连续，每行 128 个 half（256 字节）。ldmatrix.trans 一次读 8 个相邻 k 行上的同一个 16 字节片段，
  // 所以要按 128 字节一组做异或：用 CUTLASS 的 MN_SW128 原子（128 字节 x 8 行），效果与 v8 中 B 的 b_smem_chunk 相同
  auto sB = tile_to_shape(GMMA::Layout_MN_SW128_Atom<TA>{}, make_shape(bN, bK, bP));

  // 搬运 A：A 沿 K 连续，每行 32 个 half（4 个 16 字节）。
  // 128 个线程排成 (32 行, 4 个片段)：相邻的线程读同一行里相邻的 16 字节，全局访存才是合并的。
  // 每个线程再沿 M 方向取 4 次，共读 4 个 16 字节。
  // 两个布局都写成 (M 方向, K 方向)：第一个是线程的分工，第二个是每个线程负责的范围。
  // 如果让每个线程包办一整行（线程的分工是 128 行乘 1），相邻线程的地址相差一整行，每条读取都落在
  // 不同的缓存行里：实测 4096^3 只有 19.2 TFLOPS，而下面 v8 的同配置实现是 34.2 TFLOPS
  TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, TA>{},
                                    Layout<Shape<_32, _4>, Stride<_4, _1>>{},
                                    Layout<Shape<Shape<_4, _1>, Shape<_1, _8>>,
                                            Stride<Stride<_8, _0>, Stride<_0, _1>>>{});
  // 搬运 B：B 沿 N 连续，每个 16 字节是同一行（固定的 K）上相邻的 8 个 half。
  // 128 个线程按 (16, 8) 排布：16 个线程分别负责一行上的 16 个 16 字节，8 组线程分别负责
  // K 方向的 8 个位置；每个线程再沿 K 方向取 4 次，共读 4 个 16 字节。
  // 两个布局都写成 (N 方向, K 方向)：第一个是线程的分工，第二个是每个线程负责的范围。
  // sB 的 N 方向分成 (8 个 half, 16 个片段)、K 方向分成 (8 行, 4 组)，这里的两个布局也按同样的方式分
  TiledCopy copyB = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, TA>{},
                                    Layout<Shape<Shape<_1, _16>, Shape<_8, _1>>,
                                            Stride<Stride<_0, _1>, Stride<_16, _0>>>{},
                                    Layout<Shape<Shape<_8, _1>, Shape<_1, _4>>,
                                            Stride<Stride<_1, _0>, Stride<_0, _8>>>{});

  // 计算：4 个 warp 排成 2 x 2，每个 warp 在 m 方向做 4 条、n 方向做 8 条 mma（64 x 64）
  TiledMMA mmaC = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{}, Layout<Shape<_2, _2, _1>>{},
                                 Tile<Layout<Shape<_4, _1>, Stride<_1, _0>>,
                                      Layout<Shape<_8, _1>, Stride<_1, _0>>, _1>{});

  const int smem_bytes = (cosize_v<decltype(sA)> + cosize_v<decltype(sB)>) * static_cast<int>(sizeof(TA));
  CUDA_CHECK(cudaFuncSetAttribute(gemm_device<decltype(prob_shape), decltype(cta_tiler), decltype(sA),
                                                    decltype(sB), decltype(copyA), decltype(copyB),
                                                    decltype(mmaC)>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

  // ---- 准备输入：标准正态分布的随机数，舍入到 FP16 ----
  const long long size_A = static_cast<long long>(M) * K;
  const long long size_B = static_cast<long long>(K) * N;
  const long long size_C = static_cast<long long>(M) * N;
  std::vector<TA> h_A(static_cast<size_t>(size_A));
  std::vector<TA> h_B(static_cast<size_t>(size_B));
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (long long i = 0; i < size_A; ++i) {
    h_A[static_cast<size_t>(i)] = TA(dist(rng));
  }
  for (long long i = 0; i < size_B; ++i) {
    h_B[static_cast<size_t>(i)] = TA(dist(rng));
  }
  TA* d_A = nullptr;
  TA* d_B = nullptr;
  float* d_C = nullptr;
  float* d_ref = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(size_A) * sizeof(TA)));
  CUDA_CHECK(cudaMalloc(&d_B, static_cast<size_t>(size_B) * sizeof(TA)));
  CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(size_C) * sizeof(TC)));
  CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(size_C) * sizeof(TC)));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), static_cast<size_t>(size_A) * sizeof(TA), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), static_cast<size_t>(size_B) * sizeof(TA), cudaMemcpyHostToDevice));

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

  std::printf("问题规模：M = %d，N = %d，K = %d\n", M, N, K);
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

  // ---- CuTe ----
  const dim3 dim_block(size(mmaC));
  const dim3 dim_grid(N / 128, M / 128);
  const auto* A = reinterpret_cast<const TA*>(d_A);
  const auto* B = reinterpret_cast<const TA*>(d_B);
  auto run_cute = [&](cudaStream_t s) {
    gemm_device<<<dim_grid, dim_block, smem_bytes, s>>>(prob_shape, cta_tiler, A, B, d_C, sA, sB, copyA,
                                                        copyB, mmaC);
  };
  // 先清零再运行：确认输出确实是 kernel 写出来的
  CUDA_CHECK(cudaMemset(d_C, 0, static_cast<size_t>(size_C) * sizeof(TC)));
  run_cute(stream);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (!report("CuTe（128x128x32, 4 级）", bench(run_cute, stream, 3, 10))) {
    ++failures;
  }

  // ---- v8：相同分块的手写实现 ----
  CUDA_CHECK((gemm_fp16::mma_gemm_configure<128, 128, 32, 4, 2, 2>()));
  const auto* Ah = reinterpret_cast<const __half*>(d_A);
  const auto* Bh = reinterpret_cast<const __half*>(d_B);
  auto run_v8 = [&](cudaStream_t s) {
    gemm_fp16::mma_gemm_launch<128, 128, 32, 4, 2, 2>(Ah, Bh, d_C, M, N, K, s);
  };
  const float v8_ms = bench(run_v8, stream, 3, 10);
  if (!report("v8 手写（128x128x32, 4 级）", v8_ms)) {
    ++failures;
  }

  // ---- cuBLAS ----
  auto run_cublas = [&](cudaStream_t s) {
    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, CUDA_R_16F, N, d_A, CUDA_R_16F, K,
                 &beta, d_C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  };
  const float cublas_ms = bench(run_cublas, stream, 3, 10);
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

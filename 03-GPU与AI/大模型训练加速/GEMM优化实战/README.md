# GEMM 优化实战：合并访问、共享内存、Tensor Core 与交叠

状态：教程已完成，全部实验在 A100 的 MIG 1g.20gb 切片上实测（2026-12-22）。代码来自 [how-to-optimize-gemm 的 my_test2 分支的 cuda 目录](https://github.com/gxsaccount/how-to-optimize-gemm/tree/my_test2/cuda)，里面是在 RTX 3080 上写下的 14 个 SGEMM 版本和当时的笔记。教程只讲四个主题，每个主题用其中最说明问题的版本。

## 这篇教程新增的知识点

- [x] 合并访问：线程束里的 32 个线程一起访存时，地址连续与否决定读取次数。
- [x] 共享内存带宽是分块 GEMM 的第二个瓶颈，由此算出一个线程至少要算 8×8 个输出。
- [x] Tensor Core：手写一个 FP16 版本并实测，看它为什么比 FP32 快、代价是什么。
- [x] 交叠：乒乓缓冲和预取两种写法，以及它们在 A100 上各自带来了多少提升。

第 2 周的算术强度和 Roofline 回答“访存受限还是计算受限”，第 7 周讲了 FP16、BF16 的舍入误差。这篇教程处理的是两者之间的一层：数据已经从显存搬到芯片上之后，还能被什么卡住，以及换成 Tensor Core 之后要改变什么。

## 1. 问题与环境

**GEMM** 是通用矩阵乘法 C = A × B，A 是 m×k，B 是 k×n，C 是 m×n。浮点运算次数是 2mnk，因为每个输出元素要做 k 次乘法和 k 次加法。本教程全程用 m = n = k = 4096，运算次数是 2 × 4096³ = 137.4 GFLOP。

**GFLOPS** 是每秒十亿次浮点运算，本文的性能单位。本机切片的 FP32 峰值是 14 个 SM × 64 个 FP32 单元 × 2 次运算 × 1.41 GHz = 2526 GFLOPS。**SM** 是 GPU 的计算单元，本机切片有 14 个。

运行步骤：

1. 把仓库的 `cuda` 目录传到 A100 机器。A100 机器直接访问 GitHub 会卡住。
2. `nvcc` 不在默认路径里，先执行 `export PATH=/usr/local/cuda-11.4/bin:$PATH`。
3. 机器上没有 OpenBLAS，而参考实现 `REF_MMult.cpp` 依赖它。把文件内容换成下面这段不依赖任何库的实现，作用相同（C 已经由测试程序清零）：

```cpp
#define A(i, j) a[(i)*lda + (j)]
#define B(i, j) b[(i)*ldb + (j)]
#define C(i, j) c[(i)*ldc + (j)]

void REF_MMult(int m, int n, int k, float *a, int lda, float *b, int ldb,
               float *c, int ldc) {
#pragma omp parallel for
  for (int i = 0; i < m; ++i) {
    for (int p = 0; p < k; ++p) {
      const float aik = A(i, p);
      for (int j = 0; j < n; ++j) {
        C(i, j) += aik * B(p, j);
      }
    }
  }
}
```

4. 编译并运行一个版本。`NEW` 是要测的版本，每个版本编译约 40 秒：

```bash
cd cuda
export OMP_NUM_THREADS=32
make clean
make SMS=80 NEW=MMult_cuda_2 CFLAGS="-std=c++17 -O2 -Xcompiler -fopenmp" \
     LDFLAGS="-lm -lcublas -Xcompiler -fopenmp" test_MMult.x
./test_MMult.x
```

5. 矩阵尺寸和重复次数在 `parameters.h` 里改。默认只测 512 这一个尺寸，本教程用的是 512 到 4096、步长 512、重复 10 次。GPU 空闲后第一次运行的结果偏低（版本 2 测得 32 GFLOPS，再运行一次是 74），所以每个版本至少运行两次，取第二次。

每个版本输出“尺寸、GFLOPS、与参考结果的最大误差”。原版测试程序先打印这一行，之后才计算误差，所以误差一列是上一个尺寸的，看最后一个尺寸时要忽略它。

## 2. 合并访问：74 到 362 GFLOPS

版本 2 是朴素实现：每个线程负责 C 的一个元素，循环 4096 次，每次读 A 的一个数和 B 的一个数，做一次乘加。A100 上实测 74 GFLOPS，是峰值的 2.9%。

**线程束（warp）** 是 GPU 一起调度和执行的单位，包含 32 个线程。线程束里的 32 个线程总是执行同一条指令，所以它们同时执行一条读取指令时，硬件把 32 个地址合在一起去取数。

**合并访问** 指线程束里 32 个线程访问的地址是连续的。显存按 32 字节的小块读取：

- 地址连续时，32 个 float 共 128 字节，取 4 个小块就够。
- 地址分散时，32 个数落在 32 个不同的小块里，要取 32 个小块，读取量是原来的 8 倍。

版本 2 的问题出在线程与输出的对应关系上。它让相邻的线程负责相邻的行，于是一个线程束的 32 个线程横跨 C 的 32 行、2 列。读 A 时，32 个线程读 32 个不同的数，相邻两个相隔一整行（4096 × 4 = 16384 字节），要取 32 个小块，却只用其中 128 字节。读 B 时，32 个线程只读到 2 个不同的数。两次读取都没有合并。

版本 2_1 只调换了两行下标，让相邻的线程负责相邻的列：

```cpp
// 版本 2：相邻线程在行方向上相邻
int _m = bx * blockDim.x + tx;   // 行
int _n = by * blockDim.y + ty;   // 列

// 版本 2_1：相邻线程在列方向上相邻
int _m = by * blockDim.y + ty;   // 行
int _n = bx * blockDim.x + tx;   // 列
```

改过之后，一个线程束横跨 C 的 2 行、32 列。读 B 时，32 个线程读连续的 32 个数，取 4 个小块，全部用上。读 A 时，32 个线程只读 2 个不同的数。实测从 74 GFLOPS 升到 362 GFLOPS，是 4.9 倍。计算量一点没变，这是整个教程里改动最小、收益最大的一步。

版本 2_2 在此基础上把循环按 16 步切开，数据仍直接从显存读，实测 360 GFLOPS，没有提升。只分块、不换存放位置，没有用。

## 3. 共享内存：362 到 2109 GFLOPS

### 3.1 把数据搬到共享内存

**线程块（block）** 是一组一起启动、能通过共享内存协作的线程。**共享内存** 是每个线程块内部的一块片上存储，块内所有线程都能读写，延迟比显存低一个数量级以上。

朴素实现慢，是因为每个输出元素都要从显存读 2 × 4096 个数。版本 3 让一个 256 线程的块负责 C 的 16×16 个元素，核心循环如下：

```cpp
for (; a_ptr < end_a; a_ptr += BLOCK, b_ptr += BLOCK * n) {
  __shared__ float ashare[BLOCK][BLOCK];
  __shared__ float bshare[BLOCK][BLOCK];
  ashare[ty][tx] = *a_ptr;      // 每个线程读 1 个 A
  bshare[ty][tx] = *b_ptr;      // 每个线程读 1 个 B
  __syncthreads();              // 等所有线程写完
  for (int kk = 0; kk < BLOCK; ++kk) {
    sum += ashare[ty][kk] * bshare[kk][tx];   // 从共享内存读 16 对
  }
  __syncthreads();              // 等所有线程读完，才能写下一块
}
```

每一轮，块内 256 个线程合作把 A 的 16×16 块和 B 的 16×16 块读进共享内存，每个线程只从显存读 2 个数，然后每个输出元素在共享内存里取 16 对数做 16 次乘加。每个数从显存读一次，被 16 个输出元素共用，显存读取量降到原来的十六分之一。

实测 617 GFLOPS，是版本 2_1 的 1.7 倍。显存读取量降到十六分之一，速度却只提高到 1.7 倍，说明瓶颈换了位置。

### 3.2 新的瓶颈是共享内存带宽

共享内存每个时钟能为每个 SM 传输 128 字节，而每个 SM 每个时钟能做 64 次乘加。

版本 3 里，线程每做一次乘加要从共享内存读 2 个数，共 8 字节。要让计算单元全速运转，每个时钟需要 64 × 8 = 512 字节，是共享内存带宽的 4 倍。所以版本 3 的上限是峰值的四分之一：

- 上限：2526 ÷ 4 = 631 GFLOPS
- 实测：617 GFLOPS，是上限的 98%

**寄存器分块** 的做法是让每个线程负责 C 的一小块 s×s 个元素，累加结果放在寄存器里。每处理 K 方向的一步，线程读 s 个 A 的数和 s 个 B 的数，做 s×s 次乘加，所以每次乘加要从共享内存读 8 ÷ s 字节。

**每次乘加的读取预算** 等于共享内存每周期的字节数除以计算单元每周期的乘加数：A100 是 128 ÷ 64 = 2 字节。读取量低于预算，共享内存才不再是瓶颈。下表把预算和实测放在一起（A100，4096³）：

| 版本 | 每个线程的输出 | 每次乘加读取的字节 | 是否超过预算 2 字节 | 实测 GFLOPS |
|---|---:|---:|---|---:|
| 3 | 1×1 | 8 | 超 4 倍，上限 631 | 617 |
| 4 | 2×2 | 4 | 超 2 倍，上限 1263 | 1230 |
| 9 | 8×8 | 1 | 预算内 | 2109 |

版本 3 和 4 都达到了各自上限的 97% 以上，它们是在等共享内存。版本 9 用 8×8 的寄存器分块，读取量降到预算以内，实测 2109 GFLOPS，是峰值的 83.5%。

同一个 8×8 的版本在 RTX 3080 上最高只到峰值的 61%。3080 的每个 SM 有 128 个 FP32 单元，预算是 128 ÷ 128 = 1 字节，8×8 的读取量刚好把预算用完，没有余量。计算单元越多，对数据供给的要求越高。

### 3.3 版本 9 的分块方式

版本 9 让一个 256 线程的块负责 C 的 128×128 个元素，每个线程负责 8×8 个。A 的块在写入共享内存时转置，B 的块保持原样，这样计算时线程要用的 8 个数在共享内存里都是连续的，可以一次读 4 个。每个线程有 64 个累加寄存器（8×8）。

版本 10 到 12 沿用这个分块，改进的是读取指令和交叠方式，见第 5 节。

## 4. Tensor Core：手写 FP16 版本

**Tensor Core** 是 SM 里专门做矩阵乘加的单元。它不做“一个乘法加一个加法”，而是一条指令完成一小块矩阵乘法：D = A × B + C，输入是 FP16 或 TF32，累加用 FP32。

Tensor Core 的峰值高得多。本机切片按 14 个 SM 折算，FP16 的标称峰值是 40400 GFLOPS，是 FP32 峰值的 16 倍。先用库函数看收益：cuBLAS 打开 TF32 后，4096³ 时实测 23656 GFLOPS，是 FP32 的 9.6 倍。

**TF32** 是 Tensor Core 的一种输入格式：19 位，其中尾数 10 位，与 FP16 的尾数位数相同，累加用 FP32。代价是精度。下表是与 FP32 参考结果的最大误差（4096³，实测）：

| 计算方式 | 最大误差 | GFLOPS |
|---|---:|---:|
| FP32（手写版本 12） | 6×10⁻⁵ | 2363 |
| FP16 输入、FP32 累加（下面手写的版本，128×128 分块） | 0.029 | 6375 |
| TF32（cuBLAS） | 0.029 | 23656 |

FP16 和 TF32 的尾数都是 10 位，所以两者的误差相同，都比 FP32 大约 500 倍。

### 4.1 用 WMMA 手写一个版本

**WMMA** 是 CUDA 提供的 Tensor Core 编程接口（头文件 `mma.h`）。它把参与运算的小块矩阵叫作**分片（fragment）**，放在线程的寄存器里。本教程用的形状是 16×16×16：A 分片是 16×16，B 分片是 16×16，相加到 16×16 的累加分片上。线程不直接读写分片里的数，只用三个操作：加载、相乘累加、存回。

把下面的内容存成 `cuda/MMult_wmma_fp16.cu`，按第 1 节的命令编译，`NEW` 换成 `MMult_wmma_fp16`。实测结果正确，4096³ 时 5058 GFLOPS，是手写 FP32 最快版本（2363）的 2.1 倍。

```cpp
#include <cuda_fp16.h>
#include <mma.h>

#include "helper.h"

using namespace nvcuda;

// C = A * B on Tensor Cores: FP16 inputs, FP32 accumulation.
// Each 128-thread block computes a 64x64 tile of C; each warp computes 32x32.
// m and n must be multiples of 64, k must be a multiple of 32.
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 32;

__global__ __launch_bounds__(128) void sgemm_fp16(int m, int n, int k,
                                                  const float *a,
                                                  const float *b, float *c) {
  __shared__ __half ashare[BM][BK];
  __shared__ __half bshare[BK][BN];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int warp_row = (warp / 2) * 32;
  const int warp_col = (warp % 2) * 32;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      wmma::fill_fragment(acc[i][j], 0.0f);
    }
  }

  // Thread tid loads 4 floats of a row: 128 threads cover 16 rows of A and 8
  // rows of B per step, so each tile needs 4 steps.
  const float *a_ptr = a + blockIdx.y * BM * k + (tid / 8) * k + (tid % 8) * 4;
  const float *b_ptr = b + (tid / 16) * n + blockIdx.x * BN + (tid % 16) * 4;

  for (int kk = 0; kk < k; kk += BK) {
    for (int r = 0; r < 4; ++r) {
      float4 a4 = *reinterpret_cast<const float4 *>(a_ptr + r * 16 * k);
      float4 b4 = *reinterpret_cast<const float4 *>(b_ptr + r * 8 * n);
      *reinterpret_cast<__half2 *>(&ashare[tid / 8 + r * 16][(tid % 8) * 4]) =
          __floats2half2_rn(a4.x, a4.y);
      *reinterpret_cast<__half2 *>(&ashare[tid / 8 + r * 16][(tid % 8) * 4 + 2]) =
          __floats2half2_rn(a4.z, a4.w);
      *reinterpret_cast<__half2 *>(&bshare[tid / 16 + r * 8][(tid % 16) * 4]) =
          __floats2half2_rn(b4.x, b4.y);
      *reinterpret_cast<__half2 *>(&bshare[tid / 16 + r * 8][(tid % 16) * 4 + 2]) =
          __floats2half2_rn(b4.z, b4.w);
    }
    __syncthreads();

    for (int t = 0; t < BK; t += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>
          frag_a[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major>
          frag_b[2];
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(frag_a[i], &ashare[warp_row + i * 16][t], BK);
      }
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(frag_b[j], &bshare[t][warp_col + j * 16], BN);
      }
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          wmma::mma_sync(acc[i][j], frag_a[i], frag_b[j], acc[i][j]);
        }
      }
    }
    __syncthreads();

    a_ptr += BK;
    b_ptr += BK * n;
  }

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      float *c_ptr = c + (blockIdx.y * BM + warp_row + i * 16) * n +
                     blockIdx.x * BN + warp_col + j * 16;
      wmma::store_matrix_sync(c_ptr, acc[i][j], n, wmma::mem_row_major);
    }
  }
}

void MY_MMult(cublasHandle_t handle, int m, int n, int k, float *d_A, int lda,
              float *d_B, int ldb, float *d_C, int ldc) {
  dim3 grid(n / BN, m / BM);
  sgemm_fp16<<<grid, 128>>>(m, n, k, d_A, d_B, d_C);
}
```

整体结构与版本 3 相同：读块、同步、计算、同步。不同的有四处：

1. **共享内存里放的是 FP16。** 线程从显存读 4 个 float，在寄存器里转成 4 个 FP16 再写入共享内存。输入输出仍是 FP32，转换发生在 kernel 内部。
2. **一个线程束算 32×32 个输出。** 4 个线程束分成 2×2，各负责 64×64 块的一个 32×32 角落。
3. **累加结果是分片。** `acc[2][2]` 是 4 个 16×16 的累加分片，由线程束共同持有，每个线程保存其中 8 个 float。
4. **计算循环里没有下标。** 线程束每一步加载 2 个 A 分片和 2 个 B 分片，执行 4 次 `mma_sync`。每个 A 分片与 2 个 B 分片各相乘一次，每个 B 分片也被用 2 次。

编译后的指令可以直接验证这一点。`cuobjdump -sass MMult_wmma_fp16.o` 的输出里，计算部分是 16 条 `HMMA.16816.F32`（Tensor Core 指令），从共享内存取数是 8 条 `LDSM`（一次为整个线程束加载一个分片）。

### 4.2 分块大小对 Tensor Core 同样重要

第 3.2 节的预算算法在这里同样适用。每个 SM 每个时钟能做 1024 次 Tensor Core 乘加（40400 GFLOPS ÷ 2 ÷ 14 个 SM ÷ 1.41 GHz），所以预算是 128 ÷ 1024 = 0.125 字节每次乘加。

线程束加载一个分片，要从共享内存读 512 字节（16×16 个 FP16）。上面的版本每一步加载 4 个分片（共 2048 字节），做 4 次乘累加（共 4 × 16×16×16 = 16384 次乘加），每次乘加读 2048 ÷ 16384 = 0.125 字节，正好等于预算。

把分块加大可以省读取。我另外写了一个 128×128 分块的版本：每个块 256 个线程，每个线程束算 32×64 个输出，每一步加载 2 个 A 分片和 4 个 B 分片，做 8 次乘累加。每次乘加读取 3072 ÷ 32768 = 0.094 字节，比预算低 25%。实测对比如下（A100，4096³）：

| 分块 | 每个线程束的输出 | 每次乘加读取的字节 | GFLOPS | 相对手写 FP32 版本 12 |
|---|---:|---:|---:|---:|
| 64×64 | 32×32 | 0.125 | 5058 | 2.1 倍 |
| 128×128 | 32×64 | 0.094 | 6375 | 2.7 倍 |

分块加大后快了 26%。手写的 FP16 版本仍只有 cuBLAS TF32 的 27%，其余差距的原因没有定位，见第 7 节。

## 5. 交叠：让访存与计算同时进行

每一步读取都有等待时间：从显存读到寄存器要几百个时钟周期。如果线程发出读取后停下来等，这段时间计算单元是空闲的。**交叠** 的做法是让等待时间与计算同时进行。仓库里用了两种写法。

### 5.1 乒乓缓冲

**乒乓缓冲（双缓冲）** 是准备两块共享内存，一块用于计算时，另一块用于接收下一批数据。版本 8 在版本 5 的基础上加入了它：

```cpp
load(0);                    // 第 0 块读进缓冲 0
for (; a_ptr < end_a;) {
  __syncthreads();
  load(1);                  // 读下一块，不等它完成
  subkernal(0);             // 用缓冲 0 计算，与上面的读取同时进行
  __syncthreads();
  load(0);
  subkernal(1);
}
```

实测 995 GFLOPS，比不加乒乓缓冲的版本 5（1333）慢 25%。在 RTX 3080 的记录里也是变慢（6534 到 5221）。改动是否符合预期，要以实测为准。变慢的原因没有定位。

版本 11、12 用另一种顺序实现乒乓缓冲，并把每个线程的输出从 4×4 增加到 8×8：

```
把第 0 块读进共享缓冲 0，同步
for (每次处理 K 方向的 8 步) {
  for (subk = 0 到 7) {
    把 subk 的 16 个数从共享内存读进寄存器
    用这 16 个数做 64 次乘加
    在 subk 为 0 时发出下一块的显存读取，在 subk 为 7 时把结果写进另一块共享缓冲
  }
  同步，交换两块共享缓冲
}
```

显存读取发出之后，隔了 7 步计算才用到结果，等待时间被计算遮住。这一版实测 2186 GFLOPS。它的提升不能单独算在乒乓缓冲上：版本 9 只把共享内存行距从 128 改成 132，就达到了 2179 GFLOPS，与版本 11 只差 0.3%。在这两个版本之间，乒乓缓冲带来的提升在测量误差以内。

### 5.2 预取

**预取** 是在计算当前这一步时，把下一步要用的数从共享内存读进另一组寄存器，也叫软件流水。版本 12 在版本 11 的基础上加入它：

```cpp
float panelA[2][8], panelB[2][8];   // 两组寄存器，交替使用

for (int subk = 0; subk < 8; ++subk) {
  const int pp = (subk + 1) % 2;    // 另一组寄存器
  lds128(panelA[pp]..., subk + 1 的 A);   // 读下一步的数据
  lds128(panelB[pp]..., subk + 1 的 B);
  for (int i = 0; i < 8; ++i) {
    for (int j = 0; j < 8; ++j) {
      sum[i][j] += panelA[subk % 2][i] * panelB[subk % 2][j];   // 用当前的数据计算
    }
  }
}
```

读取下一步数据的指令刚发出时，它需要等待；但紧接着的 64 次乘加用的是另一组寄存器，不用等，可以立即开始。实测从版本 11 的 2186 GFLOPS 升到 2363 GFLOPS，快 8%，是切片 FP32 峰值的 93.6%，与 cuBLAS 的 FP32（2463）只差 4%。

预取有一个容易出错的地方。暂存数组必须用编译时能确定的下标访问，像上面这样用 `subk % 2`（循环展开后是常数）。版本 9_1 用运行时才确定的下标访问暂存数组，编译器只好把它放到**局部内存**（位于显存，速度远慢于寄存器）。我修复它的编译错误后，结果正确，速度只有 670 GFLOPS。用 `nvcc -Xptxas -v` 编译可以看到区别：版本 9_1 报告 144 字节的栈空间，版本 12 是 0 字节。

### 5.3 两种写法的分工

| 写法 | 遮住的是哪一段等待 | 用到的资源 | A100 实测 |
|---|---|---|---|
| 乒乓缓冲 | 从显存读数据的那一段 | 共享内存加倍 | 版本 8 变慢 25%；版本 11 没有可测的提升 |
| 预取 | 从共享内存读数据的那一段 | 寄存器加倍 | 版本 12 快 8% |

Ampere 架构增加了 `cp.async` 指令，数据可以从显存直接写进共享内存，不经过寄存器，专门用于乒乓缓冲。仓库版本 11 的注释提到了它，但代码没有使用，本教程也没有实测。

交叠的思路在训练里随处可见：第 10 周的梯度分桶，是把梯度的通信与下一批梯度的计算交叠；第 12 周的 1F1B，是把前向计算与后向计算交叠。它们与这里的区别只是交叠的两件事不同。

## 6. 练习

每道题都给出了本机的实测结果，可以用来核对。

| 练习 | 做法 | 实测结果 |
|---|---|---|
| 1. 合并访问 | 分别运行版本 2 和版本 2_1 | 74 和 362 GFLOPS |
| 2. 共享内存预算 | 运行版本 3 和版本 4，对照 3.2 节的表 | 617 和 1230 GFLOPS |
| 3. 分片布局 | 把 4.1 节代码里 B 分片的 `row_major` 改成 `col_major`，重新运行 | 结果错误：误差 8.9，但速度仍有 4100 GFLOPS |
| 4. Tensor Core 分块 | 运行 4.2 节的 128×128 版本 | 6375 GFLOPS，误差与 64×64 版本相同 |
| 5. 预取 | 把版本 12 的寄存器组从 2 组改成 1 组，去掉预取 | 未做 |

练习 3 说明，Tensor Core 版本要先看误差，再看速度：布局写错时结果全错，速度却看起来正常。

做完练习 1 到 4，并且 3.2 节和 4.2 节的预算都能自己算出来，这篇教程就算完成。

## 7. 问题清单

- 手写的 FP16 Tensor Core 版本只有 cuBLAS TF32 的 27%。继续加大分块、加入交叠能追回多少，没有测。
- 版本 8 的乒乓缓冲比版本 5 慢 25%，原因没有定位。
- 用 WMMA 写 TF32 版本时，从共享内存加载分片读越界（CUDA 11.4），原因没有查明。所以本教程的示例用 FP16。
- cuBLAS 的 TF32 在 4096³ 时测得 23656 GFLOPS，比按 14 个 SM 折算的标称峰值 20200 GFLOPS 高 17%。原因没有查明。

本机用不了 Nsight Compute，以上几项需要能报告共享内存冲突、占用率和寄存器用量的工具才能继续分析。

## 数据说明

- 环境：A100-SXM4-80GB 的 MIG 1g.20gb 切片，14 个 SM，CUDA 11.4，编译选项 `-O2`。
- 实验代码放在 A100 机器的 `/tmp/gemm-lab`，是在仓库 `cuda` 目录的基础上改的：替换了参考实现，新增了 4.1 节和 4.2 节的两个 FP16 版本。临时目录可能被清理，4.1 节的代码已完整写在教程里。
- A100 的数字都是实测，取自预热后的运行。RTX 3080 的数字取自仓库里的 `output_*.m` 文件，没有重新测。
- 峰值、上限和预算是按公式计算的，不是实测。

更新时间：2026-12-22

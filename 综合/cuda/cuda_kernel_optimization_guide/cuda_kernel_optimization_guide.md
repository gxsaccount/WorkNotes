# CUDA Kernel 优化方法：从硬件架构到 GEMM，再到 CuTe / CUTLASS / CUB / Thrust

> 适用对象：具备 C++ 与计算机体系结构基础、做过 GPU 侧性能分析、但还没有系统写过 kernel 的工程师。
>
> 目标：读完之后能回答三个问题 —— ① 一个 kernel 慢，是硬件的哪一部分限制了它；② 针对这个限制有哪些标准手段；③ 什么时候该手写 kernel，什么时候该直接用库。
>
> **状态说明**：v0 ~ v8、CuTe 和 CUTLASS 的示例代码，以及 CUB 和 Thrust 的代码片段，都在 A100 的一个 MIG 切片（14 个 SM，sm_80，CUDA 11.4）上编译、运行并通过正确性校验；GEMM 的实测结果见第 7 节。其他设备上的数字会不同，不能直接套用。

---

## 0 导读

全文分三层，建议按顺序读：

| 层次 | 章节 | 回答的问题 |
|---|---|---|
| 原理 | 第 1 章 硬件架构 | 优化手段都是从架构约束推出来的，不理解架构就只能死记套路 |
| 方法 | 第 2 章 性能分析 | 先判断瓶颈在哪，再决定用什么手段 |
| 实践 | 第 3 章 GEMM 逐步优化 | 用一个最小的完整例子，把每一种手段走一遍，看每一步为什么有效 |
| 工具 | 第 4 章 CuTe / CUTLASS / CUB / Thrust | 生产中大部分场景不需要手写 kernel |
| 总结 | 第 5 章通用检查清单、第 7 节实测记录 | |

为什么用 GEMM 做例子：矩阵乘的算术强度（每个字节的数据对应多少次浮点运算）可以通过分块任意调节，所以它能依次撞上 GPU 的每一种硬件上限 —— 全局内存带宽、shared memory 带宽、延迟、指令吞吐、Tensor Core 利用率。学会解释 GEMM 的每一步提速，就等于学会了解释大多数计算密集型 kernel。

---

## 1 硬件架构：优化手段的来源

### 1.1 执行模型

**图 1-1　执行模型：软件概念与硬件的对应**

![](cuda_kernel_optimization/images/fig1-1_execution_model.png)

| 概念 | 含义 | 与性能的关系 |
|---|---|---|
| Thread | 最小执行单位，有私有的寄存器和程序计数器 | 寄存器数量决定一个 SM 能同时驻留多少线程 |
| Warp | 32 个线程组成的执行单位，硬件按 warp 发射指令 | 同一 warp 内的线程走不同分支（分支发散）时会串行执行两个分支 |
| Block | 若干个线程的集合，调度到**单个 SM** 上执行，内部可用 shared memory 和 `__syncthreads()` | block 大小决定了数据复用的范围 |
| Grid | 一组 block，各 block 之间不保证执行顺序 | grid 太小则 SM 吃不饱；太大则尾部有几个 block 拖长整体时间 |

对照一个真实的 kernel（第 3 章的 v0），上面这些概念在代码里都有对应的位置：

```cpp
// 设备端：__global__ 表示由主机启动、在 GPU 上执行，返回类型只能是 void
__global__ void gemm_v0_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;   // 这个线程负责 C 的哪一行
  const int col = blockIdx.y * blockDim.y + threadIdx.y;   // 哪一列
  // …用 row、col 计算下标，读 A、B，写 C
}

// 主机端：启动配置写在 <<<>>> 里，参数写在小括号里
dim3 block(32, 32);                       // 每个 block 有 32 × 32 个线程
dim3 grid((M + 31) / 32, (N + 31) / 32);  // grid 有多少个 block
gemm_v0_naive<<<grid, block, 0, stream>>>(M, N, K, A, B, C);
```

**图 1-2　一次 kernel 启动：代码的每一部分对应哪个概念**

![](cuda_kernel_optimization/images/fig1-2_kernel_launch.png)

| 代码里的写法 | 对应的概念 | 与性能的关系 |
|---|---|---|
| `<<<…>>>` 第 1 项 `grid` | Grid 的大小 | 太小则 SM 吃不饱；太大则尾部几个 block 拖长整体时间 |
| 第 2 项 `block` | 每个 Block 的线程数，三维，总共不超过 1024 个 | 决定数据复用的范围（3.4 节）；`x` 方向相邻的线程在同一个 warp 里，要让它们访问相邻的地址（3.3 节） |
| 第 3 项 `0` | 动态 shared memory 的字节数，每个 block 申请 | 占用 shared memory，会减少每个 SM 能驻留的 block 数（1.2 节） |
| 第 4 项 `stream` | 放进哪条流 | 不同流上的 kernel 和拷贝可以重叠执行 |
| 参数 `M, N, K` | 值参数，所有线程读到同一份 | 硬件把参数放在常量存储区，读取的代价很低 |
| 参数 `A, B, C` | 全局内存的地址，所有线程都能访问 | 一个 warp 的 32 个线程算出的地址是否相邻，决定访问是否合并（1.3 节） |
| `blockIdx`、`threadIdx` | block 和线程各自的编号 | 用它们算出地址，就是线程到数据的映射；映射方式本身是一个优化点（3.3 节） |
| `blockDim`、`gridDim` | 启动配置在 kernel 内的只读副本 | 越界判断 `if (row < M && col < N)` 依赖它 |

**warp 按线程的线性编号划分。** 线性编号 = `threadIdx.x` + `threadIdx.y × blockDim.x` + `threadIdx.z × blockDim.x × blockDim.y`，每 32 个连续的编号组成一个 warp。一维 block 里，`threadIdx.x / 32` 就是 warp 编号；32 × 32 的 block 里，`threadIdx.y` 相同的一行是一个 warp，warp 内的编号（lane）就是 `threadIdx.x`。

SIMT（Single Instruction, Multiple Threads）的含义：一条指令作用于一个 warp 的 32 个线程。由此得到两条最基本的规则：

1. **warp 内的线程尽量做同样的事、访问相邻的地址。**
2. **同一个 warp 内的线程尽量走同一个分支。** 同一 warp 的线程走向不同的分支，就是**分支发散（warp divergence）**：硬件把两个分支各执行一遍，不满足条件的线程空等。所以发散的代价约等于两条路径的指令数之和，两条路径越长代价越大。例如 `if (threadIdx.x % 2 == 0)` 把偶数线程和奇数线程分到两个分支，吞吐减半；换成按 `threadIdx.x / 32`（warp 编号）判断，每个 warp 内部仍然一致，就不发散。

### 1.2 SM 内部

**图 1-3　SM 的内部结构（A100）**

![](cuda_kernel_optimization/images/fig1-3_sm_inside.png)

- **每个子分区每周期发射 1 条 warp 指令。** A100 每个子分区有 16 个 FP32 核心和 16 个 INT32 核心，每个 SM 每周期最多做 64 次 FP32 乘加；消费级 Ampere（包括 Orin）每个子分区有 32 个 FP32 核心，每周期 128 次。指令里如果有大量非乘加指令（地址计算、类型转换、访存），峰值就达不到。
- **Tensor Core 的数量随架构变化**，A100 是每个子分区 1 个、每个 SM 共 4 个；各代的数量见 1.4 节的表。

**图 1-4　L1 与 shared memory 共用一块 SRAM，分界由 carveout 决定**

![](cuda_kernel_optimization/images/fig1-4_l1_smem_carveout.png)

- **分界线由 carveout 决定，按 kernel 设置。** 启动前用 `cudaFuncSetAttribute` 设置 `cudaFuncAttributePreferredSharedMemoryCarveout`，取值是占 shared memory 最大容量的百分比，驱动向上取到不低于它的档位。它只是提示，驱动为了满足 kernel 的需要可以改选别的档位。容量和档位出自 CUDA C++ Programming Guide 中 compute capability 8.x 的说明。

**图 1-5　用多个 warp 轮流执行来隐藏延迟**

![](cuda_kernel_optimization/images/fig1-5_latency_hiding.png)

一个 warp 在一个周期内最多发射一条指令，指令之间有依赖时只能停下来等。硬件的对策不是让单个 warp 跑得快，而是让很多 warp 轮流执行，这叫**用并行度隐藏延迟**，是理解 occupancy 的基础。

![](cuda_kernel_optimization/images/fig1-6_occupancy_definition.png)

**图 1-6　寄存器用量决定能驻留多少个 warp**

![](cuda_kernel_optimization/images/fig1-6_registers.png)

每个 SM 的寄存器总数固定，每个线程用得越多，能同时驻留的 warp 越少。编译器用 `-maxrregcount` 或 `__launch_bounds__` 控制寄存器用量。寄存器不够用时会溢出到 local memory（实际落在 L1 和显存），性能大幅下降。

### 1.3 内存层次

**图 1-7　内存层次：容量、访问范围和延迟**

![](cuda_kernel_optimization/images/fig1-7_memory_hierarchy.png)

#### 1.3.1 全局内存：合并访问

**图 1-8　全局内存的合并访问与非合并访问**

![](cuda_kernel_optimization/images/fig1-8_coalescing.png)

- **全局内存按 32 字节的 sector 传输，L1 和 L2 按 128 字节的 cache line 管理。** 一个 warp 的 32 个线程访问连续的 128 个字节，只需 4 次 sector 传输；地址间隔很大时，每个线程各触发一次 sector 传输，每次只用其中 4 字节。

**合并前后的关键代码（GEMM，每个线程计算 C 的一个元素）。** 两版的内积循环相同，区别只在 `threadIdx.x`（同一个 warp 内连续的编号）对应行还是列。

```cpp
const int row = blockIdx.x * blockDim.x + threadIdx.x;   // 合并前：x 维度对应行
const int col = blockIdx.x * blockDim.x + threadIdx.x;   // 合并后：x 维度对应列
```

**图 1-9　sector 传输次数怎么降下来：四种地址模式与 GEMM 合并前后**

![](cuda_kernel_optimization/images/fig1-9_sector_transactions.png)

图中“32 次”要求相邻线程的地址间隔不小于 32 字节，即 K、N ≥ 8。4096³ 时实测耗时从 3628 ms 降到 315.7 ms（7.1 节，A100 MIG 切片），完整代码、逐条分析和示意图见 3.3 节。

#### 1.3.2 shared memory：bank 冲突

**图 1-10　shared memory 的 bank 冲突与填充**

![](cuda_kernel_optimization/images/fig1-10_bank_conflict.png)

- **Shared memory 分成 32 个 bank，每个 bank 宽 4 字节，每周期每个 bank 只能响应一次访问。** 地址按字（4 字节）编号对 32 取模得到 bank 号。同一个 warp 内多个线程访问的不同字落在同一个 bank 上，就只能排队，称为 **bank 冲突**；访问同一个字不算冲突，硬件会做广播。
- **两种内存怕的情况相反**：全局内存怕地址不连续，shared memory 怕地址间隔恰好是 32 的倍数。把数组声明成 `float tile[32][33]` 多出一列，叫**填充（padding）**。128 位读取的冲突判定和实测见 3.7 节，swizzle 见 3.10 节。

#### 1.3.3 L2 命中率

- **L2 命中率经常是隐藏的变量。** 多个 block 读同一块数据时，第一个 block 从显存取，后面的 block 从 L2 取。分块大小和 grid 内 block 的遍历顺序都会影响 L2 命中率。

### 1.4 指令吞吐：Tensor Core

**图 1-9　Tensor Core 与 CUDA Core 的吞吐对比**

![](cuda_kernel_optimization/images/fig1-11_tensor_core.png)

FMA 是普通核心能做的最"划算"的运算（一次做乘法和加法）。Tensor Core 用专用指令一次完成一个小矩阵块的乘加，一条 `mma.m16n8k16` 指令完成的乘加次数是一条 FMA 指令的 64 倍。各代的情况如下（Tensor Core 数量按公开规格，用总数除以 SM 数计算）：

| 架构 | 代表芯片 | 计算能力 | 每 SM 的 Tensor Core 数 | Tensor Core 支持的数据类型 | 本代新增的重要特性 |
|---|---|---|---|---|---|
| Volta | V100 / **Xavier（7.2）** | 7.0 / 7.2 | 8 | FP16 | 独立线程调度，4 子分区结构 |
| Turing | T4 | 7.5 | 8 | FP16 / INT8 / INT4 | 自适应 L1 |
| Ampere | A100（8.0）/ **Orin（8.7）** | 8.x | 4 | FP16 / BF16 / TF32 / INT8 / INT4，支持结构化稀疏 | `cp.async` 异步拷贝，L2 驻留控制 |
| Ada | L40 / RTX 40 | 8.9 | 4 | 上述 + FP8 | — |
| Hopper | H100 / H20 | 9.0 | 4 | 上述 + FP8 | TMA、`wgmma`、Thread Block Cluster |
| Blackwell | B200 / RTX 50 | 10.x / 12.x | 4 | 上述 + FP4 | Tensor Memory，2-CTA MMA |

- **数量不等于算力。** V100 每个 SM 有 8 个 Tensor Core，A100 只有 4 个，但 A100 每个 SM 的 FP16 算力约为 V100 的 1.8 倍，因为每一代的 Tensor Core 单条指令处理的矩阵更大。
- **Tensor Core 的吞吐量是同精度 FP32 CUDA Core 的 8 倍以上。** 卷积、全连接层、注意力这类稠密矩阵乘，如果跑在 CUDA Core 上，等于只用了芯片算力的一小部分。所以推理引擎的核心 kernel（cuDNN、cuBLAS、TensorRT 生成的 kernel）全部围绕 Tensor Core 来组织数据。
- **代价是数据布局要求严格。** Tensor Core 指令要求操作数已经位于寄存器中，并且每个线程持有矩阵片段中的一个特定位置。把数据搬运成这种布局本身就是一件复杂的工作，这正是 CUTLASS 和 CuTe 要解决的问题。

### 1.5 Orin（sm_87）上与本文相关的规格

以下数值取自 NVIDIA 公开资料，为约值，请以所用型号的 Datasheet 为准：

| 项目 | AGX Orin | 说明 |
|---|---|---|
| 计算能力 | 8.7（Ampere） | 支持 `cp.async`、`wmma`、`mma.sync`；不支持 TMA、Thread Block Cluster、`wgmma` |
| SM 数量 | 16（64 GB 版本） | 32 GB 版本为 14 个；Orin NX 和 Orin Nano 为 8 个 |
| Tensor Core 数量 | 64（每个 SM 4 个） | 32 GB 版本为 56 个；Orin NX 和 Orin Nano 为 32 个 |
| FP32 峰值 | 约 5 TFLOPS | CUDA Core 路径 |
| INT8 Tensor Core 峰值 | 约 138 TOPS（稠密）/ 275 TOPS（稀疏） | 与 FP32 相差两个数量级以上 |
| 显存带宽（LPDDR5） | 约 205 GB/s | Orin NX 约 102 GB/s，Orin Nano 约 68 GB/s |
| 每 SM 最大驻留线程数 | 1536 | 即每 SM 至多 1536 / 32 = 48 个 warp |
| 每 SM 最大驻留 block 数 | 16 | |
| 每 block 最大线程数 | 1024 | 一个 1024 线程的 block 就占满 2/3 的驻留容量 |

roofline 的脊点（算力峰值 ÷ 带宽，见 2.2 节）在 AGX Orin 的 FP32 路径上约为 5 TFLOPS ÷ 205 GB/s ≈ **26 FLOP / Byte**。这个数字在第 3 章会用到：它决定了 GEMM 的分块至少要多大。

### 1.6 现象、原因、手段对照

| 观察到的现象 | 架构上的原因 | 对应的优化手段 |
|---|---|---|
| 显存带宽利用率接近 100%，SM 利用率很低 | 访存合并不好，或数据复用不足 | 合并访问；分块以提高复用（3.3 ~ 3.4） |
| shared memory 的 bank 冲突计数很高 | 访问步长是 32 的倍数，或线程到元素的映射不合适 | 填充、swizzle、调整线程映射（3.6 ~ 3.7） |
| "Warp Stall: Long Scoreboard" 占比高 | 在等全局内存 | 用更多 warp 隐藏延迟；软件流水、`cp.async` 预取（3.8） |
| "Warp Stall: Short Scoreboard" 占比高 | 在等 shared memory / 特殊功能单元 | 减少 shared memory 访问次数，寄存器分块（3.5 ~ 3.7） |
| Achieved Occupancy 低 | 寄存器或 shared memory 用量过大，或 block 太大 | 调整分块参数、`__launch_bounds__` |
| 指令吞吐很高但 FLOPS 上不去 | 大量地址计算、类型转换、谓词指令 | 减少循环内的整数运算；向量化；循环展开 |
| 卷积 / 矩阵乘远低于芯片峰值 | 跑在 CUDA Core 上，没用 Tensor Core | 换成 Tensor Core 路径，或直接用 CUTLASS / cuDNN（3.9） |
| GPU 时间线上 kernel 之间有空隙，或单个 kernel 很短 | 启动开销、主机与设备同步 | CUDA Graph、流、kernel 融合 |

---
## 2 性能分析方法

### 2.1 先定位，再下钻

对一帧的处理流程来说，优化顺序应当是：

1. **看时间线**（Nsight Systems，或 perf_gpu 这类基于 CUPTI 的采集工具）：找出 GPU 时间线上耗时最长的 kernel，以及 kernel 之间的空隙。只优化位于关键路径上的 kernel。
2. **看单个 kernel的上限**（Nsight Compute，`ncu`）：判断它受限于计算、访存，还是延迟。
3. **对照 1.6 节的表格选择手段**，改完后回到第 2 步验证。

跳过前两步直接改代码，很容易把一个只占帧耗时 1% 的 kernel 优化了一倍，而整体帧时间没有变化。

### 2.2 Roofline：先看单层，再看多层

**单层 roofline。** 只看一层存储（例如显存）时，kernel 的性能由两个量封顶：

| 坐标 | 公式 | 单位 | 含义 |
|---|---|---|---|
| 横坐标：算术强度 I | 总浮点运算次数 ÷ 搬运的总字节数 | FLOP / Byte | 每读入 1 个字节能做多少浮点运算。由算法和实现决定，与运行速度无关 |
| 纵坐标：性能 P | 总浮点运算次数 ÷ 运行时间 | FLOP/s | 每秒完成多少浮点运算 |

屋顶由两条边界组成，在对数坐标下是一条折线：

- **斜线段（带宽边界）：P = β · I**，β 是这一层的峰值带宽。斜线段的斜率是 1：算术强度提高 10 倍，上限提高 10 倍。
- **水平线段（算力边界）：P = π**，π 是硬件峰值算力。
- **脊点：I = π ÷ β**，两条边界的交点。算术强度在脊点左边时访存受限，在右边时计算受限。

**图 2-1　单层 roofline：坐标轴、两条边界、脊点（本机实测，FP32，显存层）**

![](cuda_kernel_optimization/images/fig2-1_roofline_basic.png)

图中的数值来自本机实测，程序是 `roofline_probe.cu`（见 3.11 节的源码包）。实测算力 2.45 TFLOPS（理论值 128 × 14 × 1.41 GHz = 2.53 TFLOPS 的 97%），实测带宽 0.46 TB/s。本机是 MIG 切片，没有单独的带宽规格，所以斜线按实测带宽画，脊点 = 2.45 ÷ 0.46 ≈ 5.3 FLOP / Byte。

图中三种位置各有一个实测例子。① 和 ② 来自同一个测试 kernel：反复读 1 GB 数据，每读入一个数做 N 次 FMA，所以 I = N ÷ 2。N = 1 时（①，I = 0.5）实测 0.22 TFLOPS，是带宽上限 0.46 × 0.5 = 0.23 TFLOPS 的 96%；N = 128 时（②，I = 64）实测 2.47 TFLOPS，与算力上限 2.45 TFLOPS 相差约 1%。③ 是第 3 章的 v2：I = 16 已在脊点右边，上限是 2.45 TFLOPS，实测只有 0.69 TFLOPS；I 相同时（N = 32）测试 kernel 做到了 2.24 TFLOPS。可见 v2 的瓶颈既不是带宽也不是算力，要按 2.3 节的方法到 `ncu` 里找原因。

**多级 roofline。** 数据要经过显存、L2、shared memory 才进入寄存器参与计算，每一层的带宽不同。数据从哪一层取到，就受哪一层的带宽限制，所以各层的斜线连起来是一个阶梯，阶梯之上是算力线。台阶的位置不固定，取决于问题的数据量能否装进这一层：问题越大，台阶越靠右。

| 层 | 理论带宽 | 实测带宽 |
|---|---|---|
| 显存 | 整卡 2.04 TB/s | 0.46 TB/s |
| L2 | 没有公开规格 | 0.72 TB/s |
| shared memory | 128 字节 / 周期 / SM × 14 SM × 1.41 GHz = 2.52 TB/s | 2.39 TB/s |

**图 2-2　多级 roofline 与贴到屋顶之后的三种做法（斜线的高度是本机实测带宽，台阶的横向位置是示意）**

![](cuda_kernel_optimization/images/fig2-2_roofline_multi.png)

阶梯图是上限，而且偏乐观。它假设 L2 和 shared memory 搬运的字节数不超过显存，真实的 kernel 往往做不到，例如 v2 在 shared memory 层搬运的字节数约为显存层的 60 倍（按读取次数估算）。所以同一个 kernel 在每一层的横坐标不同：v2 在显存层的 I = 16，远在算力线下方；在 shared memory 层的 I = 0.25，在脊点左边，受这一层限制，下一步是提高 shared memory 层的复用（3.5 节）。

横坐标要用这一层实际搬运的字节数，按代码里的读取次数估算会有偏差。例如 v1 按每个线程读 2 个数计算，I = 0.25，显存段的上限只有 0.46 × 0.25 ≈ 0.11 TFLOPS，实测却有 0.44 TFLOPS，说明它的读取大部分没有从显存搬运：一部分由 L2 和 L1 命中提供，同一个 warp 读同一个地址时也只读一次。准确的字节数要用 `ncu` 的计数器。

**贴到屋顶之后还能不能优化。** 能。roofline 判断 kernel 是被算力限制，还是被某一层存储的带宽限制，并给出上限。贴着屋顶只说明按现在的做法已经到顶，换一种做法还能提高（图 2-2 中的三个箭头）：

| 点的位置 | 怎么继续提高 | 本文的例子 |
|---|---|---|
| 屋顶下方：带宽和算力都没有用满 | 减少停顿、提高并行度；原因要用 `ncu` 找（2.3 节） | v5 → v6：搬运与计算重叠，1.50 → 1.66 TFLOPS |
| 显存段：显存带宽已经用满 | 减少显存读取量：分块复用（3.3、3.4 节） | v1 → v2：0.44 → 0.69 TFLOPS（v1 是否贴着显存段没有用 `ncu` 确认） |
| L2 段：L2 带宽已经用满 | 调整分块大小和 block 的调度顺序，提高 L2 命中率 | 本文没有单独的例子 |
| shared memory 段：shared memory 带宽已经用满 | 减少读 shared memory 的次数：寄存器分块（3.5、3.6 节） | v3 → v4：1.05 → 1.53 TFLOPS |
| 算力线：计算单元已经用满 | 换更强的计算单元（3.9、3.10 节），或减少运算次数 | v6 → v7：改用 Tensor Core，1.66 → 6.7 TFLOPS |

单层 roofline 只能看出"访存受限"；多级 roofline 能看出是哪一层受限，从而决定用哪种手段，作用主要在中间三行。

三种做法都做到之后，点贴着最高的算力线，在这台机器上、用这个算法就没有优化空间了。实际很难完全贴到算力线上，因为除了计算，还有搬运操作数、地址计算、同步等开销。本文的 v8 是 34.2 TFLOPS，约为 Tensor Core 线的 85%、cuBLAS 的 91%。

### 2.3 用 Nsight Compute 判断瓶颈在哪一层

Nsight Compute（命令 `ncu`）采集单个 kernel 的硬件计数器，用法分三步：

```bash
# 1. 只采集要分析的那个 kernel：-k 按名字过滤，-s 跳过预热的几次启动，-c 限制采集次数
ncu --set full -k regex:gemm_v4 -s 5 -c 1 -o report ./gemm_bench

# 2. 打开报告
ncu-ui report.ncu-rep
# 不开界面时，在终端里打印详情页
ncu --import report.ncu-rep --page details

# 3. 只在命令行里看少数几个指标
ncu -k regex:gemm_v4 -c 1 --metrics \
  sm__throughput.avg.pct_of_peak_sustained_elapsed,\
  gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
  dram__throughput.avg.pct_of_peak_sustained_elapsed,\
  sm__warps_active.avg.pct_of_peak_sustained_active,\
  l1tex__data_bank_conflicts_pipe_lsu.sum \
  ./gemm_bench
```

- `--set full` 会把同一个 kernel 重放多次，很慢，只对已经确定要优化的 kernel 用。
- 采集需要权限。报错 `ERR_NVGPUCTRPERM` 时，用 root 运行，或者把驱动的 `NVreg_RestrictProfilingToAdminUsers` 设为 0 后重新加载驱动。
- 指标名以 `ncu --query-metrics` 的输出为准。上面的命令和下面表格里的指标名没有在开发机上运行验证过（那台机器的 MIG 切片上 `ncu` 不可用）。

**第一步看 Speed Of Light。** 报告的 GPU Speed Of Light Throughput 一栏有两个总括性的数字：`Compute (SM) Throughput` 和 `Memory Throughput`，分别是计算单元和访存单元相对各自峰值的忙碌程度。两者相比有三种情况，对应三类瓶颈：

**图 2-3　从 `ncu` 的读数判断瓶颈类型**

![](cuda_kernel_optimization/images/fig2-3_ncu_bottleneck.png)

| `ncu` 报告中的位置 | 读数 | 判断 | 对应的手段 |
|---|---|---|---|
| GPU Speed Of Light Throughput | `Memory Throughput` 明显高于 `Compute (SM) Throughput` | 访存受限 | 到 Memory Workload Analysis 看是哪个单元最忙 |
| | `Compute (SM) Throughput` 明显更高 | 计算受限 | 看各计算管线的利用率 |
| | 两者都不高 | 延迟受限 | 看 Warp State Statistics 的停顿原因和 Achieved Occupancy |
| Memory Workload Analysis | DRAM 吞吐接近满 | 显存带宽受限 | 合并访问、分块复用（3.3、3.4） |
| | L2 命中率高 | 数据来自 L2，显存带宽不是瓶颈 | — |
| | L1 / shared 吞吐高，Bank Conflicts 不为 0 | shared memory bank 冲突 | 调整地址模式（相邻线程读相邻的 16 字节）、填充、swizzle（3.6、3.7、3.10） |
| | L1 / shared 吞吐高，没有 bank 冲突 | shared memory 读取次数太多 | 寄存器分块（3.5） |
| Warp State Statistics | Stall Long Scoreboard 最多 | 在等全局内存 | 软件流水、更多 warp（3.8） |
| | Stall Short Scoreboard 最多 | 在等 shared memory | 减少读取、消除 bank 冲突（3.5 ~ 3.7） |
| | Stall Barrier 最多 | 在等 `__syncthreads()` | 减少同步次数（3.10） |
| Occupancy | Achieved Occupancy 低 | 寄存器或 shared memory 占用过多 | 调整分块（1.2） |
| Launch Statistics | Registers Per Thread | 寄存器用量 | 1.2 |

编译时加 `--ptxas-options=-v` 可以直接打印每个 kernel 的寄存器和 shared memory 用量。

### 2.4 正确性与计时

优化的每一步都必须同时满足两件事：结果仍然正确（与参考实现相比在容差之内），耗时确实下降。经验上最容易犯的错误是：改完之后快了一倍，结果是算错了。第 3.11 节的脚手架对每个 kernel 都做正确性校验和计时。

---

## 3 GEMM 逐步优化

### 3.1 问题定义与分析

计算 C = A × B，其中 A 为 M×K，B 为 K×N，C 为 M×N，均为行主序的 FP32。

```text
for (int m = 0; m < M; ++m) {
  for (int n = 0; n < N; ++n) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[m][k] * B[k][n];
    }
    C[m][n] = acc;
  }
}
```

- 总运算量：2·M·N·K 次浮点运算。
- 一个直观的实现是"每个线程负责 C 的一个元素"。此时每个线程要读 K 个 A 元素和 K 个 B 元素，完成 K 次 FMA：算术强度 = 2K / (2K × 4 字节) = 0.25 FLOP / Byte。这个值远低于 Orin 的脊点 26，所以朴素实现**必然是访存受限的**，哪怕访存完全合并也只能达到峰值的一个很小的比例。
- 出路是数据复用：一个 A 元素 A[m][k] 被同一行的 N 个 C 元素共用，一个 B 元素 B[k][n] 被同一列的 M 个 C 元素共用。如果让一组线程一起计算 C 的一个 BM × BN 的子块，那么每个读进来的 A 元素能被复用 BN 次，每个 B 元素能被复用 BM 次。

**图 3-1　两种线程分工：每个线程单独负责一个元素，与一组线程共同负责一个子块**

![](cuda_kernel_optimization/images/fig3-1_data_reuse.png)

把分块大小代入，全局内存层面的算术强度为：

```text
每计算一个 BM×BN×BK 的子块：
  运算量 = 2 · BM · BN · BK
  读取量 = 4 · (BM · BK + BK · BN)      // A 子块 + B 子块
  算术强度 = 2 · BM · BN / (2 · (BM + BN)) = BM · BN / (BM + BN)
```

| BM = BN | 算术强度 (FLOP/Byte) | 相对 Orin 脊点 26 |
|---|---|---|
| 32 | 16 | 访存受限 |
| 64 | 32 | 刚过线 |
| 128 | 64 | 计算受限（前提是 shared memory 和寄存器层面的效率跟得上） |

这解释了后文为什么分块选 128×128，也说明**分块不是越大越好**：过了脊点之后，瓶颈转移到 shared memory 带宽和延迟上，需要用别的手段解决。

### 3.2 总览

| 版本 | 引入的手段 | 针对的瓶颈 | 实测提升（4096³） |
|---|---|---|---|
| v0 | 朴素实现，每个线程一个输出 | — | 基准 |
| v1 | 调整线程映射，使访存合并 | 显存 sector 利用率 | 相对 v0 约 11 倍 |
| v2 | shared memory 分块 | 显存读取总量 | 1.6 倍（单独做提升有限，是 v3 / v4 的前提） |
| v3 | 一维寄存器分块（每个线程算一行上的多个输出） | shared memory 访问次数 | 1.5 倍 |
| v4 | 二维寄存器分块（每个线程算一个小矩阵） | shared memory 访问次数 | 1.5 倍 |
| v5 | 寄存器片段 + `float4` 向量化读 shared memory | 读 B 时的 bank 冲突（编译器已自动合并，见 3.7） | 没有提升 |
| v6 | 双缓冲 + `cp.async` 软件流水 | 全局内存延迟 | 1.1 倍 |
| v7 | Tensor Core（`wmma`，FP16 输入） | 指令吞吐上限 | 约 4 倍 |
| v8 | `mma.sync` + `ldmatrix` + swizzle + 多级 `cp.async` 流水 | shared memory 的装载效率、全局内存延迟 | 约 5 倍，达到 cuBLAS 的 91% |

"实测提升"是相对上一个版本的耗时之比，数据来自 7.1 节（A100 的一个 MIG 切片）。换一块芯片或换一个矩阵规模，每一步的收益都会不同：例如矩阵很小时瓶颈不在显存带宽上，v2 的收益会小得多。

### 3.3 v0 与 v1：访存合并

**v0：朴素实现。** 每个线程负责一个 C 元素，用 `x` 维度对应行、`y` 维度对应列：

```cpp
// 启动配置：block = (32, 32)，grid = ((M + 31) / 32, (N + 31) / 32)
__global__ void gemm_v0_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;   // x 维度对应行
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}
```

看一个 warp：32 个线程的 `threadIdx.x` 连续变化，所以 `row` 各不相同，`col` 相同。

- `A[row * K + k]`：32 个线程读 32 个不同的行，地址间隔 K × 4 字节。每次访存要读 32 个 sector，每个 sector 只用 4 字节，有效利用率 1/8。
- `B[k * N + col]`：32 个线程读同一个地址，硬件广播，没有浪费。
- `C[row * N + col]`：与 A 相同的问题，32 个 sector 各写 4 字节。

**v1：把两个维度对调。** 让 `x` 维度（warp 内连续的那个维度）对应列：

```cpp
// 启动配置：block = (32, 32)，grid = ((N + 31) / 32, (M + 31) / 32)
__global__ void gemm_v1_coalesced(int M, int N, int K, const float* A, const float* B, float* C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;   // x 维度对应列
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
  }
}
```

计算逻辑完全没变，只是线程到数据的映射变了。此时一个 warp 内 `col` 连续：

- `B[k * N + col]`：32 个线程读连续的 128 字节，4 个 sector 全部用满。
- `A[row * K + k]`：同一个地址，广播。
- `C[row * N + col]`：连续的 128 字节。

**图 3-2　v0 与 v1 的访存对比：计算相同，只是线程到数据的映射不同**

![](cuda_kernel_optimization/images/fig3-2_coalescing_v0_v1.png)

**这一步的结论：在 CUDA 里，"哪个线程负责哪个数据"的映射方式本身就是一个需要设计的优化点。** 排版布局（NHWC 与 NCHW、行主序与列主序）对性能影响很大，根本原因就在这里。

v1 仍然是访存受限的，因为每个线程仍然要读 2K 个数做 K 次 FMA，算术强度没有变，只是每次读的效率提高了。

### 3.4 v2：shared memory 分块

让一个 block 负责计算 C 的 32×32 子块。每次迭代把 A 的 32×32 子块和 B 的 32×32 子块搬进 shared memory，然后 block 内的 32×32 个线程各自从中取数做乘加：

```cpp
constexpr int TILE = 32;

// 启动配置：block = (32, 32)，grid = ((N + 31) / 32, (M + 31) / 32)
__global__ void gemm_v2_smem(int M, int N, int K, const float* A, const float* B, float* C) {
  __shared__ float As[TILE][TILE];   // A 子块：行是 m，列是 k
  __shared__ float Bs[TILE][TILE];   // B 子块：行是 k，列是 n

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  float acc = 0.0f;

  for (int t = 0; t < K; t += TILE) {
    // 每个线程各搬一个 A 元素和一个 B 元素。越界处补 0，0 不影响累加结果。
    As[ty][tx] = (row < M && t + tx < K) ? A[row * K + t + tx] : 0.0f;
    Bs[ty][tx] = (t + ty < K && col < N) ? B[(t + ty) * N + col] : 0.0f;
    __syncthreads();   // 等所有线程都搬完

    #pragma unroll
    for (int k = 0; k < TILE; ++k) {
      acc += As[ty][k] * Bs[k][tx];
    }
    __syncthreads();   // 等所有线程都读完，下一轮才能覆盖
  }

  if (row < M && col < N) {
    C[row * N + col] = acc;
  }
}
```

说明：

- **两个 `__syncthreads()` 都不能省。** 第一个保证数据搬完再开始计算；第二个保证本轮计算读完之后，下一轮才能覆盖 shared memory。漏掉第二个是最常见的竞争错误，而且它不一定每次都表现出来。
- **搬运时的全局访存是合并的。** 一个 warp 内 `tx` 连续，A 搬的是同一行上连续的 32 个元素，B 搬的是同一行上连续的 32 个元素。
- **计算时读 shared memory 没有 bank 冲突。** `As[ty][k]`：warp 内 `ty` 相同，读同一个字，硬件广播。`Bs[k][tx]`：warp 内 `tx` 连续，落在 32 个不同的 bank 上。
- **shared memory 的访问模式与全局内存不同。** 同一个数据 `Bs[k][tx]`，搬运时希望线程间地址连续，计算时也希望地址连续；而 `As` 搬运时希望连续（按 `[ty][tx]` 存），计算时希望广播。当后面的版本对 A 的读取模式改变时，A 在 shared memory 里的存放方式也要跟着改变（v3 起 A 改为转置存放）。
- 这个最简版本要求 A 子块和 B 子块的行数、列数都等于 `TILE`，所以只适用于三个维度相等的分块。

**图 3-3　v2 的数据流，以及计算时的两种 shared memory 读取模式**

![](cuda_kernel_optimization/images/fig3-3_v2_smem.png)

**效果：** 从显存读取的总量大幅下降（A 的每个元素大约只从显存读 N / 32 次而不是 N 次，B 同理）。但是每个线程每做一次 FMA 仍然要从 shared memory 读 2 个数（共 8 字节），shared memory 层面的算术强度只有 2 ÷ 8 = 0.25 FLOP / Byte。A100 的 shared memory 每 SM 每周期提供 128 字节，FP32 单元每 SM 每周期做 64 次 FMA（128 FLOP），脊点是 1 FLOP / Byte。所以瓶颈从显存转移到了 shared memory，这就是单独做这一步提升有限的原因。这是按读取次数做的估算，没有用 `ncu` 确认（2.2 节）。

### 3.5 v3：一维寄存器分块

思路：让每个线程计算 C 的多个元素，这样从 shared memory 读出来的一个数可以在寄存器里被多次使用。

每个线程负责同一列上的 TM = 8 个元素（8 行 × 1 列）。每读一个 B 元素，与 8 个 A 元素分别相乘，得到 8 次 FMA：

```cpp
// 假设：M % BM == 0，N % BN == 0，K % BK == 0
template <int BM, int BN, int BK, int TM>
__global__ void gemm_v3_reg1d(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * BN;
  static_assert(BM * BK == NUM_THREADS, "每个线程恰好搬运一个 A 元素");
  static_assert(BK * BN * 2 == NUM_THREADS, "一半的线程各搬运一个 B 元素");

  __shared__ float As[BK][BM];   // A 子块转置存放：As[k][m] = A[行][k]
  __shared__ float Bs[BK][BN];   // B 子块原样存放：Bs[k][n] = B[k][列]

  const int tid = threadIdx.x;
  const int tx = tid % BN;                // 本线程负责的列（block 内）
  const int ty = tid / BN;                // 本线程负责的第一行（block 内，步长 TM）
  const int row = blockIdx.y * BM + ty * TM;
  const int col = blockIdx.x * BN + tx;

  float acc[TM] = {};
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    // A：线程编号 tid 拆成 (m, k)。warp 内 k 连续，全局访存合并。
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A[m * K + t + k];
    }
    // B：只让前一半的线程搬运。
    if (tid < BK * BN) {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B[(t + k) * N + n];
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k][tx];                 // 读一次，用 TM 次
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
```

以 BM = 128、BN = 64、BK = 8、TM = 8 启动（1024 个线程）。

- **为什么 A 要转置存放。** 计算时线程读的是 `As[k][ty * TM + m]`。warp 内 `ty` 相同，所以这 32 个线程读的是同一个字，硬件广播，没有 bank 冲突，也不占用 bank 的并发能力。如果不转置、按 `[m][k]` 存放，线程就要读同一列上的 8 个元素，地址间隔是 BK，会发生 bank 冲突。
- **每个线程每轮的 shared memory 读取：** 读 1 个 B 元素和 8 个 A 元素，共 9 次；对应 8 次 FMA。与 v2 的"2 次读对应 1 次 FMA"相比，shared memory 的访问次数减少到一半以下。
- **这里的边界处理从略。** 从 v3 开始，为了突出主线，假设 M、N、K 能被对应的分块整除，越界判断留给通用的库去做。脚手架里对不满足条件的规模会直接报错。

**图 3-4　寄存器分块：每轮 k 循环中每个线程的读取次数与乘加次数（v2 → v3 → v4）**

![](cuda_kernel_optimization/images/fig3-4_register_tiling.png)

**这一步的结论：一个数据从 shared memory 读出来之后，能被寄存器复用多少次，决定了 shared memory 带宽是不是瓶颈。**

v3 的不足是复用不对称：B 元素被复用了 8 次，A 元素只用了 1 次，读 8 次 A 才换来 8 次 FMA。

### 3.6 v4：二维寄存器分块

把复用做成对称的：每个线程负责 C 的一个 TM × TN = 4 × 4 的小块。每读 4 个 A 元素和 4 个 B 元素，做 4 × 4 = 16 次 FMA：A 元素每个被用 4 次，B 元素每个也被用 4 次。

```cpp
// 假设：M % BM == 0，N % BN == 0，K % BK == 0
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v4_reg2d(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NUM_THREADS, "每个线程恰好搬运一个 A 元素");
  static_assert(BK * BN == NUM_THREADS, "每个线程恰好搬运一个 B 元素");

  __shared__ float As[BK][BM];   // 转置存放：As[k][m] = A[行][k]
  __shared__ float Bs[BK][BN];   // 原样存放：Bs[k][n] = B[k][列]

  const int tid = threadIdx.x;
  const int thread_row = tid / (BN / TN);   // 本线程负责的小块所在行（以 TM 为单位）
  const int thread_col = tid % (BN / TN);   // 本线程负责的小块所在列（以 TN 为单位）

  float acc[TM][TN] = {};
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A[m * K + t + k];
    }
    {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B[(t + k) * N + n];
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
```

以 BM = BN = 128、BK = 8、TM = TN = 4 启动（1024 个线程）。这个配置下每个线程恰好搬运一个 A 元素和一个 B 元素。

线程到数据的映射如图 3-5。

**图 3-5　v4 的线程映射：每个线程负责 4 × 4，一行 32 个线程是一个 warp**

![](cuda_kernel_optimization/images/fig3-5_thread_mapping.png)


**shared memory 访问的量化分析。** 一个 warp 对应图 3-5 中的一行（`thread_row` 相同，`thread_col` 为 0 ~ 31）。按源代码的写法：

- `As[k][thread_row * TM + m]`：32 个线程读同一个字，硬件广播，占 1 个周期。
- `Bs[k][thread_col * TN + n]`：固定 n 时，32 个线程读 32 个不同的字，地址间隔 TN = 4 个字。bank 编号 = 字地址 mod 32，这 32 个字落在 8 个 bank 上，每个 bank 被访问 4 次。如果按 4 次独立的 32 位读取执行，每一次都是**4 路 bank 冲突**，占 4 个周期。

按这个算法，每个 k 要占 4 × (1 + 4) = 20 个周期的 shared memory 时间。**但编译器生成的指令不是这样。** 用 `cuobjdump -sass` 查看编译结果，v4 的主循环里，同一个线程读取的相邻 4 个字已经被编译器合并成一条 128 位的读取指令（`LDS.128`），每个 k 读 A、读 B 各一条。128 位读取怎样判定 bank 冲突，见 3.7 节。

**这一步的结论：二维分块让 shared memory 的读取量减少了（TM + TN 次读对应 TM × TN 次 FMA）。** 这些读取要占多少个周期，取决于编译器实际生成的指令和它访问的地址，不能直接按源代码里的读取次数计算。


### 3.7 v5：寄存器片段与 `float4` 向量化读取

两个改动：

1. 从 shared memory 读出的数先放进寄存器（片段），再计算。编译器通常会做这种提升，但显式写出来更容易看出意图，也更稳定。
2. B 的 4 个元素用一个 `float4` 一次读出。

```cpp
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
  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;

  for (int t = 0; t < K; t += BK) {
    {
      const int m = tid / BK;
      const int k = tid % BK;
      As[k][m] = A[m * K + t + k];
    }
    {
      const int k = tid / BN;
      const int n = tid % BN;
      Bs[k][n] = B[(t + k) * N + n];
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
      // 一次读 4 个连续的元素
      *reinterpret_cast<float4*>(b_frag) =
          *reinterpret_cast<const float4*>(&Bs[k][thread_col * TN]);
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
    // 写回也用 float4：一个 warp 一次写连续的 128 个字节
    *reinterpret_cast<float4*>(C_tile + m * N) = *reinterpret_cast<const float4*>(acc[m]);
  }
}
```

仍然以 128、128、8、4、4 启动。

**为什么读 B 时没有 bank 冲突。** bank 按 4 字节的字划分，每个 bank 每周期送出一个字。一条 128 位的读取指令（`LDS.128`）里，一个 warp 的 32 个线程共读 128 个字。硬件把它分成 4 个阶段（phase），每个阶段服务 8 个线程，bank 冲突只在同一个阶段的 8 个线程之间判定。

- **相邻线程读相邻的 16 字节**（v4 编译后的指令，也就是 v5 的写法）：每个阶段的 8 个线程读 8 × 4 = 32 个字，正好落在 32 个不同的 bank 上，没有冲突。每个阶段 1 个周期，一条指令共 4 个周期，这也是 512 字节 ÷ 每周期 128 字节的下限。
- **线程之间步长 16 个字**（例如把 `float4` 的下标写成 `4 * threadIdx.x`）：同一个阶段的 8 个线程只落在 8 个 bank 上，每个 bank 被访问 4 次，每个阶段要 4 个周期，一条指令共 16 个周期。

所以消除冲突的是"相邻线程访问相邻的 16 字节"这个地址模式，不是 `float4` 这个类型本身。在开发机上实测，程序是 `smem_bank_probe.cu`（32 个 warp 反复读同一种模式，统计每条 warp 级读取占用的周期数）：

| 读 shared memory 的方式 | 一条 warp 级读取的周期数 | 读取的字节数 | 每周期字节数 |
|---|---|---|---|
| 每次读 1 个字，相邻线程读相邻的字 | 1.6 | 128 | 80 |
| 每次读 1 个字，线程之间步长 4 个字 | 4.0 | 128 | 32 |
| 每次读 16 字节，相邻线程读相邻的 16 字节 | 4.2 | 512 | 121 |
| 每次读 16 字节，线程之间步长 16 个字 | 16.0 | 512 | 32 |
| 每次读 16 字节，线程之间步长 128 个字 | 32.0 | 512 | 16 |

第 2 行和第 4 行对比：步长不合适时，`float4` 没有消除冲突，每个周期搬运的字节数与标量步长读取一样，一条指令花的时间却是 4 倍。

**图 3-6　三种地址模式下，一个 warp 访问的 bank**

![](cuda_kernel_optimization/images/fig3-6_bank_conflict.png)

**实测 v5 与 v4 基本持平**（见 3.2 节），原因就在这里：v4 编译后已经自动完成了合并，v5 只是把编译器已经在做的事情在源代码里写了出来。两个版本的主循环都是 16 条 `LDS.128` 加 128 条 `FFMA`，读取指令相同。

加上搬运阶段的优化空间：全局内存到 shared memory 的搬运目前每个线程搬 1 个 4 字节的数。用 `float4` 搬运（每个线程搬 16 字节，相应的分块参数要调整）可以进一步减少访存指令数。

**这一步的结论：有没有 bank 冲突由地址模式决定。相邻线程访问相邻的 16 字节时，128 位读取没有冲突；线程之间的步长不是 16 字节时照样冲突。** 向量化读取能减少指令条数，但判断它的效果要看编译器实际生成的指令：源代码里相邻的几次标量读取，可能已经被编译器合并了。

### 3.8 v6：双缓冲与 `cp.async` 软件流水

到目前为止，每一轮迭代的流程是串行的：发出全局内存读取 → 等待数据到达 → 写入 shared memory → 同步 → 计算。等待全局内存的这段时间，如果 block 里没有其他 warp 可以运行（1024 线程的 block 在 Orin 上每个 SM 只能驻留 1 个，occupancy 为 2/3），计算单元就是空闲的。

改进：准备两块 shared memory 缓冲区。在计算第 t 块的同时，让第 t + 1 块的数据在后台传输。

**图 3-7　v5 与 v6 的时间线对比：双缓冲把搬运藏到计算后面**

![](cuda_kernel_optimization/images/fig3-7_double_buffer.png)

```cpp
#include <cuda_pipeline_primitives.h>

template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_v6_pipeline(const float* A, const float* B, float* C, int M, int N, int K) {
  constexpr int NUM_THREADS = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NUM_THREADS && BK * BN == NUM_THREADS);
  static_assert(TN % 4 == 0);

  __shared__ float As[2][BK][BM];   // [缓冲区编号][k][m]
  __shared__ float Bs[2][BK][BN];   // [缓冲区编号][k][n]

  const int tid = threadIdx.x;
  const int thread_row = tid / (BN / TN);
  const int thread_col = tid % (BN / TN);
  // 搬运用的固定坐标
  const int a_m = tid / BK;
  const int a_k = tid % BK;
  const int b_k = tid / BN;
  const int b_n = tid % BN;

  float acc[TM][TN] = {};
  const float* A_block = A + blockIdx.y * BM * K;
  const float* B_block = B + blockIdx.x * BN;
  const int num_tiles = K / BK;

  // 一个步骤的搬运：把第 tile 块装进缓冲区 buf
  auto load_tile = [&](int tile, int buf) {
    const int offset = tile * BK;
    __pipeline_memcpy_async(&As[buf][a_k][a_m], &A_block[a_m * K + offset + a_k], sizeof(float));
    __pipeline_memcpy_async(&Bs[buf][b_k][b_n], &B_block[(offset + b_k) * N + b_n], sizeof(float));
  };

  // 一个步骤的计算：使用缓冲区 buf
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

  // 预取第 0 块
  load_tile(0, 0);
  __pipeline_commit();

  for (int tile = 0; tile < num_tiles; ++tile) {
    const int cur = tile & 1;

    __pipeline_wait_prior(0);   // 等第 tile 块到达
    __syncthreads();            // 并让所有线程都看到

    if (tile + 1 < num_tiles) {
      load_tile(tile + 1, cur ^ 1);   // 发出下一块的搬运，不等待
      __pipeline_commit();
    }

    compute_tile(cur);

    __syncthreads();            // 所有线程读完当前缓冲区，下一轮才能覆盖它
  }

  float* C_tile = C + (blockIdx.y * BM + thread_row * TM) * N + blockIdx.x * BN + thread_col * TN;
  for (int m = 0; m < TM; ++m) {
    *reinterpret_cast<float4*>(C_tile + m * N) = *reinterpret_cast<const float4*>(acc[m]);
  }
}
```

要点：

- **`cp.async` 的作用。** 普通的"读到寄存器再写 shared memory"需要两步，并且要占用寄存器。`cp.async` 让数据从全局内存直接进入 shared memory，由硬件完成，不经过寄存器。它在 Ampere（含 Orin）及之后的架构上可用；`__pipeline_*` 是 CUDA 提供的封装，在更早的架构上会退化为普通的拷贝。
- **三级同步的时序。** 循环开头的等待和同步保证当前块的数据已经到齐；循环末尾的同步保证所有线程都读完了当前缓冲区。下一轮迭代会往另一块缓冲区写入，不会覆盖正在读的数据。
- **这是两级流水。** 生产级实现一般用 3 ~ 4 级（多级缓冲），并用 `cp.async.wait_group` 只等待必要的那一级，使得计算始终有数据可用。
- **条件与局限。** 这里的分块参数下每个线程只搬运 4 字节，`cp.async` 的效率没有完全发挥（它一次最多搬 16 字节）。真实实现会让每个线程搬 16 字节。shared memory 的用量也翻倍了，会降低 occupancy，需要权衡。

**这一步的结论：当瓶颈是"等数据"时，用更多的驻留 warp 或者软件流水都可以隐藏延迟。** occupancy 已经被寄存器或 shared memory 用量限制住的时候，软件流水是主要的办法。

### 3.9 v7：Tensor Core

到 v6 为止，每次 FMA 都由 CUDA Core 执行。换到 Tensor Core 之后，一条指令完成一个 16×16×16 的小矩阵乘加，而且每个线程持有的寄存器片段被多个输出共用。

下面用 `wmma`（WMMA API）来写。它是 Tensor Core 的简化接口：只需要声明片段（fragment）类型、把数据装进片段、调用 `mma_sync`，不需要了解每个线程具体持有矩阵的哪个元素。输入为 FP16，累加器和输出为 FP32。

```cpp
#include <mma.h>

// 假设：M % BM == 0，N % BN == 0，K % BK == 0
template <int BM, int BN, int BK>
__global__ void gemm_v7_wmma(const __half* A, const __half* B, float* C, int M, int N, int K) {
  using namespace nvcuda;
  constexpr int WMMA_M = 16;
  constexpr int WMMA_N = 16;
  constexpr int WMMA_K = 16;
  constexpr int NUM_WARPS = 8;
  constexpr int WARP_ROWS = 2;                       // 8 个 warp 排成 2 行 × 4 列
  constexpr int WARP_COLS = 4;
  constexpr int WARP_TILE_M = BM / WARP_ROWS;        // 每个 warp 负责的行数
  constexpr int WARP_TILE_N = BN / WARP_COLS;        // 每个 warp 负责的列数
  constexpr int FRAG_M = WARP_TILE_M / WMMA_M;       // warp 负责的区域包含几个 16×16 片段
  constexpr int FRAG_N = WARP_TILE_N / WMMA_N;
  constexpr int NUM_THREADS = NUM_WARPS * 32;
  constexpr int A_CHUNKS = BM * BK / 8;   // 以 16 字节（8 个 half）为单位搬运
  constexpr int B_CHUNKS = BK * BN / 8;
  static_assert(A_CHUNKS % NUM_THREADS == 0 && B_CHUNKS % NUM_THREADS == 0);
  static_assert(WARP_TILE_M % WMMA_M == 0 && WARP_TILE_N % WMMA_N == 0 && BK % WMMA_K == 0);

  __shared__ __align__(16) __half As[BM][BK];   // A 子块：行主序，As[m][k]
  __shared__ __align__(16) __half Bs[BK][BN];   // B 子块：行主序，Bs[k][n]

  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int warp_row = warp_id / WARP_COLS;
  const int warp_col = warp_id % WARP_COLS;

  // 累加器片段：每个线程持有一部分 C 的元素，具体位置由硬件决定，不需要关心
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[FRAG_M][FRAG_N];
  for (int m = 0; m < FRAG_M; ++m) {
    for (int n = 0; n < FRAG_N; ++n) {
      wmma::fill_fragment(acc[m][n], 0.0f);
    }
  }

  const __half* A_block = A + static_cast<long long>(blockIdx.y) * BM * K;
  const __half* B_block = B + static_cast<long long>(blockIdx.x) * BN;

  for (int t = 0; t < K; t += BK) {
    // 搬运：每个线程每次搬 16 字节。先从全局内存读到寄存器，再写入 shared memory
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
        // 从 shared memory 装载片段：给出起始地址和行间距（以元素计）
        wmma::load_matrix_sync(a_frag[m], &As[warp_row * WARP_TILE_M + m * WMMA_M][k], BK);
      }
      #pragma unroll
      for (int n = 0; n < FRAG_N; ++n) {
        wmma::load_matrix_sync(b_frag[n], &Bs[k][warp_col * WARP_TILE_N + n * WMMA_N], BN);
      }
      // a_frag[m] 被 FRAG_N 次乘加共用，b_frag[n] 被 FRAG_M 次乘加共用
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

  // 写回全局内存
  for (int m = 0; m < FRAG_M; ++m) {
    for (int n = 0; n < FRAG_N; ++n) {
      const long long c_row = blockIdx.y * BM + warp_row * WARP_TILE_M + m * WMMA_M;
      const long long c_col = blockIdx.x * BN + warp_col * WARP_TILE_N + n * WMMA_N;
      wmma::store_matrix_sync(&C[c_row * N + c_col], acc[m][n], N, wmma::mem_row_major);
    }
  }
}
```

以 BM = BN = 128、BK = 16 启动（256 个线程）。每个 warp 负责 64×32 的区域，持有 4 × 2 = 8 个累加器片段。

**图 3-8　v7 的 warp 分块：8 个 warp 分摊 128 × 128，每个 warp 负责 64 × 32**

![](cuda_kernel_optimization/images/fig3-8_wmma_tiling.png)

要点：

- **warp 级分块（warp tiling）。** 一个 warp 负责的区域里包含多个 16×16 的片段。装载一次 A 片段，可以与 2 个不同的 B 片段相乘；装载一次 B 片段，可以与 4 个不同的 A 片段相乘。这是 v4 "二维寄存器分块"思想在 warp 一级的重复：复用的层次从"线程"上升到"warp"，因为现在操作数（片段）是整个 warp 共享的。
- **数据类型与精度。** Tensor Core 面向低精度输入：这里输入是 FP16、累加器是 `float`。FP16 的乘积在 `float` 中是精确的，误差只来自求和顺序，结果的相对误差在 1e-6 量级。把片段的元素类型换成 `float` 可以使用 TF32（尾数 10 位），精度低于 FP32；CUDA 11.4 的 `wmma` 片段还不支持 TF32，需要更新的 CUDA 版本。
- **shared memory 的装载方式比计算更重要。** 例子里的搬运和装载都写成了最简单的形式。`load_matrix_sync` 在行间距为 16 或 128 个元素时会发生 bank 冲突，真实的实现会对 shared memory 里的元素位置做重新排列（swizzle），让一个 warp 一次装载的元素恰好落在不同的 bank 上。这正是 CUTLASS 中 `Swizzle` 这一类工具的作用。
- **`wmma` 与 `mma` 的关系。** `wmma` 是方便的接口；更底层的 `mma.sync` 指令（如 `m16n8k16`）让程序员直接管理每个线程持有的元素，可以榨取更多性能，但复杂度明显更高。CUTLASS 使用的是后者。

**这一步的结论：到了 Tensor Core 这一层，优化的重心从"计算怎么安排"转移到了"数据怎么摆放"。** kernel 的主要复杂度在于 shared memory 的布局、全局内存到 shared memory 的拷贝方式、以及流水线的级数。这些部分与具体的算子关系不大，可以抽象成可复用的组件。

### 3.10 v8：`mma.sync` + `ldmatrix` + swizzle + 多级流水

v7 实测 6.7 TFLOPS，约为 cuBLAS 的 18%。瓶颈不在 Tensor Core 本身，而在数据送往它的路径上：

| v7 的问题 | 后果 | v8 的做法 |
|---|---|---|
| `load_matrix_sync` 直接读行主序的 B 子块，每行 256 字节：一个片段的 8 行落在相同的 bank 上 | shared memory 读取发生 8 路冲突 | swizzle + `ldmatrix` |
| 搬运先经过寄存器；每块 K 两次 `__syncthreads()`，搬运与计算串行 | 显存延迟完全暴露 | `cp.async` + 多级缓冲区 |
| 每个 warp 负责 64×32，装载一次 B 片段只与 2 个 A 片段相乘 | 装载次数相对 mma 偏多 | 每个 warp 负责 64×64，一次装载对应 4 个或 8 个片段 |
| 每次迭代重新计算 shared memory 地址 | 整数指令与 mma 争抢发射时机 | 地址在循环外算好 |

完整代码在 `gemm_fp16_mma.cuh`，下面按四个改动分别说明。

**1. `mma.sync`：自己管理寄存器片段。** `wmma` 把"每个线程持有矩阵的哪些元素"隐藏了起来；`mma.sync` 把它交给程序员。一条 `m16n8k16` 指令完成 16×16 乘 16×8 的乘加，由一个 warp 的 32 个线程共同完成，操作数和结果都在寄存器里：

```cpp
// D = A x B + D。A 为 16x16（4 个 32 位寄存器），B 为 16x8（2 个寄存器），D 为 16x8（4 个 float）
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
```

一个线程持有 A 的 8 个元素、B 的 4 个元素、D 的 4 个元素，位置由硬件规定：

| 片段 | 记 lane = g * 4 + t（g = 0 ~ 7，t = 0 ~ 3） | 每个线程持有的元素 |
|---|---|---|
| A（16×16） | 4 个寄存器 | `(g, 2t)`、`(g, 2t+1)`，以及 m 加 8、k 加 8 的对应位置 |
| B（16×8） | 2 个寄存器 | `(2t, g)`、`(2t+1, g)`，以及 k 加 8 的对应位置 |
| D（16×8） | 4 个 `float` | `(g, 2t)`、`(g, 2t+1)`、`(g+8, 2t)`、`(g+8, 2t+1)` |

这些位置不是随意定的：它们正好是 `ldmatrix` 装载之后数据在寄存器里的位置。

**图 3-9　`mma.sync.m16n8k16` 的片段布局：每个线程持有 A 的 8 个、B 的 4 个、D 的 4 个元素**

![](cuda_kernel_optimization/images/fig3-9_mma_fragment.png)

**2. `ldmatrix`：一条指令为整个 warp 装载片段。** 每个线程给出一个 shared memory 地址（某个 8×8 矩阵的一行，16 字节），指令把 4 个 8×8 矩阵直接装进寄存器，并且按照 `mma.sync` 要求的布局分配到各个线程：

```cpp
// 一次装载四个 8x8 的 16 位矩阵。lane 8 * i ~ 8 * i + 7 给出第 i 个矩阵 8 行的地址；
// 装入之后，本线程的 reg[i] 是它在 mma 中需要的第 i 个矩阵的那一部分
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&reg)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(addr));
}
```

- **A** 是行主序的 (M, K)，与 `mma.sync` 要求的"行主序 A"一致，用 `ldmatrix.x4` 一次装载 4 个矩阵，得到一个 16×16 的 A 片段。
- **B** 在内存里是行主序的 (K, N)，而 `mma.sync` 要求"列主序 B"，即每个线程持有沿 k 方向相邻的两个元素。用带 `.trans` 的 `ldmatrix` 在装载时转置，不需要在寄存器里做交换。

**3. swizzle：让一次 `ldmatrix` 没有 bank 冲突。** `ldmatrix` 读取时，8 个线程访问 8 行的同一个 16 字节列。如果每行的长度是 16 字节的整数倍且不打乱，这 8 个地址对 128 字节取模的结果相同，落在同一组 bank 上。办法是在写入时把每一行的 16 字节块（chunk）编号与行号做异或：

```cpp
// A 子块的 (行, chunk) 对应的 swizzle 后的 chunk 编号。以 8 行为一组，组内对 chunk 编号做异或
__device__ __forceinline__ static int a_smem_chunk(int row, int chunk) {
  if (A_ROW_CHUNKS >= 8) {
    return row * A_ROW_CHUNKS + (chunk ^ (row % 8));
  }
  // 每行不足 8 个 chunk 时，改为把相邻的 8 / A_ROW_CHUNKS 行看成一组（共 128 字节）
  constexpr int ROWS_PER_LINE = 8 / A_ROW_CHUNKS;
  return (row / ROWS_PER_LINE) * 8 + (row % ROWS_PER_LINE) * A_ROW_CHUNKS +
         (chunk ^ ((row / ROWS_PER_LINE) % A_ROW_CHUNKS));
}
```

- **写入不受影响。** 同一行的 chunk 仍然连续存放，搬运时相邻线程写连续的地址。
- **读取落在不同的 bank 上。** 读取时行号与 chunk 编号异或，8 行的同一个 chunk 被分散到 8 个不同的位置。
- **BK = 32 时要换一种异或方式。** A 子块每行只有 32 个 half（4 个 chunk，64 字节），直接用行号异或，第 r 行和第 r + 4 行会得到相同的 chunk 编号，形成 2 路冲突。改为把相邻的两行看成一组（共 128 字节），用"组内第几行"去异或。
- **地址要在循环外算好。** swizzle 之后的地址与行号有关，不是简单的"基地址 + 行号 × 行距"。但主循环中每级的操作完全相同，所以把每个 `ldmatrix` 的地址在循环外算一遍，存进数组，循环内只加一个"当前是第几级"的偏移。

**图 3-10　swizzle：读同一列时，8 个地址落在 8 个不同的位置上**

![](cuda_kernel_optimization/images/fig3-10_swizzle.png)

**4. 多级流水。** 与 v6 相比有三点变化：

```cpp
float acc[M_TILES][N_TILES][4] = {};
// 预取前 STAGES - 1 块
for (int s = 0; s < STAGES - 1; ++s) {
  if (s < num_tiles) {
    load_stage(s, s);       // 第 s 块数据写入第 s 级缓冲区
  }
  cp_async_commit();
}

for (int tile = 0; tile < num_tiles; ++tile) {
  const int cur = tile % STAGES;
  // 已经提交 STAGES - 1 组；等其中最多 STAGES - 2 组未完成，即第 tile 块已经到达
  cp_async_wait<STAGES - 2>();
  __syncthreads();

  // 第 tile + STAGES - 1 块写入上一轮刚计算完的缓冲区
  const int lt = tile + STAGES - 1;
  const int ls = lt % STAGES;
  const bool valid = lt < num_tiles;

  for (int ks = 0; ks < K_STEPS; ++ks) {
    uint32_t a[M_TILES][4];
    uint32_t b[N_TILES][2];
    load_frags(ks, cur * stage_bytes, a, b);
    if (ks == 0 && valid) {
      load_stage(lt, ls);   // 搬运在同步之后立即发出
    }
    mma_all(acc, a, b);
  }
  cp_async_commit();        // 即使没有搬运也提交，保证每轮提交的组数一致
}
```

- **级数更多。** 缓冲区从 2 级增加到 3 ~ 4 级，一次等待可以容忍更多组未完成的拷贝。
- **每轮只有一处同步。** 搬运写入的是上一轮计算用的缓冲区 `ls`，本轮读的是 `cur`，两者不同。上面的 `__syncthreads()` 既保证第 `tile` 块数据可读，又保证所有线程都已经读完 `ls`，所以计算之后不需要再同步。
- **搬运尽早发出。** 搬运放在同步之后、计算之前，越早发出越能藏在计算后面。

**图 3-11　4 级流水的缓冲区：计算与搬运错开使用不同的级**

![](cuda_kernel_optimization/images/fig3-11_pipeline.png)

**效果。** 在同一台设备上（A100 的 14 个 SM 的切片），4096³ 的结果如下：

| 配置（BM×BN×BK，级数，warp 排列） | TFLOPS | 说明 |
|---|---|---|
| v7 `wmma` | 6.7 | 对照 |
| v8：128×256×32，3 级，2×4 | 25.4 | CUTLASS 为 sm_80 推荐的常用配置 |
| v8：128×256×32，4 级，2×4 | 25.6 |  |
| v8：128×256×64，2 级，2×4 | 29.0 | |
| v8：128×128×32，4 级，2×2 | **34.2** | 最快 |
| CUTLASS：128×256×32，3 级 | 36.6 | 见 4.2 节 |
| cuBLAS FP16 → FP32 | 37.5 | 上限的参照 |

手写的 v8 达到 cuBLAS 的 91%、CUTLASS 的 93%，没有超过 CUTLASS。所有 v8 配置的寄存器用量都是 254 个：每个线程有 128 个累加器，剩下的要放操作数片段、地址和循环变量，编译器的调度余地很小。在这台设备上 128×128 的配置更快，原因没有用 `ncu` 确认。两种配置下每个 SM 驻留的 warp 数相同（8 个），区别是 128×128 的配置每个 SM 驻留 2 个 block，一个 block 等待数据时另一个 block 可能继续计算。要再提高，需要用更多的寄存器在 `ldmatrix` 与 `mma` 之间做缓冲，并根据 `ncu` 的停顿原因调整，这部分留作练习。

### 3.11 编译、校验与计时

v0 ~ v7 的 kernel 在 `gemm_kernels.cuh`，v8 在 `gemm_fp16_mma.cuh`，脚手架是 `gemm_bench.cu`。对照用的 CuTe 和 CUTLASS 实现分别是 `gemm_cute.cu` 和 `gemm_cutlass.cu`（见第 4 章）。

这些文件、v8 的配置校验程序 `gemm_config_check.cu`、2.2 节和 3.7 节用的两个实测程序，连同编译脚本 `build.sh`，打包在附件 `cuda_kernel_optimization_src.tar.gz` 里。解压后先看 `README.md`，里面列出了每个文件对应的章节和运行方法。

脚手架的思路如下（完整代码以文件为准，这里省略了重复的部分）：

```cpp
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "gemm_kernels.cuh"

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    const cudaError_t err = (expr);                                             \
    if (err != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err), \
                   __FILE__, __LINE__);                                         \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

// 参考结果：CPU 上用 double 累加
void reference(int M, int N, int K, const std::vector<float>& A, const std::vector<float>& B,
               std::vector<float>& C) {
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(A[m * K + k]) * B[k * N + n];
      }
      C[m * N + n] = static_cast<float>(acc);
    }
  }
}

// 返回平均耗时（毫秒）。launch 负责把一次启动提交到 stream。
template <typename Launch>
float bench(Launch launch, cudaStream_t stream, int warmup = 5, int iters = 20) {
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

// 校验并计时一个 kernel
template <typename Launch>
void run_case(const char* name, int M, int N, int K, const std::vector<float>& h_A,
              const std::vector<float>& h_B, const std::vector<float>& h_ref, const float* d_A,
              const float* d_B, float* d_C, cudaStream_t stream, Launch launch, double tol) {
  const size_t bytes_C = static_cast<size_t>(M) * N * sizeof(float);
  CUDA_CHECK(cudaMemsetAsync(d_C, 0, bytes_C, stream));
  launch(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> h_C(M * N, 0.0f);
  CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
  double max_rel_err = 0.0;
  for (int i = 0; i < M * N; ++i) {
    const double denom = std::max(1.0, std::fabs(static_cast<double>(h_ref[i])));
    max_rel_err = std::max(max_rel_err, std::fabs(h_C[i] - h_ref[i]) / denom);
  }
  const bool ok = max_rel_err < tol;

  const float ms = bench(launch, stream);
  const double gflops = 2.0 * M * N * K / (ms * 1.0e6);
  std::printf("%-28s %-6s max_rel_err=%.2e  %8.3f ms  %8.1f GFLOPS\n", name, ok ? "OK" : "FAIL",
              max_rel_err, ms, gflops);
  if (!ok) {
    std::fprintf(stderr, "%s 校验失败：相对误差 %.3e 超过容差 %.1e\n", name, max_rel_err, tol);
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  const int M = (argc > 1) ? std::atoi(argv[1]) : 4096;
  const int N = M;
  const int K = M;

  std::printf("问题规模 M=N=K=%d\n", M);
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop = {};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("设备：%s，SM %d 个，计算能力 %d.%d，显存带宽约 %.1f GB/s\n", prop.name,
              prop.multiProcessorCount, prop.major, prop.minor,
              2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
  std::printf("提示：memoryBusWidth 对 LPDDR 的换算可能不准确，以 Datasheet 为准\n");

  // 从 v3 起的 kernel 不处理边界，只支持能被分块整除的规模
  if (M % 128 != 0 || N % 128 != 0 || K % 128 != 0) {
    std::fprintf(stderr, "本脚手架要求 M、N、K 都是 128 的倍数\n");
    return 1;
  }

  std::vector<float> h_A(static_cast<size_t>(M) * K);
  std::vector<float> h_B(static_cast<size_t>(K) * N);
  std::vector<float> h_ref(static_cast<size_t>(M) * N);
  for (auto& v : h_A) {
    v = static_cast<float>(std::rand()) / RAND_MAX - 0.5f;
  }
  for (auto& v : h_B) {
    v = static_cast<float>(std::rand()) / RAND_MAX - 0.5f;
  }
  reference(M, N, K, h_A, h_B, h_ref);

  const size_t bytes_A = h_A.size() * sizeof(float);
  const size_t bytes_B = h_B.size() * sizeof(float);
  const size_t bytes_C = h_ref.size() * sizeof(float);
  float* d_A = nullptr;
  float* d_B = nullptr;
  float* d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
  CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
  CUDA_CHECK(cudaMalloc(&d_C, bytes_C));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  const double tol_fp32 = 1.0e-4;
  const double tol_fp16 = 2.0e-2;   // FP16 输入、FP32 累加：误差来自累加，K = 4096 时最大绝对误差约为 3e-3

  run_case("v0 naive", M, N, K, h_A, h_B, h_ref, d_A, d_B, d_C, stream,
           [&](cudaStream_t s) {
             dim3 block(32, 32);
             dim3 grid((M + 31) / 32, (N + 31) / 32);
             gemm_v0_naive<<<grid, block, 0, s>>>(M, N, K, d_A, d_B, d_C);
           },
           tol_fp32);
  run_case("v1 coalesced", ... /* grid 改为 ((N + 31) / 32, (M + 31) / 32) */);
  run_case("v2 shared memory", ... /* grid 同 v1 */);
  run_case("v3 reg1d", ..., [&] { gemm_v3_reg1d<128, 64, 8, 8><<<grid, 1024, 0, s>>>(...); });
  run_case("v4 reg2d", ..., [&] { gemm_v4_reg2d<128, 128, 8, 4, 4><<<grid, 1024, 0, s>>>(...); });
  run_case("v5 float4", ...);
  run_case("v6 pipeline", ...);
  run_case("v7 wmma (FP16)", ..., tol_fp16);     // 输入是 FP16，需要另外准备 d_Ah、d_Bh
  run_case("v8 mma, 128x256x32, 3 级", ..., tol_fp16);
  run_case("v8 mma, 128x128x32, 4 级", ..., tol_fp16);

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}
```

编译与运行（把 `-arch` 换成目标设备的计算能力；这里的实测在 sm_80 上完成，没有在 Orin 上验证）：

```bash
nvcc -O3 -std=c++17 -arch=sm_80 -lineinfo --ptxas-options=-v gemm_bench.cu -o gemm_bench
./gemm_bench 4096
```

`main` 中各版本的具体启动配置如下（上面用 `...` 省略的部分）：

| 版本 | grid | block | 模板参数 |
|---|---|---|---|
| v0 | `((M + 31) / 32, (N + 31) / 32)` | `(32, 32)` | — |
| v1、v2 | `((N + 31) / 32, (M + 31) / 32)` | `(32, 32)` | — |
| v3 | `(N / 64, M / 128)` | `1024` | `<128, 64, 8, 8>` |
| v4、v5、v6 | `(N / 128, M / 128)` | `1024` | `<128, 128, 8, 4, 4>` |
| v7 | `(N / 128, M / 128)` | `256` | `<128, 128, 16>` |
| v8 | 见下 | `256` | `<128, 256, 32, 3, 2, 4>` |
| v8 | 见下 | `128` | `<128, 128, 32, 4, 2, 2>` |

v8 的模板参数依次是 BM、BN、BK、流水级数、warp 在 m 和 n 方向的个数；grid 是 `(N / BN, M / BM)`。v8 的 shared memory 用量超过 48 KB，启动前要调用 `mma_gemm_configure<...>()` 申请。

注意事项：

- **`--ptxas-options=-v`** 会在编译时打印每个 kernel 的寄存器数量和 shared memory 用量，可以用来核对 occupancy 的计算。
- **每个版本改完后，先看校验是否通过，再看耗时。** v7、v8 的输入是 FP16，误差比 FP32 路径大，容差单独设置。随附的 `gemm_bench.cu` 用 cuBLAS 的结果作参考，判据是"最大绝对误差 / K < 4e-6"：误差随 K 累积，按 K 归一化之后容差不随规模变化。
- **上线前用 `compute-sanitizer` 检查一遍。** `memcheck` 查显存和 shared memory 的越界访问，`racecheck` 查 shared memory 的竞争。它会明显拖慢运行，所以用小规模跑。
- **v8 需要 sm_80 及以上。** `mma.sync.m16n8k16` 和 `ldmatrix` 在 sm_75 引入，`cp.async` 在 sm_80 引入，Orin（sm_87）可以使用。
- **建议对每个版本采集一次 `ncu`**，对照 3.3 ~ 3.10 节的分析看显存带宽利用率、shared memory bank 冲突数、warp 停顿原因是否与预期一致。如果某个版本的数据与预期不符，先弄清楚原因再继续。

### 3.12 阶段小结

把 GEMM 的优化过程抽象出来，得到的是一个分层的框架：

| 层次 | 复用的单位 | 优化目标 | 主要手段 |
|---|---|---|---|
| 全局内存 → L2 | block | 减少显存读取量 | 分块（决定算术强度），调整 block 的调度顺序以提高 L2 命中率 |
| 全局内存 → shared memory | warp | 合并访问、向量化、隐藏延迟 | `float4`、`cp.async`、多级流水 |
| shared memory → 寄存器 | warp | 无 bank 冲突 | 填充、swizzle、调整地址模式（3.7） |
| 寄存器 → 计算单元 | 线程 / warp | 每次读取对应尽可能多的运算 | 寄存器分块、warp 分块、Tensor Core |
| 写回 | warp | 合并写入 | `float4` 写回、直接写到全局内存（避免经过 shared memory） |

每一层的手段都只对它那一层的瓶颈有效。这就是为什么第 2 章强调先判断瓶颈在哪一层。

---

## 4 走向通用库：CuTe / CUTLASS / CUB / Thrust

第 3 章的 v8 已经达到 cuBLAS 的九成以上，但它只处理 M、N、K 是 128 的倍数的方阵，分块是固定的。一个通用的 GEMM 还要按问题规模和设备选择分块、处理边界、支持各种数据类型和矩阵方向，并且每个算子都要重复做 swizzle、多级流水这些工作。所以 NVIDIA 把它们逐步抽象成了库。四个库的定位：

| 库 | 所在位置 | 定位 | 什么时候用 |
|---|---|---|---|
| Thrust | CUDA Toolkit 自带 | 标准模板库风格的**主机端**并行算法 | 数据整理、规约、排序、逐元素变换等非张量运算，追求开发速度 |
| CUB | CUDA Toolkit 自带（CCCL） | **设备端**的并行算法积木：warp 级、block 级、设备级 | 在自己的 kernel 里需要规约、扫描、排序等操作时 |
| CUTLASS | 独立开源库 | 基于 Tensor Core 的 GEMM / 卷积 / 注意力等模板集合 | 稠密矩阵乘类的算子，cuBLAS / cuDNN 不覆盖的布局或组合 |
| CuTe | CUTLASS 的一个子库 | 张量布局与分块的**代数工具**（Layout、Tile、Copy、MMA） | 手写高性能 kernel 时的底层工具，也是 CUTLASS 的基础 |

自底向上看：CuTe 提供描述数据布局和分块的语言，CUTLASS 在其上组合出完整的算子；CUB 提供算法积木，Thrust 在其上提供方便的高层接口。

### 4.1 CuTe：用"形状 + 步长"描述数据

CuTe（CUDA Templates）的核心抽象是 **Layout**：一个逻辑坐标到内存偏移的函数，由形状（shape）和步长（stride）组成。

```cpp
#include <cute/tensor.hpp>
using namespace cute;

// 行主序的 4×8 矩阵：坐标 (i, j) 对应的偏移是 i * 8 + j
auto row_major = make_layout(make_shape(Int<4>{}, Int<8>{}), make_stride(Int<8>{}, Int<1>{}));
// row_major(make_coord(2, 3)) 的值是 2 * 8 + 3 = 19

// 列主序的 4×8 矩阵：同样的数据，不同的解释方式
auto col_major = make_layout(make_shape(Int<4>{}, Int<8>{}), make_stride(Int<1>{}, Int<4>{}));
// col_major(make_coord(2, 3)) 的值是 2 + 3 * 4 = 14
```

CuTe 的几个重要观念，都可以对应回第 3 章：

| CuTe 中的概念 | 含义 | 对应第 3 章的内容 |
|---|---|---|
| Layout = Shape + Stride | 逻辑坐标到偏移的映射。形状和步长可以是嵌套的，用来表达"分块 + 块内偏移" | v4 中线程负责的 4×4 小块，就是一个嵌套的形状 |
| 嵌套 Layout | 把一个维度拆成两个子维度，例如把 128 个元素看成 32 组 × 4 个 | v5 的 `float4`：每 4 个连续元素作为一组读取 |
| Tile | 一个线程（或一个 warp）负责的逻辑区域 | v4 的 TM×TN，v7 的 warp 负责区域 |
| Tiled Copy | 线程到数据的映射方式 + 每个线程每次搬运的宽度 | v1 的线程映射、v5 的 `float4` |
| Swizzle | 在偏移计算中加入异或运算，重新排列元素在 shared memory 中的位置 | v7 中提到的 bank 冲突问题 |
| MMA Atom | Tensor Core 指令的抽象，包括每个线程持有操作数的哪些元素 | v7 的片段 |

CuTe 的价值在于：分块、搬运、计算这三件事的参数都是编译期常量，生成的代码与手写的一样高效，同时正确性由类型系统保证（例如线程映射是否覆盖了整个区域）。代价是学习曲线较陡，编译错误信息很长。学习顺序建议是：先理解 Layout，再理解 Tile 和 Tiled Copy，最后看 MMA。

#### 用 CuTe 重写 v8

随附的 `gemm_cute.cu` 用 CuTe 实现了与 v8 相同的 kernel：分块 128×128×32，4 级流水，4 个 warp 排成 2×2。v8 里手写的几样东西在这里都变成了类型：

```cpp
using namespace cute;
// shared memory 的布局：一个 swizzle 原子平铺成整个缓冲区（对应 v8 的 a_smem_chunk / b_smem_chunk）
auto sA = tile_to_shape(GMMA::Layout_K_SW64_Atom<TA>{}, make_shape(bM, bK, bP));    // (BLK_M, BLK_K, 流水级数)
auto sB = tile_to_shape(GMMA::Layout_MN_SW128_Atom<TA>{}, make_shape(bN, bK, bP));
// 搬运的分工：128 个线程排成 (32 行, 4 个 16 字节)，相邻线程读同一行里相邻的 16 字节
TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, TA>{},
                                  Layout<Shape<_32, _4>, Stride<_4, _1>>{},
                                  Layout<Shape<Shape<_4, _1>, Shape<_1, _8>>,
                                          Stride<Stride<_8, _0>, Stride<_0, _1>>>{});
// 计算的分工：一条 mma 指令 16 x 8 x 16，4 个 warp 排成 2 x 2
TiledMma mma = make_tiled_mma(SM80_16x8x16_F32F16F16F32_TN{}, Layout<Shape<_2, _2, _1>>{}, /* ... */);
```

4096³ 的实测结果是 29.0 TFLOPS，同配置的 v8 是 34.2 TFLOPS。改写过程中得到的几条经验：

- **搬运的线程分工决定访存是否合并。** 最初让每个线程包办 A 的一整行，相邻线程的地址相差一整行，只有 19.2 TFLOPS；改成上面的分工后是 27.8 TFLOPS。
- **对带 swizzle 的 shared memory 直接调用 `copy` 不会生成 `ldmatrix`。** CuTe 推导不出 swizzle 之后的对齐关系，只会生成逐个 16 位的读取。所以示例里仍然直接写 `ldmatrix` 指令，地址由布局算出。
- **带 swizzle 的布局不要用运行期的下标去切。** 在循环里写 `tAsA(_, _, _, s)` 时，地址计算全部落在循环里，寄存器溢出到局部内存，明显变慢。地址应当在循环外算好，循环内只加一个"第几级"的偏移。
- **写回要检查生成的指令。** `copy(tCrC, tCgC)` 对累加器生成的是每线程 128 条 32 位的存储；把相邻两列合并成 64 位之后是 64 条，4096³ 从 27.8 提高到 29.0 TFLOPS。
- **与 v8 的差距没有找到原因。** 两者的 shared memory 布局、线程分工、指令形式和顺序都已核对为一致。用去掉一部分操作的版本对比：只保留计算（`ldmatrix` + `mma`）时两者几乎一样快（4.15 ms 对 4.08 ms），只保留搬运和读取时也一样；搬运和 `mma` 同时存在时，CuTe 版慢约 18%。这台设备上 `ncu` 不可用，无法看停顿原因。

### 4.2 CUTLASS：组合式的 GEMM 模板

CUTLASS 把 GEMM 的实现拆成三层，与 3.12 节的框架一一对应：

| 层 | 职责 | 对应内容 |
|---|---|---|
| Threadblock level（主循环，Mainloop） | 一个 block 负责多大的输出、数据如何从全局内存搬运到 shared memory | 分块大小、`cp.async` / TMA、流水级数 |
| Warp level | 一个 warp 负责的区域、如何从 shared memory 装载片段 | warp 分块、swizzle |
| Thread level（数学指令） | 具体的乘加指令 | `mma` 指令的形状与数据类型 |

另外还有 Epilogue（尾声）部分，负责对累加结果做后处理并写回，例如加上偏置、乘以缩放系数、激活函数、转置输出。把后处理合并进 GEMM 的写回阶段，可以省掉一次全局内存的读写，这是融合的一种常见形式。

随附的 `gemm_cutlass.cu` 用 CUTLASS 实现 v8 所做的同一个 GEMM（FP16 输入、FP32 累加和输出）。分块、每个 warp 负责的区域、一条指令的形状、流水级数都是模板参数，CUTLASS 在编译期拼出与 v8 结构相同的 kernel：

```cpp
// 分块 128 x 128 x 32，每个 warp 负责 64 x 64 x 32，一条 mma 指令 16 x 8 x 16，流水 4 级
using Gemm = cutlass::gemm::device::Gemm<
    cutlass::half_t, cutlass::layout::ColumnMajor,     // A 的类型和方向
    cutlass::half_t, cutlass::layout::ColumnMajor,     // B
    float, cutlass::layout::ColumnMajor,               // C
    float,                                             // 累加器的类型
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,        // 使用 Tensor Core，面向 Ampere
    cutlass::gemm::GemmShape<128, 128, 32>,            // block 的分块
    cutlass::gemm::GemmShape<64, 64, 32>,              // warp 的分块
    cutlass::gemm::GemmShape<16, 8, 16>,               // 一条 mma 指令的形状
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,  // 尾声：alpha * acc + beta * C
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    4>;                                                // 流水级数

Gemm gemm;
typename Gemm::Arguments args({N, M, K}, {d_B, N}, {d_A, K}, {d_C, N}, {d_C, N}, {1.0f, 0.0f});
gemm.can_implement(args);          // 检查规模和对齐是否满足要求
gemm.initialize(args, workspace, stream);
gemm.run(stream);
```

注意参数里三个矩阵都选了列主序，问题规模是 (N, M, K)。本仓库的 A 是行主序的 (M, K)，B 是行主序的 (K, N)，而 CUTLASS 要求 A 沿 K 连续、B 沿 N 连续，两者对 B 的要求正好相反。把 C = A × B 两边同时转置为 Cᵀ = Bᵀ × Aᵀ：Bᵀ 是 (N, K)，它在内存里每列连续，正好是列主序；Aᵀ 同理；Cᵀ 与 C 是同一块内存。这样不需要搬动任何数据。

4096³ 的实测结果（TFLOPS）：

| 实现 | 分块 128×256×32，3 级 | 分块 128×128×32，4 级 |
|---|---|---|
| CUTLASS | **36.6** | 34.6 |
| 手写 v8 | 25.4 | 34.2 |
| cuBLAS FP16 → FP32（参照） | 37.5 | 37.5 |

用 128×128 的分块时，CUTLASS 与手写的 v8 基本持平；用 128×256 的分块时，CUTLASS 比手写的 v8 快 44%。手写的 v8 在 128×256 的分块下只有 25 TFLOPS 左右，原因没有用 `ncu` 确认。

使用 CUTLASS 时的大部分工作在于**选择参数**：分块形状、流水级数、数据类型和对齐要求。CUTLASS 自带一个性能剖析工具（`cutlass_profiler`），可以在目标硬件上穷举这些参数的组合，找出最快的一个。

学习 CUTLASS 的建议：先读它自带的示例代码（`examples/` 目录下的基本 GEMM 示例），在目标硬件上跑通并测出性能；再对照第 3 章理解各个模板参数对应的是哪一层的手法。

### 4.3 CUB：设备端的并行算法积木

CUB（CUDA Unbound）提供三个层次的并行算法原语，可以在自己的 kernel 里直接调用：

| 层次 | 作用范围 | 典型组件 | 数据如何被访问 |
|---|---|---|---|
| Warp 级 | 一个 warp | `WarpReduce`、`WarpScan`、`WarpSort` | 每个线程提供一个数据，结果通过 shuffle 指令在寄存器之间交换 |
| Block 级 | 一个 block | `BlockReduce`、`BlockScan`、`BlockRadixSort`、`BlockHistogram` | 每个线程提供一个数据，中间结果放在 shared memory |
| 设备级 | 整个设备 | `DeviceReduce`、`DeviceScan`、`DeviceRadixSort::SortPairs`、`DeviceSegmentedReduce`、`DeviceSelect` | 直接操作设备数组，由 CUB 决定启动哪些 kernel |

Block 级的用法示例（对一个 block 内的数据求和）：

```cpp
#include <cub/block/block_reduce.cuh>

constexpr int THREADS = 256;

__global__ void block_sum_kernel(const float* in, float* block_out, int n) {
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage temp_storage;   // 中间结果的空间，由 CUB 定义

  const int tid = threadIdx.x;
  const float thread_data = (blockIdx.x * THREADS + tid < n) ? in[blockIdx.x * THREADS + tid] : 0.0f;

  // block 内所有线程必须一起调用 reduce。total 在每个线程上的值相同
  const float total = BlockReduce(temp_storage).Sum(thread_data);

  if (tid == 0) {
    block_out[blockIdx.x] = total;
  }
}
```

设备级的用法示例（两段式调用：先查询需要的临时空间大小，再真正执行）：

```cpp
#include <cub/device/device_reduce.cuh>

float sum = 0.0f;
void* d_temp = nullptr;
size_t temp_bytes = 0;
// 第一次调用：只计算临时空间的大小
cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_out, n);
cudaMalloc(&d_temp, temp_bytes);
// 第二次调用：执行
cub::DeviceReduce::Sum(d_temp, temp_bytes, d_in, d_out, n);
```

使用 CUB 时需要知道的几点：

- **CUB 的实现把 3.12 节框架里的手法用在了"不规则"的运算上。** 例如 `WarpReduce` 把一个 warp 内 32 个线程的数据通过对数轮次的 shuffle 指令合并，全程不访问 shared memory 和全局内存。如果用 `atomicAdd` 把 32 个数加到一个地址上，则需要 32 次串行的全局内存操作。这就是"能不用原子操作就不用"的原因。
- **设备级的算法通常需要临时空间**，并且内部可能启动多个 kernel。把两段式调用写在循环里，就会在循环里反复分配、释放显存和启动 kernel。可以一次分配、重复使用。
- **迭代器（`TransformInputIterator`、`DiscardIterator` 等）可以把"对输入做变换"和"规约"融合成一个 kernel**，省去中间结果的读写。
- **不要重复实现这些功能。** 在 kernel 里需要对数据做规约、扫描、排序、去重时，先查 CUB 有没有现成的组件。

### 4.4 Thrust：主机端的并行算法

Thrust 的接口形式与 C++ 标准模板库相似，用迭代器和函数对象描述运算，由 Thrust 负责启动 kernel：

```cpp
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>

struct saxpy_functor {
  const float a;
  explicit saxpy_functor(float a_) : a(a_) {}
  __host__ __device__ float operator()(const float x, const float y) const {
    return a * x + y;
  }
};

void example() {
  const int n = 1 << 20;
  thrust::device_vector<float> x(n), y(n), keys(n);

  // y = a * x + y
  thrust::transform(x.begin(), x.end(), y.begin(), y.begin(), saxpy_functor(2.0f));

  // 不生成临时数组，直接求 x 的平方和。lambda 在设备端执行，不能对 device_vector 用 []，先取出裸指针
  const float* x_ptr = thrust::raw_pointer_cast(x.data());
  const double sum = thrust::transform_reduce(
      thrust::make_counting_iterator(0), thrust::make_counting_iterator(n),
      [=] __device__(int i) { return static_cast<double>(x_ptr[i]) * x_ptr[i]; },
      0.0, thrust::plus<double>());

  // 按键排序
  thrust::sort(keys.begin(), keys.end());
}
```

传给 Thrust 的 lambda 如果带有 `__device__` 标注（如上面的 `transform_reduce`），编译时要加上 `--extended-lambda`。

Thrust 提供的各种"花式迭代器"是它最有特色的部分：

| 迭代器 | 作用 | 对应 GEMM 优化中的思想 |
|---|---|---|
| `counting_iterator` | 产生 0, 1, 2, …，不占内存 | 把索引计算交给 kernel，省去先填充索引数组的步骤 |
| `transform_iterator` | 读取时对元素做变换 | 把变换与前后的运算融合 |
| `zip_iterator` | 把多个数组合并成元组序列 | 结构体数组（SoA）与数组结构体（AoS）之间的转换 |
| `permutation_iterator` | 按给定的索引数组读取元素（gather） | 改变线程到数据的映射 |
| `discard_iterator` | 写入的数据被丢弃 | 只关心规约结果，不保存中间值 |

Thrust 适合用来快速实现和验证各种数据整理的工作：筛选、排序、直方图统计、批量坐标变换等。它的局限也很明确：

- 它是通用的，没有针对具体的运算做寄存器分块或 Tensor Core 优化，所以计算密集型的部分应当交给 cuBLAS、cuDNN、CUTLASS 或者手写的 kernel。
- 每一个 Thrust 调用通常对应一个或多个 kernel，并且需要临时空间。如果一帧里有几十个很短的 Thrust 调用，启动开销和显存分配会占很大比例，这时需要合并调用或者改用 CUDA Graph。

Thrust、CUB、libcu++ 现在合并在同一个项目 CCCL（CUDA Core Compute Libraries）中一起维护，较新版本的 CUDA Toolkit 把 CUB 的迭代器统一到了 Thrust 的命名空间下，升级 Toolkit 版本时需要注意对应的迁移说明。

### 4.5 如何选择

```text
需要做的事是什么？
│
├─ 稠密矩阵乘、卷积、注意力
│    └─ cuBLAS / cuDNN / TensorRT 能覆盖吗？
│         ├─ 能 → 直接用
│         └─ 不能（特殊的布局、需要融合前后处理）→ CUTLASS
│
├─ 规约、扫描、排序、直方图等数据并行运算
│    └─ 在 kernel 内部 → CUB（warp 级 / block 级）
│       作为独立的步骤 → Thrust 或 CUB 设备级算法
│
└─ 访存模式特殊的运算（非规则网格、稀疏结构、自定义的融合）
     └─ 手写 kernel，按第 3 章的流程优化；复杂的部分借助 CuTe
```

实际情况通常是组合使用。例如一个点云处理流程：用 Thrust 或 CUB 做排序和筛选，用 CUB 做直方图统计，用 CUTLASS 做后面的全连接层，中间用一个手写的融合 kernel 做体素特征聚合。

---

## 5 通用检查清单

动手优化一个 kernel 之前和之后，逐项核对：

**访存**

- [ ] 全局内存的读取和写入是否合并（相邻线程访问相邻地址）
- [ ] 是否使用了向量化访问（`float4`、`int4`、128 位）；地址是否对齐
- [ ] 数据在全局内存中的布局是否与访问方式匹配（例如卷积特征图用 NHWC 而不是 NCHW）
- [ ] 同一份读取的数据能否被复用更多次（分块大小）
- [ ] 只读的数据是否可以走常量内存、纹理内存或者 `__ldg`
- [ ] 是否存在对全局内存的原子操作热点（多个线程写同一个地址）

**Shared memory**

- [ ] 是否存在 bank 冲突（用 `ncu` 查看）；能否用填充、swizzle 或调整线程映射解决
- [ ] 用量是否过大，导致每个 SM 能驻留的 block 数减少
- [ ] `__syncthreads()` 是否完整：写入之后、覆盖之前各需要一次

**延迟与并行度**

- [ ] Achieved Occupancy 是多少；寄存器和 shared memory 的用量是否是限制因素
- [ ] 主要的 warp 停顿原因是什么（长时间等待：全局内存；短时间等待：shared memory）
- [ ] 能否用软件流水（多级缓冲、`cp.async`）隐藏访存延迟
- [ ] grid 的大小是否足够让所有 SM 都有足够的 block 可做；最后一批 block 是否造成了拖尾

**指令**

- [ ] 是否有分支发散
- [ ] 循环内是否有可以提取到循环外的地址计算
- [ ] 是否使用了低精度的数据类型、`__restrict__`、`#pragma unroll` 等编译器提示
- [ ] 是否有寄存器溢出（`ncu` 中显示 local memory 的读写，或编译时寄存器数量超过上限）
- [ ] 稠密矩阵乘类的运算是否用上了 Tensor Core

**整体**

- [ ] kernel 之间的空隙：主机与设备的同步、启动开销（考虑 CUDA Graph、异步的内存拷贝）
- [ ] 相邻的 kernel 能否合并（融合），以减少中间结果写入全局内存
- [ ] 这个 kernel 在整体耗时中的占比是多少，优化它预期能带来多少整体收益

---

## 6 常见误区

| 误区 | 实际情况 |
|---|---|
| "把循环展开就能变快" | 展开增加了寄存器压力，可能降低 occupancy；只有在解决了主要瓶颈之后才有用 |
| "occupancy 越高越好" | occupancy 只影响延迟隐藏的能力。一个每个线程完成大量独立计算的 kernel，在较低的 occupancy 下也能达到峰值 |
| "访存合并之后就不会受显存带宽限制了" | 合并只提高每次传输的效率。总的读取量不变的话，仍然受带宽限制，需要通过复用来减少读取量 |
| "shared memory 一定比全局内存快" | shared memory 没有 bank 冲突时很快；有冲突时，一次访问需要多个周期。另外它的容量有限，会占用 occupancy |
| "计算结果正确，性能又提高了，说明优化成功" | 需要确认结果在足够严格的容差内正确（尤其是换了数据类型之后），并且在真实的规模和数据分布下也更快 |
| "手写的 kernel 一定比库快" | 库的实现经过了大量参数调优。手写的价值在于库不覆盖的融合和特殊布局 |
| "代码里写了 `if` 就会分支发散" | 只看同一个 warp 内的线程是否走向不同的分支。按 `threadIdx.x / 32`（warp 编号）或 `blockIdx` 分支，warp 内部是一致的，不发散；很短的 `if` / `else` 通常会被编译成一条选择指令 |

---

## 7 实测记录

**环境**：A100-SXM4-80GB 的一个 MIG 切片（1g.20gb，14 个 SM，约 20 GB 显存），sm_80，CUDA 11.4，SM 频率 1.41 GHz。这个切片上 `ncu` 不可用，所以没有 bank 冲突数和停顿原因的数据。计时方法是 3.11 节的脚手架：预热 3 次，取 10 次的平均值；每个结果都与 cuBLAS 的结果比对通过。

**峰值**（按 A100 的公开规格折算到 14 个 SM）：FP32 2.5 TFLOPS；Tensor Core 的 TF32 20.2 TFLOPS、FP16 40.4 TFLOPS。

### 7.1 逐步优化（4096³）

| 版本 | 耗时 (ms) | TFLOPS | 占峰值 | 这一步解决的问题 |
|---|---|---|---|---|
| v0 朴素实现 | 3628 | 0.04 | FP32 的 1.5% | — |
| v1 访存合并 | 315.7 | 0.44 | FP32 的 17% | 相邻线程读取相邻地址 |
| v2 shared memory 分块 | 199.2 | 0.69 | FP32 的 27% | 每个输出元素只从显存读一次输入，而不是 2K 个 |
| v3 一维寄存器分块 | 130.4 | 1.05 | FP32 的 42% | 每个线程计算多个输出，复用寄存器里的值 |
| v4 二维寄存器分块 | 89.75 | 1.53 | FP32 的 60% | 寄存器中的值被复用 TM + TN 次，而不是 TM 次 |
| v5 `float4` 向量化 | 91.49 | 1.50 | FP32 的 59% | 没有提速：v4 编译后已经是 128 位读取（3.7） |
| v6 双缓冲流水 | 83.05 | 1.66 | FP32 的 66% | 搬运与计算重叠 |
| v7 `wmma`（FP16 输入） | 20.5 | 6.7 | Tensor Core 的 17% | 改用 Tensor Core |
| v8 `mma.sync` + `ldmatrix` + swizzle + 多级流水 | 4.02 | 34.2 | Tensor Core 的 85% | 去掉 `wmma` 的限制，操作数用 `ldmatrix` 装载 |

v5 没有提速，耗时与 v4 持平，因为 v4 编译后生成的读取指令已经与 v5 相同（见 3.7 节）。v4 具体受哪一种资源限制，这台设备上没有 `ncu`，没有确认。

### 7.2 对照（TFLOPS）

| 规模 | v8 | CuTe（128×128×32，4 级） | CUTLASS（128×256×32，3 级） | cuBLAS FP16 | cuBLAS TF32 | cuBLAS FP32 |
|---|---|---|---|---|---|---|
| 512³ | 12.1 | 11.3 | | 12.0 | | |
| 1024³ | 23.9 | 22.4 | | 24.7 | | |
| 2048³ | 30.7 | 27.1 | 31.7 | 34.7 | | |
| 4096³ | 34.2 | 29.0 | 36.6 | 37.5 | 18.8 | 2.5 |
| 8192³ | 35.6 | 29.5 | 38.1 | 38.5 | | |
| 2048×4096×8192 | 34.7 | 29.2 | 36.8 | 37.2 | | |

v8 一列是实测最快的配置（128×128×32，4 级）。v8、CuTe、CUTLASS 都是 FP16 输入、FP32 累加，所以对照的是 cuBLAS FP16。

- **手写的 v8 在 4096³ 达到 cuBLAS 的 91%、CUTLASS 的 93%**，没有追平，也没有超过。
- **规模小于 2048 时，block 的总数不多（1024³ 只有 64 个，而设备一次能同时运行 28 个），尾部的浪费占比大**，所有实现的效率都下降。
- **正确性检查**：`compute-sanitizer` 的 `memcheck` 和 `racecheck`（256³）对 v8 和 CuTe 版都是 0 个错误。

---

## 参考资料

- NVIDIA CUDA C++ Programming Guide，其中关于 Compute Capability 各项指标、shared memory 的 bank 组织、`cp.async` 的章节
- NVIDIA Deep Learning Performance Guide：Tensor Core 的数据布局要求、算子融合的指导
- NVIDIA Nsight Compute 文档：各报告栏目的含义与指标名
- NVIDIA GTC 上关于 CUDA 优化方法的课程，例如 "Performance Optimization of CUDA C/C++ Kernels" 系列和关于 Tensor Core 的课程
- CUTLASS 的文档与 `examples/` 目录中的示例
- CCCL（CUB、Thrust、libcu++）的文档
- Jia Yang 等人的文章 "CUTLASS: Fast Linear Algebra in CUDA C++"（NVIDIA 技术博客），以及 CUTLASS 3.x 的技术博客
- Simon Boehm 的文章 "How to optimize GEMM on GPUs"：本文第 3 章的优化顺序参考了该文章的思路
- Simon Boehm 的文章 "Crash Course on CuTe"：CuTe 的入门材料
- Citadel 的论文 "Dissecting the NVIDIA Volta / Turing / Ampere / Hopper GPU Architecture through Microbenchmarks"：通过微基准测试得到的硬件参数

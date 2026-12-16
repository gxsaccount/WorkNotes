# 车端性能 P0 详解：打点、资源监控、nsys 定位与修复

> 同步自飞书文档，同步日期 2026-12-11。

> **适用对象**：车端性能工程师，负责 Orin 上系统整体的性能监控，关注模块之间的时延、Stream 阻塞、多余拷贝、多模块资源争抢等问题，不负责模型调优。
> **核心方法**：自顶向下沿着关键路径分析。系统由多个模块通过多条链路组成。先统计段到段的时延，找出决定端到端时延的关键路径；再沿关键路径逐层下钻，用模块内部的打点、NVTX 标注和 nsys 时间线找出慢的节点，并判断慢的原因；优化之后关键路径会漂移，再对新的关键路径重复上述过程。
> **适用层次**：关键路径可以是整个系统，也可以是一个大模块内部的各个小模块。两个层次使用同一套方法。
> **读完能做什么**：统计段到段时延并找出关键路径；下钻到慢的节点并判断原因；按原因选择优化手段；解释 Stream 阻塞和多余拷贝的成因并给出改法；排查 GPU 越界访问。
> **与总览的关系**：本文展开总览文档里的五项 P0，学习顺序和 P1、P2 的内容见 《NVIDIA 技术学习思维导图（车端性能工程师版）》。
> **版本说明**：文中的 nsys 命令在开发机的 Nsight Systems 2023.3.3 上验证过。车端 Orin 上的版本可能不同，使用前先执行 `nsys --version` 对照帮助信息。文中的模块名、进程名、路径和数字都是示例。

| 环节 | 内容 | 章节 | 完成标志 |
|-|-|-|-|
| 分析方法 | 自顶向下沿着关键路径下钻 | 第 1 章 | 能说清当前层次的关键路径是哪一条，依据是什么 |
| 发现问题 | Orin SoC 资源监控 | 第 2 章 | 能根据 tegrastats 判断瓶颈方向是 CPU、GPU、内存带宽，还是过热降频 |
| 定位问题 | Nsight Systems 时间线分析 | 第 2 章 | 拿到一份报告后，能找到坏帧，并指出 GPU 空隙期间提交线程在做什么 |
| 判断原因 | 节点慢的原因 | 第 3 章 | 能判断慢的环节属于哪一类原因，并给出确认依据 |
| 解释并推动修复 | 优化手段、Stream 与同步、拷贝与内存 | 第 4 至 6 章 | 优化后能说明关键路径是否漂移，并用修复前后的数据证明收益 |
| 排查越界 | GPU 越界访问的排查 | 第 7 章 | 出现越界的报错之后，能定位到是哪个 kernel、哪一处代码触发的 |

# 分析方法：自顶向下沿着关键路径下钻

系统由多个模块通过多条链路组成，数据从传感器进入，经过若干模块到达输出。各模块的处理时间有快有慢，但端到端时延并不等于所有模块耗时之和，它由其中最长的一条串行链路决定，这条链路就是关键路径。性能分析的主线是：找到关键路径，沿它下钻，找到慢的节点和原因；优化之后关键路径会发生漂移，再分析新的关键路径。

## 三个基本概念

| 概念 | 含义 | 例子 |
|-|-|-|
| 关键路径 | 一帧数据从输入到输出，所经过的最长的一条串行依赖链。路径上任一环节变慢，端到端时延都会跟着变慢 | 相机 → 感知 → 融合 → 预测 → 规划 → 控制 |
| 余量 | 不在关键路径上的环节可以变慢多少，而不影响端到端时延 | 融合要等感知和定位两路输入，先到的那一路有余量 |
| 关键路径漂移 | 关键路径上的一环变快之后，另一条链路成为最长的链路 | 感知提速之后，融合等待定位的时间成为最大的时延来源 |

![关键路径示意图：优化前后关键路径的变化](images/critical_path.jpg)

上图中，优化前感知是关键路径上最长的环节。把感知缩短 8 ms 之后，融合改为等待定位，关键路径漂移到定位这条链路上，端到端时延只减少了 5 ms。

## 分析步骤

1. **画数据流图**。列出当前层次的所有节点，以及数据在节点之间的流向。标出每个节点有几路输入，节点之间是直接传递，还是经过队列。
2. **统计段到段时延**。在每个节点的入口和出口打点，统计每个节点的处理时间，以及相邻节点之间的等待时间。
3. **找出关键路径**。从最终输出倒推，逐个找出每个节点最晚到达的那路输入，一直回溯到源头。
4. **下钻到关键路径上最慢的节点**。把这个节点内部的小模块看作新的数据流图，对它重复前三步。用 NVTX 标注配合 nsys 时间线，看这个小模块的时间具体花在哪里（第 2 章）。
5. **判断慢的原因**。依次回答四个问题：要做的事是否变多了，每件事是否变慢了，是否在等待，是否有额外插入的开销。在第 3 章的原因表中确认具体是哪一种。
6. **优化并重新测量**。按原因选择优化手段（第 4 至 6 章），然后回到第 2 步。关键路径通常会漂移到别的链路上，再对新的关键路径重复这个过程。

## 关键路径逐帧变化，所以要统计分布

每一帧的关键路径可能不同。多数帧慢在同一个环节，少数帧慢在别的环节，而偶发的卡顿往往来自平时不在关键路径上的环节。因此不能只看一帧，要在一段时间内逐帧找出关键路径，再统计每个环节作为最大时延来源的帧所占的比例。

## 两个层次，同一套方法

| 层次 | 节点是什么 | 用什么打点 | 用什么工具分析 |
|-|-|-|-|
| 系统级 | 各个进程或模块，例如感知、融合、预测、规划 | 每个节点入口和出口的时间戳，随消息传递的数据编号 | 各模块日志汇总成的段到段时延统计；覆盖多个进程的 nsys 采集 |
| 模块级 | 模块内部的小模块，例如预处理、推理提交、同步、后处理 | 模块内部的打点和 NVTX 区间 | nsys 时间线 |

下钻的终点是一个可以解释、可以动手修改的最小单元，例如一次同步调用、一次拷贝，或者一个需要交给模型团队处理的网络。



# 下钻到节点内部：资源监控和 nsys 时间线

关键路径上最慢的节点确定之后，进入这个节点内部，看它的时间具体花在哪里。做法是在节点内部打点并加上 NVTX 标注，先用 tegrastats 判断整机资源是否吃紧，再用 nsys 看节点内部的时间线。

## 在节点内部打点

一个逐帧处理的节点，至少在下面六个时刻打点。打点同时做两件事：把时间戳写进日志，用来统计；加上 NVTX 标注，用来在 nsys 时间线上定位。

### 在哪里打点

一个逐帧处理的模块，至少在下面六个时刻打点。打点同时做两件事：把时间戳写进日志，用来统计；加上 NVTX 标注，用来在 nsys 时间线上定位（见下一节）。

| 打点 | 位置 | 用它算什么 |
|-|-|-|
| 输入到达 | 收到一帧图像或消息的第一行 | 帧间隔：相邻两帧输入到达的时间差，用来判断上游是否抖动 |
| 预处理开始、结束 | 预处理函数的前后 | 预处理耗时 |
| 推理提交 | 把推理放进 Stream 的调用前后 | 提交耗时。提交本身应该很快，耗时过长说明提交线程被卡住了 |
| 同步返回 | 等待 Stream 完成的调用返回时 | 推理耗时：同步返回时刻减去提交完成时刻，其中包含在 GPU 上排队等待的时间 |
| 后处理结束 | 后处理函数返回时 | 后处理耗时 |
| 结果发出 | 发布结果之前 | 单帧总耗时：结果发出时刻减去输入到达时刻 |

### 用 NVTX 打点

NVTX 是 NVIDIA 提供的标注库，在代码里用一对调用包住一段代码，nsys 就会在时间线上把这一段画成一个带名字的区间。NVTX 只负责画区间，不负责计时，统计用的耗时仍然要用程序自己的时钟另记。一段代码同时加上这两种标注，统计和定位就共用同一套位置。

```cpp
#include <nvtx3/nvToolsExt.h>   // 编译时链接 -lnvToolsExt；头文件路径随 CUDA 版本不同

void Perception::Process(const CameraFrame& frame) {
    nvtxRangePushA("frame");              // 整帧
    double t_start = Now();

    nvtxRangePushA("preprocess");
    Preprocess(frame);
    nvtxRangePop();

    nvtxRangePushA("inference");
    runtime_->enqueueV3(stream_, nullptr);   // 提交：把推理排进 Stream 后立即返回
    cudaStreamSynchronize(stream_);          // 同步：等 GPU 算完才返回
    nvtxRangePop();

    nvtxRangePushA("postprocess");
    Postprocess();
    nvtxRangePop();

    LogLatency(Now() - t_start);
    nvtxRangePop();
}
```

Push 和 Pop 必须成对出现在同一个线程上。区间可以嵌套，上例中 frame 包住整帧，里面三个区间分别对应三个阶段。



![nsys 时间线截图](images/nsys_detect_frame.png)

### 统计什么

- **单帧耗时和帧间隔分开统计**。单帧耗时反映这个模块自己有多快，帧间隔反映上游给数据是否稳定。
- **看分位数，不只看平均值**。P50 是典型水平，P99 和最大值才反映偶发的卡顿。平均值会被大量正常帧稀释，掩盖尖峰。
- **分阶段统计**。预处理、提交、推理、后处理各算一份，直接回答变差的是哪一段。
- **按场景分桶**。车速、目标数量、传感器路数不同，耗时分布也不同，混在一起没有可比性。
- **记录超时和丢帧**。统计有多少帧超过了时限、超出了多少，这是最直接的业务指标。

## 用 tegrastats 判断资源是否吃紧

tegrastats 是 Jetson 自带的命令行监控工具，持续打印 CPU、GPU、内存、温度和功耗。它回答的是整机资源有没有吃紧，用来决定下一步往哪个方向查。

### 命令

```bash
# 每 200 ms 采样一次，同时输出到终端并写入日志
tegrastats --interval 200 --logfile /data/perf/tegrastats_$(date +%m%d_%H%M).log

# 和被测场景同时开始，按 Ctrl+C 结束
```

每一行是一次采样，下面是一行的输出示意。不同 JetPack 版本的字段略有差异。

```text
RAM 2051/7621MB (lfb 58x4MB) SWAP 0/3063MB (cached 0)
CPU [17%@1510,14%@1510,6%@1510,9%@1510,4%@1510,0%@1510,0%@1510,0%@1510]
EMC_FREQ 23%@2133 GR3D_FREQ 0% [860,860] NVDEC off NVENC off
CPU@49.5C GPU@46.5C PMIC@50C GPU@0/0 AVG 0/0
```

| 字段 | 含义 | 关注什么 |
|-|-|-|
| CPU [x%@freq, …] | 每个 CPU 核的占用率和当前频率 | 是否有几个核长期满载、其余空闲；频率是否随温度下降 |
| GR3D_FREQ x% | GPU 占用率 | 长期接近 100% 说明 GPU 已经饱和 |
| EMC_FREQ x%@freq | 内存控制器（EMC）的频率，以及随负载变化的百分比 | 百分比长期很高说明内存带宽吃紧 |
| RAM a/bMB | 已用内存和总内存 | 是否接近上限，是否持续增长 |
| 各项温度 | CPU、GPU 等测点的温度 | 温度过高会触发降频，此时的测试结果不可信 |

EMC_FREQ 后面的百分比随负载升高而升高，各版本的定义略有差异。第一次使用时，对照所用 JetPack 版本的 tegrastats 文档确认它的含义。

### 怎么判断

| 读数 | 说明 | 下一步 |
|-|-|-|
| GR3D_FREQ 长期接近 100% | GPU 算力饱和，各模块的 kernel 在排队 | 用 nsys 看是哪些模块占用了 GPU（本章的第三类现象） |
| EMC_FREQ 百分比长期很高 | 内存带宽压力大 | 用 nsys 看拷贝是否过多（本章的第二类现象；第 6 章） |
| 个别 CPU 核长期满载，其余空闲 | 负载集中在少数线程上，或者绑核不合理 | 用 nsys 看提交线程是否被调度延迟（本章的第四类现象） |
| CPU 和 GPU 占用都不高，时延仍然偏高 | 不是算力不够，线程在等待 | 用 nsys 看提交线程在等什么（本章的第一类现象；第 5 章） |
| 温度升高的同时频率下降 | 触发了降频 | 先恢复功耗模式和散热条件，再重新测试 |

**局限**：

- 采样间隔是百毫秒级，看不到一帧之内的阻塞和空隙。
- 只看整机，分不清是哪个模块在消耗资源。
- 短暂的尖峰可能落在两次采样之间，被平均掉。

因此 tegrastats 只用来判断方向，具体原因要靠 nsys 时间线。

## 用 nsys 看节点内部的时间线

Nsight Systems 的命令是 nsys。它记录一段时间内每个 CPU 线程在做什么、每条 CUDA Stream 上执行了哪些 kernel 和内存拷贝，再按时间画成时间线。它回答的是时延去了哪里：GPU 空着的时候 CPU 在做什么，kernel 在等谁，拷贝占了多少。

### 采集前的准备

1. **固定功耗模式和频率**，否则两份报告无法比较。可以用 `sudo nvpmodel -m 0` 切到最大功率模式，再用 `sudo jetson_clocks` 把频率固定在最高。模式编号以 `nvpmodel -q` 的输出为准。
2. **预热后再采集**，避开进程启动阶段。
3. **使用可重复的输入**，例如回放同一份录制数据。
4. **用 nsys 启动被测进程**。nsys 跟踪它启动的进程及其子进程。2023.3.3 版本不能附加到已经在运行的进程，所以要从上层脚本启动整个待测范围。系统级分析时，用 nsys 启动整个系统的启动脚本，所有模块都会出现在同一条时间线上。
5. **用 root 运行**。采样 CPU 调用栈和记录线程切换需要相应权限。
6. **确认存储空间**。报告通常有几百 MB，时间长的更大。写到临时目录或外接存储，不要写满系统盘。

### 四种采集方式

下面的命令在 nsys 2023.3.3 上验证过。使用时把 `perception_node` 和配置路径换成实际的进程和参数。

#### 方式一：启动进程，采集固定时长

最常用的方式，适合问题持续存在的情况。

```bash
nsys profile \
  -t cuda,nvtx,osrt \
  -s process-tree --cpuctxsw=process-tree \
  --cuda-memory-usage=true \
  -d 30 \
  -o /data/nsys/perception_30s -f true \
  ./perception_node --config config/perception.yaml
```

30 秒后采集结束，生成 `perception_30s.nsys-rep`。默认情况下，采集结束时 nsys 会结束被测进程。如果进程由其他脚本管理，不希望被结束，加上 `--kill=none`。

| 参数 | 作用 |
|-|-|
| -t cuda,nvtx,osrt | 记录 CUDA 调用、NVTX 标注和操作系统的运行时调用（锁、条件变量、线程休眠等）。-t 是 --trace 的简写 |
| -s process-tree | 采样 CPU 调用栈，范围是被测进程及其子进程。不加这个参数就看不到 CPU 时间花在哪个函数上。-s 是 --sample 的简写 |
| --cpuctxsw=process-tree | 记录线程切换，用来区分线程是在运行、已经就绪但没有运行，还是被阻塞 |
| --cuda-memory-usage=true | 记录 cudaMalloc 和 cudaFree 的次数、大小和耗时。运行开销明显，只在查内存问题时打开 |
| -d 30 | 采集 30 秒后自动停止 |
| -o 路径 -f true | 报告的输出路径；同名文件已经存在时覆盖 |
| --kill=none | 采集结束后不结束被测进程 |

#### 方式二：进程运行中按需开始和停止

适合问题偶发，或者进程要运行一段时间后才出现问题的情况。分三步：启动、开始、停止。

```bash
# 1) 启动进程，此时不采集
nsys launch --session-new=perc -t cuda,nvtx,osrt --cuda-memory-usage=true \
  ./perception_node --config config/perception.yaml

# 2) 问题将要出现时开始采集，在另一个终端执行
nsys start --session=perc -s process-tree --cpuctxsw=process-tree \
  -o /data/nsys/perception_bad -f true

# 3) 抓够之后停止，生成 perception_bad.nsys-rep，进程继续运行
nsys stop --session=perc

# 测试全部结束后关闭会话，shutdown 会结束由 launch 启动的进程
nsys shutdown --session=perc
```

- `-o`、`-f`、`-s` 和 `--cpuctxsw` 要写在 `nsys start` 上，`nsys launch` 不接受这几个参数。
- 用 `nsys sessions list` 可以随时查看会话状态。
- 停止后会话回到已启动的状态，可以再次执行 `nsys start` 抓下一段。

#### 方式三：用 NVTX 区间触发

问题出现频率很低时，全程采集的文件会很大。可以让程序在处理坏帧时打开一个指定名字的 NVTX 区间，nsys 只在这个区间出现时采集。

```cpp
// 上一帧耗时超过阈值时，把下一帧标记为待抓取
if (frame.capture_next) {
    nvtxRangePushA("bad_frame");
    Process(frame);
    nvtxRangePop();
} else {
    Process(frame);
}
```

```bash
nsys profile -t cuda,nvtx,osrt -c nvtx --nvtx-capture=bad_frame \
  --capture-range-end=stop \
  -o /data/nsys/perception_bad_frame -f true \
  ./perception_node --config config/perception.yaml
```

`--capture-range-end=stop` 表示抓到一次后停止采集，进程继续运行。改成 `repeat:5` 可以连续抓 5 次。

#### 方式四：在命令行直接输出汇总表

不方便打开图形界面时，用 `nsys stats` 生成汇总表。第一次运行会先生成同名的 .sqlite 文件。

```bash
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,osrt_sum,nvtx_pushpop_sum \
  /data/nsys/perception_30s.nsys-rep
```

| 报表 | 回答的问题 |
|-|-|
| cuda_api_sum | 每个 CUDA 接口的调用次数和耗时。看同步、拷贝、分配各占多少时间 |
| cuda_gpu_kern_sum | 每个 kernel 的执行次数和耗时。看 GPU 的时间花在了哪些 kernel 上 |
| cuda_gpu_mem_time_sum、cuda_gpu_mem_size_sum | 内存拷贝按耗时和按大小的汇总。看拷贝的总量和单次大小 |
| osrt_sum | 操作系统调用的次数和耗时。看线程在锁、条件变量和休眠上花了多少时间 |
| nvtx_pushpop_sum | 每个 NVTX 区间的次数和耗时统计，对应本章开头的打点 |
| nvtx_gpu_proj_sum | 每个 NVTX 区间内，GPU 执行了哪些 kernel 和拷贝 |

用 `nsys stats --help-reports` 可以列出当前版本支持的全部报表。

## 在时间线上认出四类现象

把 .nsys-rep 文件拷贝到装有 Nsight Systems 图形界面的电脑上打开，界面版本不能低于采集所用的版本。时间线上，每个 CPU 线程占一行，每条 CUDA Stream 占一行，NVTX 区间单独成行。先在 NVTX 行找到一个坏帧，再只看这一帧对应的时间段。

车端的性能问题大多表现为下面四类形态。示意图中的颜色是本文自定义的，和 nsys 界面的配色无关。

![四类现象在时间线上的形态](images/four_phenomena.jpg)

| 现象 | 在时间线上怎么认 | 常见原因 | 处理方向 |
|-|-|-|-|
| Stream 阻塞 | 本模块 Stream 行的 kernel 之间有空隙，同一时间提交线程停在同步调用上 | 一帧里同步次数过多；使用了同步接口；默认流和其他流互相等待 | 第 5 章 |
| 多余/同步的拷贝与动态分配 | 拷贝和 kernel 占据的时间相当，甚至更长；每帧都有分配和释放 | 预处理放在 CPU 上做；普通内存配合同步拷贝；显存没有复用 | 第 6 章 |
| 多模块 GPU 争抢 | 本模块的 kernel 前面有长空隙，同一时段其他模块的 Stream 行排满了 kernel | 多个模块共用一块 GPU，kernel 排队等待 | 本章“多模块 GPU 争抢怎么查” |
| 提交线程调度延迟 | 空隙期间提交线程已经就绪，但没有运行 | 没有绑核；CPU 被其他线程占满；调度优先级低 | 本章“提交线程调度延迟怎么查” |

## 多模块 GPU 争抢怎么查

- 先在 tegrastats 里确认 GR3D_FREQ 长期接近 100%。
- 在 nsys 时间线上找到本模块 kernel 前面的空隙，看同一时段其他 Stream 行在执行哪些 kernel，就知道是谁占用了 GPU。
- 用 `cuda_gpu_kern_sum` 按 GPU 耗时排序，确认耗时最多的 kernel 属于哪个模块。
- 修复方向有三种：给不同模块的 Stream 设置不同优先级（`cudaStreamCreateWithPriority`）；把不依赖 GPU 的工作移到 CPU 或其他计算单元；错开各模块提交推理的时刻。三种做法都属于 P1 的运行时和调度配置。如果 GPU 确实不够用，需要把证据交给各模块负责人。

## 提交线程调度延迟怎么查

- 采集时带上 `-s process-tree --cpuctxsw=process-tree`，否则看不到线程的状态。
- 找到提交线程的空隙，确认这段时间线程的状态。在等锁或者休眠属于阻塞，按第一类现象处理；已经就绪但没有运行才是调度延迟。
- 查看同一时段其他 CPU 核是否被占满，以及是哪些线程占用的。
- 修复方向是给提交线程绑核，或者适当提高它的调度优先级。这属于 P1 的调度配置。提高优先级之前，先确认线程空隙期间不是在空转等待，否则高优先级线程会挤占其他线程。

## 采集时的注意事项

- nsys 本身有开销。跟踪的范围越大、采样越密集，对时延的影响越大。比较修复前后，必须使用相同的采集参数。
- `--cuda-memory-usage=true` 的开销明显，只在查分配问题时打开。
- 采集时长够用即可，几十秒通常足够。时间越长，文件越大，打开越慢。
- 修复前后各采集一份，使用同一份输入和同一功耗模式，对比同一类现象的变化。

# 判断节点慢的原因

下钻到慢的环节之后，要回答它为什么慢。原因决定了优化手段，判断错了优化就没有效果。判断时依次回答四个问题：要做的事是否变多了，每件事是否变慢了，是否在等待，是否有额外插入的开销。下表按这四个问题列出常见的原因，并给出每种原因在时间线和监控上的表现，以及确认的方法。

| 判断问题 | 原因 | 表现 | 怎么确认 |
|-|-|-|-|
| **要做的事是否变多了** | 数据量波动 | 目标数量、点云规模等随场景变化，处理时间跟着变化 | 处理时间与数据量同步变化，P99 集中在数据量大的帧 |
| **要做的事是否变多了** | 重复计算 | 同一份计算在一帧内做了多次，或者几个模块各自做了同样的计算 | 一帧内出现多组相同的 kernel；对比各节点的输入和输出 |
| **要做的事是否变多了** | 算法复杂度高，或者实现低效 | CPU 上的处理只用了单个线程，循环和内存访问方式低效 | 处理线程大部分时间处于运行状态，而不是在等待；同一时段其他 CPU 核空闲 |
| **要做的事是否变多了** | 多余的数据拷贝 | 同一份数据在 CPU 和 GPU 之间、进程之间反复搬运 | nsys 中拷贝的时间与 kernel 的时间相当，或者更长（第 6 章） |
| **要做的事是否变多了** | 消息序列化和拷贝 | 进程之间传递大数据时，序列化、反序列化和拷贝占用时间 | 节点的处理时间里，接收和发送两部分占比较高 |
| **要做的事是否变多了** | 模型本身耗时 | kernel 执行时间长，但各项资源都没有饱和 | nsys 中 kernel 连续执行，Stream 没有空隙；整理证据后交给模型团队 |
| **每件事是否变慢了** | GPU 算力争抢 | 多个模块的 kernel 同时等待执行，本模块的 kernel 前面有长空隙 | tegrastats 的 GR3D_FREQ 接近 100%；nsys 中其他 Stream 行在同一时段排满 kernel |
| **每件事是否变慢了** | CPU 争抢 | 提交线程已经就绪，但没有运行，CPU 核被其他线程占用 | nsys 中提交线程处于就绪状态，同一时段其他线程占满了 CPU 核 |
| **每件事是否变慢了** | 专用单元争抢 | DLA、视频编解码器等专用单元上的任务排队 | 对比单独运行和与其他模块同时运行时该节点的耗时 |
| **每件事是否变慢了** | 存储读写争抢 | 写日志或录制数据时，节点变慢 | 检查处理路径上是否有同步读写文件；关闭录制后对比耗时 |
| **每件事是否变慢了** | 内存带宽饱和 | 大块拷贝或大模型的读写占满内存带宽，所有访问内存的环节一起变慢 | tegrastats 的 EMC_FREQ 读数长期偏高；kernel 和拷贝的耗时比单独运行时更长 |
| **每件事是否变慢了** | 链路带宽不足 | 跨设备、跨芯片的数据传输排队，下游收到数据的时刻推迟 | 段到段统计中这段链路的传输时间偏长，链路的占用率接近上限 |
| **每件事是否变慢了** | 缓存未命中 | 数据在内存中不连续，CPU 大量时间花在等待内存上，单独运行时也慢 | 用 perf 采样，缓存未命中的比例高 |
| **每件事是否变慢了** | 上下文切换 | 线程被频繁切换，切换之后缓存和状态需要重新建立，同样的工作变慢 | nsys 中线程在很短的时间内多次被切出、切入；系统的上下文切换次数明显偏高 |
| **每件事是否变慢了** | 线程被调度到小核 | Orin 的大核和小核性能差距大，线程在小核上运行时耗时明显变长 | nsys 中线程在大核和小核之间迁移，在小核上运行的那段时间耗时成倍增加 |
| **每件事是否变慢了** | 中断处理占用 CPU | 网络收发和设备驱动的中断集中出现在个别 CPU 核上，影响这些核上的线程 | tegrastats 中个别核的占用率长期偏高；把关键线程移到其他核后对比耗时 |
| **每件事是否变慢了** | 优先级和绑核不合理 | 负载高时，关键线程被其他线程抢占 | 空载时正常，高负载时变慢；nsys 中关键线程长时间处于就绪状态 |
| **每件事是否变慢了** | 降频 | 温度过高或功耗模式受限，CPU 和 GPU 的频率下降 | tegrastats 中温度升高的同时频率下降 |
| **每件事是否变慢了** | GPU 上下文切换 | 多个进程各自使用 GPU 时，GPU 在进程之间切换需要保存和恢复状态 | 多个进程同时使用 GPU 时，kernel 之间的间隔比单个进程时更长。确认方法见第 5 章 |
| **每件事是否变慢了** | 驱动和调用的开销 | kernel 或接口调用的数量很多，每个都很短，调用本身的开销累积起来；相机数据经过驱动和传输链路的时间长 | nsys 中有大量很短的 kernel，间隔与 kernel 的长度相当。kernel 的数量减不下来时，用 CUDA Graph 一次提交（第 5 章）；相机到驱动的传输时间偏长 |
| **每件事是否变慢了** | 空闲之后的状态切换 | 负载低或者间歇工作时，CPU 和 GPU 从低功耗状态恢复到工作频率需要时间 | 间歇负载下的单帧耗时比持续负载下更长 |
| **是否在等待** | 帧内同步过多 | 每个小模块之后都同步一次，CPU 和 GPU 轮流等待 | nsys 中提交线程大部分时间停在同步调用上（第 5 章） |
| **是否在等待** | 默认流或事件等待 | 不同 Stream 上的工作互相等待，可以并行的部分变成了串行 | nsys 中多条 Stream 上的 kernel 从不同时执行。检查 Stream 的创建参数（第 5 章） |
| **是否在等待** | 可以并行的部分被串行执行 | 相互独立的小模块按顺序执行 | nsys 中同一时段只有一条 Stream 上有工作 |
| **是否在等待** | 锁竞争 | 多个线程等待同一把锁 | nsys 的 osrt_sum 报表中锁相关调用的耗时高；线程处于阻塞状态 |
| **是否在等待** | 唤醒延迟 | 线程在同步等待或定时器上休眠，被唤醒需要时间 | nsys 中 GPU 完成到提交线程恢复运行之间有一段间隔 |
| **是否在等待** | 上游到达晚或者有抖动 | 上游模块偶尔输出晚，或者传感器的出图时刻有抖动，本节点的到达时刻跟着推迟 | 本节点的处理时间正常；上游的结束时刻或者传感器时间戳的抖动大 |
| **是否在等待** | 等待多路输入对齐 | 节点要等所有输入中最晚的一路，其余的输入早就处理完了 | 节点的开始时刻只跟随最晚到达的那路输入 |
| **是否在等待** | 周期等待 | 下游按固定周期运行，数据到达后要等到下一个周期才开始处理 | 排队时间在 0 到一个周期之间变化，平均值约为半个周期 |
| **是否在等待** | 队列积压 | 上游产生数据的速度超过下游处理的速度，排队时间持续增长 | 排队时间随运行时间增长，或者周期性出现峰值 |
| **是否在等待** | 中间件的回调分发 | 中间件用一个线程依次执行回调，一个耗时的回调会推迟同一个节点里的其他回调 | nsys 中本回调开始之前，同一个线程正在执行别的回调 |
| **是否有额外插入的开销** | 每帧动态分配内存 | cudaMalloc、cudaFree 或者大量的内存分配出现在处理路径上 | nsys 中每一帧都有内存分配调用（第 6 章） |
| **是否有额外插入的开销** | 模型集成问题 | 网络里的插件在 CPU 上执行，GPU 要停下来等它；部分层没有运行在预期的处理器或者精度上 | nsys 中 GPU 在两个 kernel 之间等待一个 CPU 线程；对照 TensorRT 的构建设置和日志，确认各层运行的处理器和精度 |
| **是否有额外插入的开销** | 异常和重试 | 某一步失败后重试，或者走进了异常处理的分支 | 日志中有报错或者重试记录，坏帧集中在这些时刻 |
| **是否有额外插入的开销** | 轮询 | 用固定间隔的查询代替事件触发，每次最多多等一个间隔 | 处理路径上有定时查询；等待时间在 0 到一个间隔之间均匀分布 |
| **是否有额外插入的开销** | 后台周期任务 | 定时校准、参数刷新、日志轮转等任务周期性运行，和正常处理争用资源 | 卡顿按固定的间隔出现；时间线上同一时刻有线程在执行这些任务 |
| **是否有额外插入的开销** | 冷启动 | 刚启动时，内存池、缓存和引擎还没有进入稳定状态 | 只统计运行稳定之后的数据，启动阶段单独看 |
| **是否有额外插入的开销** | 内存不足 | 可用内存不足，系统开始使用交换分区或者回收内存 | tegrastats 中 RAM 占用接近上限，SWAP 不为 0 |
| **是否有额外插入的开销** | 时间戳的取法不一致 | 时间戳取在不同的位置，例如曝光时刻、驱动收到数据的时刻、回调入口。统计出的时延包含了这些差别，节点并不是真的慢 | 核对每个时间戳的取法；按统一的口径换算之后，时延恢复正常 |

一个环节变慢可能同时有几种原因。例如 GPU 争抢严重时，kernel 排队，提交线程的同步等待也随之变长。这种情况下先解决根本的原因，也就是资源争抢，再重新测量。

# 选择优化手段

原因确认之后，按下表选择优化手段。手段分为三类：缩短节点自身的处理时间，减少节点之间的等待，改变节点使用的资源和运行时刻。

| 原因或现象 | 优化手段 | 参考章节 |
|-|-|-|
| 拷贝、内存分配、同步使用不合理 | 去掉多余的拷贝和分配；减少帧内的同步，让 CPU 和 GPU 同时工作 | 第 5 章、第 6 章 |
| GPU 算力争抢 | 把部分计算从 GPU 挪到 DLA 等专用单元；为不同模块的 Stream 设置不同的优先级 | 第 2 章、第 5 章 |
| 多进程之间的 GPU 上下文切换 | 减少使用 GPU 的进程数量；错开各进程使用 GPU 的时刻；使用 CUDA MPS 让多个进程共用一个上下文 | 第 5 章 |
| 资源争抢在时间上集中 | 错开各模块开始工作的时刻，把这个节点的工作挪到资源竞争少的时间段，使各模块的峰值不重叠 | 本章下一节 |
| CPU 争抢、调度不合理 | 给关键线程绑核，避开小核和负载重的核；适当提高调度优先级；减少处理路径上的上下文切换 | 总览文档的 P1 部分 |
| 队列积压、周期等待 | 缩短队列；把下游的触发方式从固定周期改为数据到达后触发；提高下游的处理能力 | 第 2 章 |
| 可以并行的部分被串行执行 | 把相互独立的小模块放到不同的 Stream 或线程上并行执行；Stream 用非阻塞模式创建 | 第 5 章 |
| kernel 数量多，每个都很短 | 用 CUDA Graph 把一帧的工作一次提交；合并前后处理里的小 kernel | 第 5 章 |
| 带宽饱和 | 减少大块数据的传输和拷贝；降低数据的精度或分辨率，这一条需要和算法团队确认 | 第 6 章 |
| 模型本身耗时，模型集成问题 | 整理证据交给模型团队；或者把这个网络挪到 DLA 等专用单元上运行 | 第 3 章 |
| 重复计算，算法实现低效 | 把几个模块重复做的计算合并成一次；把实现上的问题整理成证据，交给模块负责人 | 第 3 章 |
| 上游到达晚，等待多路输入 | 让上游更早输出结果；调整下游的触发时刻 | 第 2 章 |
| 中间件的回调分发 | 把耗时的回调放到单独的线程里执行 | 第 3 章 |
| 轮询，后台任务，冷启动，内存不足 | 把轮询改成事件触发；把后台任务安排到空闲的时段；统计时去掉启动阶段的数据；排查内存占用 | 第 3 章 |
| 时间戳的取法不一致 | 统一各节点时间戳的取法 | 第 2 章 |
| 降频 | 改善散热条件，核对功耗模式的设置 | 第 2 章 |

## 错开资源争抢的时刻，或者换一种计算资源

资源争抢通常不是时刻都一样严重。多个模块由同一个信号触发时，它们会同时开始推理，GPU 在这几段时间内被占满，其余时间却有空闲。nsys 时间线上可以看到这种集中出现的争抢。

- **挪到资源竞争少的时间段**：调整各模块开始工作的时刻，让它们的峰值错开。节点的处理时间可能没有变化，但不再需要排队，节点从开始到结束的总时间会缩短。
- **换一种计算资源**：把网络或其中的层从 GPU 挪到 DLA、视频编解码器等专用单元。专用单元执行单个任务可能比 GPU 慢，但它不参与 GPU 上的争抢。衡量时要看端到端时延和关键路径的变化，不能只看这个节点自身的耗时。

这两种做法都改变了模块之间的相互影响，修改之后要重新采集整个系统，确认没有把争抢转移到别的资源上。

# 节点内部的典型改法一：Stream 阻塞

节点内部慢在同步等待上，也就是时间线上的第一类现象时，要用 Stream 和同步的原理解释它为什么发生，然后给出改法。

典型nsys现象：

![nsys 时间线截图](images/nsys_copy_then_sync.jpg)

## 需要理解的概念

| 概念 | 说明 | 和性能的关系 |
|-|-|-|
| Stream | 一条按顺序执行的工作队列。同一条 Stream 里的操作依次执行，不同 Stream 上的操作默认可以并行 | 互不依赖的工作放在不同 Stream 上，才有可能同时执行 |
| 提交 | CPU 线程把 kernel 或拷贝放进 Stream 的动作。提交通常很快，提交之后 CPU 可以继续做别的事 | CPU 提前把工作排进队列，GPU 才不会因为没有工作而空闲 |
| 同步 | CPU 线程停下来，等 GPU 完成某些工作。`cudaStreamSynchronize` 等待一条 Stream，`cudaDeviceSynchronize` 等待设备上的全部工作 | 同步期间，这个线程什么都不能做 |
| 默认流 | 没有指定 Stream 时使用的流。传统模式的默认流会和其他 Stream 互相等待，用默认标志创建的 Stream 也和它互相等待 | 误用默认流，会让本来可以并行的工作变成串行 |
| cudaMemcpy | 内存拷贝接口。对普通内存，它在拷贝完成之后才返回 | 效果等于一次拷贝加一次同步 |
| cudaMemcpyAsync | 异步拷贝接口。使用锁页内存时才是真正异步的，使用普通内存时会退化为同步 | 要异步，必须配合锁页内存，见第 6 章 |

## 反例和改法

```cpp
cudaMemcpy(d_input, h_input, in_bytes, cudaMemcpyHostToDevice);     // 同步拷贝
context_->enqueueV3(stream, nullptr);                               // 提交推理
cudaStreamSynchronize(stream);                                      // 等推理完成
LaunchPostprocess(d_output, d_result, stream);                      // 提交 GPU 后处理
cudaStreamSynchronize(stream);                                      // 等后处理完成
cudaMemcpy(h_output, d_result, out_bytes, cudaMemcpyDeviceToHost); // 同步拷贝
```

```cpp
// 所有工作排在同一条 Stream 上，Stream 会保证它们依次执行
cudaMemcpyAsync(d_input, h_input_pinned, in_bytes, cudaMemcpyHostToDevice, stream);
context_->enqueueV3(stream, nullptr);
LaunchPostprocess(d_output, d_result, stream);
cudaMemcpyAsync(h_output_pinned, d_result, out_bytes, cudaMemcpyDeviceToHost, stream);

cudaStreamSynchronize(stream);    // 整帧只等待这一次
```

两处拷贝改用异步接口之后，输入和输出缓冲要换成锁页内存，否则异步接口仍然会同步，做法见第 6 章。

去掉帧内的同步之后，还可以让 CPU 和 GPU 同时处理不同的帧：GPU 在计算第 N-1 帧时，CPU 在预处理第 N 帧。这要求输入和输出各有两套缓冲，交替使用。

```cpp
int cur = frame_id % 2;

// 在 CPU 往这套缓冲写入之前，先等 GPU 用完它上一轮的内容
cudaEventSynchronize(free_[cur]);

cudaMemcpyAsync(d_input[cur], h_input_pinned[cur], in_bytes, cudaMemcpyHostToDevice, stream);
context_->enqueueV3(stream, nullptr);
cudaMemcpyAsync(h_output_pinned[cur], d_result[cur], out_bytes, cudaMemcpyDeviceToHost, stream);

cudaEventRecord(free_[cur], stream);   // 记录 GPU 用完这套缓冲的时刻
```

## 用主机回调代替阻塞的同步

把同步放到一帧的末尾之后，仍然要有一个线程停在 cudaStreamSynchronize 里等待。改用主机回调可以不再占用这个线程。用 cudaLaunchHostFunc 往 Stream 里放一个回调函数，这条 Stream 上排在它前面的工作全部完成之后，驱动会调用这个函数。

```cpp
std::atomic<bool> g_ready{false};

void OnFrameDone(void* /*user_data*/) {     // 回调里不能调用任何 CUDA 接口
    g_ready.store(true);                    // 只做通知，实际的处理放到别的线程里
}

// 每帧：提交完工作之后登记回调，之后这个线程可以去做别的事
EnqueueFrame(stream);
cudaLaunchHostFunc(stream, OnFrameDone, nullptr);

// 需要结果的线程
while (!g_ready.load()) {
    DoOtherWork();                          // 也可以改用条件变量，等待回调发来的通知
}
ProcessResult();
```

- **回调里不能调用任何 CUDA 接口，也不能做耗时的操作**。回调里只做通知，例如写一个标志位，或者往队列里放一条消息。
- **回调省下的是等待的线程，不是延迟**。回调同样要唤醒 CPU 线程，唤醒的延迟和阻塞同步在同一量级。轮询方式的同步延迟更低，但会占用 CPU。
- **依赖只发生在 GPU 上时，不需要回调和同步**。一步的输出直接给下一步做输入时，用 cudaEventRecord 和 cudaStreamWaitEvent 让两条 Stream 互相等待，CPU 不参与。
- 旧的接口 cudaStreamAddCallback 已经被官方标记为将来会废弃，新代码使用 cudaLaunchHostFunc。

## 创建 Stream 时的参数

用 cudaStreamCreate 创建的 Stream 仍然会和默认流 0 互相等待：这条 Stream 上的工作开始之前，要先等默认流上之前提交的工作；之后提交到默认流的工作，也要等这条 Stream。代码里只要有直接使用默认流的调用，例如不带 Stream 参数启动的 kernel、cudaMemcpy，并行就会被它打断。创建时加上 cudaStreamNonBlocking 标志，这条 Stream 才不再和默认流互相等待。

| 创建方式 | 含义 |
|-|-|
| cudaStreamCreate(&s) | 默认标志。和默认流 0 互相等待 |
| cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) | 非阻塞 Stream。不和默认流 0 互相等待。模块内部自己创建的 Stream 都应该用这种方式 |
| cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, 优先级) | 非阻塞 Stream，同时设置优先级，见下一节 |

非阻塞标志只改变这条 Stream 和默认流 0 之间的关系。不同 Stream 之间如果有依赖，仍然要用 cudaEventRecord 和 cudaStreamWaitEvent 来保证先后顺序。

### Stream 优先级

- **怎么设置**：用 cudaStreamCreateWithPriority 创建 Stream。数字越小，优先级越高，0 是默认优先级。可以使用的范围用 cudaDeviceGetStreamPriorityRange 查询，超出范围的值会被自动改成边界值。
- **起什么作用**：多个 Stream 的 kernel 同时在等待时，GPU 优先运行高优先级 Stream 上的 kernel。它只是给 GPU 调度器的提示，不保证执行顺序。
- **不能抢占**：已经在运行的低优先级 kernel 不会被高优先级的打断。如果低优先级的 kernel 占满了 GPU，高优先级的 kernel 仍然要等它结束。
- **适合的场景**：关键路径上的模块和后台任务共用 GPU。给关键路径的 Stream 较高的优先级，给后台任务较低的优先级。
- **怎么确认生效**：对比设置前后的 nsys 时间线，看高优先级 Stream 的 kernel 前面的等待是否变短。在 Orin 上是否生效需要实测，不能只看接口的返回值。

```cpp
int least = 0, greatest = 0;
cudaDeviceGetStreamPriorityRange(&least, &greatest);   // 有效范围是 [greatest, least]

cudaStream_t s_critical, s_background;
cudaStreamCreateWithPriority(&s_critical, cudaStreamNonBlocking, greatest);   // 最高优先级
cudaStreamCreateWithPriority(&s_background, cudaStreamNonBlocking, least);    // 最低优先级
```

## 提交次数多时用 CUDA Graph

每提交一个 kernel 或者一次拷贝，CPU 都要花时间处理这次调用。一帧里如果有大量很短的 kernel，提交本身就能占满提交线程，GPU 上每个 kernel 前后都有空隙，这就是第 3 章“驱动和调用的开销”对应的现象。先把能合并的小 kernel 合并；数量减不下来时，用 CUDA Graph：初始化时把一帧里的一串工作录制成一张图，之后每帧只调用一次 cudaGraphLaunch，整张图一起提交。

```cpp
cudaGraph_t graph;
cudaGraphExec_t exec = nullptr;

// 初始化时：在非阻塞 Stream 上录制，被录制的调用此时不会执行
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
Preprocess(d_input, d_tmp, stream);
Infer(d_tmp, d_out, stream);
Postprocess(d_out, d_result, stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&exec, graph, 0);

// 每帧：只提交一次
cudaMemcpyAsync(d_input, h_input, in_bytes, cudaMemcpyHostToDevice, stream);
cudaGraphLaunch(exec, stream);
cudaMemcpyAsync(h_result, d_result, out_bytes, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
```

使用时有三条限制：

- **图里记录的参数是固定的**，包括缓冲的地址和尺寸。每帧变化的数据要写进地址固定的缓冲。地址或者形状变了，要用 cudaGraphExecUpdate 更新图，或者重新录制。形状只有固定的几种时，每种形状各录一张图。
- **录制期间不能有同步和内存分配**。cudaStreamSynchronize、不带 Async 的 cudaMemcpy、cudaMalloc 不能出现在被录制的代码路径里，录制时也不能使用默认流，否则录制失败。缓冲要提前分配好。
- **图里的执行顺序和录制时一致**。依赖 CPU 中途计算结果的分支，要放在图的外面。

效果用 nsys 确认：提交线程上提交调用占用的总时间明显减少，Stream 行里 kernel 之间的空隙缩小。

### 让图的一部分结果提前可用

整张图是一次提交的，但图里的节点仍然按依赖关系执行，后面的节点不依赖某个中间结果时，不必等它。使用方可以在这个中间结果就绪时就开始工作，不必等整张图结束。有三种做法：

- **让另一条 Stream 提前接手**。录制时在中间结果就绪的位置调用 cudaEventRecord，它在图里是一个事件记录节点。另一条 Stream 用 cudaStreamWaitEvent 等到这个事件之后，开始处理这份中间结果。图里剩下的部分照常执行。
- **让 CPU 提前取走结果**。CPU 用 cudaEventQuery 查询同一个事件，结果就绪之后马上发起拷回，或者做后续处理。
- **在图里放一个主机回调**。录制时调用 cudaLaunchHostFunc，图执行到这里时通知 CPU。

有两点要注意。事件不会让图暂停，使用方开始工作之后，会和图里剩下的部分同时争用 GPU。中间结果的缓冲不能被提前改写，下一帧启动图之前要先确认使用方已经用完它：让下一帧等使用方记录的事件，或者给中间结果用双缓冲。

## 多进程之间的 GPU 上下文切换

每个使用 CUDA 的进程都有自己的 GPU 上下文，里面保存这个进程的显存地址映射、Stream 和已加载的 kernel。多个进程同时使用 GPU 时，默认由 GPU 在各个进程的上下文之间轮流切换：一段时间内只运行一个进程的 kernel，切换时要保存和恢复运行状态。结果是每个进程的 kernel 前后都多出间隔，单个进程的耗时比它独占 GPU 时更长，并且各进程的耗时互相影响。

它和同一个进程内多个模块争抢 GPU 的表现相似，区别在于争抢的 Stream 属于哪个进程。

### 怎么确认

- 用覆盖多个进程的 nsys 采集（第 2 章），对比不同进程的 Stream 行：同一时刻只有一个进程的 kernel 在执行，不同进程的 kernel 交替出现，每段前后都有间隔。
- 把这个模块单独运行，对比 kernel 的耗时和 Stream 行里的间隔。单独运行时间隔明显变小，说明它的耗时受到了其他进程的影响。

### 改法

| 改法 | 说明 |
|-|-|
| 减少使用 GPU 的进程数量 | 把 GPU 上的小任务合并到已有的进程里，或者改在 CPU 上执行。进程只要调用过一次 CUDA，就会有一个自己的上下文。 |
| 错开各进程使用 GPU 的时刻 | 让各进程的 kernel 不同时到达 GPU，切换的次数随之减少（第 4 章）。 |
| 使用 CUDA MPS | 多个进程共用一个 GPU 上下文，它们提交的 kernel 按同一个上下文调度，不再需要来回切换，还可以给不同进程分配不同的算力占比。使用前先确认 Orin 上的 CUDA 版本支持 MPS，并确认进程之间隔离性的变化可以接受。 |
| 把部分计算挪到 DLA 等专用单元 | 减少同时在 GPU 上运行的进程（第 4 章）。 |

# 节点内部的典型改法二：多余拷贝与动态分配

## 需要理解的概念

| 概念 | 说明 | 和性能的关系 |
|-|-|-|
| 主机内存和设备内存 | CPU 使用的内存和 GPU 使用的显存。Orin 上两者物理上是同一块芯片，但它们之间的拷贝仍然要花时间 | CPU 和 GPU 之间每搬一次数据都要占用时间 |
| 普通内存和锁页内存 | 用 `malloc` 分配的普通内存可以被操作系统换出；用 `cudaHostAlloc` 分配的锁页内存不会被换出 | 异步拷贝只有使用锁页内存才真正异步 |
| 拷贝的类型 | 主机到设备（H2D）、设备到主机（D2H）、设备到设备（D2D） | 前两种在 CPU 和 GPU 之间搬数据，最容易多余，也可以考虑零拷贝优化 |
| 每次拷贝的耗时 | 约等于数据量除以有效带宽，再加上一笔固定开销 | 小块数据多次拷贝时，固定开销占的比例很高 |
| cudaMalloc 和 cudaFree | 分配和释放显存。耗时不确定，还可能引起设备同步 | 不要在每帧都执行的代码路径里调用 |

## 常见的多余拷贝和分配

这一节分两类：写法看上去是异步的，实际退化成了同步；以及本来可以不拷贝的数据。

nvtx结果如图：

![nsys 时间线截图](images/nsys_pageable_dtoh.png)

### 异步接口退化成同步的例子

| 写法 | 为什么退化成同步 | 改法 |
|-|-|-|
| cudaMemcpyAsync 的源或者目的是普通内存 | 普通内存可以被操作系统换出，驱动不能直接对它做 DMA。驱动要先把数据搬到内部的锁页缓冲区，这段是同步的；拷贝开始之前，还会等待这条 Stream 上之前的工作完成 | 主机端的缓冲换成锁页内存，用 cudaMallocHost 或者 cudaHostAlloc 分配 |
| 异步接口的 Stream 参数传了 0 | 0 是旧版默认流，它会和其他 Stream 上的工作互相等待，不同 Stream 上的工作无法同时进行 | 使用 cudaStreamCreateWithFlags 创建的非阻塞 Stream（第 5 章） |
| 使用了 cudaMemcpy、cudaMemset 这类不带 Async 的接口 | 这些接口返回时，拷贝已经完成，CPU 在这段时间里只能等待 | 换成带 Async 的接口，并指定 Stream |
| 提交之后立刻调用 cudaStreamSynchronize 或者 cudaEventSynchronize | 接口是异步的，但后面紧跟着等待，效果和同步执行一样 | 把同步放到一帧的末尾，只做一次（第 5 章） |
| 每帧都调用 cudaMalloc 和 cudaFree | 分配和释放本身要花时间，还可能带来隐式的同步 | 初始化时分配一次，之后复用；大小会变化时用 cudaMallocAsync |

反过来也要注意：去掉同步之后，CPU 不能在 GPU 或者拷贝还没有完成时就去读写那块缓冲，否则会读到旧数据，而且结果时对时错。异步拷贝必须配合锁页内存和放置位置正确的同步。

```cpp
float* h_input = (float*)malloc(in_bytes);        // 普通内存
cudaMemcpyAsync(d_input, h_input, in_bytes, cudaMemcpyHostToDevice, stream);

// 改法：换成锁页内存，拷贝才真正异步
float* h_pinned = nullptr;
cudaMallocHost(&h_pinned, in_bytes);                 // 等同于带默认标志的 cudaHostAlloc
cudaMemcpyAsync(d_input, h_pinned, in_bytes, cudaMemcpyHostToDevice, stream);
```

### 零拷贝，以及几种内存分配方式的区别

零拷贝指 CPU 和 GPU 之间不做显式的数据搬运，由使用的一方直接访问数据。它取决于用哪种方式分配内存。

| 分配方式 | CPU 和 GPU 之间怎么传递数据 | 适合的场景 | 代价 |
|-|-|-|-|
| cudaMalloc | 内存在 GPU 侧。CPU 不能直接访问，必须用 cudaMemcpyAsync 拷贝 | 数据只在 GPU 上使用 | CPU 和 GPU 之间每次传递都要拷贝 |
| cudaMallocHost | 内存在 CPU 侧，是锁页内存，不会被操作系统换出。Orin 上锁页内存同时映射给 GPU，有两种用法。一是用 cudaMemcpyAsync 拷贝到 GPU 侧，拷贝直接通过 DMA 进行，是真正异步的。二是不拷贝，让 GPU 上的 kernel 通过指针直接访问，这就是零拷贝。已有的普通内存可以用 cudaHostRegister 注册成锁页内存 | 输入和输出缓冲，配合异步拷贝和双缓冲；或者让 GPU 直接访问数据量小、只访问一次的数据 | 锁页内存不会被换出，分配得太多会挤压系统的可用内存 |
| cudaMallocManaged（统一内存） | 内存在 CPU 和 GPU 之间迁移。CPU 和 GPU 使用同一个指针，不写拷贝，哪一方访问时，数据由 CUDA 自动迁移到那一侧。迁移到 GPU 侧之后，GPU 访问时可以经过 L2 缓存 | 数据在 CPU 和 GPU 之间分阶段使用，访问的位置不好预测 | 第一次访问时才迁移，耗时不稳定。实时路径上用 cudaMemPrefetchAsync 提前迁移 |

cudaMallocHost 和 cudaMallocManaged 都可以不写拷贝，区别在于数据在哪里、怎么被缓存。锁页内存始终在 CPU 侧，GPU 直接访问它，数据不迁移。统一内存的数据由 CUDA 迁移到正在访问的一侧，到了 GPU 侧之后访问时可以经过 L2 缓存。两者读写的性能互有差异，哪种更快取决于数据量和访问模式，需要在 Orin 上实测。

```cpp
float* data = nullptr;
cudaMallocManaged(&data, n * sizeof(float));
InitOnCpu(data, n);                                   // CPU 写入
cudaMemPrefetchAsync(data, n * sizeof(float), device, stream);   // 提前迁移到 GPU
LaunchKernel(data, n, stream);                        // GPU 使用
cudaStreamSynchronize(stream);
ReadOnCpu(data, n);                                   // 同步之后，CPU 读到的才是 GPU 写入的结果
```

模块之间和数据源头也有不拷贝的做法：

- **让 GPU 直接使用采集或者编解码硬件输出的缓冲**，通过 CUDA 的外部内存接口映射，省掉 CPU 上的中间拷贝。使用前先确认采集链路和 CUDA 驱动是否支持。
- **进程之间共享同一块 GPU 侧的缓冲**，代替先拷回 CPU、再发给对方的过程。CUDA 提供了进程间共享显存的接口，使用前先确认 Orin 上是否支持。
- **每帧都用 `cudaMalloc` 和 `cudaFree` 申请和释放临时缓冲**。改法：初始化时分配一次，之后重复使用。
- **预处理在 CPU 上做，再把整幅结果拷到 GPU**。改法：把预处理改成 GPU 上的操作，省掉这次拷贝。
- **中间结果拷回 CPU 做少量计算，再拷回 GPU**。改法：把这部分计算留在 GPU 上。
- **用普通内存调用 `cudaMemcpyAsync`，以为它是异步的**。改法：换成锁页内存。
- **同一份数据拷贝多次**。改法：拷贝一次，之后一直在 GPU 上使用。

## 反例和改法

```cpp
void* d_input = nullptr;
void* d_output = nullptr;
cudaMalloc(&d_input, in_bytes);
cudaMalloc(&d_output, out_bytes);

PreprocessOnCpu(frame, h_input);                                    // 结果在普通内存中
cudaMemcpy(d_input, h_input, in_bytes, cudaMemcpyHostToDevice);     // 同步拷贝
context_->enqueueV3(stream, nullptr);
cudaMemcpy(h_output, d_output, out_bytes, cudaMemcpyDeviceToHost);  // 同步拷贝

cudaFree(d_input);
cudaFree(d_output);
```

```cpp
// 初始化时执行一次
cudaMalloc(&d_input_, in_bytes);
cudaMalloc(&d_output_, out_bytes);
cudaHostAlloc(&h_input_, in_bytes, cudaHostAllocDefault);   // 锁页内存
cudaHostAlloc(&h_output_, out_bytes, cudaHostAllocDefault);

// 每帧执行：拷贝和推理排在同一条 Stream 上，帧末同步一次
PreprocessOnCpu(frame, h_input_);
cudaMemcpyAsync(d_input_, h_input_, in_bytes, cudaMemcpyHostToDevice, stream);
context_->enqueueV3(stream, nullptr);
cudaMemcpyAsync(h_output_, d_output_, out_bytes, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
```

如果确实需要频繁分配大小不同的显存，改用 `cudaMallocAsync` 和 `cudaFreeAsync`。这两个接口按 Stream 的顺序分配和释放，开销比 `cudaMalloc` 小得多。

说明问题时，用 `cuda_gpu_mem_time_sum` 给出拷贝的总耗时，用带 `--cuda-memory-usage=true` 采集的报告给出每帧分配的次数和大小，再指出其中哪些可以去掉。修改之后重新采集，确认 Stream 行里的拷贝变短或者消失，提交线程行不再出现分配和同步拷贝。

# GPU 越界访问的排查

越界指 kernel 读写了自己申请的内存范围之外的地址。它通常表现为进程崩溃或者节点没有输出，而不是单纯的耗时变长。

## 越界的表现

| 现象 | 说明 |
|-|-|
| CUDA 调用返回 cudaErrorIllegalAddress（错误码 700） | 最常见的情况，含义是 kernel 访问了非法地址 |
| CUDA 调用返回 cudaErrorMisalignedAddress | 访问的地址不满足对齐要求，例如把不是 4 字节对齐的地址当成 float 指针使用 |
| 之后这个进程的所有 CUDA 调用都失败 | 越界发生之后，这个进程的 GPU 上下文不能继续使用，只能重启进程。表现上是整个节点没有输出，而不是其中某个模块出错 |
| 内核日志里有 GPU 驱动的报错 | 在 Orin 上用 dmesg 查看，驱动是 nvgpu。报错的时间可以用来对应到具体是哪一帧。在带独立显卡的 x86 机器上，对应的是 NVRM: Xid 报错 |
| 没有报错，但计算结果不对 | 越界的地址正好落在进程里另一块可用的内存上，读写到了别的数据。这种情况只能通过比对结果发现 |

## 排查步骤

1. 检查所有 CUDA 调用的返回值，找到第一个报错的调用，记下它所在的位置和发生的时间。
2. 确认真正出错的位置。kernel 是异步执行的，越界的 kernel 在启动时不会报错，错误要到之后的第一次同步或者提交时才返回，所以第一个报错的调用通常不是肇事者。复现时让每个 kernel 执行完再往下走，有两种做法。一是设置环境变量 CUDA_LAUNCH_BLOCKING=1，让每个 kernel 都同步执行。二是在代码里，每次提交 kernel 之后都调用一次 cudaDeviceSynchronize。两种做法下，第一个报错的位置都紧跟在真正出错的 kernel 后面。cudaDeviceSynchronize 等待的是进程里所有 Stream 上的工作，有多个线程在提交时，遇到报错的线程不一定是提交出错 kernel 的那个线程。
3. 用 compute-sanitizer 找出越界的 kernel、线程编号和访问的地址，命令见下方。
4. 去掉 CUDA_LAUNCH_BLOCKING 和插入的同步调用，重新运行，确认问题消失。

```bash
# 做法一：让每个 kernel 同步执行
export CUDA_LAUNCH_BLOCKING=1
./app

# 找出越界的 kernel、线程编号和访问的地址
compute-sanitizer --tool memcheck --target-processes all ./app
```

```cpp
LaunchKernelA(args, stream);
cudaDeviceSynchronize();   // 在这里报错，说明出错的是它前面的 kernel

EnqueueNextStep(stream);
cudaDeviceSynchronize();
```

## 用 cuda-gdb 和 GPU coredump 定位

前面两种做法都要等 kernel 执行完才知道结果。cuda-gdb 可以在出事的指令上直接停下来，能看到源码行和线程编号。要看到源码行，代码需要带调试信息编译。有的 GPU 异常是延迟报告的，停下的位置可能在出事指令的后面，这时以 \$errorpc 指向的位置为准。

| 方法 | 做法 | 适合的情况 |
|-|-|-|
| 在 cuda-gdb 里运行 | 用 cuda-gdb 启动程序。GPU 出现异常或者 CUDA 接口返回错误时，调试器报告并停下来。用 where 看停在哪一行，用 print \$errorpc 看和异常对应的指令，用 info cuda kernels 和 info cuda threads 看是哪个 kernel、哪个线程。问题不是每次都出现时，重复运行到复现为止 | 可以交互调试的环境 |
| 出现异常后再挂上调试器 | 设置环境变量 CUDA_DEVICE_WAITS_ON_EXCEPTION=1。程序照常运行，出现 GPU 异常时停下来等待调试器，这时再用 cuda-gdb 挂到这个进程上 | 要运行很久才复现，或者不想一直在调试器里运行 |
| GPU coredump | 设置环境变量 CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1，出现 GPU 异常时把现场写进文件，事后用 cuda-gdb 打开。在 x86 的 Linux 机器上使用 | 程序在异常之后直接退出，或者要保留现场以后再分析 |

默认情况下，CUDA 接口调用返回错误时，调试器只打印警告，程序继续运行。用 set cuda api_failures 改成停下来，排查越界时用 stop_all：

| 设置 | 含义 |
|-|-|
| set cuda api_failures ignore | 默认值。严重的错误只打印警告 |
| set cuda api_failures ignore_all | 所有错误都只打印警告 |
| set cuda api_failures stop | 出现严重的错误时停下 |
| set cuda api_failures stop_all | 任何 CUDA 接口返回任何错误时都停下，包括不严重的错误 |
| set cuda api_failures hide | 不报告接口的错误 |

```bash
# 在调试器里运行
cuda-gdb ./app
(cuda-gdb) set cuda api_failures stop_all   # 任何 CUDA 接口返回错误时都停下来
(cuda-gdb) run
(cuda-gdb) where                           # 停下之后，看停在哪一行
(cuda-gdb) print $errorpc                  # 看和 GPU 异常对应的指令地址
(cuda-gdb) info cuda kernels               # 看是哪个 kernel

# 出现异常之后再挂上调试器
CUDA_DEVICE_WAITS_ON_EXCEPTION=1 ./app        # 记下进程号，例如 12345
cuda-gdb -p 12345

# GPU coredump
CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_COREDUMP_FILE=/tmp/gpu_core_%p ./app
cuda-gdb
(cuda-gdb) target cudacore /tmp/gpu_core_12345
```

## 常见原因
| 原因 | 典型场景 |
|-|-|
| 下标超出了缓冲的范围 | 图像的宽、高或者通道数和缓冲不一致，例如裁剪、缩放、补边之后没有同步修改尺寸。缓冲每一行的字节数大于宽乘以通道数，按下标计算时却按紧密排列处理 |
| 下标计算溢出 | 大图上用 int 计算下标，宽乘高之后超出了 int 的范围，结果变成负数。改用 64 位整数 |
| 启动的线程数量算错 | 按元素个数给各线程块分配任务时没有向上取整，边界上的线程块访问到了末尾之后 |
| 使用了已经释放的显存 | cudaFree 之后指针仍然被传给 kernel；多帧共用的缓冲被提前释放，或者换成了别的地址 |
| 把 CPU 上的指针当成 GPU 指针 | 没有注册成锁页内存的普通内存，直接传给 kernel 访问（第 6 章） |
| 指针没有初始化，或者申请内存失败 | cudaMalloc 失败之后指针是空的，没有检查就继续使用 |
| TensorRT 的输入输出绑定不对 | 绑定的缓冲尺寸和 engine 的定义不一致；binding 的顺序和名字对不上；同一个执行上下文被多个线程同时使用 |
| plugin 内部越界 | plugin 按固定的维度编写，输入的维度变化之后越界 |

## 排查时的注意事项
- **问题可能时有时无**。有的越界由时序引起，例如 GPU 还在读一块缓冲，另一条 Stream 已经改写了其中的指针或者尺寸。CUDA_LAUNCH_BLOCKING、插入同步和 compute-sanitizer 都会改变执行时序，可能让问题暂时消失。先用不改变时序的方法（检查返回值、看内核日志），再用这些方法。
- **报出来的是 TensorRT 内部的 kernel**。这时对不上自己的代码，改为检查输入输出绑定的尺寸和地址，以及 plugin 的实现。
- **compute-sanitizer 会让程序慢很多**，只在复现问题时使用。Orin 上是否带有这个工具取决于 JetPack 的版本，使用前先执行 compute-sanitizer --version 确认。
- **统计耗时时去掉重启阶段**。越界之后进程重启，要重新初始化 CUDA 和模型，这一段的耗时和冷启动同样处理（第 3 章）。
- **先确认 CUDA_LAUNCH_BLOCKING 生效**。用一个确定会越界的 kernel 试一次，看报错是否出现在启动它的地方。没有生效时，改用在代码里插入同步的做法。
- **cuda-gdb 下程序运行得慢**，同样会改变执行时序，只在复现问题时使用。报错的位置在 TensorRT 内部的 kernel 里时看不到自己的源码，按上面“报出来的是 TensorRT 内部的 kernel”那一条处理。

# P0 自查清单

| 能力 | 自查项 | 完成标志 |
|-|-|-|
| 数据流图 | 是否画出了当前层次的所有节点、每个节点的输入路数，以及节点之间有无队列 | 能指出任意一个节点有几路输入 |
| 段到段时延 | 每个节点是否都记录了到达、开始、结束三个时刻；是否使用同一个时钟，数据是否带编号 | 能给出每个节点的处理时间和排队时间 |
| 关键路径 | 是否逐帧回溯关键路径，并统计了分布 | 能说出最大的时延来源，以及它所占的帧比例 |
| 资源监控 | 测试时是否同步记录 tegrastats；是否理解各主要字段 | 能判断瓶颈方向是 CPU、GPU、内存带宽，还是过热降频 |
| nsys 采集 | 四种采集方式是否都实际运行过；是否清楚哪些参数写在 launch 上，哪些写在 start 上 | 需要时能抓到包含坏帧的报告 |
| 时间线分析 | 能否认出四类现象，并对应到原因表中的某一行 | 能说出慢的环节属于哪一类原因，依据是什么 |
| 优化和验证 | 优化之后是否重新测量，并对比关键路径 | 能说明关键路径是否漂移，漂移到了哪里 |
| 原理和改法 | 能否解释同步调用、普通内存上的拷贝、每帧分配各自的代价 | 能给出改法，并用修复前后的报告证明有效 |
| 排查越界 | 是否用 compute-sanitizer 定位过越界；是否知道第一个报错的调用不一定是最初出错的位置 | 出现越界的报错之后，能定位到触发的 kernel |

---

本文档由飞书工具 Lark-Cli 创建
# 第 9 周：Collective Communication 与 NCCL 入门

本周在一台没有 GPU 的 Mac 上，用 8 个 CPU 进程和 gloo 后端做实验。集合通信的结果与后端无关，但 gloo 的时间不代表 NCCL 的时间。本页的时间模型里凡是写着"NVLink""InfiniBand"的数字都是按假设的链路参数算出来的，不是测量值。多卡实测要到第 18 周，在真实多卡上的加速比是未实测状态。

## 这一周真正新的东西

- 梯度同步的通信量与卡数几乎无关，但固定次数的延迟项与卡数成正比。这决定了小消息该用 tree、大消息该用 ring。
- 在 8 张卡的模型里，1 MB 的消息有 96% 的时间花在延迟上（推断）。把梯度切成很小的桶，会让延迟项成为主要开销。这是第 10 周分桶大小的前提。

## 概念

**点对点通信与集合通信**：点对点是一个 rank 发、一个 rank 收（`send` / `recv`）。集合通信是一组 rank 一起完成的操作。集合通信可以用点对点实现，本页的手写 ring 就是这样做的；第 12、13 周的流水线和 Ring Attention 直接用点对点。

**集合通信**：一组进程（每个进程叫一个 rank）一起完成的一次数据交换。常用的六种：

| 名称 | 做什么 | 典型用途 |
|---|---|---|
| Broadcast | 一个 rank 的数据发给所有 rank | 广播模型参数 |
| Reduce | 所有 rank 的数据加起来，结果放在一个 rank | 较少单独使用 |
| AllReduce | 所有 rank 的数据加起来，结果每个 rank 都有一份 | 数据并行同步梯度 |
| ReduceScatter | 加起来之后，每个 rank 只拿结果的 1/n | 流水线并行、ZeRO |
| AllGather | 每个 rank 的一小块拼成完整数据，每个 rank 都有一份 | 张量并行、ZeRO |
| All-to-All | 每个 rank 给每个 rank 发一段不同的数据 | DeepSpeed-Ulysses（第 13 周）、MoE |

**延迟-带宽模型**：一次传输的时间 = 延迟 α + 字节数 M ÷ 带宽 B。α 是发起一次传输的固定开销，假设值是 NVLink 10 微秒、InfiniBand HDR 20 微秒；B 是假设的链路带宽，NVLink 300 GB/s、InfiniBand HDR 25 GB/s。消息小的时候延迟占主导，消息大的时候带宽占主导。

**Ring AllReduce**：把每个 rank 的数据切成 n 份，分两个阶段。

1. Reduce-scatter：转 n-1 步，每步每个 rank 把手里的一块发给下一个 rank，同时收到上一级发来的一块并加到自己的另一块上。转完后 rank r 手里是第 r 块的总和。
2. All-gather：再转 n-1 步，每步把已经加完的那一块传下去。转完后每个 rank 都有完整的结果。

每个 rank 每步发一块，大小是 M/n，一共 2(n-1) 步，所以每个 rank 发送的字节数是 2(n-1)/n × M。8 个 rank 时是 1.75 M，rank 越多越接近 2 M，但不会超过 2 M。这是 allreduce 的关键性质：数据量变大 n 倍，每个 rank 发送的数据只变 2 倍。

**一个单位**：本页把一次 reduce-scatter 或一次 all-gather 的通信量叫一个单位，等于 (n-1)/n × M。一次 allreduce 是两个单位。

**总线带宽**：链路上实际流过的速度。每个 rank 有一个发口和一个收口，ring 在任何时候让所有 rank 同时收发，所以总线带宽是算法带宽的 2(n-1)/n 倍。

**Tree AllReduce**：把 allreduce 拆成从叶子到根的 reduce 和从根到叶子的 broadcast。n 个 rank 时每半边是 log2(n) 步，每步传整个消息，所以时间按 2·log2(n) × (α + M/B) 计，每个 rank 发送的字节不超过 2·log2(n) × M。步数少，适合小消息。双二叉树 (double binary tree) 是 NCCL 的做法：建两棵互补的二叉树，让每个 rank 在两棵树里最多各当一次中间节点，这样下行广播时每个 rank 都能一边收一边发，不会因为根节点只能发不能收而浪费一半带宽。这一段来自 NCCL 论文的结论，没有读源码验证。

**几种链路的角色**（通用知识，本页没有测量）：

| 链路 | 连接什么 | 假设的延迟 | 假设的带宽 |
|---|---|---:|---:|
| NVLink | 同一台机器里的 GPU 之间 | 10 微秒 | 300 GB/s |
| PCIe | GPU 与 CPU、网卡之间 | 不在本页的模型里 | 通常低于 NVLink |
| InfiniBand / RoCE | 机器与机器之间 | 20 微秒 | 25 GB/s |

InfiniBand 和 RoCE 是跨节点网络的两类实现，本页的时间模型把它们当成同一种链路。

## 环境

- Apple M4，CPU，torch 2.16，8 个进程，gloo 后端。
- 代码：`llm-training-lab/src/llm_training_lab/collectives.py`（手写 ring 集合通信、时间模型），`llm-training-lab/src/llm_training_lab/distributed.py`（启动多个进程）。

## 命令

```bash
cd 03-GPU与AI/大模型训练加速/llm-training-lab   # 从 WorkNotes 仓库的根目录进入
bash scripts/run_week9.sh          # 输出在 out/week9/collectives.md
uv run pytest -q tests/test_collectives.py
```

## 实际输出

### gloo 实测：8 个进程做 allreduce

| 消息 | 内置 allreduce (ms) | 手写 ring allreduce (ms) | 每个 rank 发送的字节 | 每个 rank 发送的消息数 |
|---|---:|---:|---:|---:|
| 4 字节 | 0.338 | 1.952 | 56 字节 | 14 |
| 64 KB | 3.203 | 2.004 | 1.750 × 消息大小 | 14 |
| 1 MB | 4.039 | 3.461 | 1.750 × 消息大小 | 14 |
| 4 MB | 7.545 | 8.984 | 1.750 × 消息大小 | 14 |
| 16 MB | 24.247 | 33.106 | 1.750 × 消息大小 | 14 |

用内置 allreduce 的实测时间做最小二乘拟合，得到这台机器上 gloo 的延迟是 144 微秒，带宽是 1.32 GB/s。（实测，只描述这台 Mac 的 CPU。）

### 模型：8 张卡上 ring allreduce 的时间（推断，链路参数是假设）

| 链路 | 消息 | 时间 | 延迟所占比例 | 算法带宽 (GB/s) | 总线带宽 (GB/s) |
|---|---|---:|---:|---:|---:|
| NVLink | 64 KB | 0.14 ms | 100% | 0.47 | 0.82 |
| NVLink | 1 MB | 0.146 ms | 96% | 7.18 | 12.56 |
| NVLink | 16 MB | 0.238 ms | 59% | 70.53 | 123.43 |
| NVLink | 256 MB | 1.706 ms | 8% | 157.36 | 275.38 |
| NVLink | 1 GB | 6.403 ms | 2% | 167.68 | 293.44 |
| InfiniBand HDR | 64 KB | 0.285 ms | 98% | 0.23 | 0.40 |
| InfiniBand HDR | 1 MB | 0.353 ms | 79% | 2.97 | 5.19 |
| InfiniBand HDR | 16 MB | 1.454 ms | 19% | 11.54 | 20.19 |
| InfiniBand HDR | 256 MB | 19.07 ms | 1% | 14.08 | 24.63 |
| InfiniBand HDR | 1 GB | 75.44 ms | 0% | 14.23 | 24.91 |

### ring 与 tree 时间相等的消息大小（推断）

| 链路 | 卡数 | 临界消息大小 |
|---|---:|---:|
| NVLink | 8 | 5.5 MB |
| NVLink | 64 | 33.3 MB |
| InfiniBand HDR | 8 | 919 KB |
| InfiniBand HDR | 64 | 5.5 MB |

### 同步一次梯度的三种做法（推断，8 张卡）

| 梯度 | 大小 | 链路 | ring | tree | 先归约到一张卡再广播 |
|---|---|---:|---:|---:|---:|
| 本实验模型，float32 | 0.07 GB | InfiniBand HDR | 5.4 ms | 17.6 ms | 41.1 ms |
| 7B 模型，16 位 | 14.00 GB | NVLink | 81.8 ms | 280.1 ms | 653.5 ms |
| 7B 模型，16 位 | 14.00 GB | InfiniBand HDR | 980.3 ms | 3360.1 ms | 7840.3 ms |

## 解释

**1. 通信量由算法决定，与卡数几乎无关。** 实测每个 rank 发送 1.750 × 消息大小，与公式 2(n-1)/n 一致。4 字节的消息发送了 56 字节，因为 8 个 rank 平分 4 字节不够分，每个分片至少占一个元素（float32 是 4 字节）。每个 rank 每步发一个分片，14 步共 56 字节。小消息的实际开销由消息条数决定，不由字节数决定。

**2. 时间有两部分，哪个占主导取决于消息大小。** NVLink 上 1 MB 的消息有 96% 的时间是延迟：14 步，每步 10 微秒，一共 0.14 ms，这是 8 张卡上 allreduce 时间的下限，消息再小也降不下去。到了 1 GB，带宽占 98%。InfiniBand 上这个转折点更早，因为带宽小、延迟大，1 MB 时已经有 21% 是带宽时间。

**3. ring 擅长大消息，tree 擅长小消息。** ring 有 2(n-1) 步，tree 只有 2·log2(n) 步（8 张卡是 6 步），但 tree 每一步都传整个消息。两者时间相等的消息大小，NVLink 8 张卡是 5.5 MB，InfiniBand 8 张卡是 919 KB。卡数从 8 增加到 64，临界点变大 6 倍，因为 ring 的步数从 14 增加到 126 而 tree 只从 6 增加到 12。NCCL 对小消息用 tree、对大消息用 ring，原因就在这里（NCCL 的选择规则没有读源码确认）。

**4. 不应该先归约到一张卡。** 这种做法让一张卡的网卡承载全部数据，7B 模型的梯度在 InfiniBand 上要 7.8 秒，是 ring 的 8 倍，正好等于卡数。

**5. 手写 ring 在小消息上比内置实现慢。** 4 字节时手写版 1.95 ms，内置 0.34 ms。手写版发 14 条消息，每条都要单独发起和等待，每条的开销约 140 微秒，与拟合出的延迟一致。消息到 16 MB 时两者接近（33 ms 对 24 ms），时间由带宽决定，发起开销不再重要。

**6. Reduce-scatter 和 all-gather 各是一个单位。** 一个单位的时间是 (n-1)·α + (n-1)/n · M/B。7B 模型的梯度在 InfiniBand 上是一个单位 526 ms，allreduce 是两个单位 1053 ms（第 11 周修正后的数字）。第 11 周会看到 ZeRO-2 把梯度的 allreduce 换成 reduce-scatter，梯度的通信时间因此减半。

## 面试时怎么讲

- Ring AllReduce 每张卡发送 2(n-1)/n 倍数据量，与卡数基本无关；时间下限是 2(n-1) 倍延迟。
- 小消息看延迟、用 tree，大消息看带宽、用 ring；InfiniBand 上分界点在 1 MB 左右（假设的链路参数）。
- 梯度同步的代价每一步是固定的，与 batch 大小无关，所以扩大 batch 或用梯度累积能摊薄它。这是第 10 周的内容。

## 复盘

- 做对的：先用一个 rank 手工推出 reduce-scatter 之后每个 rank 拿到哪一块，再写代码。测试检查三件事：手写结果与内置集合通信一致；每个 rank 发送的字节数和消息数等于公式算出的值；时间模型在延迟为 0 或带宽为 0 时退化成只剩带宽项或只剩延迟项。
- 走弯路的：输出表里 4 字节那一行的"每个 rank 发送的字节"显示为"14.000 × 消息大小"，容易被读成 14 字节。查 JSON 输出确认是 56 字节（14 条消息，每条 4 字节）。小消息的发送量要看绝对字节数，不能看它与消息大小的比值。
- 没有验证的：时间模型只在一台 CPU 上拟合过，GPU 上的延迟和带宽是假设值。

## 没有做的内容

- 读 NCCL 源码，确认它选择 ring 还是 tree 的规则、双二叉树 (double binary tree) 的实现。
- 在 GPU 上实测 NVLink 和 InfiniBand 的延迟与带宽，校准本页的时间模型。多卡实测是未实测状态，等第 18 周。
- NCCL 的拓扑感知 (topology awareness)、通信组 (communicator) 的创建开销、与计算的重叠。重叠在第 10 周用模型计算讨论。

更新时间：2026-12-22

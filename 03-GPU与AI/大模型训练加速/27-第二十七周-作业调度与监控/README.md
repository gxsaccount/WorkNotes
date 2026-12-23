# 第 27 周：作业调度与监控

本周讲两件事：多机训练作业怎样申请到全部资源并同时开始，以及怎样用指标判断一个训练是不是在正常前进。本周只有文本，实验还没有做。文中的数字分三种来源：步时间和吞吐引用[第 16 周](../16-第十六周-大规模训练系统与扩展/README.md)的实测和推算；恢复时间引用[第 26 周](../26-第二十六周-分布式Checkpoint与故障恢复/README.md)的推断；调度的小例子是按假设算的。每张表的标题都标了是哪一种。

## 这一周真正新的东西

- 多进程的作业要等全部资源到齐才能开始，这叫 gang scheduling。否则两个作业可能各占到一部分资源，都在等对方让出剩下的部分，结果谁也跑不起来。
- Kueue 把“能不能开始”和“放在哪台机器上”分开。它按配额决定一个作业能不能开始，具体把每个进程放到哪台机器，仍由 Kubernetes 自己的调度器完成。配额够，不代表机器放得下。
- 监控指标分两类。MFU、通信占比描述此刻这一步，是瞬时值。有效吞吐、平均恢复时间要把故障、恢复和排队的时间都算进去，要按整段时间算。7B 模型在 64 张卡上，MFU 按假设是 40%，有效吞吐比例最高只有 98.5%（模拟）。
- GPU 指标说明显卡在做什么，训练指标说明训练有没有进展。GPU 利用率一直很高的作业可能已经卡死，判断有没有进展要看步数是否在增加、距离上一次成功的保存过去了多久。
- DCGM Exporter 的指标名随版本改过。当前主分支的指标名带着单位，例如 `DCGM_FI_DEV_FB_USED_BYTES`、`DCGM_FI_DEV_GPU_TEMP_CELSIUS`；较早版本的指标名不带单位，例如 `DCGM_FI_DEV_FB_USED`、`DCGM_FI_DEV_GPU_TEMP`（较早的名字按记忆）。做面板之前，先在自己的环境里查一遍实际输出的指标名。

## 概念

**作业（Job）**：一次完整的训练任务。它由一组一起工作的进程组成。

**队列与配额**：作业先进入队列；配额规定一个队列最多能同时用多少资源。

**资源**：作业申请的东西，例如 CPU 的核数、内存的大小、GPU 的数量。在 Kubernetes 里，GPU 的资源名是 `nvidia.com/gpu`。

**Gang scheduling（成组调度）**：一个作业申请的所有资源要么一次性全部满足并同时启动，要么一个也不启动。

**All-or-Nothing**：与 gang scheduling 相同的意思，Kueue 的文档里用这个词。

**死锁**：几个作业各自占着一部分资源，同时等待别的作业释放资源，而且谁都不肯先释放。

**Pod**：Kubernetes 里最小的运行单位，一个或几个容器。训练的每个进程通常是一个 Pod。

**Exporter**：把某个系统内部的状态转换成监控系统能读取的格式的程序。

**Prometheus**：监控系统。它定时到各个 exporter 提供的地址上读取指标，并存成带时间戳的序列。

**DCGM**：NVIDIA 的 GPU 管理工具；DCGM Exporter 把它采集的 GPU 指标提供给 Prometheus。

**Grafana**：把 Prometheus 里的数据画成图表面板的工具。

## 作业调度

### 为什么需要成组调度（推断）

假设集群有 6 张 GPU。作业 A 需要 4 张，要运行 6 小时；作业 B 也需要 4 张，要运行 4 小时。

| 调度方式 | 结果 |
| --- | --- |
| 不成组 | A、B 各拿到 3 张，都在等第 4 张，谁也跑不起来 |
| 成组，A 先开始 | A 用 0～6 小时，B 用 6～10 小时，总共 10 小时 |
| 成组，B 先开始 | B 用 0～4 小时，A 用 4～10 小时，总共 10 小时 |

成组调度保证了作业能开始。两种顺序的总时间相同，GPU 在这 10 小时里的占用都是 (4 × 6 + 4 × 4) / (6 × 10) = 67%。剩下的时间 GPU 空闲，是因为没有作业能用上剩下的 2 张卡。

### Kubernetes 加 Volcano

Volcano 为 Kubernetes 增加队列和成组调度。下面的作业定义对照的是 Volcano 官方文档里的示例，没有运行过。

```yaml
apiVersion: batch.volcano.sh/v1alpha1
kind: Job
metadata:
  name: lab-train
spec:
  minAvailable: 2
  schedulerName: volcano
  queue: default
  plugins:
    pytorch: ["--master=master", "--worker=worker"]
  policies:
    - event: PodEvicted
      action: RestartJob
  tasks:
    - name: master
      replicas: 1
      policies:
        - event: TaskCompleted
          action: CompleteJob
      template:
        spec:
          restartPolicy: OnFailure
          containers:
            - name: master
              image: 训练镜像
              resources:
                limits:
                  nvidia.com/gpu: 1
    - name: worker
      replicas: 1
      template:
        spec:
          restartPolicy: OnFailure
          containers:
            - name: worker
              image: 训练镜像
              resources:
                limits:
                  nvidia.com/gpu: 1
```

| 字段 | 含义 |
| --- | --- |
| `minAvailable` | 至少这么多 Pod 能同时拿到资源，作业才开始启动。这里两个任务各 1 个副本，取 2 就是要求全部到齐；取 1 则允许只启动一部分 |
| `queue` | 作业提交到的队列 |
| `plugins.pytorch` | 自动为进程设置 `MASTER_ADDR`、`MASTER_PORT`、`WORLD_SIZE`、`RANK` 这几个环境变量；`--master` 和 `--worker` 指出哪个任务是主进程 |
| `policies` | 某个事件发生时执行的动作。`PodEvicted` 表示有 Pod 被驱逐，`RestartJob` 表示重新启动整个作业 |
| `TaskCompleted` 加 `CompleteJob` | 某个任务的 Pod 全部成功结束，就把整个作业标记为完成 |

其他的事件有 `PodFailed`、`PodPending`、`Unknown`；其他的动作有 `RestartTask`、`RestartPod`、`AbortJob`、`TerminateJob`。`PodEvicted` 加 `RestartJob` 这一对组合，就是“有进程被驱逐时整组重新启动”的自动恢复：一个进程坏了，其余进程在下一次集合通信时超时退出，作业系统重新启动整个作业，训练程序从最新的 checkpoint 继续（[第 26 周](../26-第二十六周-分布式Checkpoint与故障恢复/README.md)）。

### Kubernetes 加 Kueue

Kueue 负责配额和排队。下面三个对象对照的是 Kueue 官方文档里的示例，没有运行过。

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: cluster-queue
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["cpu", "memory", "pods", "nvidia.com/gpu"]
      flavors:
        - name: default-flavor
          resources:
            - name: cpu
              nominalQuota: 16
            - name: memory
              nominalQuota: 64Gi
            - name: pods
              nominalQuota: 16
            - name: nvidia.com/gpu
              nominalQuota: 8
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  namespace: default
  name: user-queue
spec:
  clusterQueue: cluster-queue
---
apiVersion: batch/v1
kind: Job
metadata:
  generateName: lab-train-
  namespace: default
  labels:
    kueue.x-k8s.io/queue-name: user-queue
spec:
  parallelism: 8
  completions: 8
  completionMode: Indexed
  template:
    spec:
      restartPolicy: Never
      containers:
        - name: trainer
          image: 训练镜像
          resources:
            requests:
              cpu: "2"
              memory: 8Gi
              nvidia.com/gpu: 1
```

| 对象 | 作用 |
| --- | --- |
| ClusterQueue | 整个集群范围的配额。上例规定同时最多使用 16 个 CPU、64Gi 内存、16 个 Pod、8 张 GPU |
| LocalQueue | 一个命名空间里的队列，指向一个 ClusterQueue。用户把作业提交到 LocalQueue |
| Job 上的标签 `kueue.x-k8s.io/queue-name` | 指明提交到哪个 LocalQueue。作业提交时先处于暂停状态，配额够了一次性放开 |
| `completionMode: Indexed` | 每个 Pod 有一个从 0 开始的编号，进程用它作为自己的序号 |

Kueue 实现成组调度用了几层办法：

- 配额：一个作业的所有 Pod 需要的配额能同时满足，才放开这个作业。
- `waitForPodsReady`：作业放开之后，如果在 `timeout` 之内没有等到所有 Pod 就绪，就把作业驱逐并重新排队。相关的参数有 `timeout`、`recoveryTimeout`、`blockAdmission`。
- 感知拓扑的调度：放开之前先检查每台机器上是否真的放得下，避免配额的总数够用、但是分散在几台机器上。

Kubernetes 的 Job 本身也增加了成组调度的字段，文档里的写法是 `spec.scheduling.schedulingPolicy.gang`，需要集群打开相应的功能开关，默认没有打开。

### Slurm

Slurm 是高性能计算集群上常用的作业管理系统。它给一个作业分配资源时，默认就是全部满足才开始运行。下面的脚本对照的是 Slurm 官方手册里的选项，没有运行过。

```bash
#!/bin/bash
#SBATCH --job-name=lab-train
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun python -m llm_training_lab.train
```

| 选项或命令 | 含义 |
| --- | --- |
| `--nodes` | 申请的机器数 |
| `--ntasks-per-node` | 每台机器上启动的进程数 |
| `--gpus-per-node` | 每台机器上的 GPU 数 |
| `--time` | 最长运行时间，超时后作业被结束 |
| `--output`、`--error` | 标准输出、标准错误写入的文件 |
| `srun` | 在申请到的资源上启动进程 |
| `squeue`、`scancel`、`sinfo`、`sacct` | 查看队列、取消作业、查看节点、查看已结束作业的历史 |

训练程序要从 Slurm 设置的环境变量里读取自己的序号和总数，这几个变量名的写法按记忆整理，使用前要对照手册。

### 三种做法的比较（按经验整理，未验证）

| 项目 | Kubernetes 加 Volcano | Kubernetes 加 Kueue | Slurm |
| --- | --- | --- | --- |
| 成组调度 | 由调度器保证 | 由配额、就绪超时等几层办法共同实现 | 由作业分配保证 |
| 队列与配额 | Volcano 的队列 | ClusterQueue 与 LocalQueue | 分区、账户 |
| 适用的环境 | 已经在用 Kubernetes 的集群 | 已经在用 Kubernetes 的集群 | 传统的高性能计算集群 |
| 学习成本 | 要先会 Kubernetes | 要先会 Kubernetes | 不需要容器方面的知识 |

学习计划里说选一种深入即可。本周的实验要求搭 Kubernetes，所以后面的实验以 Kubernetes 加 Volcano 为主。

## 监控

### 数据怎样流动

| 环节 | 做什么 |
| --- | --- |
| DCGM Exporter | 在每台 GPU 机器上运行，在 9400 端口的 `/metrics` 地址上提供 GPU 指标 |
| 训练程序 | 每一步把损失、梯度范数、步数、最近一步的时间写到一个可以被读取的地址上 |
| Prometheus | 每隔一段时间读取上面两处的指标，保存下来 |
| Grafana | 向 Prometheus 查询，画出面板，并且判断是否满足告警条件 |

DCGM Exporter 的启动参数：`-f` 指定采集哪些指标的文件，默认是 `/etc/dcgm-exporter/default-counters.csv`；`-a` 指定监听地址，默认是 `:9400`；`-c` 指定采集间隔，单位是毫秒，默认是 30000；`-k` 表示把 GPU 指标和 Kubernetes 的 Pod 对应起来；`-d` 指定采集哪些设备。这些是官方文档里的内容。

### GPU 指标

| 指标 | 含义 | 当前主分支里的名字 | 较早版本里的名字（按记忆） |
| --- | --- | --- | --- |
| 利用率 | 采样周期里 GPU 有多少比例的时间在执行任务 | `DCGM_FI_DEV_GPU_UTIL_RATIO` | `DCGM_FI_DEV_GPU_UTIL` |
| 显存占用 | 已经使用的显存 | `DCGM_FI_DEV_FB_USED_BYTES` | `DCGM_FI_DEV_FB_USED` |
| 功耗 | 板卡的功率 | `DCGM_FI_DEV_BOARD_POWER_WATTS` | `DCGM_FI_DEV_POWER_USAGE` |
| 温度 | GPU 的温度 | `DCGM_FI_DEV_GPU_TEMP_CELSIUS` | `DCGM_FI_DEV_GPU_TEMP` |
| 计算引擎活跃比例 | 图形和计算引擎处于活跃状态的时间比例 | `DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO` | `DCGM_FI_PROF_GR_ENGINE_ACTIVE` |
| Tensor Core 活跃比例 | Tensor Core 流水线处于活跃状态的周期比例 | `DCGM_FI_PROF_TENSOR_UTIL_RATIO` | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` |
| 显存带宽活跃比例 | 显存接口处于读写状态的周期比例 | `DCGM_FI_PROF_DRAM_UTIL_RATIO` | `DCGM_FI_PROF_DRAM_ACTIVE` |
| 硬件错误记录 | 最近一次硬件错误的编号；0 表示没有 | `DCGM_FI_DEV_XID_ERROR` | `DCGM_FI_DEV_XID_ERRORS` |

两点要注意：

- 利用率的定义是“时间上有多少比例在执行任务”，不是“算力用上了多少”。一个小矩阵乘法可以让利用率一直是 100%，但只用到很小一部分算力。
- 实验环境是一张 A100 的一个切片，也就是 MIG 模式。官方文档说明，MIG 模式下 DCGM Exporter 按 GPU 实例为单位提供指标，不能指定个别的 GPU。切片上能读到哪些指标，要在实验里确认。

### 训练指标的定义和计算

| 指标 | 定义 | 怎样计算 | 数据来源 |
| --- | --- | --- | --- |
| MFU | 模型需要的浮点运算量占硬件峰值的比例 | 每秒 token 数 × 每个 token 的运算量 ÷ (卡数 × 单卡峰值算力) | 每秒 token 数来自训练日志；每个 token 的运算量按模型结构计算 |
| 有效吞吐 | 把保存、故障、恢复、排队的时间都算进去之后，单位时间内保留下来的训练量 | 保留下来并且没有被重做的 token 数 ÷ 总的经过时间 | 训练日志里的步数，以及作业系统的故障和恢复记录 |
| 线性加速比 | 卡数增加 n 倍时，速度实际增加到 n 倍的多少 | (n 张卡的每秒 token 总数 ÷ 1 张卡的每秒 token 数) ÷ n | 同一个作业用不同卡数各运行一次 |
| 通信占比 | 一步的时间里，等待通信的部分所占的比例 | 没有被计算掩盖的通信时间 ÷ 步时间 | 时间线，或者通信操作前后的计时（[第 4 周](../04-第四周-端到端性能诊断/README.md)、[第 10 周](../10-第十周-DDP与分桶/README.md)） |
| 平均恢复时间 | 从故障发生到训练重新前进，所经过时间的平均值 | 每次故障的恢复时刻减去发生时刻，再取平均 | 作业系统的记录，以及训练日志里恢复后第一步的时间戳 |
| 梯度范数 | 所有参数的梯度拼在一起之后的长度 | 训练程序每一步计算并输出 | 训练日志（[第 25 周](../25-第二十五周-训练稳定性与Loss尖峰/README.md)） |

有效吞吐和平均恢复时间的计算要用到作业系统记录的时间。作业系统记下作业的提交、开始、失败、重新开始、结束这几个时刻，训练程序在日志里记下每一步的时刻和步数，两者按时间对上。

## 算一遍

### MFU、有效吞吐、线性加速比

MFU 的两种取值来自第 16 周：实验模型的由实测吞吐推算，7B 模型的是假设值。

| 指标 | 实验模型，1 张切片 | 7B 模型，64 张卡 |
| --- | --- | --- |
| 每秒 token 数 | 54,053（实测） | 190,166（推断） |
| MFU | 31.7%（由实测吞吐推算） | 40%（假设） |
| 保存方式 | 按机器分片，每 30 分钟一次 | 按机器分片，每 30 分钟一次 |
| 有效吞吐比例 | 没有模拟 | 98.5%（模拟） |
| 有效吞吐 | 没有模拟 | 每秒 187,314 个 token（由模拟的比例推算） |

7B 的每秒 token 数：每张卡每步 8192 个 token，每步 2.757 秒，64 张卡，8192 × 64 ÷ 2.757 = 190,166。

线性加速比取自第 16 周的强扩展表：

| 模型 | 卡数 | 加速比 | 线性加速比 |
| --- | --- | --- | --- |
| 实验模型 | 2 | 1.84 | 92.0% |
| 实验模型 | 8 | 5.86 | 73.2% |
| 实验模型 | 32 | 7.87 | 24.6% |
| 7B | 1024 | 809.44 | 79.0% |
| 7B | 2048 | 953.43 | 46.6% |
| 7B | 16384 | 1071.59 | 6.5% |

实验模型的加速比由实测的步时间推算，7B 的加速比是推断。

### 通信占比（推断）

7B 模型强扩展，每张卡每步的 token 数随卡数减少。

| 卡数 | 步时间 | 通信时间 | 没有被掩盖的通信 | 通信占比，按没有被掩盖的算 | 通信占比，按全部通信算 |
| --- | --- | --- | --- | --- | --- |
| 1024 | 1743.85 ms | 1198.14 ms | 365.38 ms | 21.0% | 30.3% |
| 2048 | 1480.49 ms | 1207.63 ms | 791.26 ms | 53.4% | 63.6% |
| 16384 | 1317.25 ms | 1283.14 ms | 1231.09 ms | 93.5% | 93.7% |

两种算法的含义不同。按全部通信算，用的是 通信时间 ÷ (计算时间 + 通信时间)，与第 16 周表里的“通信拖长步时间的比例”相同，回答的是“不让通信与计算重叠时，通信会占一步的多长时间”。按没有被掩盖的算，回答的是“通信实际让这一步慢了多少”。排查性能时用后者，因为只有这一部分是可以靠重叠来消除的。

### 平均恢复时间（推断）

恢复时间的五段见[第 26 周](../26-第二十六周-分布式Checkpoint与故障恢复/README.md)。

| 规模 | 一次故障的恢复时间 | 平均故障间隔 | 恢复时间占时间的比例 |
| --- | --- | --- | --- |
| 7B，64 张卡 | 3739 秒 | 135,000 秒 | 2.7% |
| 175B，16,384 张卡 | 379 秒 | 527 秒 | 41.8% |

平均故障间隔取自第 16 周。比例的算法是 恢复时间 ÷ (恢复时间 + 平均故障间隔)，是一个粗略的估计。平均恢复时间要同时报告平均值和最大值：绝大多数故障几分钟就恢复了，但只要有几次要等机器修好，平均值就会被拉高。

### 梯度范数

第 0 周的实测里，梯度范数从 0.86 降到 0.22；第 17 周的 200 步里，最后 20 步的中位数是 0.43，最大值是 12.52。在面板上，梯度范数要画在取对数的坐标上，并且同时画出最近 100 步的中位数，否则训练开始时的大数值会把之后的细节压平。

### 面板和告警（推断）

| 面板 | 回答的问题 |
| --- | --- |
| 每秒 token 数、步时间 | 训练的速度是否正常 |
| 梯度范数和它的滑动中位数 | 有没有出现尖峰 |
| GPU 利用率、显存占用、功耗、温度 | 显卡的负载和状态 |
| 距离上一次成功保存过去的时间 | 丢了会损失多少进度 |
| 作业处于运行、排队、恢复的时间各是多少 | 集群的实际使用情况 |

| 告警条件 | 说明的问题 |
| --- | --- |
| 超过 10 步的时间没有新的步数 | 训练卡住了，即使 GPU 利用率仍然很高 |
| 梯度范数超过滑动中位数的 5 倍 | 可能出现了尖峰 |
| 距离上一次成功保存的时间超过保存间隔的 3 倍 | 保存可能失败了 |
| GPU 的硬件错误记录不为 0 | 显卡有问题 |
| 作业重新启动的次数在一小时内超过 3 次 | 故障在反复出现 |

## 实验（待做）

学习计划里本周有两个实验：在 GPU 机器上搭一个单节点的 Kubernetes，提交一个训练作业；接上 GPU 监控，做一个面板。

| 实验 | 需要的环境 | 做法 | 预期 |
| --- | --- | --- | --- |
| 搭 Kubernetes 并提交作业 | 一台能以管理员身份运行容器的 Linux 机器。只验证调度时，用 CPU 就够了；要让作业使用 GPU，还需要在机器上安装 GPU 的容器运行支持和 Kubernetes 的 GPU 插件。实验用的 A100 是多人共用的机器，改动系统之前要先征得管理员同意，或者改用一台虚拟机 | 在单节点上安装 Kubernetes 和 Volcano；提交上面的作业定义，先用请求 CPU 的版本，再换成请求 GPU 的版本；同时提交两个各需要 4 张 GPU、而集群只有 6 张的作业 | 用 `kubectl get pods` 查看：资源不够时，作业停在等待状态；资源够时，两个 Pod 同时进入运行状态；两个各要 4 张 GPU 的作业不同时运行 |
| 监控面板 | 一台有 GPU 的机器运行 DCGM Exporter；Prometheus 和 Grafana 可以运行在自己的电脑上，通过端口转发读取 exporter 的数据 | 用容器启动 DCGM Exporter，用 `curl localhost:9400/metrics` 查看实际输出的指标名；配置 Prometheus 读取它；给实验模型加上输出梯度范数的代码；在 Grafana 里做出上面五个面板 | 训练运行时利用率升高，停止时降低；显存占用与第 17 周的峰值 3.17 GB 接近；梯度范数随着训练下降 |

第一个实验里，作业使用的镜像需要事先构建：把实验代码和 PyTorch 环境打包进去。实验环境里的 Python 3.8 和 PyTorch 2.4.1 可以原样用于构建镜像。

## 复盘

- Volcano、Kueue、DCGM Exporter 和 `sbatch` 的选项，对照的是各自官方文档和代码仓库当前的主分支。实验时安装到的版本可能与此不同，尤其是 Kueue 的 API 版本（示例里是 `v1beta2`）和 DCGM 的指标名。
- Kueue 的网页在核对时打不开，我改为读取它代码仓库里的文档源文件。DCGM Exporter 的指标参考页同样没有打开成功，指标名取自代码仓库里的默认指标文件。
- 通信占比一张表里，“按全部通信算”的一列是我按第 16 周的表补算的。两种定义容易混淆，报告时必须说明用的是哪一种。
- 平均恢复时间的比例是一个粗略的估计，与第 16 周模拟的结果不是同一种算法，不能直接比较。
- 面板和告警里的数值（10 步、3 倍、每小时 3 次）是按经验给的起点，没有依据。

## 没有做的内容

- 搭建 Kubernetes，安装 Volcano 或 Kueue，提交训练作业。
- 运行 DCGM Exporter、Prometheus 和 Grafana。
- 在多台机器上验证成组调度和自动恢复。
- 在 Slurm 集群上提交作业。
- 测量实验模型在切片上的 MFU、通信占比和平均恢复时间，本周的三个数只算了实验模型的 MFU 和线性加速比。
- 读 Volcano 和 Kueue 调度器的源代码。

更新时间：2026-12-23

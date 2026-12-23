# llm-training-lab

「大模型训练加速与基模 Infra」学习专题的实验代码、运行脚本和结果说明，与同专题的学习计划和笔记放在同一个目录（`03-GPU与AI/大模型训练加速/`）。语料和实验输出（`data/`、`out/`）不入库。

当前进度：第 17 周。第 6～8 周、第 14、15 周和第 17 周在 A100 的 MIG 切片上实测；第 9～13 周是分布式训练，只在本机用 CPU 和 gloo 验证了数值和通信量，多卡加速比要到第 18 周才能实测；第 16 周的扩展性、利用率和故障恢复是模型计算，不是实测。

## 结构

```text
src/llm_training_lab/
  model.py   Llama 风格模型：RMSNorm、RoPE、GQA 注意力、SwiGLU、权重绑定；`attn_impl` 选择注意力的实现，`recompute` 选择重计算的方式
  activation_memory.py   中间结果的估算器：按模型配置、batch 和序列长度估算显存峰值
  data.py    字节级分词、语料加载、训练集与验证集划分、取 batch
  train.py   训练循环：梯度累积、学习率调度、梯度裁剪、日志、验证、保存 checkpoint
  perf.py    每个 token 的计算量、A100 的峰值算力、MFU
  roofline.py   各算子的计算量、读写字节数、算术强度和 Roofline 耗时上限
  flash_attention.py   Triton 实现的 FlashAttention 前向，只有前向，没有反向传播
  fused_ops.py   Triton 实现的 RMSNorm 前向和 kernel 资源占用（寄存器、共享内存）（第 6 周）
  quantization.py   低精度格式的误差、缩放、分块缩放和延迟缩放（第 7 周）
  collectives.py   手写 ring 集合通信、发送的字节数、延迟-带宽时间模型（第 9 周）
  distributed.py   在 CPU 上每个 rank 启动一个进程
  ddp_bucket.py   梯度分桶与分桶调度模型（第 10 周）
  zero.py   ZeRO-1/2/3 与简化版 FSDP（第 11 周）
  tensor_parallel.py   张量并行与序列并行（第 12 周）
  pipeline.py   GPipe、1F1B 和零气泡流水线的调度模拟器（第 12、13 周）
  context_parallel.py   Ring Attention 与 Ulysses（第 13 周）
  moe.py   MoE 层、路由、负载均衡损失、专家并行的分发与收集（第 14 周）
  overlap.py   分块通信的离散事件模拟器、双缓冲（第 15 周）
  scaling.py   扩展性、MFU 与 HFU、checkpoint 代价、故障与恢复的模型（第 16 周）
scripts/
  download_data.py   下载 Tiny Shakespeare 语料到 data/train.txt
  measure_memory.py  一次训练步的显存占用明细
  benchmark.py       一次训练步的耗时、Tokens/s、MFU 和各阶段 GPU 时间
  run_week1.sh       第 1 周的全部基准配置
  roofline.py        第 2 周的测量：峰值、各算子的耗时和 kernel 数、token 数扫描
  plot_roofline.py   用测量结果画 Roofline 图
  run_week2.sh       第 2 周的全部测量
  attention_bench.py 第 3 周的测量：三种注意力实现的单独耗时、前向耗时和训练步耗时
  run_week3.sh       第 3 周的全部测量
  diagnose.py        第 4 周的诊断：步时间拆分、各类 kernel 的时间、同步、数据供给、GPU 忙碌比例
  run_week4.sh       第 4 周的全部测量，含 Nsight Systems 录制
  activation_bench.py 第 5 周的测量：不同 batch、序列长度和重计算方式下的峰值显存与步时间
  run_week5.sh       第 5 周的全部测量
  plot_checkpoint.py  用第 5 周的结果画显存与步时间的权衡图
  fusion_bench.py    第 6 周的测量：三种 AdamW、梯度裁剪、融合的 RMSNorm、torch.compile
  run_week6.sh       第 6 周的全部测量
  precision_bench.py 第 7 周的测量：三种精度训练 200 步、低精度格式的误差、延迟缩放
  run_week7.sh       第 7 周的全部测量
  plot_precision.py  用第 7 周的结果画各算子时间的堆叠图
  graph_bench.py     第 8 周的测量：CUDA Graph 回放训练步，对比 GPU 时间和 CPU 发射时间
  run_week8.sh       第 8 周的全部测量
  collectives_bench.py  第 9 周：8 个进程的 allreduce 实测与时间模型
  run_week9.sh       第 9 周的全部测量
  ddp_bench.py       第 10 周：DDP 梯度同步、分桶调度、梯度累积
  run_week10.sh      第 10 周的全部测量
  zero_bench.py      第 11 周：ZeRO-1/2/3 与 FSDP 的数值、通信量、显存账目
  run_week11.sh      第 11 周的全部测量
  parallel_bench.py  第 12 周：张量并行、序列并行、流水线调度
  run_week12.sh      第 12 周的全部测量
  context_bench.py   第 13 周：Ring Attention、Ulysses、零气泡流水线
  run_week13.sh      第 13 周的全部测量
  moe_bench.py      第 14 周：MoE 层的耗时、显存和 kernel 数，负载不均，容量因子，专家并行
  run_week14.sh     第 14 周的全部测量
  overlap_bench.py  第 15 周：CUDA stream 的并发、分块通信的模拟、双缓冲
  run_week15.sh     第 15 周的全部测量
  scaling_bench.py  第 16 周：强扩展与弱扩展、MFU 与 HFU、checkpoint、故障恢复
  run_week16.sh     第 16 周的全部计算
  project_bench.py  第 17 周：基线与各项优化单独、组合使用的耗时、显存和数值
  plot_project.py   用第 17 周的结果画各配置的一步耗时和损失曲线
  run_week17.sh     第 17 周的全部测量
tests/
  test_model.py      模型各组件与整体行为的测试，含重计算方式
  test_activation_memory.py   估算器的测试
  test_train.py      数据、梯度累积、学习率调度、梯度裁剪、优化器状态、训练收敛的测试
  test_perf.py       计算量和峰值算力的测试
  test_roofline.py   计算量、字节数和 Roofline 上限的测试
  test_flash_attention.py   Triton 注意力与参考结果的对比（需要 GPU 和 Triton）
  test_fused_ops.py   Triton RMSNorm 与 PyTorch 实现的对比（需要 GPU 和 Triton）
  test_quantization.py   低精度格式误差与缩放的测试
  test_collectives.py、test_ddp_bucket.py、test_zero.py、test_parallel.py、test_context_parallel.py   第 9～13 周的测试，在本机用 CPU 和 gloo 运行
  test_moe.py、test_overlap.py、test_scaling.py、test_project.py   第 14～17 周的测试，在本机用 CPU 运行
```

`data/` 和 `out/` 不入库：前者放语料，后者放训练日志和 checkpoint。

## 模型配置

默认配置约 1820 万参数：`dim=512`，6 层，8 个查询头，2 个键值头，SwiGLU 中间维度 1536，词表大小 256（每个字节一个 token），最长 256 个 token。

## 运行

在 A100 机器上（`/root/llm-training-lab`）：

```bash
.venv/bin/python scripts/download_data.py
PYTHONPATH=src .venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m llm_training_lab.train --out_dir out/week0
```

训练日志同时写到标准输出和 `out/<run>/train_log.jsonl`，每行一条 JSON 记录。加 `--max_iters 100 --warmup_iters 20` 可以快速试跑。`--grad_accum 4` 表示每次优化器更新累积 4 个 micro-batch 的梯度。

性能测量（只统计 CUDA Event 记录的 GPU 时间，预热 10 步后测量 100 步）：

```bash
PYTHONPATH=src .venv/bin/python scripts/measure_memory.py
PYTHONPATH=src .venv/bin/python scripts/benchmark.py --out out/week1/fp32.json
PYTHONPATH=src .venv/bin/python scripts/benchmark.py --tf32 --out out/week1/tf32.json
bash scripts/run_week1.sh
```

`benchmark.py` 的报告包括步时间的中位数、P90、标准差，Tokens/s，MFU，以及数据、前向、反向、优化器四个阶段各自的 GPU 时间。MFU 只在 A100 上计算，峰值算力按计算单元数量折算，MIG 切片同样适用。

第 2 周的 Roofline 测量。这个 MIG 切片上 `ncu` 不可用，所以计算量和字节数按公式估算，耗时用 CUDA Event 单独测量，kernel 数用 PyTorch Profiler 统计：

```bash
bash scripts/run_week2.sh
```

结果写到 `out/week2/roofline.json`，文字表格写到 `out/week2/roofline.md`。画图在本机运行：

```bash
uv run --no-project --with matplotlib python scripts/plot_roofline.py out/week2/roofline.json <输出路径.png>
```

第 3 周的注意力对比。手写注意力、PyTorch 的 SDPA 和 Triton 实现的 FlashAttention 前向，单独计时，再放进模型测前向和训练步：

```bash
bash scripts/run_week3.sh
```

结果写到 `out/week3/attention.json`，文字表格写到 `out/week3/attention.md`。`attn_impl` 取 `eager`、`sdpa` 或 `triton`，默认值 `eager` 保持原来的行为。

第 4 周的端到端诊断。拆分一步训练的时间，检查数据供给、同步、CPU 调度是不是瓶颈，并用 Nsight Systems 录制时间线：

```bash
bash scripts/run_week4.sh
```

结果写到 `out/week4/`：`diagnosis.md` 是文字表格，`diagnosis.json` 是原始数据，`trace.json` 是一步里每个 GPU 事件的起止时间，`nsys_busy.json` 是 Nsight Systems 测得的 GPU 忙碌比例。这个 MIG 切片上 Nsight Systems 需要关闭显存占用统计，并且录制不能超过约 20 步，脚本已经处理。

第 5 周的显存测量。模型配置项 `recompute` 取 `none`、`ffn`、`attention`、`alternate` 或 `full`，分别表示不重计算、只重算前馈网络、只重算注意力、每隔一层重算整层、每层都重算整层：

```bash
bash scripts/run_week5.sh
```

结果写到 `out/week5/activation.json`，文字表格写到 `out/week5/activation.md`。画图在本机运行：

```bash
uv run --no-project --with matplotlib python scripts/plot_checkpoint.py out/week5/activation.json <输出路径.png>
```

第 6～8 周在 A100 机器上运行，结果分别写到 `out/week6/fusion.json`、`out/week7/precision.json`、`out/week8/graph.json`，同目录各有一份文字表格。第 7 周的图画法与本机测试：

```bash
bash scripts/run_week6.sh
bash scripts/run_week7.sh
bash scripts/run_week8.sh
uv run --no-project --with matplotlib python scripts/plot_precision.py out/week7/precision.json <输出路径.png>
```

第 9～13 周在本机用 CPU 运行，不需要 GPU。每个脚本用 gloo 启动多个进程，结果写到 `out/week9/` 到 `out/week13/`。这些结果里只有数值、发送的字节数和进程数是实测的，所有关于 NVLink 和 InfiniBand 的时间都是按假设的链路参数算出来的：

```bash
bash scripts/run_week9.sh    # 输出在 out/week9/
bash scripts/run_week10.sh   # 输出在 out/week10/
bash scripts/run_week11.sh   # 输出在 out/week11/
bash scripts/run_week12.sh   # 输出在 out/week12/
bash scripts/run_week13.sh   # 输出在 out/week13/
```

第 14、15、17 周在 A100 机器上运行，结果分别写到 `out/week14/moe.json`、`out/week15/overlap.json`、`out/week17/project.json`，同目录各有一份文字表格：

```bash
bash scripts/run_week14.sh
bash scripts/run_week15.sh
bash scripts/run_week17.sh   # 约 4 分钟
uv run --no-project --with matplotlib python scripts/plot_project.py out/week17/project.json <输出路径.png>
```

第 16 周在本机用 CPU 运行，只有本机写 checkpoint 的耗时是实测的，其余都是模型计算。结果写到 `out/week16/scaling.json` 和 `out/week16/scaling.md`：

```bash
bash scripts/run_week16.sh
```

本机只运行测试：`uv run pytest -q`，其中 Triton 相关的测试在没有 Triton 的机器上会跳过。

## 从本机同步代码到 A100 机器

在本目录下执行，地址和端口换成实际的值：

```bash
rsync -az --exclude .git --exclude .venv --exclude data --exclude out --exclude .python-version \
  --exclude uv.lock --exclude __pycache__ --exclude .pytest_cache -e "ssh -p <端口>" ./ <A100 机器地址>:/root/llm-training-lab/
```

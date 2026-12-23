# 第 37 周：上游贡献：选项目与搭建开发环境

本周是后六周“向上游项目提交改动”的第一周：从五个项目里选一个，在自己的账号下复制一份，把开发环境搭起来，跑到第一次测试通过。本周只有文本：没有克隆任何仓库，没有安装任何环境，下面的时间估计都是推断；安装和测试的命令来自各项目仓库里的 README，核对不到的地方标了“按记忆”。

## 这一周真正新的东西

- 选项目的标准是“改一行代码到看到测试结果”的回路有多短，不是项目名气多大。回路半分钟的项目一小时能试 120 次，回路 10 分钟的项目只能试 6 次（推断）。
- 上游项目的测试分两类：不需要 GPU 的单元测试，和需要 GPU 的端到端测试。手头只有一张 A100 切片时，靠前一类也能参与。
- 从源码“可编辑安装”和装发布版不同：改了代码立即生效，不用重新安装。
- 读大仓库只读一条线：从启动脚本出发，沿着调用链读到要改的那个函数为止，其余的不读。
- 提交之前有两道手续：签名或许可协议，以及自动检查。vLLM 要求每个提交带 DCO 签名，torchtitan 要求签 CLA；两个项目都用 pre-commit 做自动检查。

## 概念

**fork（复刻）**：把别人的仓库复制到自己的 GitHub 账号下。你在自己的这份里改，改好后向上游提 PR。

**upstream（上游远程）**：本地仓库里指向原仓库的一个地址。用它拉取原仓库的最新改动，使自己的副本跟上进度。

**可编辑安装**：`pip install -e .`。安装时记录的是源码所在的目录，而不是把代码复制走，所以改源码立即生效。

**pre-commit**：提交之前自动运行的一组检查，包括代码风格、静态类型等。每个项目在 `.pre-commit-config.yaml` 里列出自己的检查项。

**CLA 与 DCO**：贡献者对许可的两种确认方式。CLA（Contributor License Agreement，贡献者许可协议）是在网上签一次协议。DCO（Developer Certificate of Origin，开发者原创声明）是在每个提交上附加一行 `Signed-off-by`，表明这个提交是你自己的或者你有权提交它。

**CI（持续集成）**：每次提交后，服务器自动运行检查和测试，结果显示在 PR 上。

## 五个项目的对比

“已核对”一列的内容来自 2026-12-23 各项目 README 或贡献指南里的原文；其余是按记忆写的。

| 项目 | 方向 | 主要语言 | 已核对的安装与测试信息 | 没有核对的 |
| --- | --- | --- | --- | --- |
| torchtitan | 大模型预训练 | Python | 需要 PyTorch nightly 和 Python 3.11 以上；`pip install -r requirements.txt -r requirements-dev.txt`；`NGPU=1 ./run_train.sh` 跑一个调试模型，共 10 步；提交前运行 `pre-commit run --all-files`；要签 CLA | 单元测试的命令 |
| Megatron-LM | 大模型预训练 | Python，含 CUDA 扩展 | 推荐 Python 3.12 以上和 PyTorch 2.6.0 以上；`git clone` 后 `uv pip install -e .`；编译时内存不够，可以设置 `MAX_JOBS` 限制并行任务数 | 测试命令 |
| vLLM | 推理服务 | Python，含 C++ 和 CUDA | 用 uv 安装：`uv pip install -e . --no-build-isolation`；`pre-commit install`；测试用 `pytest tests/`，单个文件用 `pytest -s -v tests/test_logger.py`；提交要带 DCO 签名 | 从源码编译要多久 |
| verl | 强化学习后训练 | Python | 训练后端支持 FSDP、FSDP2 和 Megatron-LM，采样后端支持 vLLM 等；pre-commit 里有 ruff、mypy 等检查；CI 里有不依赖 GPU 的单元测试，文件名以 `_on_cpu.py` 结尾 | 安装命令 |
| NCCL | 集合通信库 | C 和 CUDA | `make -j src.build CUDA_HOME=<路径>`，产物在 `build/`；用 `NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"` 只编译 A100 的架构 | 自带的测试程序 |

torchtitan 的源码目录与前面几周学的内容是对应的：`torchtitan/distributed/` 下有 FSDP 和流水线并行的说明文档，`torchtitan/models/llama3` 是 Llama 3 的模型定义。Megatron-LM 的 `megatron/core/` 下按并行方式分了 `tensor_parallel`、`pipeline_parallel`、`context_parallel`、`distributed` 等目录。

## 算一遍

### 回路时间决定试错的次数（推断）

一小时里能试的次数 = 60 分钟 ÷ 每次回路的时间。

| 改一行到看到测试结果 | 一小时里能试的次数 |
| --- | --- |
| 30 秒 | 120 |
| 1 分钟 | 60 |
| 2 分钟 | 30 |
| 10 分钟 | 6 |
| 30 分钟 | 2 |

同样是查一个问题，回路 30 秒的人比回路 10 分钟的人多试 20 倍。所以选项目时先量回路时间，再决定选哪个。在一个项目内部也是一样：能跑一个 10 秒的单元测试，就不要跑一次 10 分钟的训练。

### 后六周的时间账（计划）

按每周 10 小时算，六周共 60 小时。

| 周 | 内容 | 计划用时 |
| --- | --- | --- |
| 37 | 选项目，搭环境，跑通第一次测试 | 8 小时 |
| 38 | 挑 issue，做最小复现 | 10 小时 |
| 39 | 写基准，做一项改进 | 12 小时 |
| 40 | 提 PR，处理评审意见 | 6 小时 |
| 41 | 性能改进的 PR | 16 小时 |
| 42 | 复盘，整理作品集 | 4 小时 |
| 余量 | 等待评审期间不占用时间，但环境出问题会占用 | 4 小时 |

第 40 周和第 41 周有一部分时间是重叠的：等第一个 PR 的评审时，开始做第二个。

## 实验（待做）

硬件：本机和 A100 机器。注意 A100 机器上现有的环境是 Python 3.8 和 PyTorch 2.4.1，不满足 torchtitan 和 Megatron-LM 的版本要求，需要另建一个环境。

1. 在 GitHub 上 fork 选定的项目，然后克隆自己账号下的那一份，并添加上游地址。下面以 torchtitan 为例。

   ```bash
   git clone git@github.com:<你的账号>/torchtitan.git
   cd torchtitan
   git remote add upstream https://github.com/pytorch/torchtitan.git
   ```

2. 安装。README 里的两条命令如下，其中 `cu132` 要换成机器上的 CUDA 版本。

   ```bash
   pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu132
   pip install -r requirements.txt -r requirements-dev.txt
   ```

3. 跑调试模型：`NGPU=1 ./run_train.sh`。它用的是测试里自带的分词器，不需要下载权重。
4. 跑一个单元测试，记录从改一行代码到看到结果的时间。测试命令按记忆是 `pytest tests/`，使用前在仓库里确认。
5. 安装并运行一次 pre-commit，记下它检查了哪些项。
6. 读一条调用链：从 `run_train.sh` 开始，读到它调用的训练脚本，再读到训练的主循环，写下经过的文件名。

| 要记录的项 | 数值 |
| --- | --- |
| 选定的项目 | 待填 |
| 从克隆到跑通调试模型的时间 | 待填 |
| A100 切片能不能跑调试模型 | 待填 |
| 改一行到看到单元测试结果的时间 | 待填 |
| pre-commit 检查了几项 | 待填 |
| 调用链经过的文件数 | 待填 |

## 复盘

本周没有执行，没有做对或走弯路的记录。执行之后回答下面三个问题。

- 选项目的依据是回路时间，还是只是因为它更有名？实际量到的回路时间与估计差多少？
- 环境问题花了多少时间？这些问题里有哪些是版本不匹配造成的，以后怎么提前避开？
- 读了调用链之后，哪一部分与[第 11 周](../11-第十一周-ZeRO与FSDP/README.md)、[第 12 周](../12-第十二周-张量并行与流水线并行/README.md)里自己写过的代码是一回事？

## 没有做的内容

- 没有克隆仓库，没有安装环境，也没有运行任何项目的测试。上面的命令都没有执行过。
- 没有量过任何一个项目的回路时间。
- 没有在五个项目里做出最后的选择。上表只列出了核对到的事实。

更新时间：2026-12-23

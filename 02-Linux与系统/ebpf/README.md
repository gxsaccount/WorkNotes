# eBPF 系统学习

目标：不只会运行工具，还能解释 eBPF 的运行机制，独立编写、验证和调试一个可观测性程序，并了解网络方向的使用边界。

默认节奏：**8 周，每周 5–7 小时**。暂按具备基本编程经验、尚未系统学习 Linux 内核来设计；如果 C、Linux 或 TCP/IP 基础不熟，可以先增加 1–2 周预备学习。

## 目录导航

| 文件 / 目录 | 用途 |
|---|---|
| [学习计划.md](学习计划.md) | 分周目标、实验、验收标准 |
| [环境准备.md](环境准备.md) | macOS 到 Linux 实验环境、工具和能力检查 |
| [虚拟机环境.md](虚拟机环境.md) | 本机 UTM 配置、SSH 连接和实际安装验证记录 |
| [01-第一周/README.md](01-第一周/README.md) | 第一周完整笔记：讲解、命令、实际输出、验证和复盘 |
| [02-第二周/README.md](02-第二周/README.md) | 第二周进行中：加载流程、Verifier、JIT 与 Map |
| [学习记录.md](学习记录.md) | 进度清单、问题和实验记录模板 |

## 按周组织

每周一个目录，以 `README.md` 作为该周唯一学习笔记，不再拆成第一课、总结和实验记录。

```text
ebpf/
  学习计划.md
  学习记录.md
  环境准备.md
  虚拟机环境.md
  01-第一周/
    README.md
  02-第二周/
    README.md
  ...
```

每周笔记按“概念 → 完整命令 → 实际输出 → 解释 → 复盘”组织。正式写工具时，再在对应周目录添加 `src/`、`tests/`、`logs/`，不另建一份重复的实验笔记。

- 正式实现必须覆盖正常、异常、边界验证，没有通过测试不标记完成；错误必须记录或显式返回。
- 日志保存前脱敏，不提交敏感路径、命令行或大体积采集文件。
- 超过 2 分钟的实验先估计耗时、设置超时、后台记录日志；监测有次数或时间上限，连续 3 次没有进展就调查。

## 学习路线

```text
Linux / C / TCP 基础
    → bpftrace：先观察真实事件
    → 程序类型、挂载点、Verifier、JIT、Map
    → libbpf：BPF C 程序 + 用户态加载器
    → BTF / CO-RE、ring buffer、调试与验证
    → 性能分析
    → XDP / TC 网络实验
    → 综合项目与复盘
```

先以**可观测性**为主线，再学习网络；不要一开始就钻进内核源码、Cilium 或复杂的生产部署。

## 怎么开始

1. 阅读「环境准备」，准备一台可管理的 Linux 虚拟机或实验服务器。
2. 按对应周的 README 学习，直接在该笔记保留命令、输出和结论。
3. 按「学习计划」推进，每周用「学习记录」验收。

macOS 可以编辑代码和记录笔记，但这里的 Linux eBPF 实验不能直接在 macOS 内核上运行。已在本机 UTM 的 Ubuntu 虚拟机完成第一周实验；第二周开始学习加载机制与 Map，新实验尚未验收。

## 推荐资料

优先顺序：官方工具文档 → 小型示例 → 内核机制文档 → 书籍与项目源码。每周围绕实验读，不要求先通读所有资料。

- [bpftrace 文档](https://bpftrace.org/docs/)：入门脚本、探针、聚合函数。
- [libbpf-bootstrap](https://github.com/libbpf/libbpf-bootstrap)：用户态加载器、BPF 程序与构建的参考。
- [libbpf 文档](https://libbpf.readthedocs.io/)：libbpf API、BTF 和 CO-RE。
- [Linux 内核 BPF 文档](https://docs.kernel.org/bpf/)：Verifier、程序类型及实现机制。
- [BCC 工具集](https://github.com/iovisor/bcc)：参考成熟的性能分析工具，入门阶段先用而非重写。
- [XDP Tutorial](https://github.com/xdp-project/xdp-tutorial)：隔离网络实验。
- 《Learning eBPF》（Liz Rice）：建立全景；《BPF Performance Tools》（Brendan Gregg）：深入性能分析。书中命令需结合当前工具和内核版本核对。

更新时间：2026-12-02（新增第二周入口）

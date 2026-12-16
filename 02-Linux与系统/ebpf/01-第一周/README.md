# 第一周：用 bpftrace 观察事件与统计结果

状态：已完成。本文合并原第一课、第一周总结和实验记录，作为第一周的唯一学习笔记，按学习顺序保存概念、完整命令、实际输出和复盘。

## 1. 环境与本周目标

目标：不修改应用，观察文件打开请求；区分请求与结果；用 Map 汇总成功和失败次数。

| 项目 | 已确认环境 |
|---|---|
| 宿主机 / 虚拟化 | Apple Silicon Mac / UTM |
| Linux | Ubuntu 24.04.5 LTS，`6.8.0-139-generic` |
| 架构 / 页大小 | `aarch64` / 4096 字节 |
| bpftrace | `v0.20.2` |

所有实验在 Ubuntu 虚拟机执行，不在 macOS 内核上运行。安装、SSH 与 DNS 排查单独维护在 [虚拟机环境](../虚拟机环境.md)；学习安排见 [学习计划](../学习计划.md)。

原共享容器未暴露 tracefs，因此“工具已安装”不代表“内核跟踪环境就绪”。当前虚拟机的 BTF、tracefs 和 BPF 加载能力已检查。

## 2. 核心模型：事件驱动

**eBPF 是底层能力；bpftrace 是使用它的工具。**

```text
用户态 bpftrace：解析、编译、加载、挂载脚本，启动受控目标
    → 目标发起系统调用，内核触发 tracepoint
    → 内核侧 BPF 程序：过滤、读取参数、更新 Map 或提交输出数据
    → 用户态 bpftrace：接收事件数据，或读取 Map 并展示汇总
```

这不是循环扫描进程，也不是定时采样。其他进程的事件可能触发程序后再被谓词过滤；过滤不等于把内核跟踪点改成只有目标进程能触发。

## 3. 查找事件与参数

```bash
sudo bpftrace -l 'tracepoint:syscalls:sys_enter_openat'
sudo bpftrace -l 'tracepoint:syscalls:*openat*'
sudo bpftrace -lv 'tracepoint:syscalls:sys_enter_openat'
sudo bpftrace -lv 'tracepoint:syscalls:sys_exit_openat'
sudo bpftool feature probe kernel
```

实际列出 `tracepoint:syscalls:sys_enter_openat`。能力探测退出码为 0，确认 BPF syscall、tracepoint 程序类型、BTF 与 ringbuf 可用。

用户实际查询结果：

```text
tracepoint:syscalls:sys_enter_openat
tracepoint:syscalls:sys_enter_openat2
tracepoint:syscalls:sys_exit_openat
tracepoint:syscalls:sys_exit_openat2

tracepoint:syscalls:sys_enter_openat
    int __syscall_nr
    int dfd
    const char * filename
    int flags
    umode_t mode

tracepoint:syscalls:sys_exit_openat
    int __syscall_nr
    long ret
```

事件名称为“探针类型 : 分类 : 名称”，如 `tracepoint:syscalls:sys_enter_openat`。

| 事件 | 本机提供的字段 | 能回答什么 |
|---|---|---|
| `sys_enter_openat` | `__syscall_nr`、`dfd`、`filename`、`flags`、`mode` | 想打开什么，使用哪些选项 |
| `sys_exit_openat` | `__syscall_nr`、`ret` | 操作成功还是失败 |

- `args` 的字段由当前事件决定；退出事件不能直接读取 `args.filename`。
- `filename` 是用户态路径指针，`str(args.filename)` 通过受约束的能力读取字符串；可能截断或读取失败。
- 相对路径要结合 `dfd` 解释；`AT_FDCWD=-100` 表示相对于当前工作目录。绝对路径通常不需要它来确定起始目录。
- `flags` 是打开选项；`mode` 在创建文件等需要权限模式的场景才有意义，不是目标文件现有权限的通用读数。
- `openat2` 是另一个 syscall，不是 openat 的第二阶段；本周脚本不自动覆盖它。

## 4. 第一个实验：观察请求路径

下面命令在 Linux 虚拟机上运行。`-c` 启动受控目标，`cpid` 是该子进程 PID；目标退出后 bpftrace 自动结束。外层 `timeout 20` 在超时后默认发送 SIGTERM，不是无条件强制终止的硬上限。

```bash
sudo timeout 20 bpftrace -q \
  -c '/usr/bin/cat /etc/hostname' \
  -e 'tracepoint:syscalls:sys_enter_openat
      /pid == cpid/
      {
          printf("tgid=%d tid=%d path=%s\n",
                 pid, tid, str(args.filename));
      }'
```

实际加载与跟踪退出码为 0，输出节选：

```text
tgid=2338 tid=2338 path=/etc/ld.so.cache
tgid=2338 tid=2338 path=/lib/aarch64-linux-gnu/libc.so.6
...
tgid=2338 tid=2338 path=/etc/hostname
```

PID 随每次运行变化。动态链接与 locale 初始化会产生其他打开请求；本次原始输出还包含一条空路径，原因未进一步验证，不假定每次字符串读取都成功。

本实验精确过滤受控子进程，而不是按 `comm == "cat"` 匹配所有同名进程；它也不会自动跟踪目标另外创建的其他进程。

用户也成功复现了这一实验，TGID/TID 为 2440；观察到动态库、locale 初始化路径和 `/etc/hostname`，并贴出一条空路径。主机名不属于 BPF 事件记录。

<details>
<summary>可选入门方式：两个终端，观察系统范围的请求</summary>

终端 A 先检查挂载点，再开始观察：

```bash
sudo bpftrace -l 'tracepoint:syscalls:sys_enter_openat'
sudo bpftrace -e 'tracepoint:syscalls:sys_enter_openat
{
    printf("tgid=%d tid=%d comm=%s path=%s\n",
           pid, tid, comm, str(args.filename));
}'
```

终端 B 触发一次受控读取：

```bash
cat /etc/hostname
```

观察到 `cat` 对 `/etc/hostname` 的打开请求后，在终端 A 按 Ctrl-C 停止。具体 PID/TID 与输出行数随环境不同；动态链接器等也可能打开其他文件。

这个版本没有 PID 过滤，会观察实验机其他进程的请求；只需短时观察并按 Ctrl-C 停止。它是原第一课提供的操作方式，用户实际复现的是上面的受控子进程版本。

</details>

## 5. 读懂命令与 PID 过滤

| 参数 / 语法 | 含义与注意事项 |
|---|---|
| `sudo` | 使用管理员权限；`-c` 的目标通常也继承这些权限 |
| `timeout 20` | 超时后默认发送 SIGTERM，不是无条件强制终止的硬上限 |
| `-q` | 减少工具提示，不取消脚本输出，也不是隐藏全部错误 |
| `-c '命令'` | 启动受控目标；先准备跟踪，再让目标执行，目标退出后结束采集 |
| `-e '脚本'` | 从命令行提供脚本；它是 bpftrace 语言，不是普通 C 程序 |
| `-l` / `-lv` | 查找探针 / 查看字段与类型，不开始持续采集 |
| 行末 `\` | Shell 续行，后面不能再接空格 |
| 外层单引号 | 保护脚本与通配符，避免 Shell 提前解释 |

### PID、TID 与目标范围

| 内置值 | 含义 |
|---|---|
| `pid` | 当前事件所属进程的 TGID，通常就是日常说的进程 PID |
| `tid` | 当前触发事件的线程 TID |
| `cpid` | `-c` 启动的目标子进程 PID，不是所有子孙进程的集合 |
| `comm` | 当前线程名，不是唯一身份 |

假设 `cpid=2440`：

| 来源 | `pid` | `tid` | `/pid == cpid/` |
|---|---:|---:|---|
| 主线程 | 2440 | 2440 | 匹配 |
| 新线程 | 2440 | 2441 | 匹配 |
| 新进程 | 2500 | 2500 | 不匹配 |

同一进程的线程共享 TGID；主线程的 TID 等于 TGID。删除谓词后，会在当前采集窗口观察系统范围内的 openat 事件，仍随 `-c` 目标退出而结束。

## 6. 第二个实验：观察返回结果

```bash
sudo timeout 20 bpftrace -q \
  -c '/usr/bin/cat /etc/hostname' \
  -e '
tracepoint:syscalls:sys_exit_openat
/pid == cpid/
{
    printf("tgid=%d tid=%d ret=%d\n",
           pid, tid, args.ret);
}'
```

助手实际输出节选：

```text
tgid=2486 tid=2486 ret=4
tgid=2486 tid=2486 ret=4
tgid=2486 tid=2486 ret=-2
```

此命令只读取结果，不关联路径，不能把某条返回值直接归因于目标文件。

### 返回值的含义

| 调用 | 成功 | 失败 |
|---|---|---|
| `openat` | `ret >= 0`，返回文件描述符，0 也有效 | `ret < 0`，负的错误码 |
| `read` | 正数表示实际读取字节数；普通文件读取中 0 通常表示 EOF | `ret < 0`，负的错误码 |

`openat` 返回 `-2` 是 `-ENOENT`，表示路径解析中找不到文件或目录；`-13` 是 `-EACCES`，表示访问被拒绝。这里观察内核原始结果，C 库接口通常转换为返回 `-1` 并设置 `errno`。

`read` 的进入参数 `count` 是请求量，退出的 `ret` 是完成量；请求 4096 字节不代表一定读到 4096 字节。

<details>
<summary>反例补充：不存在的路径也会触发进入事件</summary>

实际测试前确认下述路径不存在，然后运行：

```bash
sudo timeout 20 bpftrace -q \
  -c '/usr/bin/cat /tmp/ebpf-openat-negative-20261201' \
  -e 'tracepoint:syscalls:sys_enter_openat
      /pid == cpid/
      {
          printf("path=%s\n", str(args.filename));
      }'
```

实际观察到：

```text
/usr/bin/cat: /tmp/ebpf-openat-negative-20261201: No such file or directory
path=/tmp/ebpf-openat-negative-20261201
```

结论：进入事件证明提出了请求，不证明成功。此次 bpftrace 自身退出码为 0，即使受控 `cat` 报错；不能把采集器退出码当成目标操作成功的证据。此命令没有采集 syscall 返回值，读取返回值的方法见本文件后续章节。

</details>

## 7. 第三个实验：Map 聚合计数

| 语法 | 含义 |
|---|---|
| `@success` | 名为 success 的 Map 变量；`@` 是 bpftrace 语法 |
| `@success[comm] = count()` | 按线程名累计事件次数 |
| `@success[pid, comm] = count()` | 按进程身份和名称分组，避免同名进程合并 |
| `@last_tid[pid] = tid` | 赋普通值，不是累加；Map 不一定是计数器 |

`count()` 是聚合操作；正常结束时 bpftrace 默认打印 Map。逐条 `printf` 则传递事件数据，由用户态展示，不是内核直接向终端调用普通 C 的 printf。

统计的是调用次数，不是不同文件数。PID 在长期运行中可能复用，不能当成跨时间永久身份。

### 正常目标：按名称计数

用户也已完成字段查询和以下聚合实验：

```bash
sudo timeout 20 bpftrace -q \
  -c '/usr/bin/cat /etc/hostname' \
  -e 'tracepoint:syscalls:sys_exit_openat
      /pid == cpid/
      {
          if (args.ret >= 0) {
              @success[comm] = count();
          } else {
              @failure[comm] = count();
          }
      }'
```

用户实际输出：

```text
gaoxiang

@failure[cat]: 14
@success[cat]: 17
```

第一行是目标 `cat` 读取的主机名，不是 BPF 计数。两张 Map 共记录 31 个匹配的退出事件；计数包含目标启动期间的所有 openat 调用，不是不同文件数量，也不能单独归因于 `/etc/hostname`。

`comm` 是线程名，此目标观察中为 `cat`；PID 谓词决定目标范围，Map 键决定分组。同名但不同 PID 的进程在取消 PID 过滤后可能被合并，不能把名称当成唯一身份。

### 失败目标：按 PID 和名称计数

用户把目标替换为不存在的 `/tmp/ebpf-openat-negative-20261201`，并将两张 Map 的键改为 `[pid, comm]`。

完整命令（运行前确认目标路径不存在）：

```bash
sudo timeout 20 bpftrace -q \
  -c '/usr/bin/cat /tmp/ebpf-openat-negative-20261201' \
  -e '
tracepoint:syscalls:sys_exit_openat
/pid == cpid/
{
    if (args.ret >= 0) {
        @success[pid, comm] = count();
    } else {
        @failure[pid, comm] = count();
    }
}'
```

用户实际输出：

```text
/usr/bin/cat: /tmp/ebpf-openat-negative-20261201: No such file or directory

@failure[2619, cat]: 15
@success[2619, cat]: 16
```

与正常目标的成功 17 次、失败 14 次相比，此次成功少 1、失败多 1，总计仍为 31。这与目标打开由成功变为失败相符，但聚合输出没有路径关联，不能据此逐条证明两次运行的调用完全相同。

失败目标仍有成功请求，说明程序初始化与目标操作的结果不能混为一谈。复合键同时保留进程身份与可读名称；本例仍有 PID 过滤，不宣称已实际验证多个同名进程并行统计。

## 8. 本周易错点

| 不要混淆 | 正确理解 |
|---|---|
| 请求发生 / 操作成功 | 进入看请求，退出看结果 |
| 文件打开 / 磁盘读取 | 本周没有观察 read 或底层 I/O，缓存也会影响磁盘访问 |
| 目标失败 / 所有调用失败 | 启动时仍可成功打开动态库和 locale 文件 |
| 调用次数 / 不同文件数 | 同一路径重复打开也重复计数 |
| 同一描述符 / 同一文件 | 关闭后编号可复用，两次 ret=4 不一定对应同一文件 |
| 同名 / 同一进程 | 名称可能相同，需要 PID 等字段区分 |
| 主机名 / 计数输出 | `gaoxiang` 是目标 cat 的输出；`@...` 是 Map 汇总 |
| 采集器成功 / 目标成功 | bpftrace 可正常退出，即使目标 cat 报错 |

输出中的空路径原因未定位，不能直接断言它代表丢事件或应用故障。

## 9. 验证记录与局限

- 所有采集都在 20 秒超时以内正常结束，未触发超时。
- 两次跟踪结束后 `pgrep -a bpftrace` 均未发现进程（退出码 1 在此检查中表示无匹配）。
- 测试前后 `sudo bpftool prog show` 输出 `diff` 为 0，未发现遗留的新增 BPF 程序。
- Clang 成功编译临时 BPF C 程序，`llvm-readelf -h` 显示 `ELF64`、`EM_BPF`；这只验证 BPF 编译目标和头文件依赖，不代表已验证一个完整 libbpf 加载器。
- 未创建持久 pin，也未删除或修改其他 BPF 程序。

退出事件与聚合脚本也由助手验证，日志保留在来宾 `~/ebpf-setup/openat-exit-positive.log`、`openat-exit-negative.log`、`openat-count.log`；采集器均正常结束，无遗留 bpftrace 进程。用户实际复现的正常与失败计数见第 7 节。

### 尚未验证

- 高负载开销、采集完整性、丢事件率。
- 多线程进入/退出配对、路径与返回值关联、syscall 延迟。
- 跨内核 CO-RE 可移植性、XDP/TC。
- 多个同名进程的并行分组、完整 BCC/libbpf 工具开发和运行。

## 10. 工具分工与下一周

| 工具 | 用途 |
|---|---|
| bpftrace | 用短脚本快速观察，负责编译、加载与输出 |
| BCC | 成熟分析工具和开发框架，常见组合是用户态 Python + BPF C |
| libbpf | 加载与管理 BPF 对象、Map、挂载等，常用于独立工具 |
| bpftool | 检查内核能力及 BPF 对象 |

本周实际使用 bpftrace/bpftool；BCC 和完整 libbpf 加载器尚未运行。第二周学习加载生命周期、Verifier、JIT、Map 类型与并发；路径配对和延迟留到第三周。

## 11. 复盘与复习题

用户已正确回答：条件与计数更新在内核侧执行；其他打开失败不妨碍最终读取主机名；PID 加入 Map 键可以区分同名进程。

1. TGID 为 2440 的新线程 TID 是 2441，新进程 TGID 是 2500。哪些事件能通过 `/pid == cpid/`，其中 `cpid=2440`？
   > 提示：比较的是进程身份，不是线程身份或父子关系。
2. 不存在目标的实验中为什么还有 16 次成功？它能证明目标文件有时打开成功吗？
   > 提示：统计包含启动请求，但没有路径关联。
3. 要统计“每个不同路径的成功打开次数”，现有退出事件和 `[pid, comm]` 键够不够？
   > 提示：进入与退出分别提供什么信息，哪些信息需要关联？

入门自查：能解释为什么无需修改 cat、为什么出现多个路径，以及如何确认采集已经停止。

更新时间：2026-12-01（合并为按周目录：概念、命令、实际输出和复盘同页维护）

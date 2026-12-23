"""Week 16: how training scales with the GPU count, what MFU and HFU say, and what checkpoints and failures cost.

Nothing here runs on a cluster. Step times measured in this lab are combined with the communication model of week 9, the lab model's checkpoint is written and read on this machine, and the rest is arithmetic and simulation."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch

from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.scaling import (
    all_reduce_time,
    checkpoint_overhead,
    checkpoint_time,
    data_parallel_step,
    effective_tokens_per_s,
    pipeline_data_parallel_step,
    step_time,
    training_with_failures,
    utilisation,
    young_interval,
)

# Step times of the lab model on the A100 slice, in seconds, for a batch of that many tokens.
# 256, 1024 and 8192 tokens were measured in week 8 (fused AdamW); 2048 and 4096 in week 5 (default AdamW).
MEASURED = [(256, 18.83e-3), (1024, 25.28e-3), (2048, 43.13e-3), (4096, 80.54e-3), (8192, 148.12e-3)]
FORWARD_MS, BACKWARD_MS, STEP_MS = 52.97, 91.56, 151.56  # week 6, eager, 32 x 256
BACKWARD_SHARE = BACKWARD_MS / STEP_MS
FLOPS_PER_STEP, PEAK_FLOPS = 972810092544, 20.222e12  # week 4: matrix multiplications and attention scores; TF32 peak of the slice
GPU_BUSY_SHARE = 0.9784  # week 4, Nsight Systems
LAB_BATCH = 8192
RECOMPUTE_FACTOR = 1 + FORWARD_MS / (FORWARD_MS + BACKWARD_MS)  # one more forward pass in every step

# A model with 7 billion parameters on full A100s: arithmetic on public peak numbers, not a measurement.
SEVEN_BILLION, A100_BF16_PEAK, ASSUMED_MFU = 7e9, 312e12, 0.4
SEVEN_B_GRADIENT_BYTES = 14e9  # 16-bit gradients
GLOBAL_BATCH_7B = 512 * LAB_BATCH

# Assumptions of the checkpoint and failure models.
DISK_BYTES_PER_S, PCIE_BYTES_PER_S, STARTUP_S = 1e9, 25e9, 60.0
PER_GPU_MTBF_DAYS = 100.0
BYTES_PER_PARAMETER = 16  # fp32 master copy, 16-bit parameters and gradients, two Adam moments
SCENARIOS = (
    {"name": "7B，64 张卡", "parameters": 7e9, "gpus": 64, "tokens_per_gpu": LAB_BATCH, "intervals_s": (900, 1800, 3600, 7200, 14400, 28800), "days": 365},
    {"name": "175B，16,384 张卡", "parameters": 175e9, "gpus": 16384, "tokens_per_gpu": 512, "intervals_s": (15, 30, 60, 120, 300, 600, 1200, 3600), "days": 30},
)
SAVE_MODES = ("同步，一个进程写全部", "按机器分片", "异步，先暂存到主机内存")
MB, GB, TB = 2**20, 1e9, 1e12


def seven_b_compute(tokens):
    """Step time of one A100 for `tokens` tokens of the 7B model at the assumed MFU."""
    return 6 * SEVEN_BILLION * tokens / (A100_BF16_PEAK * ASSUMED_MFU)


def lab_compute(tokens):
    return step_time(tokens, MEASURED)


def lab_gradient_bytes():
    torch.manual_seed(0)
    return sum(p.numel() * 4 for p in Llama(ModelConfig()).parameters())


def lab_scaling(gradient_bytes):
    rows = []
    for mode, counts in (("strong", (1, 2, 4, 8, 16, 32)), ("weak", (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024))):
        for gpus in counts:
            per_gpu = LAB_BATCH // gpus if mode == "strong" else LAB_BATCH
            rows.append(
                {
                    "mode": mode,
                    "gpus": gpus,
                    "tokens_per_gpu": per_gpu,
                    "overlapped": data_parallel_step(gpus, per_gpu, gradient_bytes, lab_compute, BACKWARD_SHARE),
                    "serial": data_parallel_step(gpus, per_gpu, gradient_bytes, lab_compute),
                }
            )
    return rows


def seven_b_scaling():
    rows = []
    for mode, counts in (("strong", (1, 512, 1024, 2048, 4096, 8192, 16384)), ("weak", (1, 8, 64, 512, 1024, 4096, 16384))):
        for gpus in counts:
            per_gpu = GLOBAL_BATCH_7B // gpus if mode == "strong" else LAB_BATCH
            rows.append(
                {
                    "mode": mode,
                    "gpus": gpus,
                    "tokens_per_gpu": per_gpu,
                    "overlapped": data_parallel_step(gpus, per_gpu, SEVEN_B_GRADIENT_BYTES, seven_b_compute, BACKWARD_SHARE),
                    "serial": data_parallel_step(gpus, per_gpu, SEVEN_B_GRADIENT_BYTES, seven_b_compute),
                }
            )
    return rows


def knobs():
    """Communication in one step of the 7B model on 1024 GPUs, and what each way of organising the step does to it."""
    gpus, tokens = 1024, LAB_BATCH
    allreduce = all_reduce_time(SEVEN_B_GRADIENT_BYTES, gpus)
    unit = allreduce / 2  # a reduce-scatter or an all-gather of the gradients
    rows = []

    def add(name, compute, communication, hidden, tokens_per_gpu):
        step = compute + communication - hidden
        rows.append(
            {
                "name": name,
                "compute_s": compute,
                "communication_s": communication,
                "hidden_s": hidden,
                "exposed_s": communication - hidden,
                "step_s": step,
                "tokens_per_s_per_gpu": tokens_per_gpu / step,
            }
        )

    def hide(compute, communication, overlapped):
        return min(communication, BACKWARD_SHARE * compute) if overlapped else 0.0

    compute = seven_b_compute(tokens)
    add("DDP，通信等反向传播结束", compute, allreduce, 0.0, tokens)
    add("DDP，通信与反向传播重叠", compute, allreduce, hide(compute, allreduce, True), tokens)
    for overlapped in (False, True):
        micro = 4
        compute_accum = micro * seven_b_compute(tokens / micro)
        hidden = hide(compute_accum, allreduce, overlapped)
        # Per micro-batch, so that the rows compare equal amounts of work.
        add("DDP，累积 4 个 micro-batch 同步一次，" + ("通信与反向传播重叠" if overlapped else "通信等反向传播结束"), compute_accum / micro, allreduce / micro, hidden / micro, tokens / micro)
    compute = seven_b_compute(tokens)
    for name, units in (("ZeRO-2，通信与反向传播重叠", 2), ("ZeRO-3 / FSDP，通信与计算重叠", 3)):
        communication = units * unit
        add(name, compute, communication, hide(compute, communication, True), tokens)
    pipeline = pipeline_data_parallel_step(8, 128, tokens, 32, SEVEN_B_GRADIENT_BYTES, seven_b_compute, BACKWARD_SHARE)
    # A GPU of the pipeline holds an eighth of the model: it processes 1024 tokens' worth of the whole model per step.
    add("流水线 8 段 × 128 份数据并行，32 个 micro-batch", pipeline["compute_s"], pipeline["communication_s"], pipeline["hidden_s"], 128 * tokens // gpus)
    return {"gpus": gpus, "tokens_per_gpu": tokens, "allreduce_s": allreduce, "rows": rows}


def utilisation_rows():
    flops_per_token = FLOPS_PER_STEP / LAB_BATCH
    rows = []
    for name, tokens_per_s, executed in (
        ("不重计算，32 × 256", 54053, 1.0),
        ("不重计算，16 × 512", 45143, 1.0),
        ("每层都重算，16 × 512", 33967, RECOMPUTE_FACTOR),
        ("torch.compile + fused AdamW，32 × 256", 85990, 1.0),
    ):
        rows.append({"name": name, "tokens_per_s": tokens_per_s, "executed_factor": executed, **utilisation(tokens_per_s, flops_per_token, PEAK_FLOPS, executed)})
    return {"flops_per_token": flops_per_token, "peak_flops": PEAK_FLOPS, "gpu_busy_share": GPU_BUSY_SHARE, "rows": rows}


def measure_checkpoint():
    """Writes and reads the lab model's checkpoint on this machine: parameters, Adam state and the step count."""
    torch.manual_seed(0)
    model = Llama(ModelConfig())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens, targets = torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))
    model(tokens, targets)[1].backward()
    optimizer.step()
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 1}
    saves, loads = [], []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ckpt.pt"
        for _ in range(5):
            start = time.perf_counter()
            torch.save(state, path)
            saves.append(time.perf_counter() - start)
            start = time.perf_counter()
            loaded = torch.load(path, weights_only=False)
            loads.append(time.perf_counter() - start)
        size = path.stat().st_size
    if loaded["step"] != 1 or any(not torch.equal(loaded["model"][key], value) for key, value in state["model"].items()):
        raise RuntimeError("the checkpoint read back differs from what was written")
    save_s, load_s = statistics.median(saves), statistics.median(loads)
    return {"bytes": size, "save_s": save_s, "load_s": load_s, "write_bytes_per_s": size / save_s, "read_bytes_per_s": size / load_s, "repeats": len(saves)}


def checkpoint_rows():
    rows = []
    for scenario in SCENARIOS:
        nodes = scenario["gpus"] // 8
        total = BYTES_PER_PARAMETER * scenario["parameters"]
        whole = checkpoint_time(total, 1, DISK_BYTES_PER_S)
        sharded = checkpoint_time(total, nodes, DISK_BYTES_PER_S)
        staged = checkpoint_time(total, scenario["gpus"], PCIE_BYTES_PER_S)
        interval = 15 * 60
        rows.append(
            {
                "name": scenario["name"],
                "gpus": scenario["gpus"],
                "nodes": nodes,
                "bytes": total,
                "stall_s": dict(zip(SAVE_MODES, (whole, sharded, staged))),
                "overhead_15min": {mode: checkpoint_overhead(interval, stall) for mode, stall in zip(SAVE_MODES, (whole, sharded, staged))},
            }
        )
    return rows


def failure_rows():
    rows = []
    for scenario in SCENARIOS:
        nodes = scenario["gpus"] // 8
        total = BYTES_PER_PARAMETER * scenario["parameters"]
        sharded = checkpoint_time(total, nodes, DISK_BYTES_PER_S)
        stalls = (checkpoint_time(total, 1, DISK_BYTES_PER_S), sharded, checkpoint_time(total, scenario["gpus"], PCIE_BYTES_PER_S))
        loads = (stalls[0], sharded, sharded)  # the asynchronous copy reaches the disk sharded before it is needed again
        mtbf = PER_GPU_MTBF_DAYS * 86400 / scenario["gpus"]
        for mode, stall, load in zip(SAVE_MODES, stalls, loads):
            restart = STARTUP_S + load
            for interval in scenario["intervals_s"]:
                result = training_with_failures(mtbf, scenario_step(scenario), max(1, round(interval / scenario_step(scenario))), stall, restart, scenario["days"] * 86400)
                rows.append(
                    {
                        "scenario": scenario["name"],
                        "mode": mode,
                        "stall_s": stall,
                        "restart_s": restart,
                        "mtbf_s": mtbf,
                        "interval_min": interval / 60,
                        "young_interval_min": young_interval(stall, mtbf) / 60,
                        "tokens_per_s": effective_tokens_per_s(scenario["gpus"] * scenario["tokens_per_gpu"] / scenario_step(scenario), [1 - result["efficiency"]]),
                        **result,
                    }
                )
    return rows


def run(args):
    gradient_bytes = lab_gradient_bytes()
    report = {
        "measured": {"steps": MEASURED, "forward_ms": FORWARD_MS, "backward_ms": BACKWARD_MS, "step_ms": STEP_MS, "gpu_busy_share": GPU_BUSY_SHARE, "gradient_bytes": gradient_bytes},
        "assumed": {"gpus_per_node": 8, "a100_bf16_peak": A100_BF16_PEAK, "mfu": ASSUMED_MFU, "disk_bytes_per_s": DISK_BYTES_PER_S, "pcie_bytes_per_s": PCIE_BYTES_PER_S, "startup_s": STARTUP_S, "per_gpu_mtbf_days": PER_GPU_MTBF_DAYS, "bytes_per_parameter": BYTES_PER_PARAMETER},
        "lab_scaling": lab_scaling(gradient_bytes),
        "seven_b_scaling": seven_b_scaling(),
        "knobs": knobs(),
        "utilisation": utilisation_rows(),
        "checkpoint": measure_checkpoint(),
        "checkpoint_model": checkpoint_rows(),
        "failures": failure_rows(),
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def scenario_step(scenario):
    """Step time of a GPU in a scenario: 6 FLOPs per parameter per token at the assumed MFU."""
    return 6 * scenario["parameters"] * scenario["tokens_per_gpu"] / (A100_BF16_PEAK * ASSUMED_MFU)


def ms(seconds):
    """Milliseconds, or seconds once the number has six digits."""
    return "%.2f ms" % (seconds * 1e3) if seconds < 100 else "%.2f 秒" % seconds


def pct(share):
    return "%.1f%%" % (share * 100)


def interval_label(seconds):
    return "%.0f 秒" % seconds if seconds < 60 else "%.0f 分钟" % (seconds / 60)


def efficiency(share):
    return ("%.1f%%" if share >= 0.01 else "%.3f%%") % (share * 100)


def scaling_table(rows):
    """Speedup is the throughput of the whole job relative to one GPU; efficiency is the speedup per GPU."""
    lines = []
    single = {mode: next(row for row in rows if row["mode"] == mode and row["gpus"] == 1) for mode in ("strong", "weak")}
    for row in rows:
        base = single[row["mode"]]["overlapped"]
        tokens = row["tokens_per_gpu"] * row["gpus"] / single[row["mode"]]["tokens_per_gpu"]
        step = row["overlapped"]["step_s"]
        speedup = tokens / step * base["step_s"]
        lines.append(
            "| %s | %d | %d | %s | %s | %s | %s | %.2f | %s | %s |"
            % (
                "强扩展" if row["mode"] == "strong" else "弱扩展",
                row["gpus"],
                row["tokens_per_gpu"],
                ms(row["overlapped"]["compute_s"]),
                ms(row["overlapped"]["communication_s"]),
                ms(row["overlapped"]["exposed_s"]),
                ms(step),
                speedup,
                efficiency(speedup / row["gpus"]),
                ms(row["serial"]["step_s"]),
            )
        )
    return lines


def markdown(report):
    measured, assumed, ckpt = report["measured"], report["assumed"], report["checkpoint"]
    lines = [
        "# 第 16 周测量结果",
        "",
        "除“写入与读取 checkpoint”一节在本机实测外，其余各节都是模型推算：单卡步时间取自本实验室在 A100 切片上的实测值，通信时间取自第 9 周的模型。",
        "",
        "## 输入",
        "",
        "| 项目 | 数值 | 来源 |",
        "| --- | --- | --- |",
        "| 实验模型一步的 token 数 | %d | 实测（第 4～8 周） |" % LAB_BATCH,
        "| 实验模型各批量下的步时间 | %s | 实测（第 5、8 周） |" % "、".join("%d token %.2f ms" % (tokens, seconds * 1e3) for tokens, seconds in MEASURED),
        "| 实验模型前向、反向占一步的比例 | %.1f%%、%.1f%% | 实测（第 6 周） |" % (100 * FORWARD_MS / STEP_MS, 100 * BACKWARD_SHARE),
        "| 实验模型梯度字节数（float32） | %.1f MB | 实测（本机，由模型结构数出） |" % (measured["gradient_bytes"] / MB),
        "| 实验模型每个 token 需要的浮点运算 | %.2f MFLOP | 实测（第 4 周，统计得到） |" % (FLOPS_PER_STEP / LAB_BATCH / 1e6),
        "| 实验模型所在切片的峰值 | %.3f TFLOPS（TF32） | 实测（第 4 周） |" % (PEAK_FLOPS / 1e12),
        "| 每台机器的 GPU 数 | %d | 假设 |" % assumed["gpus_per_node"],
        "| 7B 模型每个 token 需要的浮点运算 | 6 × 参数量 | 公式 |",
        "| A100 的 bf16 峰值、假设的 MFU | 312 TFLOPS、%.0f%% | 公开规格、假设 |" % (100 * assumed["mfu"]),
        "| checkpoint 每个参数占的字节数 | %d | 第 11 周的显存账 |" % BYTES_PER_PARAMETER,
        "| 磁盘写入带宽、PCIe 带宽 | 1 GB/s、25 GB/s | 假设 |",
        "| 每张 GPU 平均多久出一次故障 | %d 天 | 假设 |" % PER_GPU_MTBF_DAYS,
        "",
        "## 扩展：GPU 数量增加时每步的时间（模拟）",
        "",
        "并行方式：纯数据并行，没有流水线；梯度用环形 allreduce 同步；每张卡跑一个 8192 token 的 batch（强扩展时切成 n 份）。",
        "加速比 = n 张卡的总吞吐 / 1 张卡的吞吐（强扩展时全局 batch 不变，弱扩展时每张卡的 batch 不变）；并行效率 = 加速比 / 卡数。",
        "",
        "### 实验模型",
        "",
        "| 模式 | 卡数 | 每卡 token | 计算 | 通信 | 没被反向传播盖住的通信 | 步时间，通信与反向传播重叠 | 加速比 | 并行效率 | 步时间，通信不重叠 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *scaling_table(report["lab_scaling"]),
        "",
        "### 7B 模型（推断）",
        "",
        "| 模式 | 卡数 | 每卡 token | 计算 | 通信 | 没被反向传播盖住的通信 | 步时间，通信与反向传播重叠 | 加速比 | 并行效率 | 步时间，通信不重叠 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *scaling_table(report["seven_b_scaling"]),
        "",
        "## 7B 模型在 1024 张卡上：通信占多少，各手段的作用（推断）",
        "",
        "| 做法 | 计算 (ms) | 通信 (ms) | 没被盖住的通信 (ms) | 步时间 (ms) | 每卡每秒 token | 通信拖长步时间的比例 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["knobs"]["rows"]:
        lines.append(
            "| %s | %s | %s | %s | %s | %.0f | %.1f%% |"
            % (row["name"], ms(row["compute_s"]), ms(row["communication_s"]), ms(row["exposed_s"]), ms(row["step_s"]), row["tokens_per_s_per_gpu"], 100 * row["exposed_s"] / row["step_s"])
        )
    lines += [
        "",
        "环形 allreduce 一次要传 %.1f GB，耗时 %.0f ms；一次 reduce-scatter 或 all-gather 是它的一半。" % (SEVEN_B_GRADIENT_BYTES / GB, report["knobs"]["allreduce_s"] * 1e3),
        "",
        "## MFU 与 HFU（步时间实测，利用率由它推算）",
        "",
        "| 做法 | 每秒 token | 实际执行 / 需要的浮点运算 | MFU | HFU |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["utilisation"]["rows"]:
        lines.append("| %s | %d | %.4f | %s | %s |" % (row["name"], row["tokens_per_s"], row["executed_factor"], pct(row["mfu"]), pct(row["hfu"])))
    lines += [
        "",
        "GPU 在一步内忙于计算的时间比例（Nsight Systems，第 4 周）：%s。" % pct(GPU_BUSY_SHARE),
        "",
        "## Checkpoint：写入与读取（实测，本机 CPU 与固态硬盘）",
        "",
        "| 项目 | 数值 |",
        "| --- | --- |",
        "| 字节数 | %.1f MB |" % (ckpt["bytes"] / MB),
        "| 写入时间（%d 次的中位数） | %.1f ms |" % (ckpt["repeats"], ckpt["save_s"] * 1e3),
        "| 读取时间（%d 次的中位数） | %.1f ms |" % (ckpt["repeats"], ckpt["load_s"] * 1e3),
        "| 写入带宽 | %.0f MB/s |" % (ckpt["write_bytes_per_s"] / MB),
        "| 读取带宽 | %.0f MB/s |" % (ckpt["read_bytes_per_s"] / MB),
        "",
        "## Checkpoint：大规模训练的保存停顿（推断）",
        "",
        "| 场景 | 字节数 | 同步，一个进程写全部 | 按机器分片，每台写自己的那份 | 异步，先暂存到主机内存 | 每 15 分钟存一次时，保存占用的时间：同步 / 分片 / 异步 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["checkpoint_model"]:
        lines.append(
            "| %s | %s | %.0f 秒 | %.1f 秒 | %.2f 秒 | %s / %s / %s |"
            % (
                row["name"],
                "%.0f GB" % (row["bytes"] / GB) if row["bytes"] < TB else "%.1f TB" % (row["bytes"] / TB),
                row["stall_s"][SAVE_MODES[0]],
                row["stall_s"][SAVE_MODES[1]],
                row["stall_s"][SAVE_MODES[2]],
                pct(row["overhead_15min"][SAVE_MODES[0]]),
                pct(row["overhead_15min"][SAVE_MODES[1]]),
                pct(row["overhead_15min"][SAVE_MODES[2]]),
            )
        )
    lines += [
        "",
        "## 故障与恢复（模拟）",
        "",
        "每隔一段时间保存一次；故障按指数分布随机出现，集群的 MTBF = 单卡 MTBF / 卡数；故障后丢弃上一次保存以来的工作，再花一段固定的时间重启。",
        "",
        "| 场景 | 保存方式 | 保存停顿 (秒) | 重启 (秒) | 保存间隔 (分) | 故障次数 | 有效吞吐（全集群，每秒 token） | 有效吞吐比例 | 其中：保存 | 其中：丢弃 | 其中：重启 | Young 公式给出的间隔 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["failures"]:
        shares = row["shares"]
        lines.append(
            "| %s | %s | %.2f | %.0f | %s | %d | %.0f | %s | %s | %s | %s | %s |"
            % (
                row["scenario"],
                row["mode"],
                row["stall_s"],
                row["restart_s"],
                interval_label(row["interval_min"] * 60),
                row["failures"],
                row["tokens_per_s"],
                pct(row["efficiency"]),
                pct(shares["saves"]),
                pct(shares["lost"]),
                pct(shares["restarts"]),
                interval_label(row["young_interval_min"] * 60),
            )
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="", help="write the JSON report here")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()

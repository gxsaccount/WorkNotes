"""Week 9: collectives on CPU processes with gloo, and the latency-bandwidth model applied to real interconnects.

The gloo timings describe this Mac's CPU, not GPUs. They only show that time = latency + bytes / bandwidth fits."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.distributed as dist

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, TRAFFIC, bus_bandwidth, crossover_size, naive_time, ring_all_reduce, ring_time, tree_time
from llm_training_lab.distributed import run_workers
from llm_training_lab.model import ModelConfig, param_count_formula

WORLD = 8
SIZES = (("4 字节", 1), ("64 KB", 16 * 1024), ("1 MB", 256 * 1024), ("4 MB", 1024 * 1024), ("16 MB", 4096 * 1024))
MODEL_SIZES = ("16 字节", "64 KB", "1 MB", "16 MB", "256 MB", "1 GB")
LAB_GRADIENT_BYTES = param_count_formula(ModelConfig()) * 4
SEVEN_B_GRADIENT_BYTES = 7e9 * 2


def gloo_worker(rank, world, sizes):
    rows = []
    for name, elements in sizes:
        x = torch.randn(elements)
        reps = 200 if elements <= 256 * 1024 else 20
        for _ in range(3):
            dist.all_reduce(x)
        start = time.perf_counter()
        for _ in range(reps):
            dist.all_reduce(x)
        builtin_ms = (time.perf_counter() - start) / reps * 1000

        TRAFFIC.reset()
        for _ in range(3):
            ring_all_reduce(x)
        start = time.perf_counter()
        for _ in range(reps):
            ring_all_reduce(x)
        ring_ms = (time.perf_counter() - start) / reps * 1000
        rows.append({"size": name, "bytes": elements * 4, "builtin_ms": builtin_ms, "ring_ms": ring_ms, "ring_bytes_sent": TRAFFIC.bytes // (reps + 3), "ring_messages": TRAFFIC.messages // (reps + 3)})
    return rows


def fit_alpha_beta(rows, world):
    """Least squares fit of time = 2 (world - 1) * latency + 2 (world - 1) / world * bytes / bandwidth."""
    sizes = [row["bytes"] for row in rows]
    times = [row["builtin_ms"] for row in rows]
    mean_size, mean_time = sum(sizes) / len(sizes), sum(times) / len(times)
    slope = sum((s - mean_size) * (t - mean_time) for s, t in zip(sizes, times)) / sum((s - mean_size) ** 2 for s in sizes)
    intercept = mean_time - slope * mean_size
    return {"latency_us": intercept / (2 * (world - 1)) * 1000, "bandwidth_gb_per_s": 2 * (world - 1) / world / slope / 1e6}


def model_tables():
    links = ("NVLink", "InfiniBand/RoCE HDR")
    sizes = {"16 字节": 16, "64 KB": 64 * 1024, "1 MB": 2**20, "16 MB": 2**24, "256 MB": 2**28, "1 GB": 2**30}
    table = []
    for link in links:
        for name, size in sizes.items():
            seconds = ring_time(size, WORLD, LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link])
            latency_part = 2 * (WORLD - 1) * LATENCY_S[link]
            table.append({"link": link, "size": name, "ms": seconds * 1000, "latency_share": latency_part / seconds, "algbw_gb_per_s": size / seconds / 1e9, "busbw_gb_per_s": bus_bandwidth(size / seconds, WORLD) / 1e9})
    crossovers = [{"link": link, "world": world, "bytes": crossover_size(world, LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link])} for link in links for world in (2, 4, 8, 16, 64)]
    return table, crossovers


def gradient_table():
    rows = []
    cases = (("本实验模型，float32 梯度", LAB_GRADIENT_BYTES), ("7B 模型，16 位梯度", SEVEN_B_GRADIENT_BYTES))
    for name, size in cases:
        for link in ("NVLink", "InfiniBand/RoCE HDR"):
            latency, bandwidth = LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link]
            rows.append({"case": name, "gb": size / 1e9, "link": link, "ring_ms": ring_time(size, WORLD, latency, bandwidth) * 1000, "tree_ms": tree_time(size, WORLD, latency, bandwidth) * 1000, "naive_ms": naive_time(size, WORLD, latency, bandwidth) * 1000})
    return rows


def run(args):
    report = {"world": WORLD, "backend": "gloo on CPU", "links": {"latency_s": LATENCY_S, "bandwidth_bytes_per_s": BANDWIDTH_BYTES_PER_S}}
    report["gloo"] = run_workers(gloo_worker, WORLD, SIZES)[0]
    report["gloo_fit"] = fit_alpha_beta(report["gloo"], WORLD)
    report["model"], report["crossover"] = model_tables()
    report["gradients"] = gradient_table()
    for row in report["gloo"]:
        fit = ring_time(row["bytes"], WORLD, report["gloo_fit"]["latency_us"] * 1e-6, report["gloo_fit"]["bandwidth_gb_per_s"] * 1e9) * 1000
        row["fit_ms"] = fit
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    lines = [
        "# 第 9 周测量结果",
        "",
        f"{report['world']} 个 CPU 进程，gloo 后端。实测时间只描述这台 Mac 的 CPU。",
        "",
        "## gloo 实测：allreduce 时间随消息大小",
        "",
        "| 消息 | 内置 allreduce (ms) | 手写 ring allreduce (ms) | 每个 rank 发送的字节 | 每个 rank 发送的消息数 | 模型拟合 (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["gloo"]:
        lines.append(f"| {row['size']} | {row['builtin_ms']:.3f} | {row['ring_ms']:.3f} | {row['ring_bytes_sent'] / row['bytes']:.3f} × 消息大小 | {row['ring_messages']} | {row['fit_ms']:.3f} |")
    fit = report["gloo_fit"]
    lines += [
        "",
        f"用内置 allreduce 的实测点做最小二乘拟合：延迟 {fit['latency_us']:.0f} 微秒，带宽 {fit['bandwidth_gb_per_s']:.2f} GB/s。",
        "",
        "## 模型：8 张卡上的 ring allreduce 时间（推算，链路参数是假设）",
        "",
        "| 链路 | 消息 | 时间 | 延迟所占比例 | 算法带宽 (GB/s) | 总线带宽 (GB/s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in report["model"]:
        lines.append(f"| {row['link']} | {row['size']} | {row['ms']:.4g} ms | {row['latency_share']:.0%} | {row['algbw_gb_per_s']:.2f} | {row['busbw_gb_per_s']:.2f} |")
    lines += ["", "## ring 与 tree 时间相等的消息大小（推算）", "", "| 链路 | 卡数 | 临界消息大小 |", "|---|---:|---:|"]
    for row in report["crossover"]:
        lines.append(f"| {row['link']} | {row['world']} | {row['bytes'] / 1024:.0f} KB |")
    lines += ["", "## 同步梯度的通信时间：8 张卡（推算）", "", "| 梯度 | 大小 | 链路 | ring | tree | 先归约到一张卡再广播 |", "|---|---:|---|---:|---:|---:|"]
    for row in report["gradients"]:
        lines.append(f"| {row['case']} | {row['gb']:.2f} GB | {row['link']} | {row['ring_ms']:.1f} ms | {row['tree_ms']:.1f} ms | {row['naive_ms']:.1f} ms |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

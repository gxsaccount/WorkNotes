"""Week 13: context parallelism (ring attention and Ulysses on four CPU processes) and newer pipeline schedules.

The context parallel part checks both against attention over the whole sequence and counts the bytes each rank sends.
The pipeline part places schedules on a timeline. The communication-versus-compute table is arithmetic on assumed
hardware, not a measurement."""

import argparse
import json
from pathlib import Path

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, TRAFFIC, ring_time
from llm_training_lab.context_parallel import ring_attention, ring_work, ulysses_attention
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.pipeline import orders, simulate
from llm_training_lab.context_parallel import reference_parts, relative_error

WORLD, MB = 4, 2**20


def _ring_worker(rank, world, balanced):
    local, gradients, expected, weights = reference_parts(rank, world, balanced)
    TRAFFIC.reset()
    out = ring_attention(*local, balanced=balanced)
    forward = TRAFFIC.bytes
    (out * weights).sum().backward()
    return {"output": relative_error(out.detach(), expected), "gradients": max(relative_error(t.grad, g) for t, g in zip(local, gradients)), "forward": forward, "backward": TRAFFIC.bytes - forward}


def _ulysses_worker(rank, world):
    local, gradients, expected, weights = reference_parts(rank, world, False)
    TRAFFIC.reset()
    out = ulysses_attention(*local)
    forward = TRAFFIC.bytes
    (out * weights).sum().backward()
    return {"output": relative_error(out.detach(), expected), "gradients": max(relative_error(t.grad, g) for t, g in zip(local, gradients)), "forward": forward, "backward": TRAFFIC.bytes - forward}


def context_section():
    results = {}
    for name, worker, argument in (("ring_contiguous", _ring_worker, False), ("ring_balanced", _ring_worker, True), ("ulysses", _ulysses_worker, None)):
        per_rank = [to_tensors(r) for r in run_workers(worker, WORLD, *([argument] if argument is not None else []))]
        results[name] = {"output": max(r["output"] for r in per_rank), "gradients": max(r["gradients"] for r in per_rank), "forward": per_rank[0]["forward"], "backward": per_rank[0]["backward"]}
    results["work"] = {str(world): {str(balanced).lower(): ring_work(world, balanced) for balanced in (False, True)} for world in (4, 8)}
    return results


def pipeline_section():
    one_f_one_b = simulate(orders(8, 32, "1f1b"), 1.0, 2.0)
    rows = [{"schedule": "1F1B", "end": one_f_one_b["end"], "first_stage_bubble": one_f_one_b["bubble"][0], "peak": one_f_one_b["peak_activations"][0]}]
    for extra in (0, 4, 8):
        for filled in (False, True):
            result = simulate(orders(8, 32, "defer_weights", extra), 1.0, 1.5, 0.5, fill_weights=filled)
            rows.append({"schedule": f"权重梯度分开算，多放 {extra} 个 micro-batch 在飞" + ("，空闲时就算权重梯度" if filled else ""), "end": result["end"], "first_stage_bubble": result["bubble"][0], "peak": result["peak_activations"][0]})
    return rows


def cost_section():
    """One attention layer of a 70B-class model per rank: 64 query heads, 8 key and value heads, head dimension 128."""
    heads, kv_heads, dimension, world, tflops = 64, 8, 128, 8, 150e12
    rows = []
    for tokens in (4096, 32768, 131072):
        chunk = 2 * kv_heads * dimension * (tokens // world) * 2
        flops = 2 * tokens**2 * heads * dimension / world
        row = {"tokens": tokens, "compute_ms": flops / tflops * 1000, "ring_forward_mb": (world - 1) * chunk / MB}
        for link in ("NVLink", "InfiniBand/RoCE HDR"):
            row[link] = ring_time(world * chunk, world, LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link], stages=1) * 1000
        rows.append(row)
    return rows


def run(args):
    report = {"world": WORLD, "context": context_section(), "pipeline": pipeline_section(), "cost": cost_section()}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    context = report["context"]
    lines = [
        "# 第 13 周测量结果",
        "",
        "## 上下文并行：32 个 token 分给 4 个进程，8 个查询头、4 个 KV 头（实测，CPU，gloo）",
        "",
        "| 做法 | 输出与整条序列注意力结果的最大相对差 | 梯度的最大相对差 | 前向每进程发送 (KB) | 反向每进程发送 (KB) |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {"ring_contiguous": "Ring Attention，每段连续", "ring_balanced": "Ring Attention，前半段一块、后半段一块", "ulysses": "Ulysses"}
    for key in ("ring_contiguous", "ring_balanced", "ulysses"):
        row = context[key]
        lines.append(f"| {names[key]} | {row['output']:.2e} | {row['gradients']:.2e} | {row['forward'] / 1024:.1f} | {row['backward'] / 1024:.1f} |")
    lines += ["", "## 每个进程每一步要算的 token 对数（模拟；一个单位是一对 1 个 token 的块的得分）", "", "| 进程数 | 做法 | 每个进程合计 | 每一步取最忙的进程，再求和 |", "|---:|---|---|---:|"]
    for world, layouts in context["work"].items():
        for balanced, table in layouts.items():
            totals = [int(sum(rank)) for rank in table]
            lines.append(f"| {world} | {'前后两半' if balanced == 'true' else '每段连续'} | {totals} | {sum(max(step) for step in zip(*table)):.0f} |")
    lines += ["", "## 流水线：权重梯度放到哪里（模拟，p = 8，m = 32，前向 1，反向中传给下一段的输入梯度 1.5，权重梯度 0.5）", "", "| 调度 | 总时间 | 第 0 段的等待 | 第 0 段同时存活的 micro-batch 数 |", "|---|---:|---:|---:|"]
    for row in report["pipeline"]:
        lines.append(f"| {row['schedule']} | {row['end']:.1f} | {row['first_stage_bubble']:.1f} | {row['peak']} |")
    lines += ["", "## 每层注意力在每个进程上的计算时间与 Ring Attention 的通信时间（推断）", "", "70B 量级的注意力层：64 个查询头、8 个 KV 头、头维度 128，16 位，8 张卡。计算按每张卡 150 TFLOPS 估计（A100 稠密 bf16 峰值 312 的一半）。通信只算前向：每个进程把自己的 K、V 分成 8 块，依次发给下一张卡。", "", "| 序列长度 | 计算时间 (ms) | Ring Attention 前向通信 (ms)，NVLink | 同上，InfiniBand HDR | 通信 / 计算（InfiniBand） |", "|---:|---:|---:|---:|---:|"]
    for row in report["cost"]:
        lines.append(f"| {row['tokens']:,} | {row['compute_ms']:.1f} | {row['NVLink']:.2f} | {row['InfiniBand/RoCE HDR']:.2f} | {row['InfiniBand/RoCE HDR'] / row['compute_ms']:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

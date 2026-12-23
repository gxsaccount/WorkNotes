"""Week 14: mixture-of-experts layers in the lab model, their routing balance and dropped tokens, expert parallelism with a
hand-written all-to-all on CPU processes, and a time model that says when expert parallelism is communication-bound."""

import argparse
import json
from pathlib import Path

import torch

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S
from llm_training_lab.data import get_batch, load_tokens, split_tokens
from llm_training_lab.moe import (
    MoEFeedForward,
    communication_compute_ratio,
    dropped_assignments,
    expert_parallel_moe,
    expert_parallel_times,
    expert_stage_times,
    moe_model,
    moe_loss,
)
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.train import clip_grad_norm_, lr_at

# name, experts, experts per token, expert width
VARIANTS = (
    ("稠密，隐藏层 1536", 0, 0, 1536),
    ("MoE，8 个专家，每个 token 选 2 个，专家隐藏层 768", 8, 2, 768),
    ("MoE，8 个专家，每个 token 选 2 个，专家隐藏层 384", 8, 2, 384),
    ("MoE，8 个专家，每个 token 选 1 个，专家隐藏层 1536", 8, 1, 1536),
)
BALANCE_RUNS = (
    ("不加均衡损失，专家起点相同", 0.0, False),
    ("均衡损失权重 0.01，专家起点相同", 0.01, False),
    ("均衡损失权重 0.1，专家起点相同", 0.1, False),
    ("不加均衡损失，0 号专家先占优", 0.0, True),
    ("均衡损失权重 0.01，0 号专家先占优", 0.01, True),
)
CAPACITY_FACTORS = (1.0, 1.25, 2.0)
LR, MIN_LR, WEIGHT_DECAY, GRAD_CLIP, WINDOW = 3e-3, 3e-4, 0.1, 1.0, 10
LINKS = ("NVLink", "PCIe 4.0 x16", "InfiniBand/RoCE HDR", "InfiniBand/RoCE NDR")


def make_model(variant, aux_weight=0.0, capacity_factor=None):
    experts, top_k, width = variant[1:]
    torch.manual_seed(0)
    if not experts:
        return Llama(ModelConfig())
    return moe_model(ModelConfig(), experts, top_k, width, capacity_factor, aux_weight)


def build(variant, aux_weight=0.0, capacity_factor=None, hot=False):
    model = make_model(variant, aux_weight, capacity_factor).cuda()
    if hot:
        with torch.no_grad():
            for block in model.layers:
                block.feed_forward.logit_bias[0] = 3.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    return model, optimizer


def moe_layers(model):
    return [block.feed_forward for block in model.layers if isinstance(block.feed_forward, MoEFeedForward)]


def step(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    loss = moe_loss(model, x, y)
    loss.backward()
    norm = clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    return loss.item(), norm.item()


def routing(model):
    """Of one step: the share of assignments of the busiest and of the least used expert, averaged over the layers, the
    load-balancing loss, and for every capacity factor the share of assignments it would drop."""
    layers = moe_layers(model)
    row = {"max_share": 0.0, "min_share": 0.0, "balance_loss": 0.0}
    for layer in layers:
        counts = layer.last_counts.float()
        row["max_share"] += (counts.max() / counts.sum()).item()
        row["min_share"] += (counts.min() / counts.sum()).item()
        row["balance_loss"] += layer.last_balance_loss.item()
    for factor in CAPACITY_FACTORS:
        row["dropped_{}".format(factor)] = sum(dropped_assignments(layer.last_counts, factor, layer.top_k).sum().item() for layer in layers) 
    row["max_share"], row["min_share"], row["balance_loss"] = (row[key] / len(layers) for key in ("max_share", "min_share", "balance_loss"))
    total = sum(layer.last_counts.sum().item() for layer in layers)
    for factor in CAPACITY_FACTORS:
        row["dropped_{}".format(factor)] /= total
    return row


def train(variant, batches, aux_weight=0.0, capacity_factor=None, hot=False):
    model, optimizer = build(variant, aux_weight, capacity_factor, hot)
    losses, norms, routing_rows = [], [], []
    for index, (x, y) in enumerate(batches):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(index, len(batches), 10, LR, MIN_LR)
        loss, norm = step(model, optimizer, x, y)
        losses.append(loss)
        norms.append(norm)
        if variant[1]:
            row = routing(model)
            routing_rows.append([row["max_share"], row["min_share"], row["balance_loss"]] + [row["dropped_{}".format(f)] for f in CAPACITY_FACTORS])
    windows = lambda values: [sum(values[i : i + WINDOW]) / len(values[i : i + WINDOW]) for i in range(0, len(values), WINDOW)]
    result = {"final_loss": sum(losses[-WINDOW:]) / WINDOW, "loss_windows": windows(losses), "grad_norm_median": sorted(norms[-WINDOW:])[len(norms[-WINDOW:]) // 2]}
    if routing_rows:
        result["routing_windows"] = [windows([row[column] for row in routing_rows]) for column in range(len(routing_rows[0]))]
        result["aux_windows"] = [value * aux_weight for value in result["routing_windows"][2]]
    return result


def timed_step(model, optimizer, x, y, reps):
    for _ in range(5):
        step(model, optimizer, x, y)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        step(model, optimizer, x, y)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps


def model_section(batches):
    x, y = batches[0]
    section = []
    for variant in VARIANTS:
        model, optimizer = build(variant)
        torch.cuda.reset_peak_memory_stats()
        step_ms = timed_step(model, optimizer, x, y, 20)
        from fusion_bench import gpu_breakdown

        breakdown = gpu_breakdown(lambda: step(model, optimizer, x, y), 5)
        feed_forward = sum(layer.w1.numel() + layer.w2.numel() + layer.w3.numel() for layer in moe_layers(model)) if variant[1] else sum(layer.feed_forward.w1.weight.numel() + layer.feed_forward.w2.weight.numel() + layer.feed_forward.w3.weight.numel() for layer in model.layers)
        section.append(
            {
                "name": variant[0],
                "params": sum(parameter.numel() for parameter in model.parameters()),
                "feed_forward_params": feed_forward,
                "step_ms": step_ms,
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "kernels": breakdown["total_kernels"],
                "launches": breakdown["launches"],
                "launch_cpu_ms": breakdown["launch_cpu_ms"],
                "kernel_ms": breakdown["total_ms"],
                "elementwise_ms": breakdown["ms"]["elementwise"],
                "matmul_ms": breakdown["ms"]["matmul"],
                "training": train(variant, batches),
            }
        )
        print("done", variant[0], flush=True)
    return section


def capacity_section(batches, val_batches):
    """Trains the equal-compute mixture-of-experts model with every assignment kept and with a capacity factor of 1.25."""
    variant, section = VARIANTS[1], {}
    for name, factor in (("全部保留", None), ("容量因子 1.25", 1.25), ("容量因子 1.0", 1.0)):
        model, optimizer = build(variant, 0.0, factor)
        dropped, losses = [], []
        for index, (x, y) in enumerate(batches):
            for group in optimizer.param_groups:
                group["lr"] = lr_at(index, len(batches), 10, LR, MIN_LR)
            losses.append(step(model, optimizer, x, y)[0])
            total = sum(layer.last_counts.sum().item() for layer in moe_layers(model))
            kept = sum(int(layer.last_kept) for layer in moe_layers(model))
            dropped.append(1 - kept / total)
        model.eval()
        with torch.no_grad():
            val = sum(moe_loss(model, vx, vy).item() for vx, vy in val_batches) / len(val_batches)
        section[name] = {"dropped_share": sum(dropped) / len(dropped), "dropped_windows": [sum(dropped[i : i + WINDOW]) / WINDOW for i in range(0, len(dropped), WINDOW)], "final_loss": sum(losses[-WINDOW:]) / WINDOW, "val_loss": val}
        print("done capacity", name, flush=True)
    return section


def expert_parallel_section():
    torch.manual_seed(0)
    section = []
    for world, tokens in ((4, 64), (4, 512), (8, 512)):
        layer = MoEFeedForward(16, 32, n_experts=8, top_k=2)
        results = expert_parallel_moe(layer, world=world, tokens_per_rank=tokens)
        plain = sum(row["assignments_sent_remote"] * 16 * 4 for row in results)
        padded = sum(row["padded_vector_bytes"] for row in results)
        section.append(
            {
                "world": world,
                "tokens_per_rank": tokens,
                "max_relative_error": max(row["relative_error"] for row in results),
                "assignments_per_rank": results[0]["assignments_sent"],
                "bytes_sent_per_rank": sum(row["bytes_sent"] for row in results) / world,
                "messages_per_rank": results[0]["messages_sent"],
                "longest_message_per_rank": sum(row["longest_message"] for row in results) / world,
                "padded_over_plain_bytes": padded / plain,
            }
        )
        print("done expert parallel", world, tokens, flush=True)
    return section


def time_model_section():
    shapes = (
        ("本实验的模型", 8192, 512, 768),
        ("隐藏层 4096、专家隐藏层 14336 的模型", 4096, 4096, 14336),
    )
    section = []
    for name, tokens, hidden, width in shapes:
        for link in LINKS:
            for world in (4, 8, 64):
                if world == 64 and width == 768:
                    continue
                times = expert_parallel_times(tokens, hidden, width, 2, world, link)
                even = 2 * tokens
                uneven = expert_stage_times([even * v for v in [2.0] + [(world - 2) / (world - 1)] * (world - 1)], times["time_per_assignment_s"], times["communication_s"] / 2, times["communication_s"] / 2)
                section.append({"shape": name, "link": link, "world": world, **times, "uneven_total_over_even": uneven["total_s"] / (times["communication_s"] + times["compute_s"])})
    ratios = [{"expert_hidden": width, **{link: communication_compute_ratio(width, link) for link in LINKS}} for width in (384, 768, 14336)]
    return {"rows": section, "ratios": ratios}


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    report = {"time_model": time_model_section(), "expert_parallel": expert_parallel_section()}
    if args.device == "cuda":
        train_tokens, val_tokens = split_tokens(load_tokens(args.data))
        generator = torch.Generator().manual_seed(1)
        batches = [(x.cuda(), y.cuda()) for x, y in (get_batch(train_tokens, args.batch, args.seq_len, generator) for _ in range(args.steps))]
        val_batches = [(x.cuda(), y.cuda()) for x, y in (get_batch(val_tokens, args.batch, args.seq_len, generator) for _ in range(5))]
        report["steps"], report["batch"], report["seq_len"] = args.steps, args.batch, args.seq_len
        report["models"] = model_section(batches)
        variant = VARIANTS[1]
        report["balance"] = {}
        for name, weight, hot in BALANCE_RUNS:
            report["balance"][name] = train(variant, batches, weight, None, hot)
            print("done balance", name, flush=True)
        report["capacity"] = capacity_section(batches, val_batches)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(markdown(report))


def milliseconds(seconds):
    return "{:.0f} µs".format(seconds * 1e6) if seconds < 1e-3 else "{:.1f} ms".format(seconds * 1e3)


def markdown(report):
    lines = ["# 第 14 周测量结果", ""]
    if "models" in report:
        lines += ["## 模型对比", "", f"每个训练步 {report['batch']} × {report['seq_len']} = {report['batch'] * report['seq_len']} 个 token，float32。训练 {report['steps']} 步，最后 {WINDOW} 步的平均损失记为最终损失。", "", "| 模型 | 参数量 | 其中前馈层 | 训练步 (ms) | 峰值显存 (GB) | 每步 kernel 数 | kernel 启动次数 | 启动的 CPU 时间 (ms) | 最终损失 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in report["models"]:
            lines.append(f"| {row['name']} | {row['params'] / 1e6:.1f}M | {row['feed_forward_params'] / 1e6:.1f}M | {row['step_ms']:.1f} | {row['peak_gb']:.2f} | {row['kernels']:.0f} | {row['launches']:.0f} | {row['launch_cpu_ms']:.1f} | {row['training']['final_loss']:.4f} |")
        lines += ["", "## 路由是否均匀", "", "每一层里，收到最多和最少分配的专家各占全部分配的比例，对各层取平均。均匀时都是 1 / 8 = 12.5%。", "", "| 模型 | 指标 | " + " | ".join("第 {}~{} 步".format(i * WINDOW + 1, (i + 1) * WINDOW) for i in range(len(report["models"][1]["training"]["routing_windows"][0]))) + " |", "|---|---|" + "---:|" * len(report["models"][1]["training"]["routing_windows"][0])]
        names, columns = ("最忙的专家占", "最闲的专家占", "容量因子 1.25 会丢弃"), (0, 1, 4)
        for row in report["models"][1:]:
            for name, column in zip(names, columns):
                window = row["training"]["routing_windows"][column]
                lines.append(f"| {row['name']} | {name} | " + " | ".join("{:.3f}".format(v) for v in window) + " |")
        first = report["balance"]["不加均衡损失，专家起点相同"]
        lines += ["", "## 均衡损失的作用", "", f"每个训练 {report['steps']} 步，都是 8 个专家、每个 token 选 2 个、专家隐藏层 768 的模型。均衡损失乘以权重后加进训练损失；不加均衡损失时它乘的是 0。", "", "| 训练 | 指标 | " + " | ".join("第 {}~{} 步".format(i * WINDOW + 1, (i + 1) * WINDOW) for i in range(len(first["routing_windows"][0]))) + " |", "|---|---|" + "---:|" * len(first["routing_windows"][0])]
        for name, run in report["balance"].items():
            for metric, window in zip(("最忙的专家占", "最闲的专家占", "加进训练损失的均衡损失", "训练损失"), [run["routing_windows"][column] for column in (0, 1)] + [run["aux_windows"], run["loss_windows"]]):
                lines.append(f"| {name} | {metric} | " + " | ".join("{:.4f}".format(v) if "损失" in metric else "{:.3f}".format(v) for v in window) + " |")
        lines += ["", "## 容量因子的代价", "", "容量因子乘以 1/8 就是每个专家最多接多少分配；超出的按路由权重从低到高丢弃，被丢弃的分配对 token 的输出没有贡献。", "", "| 设置 | 丢弃的分配比例 | 每 10 步的丢弃比例 | 最终训练损失 | 验证损失 |", "|---|---:|---|---:|---:|"]
        for name, row in report["capacity"].items():
            lines.append(f"| {name} | {row['dropped_share']:.3f} | " + "，".join("{:.3f}".format(v) for v in row["dropped_windows"]) + f" | {row['final_loss']:.4f} | {row['val_loss']:.4f} |")
    lines += ["", "## 手写 all-to-all 的专家并行（CPU，gloo）", "", "8 个专家、每个 token 选 2 个、隐藏层 16。每个 rank 把分配给别的 rank 的 token 向量发过去，算完再把结果发回来。", "", "| 进程数 | 每个进程的 token 数 | 与单进程结果的最大相对误差 | 每个进程的分配数（本地 + 发给别的进程） | 每个进程发送的字节 | 每个进程发送的消息数 | 内置 all_to_all 的字节数 / 手写的向量字节数（推断） |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["expert_parallel"]:
        lines.append(f"| {row['world']} | {row['tokens_per_rank']} | {row['max_relative_error']:.1e} | {row['assignments_per_rank']} | {row['bytes_sent_per_rank']:.0f} | {row['messages_per_rank']} | {row['padded_over_plain_bytes']:.2f} |")
    lines += ["", "## 专家并行的时间模型（推断）", "", "每个 MoE 层、每个 rank：一次分发的发送量，分发和合并两次 all-to-all 的通信时间，专家计算时间（峰值 312 TFLOPS），通信与计算之比。", "", "| 模型 | 链路 | 进程数 | 每次 all-to-all 发送 (MB) | 通信时间（µs 或 ms） | 计算时间（µs 或 ms） | 通信 / 计算 | 一个进程分到的分配是均匀值的 2 倍时，总时间 / 均匀时 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["time_model"]["rows"]:
        lines.append(f"| {row['shape']} | {row['link']} | {row['world']} | {row['bytes_sent_per_all_to_all'] / 1e6:.2f} | {milliseconds(row['communication_s'])} | {milliseconds(row['compute_s'])} | {row['ratio']:.3f} | {row['uneven_total_over_even']:.2f} |")
    lines += ["", "不计延迟和 (进程数 − 1) / 进程数 时，通信 / 计算 = 字节数 × 峰值算力 / (3 × 专家隐藏层宽度 × 链路带宽)，只和专家宽度有关：", "", "| 专家隐藏层宽度 | " + " | ".join(LINKS) + " |", "|---:|" + "---:|" * len(LINKS)]
    for row in report["time_model"]["ratios"]:
        lines.append(f"| {row['expert_hidden']} | " + " | ".join("{:.2f}".format(row[link]) for link in LINKS) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--out", default=None)
    run(parser.parse_args())

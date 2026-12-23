"""Roofline of the forward operators: analytic FLOPs and bytes, each operator timed alone, against measured peaks."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from llm_training_lab.model import ModelConfig, RMSNorm, RotaryEmbedding, apply_rope
from llm_training_lab.roofline import arithmetic_intensity, attention_matmul_cost, bottleneck, elementwise_cost, linear_cost, roofline

# How many times each operator runs in one forward pass of the default model (6 layers).
FORWARD_COUNTS = {
    "线性层 512→512（wq、wo）": 12,
    "线性层 512→128（wk、wv）": 12,
    "线性层 512→1536（w1、w3）": 12,
    "线性层 1536→512（w2）": 6,
    "输出层 512→256": 1,
    "RoPE（q 和 k 各一次）": 6,
    "键值复制": 6,
    "注意力分数 q @ kᵀ": 6,
    "缩放与因果掩码": 6,
    "softmax": 6,
    "概率 @ v": 6,
    "RMSNorm": 13,
    "SwiGLU 的激活与相乘": 6,
    "残差相加": 12,
    "交叉熵": 1,
}


def bench(fn, device, reps, warmup):
    """Median GPU ms of fn over reps after warmup. A 256 MB write before every run clears the L2 cache."""
    flush = torch.empty(64 * 1024 * 1024, device=device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for i in range(warmup + reps):
        flush.fill_(i)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times[warmup:])


def kernel_count(fn):
    """CUDA kernels launched by one call of fn."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(event.count for event in prof.key_averages() if event.device_type == torch.autograd.DeviceType.CUDA)


def measure_peaks(device, reps, warmup):
    """Dense float32 and TF32 matmul peak at 4096^3, and memory bandwidth for three read/write patterns."""
    n = 4096
    a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    peaks = {}
    for label, tf32 in (("fp32", False), ("tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        ms = bench(lambda: a @ b, device, reps, warmup)
        peaks["matmul_" + label] = 2 * n ** 3 / (ms / 1000)
        peaks["matmul_" + label + "_ms"] = ms
    x, y, out = (torch.empty(32 * 1024 * 1024, device=device) for _ in range(3))
    big = torch.empty(128 * 1024 * 1024, device=device)
    patterns = (
        ("sum", "求和，只读", big.numel() * 4, lambda: big.sum()),
        ("copy", "复制，读 1 写 1", 2 * x.numel() * 4, lambda: out.copy_(x)),
        ("add", "相加，读 2 写 1", 3 * x.numel() * 4, lambda: torch.add(x, y, out=out)),
    )
    for key, label, moved, fn in patterns:
        ms = bench(fn, device, reps, warmup)
        peaks[key + "_ms"] = ms
        peaks[key + "_gb_per_s"] = moved / (ms / 1000) / 1e9
        peaks[key + "_label"] = label
    # No single pattern reaches the limit for every mix of reads and writes, so the roofline uses the fastest one.
    best = max(patterns, key=lambda p: peaks[p[0] + "_gb_per_s"])[0]
    peaks["bandwidth"] = peaks[best + "_gb_per_s"] * 1e9
    peaks["bandwidth_pattern"] = peaks[best + "_label"]
    return peaks


def forward_operators(device):
    """The operators of one forward pass, at the shape of one training step (32 x 256 tokens)."""
    cfg = ModelConfig()
    bsz, seq = 32, 256
    tokens = bsz * seq
    d, h, kv, hidden, vocab = cfg.dim, cfg.n_heads, cfg.n_kv_heads, cfg.hidden_dim, cfg.vocab_size
    ops = []

    def add(name, group, fn, cost):
        ops.append({"name": name, "group": group, "fn": fn, "flops": cost[0], "bytes": cost[1]})

    for name, i, o in (
        ("线性层 512→512（wq、wo）", d, d),
        ("线性层 512→128（wk、wv）", d, kv * cfg.head_dim),
        ("线性层 512→1536（w1、w3）", d, hidden),
        ("线性层 1536→512（w2）", hidden, d),
        ("输出层 512→256", d, vocab),
    ):
        inp, w = torch.randn(tokens, i, device=device), torch.randn(o, i, device=device)
        add(name, "matmul", lambda inp=inp, w=w: F.linear(inp, w), linear_cost(tokens, i, o))

    q = torch.randn(bsz, h, seq, cfg.head_dim, device=device)
    k = torch.randn(bsz, kv, seq, cfg.head_dim, device=device)
    v = torch.randn(bsz, kv, seq, cfg.head_dim, device=device)
    cos, sin = RotaryEmbedding(cfg.head_dim, seq).to(device)(seq)
    k_rep, v_rep = k.repeat_interleave(h // kv, dim=1), v.repeat_interleave(h // kv, dim=1)
    add(
        "RoPE（q 和 k 各一次）",
        "elementwise",
        lambda: (apply_rope(q, cos, sin), apply_rope(k, cos, sin)),
        elementwise_cost(q.numel() + k.numel(), q.numel() + k.numel(), 4),
    )
    add(
        "键值复制",
        "elementwise",
        lambda: (k.repeat_interleave(h // kv, dim=1), v.repeat_interleave(h // kv, dim=1)),
        elementwise_cost(2 * k.numel(), 2 * q.numel(), 1),
    )
    add(
        "注意力分数 q @ kᵀ",
        "matmul",
        lambda: q @ k_rep.transpose(-2, -1),
        attention_matmul_cost(bsz, h, seq, cfg.head_dim),
    )
    scores = torch.randn(bsz, h, seq, seq, device=device)
    causal = torch.tril(torch.ones(seq, seq, dtype=torch.bool, device=device))
    add(
        "缩放与因果掩码",
        "elementwise",
        lambda: scores.div(math.sqrt(cfg.head_dim)).masked_fill(~causal, float("-inf")),
        elementwise_cost(scores.numel(), scores.numel(), 2),
    )
    add("softmax", "elementwise", lambda: F.softmax(scores, dim=-1), elementwise_cost(scores.numel(), scores.numel(), 5))
    probs = torch.rand(bsz, h, seq, seq, device=device)
    add("概率 @ v", "matmul", lambda: probs @ v_rep, attention_matmul_cost(bsz, h, seq, cfg.head_dim))

    x = torch.randn(tokens, d, device=device)
    norm = RMSNorm(d).to(device)
    add("RMSNorm", "elementwise", lambda: norm(x), elementwise_cost(x.numel(), x.numel(), 6))
    gate, up = torch.randn(tokens, hidden, device=device), torch.randn(tokens, hidden, device=device)
    add(
        "SwiGLU 的激活与相乘",
        "elementwise",
        lambda: F.silu(gate) * up,
        elementwise_cost(2 * gate.numel(), gate.numel(), 4),
    )
    y = torch.randn(tokens, d, device=device)
    add("残差相加", "elementwise", lambda: x + y, elementwise_cost(2 * x.numel(), x.numel(), 1))
    logits = torch.randn(tokens, vocab, device=device)
    targets = torch.randint(0, vocab, (tokens,), device=device)
    add("交叉熵", "elementwise", lambda: F.cross_entropy(logits, targets), elementwise_cost(logits.numel(), tokens, 5))
    return ops


def gemm_sweep(device, token_counts, reps, warmup):
    """Two linear-layer shapes with fixed weights, at growing token counts, in both precisions."""
    rows = []
    for tokens in token_counts:
        for i, o in ((512, 512), (512, 1536)):
            inp, w = torch.randn(tokens, i, device=device), torch.randn(o, i, device=device)
            flops, moved = linear_cost(tokens, i, o)
            for label, tf32 in (("float32", False), ("tf32", True)):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                ms = bench(lambda: F.linear(inp, w), device, reps, warmup)
                rows.append({"tokens": tokens, "shape": "%d→%d" % (i, o), "dtype": label, "ms": ms, "tflops": flops / (ms / 1000) / 1e12})
    return rows


def peak_key(dtype):
    """Key of the matmul peak for a dtype label."""
    return "matmul_" + ("tf32" if dtype == "tf32" else "fp32")


def in_tf32_forward(row):
    """Element-wise operators do not use the Tensor Cores, so they are only timed in float32."""
    return row["dtype"] == "tf32" or row["group"] == "elementwise"


def forward_estimate(rows):
    """Sum of an operator's alone time times its occurrences in one TF32 forward pass."""
    tf32_rows = {r["name"]: r["ms"] for r in rows if in_tf32_forward(r)}
    missing = sorted(set(FORWARD_COUNTS) - set(tf32_rows))
    if missing:
        raise ValueError("operators without a TF32 timing: %s" % missing)
    parts = {name: count * tf32_rows[name] for name, count in FORWARD_COUNTS.items()}
    return {"parts_ms": parts, "total_ms": sum(parts.values())}


def run(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    peaks = measure_peaks(device, args.reps, args.warmup)
    rows = []
    for label, tf32 in (("float32", False), ("tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for op in forward_operators(device):
            if tf32 and op["group"] == "elementwise":
                continue
            ms = bench(op["fn"], device, args.reps, args.warmup)
            peak = peaks[peak_key(label)]
            bound = roofline(op["flops"], op["bytes"], peak, peaks["bandwidth"])
            rows.append(
                {
                    "name": op["name"],
                    "group": op["group"],
                    "dtype": label,
                    "flops": op["flops"],
                    "bytes": op["bytes"],
                    "intensity": arithmetic_intensity(op["flops"], op["bytes"]),
                    "ms": ms,
                    "kernels": kernel_count(op["fn"]),
                    "tflops": op["flops"] / (ms / 1000) / 1e12,
                    "gb_per_s": op["bytes"] / (ms / 1000) / 1e9,
                    "pct_of_roofline": 100 * bound["min_ms"] / ms,
                    "bottleneck": bottleneck(ms, op["flops"], op["bytes"], peak, peaks["bandwidth"]),
                    **bound,
                }
            )
    return {
        "device": torch.cuda.get_device_name(device),
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "torch": torch.__version__,
        "reps": args.reps,
        "warmup": args.warmup,
        "peaks": peaks,
        "operators": rows,
        "forward_estimate": forward_estimate(rows),
        "gemm_sweep": gemm_sweep(device, args.token_counts, args.reps, args.warmup),
    }


def ms(value):
    return "%.3f" % value


def intensity(value):
    return "%.3g" % value


def markdown_tables(report):
    peaks = report["peaks"]
    lines = [
        "**峰值。**",
        "",
        "| 项目 | 耗时 (ms) | 峰值 |",
        "|---|---:|---:|",
        "| 矩阵乘法 4096³，float32 | %s | %.2f TFLOPS |" % (ms(peaks["matmul_fp32_ms"]), peaks["matmul_fp32"] / 1e12),
        "| 矩阵乘法 4096³，TF32 | %s | %.2f TFLOPS |" % (ms(peaks["matmul_tf32_ms"]), peaks["matmul_tf32"] / 1e12),
    ]
    for key in ("sum", "copy", "add"):
        lines.append("| %s | %s | %.0f GB/s |" % (peaks[key + "_label"], ms(peaks[key + "_ms"]), peaks[key + "_gb_per_s"]))
    lines += [
        "",
        "Roofline 的访存上限按其中最快的“%s”计算，为 %.0f GB/s。" % (peaks["bandwidth_pattern"], peaks["bandwidth"] / 1e9),
        "",
        "**前向算子。**",
        "",
        "| 算子 | 数据类型 | kernel 数 | 计算量 (GFLOP) | 读写字节 (MB) | 算术强度 (FLOP/Byte) | 实测耗时 (ms) | 实测 (TFLOPS 或 GB/s) | 计算上限 (ms) | 访存上限 (ms) | 达到上限的比例 | 瓶颈 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    names = {"compute": "计算", "memory": "访存", "below_roofline": "屋顶下方"}
    for r in report["operators"]:
        rate = "%.2f TFLOPS" % r["tflops"] if r["group"] == "matmul" else "%.0f GB/s" % r["gb_per_s"]
        lines.append(
            "| %s | %s | %d | %.3g | %.1f | %s | %s | %s | %s | %s | %.0f%% | %s |"
            % (
                r["name"],
                r["dtype"],
                r["kernels"],
                r["flops"] / 1e9,
                r["bytes"] / 1e6,
                intensity(r["intensity"]),
                ms(r["ms"]),
                rate,
                ms(r["compute_ms"]),
                ms(r["memory_ms"]),
                r["pct_of_roofline"],
                names[r["bottleneck"]],
            )
        )
    lines += ["", "**线性层的 token 数扫描。**", "", "| token 数 | 形状 | 数据类型 | 耗时 (ms) | 实测 (TFLOPS) | 占同类型峰值 | 算术强度 (FLOP/Byte) |", "|---:|---|---|---:|---:|---:|---:|"]
    for r in report["gemm_sweep"]:
        peak = peaks[peak_key(r["dtype"])]
        lines.append(
            "| %d | %s | %s | %s | %.2f | %.0f%% | %s |"
            % (r["tokens"], r["shape"], r["dtype"], ms(r["ms"]), r["tflops"], 100 * r["tflops"] * 1e12 / peak, intensity(arithmetic_intensity(*linear_cost(r["tokens"], *map(int, r["shape"].split("→"))))))
        )
    parts = report["forward_estimate"]
    lines += ["", "**前向耗时的累加估计（TF32）。** 合计 %s ms。" % ms(parts["total_ms"]), "", "| 算子 | 次数 | 单次耗时 (ms) | 合计 (ms) |", "|---|---:|---:|---:|"]
    for name, count in FORWARD_COUNTS.items():
        single = next(r["ms"] for r in report["operators"] if r["name"] == name and in_tf32_forward(r))
        lines.append("| %s | %d | %s | %s |" % (name, count, ms(single), ms(parts["parts_ms"][name])))
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--token_counts", type=int, nargs="+", default=[256, 1024, 4096, 16384, 65536])
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", default=None, help="write the report to this JSON file")
    args = p.parse_args()
    report = run(args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(markdown_tables(report), flush=True)


if __name__ == "__main__":
    main()

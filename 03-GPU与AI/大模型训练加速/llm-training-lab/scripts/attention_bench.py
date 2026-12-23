"""Week 3: hand-written attention, PyTorch's fused attention and the Triton FlashAttention forward, alone and inside the model."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark import timed_step
from llm_training_lab.flash_attention import flash_attention_forward
from llm_training_lab.model import Llama, ModelConfig, eager_attention, sdpa_attention
from roofline import bench, kernel_count

TRITON_CONFIGS = [(64, 4), (128, 4), (128, 8), (256, 4), (256, 8)]


def make_qkv(cfg, device):
    batch, seq_len, head_dim = 32, cfg.max_seq_len, cfg.head_dim

    def split(heads):
        x = torch.randn(batch, seq_len, heads * head_dim, device=device)
        return x.view(batch, seq_len, heads, head_dim).transpose(1, 2)

    return split(cfg.n_heads), split(cfg.n_kv_heads), split(cfg.n_kv_heads)


def peak_extra_bytes(fn):
    """Peak memory allocated during one call, above the memory already in use."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def sdpa_with_backend(q, k, v, backend, dtype):
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    with sdpa_kernel(backend):
        return sdpa_attention(q, k, v).float()


def kernel_level(cfg, device, reps, warmup):
    q, k, v = make_qkv(cfg, device)
    reference = eager_attention(q.double(), k.double(), v.double())
    scale = reference.abs().max().item()

    variants = [
        ("手写注意力（模型原来的写法）", lambda: eager_attention(q, k, v)),
        ("SDPA，math 后端", lambda: sdpa_with_backend(q, k, v, SDPBackend.MATH, torch.float32)),
        ("SDPA，mem_efficient 后端", lambda: sdpa_with_backend(q, k, v, SDPBackend.EFFICIENT_ATTENTION, torch.float32)),
        ("SDPA，flash 后端（bf16）", lambda: sdpa_with_backend(q, k, v, SDPBackend.FLASH_ATTENTION, torch.bfloat16)),
        ("Triton，float32 逐位精确", lambda: flash_attention_forward(q, k, v, precision="ieee")),
    ]
    variants += [
        ("Triton，TF32，BLOCK_M={}，{} warps".format(block_m, warps), lambda b=block_m, w=warps: flash_attention_forward(q, k, v, block_m=b, num_warps=w))
        for block_m, warps in TRITON_CONFIGS
    ]

    rows = []
    for name, fn in variants:
        error = ((fn().float() - reference).abs().max() / scale).item()
        rows.append(
            {
                "name": name,
                "ms": bench(fn, device, reps, warmup),
                "kernels": kernel_count(fn),
                "peak_mb": peak_extra_bytes(fn) / 1e6,
                "relative_error": error,
            }
        )
    return rows


def time_forward(model, tokens, reps, warmup):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    with torch.no_grad():
        for _ in range(warmup + reps):
            start.record()
            model(tokens)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return statistics.median(times[warmup:])


def model_level(cfg, device, reps, warmup, steps):
    torch.manual_seed(0)
    tokens = torch.randint(0, cfg.vocab_size, (32, cfg.max_seq_len), device=device)
    rows = []
    for impl in ("eager", "sdpa", "triton"):
        model = Llama(ModelConfig(**{**cfg.__dict__, "attn_impl": impl})).to(device)
        model(tokens)
        row = {"impl": impl, "forward_ms": time_forward(model, tokens, reps, warmup)}
        if impl != "triton":
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            batch = [(tokens.cpu(), torch.randint(0, cfg.vocab_size, tokens.shape))]
            for _ in range(warmup):
                timed_step(model, optimizer, batch, 1.0)
            records = [timed_step(model, optimizer, batch, 1.0) for _ in range(steps)]
            phases = list(zip(*(record[3] for record in records)))
            row["step_ms"] = statistics.median(record[4] for record in records)
            row["phase_ms"] = {name: statistics.median(values) for name, values in zip(("data", "forward", "backward", "optimizer"), phases)}
        rows.append(row)
    return rows


def run(args):
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = ModelConfig()
    return {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_tf32": True,
        "shape": {"batch": 32, "query_heads": cfg.n_heads, "kv_heads": cfg.n_kv_heads, "seq_len": cfg.max_seq_len, "head_dim": cfg.head_dim},
        "reps": args.reps,
        "warmup": args.warmup,
        "kernel_level": kernel_level(cfg, device, args.reps, args.warmup),
        "model_level": model_level(cfg, device, args.reps, args.warmup, args.steps),
    }


def markdown(report):
    lines = ["**单独运行注意力（q、k、v 的形状与模型里相同，float32，矩阵乘法开 TF32）。**", ""]
    lines.append("| 实现 | 耗时 (ms) | kernel 数 | 临时显存 (MB) | 相对误差 |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in report["kernel_level"]:
        lines.append("| {} | {:.3f} | {} | {:.1f} | {:.2e} |".format(row["name"], row["ms"], row["kernels"], row["peak_mb"], row["relative_error"]))
    lines += ["", "**放进模型后的前向耗时和训练步耗时（TF32）。**", ""]
    lines.append("| 注意力实现 | 前向 (ms) | 训练步 (ms) | 前向阶段 (ms) | 反向阶段 (ms) |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in report["model_level"]:
        phase = row.get("phase_ms", {})
        lines.append(
            "| {} | {:.2f} | {} | {} | {} |".format(
                row["impl"],
                row["forward_ms"],
                "{:.2f}".format(row["step_ms"]) if "step_ms" in row else "未测",
                "{:.2f}".format(phase["forward"]) if phase else "未测",
                "{:.2f}".format(phase["backward"]) if phase else "未测",
            )
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device != "cuda":
        raise ValueError("the benchmark needs a CUDA device")

    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(markdown(report))


if __name__ == "__main__":
    main()

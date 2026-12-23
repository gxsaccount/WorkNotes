"""Week 6: fused AdamW, a fused RMSNorm and torch.compile: time, kernels, memory traffic and consistency with the references."""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from llm_training_lab.fused_ops import kernel_resources, rmsnorm_forward
from llm_training_lab.model import Llama, ModelConfig, RMSNorm
from llm_training_lab.train import clip_grad_norm_

WARMUP, STEPS = 5, 30
BANDWIDTH_BYTES_PER_S = 449e9
ADAMW = {"lr": 1e-3, "betas": (0.9, 0.95), "weight_decay": 0.1}
OPTIMIZERS = (("single_tensor", {"foreach": False}), ("foreach", {"foreach": True}), ("fused", {"fused": True}))
TRITON_CONFIGS = ((512, 1), (512, 2), (512, 4), (512, 8), (1024, 4), (4096, 1), (4096, 4))
KINDS = ("matmul", "attention", "fused", "elementwise", "copy", "softmax", "reduction", "other")


def classify(name):
    lowered = name.lower()
    if lowered.startswith("triton_"):
        return "fused"
    if lowered.startswith("fmha_"):
        return "attention"
    if "gemm" in lowered or "cutlass" in lowered or "matmul" in lowered:
        return "matmul"
    if "memcpy" in lowered or "memset" in lowered or "catarraybatchedcopy" in lowered:
        return "copy"
    if "elementwise_kernel" in lowered:
        return "elementwise"
    if "softmax" in lowered:
        return "softmax"
    if "reduce_kernel" in lowered or "norm" in lowered:
        return "reduction"
    return "other"


def gpu_breakdown(fn, reps):
    """Per call: GPU time and kernel count by kind, and the number and CPU time of kernel launches."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    ms, kernels, launches = defaultdict(float), defaultdict(float), [0, 0.0]
    for row in prof.key_averages():
        if row.device_type == DeviceType.CUDA:
            kind = classify(row.key)
            ms[kind] += row.self_device_time_total / (reps * 1000)
            kernels[kind] += row.count / reps
        elif row.key == "cudaLaunchKernel":
            launches = [row.count / reps, row.self_cpu_time_total / (reps * 1000)]
    return {
        "ms": {kind: ms.get(kind, 0.0) for kind in KINDS},
        "kernels": {kind: kernels.get(kind, 0.0) for kind in KINDS},
        "total_ms": sum(ms.values()),
        "total_kernels": sum(kernels.values()),
        "launches": launches[0],
        "launch_cpu_ms": launches[1],
    }


def top_kernels(fn, reps):
    """The five kernel names that run most often per call, with their count."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    counts = Counter(row.key for row in prof.key_averages() if row.device_type == DeviceType.CUDA for _ in range(row.count))
    return [[name[:100], round(count / reps, 1)] for name, count in counts.most_common(5)]


def gpu_ms(fn, steps, calls=1):
    """Median GPU time of one call, measured with CUDA events."""
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(steps):
        start.record()
        for _ in range(calls):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / calls)
    return statistics.median(times)


def wall_ms(fn, steps):
    """Median wall time of one call, from before the call to after the GPU has finished."""
    times = []
    for _ in range(steps):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def adamw_reference(param, grad, exp_avg, exp_avg_sq, step):
    """AdamW in float64, written out from the definition."""
    p, g = param.double(), grad.double()
    beta1, beta2 = ADAMW["betas"]
    lr, weight_decay = ADAMW["lr"], ADAMW["weight_decay"]
    exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    bias1, bias2 = 1 - beta1 ** step, 1 - beta2 ** step
    denom = (exp_avg_sq / bias2).sqrt().add_(1e-8)
    new_p = p.mul(1 - lr * weight_decay).addcdiv_(exp_avg, denom, value=-lr / bias1)
    param.copy_(new_p)


def relative_diff(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


def optimizer_consistency(params, grads, steps):
    """Largest relative difference per tensor after `steps` updates with the same gradients, against the float64 definition."""
    initial = [p.detach().clone() for p in params]
    expected = [p.clone() for p in initial]
    states = [(torch.zeros_like(p, dtype=torch.float64), torch.zeros_like(p, dtype=torch.float64)) for p in params]
    for step in range(1, steps + 1):
        for i, g in enumerate(grads):
            adamw_reference(expected[i], g, *states[i], step)
    result = {}
    for name, kwargs in OPTIMIZERS:
        with torch.no_grad():
            for p, start in zip(params, initial):
                p.copy_(start)
        for p in params:
            p.grad = None
        optimizer = torch.optim.AdamW(params, **ADAMW, **kwargs)
        for _ in range(steps):
            for p, g in zip(params, grads):
                p.grad = g
            optimizer.step()
        result[name] = max(relative_diff(p.detach().double(), ref) for p, ref in zip(params, expected))
    return result


def optimizer_section(device, args):
    torch.manual_seed(0)
    model = Llama(ModelConfig()).to(device)
    params = list(model.parameters())
    tokens = torch.randint(0, model.cfg.vocab_size, (32, model.cfg.max_seq_len), device=device)
    targets = torch.randint(0, model.cfg.vocab_size, tokens.shape, device=device)
    model(tokens, targets)[1].backward()
    grads = [p.grad.clone() for p in params]
    count = sum(p.numel() for p in params)
    section = {"parameters": count, "tensors": len(params), "bytes_one_pass": 28 * count}

    def restore():
        with torch.no_grad():
            for p, g in zip(params, grads):
                p.grad = g.clone()
    for name, kwargs in OPTIMIZERS:
        restore()
        optimizer = torch.optim.AdamW(params, **ADAMW, **kwargs)
        item = {"gpu_ms": gpu_ms(optimizer.step, args.steps), "wall_ms": wall_ms(optimizer.step, args.steps)}
        item.update(gpu_breakdown(optimizer.step, 5))
        item["bytes_from_time"] = item["gpu_ms"] / 1000 * BANDWIDTH_BYTES_PER_S
        section[name] = item
    loop = lambda: clip_grad_norm_(params, 1.0)
    foreach = lambda: torch.nn.utils.clip_grad_norm_(params, 1.0)
    section["grad_clip"] = {
        "loop": {"gpu_ms": gpu_ms(loop, args.steps), **gpu_breakdown(loop, 5)},
        "foreach": {"gpu_ms": gpu_ms(foreach, args.steps), **gpu_breakdown(foreach, 5)},
    }
    section["consistency_after_steps"] = optimizer_consistency(params, grads, args.consistency_steps)
    return section


def rmsnorm_section(device, args):
    torch.manual_seed(0)
    dim = 512
    norm = RMSNorm(dim).to(device)
    x = torch.randn(32, 256, dim, device=device)
    bytes_moved = x.numel() * 4 * 3
    section = {"bytes_one_pass": bytes_moved, "variants": []}

    start = time.perf_counter()
    compiled = torch.compile(norm)
    compiled(x)
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - start

    variants = [("eager", {}, lambda: norm(x)), ("torch.compile", {"compile_s": compile_s}, lambda: compiled(x))]
    for block_size, num_warps in TRITON_CONFIGS:
        variants.append(("triton", {"block_size": block_size, "num_warps": num_warps}, lambda b=block_size, w=num_warps: rmsnorm_forward(x, norm.weight, norm.eps, num_warps=w, block_size=b)[0]))
    for name, extra, fn in variants:
        item = {"name": name, **extra}
        item.update(gpu_breakdown(fn, 20))
        item["gpu_ms"] = gpu_ms(fn, args.steps, calls=10)
        if name == "triton":
            _, kernel = rmsnorm_forward(x, norm.weight, norm.eps, num_warps=extra["num_warps"], block_size=extra["block_size"])
            item.update(kernel_resources(kernel))
        section["variants"].append(item)
    return section


def timed_step(model, optimizer, tokens, targets, grad_clip):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    optimizer.zero_grad(set_to_none=True)
    events[0].record()
    loss = model(tokens, targets)[1]
    events[1].record()
    loss.backward()
    events[2].record()
    clip_grad_norm_(model.parameters(), grad_clip)
    events[3].record()
    optimizer.step()
    events[4].record()
    events[4].synchronize()
    return loss.item(), [events[i].elapsed_time(events[i + 1]) for i in range(4)]


def make_model(impl, device):
    torch.manual_seed(0)
    return Llama(ModelConfig(attn_impl=impl)).to(device)


def make_optimizer(model, fused):
    if fused:
        return torch.optim.AdamW(model.parameters(), **ADAMW, fused=True)
    return torch.optim.AdamW(model.parameters(), **ADAMW)


def loss_and_grads(model, tokens, targets):
    model.zero_grad(set_to_none=True)
    loss = model(tokens, targets)[1]
    loss.backward()
    return loss.item(), [p.grad.clone() for p in model.parameters()]


def model_section(device, args):
    torch.backends.cuda.matmul.allow_tf32 = True
    tokens = torch.randint(0, 256, (args.batch, args.seq_len), device=device)
    targets = torch.randint(0, 256, tokens.shape, device=device)
    references = {impl: loss_and_grads(make_model(impl, device), tokens, targets) for impl in ("eager", "sdpa")}
    section = {"variants": []}
    for name, impl, compiled, fused in args.variants:
        model = make_model(impl, device)
        if compiled:
            model = torch.compile(model)
        optimizer = make_optimizer(model, fused)
        initial_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        start = time.perf_counter()
        timed_step(model, optimizer, tokens, targets, 1.0)
        first_s = time.perf_counter() - start
        for _ in range(WARMUP):
            timed_step(model, optimizer, tokens, targets, 1.0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        records = [timed_step(model, optimizer, tokens, targets, 1.0) for _ in range(args.steps)]
        phases = list(zip(*(record[1] for record in records)))

        def full_step():
            timed_step(model, optimizer, tokens, targets, 1.0)

        item = {
            "name": name,
            "attention": impl,
            "compiled": compiled,
            "fused_adamw": fused,
            "first_step_s": first_s,
            "phase_ms": {key: statistics.median(values) for key, values in zip(("forward", "backward", "grad_clip", "optimizer"), phases)},
            "peak_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        }
        item["step_ms"] = sum(item["phase_ms"].values())
        item["tokens_per_s"] = tokens.numel() / (item["step_ms"] / 1000)
        item.update(gpu_breakdown(full_step, 5))
        item["top_kernels"] = top_kernels(full_step, 5)
        model.load_state_dict(initial_state)
        loss, grads = loss_and_grads(model, tokens, targets)
        ref_loss, ref_grads = references[impl]
        item["loss_rel_diff"] = abs(loss - ref_loss) / abs(ref_loss)
        item["grad_rel_diff"] = max(relative_diff(g, r) for g, r in zip(grads, ref_grads))
        section["variants"].append(item)
        print("done", name, round(item["step_ms"], 1), "ms", flush=True)
    return section


VARIANTS = (
    ("eager", "eager", False, False),
    ("eager + fused AdamW", "eager", False, True),
    ("torch.compile", "eager", True, False),
    ("torch.compile + fused AdamW", "eager", True, True),
    ("SDPA + fused AdamW", "sdpa", False, True),
    ("torch.compile + SDPA + fused AdamW", "sdpa", True, True),
)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.variants = [variant for variant in VARIANTS if not args.optimizers_only or not variant[2]]
    args.seq_len = args.seq_len or ModelConfig().max_seq_len
    args.batch = args.batch or 32
    torch.manual_seed(0)
    report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "steps": args.steps, "batch": args.batch, "seq_len": args.seq_len}
    report["optimizer"] = optimizer_section(device, args)
    print("done optimizer section", flush=True)
    report["rmsnorm"] = rmsnorm_section(device, args)
    print("done rmsnorm section", flush=True)
    if not args.optimizers_only:
        report["model"] = model_section(device, args)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(markdown(report))


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def markdown(report):
    lines = ["# 第 6 周测量结果", ""]
    opt = report["optimizer"]
    lines += ["## AdamW 的三种实现", "", f"参数 {opt['parameters'] / 1e6:.1f} M，{opt['tensors']} 个张量。每个参数读 16 字节、写 12 字节，一次读写共 {opt['bytes_one_pass'] / 1e9:.2f} GB。", "", "| 实现 | GPU 时间 (ms) | 墙钟时间 (ms) | 每步 kernel 数 | 发出 kernel 的 CPU 时间 (ms) | 按带宽反推的读写字节 (GB) | 与 float64 定义的最大相对差 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, _ in OPTIMIZERS:
        item = opt[name]
        lines.append(f"| {name} | {fmt(item['gpu_ms'], 3)} | {fmt(item['wall_ms'], 3)} | {item['total_kernels']:.0f} | {fmt(item['launch_cpu_ms'], 3)} | {fmt(item['bytes_from_time'] / 1e9)} | {opt['consistency_after_steps'][name]:.2e} |")
    clip = opt["grad_clip"]
    lines += ["", "梯度裁剪：", "", "| 实现 | GPU 时间 (ms) | 每步 kernel 数 | 发出 kernel 的 CPU 时间 (ms) |", "|---|---:|---:|---:|"]
    for name, label in (("loop", "逐个张量求范数（train.py）"), ("foreach", "torch.nn.utils.clip_grad_norm_")):
        lines.append(f"| {label} | {clip[name]['gpu_ms']:.3f} | {clip[name]['total_kernels']:.0f} | {clip[name]['launch_cpu_ms']:.3f} |")
    norm = report["rmsnorm"]
    lines += ["## RMSNorm 前向：输入 32 × 256 × 512", "", f"只读写一遍需要移动 {norm['bytes_one_pass'] / 1e6:.1f} MB。", "", "| 实现 | BLOCK | 线程块 | 每线程寄存器 | 溢出 | kernel 数 | GPU 时间 (ms) | 每秒 GB |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in norm["variants"]:
        lines.append(f"| {item['name']} | {item.get('block_size', '-')} | {item.get('num_warps', '-') or '-'} | {fmt(item.get('registers_per_thread'), 0)} | {fmt(item.get('spills'), 0)} | {item['total_kernels']:.1f} | {item['gpu_ms']:.4f} | {norm['bytes_one_pass'] / item['gpu_ms'] / 1e6:.0f} |")
    if "model" in report:
        lines += ["", "## 整个训练步", "", "| 配置 | 首次运行 (s) | 训练步 (ms) | 前向 | 反向 | 梯度裁剪 | 优化器 | 每秒 token 数 | 峰值显存 (GB) | 每步 kernel 数 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for item in report["model"]["variants"]:
            phase = item["phase_ms"]
            lines.append(f"| {item['name']} | {item['first_step_s']:.1f} | {item['step_ms']:.1f} | {phase['forward']:.1f} | {phase['backward']:.1f} | {phase['grad_clip']:.2f} | {phase['optimizer']:.2f} | {item['tokens_per_s']:.0f} | {item['peak_gb']:.2f} | {item['total_kernels']:.0f} |")
        lines += ["", "每个训练步里各类 kernel 的 GPU 时间 (ms)：", "", "| 配置 | " + " | ".join(KINDS) + " | 合计 |", "|---|" + "---:|" * (len(KINDS) + 1)]
        for item in report["model"]["variants"]:
            lines.append(f"| {item['name']} | " + " | ".join(fmt(item["ms"][kind]) for kind in KINDS) + f" | {item['total_ms']:.1f} |")
        lines += ["", "每个训练步里各类 kernel 的数量：", "", "| 配置 | " + " | ".join(KINDS) + " | 合计 |", "|---|" + "---:|" * (len(KINDS) + 1)]
        for item in report["model"]["variants"]:
            lines.append(f"| {item['name']} | " + " | ".join(f"{item['kernels'][kind]:.0f}" for kind in KINDS) + f" | {item['total_kernels']:.0f} |")
        lines += ["", "训练若干步后恢复初始权重，与相同注意力实现的 eager 模型相比：", "", "| 配置 | loss 的相对差 | 梯度的最大相对差 |", "|---|---:|---:|"]
        for item in report["model"]["variants"]:
            lines.append(f"| {item['name']} | {item['loss_rel_diff']:.2e} | {item['grad_rel_diff']:.2e} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--consistency-steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--optimizers-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

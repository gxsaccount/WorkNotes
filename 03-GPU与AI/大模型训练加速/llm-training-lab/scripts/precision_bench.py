"""Week 7: float32, bfloat16 and float16 training, and a software emulation of float8 quantization. This GPU has no float8 hardware,
so the float8 part measures rounding error only, never speed."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from fusion_bench import gpu_breakdown
from llm_training_lab.data import get_batch, load_tokens, split_tokens
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.quantization import (
    FLOAT8_FORMATS,
    amax_scale,
    expand_block_scale,
    expand_group_scale,
    fake_quantize,
    quantization_stats,
    token_group_scale,
    weight_block_scale,
)
from llm_training_lab.train import clip_grad_norm_, lr_at

PRECISIONS = (("float32", None), ("bfloat16", torch.bfloat16), ("float16", torch.float16))
LR, MIN_LR, WEIGHT_DECAY, GRAD_CLIP = 3e-3, 3e-4, 0.1, 1.0
WINDOW = 20
FORMATS = (("float32", torch.float32), ("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float8 e4m3", FLOAT8_FORMATS["e4m3"]), ("float8 e5m2", FLOAT8_FORMATS["e5m2"]))
DELAYED = ("当前步的最大绝对值", "上一步的最大绝对值", "前 4 步的最大绝对值的平均值", "前 4 步的平均值，缩放系数减半")


def autocast(dtype):
    return torch.autocast("cuda", dtype=dtype or torch.bfloat16, enabled=dtype is not None)


def train_step(model, optimizer, scaler, x, y, dtype):
    optimizer.zero_grad(set_to_none=True)
    with autocast(dtype):
        loss = model(x, y)[1]
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    grad_norm = clip_grad_norm_(model.parameters(), GRAD_CLIP)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
        scaler.update()
    return loss.item(), grad_norm.item()


def make_run():
    torch.manual_seed(0)
    model = Llama(ModelConfig()).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY)
    return model, optimizer


def evaluate(model, batches, dtype):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches:
            with autocast(dtype):
                total += model(x, y)[1].item()
    model.train()
    return total / len(batches)


def means(values, window):
    return [sum(values[i : i + window]) / len(values[i : i + window]) for i in range(0, len(values), window)]


def training_section(batches, val_batches, args):
    section = {}
    for name, dtype in PRECISIONS:
        model, optimizer = make_run()
        scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
        x, y = batches[0]
        for _ in range(5):
            train_step(model, optimizer, scaler, x, y, dtype)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.timed_steps):
            train_step(model, optimizer, scaler, x, y, dtype)
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - start) / args.timed_steps * 1000

        torch.cuda.reset_peak_memory_stats()
        losses, norms, scales = [], [], []
        for step, (x, y) in enumerate(batches):
            lr = lr_at(step, args.warmup, len(batches), LR, MIN_LR)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss, norm = train_step(model, optimizer, scaler, x, y, dtype)
            losses.append(loss)
            norms.append(norm)
            if scaler is not None:
                scales.append(scaler.get_scale())
        skipped = sum(b < a for a, b in zip(scales, scales[1:]))
        section[name] = {
            "step_ms": step_ms,
            "tokens_per_s": x.numel() / (step_ms / 1000),
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "loss_windows": means(losses, WINDOW),
            "final_loss": sum(losses[-WINDOW:]) / WINDOW,
            "val_loss": evaluate(model, val_batches, dtype),
            "grad_norm_median": statistics.median(norms[-WINDOW:]),
            "grad_norm_max": max(norms),
            "skipped_steps": skipped,
            "loss_scale": scales[-1] if scales else None,
        }
        print("done", name, flush=True)
    return section


def kernel_section(batch):
    """GPU time per kind of kernel in one training step, for eager and torch.compile in float32 and bfloat16."""
    x, y = batch
    rows = []
    for compiled in (False, True):
        model, optimizer = make_run()
        if compiled:
            model = torch.compile(model)
        for name, dtype in PRECISIONS[:2]:

            def step():
                optimizer.zero_grad(set_to_none=True)
                with autocast(dtype):
                    loss = model(x, y)[1]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            for _ in range(7):
                step()
            breakdown = gpu_breakdown(step, 10)
            rows.append({"compiled": compiled, "precision": name, "kernels": breakdown["total_kernels"], "total_ms": breakdown["total_ms"], "ms": breakdown["ms"]})
            print("done kernel time", compiled, name, flush=True)
    return rows


def format_section():
    rows = []
    for name, dtype in FORMATS:
        info = torch.finfo(dtype)
        rows.append(
            {
                "name": name,
                "bits": torch.finfo(dtype).bits,
                "fraction_bits": round(-torch.log2(torch.tensor(info.eps)).item()),
                "max": info.max,
                "min_normal": info.tiny,
                "min_subnormal": info.tiny / 2 ** round(-torch.log2(torch.tensor(info.eps)).item()),
            }
        )
    return rows


def capture(batches, steps, warmup):
    """Trains in float32 for `steps` steps and keeps, per step, the input of one feed-forward block and the gradient of its first weight."""
    model, optimizer = make_run()
    captured = {}
    handle = model.layers[3].feed_forward.register_forward_pre_hook(lambda module, args: captured.__setitem__("activation", args[0].detach().clone()))
    kept = {"activation": [], "gradient": []}
    for step, (x, y) in enumerate(batches[:steps]):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, len(batches), warmup, LR, MIN_LR)
        train_step(model, optimizer, None, x, y, None)
        kept["activation"].append(captured["activation"])
        kept["gradient"].append(model.layers[3].feed_forward.w1.weight.grad.detach().clone())
    handle.remove()
    return model, kept


def tensor_section(model, kept):
    tensors = {
        "权重": model.layers[3].feed_forward.w1.weight.detach(),
        "中间结果": kept["activation"][-1],
        "权重梯度": kept["gradient"][-1],
        "词嵌入梯度": model.tok_embeddings.weight.grad.detach(),
    }
    rows = []
    for name, tensor in tensors.items():
        e4m3 = FLOAT8_FORMATS["e4m3"]
        grouped = expand_block_scale(weight_block_scale(tensor, e4m3), 128) if tensor.dim() == 2 else expand_group_scale(token_group_scale(tensor, e4m3), 128)
        for format_name, dtype in FORMATS[1:]:
            scalings = [("不缩放", None)] if "float8" not in format_name else [("不缩放", None), ("每个张量一个缩放系数", amax_scale(tensor, dtype)), ("分块缩放", grouped)]
            for scaling, scale in scalings:
                rows.append({"tensor": name, "format": format_name, "scaling": scaling, "amax": tensor.abs().max().item(), **quantization_stats(tensor, dtype, scale)})
    return rows


def matmul_section(model, kept):
    torch.backends.cuda.matmul.allow_tf32 = False
    x, w = kept["activation"][-1].reshape(-1, model.cfg.dim), model.layers[3].feed_forward.w1.weight.detach()
    reference = x.double() @ w.double().t()

    def error(y):
        return ((y.double() - reference).norm() / reference.norm()).item()

    e4m3 = FLOAT8_FORMATS["e4m3"]
    variants = {
        "float32": (torch.float32, torch.float32),
        "bfloat16": (torch.bfloat16, torch.bfloat16),
        "float16": (torch.float16, torch.float16),
        "float8 e4m3，每个张量一个缩放系数": None,
        "float8 e5m2，每个张量一个缩放系数": None,
        "float8 e4m3，分块缩放": None,
    }
    rows = []
    for name, dtypes in variants.items():
        if dtypes:
            q = (fake_quantize(x, dtypes[0]), fake_quantize(w, dtypes[1]))
        elif "e5m2" in name:
            q = (fake_quantize(x, FLOAT8_FORMATS["e5m2"], amax_scale(x, FLOAT8_FORMATS["e5m2"])), fake_quantize(w, FLOAT8_FORMATS["e5m2"], amax_scale(w, FLOAT8_FORMATS["e5m2"])))
        elif "分块" in name:
            q = (fake_quantize(x, e4m3, expand_group_scale(token_group_scale(x, e4m3), 128)), fake_quantize(w, e4m3, expand_block_scale(weight_block_scale(w, e4m3), 128)))
        else:
            q = (fake_quantize(x, e4m3, amax_scale(x, e4m3)), fake_quantize(w, e4m3, amax_scale(w, e4m3)))
        rows.append({"variant": name, "relative_error": error(q[0] @ q[1].t())})
    torch.backends.cuda.matmul.allow_tf32 = True
    return rows


def delayed_scaling_section(kept):
    """Scales the tensors of each step with a scale computed from other steps, as delayed scaling does during real training."""
    largest = torch.finfo(FLOAT8_FORMATS["e4m3"]).max
    section = {}
    for name, tensors in kept.items():
        amax = [t.abs().max().item() for t in tensors]
        scales = {
            DELAYED[0]: [largest / a for a in amax],
            DELAYED[1]: [None] + [largest / a for a in amax[:-1]],
            DELAYED[2]: [None] * 4 + [largest / (sum(amax[i - 4 : i]) / 4) for i in range(4, len(amax))],
            DELAYED[3]: [None] * 4 + [0.5 * largest / (sum(amax[i - 4 : i]) / 4) for i in range(4, len(amax))],
        }
        section[name] = {"amax_min": min(amax), "amax_max": max(amax), "strategies": {}}
        for strategy, per_step in scales.items():
            stats = [quantization_stats(t, FLOAT8_FORMATS["e4m3"], s) for t, s in zip(tensors, per_step) if s is not None]
            section[name]["strategies"][strategy] = {
                "steps": len(stats),
                "steps_with_overflow": sum(s["overflow_share"] > 0 for s in stats),
                "max_overflow_share": max(s["overflow_share"] for s in stats),
                "mean_relative_error": sum(s["relative_error"] for s in stats) / len(stats),
            }
    return section


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    train_tokens, val_tokens = split_tokens(load_tokens(args.data))
    generator = torch.Generator().manual_seed(1)
    batches = [(x.cuda(), y.cuda()) for x, y in (get_batch(train_tokens, args.batch, args.seq_len, generator) for _ in range(args.steps))]
    val_batches = [(x.cuda(), y.cuda()) for x, y in (get_batch(val_tokens, args.batch, args.seq_len, generator) for _ in range(10))]
    report = {"steps": args.steps, "batch": args.batch, "seq_len": args.seq_len, "float8_hardware": False}
    report["formats"] = format_section()
    report["training"] = training_section(batches, val_batches, args)
    report["kernel_time"] = kernel_section(batches[0])
    model, kept = capture(batches, args.delayed_steps, args.warmup)
    report["tensors"] = tensor_section(model, kept)
    report["matmul"] = matmul_section(model, kept)
    report["delayed_scaling"] = delayed_scaling_section(kept)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(markdown(report))


def exponent(value):
    return "2^{:.1f}".format(torch.log2(torch.tensor(float(value))).item())


def markdown(report):
    lines = ["# 第 7 周测量结果", "", "## 数值格式", "", "| 格式 | 位数 | 尾数位数 | 最大值 | 最小正规数 | 最小非正规数 |", "|---|---:|---:|---:|---:|---:|"]
    for row in report["formats"]:
        lines.append(f"| {row['name']} | {row['bits']} | {row['fraction_bits']} | {row['max']:g} | {exponent(row['min_normal'])} | {exponent(row['min_subnormal'])} |")
    lines += ["", f"## 训练 {report['steps']} 步：batch {report['batch']}，序列长度 {report['seq_len']}", "", "| 精度 | 训练步 (ms) | 每秒 token 数 | 峰值显存 (GB) | 最后 20 步的训练损失 | 验证损失 | 最后 20 步的梯度范数（中位数） | 跳过的步数 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, _ in PRECISIONS:
        row = report["training"][name]
        lines.append(f"| {name} | {row['step_ms']:.1f} | {row['tokens_per_s']:.0f} | {row['peak_gb']:.2f} | {row['final_loss']:.4f} | {row['val_loss']:.4f} | {row['grad_norm_median']:.4f} | {row['skipped_steps']} |")
    lines += ["", "每 20 步的平均训练损失：", "", "| 精度 | " + " | ".join(f"{i * WINDOW + 1}~{(i + 1) * WINDOW}" for i in range(len(report['training']['float32']['loss_windows']))) + " |", "|---|" + "---:|" * len(report["training"]["float32"]["loss_windows"])]
    for name, _ in PRECISIONS:
        lines.append(f"| {name} | " + " | ".join(f"{v:.4f}" for v in report["training"][name]["loss_windows"]) + " |")
    lines += ["", "## 一个训练步里各类 kernel 的 GPU 时间", "", "| 实现 | 精度 | kernel 数 | 合计 (ms) | matmul (ms) | 融合 kernel (ms) | 逐元素运算 (ms) | 复制和类型转换 (ms) | 其他 (ms) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["kernel_time"]:
        ms = row["ms"]
        rest = ms["softmax"] + ms["reduction"] + ms["attention"] + ms["other"]
        lines.append(f"| {'torch.compile' if row['compiled'] else 'eager'} | {row['precision']} | {row['kernels']:.0f} | {row['total_ms']:.1f} | {ms['matmul']:.1f} | {ms['fused']:.1f} | {ms['elementwise']:.1f} | {ms['copy']:.1f} | {rest:.1f} |")
    lines += ["", "## 把训练中的张量舍入到低精度格式", "", "相对误差是舍入前后的差的范数除以原张量的范数。溢出的值记为 0。", "", "| 张量 | 格式 | 缩放方式 | 最大绝对值 | 相对误差 | 溢出的比例 | 被舍入成 0 的比例 |", "|---|---|---|---:|---:|---:|---:|"]
    for row in report["tensors"]:
        lines.append(f"| {row['tensor']} | {row['format']} | {row['scaling']} | {row['amax']:.3g} | {row['relative_error']:.2e} | {row['overflow_share']:.2e} | {row['zeroed_share']:.2e} |")
    lines += ["", "## 模拟一个低精度的线性层", "", "输入和权重先舍入到目标格式，再用 float32 相乘，与 float64 的结果比较。只比较误差，不代表性能。", "", "| 格式与缩放方式 | 输出的相对误差 |", "|---|---:|"]
    for row in report["matmul"]:
        lines.append(f"| {row['variant']} | {row['relative_error']:.2e} |")
    lines += ["", "## 延迟缩放（float8 e4m3，每个张量一个缩放系数）", ""]
    for name, row in report["delayed_scaling"].items():
        lines += [f"**{name}**：最大绝对值在 {row['amax_min']:.3g} 到 {row['amax_max']:.3g} 之间。", "", "| 缩放系数的来源 | 计算的步数 | 出现溢出的步数 | 单步最大的溢出比例 | 平均相对误差 |", "|---|---:|---:|---:|---:|"]
        for strategy in DELAYED:
            s = row["strategies"][strategy]
            lines.append(f"| {strategy} | {s['steps']} | {s['steps_with_overflow']} | {s['max_overflow_share']:.2e} | {s['mean_relative_error']:.2e} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed-steps", type=int, default=30)
    parser.add_argument("--delayed-steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

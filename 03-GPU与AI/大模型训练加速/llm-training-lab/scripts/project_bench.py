"""Week 17: the final project. The baseline, each optimisation on its own and all of them together, timed in one run so that the rows
are comparable, then the same 200 steps for the baseline and the final configuration to check that the loss is unchanged."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from llm_training_lab.data import get_batch, load_tokens, split_tokens
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.perf import flops_per_token, mfu, peak_flops
from llm_training_lab.train import clip_grad_norm_, lr_at

LR, MIN_LR, WEIGHT_DECAY, GRAD_CLIP = 3e-3, 3e-4, 0.1, 1.0
WINDOW = 20
WARMUP, TIMED_STEPS, PROFILED_STEPS = 10, 50, 5
PHASES = ("forward", "backward", "grad_clip", "optimizer")
# name, torch.compile, bfloat16 autocast, fused AdamW, recomputation
VARIANTS = (
    ("baseline", False, False, False, "none"),
    ("fused AdamW", False, False, True, "none"),
    ("bfloat16", False, True, False, "none"),
    ("torch.compile", True, False, False, "none"),
    ("all", True, True, True, "none"),
    ("all + full recomputation", True, True, True, "full"),
)
BASELINE, SINGLES, FINAL = VARIANTS[0][0], [variant[0] for variant in VARIANTS[1:4]], VARIANTS[4][0]
VARIANT_NAMES = tuple(variant[0] for variant in VARIANTS)
KINDS = ("matmul", "attention", "fused", "elementwise", "copy", "softmax", "reduction", "other")


def autocast(device, bfloat16):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=bfloat16)


def train_step(model, optimizer, x, y, bfloat16):
    """One training step. Returns the loss, the gradient norm and, on the GPU, the GPU time of its four phases in milliseconds."""
    device = x.device
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if device.type == "cuda" else None
    optimizer.zero_grad(set_to_none=True)
    if events:
        events[0].record()
    with autocast(device, bfloat16):
        loss = model(x, y)[1]
    if events:
        events[1].record()
    loss.backward()
    if events:
        events[2].record()
    grad_norm = clip_grad_norm_(model.parameters(), GRAD_CLIP)
    if events:
        events[3].record()
    optimizer.step()
    if events:
        events[4].record()
        events[4].synchronize()
    phases = [events[i].elapsed_time(events[i + 1]) for i in range(4)] if events else None
    return loss.item(), grad_norm.item(), phases


def make(variant, device, lr=LR):
    torch.manual_seed(0)
    _, compiled, _, fused, recompute = variant
    model = Llama(ModelConfig(recompute=recompute)).to(device)
    if compiled:
        model = torch.compile(model)
    options = {"fused": True} if fused and device.type == "cuda" else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=WEIGHT_DECAY, **options)
    return model, optimizer


def loss_and_grads(model, x, y, bfloat16):
    model.zero_grad(set_to_none=True)
    with autocast(x.device, bfloat16):
        loss = model(x, y)[1]
    loss.backward()
    return loss.item(), [p.grad.clone() for p in model.parameters()]


def relative_diff(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def underlying(model):
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def speed_section(x, y, device):
    torch.backends.cuda.matmul.allow_tf32 = True
    tokens = x.numel()
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 0
    # The dense peak of the MIG slice. Bfloat16 tensor cores run at twice the TF32 rate.
    tf32_peak = peak_flops(name, sms, True)
    peaks = {False: tf32_peak, True: 2 * tf32_peak if tf32_peak else None}
    section = {"peak_flops": {"float32": peaks[False], "bfloat16": peaks[True]}, "variants": {}}
    for variant in VARIANTS:
        bfloat16 = variant[2]
        model, optimizer = make(variant, device)
        start = time.perf_counter()
        train_step(model, optimizer, x, y, bfloat16)
        first_step_s = time.perf_counter() - start
        for _ in range(WARMUP):
            train_step(model, optimizer, x, y, bfloat16)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        records = [train_step(model, optimizer, x, y, bfloat16) for _ in range(TIMED_STEPS)]
        phase_ms = [statistics.median(values) for values in zip(*(record[2] for record in records))] if device.type == "cuda" else None
        step_ms = sum(phase_ms) if phase_ms else None
        item = {
            "bfloat16": bfloat16,
            "compiled": variant[1],
            "fused_adamw": variant[3],
            "recompute": variant[4],
            "first_step_s": first_step_s,
            "phase_ms": dict(zip(PHASES, phase_ms)) if phase_ms else None,
            "step_ms": step_ms,
            "tokens_per_s": tokens / (step_ms / 1000) if step_ms else None,
            "mfu": mfu(flops_per_token(model, seq_len_of(x)) * tokens, step_ms / 1000, peaks[bfloat16]) if step_ms and peaks[bfloat16] else None,
            "peak_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
        }
        if device.type == "cuda":
            from fusion_bench import gpu_breakdown  # imports triton, which is not installed on the Mac

            def step():
                train_step(model, optimizer, x, y, bfloat16)

            item.update(gpu_breakdown(step, PROFILED_STEPS))
        # Same weights for the reference and for this configuration: the model has already taken WARMUP + TIMED_STEPS + 1 steps.
        reference = Llama(ModelConfig()).to(device)
        reference.load_state_dict(underlying(model).state_dict())
        ref_loss, ref_grads = loss_and_grads(reference, x, y, False)
        loss, grads = loss_and_grads(model, x, y, bfloat16)
        item["loss_rel_diff"] = abs(loss - ref_loss) / abs(ref_loss)
        diffs = {name: relative_diff(grad, ref) for (name, _), grad, ref in zip(reference.named_parameters(), grads, ref_grads)}
        item["grad_rel_diff"] = max(diffs.values())
        item["grad_rel_diff_median"] = statistics.median(diffs.values())
        worst = max(diffs, key=diffs.get)
        item["worst_grad_tensor"] = worst
        item["worst_grad_norm"] = dict(reference.named_parameters())[worest if False else worst].grad.norm().item()
        section["variants"][variant[0]] = item
        del model, optimizer, reference
        print("done", variant[0], step_ms, flush=True)
    return section


def seq_len_of(x):
    return x.shape[1]


def gain_analysis(variants):
    """How the single gains combine: as a product of speedups, and as a sum of the milliseconds each one takes out of the step."""
    base = variants[BASELINE]
    base_ms = base["step_ms"]
    single_speedup = {name: base_ms / variants[name]["step_ms"] for name in SINGLES}
    predicted = 1.0
    for speedup in single_speedup.values():
        predicted *= speedup
    result = {
        "single_speedup": single_speedup,
        "speedup_predicted": predicted,
        "speedup_measured": base_ms / variants[FINAL]["step_ms"],
    }
    if "ms" in base:
        kinds = list(base["ms"])
        removed = {kind: max(base["ms"][kind] - variants[name]["ms"].get(kind, 0.0) for name in SINGLES) for kind in kinds}
        predicted_by_kind = {kind: base["ms"][kind] - removed[kind] for kind in kinds}
        result["ms_predicted_by_kind"] = sum(predicted_by_kind.values())
        result["ms_measured"] = sum(variants[FINAL]["ms"].values())
        # torch.compile moves work into new fused kernels, which the baseline does not have and the sum above leaves out.
        result["fused_kernels_created_ms"] = variants[FINAL]["ms"].get("fused", 0.0)
        result["ms_predicted_with_fused"] = result["ms_predicted_by_kind"] + result["fused_kernels_created_ms"]
        result["kinds"] = {kind: {"baseline_ms": base["ms"][kind], "final_ms": variants[FINAL]["ms"][kind], "largest_saving_ms": removed[kind]} for kind in kinds}
    return result


def means(values, window):
    return [sum(values[i : i + window]) / len(values[i : i + window]) for i in range(0, len(values), window)]


def evaluate(model, batches, bfloat16):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches:
            with autocast(x.device, bfloat16):
                total += model(x, y)[1].item()
    model.train()
    return total / len(batches)


def training_section(batches, val_batches, device, warmup):
    """The same batches for the baseline and the final configuration, from the same initial weights."""
    section = {}
    for name in (BASELINE, FINAL):
        variant = [variant for variant in VARIANTS if variant[0] == name][0]
        model, optimizer = make(variant, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        losses, norms = [], []
        for step, (x, y) in enumerate(batches):
            lr = lr_at(step, warmup, len(batches), LR, MIN_LR)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss, norm, _ = train_step(model, optimizer, x, y, variant[2])
            losses.append(loss)
            norms.append(norm)
        section[name] = {
            "loss_windows": means(losses, WINDOW),
            "final_loss": sum(losses[-WINDOW:]) / WINDOW,
            "val_loss": evaluate(model, val_batches, variant[2]),
            "grad_norm_median": statistics.median(norms[-WINDOW:]),
            "grad_norm_max": max(norms),
            "peak_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
        }
        print("done training", name, flush=True)
    return section


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tokens, val_tokens = split_tokens(load_tokens(args.data))
    generator = torch.Generator().manual_seed(1)
    batches = [(x.to(device), y.to(device)) for x, y in (get_batch(train_tokens, args.batch, args.seq_len, generator) for _ in range(args.steps))]
    val_batches = [(x.to(device), y.to(device)) for x, y in (get_batch(val_tokens, args.batch, args.seq_len, generator) for _ in range(10))]
    report = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "batch": args.batch, "seq_len": args.seq_len, "steps": args.steps, "timed_steps": args.timed_steps}
    report["speed"] = speed_section(batches[0][0], batches[0][1], device)
    report["gain"] = gain_analysis(report["speed"]["variants"])
    report["training"] = training_section(batches, val_batches, device, args.warmup)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(markdown(report))


def markdown(report):
    speed = report["speed"]["variants"]
    lines = ["# 第 17 周综合项目测量结果", "", f"## 训练步：batch {report['batch']}，序列长度 {report['seq_len']}，{report['timed_steps']} 步的中位数", "", "| 配置 | 步时间 (ms) | 相对基线的加速比 | 每秒 token 数 | MFU | 峰值显存 (GB) | 每步 kernel 数 | 首步耗时 (s) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in speed:
        row = speed[name]
        mfu = "n/a" if row["mfu"] is None else "{:.1%}".format(row["mfu"])
        lines.append(f"| {name} | {row['step_ms']:.2f} | {speed[BASELINE]['step_ms'] / row['step_ms']:.2f} | {row['tokens_per_s']:.0f} | {mfu} | {row['peak_gb']:.2f} | {row['total_kernels']:.0f} | {row['first_step_s']:.2f} |")
    lines += ["", "## 四个阶段的 GPU 时间", "", "| 配置 | 前向 (ms) | 反向 (ms) | 梯度裁剪 (ms) | 优化器 (ms) |", "|---|---:|---:|---:|---:|"]
    for name in speed:
        lines.append(f"| {name} | " + " | ".join(f"{speed[name]['phase_ms'][phase]:.2f}" for phase in PHASES) + " |")
    lines += ["", "## 各类 kernel 的 GPU 时间与数量", "", "| 配置 | 合计 (ms) | 矩阵乘 (ms) | 融合 kernel (ms) | 逐元素运算 (ms) | 复制 (ms) | 其他 (ms) | kernel 数 | CPU 发射时间 (ms) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in speed:
        row = speed[name]
        ms = row["ms"]
        rest = ms["softmax"] + ms["reduction"] + ms["attention"] + ms["other"]
        lines.append(f"| {name} | {row['total_ms']:.2f} | {ms['matmul']:.2f} | {ms['fused']:.2f} | {ms['elementwise']:.2f} | {ms['copy']:.2f} | {rest:.2f} | {row['total_kernels']:.0f} | {row['launch_cpu_ms']:.3f} |")
    lines += ["", "## 单步数值：与同一组权重下的 float32 基线相比", "", "| 配置 | 损失的相对差 | 梯度的最大相对差 | 梯度相对差的中位数 | 差得最多的参数 | 它在基线里的梯度范数 |", "|---|---:|---:|---:|---|---:|"]
    for name in speed:
        row = speed[name]
        lines.append(f"| {name} | {row['loss_rel_diff']:.2e} | {row['grad_rel_diff']:.2e} | {row['grad_rel_diff_median']:.2e} | {row['worst_grad_tensor']} | {row['worst_grad_norm']:.2e} |")
    gain = report["gain"]
    lines += ["", "## 单项收益怎样叠加", "", "| 项目 | 数值 |", "|---|---:|"]
    for name, value in gain["single_speedup"].items():
        lines.append(f"| 只用 {name} 的加速比 | {value:.3f} |")
    lines += [f"| 加速比相乘 | {gain['speedup_predicted']:.3f} |", f"| 实测的全部优化 | {gain['speedup_measured']:.3f} |"]
    if "ms_predicted_by_kind" in gain:
        lines += [f"| 按各类 kernel 的节省量相加，预测的 kernel 时间 (ms) | {gain['ms_predicted_by_kind']:.2f} |", f"| 再加上 torch.compile 新生成的融合 kernel 的时间 (ms) | {gain['ms_predicted_with_fused']:.2f} |", f"| 实测的全部优化的 kernel 时间 (ms) | {gain['ms_measured']:.2f} |"]
    training = report["training"]
    lines += ["", f"## 训练 {report['steps']} 步，两组使用相同的数据", "", "| 配置 | 最后 20 步的训练损失 | 验证损失 | 最后 20 步的梯度范数（中位数） | 最大的梯度范数 | 峰值显存 (GB) |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in training.items():
        lines.append(f"| {name} | {row['final_loss']:.4f} | {row['val_loss']:.4f} | {row['grad_norm_median']:.4f} | {row['grad_norm_max']:.4f} | {row['peak_gb']:.2f} |")
    lines += ["", "每 20 步的平均训练损失：", "", "| 配置 | " + " | ".join(f"{i * WINDOW + 1}~{(i + 1) * WINDOW}" for i in range(len(training[BASELINE]["loss_windows"]))) + " |", "|---|" + "---:|" * len(training[BASELINE]["loss_windows"])]
    for name, row in training.items():
        lines.append(f"| {name} | " + " | ".join(f"{value:.4f}" for value in row["loss_windows"]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--out", default=None)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed-steps", type=int, default=50)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

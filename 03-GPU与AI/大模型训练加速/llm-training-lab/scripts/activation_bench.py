"""Week 5: peak memory and step time across batch sizes, sequence lengths and recomputation modes."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

from benchmark import timed_step
from llm_training_lab.activation_memory import peak_bytes
from llm_training_lab.model import Llama, ModelConfig

WARMUP, STEPS = 2, 6
GRID = [(batch, seq) for batch in (8, 16, 32) for seq in (256, 512, 1024)]
MODES = ("attention", "ffn", "alternate", "full")
MODE_CONFIGS = [(16, 512), (32, 1024)]
MODE_LABELS = {"none": "不重计算", "attention": "只重算注意力", "ffn": "只重算前馈网络", "alternate": "每隔一层重算整层", "full": "每层都重算"}


def run_steps(model, optimizer, batch, tokens_per_step):
    for _ in range(WARMUP):
        timed_step(model, optimizer, batch, 1.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    records = [timed_step(model, optimizer, batch, 1.0) for _ in range(STEPS)]
    step_ms = statistics.median(record[4] for record in records)
    return {"peak_gb": torch.cuda.max_memory_allocated() / 1e9, "step_ms": step_ms, "tokens_per_s": tokens_per_step / (step_ms / 1000)}


def measure(batch_size, seq_len, mode, device):
    """Peak memory after warm-up, and the median step time. Returns {"oom": True} when the step does not fit in memory."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)
    model = Llama(ModelConfig(max_seq_len=seq_len, recompute=mode)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    tokens = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, model.cfg.vocab_size, tokens.shape, device=device)
    try:
        return run_steps(model, optimizer, [(tokens, targets)], tokens.numel())
    except torch.cuda.OutOfMemoryError:
        print("out of memory: batch {} seq_len {} mode {}".format(batch_size, seq_len, mode), file=sys.stderr)
        return {"oom": True}
    finally:
        del model, optimizer, tokens, targets
        torch.cuda.empty_cache()


def markdown(report):
    lines = ["**不重计算时，不同 batch 和序列长度下的峰值显存和步时间。** 估算值来自 `activation_memory.py`。", ""]
    lines.append("| batch | 序列长度 | 每步 token 数 | 估算的中间结果 (GB) | 估算的临时缓冲 (GB) | 估算的峰值 (GB) | 实测峰值 (GB) | 实测与估算之差 | 训练步 (ms) | 每秒 token 数 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["grid"]:
        estimate = row["estimate"]
        if row.get("oom"):
            lines.append(
                "| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | 显存不足 | - | - | - |".format(
                    row["batch_size"], row["seq_len"], row["tokens"], estimate["activations"] / 1e9, estimate["transient"] / 1e9, estimate["total"] / 1e9
                )
            )
            continue
        lines.append(
            "| {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.2f} | {:+.1%} | {:.0f} | {:.0f} |".format(
                row["batch_size"], row["seq_len"], row["tokens"], estimate["activations"] / 1e9, estimate["transient"] / 1e9, estimate["total"] / 1e9, row["peak_gb"],
                row["peak_gb"] / (estimate["total"] / 1e9) - 1, row["step_ms"], row["tokens_per_s"]
            )
        )
    for config, rows in report["modes"].items():
        batch_size, seq_len = config.split("x")
        lines += ["", "**batch {}，序列长度 {}：不同重计算方式的对比。**".format(batch_size, seq_len), ""]
        lines.append("| 方式 | 实测峰值 (GB) | 训练步 (ms) | 每秒 token 数 | 步时间变化 | 每多花 1 ms 省下的显存 (MB) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        baseline = rows[0]
        for row in rows:
            if row.get("oom"):
                lines.append("| {} | 显存不足 | - | - | - | - |".format(MODE_LABELS[row["mode"]]))
                continue
            if baseline.get("oom") or row is baseline:
                lines.append("| {} | {:.2f} | {:.0f} | {:.0f} | - | - |".format(MODE_LABELS[row["mode"]], row["peak_gb"], row["step_ms"], row["tokens_per_s"]))
                continue
            saved = (baseline["peak_gb"] - row["peak_gb"]) * 1000
            lines.append(
                "| {} | {:.2f} | {:.0f} | {:.0f} | {:+.1%} | {:.0f} |".format(
                    MODE_LABELS[row["mode"]], row["peak_gb"], row["step_ms"], row["tokens_per_s"], row["step_ms"] / baseline["step_ms"] - 1, saved / (row["step_ms"] - baseline["step_ms"])
                )
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.device != "cuda":
        raise ValueError("the measurement needs a CUDA device")
    device = torch.device(args.device)

    grid = []
    for batch_size, seq_len in GRID:
        row = {"batch_size": batch_size, "seq_len": seq_len, "tokens": batch_size * seq_len, "mode": "none", "estimate": peak_bytes(ModelConfig(max_seq_len=seq_len), batch_size, seq_len)}
        row.update(measure(batch_size, seq_len, "none", device))
        grid.append(row)

    modes = {}
    for batch_size, seq_len in MODE_CONFIGS:
        baseline = next(row for row in grid if (row["batch_size"], row["seq_len"]) == (batch_size, seq_len))
        rows = [{key: baseline[key] for key in ("mode", "peak_gb", "step_ms", "tokens_per_s", "oom") if key in baseline}]
        for mode in MODES:
            row = {"mode": mode}
            row.update(measure(batch_size, seq_len, mode, device))
            rows.append(row)
        modes["{}x{}".format(batch_size, seq_len)] = rows

    report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "total_memory_gb": torch.cuda.get_device_properties(device).total_memory / 1e9, "grid": grid, "modes": modes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(markdown(report))


if __name__ == "__main__":
    main()

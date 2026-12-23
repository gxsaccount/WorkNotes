"""Benchmark one training step: step time, tokens/s, MFU and the GPU time of each phase."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from llm_training_lab.data import ByteTokenizer, get_batch, load_tokens
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.perf import flops_per_token, mfu, peak_flops
from llm_training_lab.train import clip_grad_norm_

PHASES = ["data", "forward", "backward", "optimizer"]


def timed_step(model, optimizer, batches, grad_clip):
    """Runs one training step. Returns wall s, CPU s before the first GPU wait, CPU s total, GPU ms per phase, GPU ms total."""
    torch.cuda.synchronize()

    def event():
        return torch.cuda.Event(enable_timing=True)

    marks = [event() for _ in range(3)]
    cpu_start = time.perf_counter()
    marks[0].record()
    optimizer.zero_grad(set_to_none=True)
    marks[1].record()
    moved = [(x.cuda(), y.cuda()) for x, y in batches]
    marks[2].record()
    cpu_issue = None
    micro = []
    for x, y in moved:
        start, split, end = event(), event(), event()
        start.record()
        loss = model(x, y)[1] / len(moved)
        split.record()
        loss.backward()
        end.record()
        micro.append((start, split, end))
    cpu_issue = time.perf_counter() - cpu_start
    last = micro[-1][2]
    last.synchronize()
    clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    final = event()
    final.record()
    cpu_time = time.perf_counter() - cpu_start
    final.synchronize()
    wall = time.perf_counter() - cpu_start
    forward = sum(a.elapsed_time(b) for a, b, _ in micro)
    backward = sum(b.elapsed_time(c) for _, b, c in micro)
    phases = [marks[1].elapsed_time(marks[2]), forward, backward, last.elapsed_time(final)]
    return wall, cpu_issue, cpu_time, phases, marks[0].elapsed_time(final)


def summarize(values):
    ordered = sorted(values)
    return {
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "p90": ordered[int(0.9 * (len(ordered) - 1))],
        "std": statistics.pstdev(values),
        "min": ordered[0],
    }


def run_benchmark(args):
    if args.device != "cuda":
        raise ValueError("the benchmark needs a CUDA device")
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.manual_seed(args.seed)
    cfg = ModelConfig(max_seq_len=args.seq_len)
    model = Llama(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    data_path = Path(args.data)
    if data_path.exists():
        tokens, data_source = load_tokens(data_path), str(data_path)
    else:
        tokens, data_source = torch.randint(0, ByteTokenizer.vocab_size, (1_000_000,)), "random tokens"
    generator = torch.Generator().manual_seed(args.seed + 1)
    batches = [
        [get_batch(tokens, args.batch_size, args.seq_len, generator) for _ in range(args.grad_accum)]
        for _ in range(args.warmup + args.steps)
    ]

    torch.cuda.reset_peak_memory_stats()
    records = [timed_step(model, optimizer, b, args.grad_clip) for b in batches[args.warmup :]]
    wall, cpu_issue, cpu_total, phase_lists, gpu = [list(x) for x in zip(*records)]
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum
    flops = flops_per_token(model, args.seq_len) * tokens_per_step
    peak = peak_flops(torch.cuda.get_device_name(device), torch.cuda.get_device_properties(device).multi_processor_count, args.tf32)
    step_time = summarize(wall)
    return {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "data_source": data_source,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "grad_accum": args.grad_accum,
        "tf32": args.tf32,
        "steps": args.steps,
        "flops_per_token": flops // tokens_per_step,
        "flops_per_step": flops,
        "step_time_ms": {k: v * 1000 for k, v in step_time.items()},
        "gpu_time_ms": statistics.median(gpu),
        "cpu_issue_ms": statistics.median(cpu_issue) * 1000,
        "cpu_total_ms": statistics.median(cpu_total) * 1000,
        "slow_steps": [args.warmup + i for i, w in enumerate(wall) if w > 1.5 * step_time["median"]],
        "phase_ms": {name: statistics.median(p[i] for p in phase_lists) for i, name in enumerate(PHASES)},
        "tokens_per_s": tokens_per_step / step_time["median"],
        "peak_flops": peak,
        "mfu": mfu(flops, step_time["median"], peak),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--out", default=None, help="write the report to this JSON file")
    args = p.parse_args()
    report = run_benchmark(args)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()

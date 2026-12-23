"""Week 4: where the time of one training step goes: GPU kernels, idle gaps, CPU issue time, synchronization and data supply."""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, Dataset

from benchmark import timed_step
from llm_training_lab.data import get_batch
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.perf import A100_FLOPS_PER_SM, flops_per_token
from llm_training_lab.train import clip_grad_norm_, train_step

SYNC_CALLS = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaMemcpy", "cudaEventSynchronize")
WARMUP, STEPS = 10, 30


def classify(name):
    lowered = name.lower()
    if "gemm" in lowered or "cutlass" in lowered or "matmul" in lowered:
        return "matmul"
    if "memcpy" in lowered or "memset" in lowered:
        return "copy"
    if "elementwise_kernel" in lowered:
        return "elementwise"
    return "other"


def gpu_breakdown(fn, reps):
    """GPU time per call by kernel kind, kernel count per call, and per-call counts and CPU time of launch and synchronization calls."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    rows = prof.key_averages()
    kinds = defaultdict(float)
    kernels = 0
    cpu = defaultdict(lambda: [0, 0.0])
    for row in rows:
        if row.device_type == DeviceType.CUDA:
            kinds[classify(row.key)] += row.self_device_time_total
            kernels += row.count / reps
        elif row.device_type == DeviceType.CPU and (row.key in SYNC_CALLS or row.key == "cudaLaunchKernel"):
            count = row.count - (1 if row.key == "cudaDeviceSynchronize" else 0)
            cpu[row.key] = [count / reps, row.self_cpu_time_total]
    per_rep_ms = 1 / (reps * 1000)
    return {
        "ms": {k: v * per_rep_ms for k, v in kinds.items()},
        "kernels": kernels,
        "cpu": {k: {"count": v[0], "ms": v[1] * per_rep_ms} for k, v in cpu.items()},
    }


def trace_events(fn):
    """Start and duration of every GPU event of one call, in microseconds, relative to the first event."""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    events = [(e.time_range.start, e.time_range.elapsed_us(), classify(e.name)) for e in prof.events() if e.device_type == DeviceType.CUDA]
    origin = min(start for start, _, _ in events)
    return [[round(start - origin, 1), round(duration, 1), kind] for start, duration, kind in sorted(events)]


def graph_replay_ms(model, tokens, targets, steps):
    """GPU time of one forward and backward replayed from a CUDA graph: the kernels run back to back with no CPU work in between."""
    model(tokens, targets)[1].backward()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(tokens, targets)[1].backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        model(tokens, targets)[1].backward()
    graph.replay()
    return step_time(model, None, graph.replay, steps)


def step_time(model, optimizer, fn, steps):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(steps):
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def make_model(impl, tf32, device):
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.manual_seed(0)
    model = Llama(ModelConfig(attn_impl=impl)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    tokens = torch.randint(0, model.cfg.vocab_size, (32, model.cfg.max_seq_len), device=device)
    targets = torch.randint(0, model.cfg.vocab_size, tokens.shape, device=device)
    return model, optimizer, tokens, targets


def step_decomposition(impl, tf32, device, args):
    model, optimizer, tokens, targets = make_model(impl, tf32, device)
    cpu_batch = [(tokens.cpu(), targets.cpu())]
    for _ in range(WARMUP):
        timed_step(model, optimizer, cpu_batch, 1.0)
    records = [timed_step(model, optimizer, cpu_batch, 1.0) for _ in range(args.steps)]
    phases = list(zip(*(record[3] for record in records)))
    phase_ms = {name: statistics.median(values) for name, values in zip(("data", "forward", "backward", "optimizer"), phases)}
    result = {
        "impl": impl,
        "tf32": tf32,
        "step_ms": statistics.median(record[4] for record in records),
        "wall_ms": statistics.median(record[0] for record in records) * 1000,
        "cpu_issue_ms": statistics.median(record[1] for record in records) * 1000,
        "phase_ms": phase_ms,
    }

    forward = gpu_breakdown(lambda: model(tokens, targets)[1], 5)
    forward_backward = gpu_breakdown(
        lambda: model(tokens, targets)[1].backward(),
        5,
    )
    backward = {kind: forward_backward["ms"].get(kind, 0) - forward["ms"].get(kind, 0) for kind in forward_backward["ms"]}
    optimizer_kinds = gpu_breakdown(optimizer.step, 5)["ms"]
    result["busy_ms"] = {
        "forward": sum(forward["ms"].values()),
        "backward": sum(backward.values()),
        "optimizer": sum(optimizer_kinds.values()),
    }
    result["kinds_ms"] = {"forward": forward["ms"], "backward": backward, "optimizer": optimizer_kinds}
    result["gap_ms"] = {name: phase_ms[name] - result["busy_ms"][name] for name in result["busy_ms"]}

    def full_step():
        optimizer.zero_grad(set_to_none=True)
        x, y = tokens.to("cpu").cuda(), targets.to("cpu").cuda()
        loss = model(x, y)[1]
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0).item()
        optimizer.step()

    whole = gpu_breakdown(full_step, 5)
    result["step_kernel_ms"] = sum(whole["ms"].values())
    result["step_kinds_ms"] = whole["ms"]
    result["kernels_per_step"] = whole["kernels"]
    result["cpu_calls"] = whole["cpu"]

    def without_sync():
        optimizer.zero_grad(set_to_none=True)
        model(tokens, targets)[1].backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    def with_sync():
        train_step(model, optimizer, [(tokens, targets)], 1.0)

    for _ in range(5):
        without_sync()
        with_sync()
    result["step_ms_with_sync"] = step_time(model, optimizer, with_sync, args.steps)
    result["step_ms_without_sync"] = step_time(model, optimizer, without_sync, args.steps)
    result["forward_backward_ms"] = phase_ms["forward"] + phase_ms["backward"]
    result["graph_replay_ms"] = graph_replay_ms(model, tokens, targets, args.steps)
    return result, lambda: full_step()


class BatchDataset(Dataset):
    """One item is one batch. `latency_s` stands for the time slow storage or decoding takes per batch."""

    def __init__(self, tokens, batch_size, seq_len, latency_s):
        self.tokens, self.batch_size, self.seq_len, self.latency_s = tokens, batch_size, seq_len, latency_s

    def __len__(self):
        return 1_000_000

    def __getitem__(self, index):
        if self.latency_s:
            time.sleep(self.latency_s)
        return get_batch(self.tokens, self.batch_size, self.seq_len, torch.Generator().manual_seed(index))


def measure_supply(source, n_batches, skip):
    """First-batch latency in ms and batches per second after the first `skip` batches."""
    marks = []
    start = time.perf_counter()
    for index, _ in enumerate(source, start=1):
        marks.append(time.perf_counter() - start)
        if index == n_batches:
            break
    return {"first_batch_ms": marks[0] * 1000, "batches_per_s": (n_batches - 1 - skip) / (marks[n_batches - 1] - marks[skip])}


def in_process_batches(tokens, device, latency_s):
    """What the training loop does now: the main process builds one batch and copies it to the GPU."""
    generator = torch.Generator().manual_seed(0)
    while True:
        if latency_s:
            time.sleep(latency_s)
        x, y = get_batch(tokens, 32, 256, generator)
        yield (x.to(device), y.to(device))


def data_supply(tokens, device, latency_s):
    skip = 8 if latency_s else 50
    n_batches = skip + 24 if latency_s else 400
    rows = []
    sources = [("主进程取 batch 并拷贝到 GPU", None, False)] + [
        ("DataLoader", workers, pin) for workers, pin in ((0, False), (0, True), (2, True), (4, True))
    ]
    for source, workers, pin in sources:
        if workers is None:
            iterator = in_process_batches(tokens, device, latency_s)
        else:
            iterator = DataLoader(
                BatchDataset(tokens, 32, 256, latency_s),
                batch_size=None,
                num_workers=workers,
                pin_memory=pin,
                persistent_workers=workers > 0,
            )
        row = measure_supply(iterator, n_batches, skip)
        row.update({"source": source, "workers": workers, "pin_memory": pin, "latency_ms": latency_s * 1000})
        rows.append(row)
    return rows


def throttled_steps(device, args):
    """Time of one loop iteration when the batch is only available after a delay, as in a training loop that fetches data before each step."""
    model, optimizer, tokens, targets = make_model("eager", True, device)
    cpu_batch = [(tokens.cpu(), targets.cpu())]
    for _ in range(5):
        timed_step(model, optimizer, cpu_batch, 1.0)
    rows = []
    for delay in (0.0, 0.05, 0.2):
        times = []
        for _ in range(6):
            start = time.perf_counter()
            time.sleep(delay)
            timed_step(model, optimizer, cpu_batch, 1.0)
            times.append((time.perf_counter() - start) * 1000)
        rows.append({"delay_ms": delay * 1000, "iteration_ms": statistics.median(times)})
    return rows


def measured_tf32_peak(device):
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    torch.backends.cuda.matmul.allow_tf32 = True
    for _ in range(5):
        a @ b
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(10):
        start.record()
        a @ b
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return 2 * 4096 ** 3 / (statistics.median(times) * 1e-3)


def mfu_variants(model, step_ms, measured_peak, device):
    n_sms = torch.cuda.get_device_properties(device).multi_processor_count
    tokens_per_step = 32 * model.cfg.max_seq_len
    flops = flops_per_token(model, model.cfg.max_seq_len) * tokens_per_step
    theoretical = A100_FLOPS_PER_SM["tf32"] * n_sms
    return {
        "flops_per_step": flops,
        "peak_measured_tflops": measured_peak / 1e12,
        "peak_theoretical_tflops": theoretical / 1e12,
        "mfu_at_measured_peak": flops / (step_ms * 1e-3) / measured_peak,
        "mfu_at_theoretical_peak": flops / (step_ms * 1e-3) / theoretical,
    }


def run(args):
    device = torch.device(args.device)
    model, _, _, _ = make_model("eager", True, device)
    tokens = torch.randint(0, 256, (1_000_000,))
    peak = measured_tf32_peak(device)

    decompositions, trace_fn = [], None
    for impl, tf32 in (("eager", True), ("sdpa", True), ("eager", False)):
        result, trace_fn = step_decomposition(impl, tf32, device, args)
        result.update(mfu_variants(model, result["step_ms"], peak, device) if tf32 else {})
        decompositions.append(result)

    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "sms": torch.cuda.get_device_properties(device).multi_processor_count,
        "steps": args.steps,
        "step_decomposition": decompositions,
        "throttled_steps": throttled_steps(device, args),
        "data_supply": {"no_latency": data_supply(tokens, device, 0.0), "latency_200ms": data_supply(tokens, device, 0.2)},
    }
    return report, trace_fn


def markdown(report):
    lines = ["**一步训练的时间拆分。** TF32 指矩阵乘法是否开启 TF32。", ""]
    lines.append("| 注意力实现 | TF32 | 训练步 | CPU 发出指令 | 前向阶段 | 反向阶段 | 优化器阶段 | 数据阶段 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for row in report["step_decomposition"]:
        phase = row["phase_ms"]
        lines.append(
            "| {} | {} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | {:.1f} | {:.2f} |".format(
                row["impl"], row["tf32"], row["step_ms"], row["cpu_issue_ms"], phase["forward"], phase["backward"], phase["optimizer"], phase["data"]
            )
        )
    lines += ["", "**各阶段里 GPU 执行 kernel 的时间（毫秒，PyTorch Profiler）。** Profiler 自身有开销，所以这里的合计略高于上表的阶段时间；空闲时间见 Nsight Systems 的结果。", ""]
    lines.append("| 注意力实现 | TF32 | 前向 | 反向 | 优化器 | 每步 GPU 事件数 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in report["step_decomposition"]:
        busy = row["busy_ms"]
        lines.append(
            "| {} | {} | {:.1f} | {:.1f} | {:.1f} | {:.0f} |".format(
                row["impl"], row["tf32"], busy["forward"], busy["backward"], busy["optimizer"], row["kernels_per_step"]
            )
        )
    lines += ["", "**一步训练里按 kernel 类型统计的执行时间（毫秒）。**", ""]
    lines.append("| 注意力实现 | TF32 | 矩阵乘法 | 逐元素 | 拷贝 | 其他 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in report["step_decomposition"]:
        kinds = row["step_kinds_ms"]
        lines.append(
            "| {} | {} | {:.1f} | {:.1f} | {:.2f} | {:.1f} |".format(
                row["impl"], row["tf32"], kinds.get("matmul", 0), kinds.get("elementwise", 0), kinds.get("copy", 0), kinds.get("other", 0)
            )
        )
    lines += ["", "**前向加反向：正常执行与 CUDA Graph 回放（毫秒）。** 回放时 kernel 之间没有 CPU 发指令的间隔。", ""]
    lines.append("| 注意力实现 | TF32 | 正常执行 | CUDA Graph 回放 | 回放省下的时间 |")
    lines.append("|---|---|---:|---:|---:|")
    for row in report["step_decomposition"]:
        lines.append(
            "| {} | {} | {:.1f} | {:.1f} | {:.1f} |".format(
                row["impl"], row["tf32"], row["forward_backward_ms"], row["graph_replay_ms"], row["forward_backward_ms"] - row["graph_replay_ms"]
            )
        )
    lines += ["", "**同步点的代价。**", ""]
    lines.append("| 注意力实现 | TF32 | 每步同步调用次数 | 每步 kernel 启动次数 | 每次启动的 CPU 耗时（微秒） | 有同步的步时间 | 没有同步的步时间 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in report["step_decomposition"]:
        cpu = row["cpu_calls"]
        syncs = sum(call["count"] for name, call in cpu.items() if name != "cudaLaunchKernel")
        launch = cpu.get("cudaLaunchKernel", {})
        lines.append(
            "| {} | {} | {:.0f} | {:.0f} | {:.1f} | {:.1f} | {:.1f} |".format(
                row["impl"], row["tf32"], syncs, launch.get("count", 0), launch.get("ms", 0) * 1000 / max(launch.get("count", 1), 1), row["step_ms_with_sync"], row["step_ms_without_sync"]
            )
        )
    lines += ["", "**数据供给延迟对训练循环的影响（毫秒）。** 训练循环在每一步之前同步地取数据。", ""]
    lines.append("| 取一批数据的延迟 | 每次循环的耗时 |")
    lines.append("|---:|---:|")
    for row in report["throttled_steps"]:
        lines.append("| {:.0f} | {:.1f} |".format(row["delay_ms"], row["iteration_ms"]))
    for key, title in (("no_latency", "存储和解码不花时间"), ("latency_200ms", "每批数据要等 200 毫秒")):
        lines += ["", "**数据供给速率：{}。**".format(title), ""]
        lines.append("| 数据来源 | 进程数 | 锁页内存 | 第一批的延迟 (ms) | 供给速率（批 / 秒） |")
        lines.append("|---|---:|---|---:|---:|")
        for row in report["data_supply"][key]:
            lines.append(
                "| {} | {} | {} | {:.1f} | {:.0f} |".format(
                    row["source"],
                    "-" if row["workers"] is None else row["workers"],
                    "-" if row["workers"] is None else row["pin_memory"],
                    row["first_batch_ms"],
                    row["batches_per_s"],
                )
            )
    lines += ["", "**MFU 的两种算法（TF32）。**", ""]
    lines.append("| 注意力实现 | 每步计算量 (GFLOP) | 实测峰值 (TFLOPS) | 理论峰值 (TFLOPS) | MFU，按实测峰值 | MFU，按理论峰值 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in report["step_decomposition"]:
        if "mfu_at_measured_peak" in row:
            lines.append(
                "| {} | {:.1f} | {:.2f} | {:.2f} | {:.1%} | {:.1%} |".format(
                    row["impl"], row["flops_per_step"] / 1e9, row["peak_measured_tflops"], row["peak_theoretical_tflops"], row["mfu_at_measured_peak"], row["mfu_at_theoretical_peak"]
                )
            )
    return "\n".join(lines) + "\n"


def nsys_busy_share(path):
    """GPU busy time over the span of the middle part of the trace, to leave out start-up and warm-up."""
    import csv

    with open(path) as f:
        starts, durations = [], []
        for row in csv.DictReader(f):
            start = next((v for k, v in row.items() if k and k.startswith("Start (ns)")), None)
            duration = next((v for k, v in row.items() if k and k.startswith("Duration (ns)")), None)
            if start is not None and duration is not None:
                starts.append(int(start))
                durations.append(int(duration))
    first, last = len(starts) // 3, len(starts) * 9 // 10
    span = starts[last] + durations[last] - starts[first]
    busy = sum(durations[first:last])
    return {"events": len(starts), "span_ms": span / 1e6, "busy_ms": busy / 1e6, "busy_share": busy / span}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run-steps-only", type=int, help="run this many training steps and exit, for an external profiler")
    parser.add_argument("--nsys-csv", type=Path, help="GPU busy share from `nsys stats --report cuda_gpu_trace --format csv`")
    args = parser.parse_args()
    if args.device != "cuda":
        raise ValueError("the diagnosis needs a CUDA device")

    if args.nsys_csv:
        print(json.dumps(nsys_busy_share(args.nsys_csv)))
        return
    model, optimizer, tokens, targets = make_model("eager", True, torch.device(args.device))
    if args.run_steps_only:
        for _ in range(args.run_steps_only):
            train_step(model, optimizer, [(tokens, targets)], 1.0)
        return

    if args.out is None:
        raise ValueError("--out is required")
    report, trace_fn = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    trace = {"step_ms": report["step_decomposition"][0]["step_ms"], "events": trace_events(trace_fn)}
    (args.out.parent / "trace.json").write_text(json.dumps(trace))
    print(markdown(report))


if __name__ == "__main__":
    main()

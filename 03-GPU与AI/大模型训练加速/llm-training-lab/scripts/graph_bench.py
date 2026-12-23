"""Week 8: CUDA Graph replay against eager execution for fixed-shape training steps."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from llm_training_lab.model import Llama, ModelConfig

WARMUP, REPS = 5, 20


def relative_diff(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
KINDS = {"forward + backward": False, "forward + backward + 梯度裁剪 + fused AdamW": True}
BATCHES = (1, 4, 32)


def build_step(model, optimizer, tokens, targets, with_optimizer):
    def step():
        optimizer.zero_grad(set_to_none=False)
        loss = model(tokens, targets)[1]
        loss.backward()
        if with_optimizer:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        return loss

    return step


def capture(step):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = step()
    return graph, loss


def gpu_ms(fn):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(WARMUP):
        fn()
    events[0].record()
    for _ in range(REPS):
        fn()
    events[1].record()
    events[1].synchronize()
    return events[0].elapsed_time(events[1]) / REPS


def cpu_ms(fn):
    """Median time of one call issued to an idle GPU: the CPU work of the call, with nothing queued ahead of it."""
    samples = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    torch.cuda.synchronize()
    return statistics.median(samples) * 1000


def measure(name, fn):
    torch.cuda.reset_peak_memory_stats()
    gpu = gpu_ms(fn)
    cpu = cpu_ms(fn)
    return {"name": name, "gpu_ms": gpu, "cpu_ms": cpu, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}


def snapshot(model, optimizer):
    return {
        "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "optimizer": [{key: value.detach().cpu().clone() for key, value in state.items()} for state in optimizer.state.values()],
    }


def restore(snapshot, model, optimizer, device):
    model.load_state_dict(snapshot["model"])
    # Copied in place: the graph keeps using the memory it captured.
    for state, saved in zip(optimizer.state.values(), snapshot["optimizer"]):
        for key, value in saved.items():
            state[key].copy_(value.to(device))


def run_batch(batch, seq_len, device, with_optimizer):
    torch.manual_seed(0)
    model = Llama(ModelConfig()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1, fused=True, capturable=with_optimizer)
    tokens = torch.randint(0, 256, (batch, seq_len), device=device)
    targets = torch.randint(0, 256, (batch, seq_len), device=device)
    eager = build_step(model, optimizer, tokens, targets, with_optimizer)
    for _ in range(WARMUP):
        eager()
    torch.cuda.synchronize()

    static_tokens, static_targets = tokens.clone(), targets.clone()
    graph_step = build_step(model, optimizer, static_tokens, static_targets, with_optimizer)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    graph, static_loss = capture(graph_step)
    capture_s = time.perf_counter() - start
    # The intermediates of the captured step are returned to the graph's own memory pool and reused by every replay.
    graph_gb = torch.cuda.max_memory_allocated() / 1e9

    def replay_with_copy():
        static_tokens.copy_(tokens)
        static_targets.copy_(targets)
        graph.replay()

    variants = [measure("eager", eager), measure("CUDA Graph", graph.replay), measure("CUDA Graph + 复制输入", replay_with_copy)]
    row = {"batch": batch, "seq_len": seq_len, "variants": variants, "capture_s": capture_s, "graph_gb": graph_gb}

    # One eager step and one replay from the same model and optimizer state must give the same result.
    before = snapshot(model, optimizer)
    loss = eager().item()
    eager_result = [p.grad if not with_optimizer else p for p in model.parameters()]
    eager_result = [value.detach().cpu().clone() for value in eager_result]
    restore(before, model, optimizer, device)
    static_tokens.copy_(tokens)
    static_targets.copy_(targets)
    graph.replay()
    torch.cuda.synchronize()
    replay_result = [p.grad if not with_optimizer else p for p in model.parameters()]
    row["loss_rel_diff"] = abs(static_loss.item() - loss) / abs(loss)
    row["result_rel_diff"] = max(relative_diff(value.cpu(), saved) for value, saved in zip(replay_result, eager_result))
    try:
        static_tokens.copy_(torch.zeros(batch * 2, seq_len, dtype=torch.long, device=device))
    except RuntimeError as error:
        row["other_shape_error"] = str(error).splitlines()[0]
    else:
        raise AssertionError("copying a different shape into the static input should fail")
    return row


def run(args):
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    report = {"device": torch.cuda.get_device_name(device), "torch": torch.__version__, "reps": REPS, "kinds": {}}
    for kind, with_optimizer in KINDS.items():
        report["kinds"][kind] = [run_batch(batch, args.seq_len, device, with_optimizer) for batch in BATCHES]
        print("done", kind, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    lines = ["# 第 8 周测量结果", "", f"序列长度 {next(iter(report['kinds'].values()))[0]['seq_len']}，每次计时重复 {report['reps']} 步。", ""]
    for kind, rows in report["kinds"].items():
        with_optimizer = KINDS[kind]
        lines += [f"## {kind}", "", "两者的显存都是峰值：eager 取计时期间，CUDA Graph 取捕获期间（回放时重复使用同一块显存）。", "", "| batch | 版本 | 每步 GPU 时间 (ms) | 每步 CPU 发出时间 (ms) | 显存 (GB) |", "|---:|---|---:|---:|---:|"]
        for row in rows:
            for variant in row["variants"]:
                memory = variant["peak_gb"] if variant["name"] == "eager" else row["graph_gb"]
                lines.append(f"| {row['batch']} | {variant['name']} | {variant['gpu_ms']:.2f} | {variant['cpu_ms']:.2f} | {memory:.2f} |")
        lines.append("")
        what = "权重" if with_optimizer else "梯度"
        lines += [f"| batch | 捕获耗时 (s) | 一步之后与 eager 比较 | 换一个 batch 大小时 |", "|---:|---:|---:|---|"]
        for row in rows:
            check = f"损失相对差 {row['loss_rel_diff']:.2e}，{what}最大相对差 {row['result_rel_diff']:.2e}"
            lines.append(f"| {row['batch']} | {row['capture_s']:.2f} | {check} | {row['other_shape_error']} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--seq-len", type=int, default=256)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

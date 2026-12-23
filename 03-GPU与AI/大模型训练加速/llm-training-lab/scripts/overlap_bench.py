"""Week 15: overlapping communication with computation. A simulation of chunked communication against computation on the CPU,
and CUDA streams on one GPU: a copy next to a computation, and kernels spread over several streams."""

import argparse
import json
import time
from pathlib import Path

import torch

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S
from llm_training_lab.overlap import gpu_ms, intersection_ms, overlap_table, run_streams, simulate_schedule, schedule_summary

MODES = ("同一条流", "两条流，不加依赖", "两条流，用事件依赖")
TRANSFERS = (("显卡内部复制 128 MB", "device"), ("主机到显卡，锁页内存，32 MB", "host"))
# name, computation ms, bytes to send
WORKLOADS = (
    ("反向计算 100 ms，发送 128 M 个 bf16 梯度（256 MB）", 100.0, 256e6),
    ("反向计算 100 ms，发送 512 M 个 bf16 梯度（1 GB）", 100.0, 1e9),
)
CHUNKS = (1, 2, 4, 8, 16, 32)
DEFAULT_SLOWDOWN = 0.25
SLOWDOWNS = (0.0, 0.25, 0.5, 1.0, 2.0)
STAGES = 8


def simulator_section(measured):
    section = {"chunks": [], "links": [], "slowdown": [], "lanes": []}
    bandwidth, latency = BANDWIDTH_BYTES_PER_S["InfiniBand/RoCE HDR"], LATENCY_S["InfiniBand/RoCE HDR"] * 1000
    for name, compute_ms, total_bytes in WORKLOADS:
        for chunks in CHUNKS:
            table = overlap_table(chunks, total_bytes, compute_ms, bandwidth, latency, DEFAULT_SLOWDOWN)
            section["chunks"].append({"workload": name, "chunks": chunks, **{key: row["end_ms"] for key, row in table.items() if isinstance(row, dict)}, "copy_after_compute_ms": table["有争用"]["copy_after_compute_ms"], "critical_path_ms": table["有争用"]["critical_path_ms"], "saved": table["saved_fraction"]})
    compute_ms, total_bytes = WORKLOADS[0][1:]
    for link, speed in BANDWIDTH_BYTES_PER_S.items():
        row = {"link": link}
        table = overlap_table(8, total_bytes, compute_ms, speed, LATENCY_S[link] * 1000, DEFAULT_SLOWDOWN)
        row.update({name: table[name] for name in ("不重叠", "理想重叠", "有争用")})
        row["实测争用"] = [overlap_table(8, total_bytes, compute_ms, speed, LATENCY_S[link] * 1000, value)["有争用"] for value in measured]
        section["links"].append(row)
    for slow in SLOWDOWNS:
        table = overlap_table(8, total_bytes, compute_ms, bandwidth, latency, slow)
        section["slowdown"].append({"slowdown": slow, "end_ms": table["有争用"]["end_ms"], "saved": table["saved_fraction"]})
        both = overlap_table(8, total_bytes, compute_ms, bandwidth, latency, slow, copy_slowdown=slow)
        section["slowdown"][-1]["both_sides_end_ms"] = both["有争用"]["end_ms"]
    for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
        # Sending takes `ratio` times as long as computing when nothing overlaps.
        table = overlap_table(8, total_bytes, compute_ms, total_bytes / (ratio * compute_ms / 1000), latency, DEFAULT_SLOWDOWN)
        section["lanes"].append({"comm_over_compute": ratio, "serial_ms": table["不重叠"]["end_ms"], "ideal_ms": table["理想重叠"]["end_ms"], "contended_ms": table["有争用"]["end_ms"], "saved": table["saved_fraction"]})
    return section


def stream_section():
    torch.backends.cuda.matmul.allow_tf32 = True
    a, b = (torch.randn(2048, 2048, device="cuda") for _ in range(2))
    compute = lambda queue: torch.mm(a, b)
    host_source, host_target = torch.zeros(8 << 20, pin_memory=True), torch.empty(8 << 20, device="cuda")
    device_source, device_target = (torch.empty(32 << 20, device="cuda") for _ in range(2))

    def copy_for(kind):
        if kind == "host":
            return lambda queue: host_target.copy_(host_source, non_blocking=True)
        return lambda queue: device_target.copy_(device_source, non_blocking=True)

    compute_alone = gpu_ms(lambda: compute(None), warmup=5, reps=20)
    rows = []
    for name, kind in TRANSFERS:
        copy = copy_for(kind)
        copy_alone = gpu_ms(lambda: copy(None), warmup=5, reps=20)
        for mode in MODES:
            runs = [run_streams(mode, compute, copy, STAGES) for _ in range(5)]
            best = min(runs, key=lambda run: run["total_ms"])
            rows.append({"transfer": name, "mode": mode, **best, "stages": STAGES, "compute_alone_ms": compute_alone, "copy_alone_ms": copy_alone, "slowdown": best["compute_ms"] / STAGES / compute_alone - 1})
            print("done streams", name, mode, flush=True)
    return rows


def on_lanes(operation, count, lanes):
    streams = [torch.cuda.Stream() for _ in range(lanes)]

    def fn():
        home = torch.cuda.current_stream()
        for queue in streams:
            queue.wait_stream(home)
        for index in range(count):
            with torch.cuda.stream(streams[index % lanes]):
                operation()
        for queue in streams:
            home.wait_stream(queue)

    return fn


def lane_section():
    a, b = (torch.randn(2048, 2048, device="cuda") for _ in range(2))
    tiny = torch.ones(64, device="cuda")
    rows = []
    for name, operation, count in (("2048 × 2048 的矩阵乘法", lambda: torch.mm(a, b), 32), ("64 个浮点数乘一个常数，每个几微秒", lambda: tiny.mul_(1.0001), 4000)):
        for lanes in (1, 2, 4):
            fn = on_lanes(operation, count, lanes)
            total_ms = gpu_ms(fn, warmup=3, reps=5)
            fn()
            torch.cuda.synchronize()
            submitted = time.perf_counter()
            fn()
            submit_ms = (time.perf_counter() - submitted) * 1000
            torch.cuda.synchronize()
            rows.append({"work": name, "lanes": lanes, "count": count, "gpu_ms": total_ms, "submit_ms": submit_ms})
            print("done lanes", lanes, name, flush=True)
    return rows


def run(args):
    measured = []
    report = {"simulator": simulator_section(measured), "default_slowdown": DEFAULT_SLOWDOWN}
    if args.device == "cuda":
        report["streams"] = stream_section()
        report["lanes"] = lane_section()
        measured = [row["slowdown"] for row in report["streams"] if row["mode"] == "两条流，用事件依赖"]
        report["measured_slowdown"] = measured
        report["simulator"] = simulator_section(measured)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    lines = ["# 第 15 周测量结果", ""]
    section = report["simulator"]
    lines += ["## 模拟：把通信分块，和计算重叠（模拟）", "", "计算依次做完，每块算完就开始发送它那一份梯度；链路按 InfiniBand/RoCE HDR 的假设：25 GB/s，延迟 20 µs。有争用的那一列里，计算和通信同时进行时计算慢 {}%。".format(report["default_slowdown"] * 100), ""]
    for name, _, _ in WORKLOADS:
        rows = [row for row in section["chunks"] if row["workload"] == name]
        lines += [name, "", "| 块数 | 不重叠 (ms) | 理想重叠 (ms) | 有争用 (ms) | 计算结束后通信还要 (ms) | 关键路径 (ms) | 节省 |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['chunks']} | {row['不重叠']:.1f} | {row['理想重叠']:.1f} | {row['有争用']:.1f} | {row['copy_after_compute_ms']:.1f} | {row['critical_path_ms']:.1f} | {row['saved']:.1%} |")
        lines.append("")
    lines += ["## 模拟：换一条链路，8 块，计算 100 ms、发送 256 MB（模拟）", "", "| 链路 | 假设带宽 (GB/s) | 不重叠 (ms) | 理想重叠 (ms) | 有争用 (ms) | 计算结束后通信还要 (ms) |", "|---|---:|---:|---:|---:|---:|"]
    for row in section["links"]:
        contended = row["有争用"]
        lines.append(f"| {row['link']} | {BANDWIDTH_BYTES_PER_S[row['link']] / 1e9:.0f} | {row['不重叠']['end_ms']:.1f} | {row['理想重叠']['end_ms']:.1f} | {contended['end_ms']:.1f} | {contended['copy_after_compute_ms']:.1f} |")
    lines += ["", "## 模拟：争用多重时重叠还有多少用，8 块，计算 100 ms、发送 256 MB（模拟）", "", "只让计算变慢是第一种；计算和通信都变慢是第二种。", "", "| 争用 | 计算变慢 (ms) | 节省 | 计算和通信都变慢 (ms) |", "|---:|---:|---:|---:|"]
    for row in section["slowdown"]:
        lines.append(f"| {row['slowdown']:.2f} | {row['end_ms']:.1f} | {row['saved']:.1%} | {row['both_sides_end_ms']:.1f} |")
    lines += ["", "## 模拟：通信占计算的比例不同，8 块，计算 100 ms（模拟）", "", "| 通信时间 / 计算时间 | 不重叠 (ms) | 理想重叠 (ms) | 有争用 (ms) | 节省 |", "|---:|---:|---:|---:|---:|"]
    for row in section["lanes"]:
        lines.append(f"| {row['comm_over_compute']:.2f} | {row['serial_ms']:.1f} | {row['ideal_ms']:.1f} | {row['contended_ms']:.1f} | {row['saved']:.1%} |")
    if "streams" in report:
        lines += ["", "## 单张显卡上的多流（实测）", "", "8 轮，每轮一次矩阵乘法和一次复制。提交时间是 CPU 把工作交给显卡用的时间；总时间是提交加上等显卡全部做完。两个同时进行的时间由 CUDA event 记录的区间求交得到。", "", "| 复制方式 | 流的用法 | 提交 (ms) | 总时间 (ms) | 计算占用 (ms) | 复制占用 (ms) | 两者同时进行 (ms) | 单独的计算 (ms) | 单独的复制 (ms) | 重叠时计算变慢 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in report["streams"]:
            lines.append(f"| {row['transfer']} | {row['mode']} | {row['submit_ms']:.2f} | {row['total_ms']:.2f} | {row['compute_ms']:.2f} | {row['copy_ms']:.2f} | {row['both_ms']:.2f} | {row['compute_alone_ms']:.2f} | {row['copy_alone_ms']:.2f} | {row['slowdown']:+.1%} |")
        lines += ["", "## 同一种工作分到几条流上（实测）", "", "| 工作 | 流数 | 个数 | GPU 时间 (ms) | CPU 提交时间 (ms) |", "|---|---:|---:|---:|---:|"]
        for row in report["lanes"]:
            lines.append(f"| {row['work']} | {row['lanes']} | {row['count']} | {row['gpu_ms']:.2f} | {row['submit_ms']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    parser.add_argument("--out", default=None)
    run(parser.parse_args())

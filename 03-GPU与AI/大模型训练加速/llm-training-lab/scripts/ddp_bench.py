"""Week 10: PyTorch DDP and a hand-written copy on four CPU processes, and the bucket schedule that hides the allreduce.

The processes run on one CPU, so nothing here measures overlap on GPUs; the schedule is computed in the latency-bandwidth model."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S
from llm_training_lab.ddp_bucket import bucket_schedule, flat_gradients, sync_gradients
from llm_training_lab.distributed import run_workers
from llm_training_lab.model import Llama, ModelConfig

WORLD = 4
BACKWARD_MS = 91.6  # measured in week 6 on the A100 slice, batch 32 x sequence 256
MB = 2**20
BUCKETS = (("每个参数一个桶", None, None), ("上限 1 MB", MB, MB), ("上限 25 MB，第一个桶 1 MB（PyTorch 默认）", 25 * MB, MB), ("全部放进一个桶", 512 * MB, None))
TIMELINE_BUCKETS = (BUCKETS[0], BUCKETS[2])


def ddp_worker(rank, world):
    torch.manual_seed(0)
    model = Llama(ModelConfig())
    ddp = DDP(model)
    torch.manual_seed(100 + rank)
    tokens, targets = torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))

    def local_gradients():
        model.zero_grad(set_to_none=True)
        with ddp.no_sync():
            ddp(tokens, targets)[1].backward()
        return flat_gradients(model)

    local = local_gradients()
    expected = local.clone()
    dist.all_reduce(expected)
    expected /= world

    # A communication hook sees every bucket as its last gradient becomes ready. This one does the usual allreduce.
    bucket_bytes = []

    def hook(_, bucket):
        bucket_bytes.append(bucket.buffer().numel() * 4)
        work = dist.all_reduce(bucket.buffer(), async_op=True)
        return work.get_future().then(lambda finished: finished.value()[0] / world)

    ddp.register_comm_hook(None, hook)
    model.zero_grad(set_to_none=True)
    ddp(tokens, targets)[1].backward()
    ddp_error = ((flat_gradients(model) - expected).abs().max() / expected.abs().max()).item()
    bucket_cap = ddp._get_ddp_logging_data()["bucket_cap_bytes"]

    local_gradients()
    sent_per_parameter = sync_gradients(model.parameters())
    per_parameter_error = ((flat_gradients(model) - expected).abs().max() / expected.abs().max()).item()
    local_gradients()
    sent_bucketed = sync_gradients(model.parameters(), cap_bytes=25 * MB, first_cap_bytes=MB)
    bucketed_error = ((flat_gradients(model) - expected).abs().max() / expected.abs().max()).item()
    return {
        "ddp_error": ddp_error,
        "per_parameter_error": per_parameter_error,
        "bucketed_error": bucketed_error,
        "bucket_cap_mb": bucket_cap / MB,
        "bucket_sizes_mb": [size / MB for size in bucket_bytes],
        "sent_per_parameter_mb": sent_per_parameter / MB,
        "sent_bucketed_mb": sent_bucketed / MB,
    }


def gradient_bytes():
    """Bytes of each parameter's gradient, in the order the gradients become ready: the last layer first."""
    model = Llama(ModelConfig())
    return [p.numel() * 4 for _, p in reversed(list(model.named_parameters()))]


def ready_times(sizes):
    """When each gradient is ready, assuming the backward pass costs time in proportion to the bytes it produces (an assumption)."""
    total, cumulative, times = sum(sizes), 0.0, []
    for size in sizes:
        cumulative += size
        times.append(BACKWARD_MS * cumulative / total / 1000)
    return times


def schedule_section():
    sizes = gradient_bytes()
    ready = ready_times(sizes)
    rows, timelines = [], []
    for link, world in (("InfiniBand/RoCE HDR", 8), ("NVLink", 8)):
        for name, cap, first in BUCKETS:
            for overlap in (True, False):
                result = bucket_schedule(sizes, ready, world, LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link], cap, first, overlap)
                rows.append({"link": link, "world": world, "buckets": name, "overlap": overlap, "n_buckets": len(result["buckets"]), "messages": result["messages"], "critical_ms": result["critical_communication"] * 1000})
    for name, cap, first in TIMELINE_BUCKETS:
        for overlap in (True, False):
            result = bucket_schedule(sizes, ready, 8, LATENCY_S["InfiniBand/RoCE HDR"], BANDWIDTH_BYTES_PER_S["InfiniBand/RoCE HDR"], cap, first, overlap)
            timelines.append({"buckets": name, "overlap": overlap, "backward_ms": BACKWARD_MS, "step_end_ms": result["step_end"] * 1000, "allreduces": [{"start": r["start"] * 1000, "end": r["end"] * 1000} for r in result["buckets"]]})
    return rows, timelines


def accumulation_section():
    size, world, link = sum(gradient_bytes()), 8, "InfiniBand/RoCE HDR"
    latency, bandwidth = LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link]
    rows = []
    for sync_every in (1, 2, 4, 8):
        rows.append({"sync_every": sync_every, "ms_per_microbatch": bucket_schedule([size], [0.0], world, latency, bandwidth)["critical_communication"] * 1000 / sync_every})
    return rows


def run(args):
    report = {"world": WORLD, "backend": "gloo on CPU", "backward_ms": BACKWARD_MS}
    report["ddp"] = run_workers(ddp_worker, WORLD)[0]
    report["schedule"], report["timelines"] = schedule_section()
    report["accumulation"] = accumulation_section()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    ddp = report["ddp"]
    lines = [
        "# 第 10 周测量结果",
        "",
        f"{report['world']} 个 CPU 进程，gloo 后端，模型与第 1 周相同。每个进程用不同的数据。",
        "",
        "## 梯度是否等于各进程梯度的平均",
        "",
        "| 做法 | 与平均值的最大相对差 |",
        "|---|---:|",
        f"| PyTorch DDP | {ddp['ddp_error']:.2e} |",
        f"| 手写同步，每个参数一次 allreduce | {ddp['per_parameter_error']:.2e} |",
        f"| 手写同步，25 MB 的桶 | {ddp['bucketed_error']:.2e} |",
        "",
        f"PyTorch DDP 自己的分桶：桶的上限 {ddp['bucket_cap_mb']:.0f} MB，实际 {len(ddp['bucket_sizes_mb'])} 个桶，大小为 " + "、".join(f"{size:.2f}" for size in ddp["bucket_sizes_mb"]) + " MB（实测，CPU 上的 DDP）。",
        "",
        f"手写同步每个进程发送的字节：每个参数一次 allreduce 是 {ddp['sent_per_parameter_mb']:.1f} MB，分桶后是 {ddp['sent_bucketed_mb']:.1f} MB（实测）。梯度本身是 69.4 MB。",
        "",
        f"## 分桶调度：通信落在关键路径上的时间（模型计算，8 张卡）",
        "",
        f"反向传播按第 6 周实测的 {report['backward_ms']:.1f} 毫秒计，各参数梯度的就绪时刻按字节数比例分配，这是假设。",
        "",
        "| 链路 | 分桶 | 桶数 | 消息数 | 与反向传播重叠 | 关键路径上的通信 (ms) |",
        "|---|---|---:|---:|---|---:|",
    ]
    for row in report["schedule"]:
        lines.append(f"| {row['link']} | {row['buckets']} | {row['n_buckets']} | {row['messages']} | {'是' if row['overlap'] else '否'} | {row['critical_ms']:.2f} |")
    lines += ["", "## 梯度累积：每 k 个 micro-batch 同步一次（模型计算，8 张卡，InfiniBand HDR）", "", "| k | 每个 micro-batch 分摊的通信时间 (ms) |", "|---:|---:|"]
    for row in report["accumulation"]:
        lines.append(f"| {row['sync_every']} | {row['ms_per_microbatch']:.2f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

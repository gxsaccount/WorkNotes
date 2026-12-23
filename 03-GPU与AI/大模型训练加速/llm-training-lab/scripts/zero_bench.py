"""Week 11: ZeRO-1, ZeRO-2 and a small FSDP written by hand, each checked against AdamW in one process, and the bytes each one sends.

Four CPU processes stand in for four GPUs. The memory table and the communication times are arithmetic on assumed link properties, not measurements."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, TRAFFIC, ring_time
from llm_training_lab.ddp_bucket import sync_gradients
from llm_training_lab.distributed import run_workers
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.zero import FSDPModel, ShardedAdamW, default_groups, gather_shards, memory_ledger

WORLD, STEPS = 4, 2
LR, BETAS, EPS, WEIGHT_DECAY = 1e-3, (0.9, 0.95), 1e-8, 0.1
MB, GB = 2**20, 1e9
SEVEN_BILLION_BYTES = 14 * 2**30  # 7 billion parameters and as many gradients, 2 bytes each
NAMES = ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")
UNITS_PER_STEP = {"DDP": 2, "ZeRO-1": 3, "ZeRO-2": 2, "ZeRO-3": 3}  # units sent per step in the gradient/parameter path


def batch(step, rank):
    torch.manual_seed(1000 * step + 100 + rank)
    return torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))


def fresh_model():
    torch.manual_seed(0)
    return Llama(ModelConfig())


def flat_parameters(model):
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


def relative_error(got, expected):
    return ((got - expected).abs().max() / expected.abs().max()).item()


def reference():
    """AdamW on the gradient of the same mean loss, in one process."""
    model = fresh_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = sum(model(*batch(step, rank))[1] for rank in range(WORLD)) / WORLD
        loss.backward()
        optimizer.step()
    return flat_parameters(model)


def worker(rank, world):
    expected = reference()
    results = {}

    # DDP: every rank holds everything; the hand-written allreduce of week 10 sums the gradients.
    model = fresh_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    for step in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        model(*batch(step, rank))[1].backward()
        sent = sync_gradients(model.parameters())
        optimizer.step()
    results["DDP"] = {"error": relative_error(flat_parameters(model), expected), "gradient_mb": sent / MB, "parameter_mb": 0.0, "messages": TRAFFIC.messages}

    for stage in (1, 2):
        model = fresh_model()
        optimizer = ShardedAdamW(stage, model.parameters(), LR, BETAS, EPS, WEIGHT_DECAY)
        for step in range(STEPS):
            model.zero_grad(set_to_none=True)
            model(*batch(step, rank))[1].backward()
            optimizer.step()
        results["ZeRO-{}".format(stage)] = {
            "error": relative_error(flat_parameters(model), expected),
            "gradient_mb": optimizer.gradient_bytes / MB,
            "parameter_mb": optimizer.parameter_bytes / MB,
            "messages": optimizer.messages,
        }

    model = fresh_model()
    fsdp = FSDPModel(model, default_groups(model), LR, BETAS, EPS, WEIGHT_DECAY)
    for step in range(STEPS):
        TRAFFIC.reset()
        fsdp(*batch(step, rank)).backward()
        total, messages = TRAFFIC.bytes, TRAFFIC.messages
        fsdp.step()
    # Of what the backward pass sends, the reduce-scatter moves the gradients: three messages of one shard per unit.
    gradient = sum(3 * unit.shard.numel() * 4 for unit in fsdp.groups)
    results["ZeRO-3"] = {
        "error": relative_error(torch.cat([gather(unit)[: unit.size] for unit in fsdp.groups]), expected),
        "gradient_mb": gradient / MB,
        "parameter_mb": (total - gradient) / MB,
        "messages": messages,
        "units": len(fsdp.groups),
        "largest_unit_mb": max(unit.size for unit in fsdp.groups) * 4 / MB,
    }
    return results


def gather(unit):
    return gather_shards(unit.shard.detach())


def communication_times():
    rows = []
    for link in ("InfiniBand/RoCE HDR", "NVLink"):
        unit = ring_time(SEVEN_BILLION_BYTES, 8, LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link], stages=1)
        rows.append({"link": link, "unit": unit, **{name: unit * UNITS_PER_STEP[name] for name in NAMES}})
    return rows




def run(args):
    report = {"world": WORLD, "steps": STEPS}
    report["methods"] = run_workers(worker, WORLD)[0]
    report["parameter_mb"] = sum(parameter.numel() for parameter in fresh_model().parameters()) * 4 / MB
    report["memory"] = [
        {"parameters": parameters, "world": world, **{name: gb for name, gb in memory_ledger(parameters, world).items()}}
        for parameters in (7e9, 70e9, 175e9)
        for world in (8, 16, 64)
    ]
    report["times"] = communication_times()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    unit = (report["world"] - 1) / report["world"] * report["parameter_mb"]
    lines = [
        "# 第 11 周测量结果",
        "",
        f"{report['world']} 个 CPU 进程（gloo），模型与第 1 周相同，各进程数据不同，训练 {report['steps']} 步。参考实现是在一个进程里对同样数据的平均损失做 AdamW。",
        "",
        "## 数值是否正确，以及每一步每个进程发送了多少",
        "",
        f"模型参数 {report['parameter_mb']:.1f} MB（这里是 float32）。一个单位 = 一个进程做一次 reduce-scatter 或 all-gather 发送的字节 = (n-1)/n × 参数字节 = {unit:.1f} MB；一次 allreduce 是两个单位。",
        "",
        "| 做法 | 与参考实现的最大相对差 | 梯度通信 (MB) | 参数通信 (MB) | 合计（单位） | 消息数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        row = report["methods"][name]
        total = row["gradient_mb"] + row["parameter_mb"]
        lines.append(f"| {name} | {row['error']:.2e} | {row['gradient_mb']:.1f} | {row['parameter_mb']:.1f} | {total / unit:.2f} | {row['messages']} |")
    fsdp = report["methods"]["ZeRO-3"]
    lines += [
        "",
        f"FSDP 把模型分成 {fsdp['units']} 个单元（词嵌入与输出层共用权重，算一个单元；每层一个；最后的归一化一个）。最大的单元是 {fsdp['largest_unit_mb']:.2f} MB，占全部参数的 {fsdp['largest_unit_mb'] / report['parameter_mb']:.0%}，所以前向传播期间一个进程上完整存在的参数最多是一个单元加上一直保留的词嵌入。",
        "",
        "## 每个进程存放的参数和优化器状态（推断，混合精度，不含激活值）",
        "",
        "每个参数 16 字节：fp32 主副本 4、16 位参数 2、16 位梯度 2、Adam 的 m 和 v 各 4。ZeRO-1 切分优化器状态，ZeRO-2 再切分梯度，ZeRO-3 再切分参数。",
        "",
        "| 参数量 | 卡数 | DDP | ZeRO-1 | ZeRO-2 | ZeRO-3 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["memory"]:
        cells = " | ".join(f"{row[name] / GB:.1f}" for name in NAMES)
        lines.append(f"| {row['parameters'] / 1e9:.0f} B | {row['world']} | {cells} |")
    lines += [
        "",
        "单位 GB。保留 `.grad` 不清空的训练循环，前三列各多 2 字节每个参数。",
        "",
        "## 通信时间，假设完全没有被计算掩盖（推断，7B 模型，8 张卡）",
        "",
        "参数与梯度各 14 GB（16 位）。一个单位是一次 reduce-scatter 或 all-gather 的时间。",
        "",
        "| 链路 | 一个单位 (ms) | " + " | ".join(NAMES) + " |",
        "|---|---:|" + "---:|" * len(NAMES),
    ]
    for row in report["times"]:
        lines.append(f"| {row['link']} | {row['unit'] * 1000:.0f} | " + " | ".join(f"{row[name] * 1000:.0f}" for name in NAMES) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Week 12: tensor parallelism for one block on four CPU processes, and pipeline schedules as timelines.

The tensor parallel part checks the hand-written block against the unsplit block and counts the bytes it sends. The
pipeline part runs no model: it places the operations of each schedule on a timeline. The times given for a 7B model
are arithmetic on assumed link properties, not measurements."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, TRAFFIC, ring_time
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.pipeline import bubble_fraction, orders, simulate
from llm_training_lab.tensor_parallel import TensorParallelBlock, tensor_parallel_plan

WORLD = 4
TP_CFG = dict(vocab_size=256, dim=64, n_layers=1, n_heads=8, n_kv_heads=4, hidden_dim=128, max_seq_len=16)
MB, GB = 2**20, 1e9


def tensor_parallel_worker(rank, world, sequence_parallel):
    torch.manual_seed(0)
    model = Llama(ModelConfig(**TP_CFG))
    block = model.layers[0]
    torch.manual_seed(7)
    x = torch.randn(2, 16, 64)
    cos, sin = model.rope(16)
    weights = torch.randn(2, 16, 64)
    block.zero_grad(set_to_none=True)
    expected_output = block(x, cos, sin)
    (expected_output * weights).sum().backward()
    expected_output = expected_output.detach()
    expected = {name: parameter.grad for name, parameter in block.named_parameters()}

    parallel = TensorParallelBlock(block, sequence_parallel)
    TRAFFIC.reset()
    out = parallel(x[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else x, cos, sin)
    forward_bytes = TRAFFIC.bytes
    (out * (weights[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else weights)).sum().backward()
    backward_bytes = TRAFFIC.bytes - forward_bytes
    errors = []
    for name, parameter in parallel.parameters().items():
        got = parameter.grad
        target = expected[name]
        if sequence_parallel and name in parallel.norm_weights:
            dist.all_reduce(got)
        if name.endswith(("wq.weight", "wk.weight", "wv.weight", "w1.weight", "w3.weight")):
            rows = got.shape[0]
            target = target[rank * rows : (rank + 1) * rows]
        elif name.endswith(("wo.weight", "w2.weight")):
            columns = got.shape[1]
            target = target[:, rank * columns : (rank + 1) * columns]
        errors.append(((got - target).abs().max() / target.abs().max()).item())
    slice = x[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else x
    target_slice = expected_output[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else expected_output
    return {"output_error": ((out.detach() - target_slice).abs().max() / expected_output.abs().max()).item(), "max_gradient_error": max(errors), "forward_mb": forward_bytes / MB, "backward_mb": backward_bytes / MB, "messages": TRAFFIC.messages}


def tensor_parallel_section():
    results = {}
    for name, sequence_parallel in (("tensor_parallel", False), ("sequence_parallel", True)):
        per_rank = [to_tensors(r) for r in run_workers(tensor_parallel_worker, WORLD, sequence_parallel)]
        results[name] = {
            "output_error": max(r["output_error"] for r in per_rank),
            "max_gradient_error": max(r["max_gradient_error"] for r in per_rank),
            "forward_mb": per_rank[0]["forward_mb"],
            "backward_mb": per_rank[0]["backward_mb"],
            "messages": per_rank[0]["messages"],
        }
    results["plan"] = tensor_parallel_plan(8, 4, 64, 128, WORLD)
    return results


def pipeline_section():
    bubble, peaks, imbalance, timelines = [], [], None, {}
    for stages in (4, 8, 16):
        for microbatches in (8, 32, 128):
            result = simulate(orders(stages, microbatches, "1f1b"), 1.0, 2.0)
            gpipe = simulate(orders(stages, microbatches, "gpipe"), 1.0, 2.0)
            bubble.append({"stages": stages, "microbatches": microbatches, "simulated": result["bubble"][0] / result["end"], "formula": bubble_fraction(stages, microbatches), "gpipe_bubble": gpipe["bubble"][0] / gpipe["end"], "gpipe_peak": gpipe["peak_activations"][0], "one_f_one_b_peak": result["peak_activations"][0], "one_f_one_b_peak_last": result["peak_activations"][-1]})
    deferred = simulate(orders(8, 32, "defer_weights"), 1.0, 1.5, weight=0.5)
    plain = simulate(orders(8, 32, "1f1b"), 1.0, 2.0)
    imbalance = {
        "balanced_end": simulate(orders(4, 32, "1f1b"), 1.0, 2.0)["end"],
        "slow_first_stage_end": simulate(orders(4, 32, "1f1b"), [2.0, 1.0, 1.0, 1.0], 2.0)["end"],
        "work_per_stage": 32 * 3,
    }
    for mode in ("gpipe", "1f1b"):
        result = simulate(orders(4, 8, mode), 1.0, 2.0)
        timelines[mode] = {"end": result["end"], "ops": [{"kind": kind, "stage": stage, "microbatch": microbatch, "start": start, "end": end} for kind, stage, microbatch, start, end in result["timeline"]]}
    return {"bubble": bubble, "deferred": {"one_f_one_b_bubble": plain["bubble"][0], "deferred_bubble": deferred["bubble"][0], "one_f_one_b_end": plain["end"], "deferred_end": deferred["end"]}, "imbalance": imbalance, "timelines": timelines}


def cost_section():
    """Communication per transformer layer of a 7B-class model (hidden 8192, 32 layers, about 200 million parameters per layer)."""
    batch, seq_len, hidden, world = 4, 4096, 8192, 8
    activation = batch * seq_len * hidden * 2
    layer_parameters = 200e6
    rows = []
    for link in ("NVLink", "InfiniBand/RoCE HDR"):
        latency, bandwidth = LATENCY_S[link], BANDWIDTH_BYTES_PER_S[link]
        # Tensor parallel: four allreduces of the activations per layer, in total twice as large as one allreduce of the layer's gradients.
        tensor = 4 * ring_time(activation, world, latency, bandwidth)
        data = ring_time(layer_parameters * 2, world, latency, bandwidth)
        rows.append({"link": link, "tensor_parallel_ms": tensor * 1000, "data_parallel_ms": data * 1000, "tensor_total_s": tensor * 32, "data_total_s": data * 32})
    return {"activation_mb": activation / MB, "layer_gradient_mb": layer_parameters * 2 / MB, "rows": rows}


def run(args):
    report = {"world": WORLD}
    report["tensor_parallel"] = tensor_parallel_section()
    report["pipeline"] = pipeline_section()
    report["cost"] = cost_section()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(markdown(report))


def markdown(report):
    tp, sp = report["tensor_parallel"]["tensor_parallel"], report["tensor_parallel"]["sequence_parallel"]
    lines = [
        "# 第 12 周测量结果",
        "",
        "## 张量并行：一个 transformer 层拆到 4 个进程上（实测，CPU，gloo）",
        "",
        "输入是 2 × 16 × 64 的激活值。每个进程持有每个权重的一段：注意力头 8 个分给 4 个进程，前馈层隐藏维 128 分成 4 段。",
        "",
        "| 做法 | 输出与不拆分的层的最大相对差 | 权重梯度的最大相对差 | 前向每进程发送 (KB) | 反向每进程发送 (KB) |",
        "|---|---:|---:|---:|---:|",
        f"| 张量并行 | {tp['output_error']:.2e} | {tp['max_gradient_error']:.2e} | {tp['forward_mb'] * 1024:.1f} | {tp['backward_mb'] * 1024:.1f} |",
        f"| 张量并行 + 序列并行 | {sp['output_error']:.2e} | {sp['max_gradient_error']:.2e} | {sp['forward_mb'] * 1024:.1f} | {sp['backward_mb'] * 1024:.1f} |",
        "",
        f"一次通信的激活值是 2 × 16 × 64 × 4 字节 = 8 KB。一层有 2 个子层，每个子层前向做一次 allreduce（2 × 3/4 × 8 KB = 12 KB），反向把各进程对输入梯度的贡献加起来再做一次 allreduce（又是 12 KB），所以前向 24 KB、反向 24 KB。",
        "",
        "## 流水线并行：气泡、同时存活的 micro-batch 数（模拟，前向 1 个单位时间，反向 2 个单位时间）",
        "",
        "| 段数 p | micro-batch 数 m | 1F1B 气泡占比（模拟） | (p-1)/(m+p-1) | GPipe 气泡占比 | GPipe 第 0 段峰值激活 | 1F1B 第 0 段峰值激活 | 1F1B 最后一段峰值激活 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["pipeline"]["bubble"]:
        lines.append(f"| {row['stages']} | {row['microbatches']} | {row['simulated']:.1%} | {row['formula']:.1%} | {row['gpipe_bubble']:.1%} | {row['gpipe_peak']} | {row['one_f_one_b_peak']} | {row['one_f_one_b_peak_last']} |")
    d, imbalance = report["pipeline"]["deferred"], report["pipeline"]["imbalance"]
    lines += [
        "",
        f"把权重梯度的计算从反向传播里拿出来、放到最后：p = 8，m = 32 时，第 0 段的等待时间从 {d['one_f_one_b_bubble']:.1f} 降到 {d['deferred_bubble']:.1f} 个单位时间（反向传播中 2 个单位时间里，1.5 个用于计算传给下一段的输入梯度，0.5 个用于计算权重梯度）。总时间从 {d['one_f_one_b_end']:.0f} 降到 {d['deferred_end']:.1f}。",
        "",
        f"段间不均衡：4 段各做 {imbalance['work_per_stage']:.0f} 个单位时间的工作，总时间是 {imbalance['balanced_end']:.0f}；如果第 0 段的每个前向慢一倍，总时间变成 {imbalance['slow_first_stage_end']:.0f}，多 {(imbalance['slow_first_stage_end'] / imbalance['balanced_end'] - 1):.0%}。第 0 段自己的工作量多了 1/3，整条流水线的速度就由它决定，其它三段有更多时间在等。",
        "",
        "## 每一层的通信时间（推断，7B 量级的模型：隐藏维 8192，32 层，每层约 2 亿参数，8 张卡）",
        "",
        f"每个 micro-batch 是 {report['cost']['activation_mb']:.0f} MB 的激活值（4 × 4096 个 token，16 位），每层的梯度是 {report['cost']['layer_gradient_mb']:.0f} MB。",
        "",
        "| 链路 | 张量并行：一层 4 次 allreduce (ms) | 数据并行：一层梯度的 allreduce (ms) | 张量并行 32 层合计 (ms) | 数据并行 32 层合计 (ms) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["cost"]["rows"]:
        lines.append(f"| {row['link']} | {row['tensor_parallel_ms']:.2f} | {row['data_parallel_ms']:.2f} | {row['tensor_total_s'] * 1000:.0f} | {row['data_total_s'] * 1000:.0f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

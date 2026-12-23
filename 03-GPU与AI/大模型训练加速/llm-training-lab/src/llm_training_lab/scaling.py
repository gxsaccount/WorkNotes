"""How training scales with the GPU count, what the utilisation numbers of a run mean, and what checkpoints and failures cost.

Nothing here runs on a GPU or a cluster. The models combine step times measured in this lab with the latency-bandwidth model of week 9 and the pipeline bubble of week 12, so their output is only as good as those inputs."""

import math
import random

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, ring_time
from llm_training_lab.pipeline import bubble_fraction

NVLINK, INFINIBAND = "NVLink", "InfiniBand/RoCE HDR"
GPUS_PER_NODE = 8


def step_time(tokens, points):
    """Step time of one GPU for a batch of `tokens`, interpolated between measured (tokens, seconds) points.

    Below the smallest measured batch the time stays at that batch's, because the step is then bound by launching kernels rather than by the batch. Above the largest it keeps the slope of the last two points.
    """
    points = sorted(points)
    if tokens <= points[0][0]:
        return points[0][1]
    for (t0, s0), (t1, s1) in zip(points, points[1:]):
        if tokens <= t1:
            return s0 + (s1 - s0) * (tokens - t0) / (t1 - t0)
    (t0, s0), (t1, s1) = points[-2], points[-1]
    return s1 + (s1 - s0) * (tokens - t1) / (t1 - t0)


def all_reduce_time(size_bytes, gpus, gpus_per_node=GPUS_PER_NODE):
    """Allreduce across `gpus` GPUs with `gpus_per_node` of them in each machine, in the latency-bandwidth model of week 9.

    Machines of fewer GPUs than `gpus_per_node` are taken to sit in one machine and use NVLink only. Otherwise every machine first reduces its own copies over NVLink, then the machines reduce over InfiniBand; each level is a ring over the whole message, which sends 2 (k - 1) / k copies per member.
    """
    if gpus < 1:
        raise ValueError("the number of GPUs must be at least 1")
    local = ring_time(size_bytes, min(gpus, gpus_per_node), LATENCY_S[NVLINK], BANDWIDTH_BYTES_PER_S[NVLINK])
    if gpus <= gpus_per_node:
        return local
    return local + ring_time(size_bytes, math.ceil(gpus / gpus_per_node), LATENCY_S[INFINIBAND], BANDWIDTH_BYTES_PER_S[INFINIBAND])


def _finish(compute, communication, hide_share):
    """Splits the communication of a step into the part that overlaps with its compute and the part that delays the step."""
    hidden = min(communication, hide_share * compute)
    return {"compute_s": compute, "communication_s": communication, "hidden_s": hidden, "exposed_s": communication - hidden, "step_s": compute + communication - hidden}


def data_parallel_step(gpus, tokens_per_gpu, gradient_bytes, compute, hide_share=0.0):
    """One optimizer step on one of `gpus` data-parallel GPUs, each running the whole model on `tokens_per_gpu` tokens.

    `compute` gives the step time of one GPU for a batch of that many tokens on its own. `hide_share` is the share of the step's compute that gradient communication may overlap with, about the backward pass's share of the step; 0 means the communication waits for the backward pass.
    """
    return _finish(compute(tokens_per_gpu), all_reduce_time(gradient_bytes, gpus), hide_share)


def pipeline_data_parallel_step(stages, replicas, tokens_per_replica, microbatches, gradient_bytes, compute, hide_share=0.0):
    """One optimizer step on one GPU of a job that cuts the model into `stages` pipeline stages and copies it `replicas` times.

    Each copy processes `tokens_per_replica` tokens per step, as `microbatches` that follow one another through the stages (1F1B). Every GPU does 1 / `stages` of the work on each micro-batch, and waits while the pipeline fills and drains. The gradients of a stage are allreduced among the `replicas` copies.
    """
    per_microbatch = compute(tokens_per_replica / microbatches) / stages
    busy = microbatches * per_microbatch
    compute_s = busy / (1 - bubble_fraction(stages, microbatches))
    return _finish(compute_s, all_reduce_time(gradient_bytes / stages, replicas), hide_share)


def utilisation(tokens_per_s, flops_per_token, peak_flops, executed_factor=1.0):
    """MFU is the FLOPs a perfect implementation needs for the tokens processed, as a share of the hardware peak.

    HFU is the FLOPs actually executed, as a share of the peak; `executed_factor` is executed divided by needed, above 1 when activations are recomputed.
    """
    mfu = tokens_per_s * flops_per_token / peak_flops
    return {"mfu": mfu, "hfu": mfu * executed_factor}


def effective_tokens_per_s(tokens_per_s, lost_shares):
    """Tokens per second over a whole run: the step's rate times (1 - share) for every share of the time that is not a surviving training step."""
    kept = tokens_per_s
    for share in lost_shares:
        kept *= 1 - share
    return kept


def checkpoint_time(total_bytes, shards, bandwidth_bytes_per_s):
    """Time to write a checkpoint of `total_bytes` when it is cut evenly among `shards` writers, each with a link of its own.

    Eight GPUs of one machine share one disk, so they are one writer.
    """
    if shards < 1:
        raise ValueError("a checkpoint needs at least one writer")
    return total_bytes / shards / bandwidth_bytes_per_s


def checkpoint_overhead(interval_s, stall_s):
    """Share of the running time lost to synchronous checkpoints: one stall of `stall_s` every `interval_s` of training."""
    return stall_s / (interval_s + stall_s)


def training_with_failures(mtbf_s, step_s, save_every, save_s, restart_s, duration_s, seed=0):
    """Simulates one training job for `duration_s` and returns how its time was spent.

    A step takes `step_s`. Every `save_every` steps the job writes a checkpoint, which stalls it for `save_s`. Failures arrive with exponentially spread gaps averaging `mtbf_s` (`None` for a machine that never fails); after one, the job restarts in `restart_s` and resumes from its last checkpoint, so the steps since then are done again. The loop advances from one checkpoint or failure to the next, so its cost follows the number of events, not the number of steps.
    """
    rng = random.Random(seed)
    time = {"steps": 0.0, "saves": 0.0, "lost": 0.0, "restarts": 0.0}
    now, kept, since_save, failures = 0.0, 0, 0, 0
    next_failure = duration_s if mtbf_s is None else rng.expovariate(1.0 / mtbf_s)
    while next_failure < duration_s:
        steps_to_save = save_every - since_save
        save_end = now + steps_to_save * step_s + save_s
        if next_failure >= save_end:
            time["steps"] += steps_to_save * step_s
            time["saves"] += save_s
            now, kept, since_save = save_end, kept + steps_to_save, 0
            continue
        # The failure comes before the next checkpoint is on disk, so the steps since the last one, and a save caught half-way, are lost.
        time["lost"] += next_failure - now
        time["restarts"] += restart_s
        failures += 1
        now, since_save = next_failure + restart_s, 0
        next_failure = now + rng.expovariate(1.0 / mtbf_s)
    # The rest of the run has no failure: whole checkpoint cycles, then the steps that fit in what is left.
    if now > duration_s:  # the last restart ran past the end
        time["restarts"] -= now - duration_s
        now = duration_s
    cycle_s = save_every * step_s + save_s
    cycles = math.floor((duration_s - now) / cycle_s)
    kept += cycles * save_every
    time["steps"] += cycles * save_every * step_s
    time["saves"] += cycles * save_s
    rest = duration_s - now - cycles * cycle_s
    last_steps = min(math.floor(rest / step_s), save_every)
    kept += last_steps
    time["steps"] += last_steps * step_s
    time["saves"] += rest - last_steps * step_s
    if abs(sum(time.values()) - duration_s) > 1e-6 * duration_s:
        raise RuntimeError("the time spent does not add up to the duration")
    return {
        "kept_steps": kept,
        "steps_per_s": kept / duration_s,
        "efficiency": kept * step_s / duration_s,
        "failures": failures,
        "shares": {name: seconds / duration_s for name, seconds in time.items()},
    }


def young_interval(save_s, mtbf_s):
    """The checkpoint interval that loses the least time to checkpoints and failures when failures are frequent and restarting is quick: the square root of twice the product of the save time and the mean time between failures."""
    return math.sqrt(2 * save_s * mtbf_s)

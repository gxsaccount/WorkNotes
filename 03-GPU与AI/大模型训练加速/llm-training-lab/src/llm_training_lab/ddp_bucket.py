"""Data parallelism by hand: gradient buckets, the schedule that decides whether their communication hides under the backward pass."""

import torch
import torch.distributed as dist

from llm_training_lab.collectives import TRAFFIC, ring_all_reduce, ring_time


def bucket_plan(sizes, cap_bytes=None, first_cap_bytes=None):
    """Groups parameters, given in the order their gradients become ready, into buckets.

    A bucket is closed when adding the next parameter would exceed the cap, so each bucket holds gradients that become
    ready at about the same time. `first_cap_bytes` limits only the first bucket, whose communication then starts early.
    Without a cap every parameter is its own bucket. Returns the buckets as lists of parameter indices.
    """
    buckets, current, current_bytes = [], [], 0
    first = True
    for index, size in enumerate(sizes):
        cap = first_cap_bytes if first and first_cap_bytes is not None else cap_bytes
        if current and (cap is None or current_bytes + size > cap):
            buckets.append(current)
            current, current_bytes = [], 0
            first = False
        current.append(index)
        current_bytes += size
    if current:
        buckets.append(current)
    return buckets


def sync_gradients(parameters, cap_bytes=None, first_cap_bytes=None):
    """Sums the gradients over the ranks with the ring allreduce and divides by the world size: one allreduce per bucket.

    Returns the bytes this rank sent.
    """
    TRAFFIC.reset()
    parameters = [p for p in parameters if p.grad is not None]
    sizes = [p.grad.numel() * p.grad.element_size() for p in parameters]
    for bucket in bucket_plan(sizes, cap_bytes, first_cap_bytes):
        flat = torch.cat([parameters[index].grad.reshape(-1) for index in bucket])
        flat = ring_all_reduce(flat) / dist.get_world_size()
        offset = 0
        for index in bucket:
            numel = parameters[index].grad.numel()
            parameters[index].grad.copy_(flat[offset : offset + numel].view_as(parameters[index].grad))
            offset += numel
    return TRAFFIC.bytes


def bucket_schedule(sizes, ready_times, world, latency, bandwidth, cap_bytes=None, first_cap_bytes=None, overlap=True):
    """When each bucket's allreduce runs, on one rank, in the latency-bandwidth model.

    With `overlap` a bucket starts as soon as its last gradient is ready and the previous allreduce has finished,
    while the backward pass keeps producing the next buckets. Without it every allreduce waits for the backward pass.
    The communication on the critical path is what delays the optimizer step.
    """
    backward_end = max(ready_times)
    communication_free, rows = 0.0, []
    for bucket in bucket_plan(sizes, cap_bytes, first_cap_bytes):
        size = sum(sizes[index] for index in bucket)
        ready = max(ready_times[index] for index in bucket)
        start = max(ready if overlap else backward_end, communication_free)
        end = start + ring_time(size, world, latency, bandwidth)
        rows.append({"bytes": size, "ready": ready, "start": start, "end": end})
        communication_free = end
    return {
        "buckets": rows,
        "messages": 2 * (world - 1) * len(rows),
        "backward_end": backward_end,
        "step_end": communication_free,
        "critical_communication": communication_free - backward_end,
    }


def flat_gradients(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None]).detach().clone()

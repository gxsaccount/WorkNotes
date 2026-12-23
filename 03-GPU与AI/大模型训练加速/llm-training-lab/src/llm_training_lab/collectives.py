"""Ring collectives written with point-to-point sends and receives, the bytes each of them moves, and the latency-bandwidth cost model."""

import math

import torch
import torch.distributed as dist


class Traffic:
    """Bytes and messages this rank has sent through the collectives of this module."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.bytes = 0
        self.messages = 0

    def sent(self, tensor):
        self.bytes += tensor.numel() * tensor.element_size()
        self.messages += 1


TRAFFIC = Traffic()

# Assumed link properties, used by the cost models in this lab: public figures rounded, not measurements on a real cluster.
LATENCY_S = {"NVLink": 10e-6, "PCIe 4.0 x16": 15e-6, "InfiniBand/RoCE HDR": 20e-6, "InfiniBand/RoCE NDR": 20e-6}
BANDWIDTH_BYTES_PER_S = {"NVLink": 300e9, "PCIe 4.0 x16": 32e9, "InfiniBand/RoCE HDR": 25e9, "InfiniBand/RoCE NDR": 50e9}


def _padded(x):
    """A flattened copy of `x`, extended with zeros to a multiple of the world size."""
    world = dist.get_world_size()
    numel = x.numel()
    flat = torch.zeros(math.ceil(numel / world) * world, dtype=x.dtype)
    flat[:numel] = x.detach().reshape(-1)
    return flat


def _exchange(send_tensor, recv_tensor):
    """Sends `send_tensor` to the next rank and receives `recv_tensor` from the previous one, in a ring."""
    world = dist.get_world_size()
    rank = dist.get_rank()
    sent = dist.isend(send_tensor, (rank + 1) % world)
    TRAFFIC.sent(send_tensor)
    received = dist.irecv(recv_tensor, (rank - 1) % world)
    sent.wait()
    received.wait()


def ring_reduce_scatter(x):
    """Sums `x` over the ranks and splits it into `world` equal slices; rank r returns the slice after its own.

    Every rank sends (world - 1) / world of the input size.
    """
    world = dist.get_world_size()
    rank = dist.get_rank()
    chunks = _padded(x).view(world, -1)
    for step in range(world - 1):
        sending = (rank - step) % world
        receiving = (sending - 1) % world
        incoming = torch.empty_like(chunks[receiving])
        _exchange(chunks[sending], incoming)
        chunks[receiving] += incoming
    return chunks[(rank + 1) % world].clone()


def _ring_all_gather(x):
    world = dist.get_world_size()
    rank = dist.get_rank()
    local = x.detach().reshape(-1)
    chunks = torch.empty(world, local.numel(), dtype=x.dtype)
    chunks[rank] = local
    for step in range(world - 1):
        sending = (rank - step) % world
        receiving = (sending - 1) % world
        incoming = torch.empty_like(local)
        _exchange(chunks[sending], incoming)
        chunks[receiving] = incoming
    return chunks


def ring_all_gather(x):
    """Every rank returns the concatenation of all ranks' `x`, in rank order. Every rank sends (world - 1) copies of `x`."""
    return _ring_all_gather(x).reshape(-1, *x.shape)


def ring_all_reduce(x):
    """Sum of `x` over the ranks, on every rank: a reduce-scatter followed by an all-gather of the same slices.

    Rank r holds slice r + 1 after the reduce-scatter, so the all-gather returns the slices starting from slice 1; one roll restores rank order.
    """
    gathered = ring_all_gather(ring_reduce_scatter(x)).roll(1, 0)
    return gathered.reshape(-1)[: x.numel()].view(x.shape)


def all_to_all(x):
    """`x` holds one slice per rank along dimension 0; returns the slices the other ranks sent to this rank, in rank order."""
    world = dist.get_world_size()
    rank = dist.get_rank()
    out = [None] * world
    requests = []
    for other in range(world):
        if other != rank:
            requests.append(dist.isend(x[other].contiguous(), other))
            TRAFFIC.sent(x[other])
    for other in range(world):
        if other != rank:
            out[other] = torch.empty_like(x[other])
            requests.append(dist.irecv(out[other], other))
        else:
            out[other] = x[other].clone()
    for request in requests:
        request.wait()
    return torch.stack(out)


def ring_time(size_bytes, world, latency, bandwidth, stages=2):
    """Time of a ring allreduce (`stages` = 2), or of a ring reduce-scatter or all-gather (`stages` = 1), in the latency-bandwidth model."""
    steps = stages * (world - 1)
    return steps * latency + steps / world * size_bytes / bandwidth


def tree_time(size_bytes, world, latency, bandwidth):
    """A binary tree: 2 * log2(world) steps, each moving the whole message."""
    steps = 2 * math.ceil(math.log2(world))
    return steps * latency + steps * size_bytes / bandwidth


def naive_time(size_bytes, world, latency, bandwidth):
    """Reduce on one rank, then broadcast from it: `world - 1` full messages in each direction."""
    steps = 2 * (world - 1)
    return steps * latency + steps * size_bytes / bandwidth


def crossover_size(world, latency, bandwidth):
    """Message size at which a ring and a tree allreduce take the same time. The ring is faster above it."""
    ring_steps_, tree_steps = 2 * (world - 1), 2 * math.ceil(math.log2(world))
    ring_per_byte, tree_per_byte = ring_steps_ / world / bandwidth, tree_steps / bandwidth
    return (tree_steps * latency - ring_steps_ * latency) / (ring_per_byte - tree_per_byte)


def bus_bandwidth(algorithm_bandwidth, world):
    """nccl-tests' bus bandwidth for an allreduce: what each rank sends and receives per second on its own link."""
    return algorithm_bandwidth * 2 * (world - 1) / world

import pytest
import torch
import torch.distributed as dist

from llm_training_lab.collectives import (
    TRAFFIC,
    all_to_all,
    bus_bandwidth,
    crossover_size,
    ring_all_gather,
    ring_all_reduce,
    ring_reduce_scatter,
    ring_time,
    tree_time,
)
from llm_training_lab.distributed import run_workers, to_tensors

WORLD = 4


def _ring_worker(rank, world):
    torch.manual_seed(rank + 1)
    x = torch.randn(5, 7)  # 35 elements: not a multiple of the world size
    local = torch.randn(3, 2)
    slices = torch.stack([x * (10 * rank + other) for other in range(world)])

    TRAFFIC.reset()
    reduced = ring_all_reduce(x)
    all_reduce_traffic = (TRAFFIC.bytes, TRAFFIC.messages)
    TRAFFIC.reset()
    scattered = ring_reduce_scatter(x)
    scatter_traffic = (TRAFFIC.bytes, TRAFFIC.messages)
    TRAFFIC.reset()
    gathered = ring_all_gather(local)
    gather_traffic = (TRAFFIC.bytes, TRAFFIC.messages)
    TRAFFIC.reset()
    exchanged = all_to_all(slices)
    exchange_traffic = (TRAFFIC.bytes, TRAFFIC.messages)

    builtin = x.clone()
    dist.all_reduce(builtin)
    return {
        "x": x,
        "local": local,
        "slices": slices,
        "reduced": reduced,
        "builtin": builtin,
        "scattered": scattered,
        "gathered": gathered,
        "exchanged": exchanged,
        "traffic": (all_reduce_traffic, scatter_traffic, gather_traffic, exchange_traffic),
    }


def test_ring_collectives_match_the_builtin_collectives_and_each_other():
    out = to_tensors(run_workers(_ring_worker, WORLD))

    for rank, result in enumerate(out):
        torch.testing.assert_close(result["reduced"], result["builtin"])
        flat = result["reduced"].reshape(-1)
        chunk = -(-flat.numel() // WORLD)
        start = (rank + 1) % WORLD * chunk
        part = flat[start : start + chunk]
        torch.testing.assert_close(result["scattered"][: part.numel()], part)
        for other in range(WORLD):
            torch.testing.assert_close(result["gathered"][other], out[other]["local"])
            torch.testing.assert_close(result["exchanged"][other], out[other]["slices"][rank])


def test_every_rank_sends_the_derived_number_of_bytes_and_messages():
    out = run_workers(_ring_worker, WORLD)
    element = 4
    padded = 36 * element
    local = 6 * element
    slice_bytes = 35 * element
    for result in out:
        all_reduce, scatter, gather, exchange = result["traffic"]
        assert all_reduce == (2 * (WORLD - 1) / WORLD * padded, 2 * (WORLD - 1))
        assert scatter == ((WORLD - 1) / WORLD * padded, WORLD - 1)
        assert gather == ((WORLD - 1) * local, WORLD - 1)
        assert exchange == ((WORLD - 1) * slice_bytes, WORLD - 1)


def test_ring_time_splits_into_a_latency_part_and_a_bandwidth_part():
    bandwidth = 25e9
    size = 64 * 2**20

    assert ring_time(size, 8, 0, bandwidth) == pytest.approx(2 * 7 / 8 * size / bandwidth)
    latency_part = ring_time(size, 8, 20e-6, bandwidth) - ring_time(size, 8, 0, bandwidth)
    assert latency_part == pytest.approx(14 * 20e-6)
    # A reduce-scatter or an all-gather costs half of an allreduce.
    assert ring_time(size, 8, 20e-6, bandwidth, stages=1) == pytest.approx(ring_time(size, 8, 20e-6, bandwidth) / 2)


def test_small_messages_prefer_a_tree_and_large_messages_a_ring():
    latency, bandwidth = 20e-6, 25e9
    crossover = crossover_size(8, latency, bandwidth)

    assert tree_time(crossover, 8, latency, bandwidth) == pytest.approx(ring_time(crossover, 8, latency, bandwidth))
    assert tree_time(crossover / 10, 8, latency, bandwidth) < ring_time(crossover / 10, 8, latency, bandwidth)
    assert ring_time(crossover * 10, 8, latency, bandwidth) < tree_time(crossover * 10, 8, latency, bandwidth)
    # The tree sends the whole message log2(world) times in each direction, the ring less than twice.
    assert tree_time(1, 8, 0, bandwidth) / ring_time(1, 8, 0, bandwidth) == pytest.approx(6 / (7 / 4))


def test_bus_bandwidth_is_the_link_rate_when_the_link_is_saturated():
    size, bandwidth = 256 * 2**20, 25e9

    for world in (2, 8, 64):
        algorithm_bandwidth = size / ring_time(size, world, 0, bandwidth)
        assert bus_bandwidth(algorithm_bandwidth, world) == pytest.approx(bandwidth)
    assert bus_bandwidth(10e9, 8) == pytest.approx(17.5e9)

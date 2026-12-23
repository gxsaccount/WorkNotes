import pytest
import torch

from llm_training_lab.collectives import TRAFFIC
from llm_training_lab.context_parallel import reference_parts, relative_error, ring_attention, ring_work, ulysses_attention
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.model import RMSNorm, eager_attention

WORLD, HEADS, KV_HEADS, DIM, TOKENS = 4, 8, 4, 8, 8


def _ring_worker(rank, world, balanced):
    local, gradients, expected, weights = reference_parts(rank, world, balanced)
    TRAFFIC.reset()
    out = ring_attention(*local, balanced=balanced)
    forward_bytes = TRAFFIC.bytes
    (out * weights).sum().backward()
    return {"output": relative_error(out.detach(), expected), "gradients": max(relative_error(t.grad, g) for t, g in zip(local, gradients)), "forward_bytes": forward_bytes, "backward_bytes": TRAFFIC.bytes - forward_bytes, "key_value_bytes": sum(t.numel() * 4 for t in local[1:])}


def _ulysses_worker(rank, world):
    local, gradients, expected, weights = reference_parts(rank, world, False)
    TRAFFIC.reset()
    out = ulysses_attention(*local)
    forward_bytes = TRAFFIC.bytes
    (out * weights).sum().backward()
    return {"output": relative_error(out.detach(), expected), "gradients": max(relative_error(t.grad, g) for t, g in zip(local, gradients)), "forward_bytes": forward_bytes, "backward_bytes": TRAFFIC.bytes - forward_bytes, "tensor_bytes": sum(t.numel() * 4 for t in local) + out.numel() * 4}


@pytest.mark.parametrize("balanced", [False, True])
def test_ring_attention_matches_attention_over_the_whole_sequence(balanced):
    results = map(to_tensors, run_workers(_ring_worker, WORLD, balanced))
    for result in results:
        assert result["output"] < 1e-5
        assert result["gradients"] < 1e-5
        # Forward: every key and value chunk leaves the rank once for each of the other ranks.
        assert result["forward_bytes"] == pytest.approx((WORLD - 1) * result["key_value_bytes"])
        # Backward: the keys and values go round once more, and the gradient of each chunk travels back to its owner.
        assert result["backward_bytes"] == pytest.approx(2 * result["forward_bytes"])


def test_ulysses_matches_attention_over_the_whole_sequence():
    results = map(to_tensors, run_workers(_ulysses_worker, WORLD))
    ring = to_tensors(run_workers(_ring_worker, WORLD, False)[0])
    for result in results:
        assert result["output"] < 1e-5
        assert result["gradients"] < 1e-5
        # Four all-to-alls per direction; each sends the part for the other ranks and keeps its own.
        assert result["forward_bytes"] == pytest.approx((WORLD - 1) / WORLD * result["tensor_bytes"])
        assert result["backward_bytes"] == pytest.approx(result["forward_bytes"])
        assert 2 * result["forward_bytes"] * WORLD / 2 == pytest.approx(ring["forward_bytes"] + ring["backward_bytes"])


def test_ring_attention_work_is_even_with_two_halves():
    contiguous, balanced = ring_work(WORLD, balanced=False), ring_work(WORLD)
    assert [sum(rank) for rank in contiguous] == [3, 7, 11, 15]
    assert [sum(rank) for rank in balanced] == [9, 9, 9, 9]
    # Time follows the busiest rank of each step.
    assert sum(max(step) for step in zip(*contiguous)) == 15
    assert sum(max(step) for step in zip(*balanced)) == 10


def test_norm_needs_no_communication_between_sequence_slices():
    torch.manual_seed(0)
    x = torch.randn(2, 32, 16)
    whole = RMSNorm(16)(x)
    for rank in range(WORLD):
        assert torch.allclose(RMSNorm(16)(x[:, rank * 8 : (rank + 1) * 8]), whole[:, rank * 8 : (rank + 1) * 8])

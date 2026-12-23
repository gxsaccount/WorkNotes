import math

import pytest
import torch

from llm_training_lab.collectives import TRAFFIC
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.zero import FSDPModel, ShardedAdamW, default_groups, gather_shards, memory_ledger, sum_to_shard

LR, BETAS, EPS, WEIGHT_DECAY = 1e-3, (0.9, 0.95), 1e-8, 0.1


def test_memory_ledger_splits_state_gradients_and_parameters_in_turn():
    seven_billion = 7e9
    gb = 1e9

    ledger = memory_ledger(seven_billion, 8)
    assert ledger["DDP"] / gb == pytest.approx(112)
    assert ledger["ZeRO-1"] / gb == pytest.approx(38.5)
    assert ledger["ZeRO-2"] / gb == pytest.approx(26.25)
    assert ledger["ZeRO-3"] / gb == pytest.approx(14)
    # With one rank nothing can be saved, and splitting further always helps ZeRO-3.
    assert memory_ledger(seven_billion, 1)["ZeRO-3"] == ledger["DDP"]
    assert memory_ledger(seven_billion, 64)["ZeRO-3"] / gb == pytest.approx(1.75)


def batches(step, ranks):
    return [batches_of_rank(step, rank) for rank in range(ranks)]


def batches_of_rank(step, rank):
    torch.manual_seed(1000 * step + 100 + rank)
    return torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))


def reference(steps, ranks, small_cfg):
    """AdamW on the gradient of the mean loss over the ranks' batches, in one process."""
    torch.manual_seed(0)
    model = Llama(small_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    for step in range(steps):
        optimizer.zero_grad()
        loss = sum(model(tokens, targets)[1] for tokens, targets in batches(step, ranks)) / ranks
        loss.backward()
        optimizer.step()
    return torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])


def worker_zero(rank, world, small_cfg):
    expected = reference(3, world, small_cfg)

    def run(make_optimizer):
        torch.manual_seed(0)
        model = Llama(small_cfg)
        optimizer = make_optimizer(model)
        sent = []
        for step in range(3):
            model.zero_grad(set_to_none=True)
            model(*batches_of_rank(step, rank))[1].backward()
            optimizer.step()
            sent.append((optimizer.bytes_sent, optimizer.messages))
        flat = torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])
        return ((flat - expected).abs().max() / expected.abs().max()).item(), sent

    return {"zero1": run(lambda model: ShardedAdamW(1, model.parameters(), LR, BETAS, EPS, WEIGHT_DECAY)), "zero2": run(lambda model: ShardedAdamW(2, model.parameters(), LR, BETAS, EPS, WEIGHT_DECAY))}


def test_zero_1_and_zero_2_match_torch_adamw_and_report_their_traffic(small_cfg):
    world = 4
    result = run_workers(worker_zero, world, small_cfg)[0]
    bytes_of_parameters = sum(parameter.numel() for parameter in Llama(small_cfg).parameters()) * 4
    unit = 3 / 4 * bytes_of_parameters  # what one allreduce half, a reduce-scatter or an all-gather sends per rank

    assert result["zero1"][0] < 1e-5
    assert result["zero2"][0] < 1e-5
    # ZeRO-1: allreduce of the gradients (2 units) and all-gather of the parameters (1 unit).
    assert result["zero1"][1][0][0] == pytest.approx(3 * unit, rel=0.05)
    # ZeRO-2: reduce-scatter (1 unit) and all-gather (1 unit): the same volume as DDP.
    assert result["zero2"][1][0][0] == pytest.approx(2 * unit, rel=0.05)
    assert len({bytes for bytes, _ in result["zero1"][1]}) == 1


def worker_fsdp(rank, world, small_cfg):
    expected = reference(3, world, small_cfg)
    torch.manual_seed(0)
    model = Llama(small_cfg)
    fsdp = FSDPModel(model, default_groups(model), LR, BETAS, EPS, WEIGHT_DECAY)
    assert all(parameter.numel() == 0 for parameter in model.parameters())
    sent, shards = [], [unit.shard.detach().clone() for unit in fsdp.groups]
    for step in range(3):
        fsdp(*batches_of_rank(step, rank)).backward()
        sent.append((TRAFFIC.bytes, TRAFFIC.messages, len(fsdp._cache)))
        fsdp.step()

    return {
        "error": ((gather_full(fsdp) - expected).abs().max() / expected.abs().max()).item(),
        "sent": sent,
        "units": len(fsdp.groups),
        "shard_bytes": sum(shard.numel() for shard in shards) * 4,
        "changed": any(not torch.equal(a, b) for a, b in zip(shards, [unit.shard.detach() for unit in fsdp.groups])),
    }


def gather_full(fsdp):
    return torch.cat([gather_shards(unit.shard.detach())[: unit.size] for unit in fsdp.groups])


def test_fsdp_matches_torch_adamw_and_gathers_each_unit_three_times(small_cfg):
    world = 4
    result = run_workers(worker_fsdp, world, small_cfg)[0]
    bytes_of_parameters = sum(math.prod(shape) for shape in [tuple(p.shape) for p in Llama(small_cfg).parameters()]) * 4

    assert result["error"] < 1e-5
    assert result["changed"]
    # Each shard is one quarter of its unit, rounded up, and nothing full-size is left on any rank.
    assert result["shard_bytes"] == pytest.approx(bytes_of_parameters / world)
    assert result["shard_bytes"] < bytes_of_parameters
    # Forward all-gather, backward all-gather and backward reduce-scatter: three ring collectives per unit and step,
    # each of them sending three messages of the unit's shard size.
    assert result["sent"][0][0] == pytest.approx(3 * (world - 1) / world * bytes_of_parameters)
    assert result["sent"][0][1] == 3 * (world - 1) * result["units"]
    assert result["sent"][0][2] == result["units"]


def test_shards_line_up():
    world = 4

    shards, gathered = zip(*map(to_tensors, run_workers(_shard_worker, world)))
    for rank, (shard, whole) in enumerate(zip(shards, gathered)):
        # Every rank sums the same numbers and keeps its own slice.
        # The sums are 600 + 4 * i; rank r keeps pair r.
        assert shard.tolist() == [600 + 8 * rank, 604 + 8 * rank]
        assert whole.tolist() == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0]


def _shard_worker(rank, world):
    flat = rank * 100.0 + torch.arange(8.0)
    return sum_to_shard(flat), gather_shards(torch.full((2,), float(rank)))

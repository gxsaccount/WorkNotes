import pytest
import torch
import torch.distributed as dist

from llm_training_lab.ddp_bucket import bucket_plan, bucket_schedule, flat_gradients, sync_gradients
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.model import Llama, ModelConfig


def test_buckets_fill_up_to_the_cap_in_the_order_gradients_become_ready():
    sizes = [3, 1, 4, 1, 5, 9, 2, 6]

    assert bucket_plan(sizes) == [[0], [1], [2], [3], [4], [5], [6], [7]]
    assert bucket_plan(sizes, cap_bytes=8) == [[0, 1, 2], [3, 4], [5], [6, 7]]
    # The first bucket is kept small so that its communication starts early; it may stay below its own cap.
    assert bucket_plan(sizes, cap_bytes=8, first_cap_bytes=4) == [[0, 1], [2, 3], [4], [5], [6, 7]]


def test_bucket_schedule_hides_communication_under_the_backward_pass():
    # Three 1 MB buckets; at 1 GB/s each allreduce moves 1.5 MB per rank and takes 1.5 ms.
    sizes, world, bandwidth = [1e6, 1e6, 1e6], 4, 1e9
    ready = [0.0, 0.010, 0.020]

    overlapped = bucket_schedule(sizes, ready, world, 0.0, bandwidth)
    serial = bucket_schedule(sizes, ready, world, 0.0, bandwidth, overlap=False)
    one_bucket = bucket_schedule(sizes, ready, world, 0.0, bandwidth, cap_bytes=3e6)

    # Started as soon as ready, the first two allreduces finish during the backward pass; only the last one delays the step.
    assert overlapped["critical_communication"] == pytest.approx(1.5e-3)
    assert serial["critical_communication"] == pytest.approx(4.5e-3)
    # One bucket holding everything is ready only when the backward pass ends, so nothing of it can overlap.
    assert one_bucket["critical_communication"] == pytest.approx(4.5e-3)
    assert [row["start"] for row in overlapped["buckets"]] == pytest.approx([0.0, 0.010, 0.020])

    # Every allreduce pays 6 steps of latency. With buckets that end together it adds up; here they are 10 ms apart,
    # so only the last bucket's latency is on the critical path, and its bytes cost 3 times less in one large bucket.
    latency = 20e-6
    per_parameter = bucket_schedule(sizes, ready, world, latency, bandwidth)
    assert per_parameter["messages"] == 18 and one_bucket["messages"] == 6
    assert per_parameter["critical_communication"] == pytest.approx(6 * latency + 1.5e-3)
    assert bucket_schedule(sizes, ready, world, latency, bandwidth, cap_bytes=3e6)["critical_communication"] == pytest.approx(6 * latency + 4.5e-3)
    together = bucket_schedule(sizes, [0.0, 0.0, 0.0], world, latency, bandwidth)
    assert together["critical_communication"] == pytest.approx(18 * latency + 4.5e-3)


def _worker(rank, world):
    torch.manual_seed(0)
    model = Llama(ModelConfig(dim=32, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=64, max_seq_len=16))
    torch.manual_seed(100 + rank)
    tokens, targets = torch.randint(0, 256, (2, 8)), torch.randint(0, 256, (2, 8))
    model(tokens, targets)[1].backward()
    local = flat_gradients(model)
    model.zero_grad(set_to_none=True)
    model(tokens, targets)[1].backward()

    sent = sync_gradients(model.parameters())
    per_parameter = (sent, flat_gradients(model))
    model.zero_grad(set_to_none=True)
    model(tokens, targets)[1].backward()
    sent = sync_gradients(model.parameters(), cap_bytes=64 * 1024, first_cap_bytes=1024)
    bucketed = (sent, flat_gradients(model))

    expected = local.clone()
    dist.all_reduce(expected)
    expected /= world
    return {"local": local, "expected": expected, "per_parameter": per_parameter, "bucketed": bucketed}


def test_hand_written_sync_averages_the_gradients_and_bucketing_only_cuts_the_number_of_messages():
    out = to_tensors(run_workers(_worker, 4))
    for result in out:
        torch.testing.assert_close(result["per_parameter"][1], result["expected"])
        torch.testing.assert_close(result["bucketed"][1], result["expected"])
        assert result["per_parameter"][0] == result["bucketed"][0]
        assert result["per_parameter"][0] == pytest.approx(2 * 3 / 4 * result["expected"].numel() * 4)

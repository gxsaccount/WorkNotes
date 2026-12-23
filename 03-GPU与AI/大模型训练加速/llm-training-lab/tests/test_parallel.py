import pytest
import torch
import torch.distributed as dist

from llm_training_lab.collectives import TRAFFIC
from llm_training_lab.distributed import run_workers, to_tensors
from llm_training_lab.model import Llama, ModelConfig, TransformerBlock
from llm_training_lab.pipeline import BACKWARD, FORWARD, bubble_fraction, orders, simulate
from llm_training_lab.tensor_parallel import TensorParallelBlock, tensor_parallel_plan

TP_CFG = dict(vocab_size=256, dim=64, n_layers=1, n_heads=8, n_kv_heads=4, hidden_dim=128, max_seq_len=16)
WORLD = 4


def test_tensor_parallel_needs_every_dimension_to_split_evenly():
    assert tensor_parallel_plan(8, 4, 64, 128, 4) == {"n_heads": 2, "n_kv_heads": 1, "dim": 16, "hidden_dim": 32}
    with pytest.raises(ValueError, match="n_kv_heads"):
        tensor_parallel_plan(8, 2, 64, 128, 4)
    with pytest.raises(ValueError, match="hidden_dim"):
        tensor_parallel_plan(8, 4, 64, 130, 4)


def reference_block():
    torch.manual_seed(0)
    block = TransformerBlock(ModelConfig(**TP_CFG), Llama(ModelConfig(**TP_CFG)).rope)
    return block


def _tensor_worker(rank, world, sequence_parallel):
    torch.manual_seed(0)
    model = Llama(ModelConfig(**TP_CFG))
    block = model.layers[0]
    torch.manual_seed(7)
    x = torch.randn(2, 16, 64)
    cos, sin = model.rope(16)
    weights = torch.randn(2, 16, 64)
    block.zero_grad(set_to_none=True)
    (block(x, cos, sin) * weights).sum().backward()
    expected_grads = {name: parameter.grad.clone() for name, parameter in block.named_parameters()}
    expected_output = block(x, cos, sin).detach()

    parallel = TensorParallelBlock(block, sequence_parallel)
    local = x[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else x
    TRAFFIC.reset()
    out = parallel(local, cos, sin)
    forward_bytes, forward_messages = TRAFFIC.bytes, TRAFFIC.messages
    (out * (weights[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else weights)).sum().backward()
    backward_bytes, backward_messages = TRAFFIC.bytes - forward_bytes, TRAFFIC.messages - forward_messages
    if sequence_parallel:
        dist.all_reduce(parallel.norm_weights["attention_norm.weight"].grad)
        dist.all_reduce(parallel.norm_weights["ffn_norm.weight"].grad)

    def relative(name, got):
        return ((got - expected_grads[name]).abs().max() / expected_grads[name].abs().max()).item()

    shard_errors = {}
    for name, size in (("attention.wq.weight", 16), ("attention.wk.weight", 8), ("attention.wv.weight", 8), ("attention.wo.weight", 16), ("feed_forward.w1.weight", 32), ("feed_forward.w3.weight", 32), ("feed_forward.w2.weight", 32)):
        full = expected_grads[name]
        part = full[rank * size : (rank + 1) * size] if name.endswith(("wq.weight", "wk.weight", "wv.weight", "w1.weight", "w3.weight")) else full[:, rank * size : (rank + 1) * size]
        shard_errors[name] = relative_to(part, parallel.shards[name].grad)
    norm_errors = {name: relative_to(expected_grads[name], parallel.norm_weights[name].grad) for name in parallel.norm_weights}
    expected_slice = expected_output[:, rank * 4 : (rank + 1) * 4] if sequence_parallel else expected_output
    return {
        "output_error": ((out.detach() - expected_slice).abs().max() / expected_output.abs().max()).item(),
        "shard_errors": shard_errors,
        "norm_errors": norm_errors,
        "forward_bytes": forward_bytes,
        "backward_bytes": backward_bytes,
        "forward_messages": forward_messages,
        "backward_messages": backward_messages,
    }


def relative_to(expected, got):
    return ((got - expected).abs().max() / expected.abs().max()).item()


@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_tensor_parallel_block_matches_the_unsplit_block(sequence_parallel):
    results = map(to_tensors, run_workers(_tensor_worker, WORLD, sequence_parallel))
    # Each sublayer sums its partial output in the forward pass and the shares of its input gradient in the backward
    # pass: two allreduces of the (batch, sequence, dim) activations per direction, two units each.
    expected = 2 * 2 * 3 / 4 * (2 * 16 * 64 * 4)
    for result in results:
        assert result["output_error"] < 1e-5
        assert max(result["shard_errors"].values()) < 1e-5
        assert max(result["norm_errors"].values()) < 1e-5
        assert result["forward_bytes"] == pytest.approx(expected)
        assert result["backward_bytes"] == pytest.approx(expected)
        # Three ring messages per collective: two allreduces, or a reduce-scatter and an all-gather, per direction.
        assert result["forward_messages"] == result["backward_messages"] == 12


def test_gpipe_and_1f1b_timelines():
    gpipe = simulate(orders(2, 2, "gpipe"), 1.0, 1.0)
    one_f_one_b = simulate(orders(4, 8, "1f1b"), 1.0, 2.0)

    # Two stages, two microbatches: the first stage does F0, F1, waits for the second stage's B1, then does B1, B0.
    assert gpipe["end"] == pytest.approx(6.0)
    assert gpipe["bubble"][0] == pytest.approx(2.0)
    assert gpipe["peak_activations"] == [2, 2]
    # The bubble is (p - 1) forward-plus-backward times, whichever stage you look at from.
    assert one_f_one_b["end"] == pytest.approx(8 * 3 + 3 * 3)
    assert one_f_one_b["bubble"][0] == pytest.approx(9.0)
    assert bubble_fraction(4, 8) == pytest.approx(9 / 33)
    # GPipe keeps every microbatch's activation until the backward pass starts; 1F1B at most p of them.
    assert simulate(orders(4, 8, "gpipe"), 1.0, 2.0)["peak_activations"] == [8, 8, 8, 8]
    assert one_f_one_b["peak_activations"] == [4, 3, 2, 1]


def test_deferring_the_weight_gradient_shrinks_the_bubble():
    deferred = simulate(orders(4, 8, "defer_weights"), 1.0, 1.5, weight=0.5)

    # Only the input-gradient part of the backward pass sits on the path from stage to stage.
    assert deferred["bubble"][0] == pytest.approx(3 * 2.5)
    assert deferred["peak_activations"] == [4, 3, 2, 1]


def test_a_schedule_that_waits_in_a_circle_is_reported():
    plan = orders(2, 2, "1f1b")
    plan[0] = [(BACKWARD, 0), (FORWARD, 0)]
    with pytest.raises(ValueError, match="circle"):
        simulate(plan, 1.0, 1.0)


def test_one_f_one_b_with_fewer_microbatches_than_stages():
    plan = orders(6, 2, "1f1b")
    assert all(0 <= microbatch < 2 for ops in plan for _, microbatch in ops)
    result = simulate(plan, 1.0, 2.0)
    assert result["end"] == 21.0
    assert result["peak_activations"] == [2] * 5 + [1]
    assert bubble_fraction(6, 2) == 5 / 7


def test_weight_gradients_can_fill_idle_time_but_not_the_first_stage_s_startup():
    plan = orders(4, 8, "defer_weights")
    deferred = simulate(plan, 1.0, 1.5, 0.5)
    filled = simulate(plan, 1.0, 1.5, 0.5, fill_weights=True)
    assert filled["end"] == deferred["end"] == 31.5
    assert filled["bubble"] == deferred["bubble"]
    # The first stage waits for the first backward to come back, whatever it could run meanwhile.
    more_in_flight = simulate(orders(4, 8, "defer_weights", extra_warmup=4), 1.0, 1.5, 0.5, fill_weights=True)
    assert more_in_flight["bubble"][0] == filled["bubble"][0]
    assert more_in_flight["peak_activations"][0] == filled["peak_activations"][0] + 4

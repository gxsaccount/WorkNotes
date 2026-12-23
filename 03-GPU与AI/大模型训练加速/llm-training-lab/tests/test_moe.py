import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_training_lab.moe import (
    MoEFeedForward,
    communication_compute_ratio,
    dropped_assignments,
    expert_counts,
    expert_parallel_moe,
    expert_parallel_times,
    expert_stage_times,
    load_balance_loss,
    moe_loss,
    moe_model,
    top_k_routing,
)
from llm_training_lab.model import ModelConfig, SwiGLU


def test_routing_picks_the_highest_logits_and_normalizes_their_weights():
    logits = torch.tensor([[0.1, 2.0, -1.0, 0.5], [3.0, -1.0, 0.0, -2.0]])

    index, weight = top_k_routing(logits, 2)

    assert index.tolist() == [[1, 3], [0, 2]]
    assert weight.sum(dim=-1).tolist() == pytest.approx([1.0, 1.0])
    assert weight[0, 0] > weight[0, 1]


def test_one_expert_with_top_k_one_is_the_dense_layer():
    torch.manual_seed(0)
    dense = SwiGLU(8, 16)
    single = MoEFeedForward(8, 16, n_experts=1, top_k=1)
    with torch.no_grad():
        single.w1[0], single.w3[0], single.w2[0] = dense.w1.weight, dense.w3.weight, dense.w2.weight

    x = torch.randn(2, 5, 8)

    assert torch.allclose(single(x), dense(x), atol=1e-6)


def test_output_is_the_router_weighted_sum_of_the_chosen_experts():
    torch.manual_seed(0)
    layer = MoEFeedForward(8, 16, n_experts=4, top_k=2)
    x = torch.randn(2, 5, 8)
    out = layer(x)
    flat = x.reshape(-1, 8)
    index, weight = top_k_routing(layer.gate(flat), 2)
    expected = torch.zeros_like(flat)
    for token in range(flat.shape[0]):
        for slot in range(2):
            expert = int(index[token, slot])
            hidden = F.silu(F.linear(flat[token], layer.w1[expert])) * F.linear(flat[token], layer.w3[expert])
            expected[token] += weight[token, slot] * F.linear(hidden, layer.w2[expert])

    assert torch.allclose(out.reshape(-1, 8), expected, atol=1e-6)
    assert layer.last_aux_loss.item() == 0.0


def test_load_balance_loss_is_one_for_uniform_routing_and_grows_when_one_expert_takes_over():
    uniform = torch.zeros(512, 8)
    index, _ = top_k_routing(uniform, 2)

    assert load_balance_loss(uniform, index) == pytest.approx(1.0, abs=0.02)

    skewed = uniform.clone()
    skewed[:, 0] = 20.0
    index, _ = top_k_routing(skewed, 2)

    assert load_balance_loss(skewed, index) > 1.5


def test_capacity_drops_the_assignments_above_the_uniform_share():
    counts = expert_counts(torch.tensor([[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6]]), 8)

    assert dropped_assignments(counts, 4.0, 2).sum().item() == 0
    # Expert 0 has 6 assignments, four times the uniform share of 1.5: at capacity 1.5 it keeps 1.5 and the rest is dropped.
    assert dropped_assignments(counts, 1.0, 2).sum().item() == pytest.approx(4.5)


def test_dropped_assignments_add_nothing_to_the_output():
    torch.manual_seed(0)
    free = MoEFeedForward(8, 16, n_experts=2, top_k=2)
    capped = MoEFeedForward(8, 16, n_experts=2, top_k=2, capacity_factor=0.25)
    with torch.no_grad():
        capped.load_state_dict(free.state_dict(), strict=False)
    x = torch.randn(1, 12, 8)
    out = capped(x)[0]
    index, weight = top_k_routing(free.gate(x[0]), 2)

    # Every token uses both experts, so each expert receives 12 assignments and keeps the 3 with the highest weight.
    probability = torch.softmax(free.gate(x[0]), dim=-1)
    kept = set(probability[:, 0].argsort(descending=True)[:3].tolist()) | set(probability[:, 1].argsort(descending=True)[:3].tolist())
    nonzero = (out != 0).any(dim=-1).nonzero(as_tuple=True)[0].tolist()

    assert nonzero == sorted(kept)
    assert not torch.allclose(out, free(x)[0])


def test_auxiliary_loss_reaches_the_training_loss():
    torch.manual_seed(0)
    model = moe_model(ModelConfig(n_layers=2), n_experts=4, top_k=2, expert_hidden=64, aux_weight=0.05)

    assert moe_loss(model, torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16))).item() > 5.0
    before = model.layers[0].feed_forward.last_aux_loss.item()
    model.layers[0].feed_forward.logit_bias.data[0] = 20.0
    moe_loss(model, torch.randint(0, 256, (2, 16)), torch.randint(0, 256, (2, 16)))

    # Expert 0 is now every token's first choice: the loss of the first layer rises above its uniform value of 0.05.
    assert model.layers[0].feed_forward.last_aux_loss.item() > 0.075 > before

    # The balancing loss must carry gradients: the router weights and the bias receive them through the training loss.
    assert all(block.feed_forward.last_aux_loss.requires_grad for block in model.layers)
    gradients = torch.autograd.grad(model.layers[0].feed_forward.last_aux_loss, [model.layers[0].feed_forward.gate.weight, model.layers[0].feed_forward.logit_bias], allow_unused=True)
    assert all(gradient is not None and gradient.abs().sum() > 0 for gradient in gradients)


def test_expert_parallelism_matches_one_process_and_sends_each_assignment_once():
    torch.manual_seed(0)
    world, tokens = 4, 64
    layer = MoEFeedForward(16, 32, n_experts=8, top_k=2)

    results = expert_parallel_moe(layer, world=world, tokens_per_rank=tokens)

    assert [row["relative_error"] for row in results] == pytest.approx([0.0] * world, abs=1e-6)
    assert sum(row["assignments_sent"] for row in results) == world * tokens * 2
    # Dispatch sends each assignment as 16 float32 values plus one int64 expert number, combine returns 16 float32 values; the counts add one int64 per rank.
    for row in results:
        # Dispatch sends what this rank routed away; combine sends back what it received from the others.
        assert row["bytes_sent"] == row["assignments_sent_remote"] * (16 * 4 + 8) + row["assignments_received"] * 16 * 4 + 8 * (world - 1)
        assert row["messages_sent"] == 4 * (world - 1)
    assert all(row["padded_vector_bytes"] >= row["assignments_sent_remote"] * 16 * 4 for row in results)


def test_time_model_separates_latency_from_bandwidth():
    kwargs = dict(hidden=512, expert_hidden=512, top_k=2, world=8)

    huge = expert_parallel_times(2**20, link="NVLink", **kwargs)
    tiny = expert_parallel_times(1, link="NVLink", **kwargs)

    assert tiny["communication_s"] == pytest.approx(2 * 10e-6, rel=1e-3)
    # Without latency the ratio is the expert width's alone.
    assert huge["ratio"] * 8 / 7 == pytest.approx(communication_compute_ratio(512, "NVLink"), rel=5e-3)
    assert communication_compute_ratio(1024, "NVLink") == pytest.approx(communication_compute_ratio(512, "NVLink") / 2)


def test_the_busiest_rank_sets_the_expert_time():
    even = expert_stage_times([100, 100, 100, 100], 1e-3, 2e-3, 2e-3)
    hot = expert_stage_times([200, 67, 67, 66], 1e-3, 2e-3, 2e-3)

    assert even["total_s"] == pytest.approx(4e-3 + 100e-3)
    assert hot["imbalance"] == pytest.approx(2.0)
    assert hot["expert_s"] == pytest.approx(2 * even["expert_s"])

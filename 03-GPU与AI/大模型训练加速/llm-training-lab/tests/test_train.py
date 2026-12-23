import math

import pytest
import torch
from torch import nn

from llm_training_lab.data import ByteTokenizer, get_batch, split_tokens
from llm_training_lab.model import Llama
from llm_training_lab.train import build_parser, clip_grad_norm_, lr_at, train, train_step


def test_byte_tokenizer_round_trips_text():
    text = "To be, or not to be: 那是问题"
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.encode("中")) == 3


def test_targets_are_inputs_shifted_by_one():
    tokens = torch.arange(1000)
    x, y = get_batch(tokens, batch_size=4, seq_len=16, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 16)
    torch.testing.assert_close(x[:, 1:], y[:, :-1])
    assert (y - x == 1).all()


def test_split_keeps_the_last_ten_percent_for_validation():
    train, val = split_tokens(torch.arange(100))
    assert len(val) == 10 and len(train) == 90
    torch.testing.assert_close(val, torch.arange(90, 100))


def test_lr_warms_up_then_decays_to_min_lr():
    assert lr_at(0, 100, 1000, 1.0, 0.1) == 0.01
    assert lr_at(99, 100, 1000, 1.0, 0.1) == 1.0
    assert lr_at(500, 100, 1000, 1.0, 0.1) < 1.0
    assert lr_at(999, 100, 1000, 1.0, 0.1) == pytest.approx(0.1, abs=1e-4)
    assert lr_at(1000, 100, 1000, 1.0, 0.1) == 0.1
    assert lr_at(5000, 100, 1000, 1.0, 0.1) == 0.1


def test_clip_grad_norm_matches_torch():
    torch.manual_seed(0)
    model = Llama(_tiny_cfg())
    x, y = torch.randint(0, 256, (2, 12)), torch.randint(0, 256, (2, 12))
    model(x, y)[1].backward()
    copies = []
    for p in model.parameters():
        copy = nn.Parameter(torch.zeros_like(p))
        copy.grad = p.grad.clone()
        copies.append(copy)
    for max_norm in (0.01, 100.0):
        ours = clip_grad_norm_(model.parameters(), max_norm)
        reference = nn.utils.clip_grad_norm_(copies, max_norm)
        torch.testing.assert_close(ours, reference)
        for p, copy in zip(model.parameters(), copies):
            torch.testing.assert_close(p.grad, copy.grad)


def test_adamw_keeps_two_states_per_parameter():
    model = Llama(_tiny_cfg())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = torch.randint(0, 256, (2, 12)), torch.randint(0, 256, (2, 12))
    model(x, y)[1].backward()
    optimizer.step()
    assert len(optimizer.state) == len(list(model.parameters()))
    for p in model.parameters():
        state = optimizer.state[p]
        assert set(state) == {"step", "exp_avg", "exp_avg_sq"}
        assert state["exp_avg"].shape == state["exp_avg_sq"].shape == p.shape


def test_training_step_reduces_loss_on_one_batch():
    torch.manual_seed(0)
    model = Llama(_tiny_cfg())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x, y = torch.randint(0, 256, (4, 32)), torch.randint(0, 256, (4, 32))
    first = model(x, y)[1].item()
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        loss = model(x, y)[1]
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    assert loss.item() < 0.5 * first
    assert math.isfinite(loss.item())


def test_gradient_accumulation_matches_one_large_batch():
    torch.manual_seed(0)
    accumulated_model = Llama(_tiny_cfg())
    single_model = Llama(_tiny_cfg())
    single_model.load_state_dict(accumulated_model.state_dict())
    big_x, big_y = torch.randint(0, 256, (8, 32)), torch.randint(0, 256, (8, 32))
    micro = [(big_x[:4], big_y[:4]), (big_x[4:], big_y[4:])]

    loss, _ = train_step(accumulated_model, torch.optim.AdamW(accumulated_model.parameters(), lr=1e-3), micro, 1.0)
    accumulated = [p.grad.clone() for p in accumulated_model.parameters()]
    single_loss, _ = train_step(
        single_model, torch.optim.AdamW(single_model.parameters(), lr=1e-3), [(big_x, big_y)], 1.0
    )

    for p, g in zip(single_model.parameters(), accumulated):
        torch.testing.assert_close(p.grad, g, rtol=1e-4, atol=1e-6)
    assert loss == pytest.approx(single_loss, abs=1e-6)


def test_accumulated_loss_is_the_mean_over_micro_batches():
    model = Llama(_tiny_cfg())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [(torch.randint(0, 256, (2, 32)), torch.randint(0, 256, (2, 32))) for _ in range(3)]
    expected = sum(model(x, y)[1].item() for x, y in batches) / 3
    loss, _ = train_step(model, optimizer, batches, 1.0)
    assert loss == pytest.approx(expected, abs=1e-6)


def test_each_micro_batch_runs_backward_before_the_next_one_starts():
    model = Llama(_tiny_cfg())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    grad_exists_when_layer0_runs = []
    handle = model.layers[0].register_forward_pre_hook(
        lambda module, args: grad_exists_when_layer0_runs.append(model.tok_embeddings.weight.grad is not None)
    )
    batches = [(torch.randint(0, 256, (2, 32)), torch.randint(0, 256, (2, 32))) for _ in range(3)]
    train_step(model, optimizer, batches, 1.0)
    handle.remove()
    assert grad_exists_when_layer0_runs == [False, True, True]


def test_grad_accum_must_be_positive():
    assert build_parser().parse_args([]).grad_accum == 1
    with pytest.raises(ValueError, match="grad_accum"):
        train(build_parser().parse_args(["--grad_accum", "0"]))


def _tiny_cfg():
    from llm_training_lab.model import ModelConfig

    return ModelConfig(dim=32, n_layers=2, n_heads=4, n_kv_heads=2, hidden_dim=64, max_seq_len=32)

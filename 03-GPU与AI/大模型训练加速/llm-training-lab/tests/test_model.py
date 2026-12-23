import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from llm_training_lab.model import (
    Attention,
    Llama,
    ModelConfig,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    apply_rope,
    count_parameters,
    load_checkpoint,
    param_count_formula,
    save_checkpoint,
)


def token_pair(seed=0):
    torch.manual_seed(seed)
    return torch.randint(0, 256, (2, 12)), torch.randint(0, 256, (2, 12))


def test_rmsnorm_scales_to_unit_rms():
    norm = RMSNorm(16)
    x = torch.randn(4, 16) * 7 + 3
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(norm(x), expected)
    torch.testing.assert_close(norm(x).pow(2).mean(-1), torch.ones(4))


def test_rmsnorm_weight_scales_each_channel():
    norm = RMSNorm(16)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    x = torch.randn(4, 16)
    expected = 2.0 * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(norm(x), expected)


def test_rope_inner_product_depends_only_on_distance():
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 16, 2).double() / 16))
    angles = torch.cat([torch.outer(torch.arange(32).double(), inv_freq)] * 2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    q = torch.randn(1, 1, 1, 16, dtype=torch.float64).expand(1, 1, 32, 16)
    k = torch.randn(1, 1, 1, 16, dtype=torch.float64).expand(1, 1, 32, 16)
    qr, kr = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    dots = qr @ kr.transpose(-1, -2)
    for m, n in [(0, 1), (3, 5), (7, 30), (20, 31)]:
        torch.testing.assert_close(dots[0, 0, m, n], dots[0, 0, 0, n - m])

def test_rope_preserves_norm():
    cos, sin = RotaryEmbedding(head_dim=16, max_seq_len=32)(32)
    x = torch.randn(2, 4, 32, 16)
    torch.testing.assert_close(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1))


def test_swiglu_formula():
    mlp = SwiGLU(8, 24)
    x = torch.randn(3, 8)
    expected = mlp.w2(F.silu(mlp.w1(x)) * mlp.w3(x))
    torch.testing.assert_close(mlp(x), expected)


def test_attention_matches_sdpa(small_cfg):
    torch.manual_seed(0)
    attn = Attention(small_cfg).double()
    x = torch.randn(2, 12, small_cfg.dim, dtype=torch.float64)
    cos, sin = RotaryEmbedding(small_cfg.head_dim, 12)(12)
    rep = small_cfg.n_heads // small_cfg.n_kv_heads
    bsz, seq_len, _ = x.shape

    def split_heads(y, n_heads):
        return y.view(bsz, seq_len, n_heads, small_cfg.head_dim).transpose(1, 2)

    q = apply_rope(split_heads(attn.wq(x), small_cfg.n_heads), cos.double(), sin.double())
    k = apply_rope(split_heads(attn.wk(x), small_cfg.n_kv_heads), cos.double(), sin.double())
    v = split_heads(attn.wv(x), small_cfg.n_kv_heads)
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = attn.wo(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1))
    torch.testing.assert_close(attn(x, cos, sin), expected)


def test_gqa_equals_full_attention_with_repeated_kv_heads(small_cfg):
    gqa = Llama(small_cfg)
    mha_cfg = ModelConfig(**{**small_cfg.__dict__, "n_kv_heads": small_cfg.n_heads})
    mha = Llama(mha_cfg)
    rep = small_cfg.n_heads // small_cfg.n_kv_heads
    state = gqa.state_dict()
    n_kv, head_dim, dim = small_cfg.n_kv_heads, small_cfg.head_dim, small_cfg.dim
    for key in list(state):
        if key.endswith("wk.weight") or key.endswith("wv.weight"):
            heads = state[key].view(n_kv, head_dim, dim)
            state[key] = heads.repeat_interleave(rep, dim=0).view(n_kv * rep * head_dim, dim)
    mha.load_state_dict(state)
    x, _ = token_pair()
    torch.testing.assert_close(gqa(x), mha(x))


def test_model_rejects_unknown_attention_impl():
    with pytest.raises(ValueError):
        ModelConfig(attn_impl="flash")

def test_weight_tying(small_cfg):
    model = Llama(small_cfg)
    assert model.lm_head.weight is model.tok_embeddings.weight
    before = model.lm_head.weight[0, 0].item()
    with torch.no_grad():
        model.tok_embeddings.weight[0, 0] += 1.0
    assert model.lm_head.weight[0, 0].item() == pytest.approx(before + 1.0)


def test_param_count_matches_formula(small_cfg):
    configs = [
        small_cfg,
        ModelConfig(),
        ModelConfig(n_kv_heads=8),
        ModelConfig(vocab_size=512, dim=64, n_layers=3, n_heads=4, n_kv_heads=1, hidden_dim=192),
    ]
    for cfg in configs:
        assert count_parameters(Llama(cfg)) == param_count_formula(cfg)


def test_initial_loss_is_near_log_vocab_size(small_cfg):
    x, y = token_pair()
    loss = Llama(small_cfg)(x, y)[1]
    assert math.log(256) - 0.5 < loss.item() < math.log(256) + 0.5


def test_loss_equals_manual_cross_entropy(small_cfg):
    x, y = token_pair()
    logits, loss = Llama(small_cfg)(x, y)
    expected = -logits.log_softmax(-1).gather(-1, y.unsqueeze(-1)).mean()
    torch.testing.assert_close(loss, expected)


def test_causal_mask_blocks_future_tokens(small_cfg):
    x, _ = token_pair()
    x_future_changed = x.clone()
    x_future_changed[:, 6:] = (x_future_changed[:, 6:] + 37) % 256
    model = Llama(small_cfg).eval()
    with torch.no_grad():
        a, b = model(x), model(x_future_changed)
    torch.testing.assert_close(a[:, :6], b[:, :6])
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_every_parameter_gets_a_finite_gradient(small_cfg):
    x, y = token_pair()
    model = Llama(small_cfg)
    model(x, y)[1].backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name


def test_gradients_pass_finite_differences():
    torch.manual_seed(0)
    cfg = ModelConfig(dim=8, n_layers=1, n_heads=2, n_kv_heads=1, hidden_dim=16, max_seq_len=4)
    model = Llama(cfg).double()
    x, y = token_pair()
    x, y = x[:, :4], y[:, :4]
    weight = model.layers[0].attention.wq.weight.detach().requires_grad_(True)

    def loss_with(weight):
        return torch.func.functional_call(model, {"layers.0.attention.wq.weight": weight}, (x, y))[1]

    assert torch.autograd.gradcheck(loss_with, (weight,))


def test_checkpoint_round_trip(small_cfg, tmp_path):
    model = Llama(small_cfg)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path / "ckpt.pt", model, optimizer, 7)
    loaded, ckpt = load_checkpoint(tmp_path / "ckpt.pt")
    x, _ = token_pair()
    assert ckpt["iter"] == 7
    torch.testing.assert_close(loaded(x), model(x))


def test_model_rejects_unknown_recompute_mode():
    with pytest.raises(ValueError):
        ModelConfig(recompute="sometimes")


@pytest.mark.parametrize("mode", ["full", "alternate", "attention", "ffn"])
def test_recomputation_keeps_loss_and_gradients(small_cfg, mode):
    torch.manual_seed(0)
    reference = Llama(small_cfg)
    recomputed = Llama(ModelConfig(**{**small_cfg.__dict__, "recompute": mode}))
    recomputed.load_state_dict(reference.state_dict())
    tokens, targets = token_pair()
    reference(tokens, targets)[1].backward()
    recomputed(tokens, targets)[1].backward()
    for (name, expected), (other_name, actual) in zip(reference.named_parameters(), recomputed.named_parameters()):
        assert name == other_name
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-4, atol=1e-6)

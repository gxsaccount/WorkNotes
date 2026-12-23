import pytest
import torch

pytest.importorskip("triton", reason="Triton is only installed in the GPU environment")

from llm_training_lab.flash_attention import flash_attention_forward
from llm_training_lab.model import Llama, ModelConfig, eager_attention

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def make_qkv(n_heads, n_kv_heads, seq_len, head_dim, dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    batch = 3

    def split(heads):
        x = torch.randn(batch, seq_len, heads * head_dim, dtype=dtype, device=device)
        return x.view(batch, seq_len, heads, head_dim).transpose(1, 2)

    return split(n_heads), split(n_kv_heads), split(n_kv_heads)


def relative_error(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@needs_cuda
@pytest.mark.parametrize("seq_len", [1, 12, 100, 256])
@pytest.mark.parametrize("precision, tolerance", [("tf32", 2e-2), ("ieee", 1e-5)])
def test_matches_float64_reference(seq_len, precision, tolerance):
    q, k, v = make_qkv(8, 2, seq_len, 64, device="cuda")
    expected = eager_attention(q.double(), k.double(), v.double())

    out = flash_attention_forward(q, k, v, precision=precision)

    assert out.shape == expected.shape and out.is_contiguous()
    assert torch.isfinite(out).all()
    assert relative_error(out, expected) < tolerance


@needs_cuda
def test_accepts_non_contiguous_inputs_like_the_model():
    q, k, v = make_qkv(8, 2, 96, 64, device="cuda")
    out = flash_attention_forward(q, k, v)

    torch.testing.assert_close(out, flash_attention_forward(q.contiguous(), k.contiguous(), v.contiguous()))


@needs_cuda
def test_matches_attention_without_grouped_heads():
    q, k, v = make_qkv(8, 8, 128, 64, device="cuda")

    torch.testing.assert_close(flash_attention_forward(q, k, v, precision="ieee"), eager_attention(q, k, v), rtol=1e-4, atol=1e-5)


@needs_cuda
@pytest.mark.parametrize(
    "n_heads, n_kv_heads, head_dim",
    [(8, 3, 64), (7, 2, 64), (8, 2, 8), (8, 2, 12)],
)
def test_rejects_shapes_the_kernel_cannot_run(n_heads, n_kv_heads, head_dim):
    q, k, v = make_qkv(n_heads, n_kv_heads, 64, head_dim, device="cuda")

    with pytest.raises(ValueError):
        flash_attention_forward(q, k, v)


def test_rejects_unknown_precision():
    q, k, v = make_qkv(8, 2, 64, 64)

    with pytest.raises(ValueError):
        flash_attention_forward(q, k, v, precision="bf16")


@needs_cuda
@pytest.mark.parametrize("impl, tolerance", [("sdpa", 1e-5), ("triton", 2e-2)])
def test_model_output_matches_the_eager_attention(impl, tolerance):
    cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=96)
    eager = Llama(cfg).cuda()
    other = Llama(ModelConfig(**{**cfg.__dict__, "attn_impl": impl})).cuda()
    other.load_state_dict(eager.state_dict())
    tokens = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))

    with torch.no_grad():
        error = relative_error(other(tokens.cuda()), eager(tokens.cuda()))

    assert error < tolerance


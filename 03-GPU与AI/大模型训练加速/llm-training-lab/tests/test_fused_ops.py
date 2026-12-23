import pytest
import torch

pytest.importorskip("triton", reason="Triton is only installed in the GPU environment")

from llm_training_lab.fused_ops import kernel_resources, rmsnorm_forward
from llm_training_lab.model import RMSNorm

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def relative_error(actual, expected):
    return ((actual - expected).abs().max() / expected.abs().max()).item()


@needs_cuda
@pytest.mark.parametrize("shape", [(4, 32), (3, 100), (2, 6, 512), (8192, 512)])
def test_matches_float64_reference(shape):
    torch.manual_seed(0)
    norm = RMSNorm(shape[-1]).cuda()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(shape, device="cuda") * 3
    x64 = x.double()
    expected = norm.weight.double() * (x64 * torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + norm.eps))

    out, _ = rmsnorm_forward(x, norm.weight, norm.eps)

    assert out.shape == x.shape and torch.isfinite(out).all()
    assert relative_error(out, expected) < 1e-6
    torch.testing.assert_close(out, norm(x), rtol=1e-5, atol=1e-6)


@needs_cuda
def test_reports_kernel_resources():
    x = torch.randn(64, 512, device="cuda")

    _, kernel = rmsnorm_forward(x, torch.ones(512, device="cuda"), 1e-5)
    resources = kernel_resources(kernel)

    assert set(resources) == {"registers_per_thread", "spills", "shared_memory_bytes"}
    assert resources["registers_per_thread"] > 0


def test_rejects_inputs_the_kernel_cannot_read():
    weight = torch.ones(8)
    with pytest.raises(ValueError):
        rmsnorm_forward(torch.randn(4, 16), weight, 1e-5)
    with pytest.raises(ValueError):
        rmsnorm_forward(torch.randn(8, 4).t(), weight, 1e-5)
    with pytest.raises(ValueError):
        rmsnorm_forward(torch.randn(4, 8), weight, 1e-5, block_size=4)
    with pytest.raises(ValueError):
        rmsnorm_forward(torch.randn(4, 8), weight, 1e-5, block_size=12)

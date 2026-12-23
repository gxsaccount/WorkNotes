"""Software emulation of float8 quantization: round a tensor to a float8 format and measure what the rounding costs."""

import math

import torch

FLOAT8_FORMATS = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def amax_scale(x, dtype, dim=None, margin=1.0):
    """Scale that maps the largest magnitude in `x` to the largest finite value of `dtype`, times `margin`.

    `dim` gives one scale along those dimensions instead of one for the whole tensor.
    """
    largest = x.abs().amax(dim=dim, keepdim=dim is not None)
    return torch.finfo(dtype).max * margin / largest


def fake_quantize(x, dtype, scale=None):
    """`x` rounded to `dtype` and converted back to its own dtype. Values that overflow become 0, as they are not representable.

    `scale` broadcasts against `x`: values are multiplied by it before rounding and divided by it after.
    """
    if scale is None:
        scale = torch.ones((), device=x.device)
    scaled = x * scale
    # The cast itself is not consistent about overflow: some builds saturate, others give inf or NaN.
    rounded = scaled.clamp(-torch.finfo(dtype).max, torch.finfo(dtype).max).to(dtype).float()
    rounded = torch.where(overflows(scaled, dtype), torch.zeros_like(rounded), rounded)
    return rounded / scale


def overflows(scaled, dtype):
    """A value overflows when it does not round to the largest finite value anymore.

    Values up to half a step above the largest value still round to it; x * scale lands there for the largest value of x.
    """
    info = torch.finfo(dtype)
    step = info.eps * 2 ** math.floor(math.log2(info.max))
    return scaled.abs() > info.max + step / 2


def quantization_stats(x, dtype, scale=None):
    """Relative error of the rounded tensor, the share of values that overflow, and the share of nonzero values rounded to 0."""
    scaled = x * (1 if scale is None else scale)
    return {
        "relative_error": ((fake_quantize(x, dtype, scale) - x).norm() / x.norm()).item(),
        "overflow_share": overflows(scaled, dtype).float().mean().item(),
        "zeroed_share": ((scaled.to(dtype) == 0) & (x != 0)).float().mean().item(),
    }


def weight_block_scale(weight, dtype, block=128):
    """One scale per `block` x `block` block of a [out_features, in_features] weight."""
    if weight.dim() != 2 or any(size % block for size in weight.shape):
        raise ValueError("weight must be two-dimensional with both sizes divisible by the block size")
    blocks = weight.abs().view(weight.shape[0] // block, block, weight.shape[1] // block, block)
    return amax_scale(blocks, dtype, dim=(1, 3))


def expand_block_scale(scale, block):
    """One scale per block, expanded to one scale per element of the original [out_features, in_features] weight."""
    return scale.expand(scale.shape[0], block, scale.shape[2], block).reshape(scale.shape[0] * block, scale.shape[2] * block)


def token_group_scale(x, dtype, group=128):
    """One scale per `group` consecutive elements of the last dimension, as DeepSeek-V3 uses for activations."""
    if x.shape[-1] % group:
        raise ValueError("the last dimension must be divisible by the group size")
    return amax_scale(x.reshape(-1, group), dtype, dim=1).reshape(*x.shape[:-1], x.shape[-1] // group)


def expand_group_scale(scale, group):
    """One scale per group of elements, expanded to one scale per element."""
    return scale.repeat_interleave(group, dim=-1)

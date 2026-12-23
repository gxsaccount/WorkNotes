"""Fused RMSNorm forward written in Triton: one kernel reads a row, normalizes it, scales it and writes it. Forward only."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, weight_ptr, out_ptr, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    inv_rms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * n_cols + cols, x * inv_rms * weight, mask=mask)


def rmsnorm_forward(x, weight, eps, num_warps=4, block_size=None):
    """Same result as the model's RMSNorm forward for a contiguous `x` whose last dimension matches `weight`.

    `block_size` is the width each thread block handles; it must be a power of two of at least the row width.
    `num_warps` is the number of warps, 32 threads each, per thread block. Both decide how many values a thread holds.
    Returns the output and the compiled kernel.
    """
    if x.dim() == 0 or x.shape[-1] != weight.numel():
        raise ValueError("the last dimension of x must equal the size of weight")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    n_cols = x.shape[-1]
    if block_size is None:
        block_size = triton.next_power_of_2(n_cols)
    if block_size < n_cols or block_size & (block_size - 1):
        raise ValueError("block_size must be a power of two of at least the row width")
    out = torch.empty_like(x)
    kernel = _rmsnorm_kernel[(x.numel() // n_cols,)](x, weight, out, n_cols, eps, BLOCK=block_size, num_warps=num_warps)
    return out, kernel


def kernel_resources(kernel):
    """Registers per thread, register spills and shared memory per block of a compiled Triton kernel.

    A value is None when the installed Triton does not report it.
    """
    resources = {}
    for name, attribute in (("registers_per_thread", "n_regs"), ("spills", "n_spills")):
        resources[name] = getattr(kernel, attribute, None)
    metadata = getattr(kernel, "metadata", None)
    resources["shared_memory_bytes"] = getattr(metadata, "shared", None)
    return resources

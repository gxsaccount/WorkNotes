"""FlashAttention forward for causal attention with grouped query heads, written in Triton. Forward only, no autograd."""

import torch
import triton
import triton.language as tl

PRECISIONS = ("tf32", "ieee")
# One pipeline stage: the default of 3 buffers several key and value tiles in shared memory, and a 256-row query block no longer fits.


@triton.jit
def _attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_ob,
    stride_om,
    stride_oh,
    stride_od,
    n_query_heads,
    n_kv_heads,
    seq_len,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // n_query_heads
    head = pid_bh % n_query_heads
    kv_head = head // (n_query_heads // n_kv_heads)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < seq_len

    q = tl.load(
        q_ptr + batch * stride_qb + head * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None],
        other=0.0,
    )

    # Online softmax: the running maximum m_i and the running sum l_i let each key block
    # be folded into the accumulator without writing the full score matrix.
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = k_ptr + batch * stride_kb + kv_head * stride_kh
    v_base = v_ptr + batch * stride_vb + kv_head * stride_vh
    # Causal mask: a query block only attends to key blocks up to its own position.
    for start_n in range(0, (pid_m + 1) * BLOCK_M, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_kv = start_n + offs_n
        mask_kv = offs_kv < seq_len

        k = tl.load(k_base + offs_kv[None, :] * stride_km + offs_d[:, None] * stride_kd, mask=mask_kv[None, :], other=0.0)
        qk = tl.dot(q, k, input_precision=PRECISION) * (scale * 1.4426950408889634)
        allowed = (offs_m[:, None] >= offs_kv[None, :]) & mask_kv[None, :]
        qk = tl.where(allowed, qk, -1.0e6)

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_new[:, None]
        p = tl.exp2(qk)
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(v_base + offs_kv[:, None] * stride_vm + offs_d[None, :] * stride_vd, mask=mask_kv[:, None], other=0.0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc, input_precision=PRECISION)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_base = o_ptr + batch * stride_ob + offs_m[:, None] * stride_om + head * stride_oh
    tl.store(o_base + offs_d[None, :] * stride_od, acc, mask=mask_m[:, None])


def flash_attention_forward(q, k, v, precision="tf32", block_m=64, block_n=64, num_warps=4, num_stages=1):
    """Causal attention. q is [batch, n_heads, seq, head_dim], k and v are [batch, n_kv_heads, seq, head_dim].
    Returns [batch, seq, n_heads * head_dim] so the result feeds the output projection without a transpose."""
    if q.dim() != 4 or k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("q must be [batch, n_heads, seq, head_dim] and k, v must be [batch, n_kv_heads, seq, head_dim]")
    if q.shape[1] % k.shape[1] != 0:
        raise ValueError("the number of query heads must be a multiple of the number of KV heads")
    if precision not in PRECISIONS:
        raise ValueError("precision must be one of {}".format(PRECISIONS))
    batch, n_heads, seq_len, head_dim = q.shape
    if head_dim < 16 or head_dim & (head_dim - 1):
        raise ValueError("head_dim must be a power of two and at least 16")

    out = torch.empty((batch, seq_len, n_heads * head_dim), device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(seq_len, block_m), batch * n_heads)
    _attention_kernel[grid](
        q,
        k,
        v,
        out,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        out.stride(0),
        out.stride(1),
        head_dim,
        out.stride(2),
        n_heads,
        k.shape[1],
        seq_len,
        head_dim ** -0.5,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        PRECISION=precision,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out

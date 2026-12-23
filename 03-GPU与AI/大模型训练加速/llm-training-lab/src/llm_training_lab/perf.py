import torch
from torch import nn

A100_FLOPS_PER_SM = {"fp32": 64 * 2 * 1.41e9, "tf32": 156e12 / 108}


def flops_per_token(model, seq_len):
    """FLOPs for one token in one training step, forward and backward, matrix multiplications only."""
    linear = sum(2 * m.out_features * m.in_features for m in model.modules() if isinstance(m, nn.Linear))
    cfg = model.cfg
    scores = 2 * 2 * cfg.n_heads * cfg.head_dim * seq_len * cfg.n_layers
    return 3 * (linear + scores)


def peak_flops(device_name, n_sms, tf32):
    """Dense peak for one A100 SM count, or None on other GPUs."""
    if "A100" not in device_name:
        return None
    return A100_FLOPS_PER_SM["tf32" if tf32 else "fp32"] * n_sms


def mfu(flops_per_step, step_time_s, peak):
    return None if peak is None else flops_per_step / step_time_s / peak

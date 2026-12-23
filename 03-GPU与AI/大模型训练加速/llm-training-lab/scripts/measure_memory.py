"""Break down where memory goes in one training step."""

import argparse
from collections import defaultdict

import torch
from torch.autograd.graph import saved_tensors_hooks

from llm_training_lab.model import Llama, ModelConfig


def breakdown_by_shape(model, tokens):
    """Bytes kept alive by autograd between forward and backward, grouped by tensor shape."""
    bytes_by_shape = defaultdict(int)

    def pack(tensor):
        bytes_by_shape[tuple(tensor.shape)] += tensor.numel() * tensor.element_size()
        return tensor

    with saved_tensors_hooks(pack, lambda tensor: tensor):
        model(tokens[:, :-1], tokens[:, 1:])[1]
        return bytes_by_shape


def format_bytes(n):
    return f"{n / 1e9:.3f} GB"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=256)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig()
    model = Llama(cfg).to(device)
    tokens = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len + 1), device=device)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"device={device} dtype={torch.float32} params={sum(p.numel() for p in model.parameters())}")
    print(f"[formula] params {format_bytes(param_bytes)}, grads {format_bytes(param_bytes)}, "
          f"AdamW states {format_bytes(2 * param_bytes)}, total {format_bytes(4 * param_bytes)}")

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        after_model = torch.cuda.memory_allocated()
        loss = model(tokens[:, :-1], tokens[:, 1:])[1]
        torch.cuda.synchronize()
        after_forward = torch.cuda.memory_allocated()
        loss.backward()
        torch.cuda.synchronize()
        after_backward = torch.cuda.memory_allocated()
        peak_fwd_bwd = torch.cuda.max_memory_allocated()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
        optimizer.step()
        torch.cuda.synchronize()
        after_step = torch.cuda.memory_allocated()
        peak_all = torch.cuda.max_memory_allocated()
        grad_bytes = after_backward - after_model
        print(f"[measured] after model init: {format_bytes(after_model)}")
        print(f"[measured] + activations kept for backward: {format_bytes(after_forward - after_model)}")
        print(f"[measured] + grads after backward: {format_bytes(grad_bytes)}")
        print(f"[measured] + AdamW states after step: {format_bytes(after_step - after_backward)}")
        print(f"[measured] peak during forward+backward: {format_bytes(peak_fwd_bwd)}")
        print(f"[measured] peak including optimizer step: {format_bytes(peak_all)}")

    bytes_by_shape = breakdown_by_shape(model, tokens)
    total = sum(bytes_by_shape.values())
    print(f"[saved tensors] total kept for backward: {format_bytes(total)}")
    print(f"{'shape':<22} {'bytes (GB)':>11} {'share':>7}")
    for shape, n in sorted(bytes_by_shape.items(), key=lambda kv: -kv[1])[:12]:
        print(f"{str(shape):<22} {n / 1e9:>11.3f} {n / total:>6.1%}")


if __name__ == "__main__":
    main()

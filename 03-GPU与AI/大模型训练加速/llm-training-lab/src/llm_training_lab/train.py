import argparse
import json
import math
import platform
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import ByteTokenizer, get_batch, load_tokens, split_tokens
from .model import Llama, ModelConfig, count_parameters, param_count_formula, save_checkpoint


def lr_at(iter_num, warmup_iters, max_iters, max_lr, min_lr):
    if iter_num < warmup_iters:
        return max_lr * (iter_num + 1) / warmup_iters
    if iter_num >= max_iters:
        return min_lr
    ratio = (iter_num - warmup_iters) / (max_iters - warmup_iters)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * ratio))


def clip_grad_norm_(parameters, max_norm):
    grads = [p.grad for p in parameters if p.grad is not None]
    total_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in grads]), 2)
    if total_norm > max_norm:
        for g in grads:
            g.mul_(max_norm / (total_norm + 1e-6))
    return total_norm


@torch.no_grad()
def eval_loss(model, tokens, batch_size, seq_len, n_batches, device, generator):
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = get_batch(tokens, batch_size, seq_len, generator)
        total += model(x.to(device), y.to(device))[1].item()
    model.train()
    return total / n_batches


def device_info(device):
    info = {"python": platform.python_version(), "torch": torch.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
        info["cuda"] = torch.version.cuda
        info["total_memory_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 1e9, 2)
    return info


def train_step(model, optimizer, batches, grad_clip):
    """One optimizer step over one or more micro-batches.

    Each micro-batch runs backward on its own, so its activations are freed before the next one starts.
    """
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for x, y in batches:
        loss = model(x, y)[1] / len(batches)
        loss.backward()
        loss_sum = loss_sum + loss.detach()
    grad_norm = clip_grad_norm_(model.parameters(), grad_clip).item()
    optimizer.step()
    return loss_sum.item(), grad_norm


def train(args):
    if args.grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {args.grad_accum}")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tokens = load_tokens(args.data)
    train_tokens, val_tokens = split_tokens(train_tokens)
    cfg = ModelConfig(
        vocab_size=ByteTokenizer.vocab_size,
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        hidden_dim=args.hidden_dim,
        max_seq_len=args.seq_len,
    )
    model = Llama(cfg).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    run_info = {
        "device_info": device_info(device),
        "params": params,
        "params_formula": param_count_formula(cfg),
        "config": asdict(cfg),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seq_len": args.seq_len,
        "max_iters": args.max_iters,
        "dtype": "float32",
    }
    print(json.dumps(run_info, indent=2), flush=True)

    log_path = out_dir / "train_log.jsonl"
    data_gen = torch.Generator().manual_seed(args.seed + 1)
    eval_gen = torch.Generator().manual_seed(args.seed + 2)
    tokens_per_iter = args.batch_size * args.seq_len * args.grad_accum
    running_loss = 0.0
    iters_since_log = 0
    start = time.perf_counter()
    model.train()
    for iter_num in range(args.max_iters):
        lr = lr_at(iter_num, args.warmup_iters, args.max_iters, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        batches = [
            (x.to(device), y.to(device))
            for x, y in (
                get_batch(train_tokens, args.batch_size, args.seq_len, data_gen) for _ in range(args.grad_accum)
            )
        ]
        loss, grad_norm = train_step(model, optimizer, batches, args.grad_clip)
        running_loss += loss
        iters_since_log += 1

        if iters_since_log == args.log_every or iter_num == args.max_iters - 1:
            elapsed = time.perf_counter() - start
            record = {
                "iter": iter_num + 1,
                "loss": round(running_loss / iters_since_log, 4),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_per_s": round(iters_since_log * tokens_per_iter / elapsed),
                "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
                if device.type == "cuda"
                else None,
            }
            print(json.dumps(record), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            running_loss = 0.0
            iters_since_log = 0
            start = time.perf_counter()

        if (iter_num + 1) % args.eval_every == 0 or iter_num == args.max_iters - 1:
            val = eval_loss(model, val_tokens, args.batch_size, args.seq_len, args.eval_batches, device, eval_gen)
            record = {"iter": iter_num + 1, "val_loss": round(val, 4)}
            print(json.dumps(record), flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(record) + "\n")

    ckpt_path = out_dir / "ckpt.pt"
    save_checkpoint(ckpt_path, model, optimizer, args.max_iters)
    print(f"saved {ckpt_path}", flush=True)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.txt")
    p.add_argument("--out_dir", default="out/week0")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_iters", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--n_layers", type=int, default=6)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_kv_heads", type=int, default=2)
    p.add_argument("--hidden_dim", type=int, default=1536)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--min_lr", type=float, default=3e-4)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--eval_batches", type=int, default=20)
    return p


def main():
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()

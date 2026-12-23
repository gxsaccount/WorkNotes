import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ATTENTION_IMPLS = ("eager", "sdpa", "triton")
RECOMPUTE_MODES = ("none", "full", "alternate", "attention", "ffn")

@dataclass
class ModelConfig:
    vocab_size: int = 256
    dim: int = 512
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    hidden_dim: int = 1536
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    attn_impl: str = "eager"
    recompute: str = "none"

    def __post_init__(self):
        if self.attn_impl not in ATTENTION_IMPLS:
            raise ValueError("attn_impl must be one of {}".format(ATTENTION_IMPLS))
        if self.recompute not in RECOMPUTE_MODES:
            raise ValueError("recompute must be one of {}".format(RECOMPUTE_MODES))
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

    @property
    def head_dim(self):
        return self.dim // self.n_heads


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        half = (torch.float16, torch.bfloat16)
        dtype = x.dtype
        if dtype in half:
            x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(self.weight.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len, theta=10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, seq_len):
        return self.cos[:seq_len], self.sin[:seq_len]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return x * cos + rotate_half(x) * sin


def eager_attention(q, k, v):
    """Attention written as separate PyTorch ops: KV heads are copied to every query head and the score matrix is written to memory."""
    bsz, _, seq_len, _ = q.shape
    n_rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(n_rep, dim=1)
    v = v.repeat_interleave(n_rep, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device))
    scores = scores.masked_fill(~causal_mask, float("-inf"))
    probs = F.softmax(scores.float() if q.dtype in (torch.float16, torch.bfloat16) else scores, dim=-1)
    out = probs.to(q.dtype) @ v
    return out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)


def sdpa_attention(q, k, v):
    """PyTorch's fused attention. KV heads still need one copy each."""
    bsz, _, seq_len, _ = q.shape
    n_rep = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(n_rep, dim=1)
    v = v.repeat_interleave(n_rep, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.impl = cfg.attn_impl
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)

    def forward(self, x, cos, sin):
        bsz, seq_len, _ = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.impl == "triton":
            from llm_training_lab.flash_attention import flash_attention_forward

            out = flash_attention_forward(q, k, v)
        elif self.impl == "sdpa":
            out = sdpa_attention(q, k, v)
        else:
            out = eager_attention(q, k, v)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg, rope, recompute=None):
        super().__init__()
        self.recompute = cfg.recompute if recompute is None else recompute
        self.attention = Attention(cfg)
        self.feed_forward = SwiGLU(cfg.dim, cfg.hidden_dim)
        self.attention_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(self, x, cos, sin):
        mode = self.recompute
        if mode == "full":
            return checkpoint(self._block, x, cos, sin, use_reentrant=False)
        normed = self.attention_norm(x)
        if mode == "attention":
            normed = checkpoint(self.attention, normed, cos, sin, use_reentrant=False)
        else:
            normed = self.attention(normed, cos, sin)
        x = x + normed
        normed = self.ffn_norm(x)
        if mode == "ffn":
            normed = checkpoint(self.feed_forward, normed, use_reentrant=False)
        else:
            normed = self.feed_forward(normed)
        return x + normed

    def _block(self, x, cos, sin):
        x = x + self.attention(self.attention_norm(x), cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class Llama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        recompute = "full" if cfg.recompute == "alternate" else None
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.layers = nn.ModuleList(TransformerBlock(cfg, self.rope, recompute if index % 2 else None) for index in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_embeddings.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens, targets=None):
        bsz, seq_len = tokens.shape
        cos, sin = self.rope(seq_len)
        h = self.tok_embeddings(tokens)
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.norm(h)
        logits = self.lm_head(h)
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def param_count_formula(cfg):
    d, h = cfg.dim, cfg.hidden_dim
    kv = cfg.n_kv_heads / cfg.n_heads
    attention = 2 * d * d * (1 + kv)
    return cfg.vocab_size * d + cfg.n_layers * (attention + 3 * d * h + 2 * d) + d


def save_checkpoint(path, model, optimizer, iter_num):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(model.cfg),
            "iter": iter_num,
        },
        path,
    )


def load_checkpoint(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = Llama(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model, ckpt

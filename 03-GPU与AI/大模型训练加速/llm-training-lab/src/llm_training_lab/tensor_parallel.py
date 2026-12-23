"""Tensor parallelism for one transformer block, by hand on the CPU: each rank holds a slice of every weight.

The attention heads are split over the ranks and the feed-forward hidden dimension is split over the ranks. Each rank
then computes a partial result that must be summed over the ranks, and later a partial input gradient that must be
summed as well: four allreduces per block, two in the forward pass and two in the backward pass. With sequence
parallelism each allreduce becomes a reduce-scatter plus an all-gather, which moves the same bytes, and the norm and
the residual connection work on a slice of the sequence instead of the whole sequence."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from llm_training_lab.collectives import ring_all_gather, ring_all_reduce, ring_reduce_scatter
from llm_training_lab.model import apply_rope, eager_attention


def tensor_parallel_plan(n_heads, n_kv_heads, dim, hidden_dim, world):
    """What one rank takes of each dimension; raises when a dimension does not split evenly."""
    uneven = [name for name, size in (("n_heads", n_heads), ("n_kv_heads", n_kv_heads), ("dim", dim), ("hidden_dim", hidden_dim)) if size % world]
    if uneven:
        raise ValueError("tensor parallel size {} does not divide {}".format(world, ", ".join(uneven)))
    return {"n_heads": n_heads // world, "n_kv_heads": n_kv_heads // world, "dim": dim // world, "hidden_dim": hidden_dim // world}


class _SumInputGradient(torch.autograd.Function):
    """Adds the other ranks' shares to the gradient that reaches a sublayer's input.

    A rank holds only some columns of the input weight (some heads), so its backward pass produces only its share of
    the gradient of the layer input. The gradient of the residual stream has to be complete on every rank, because the
    previous layer norms it, so the shares are summed: one more allreduce per sublayer, in the backward pass.
    """

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return ring_all_reduce(grad)


class _AllReduce(torch.autograd.Function):
    """Sums the partial outputs of the ranks. Its own gradient needs no communication: a sum passes gradients on unchanged."""

    @staticmethod
    def forward(ctx, x):
        return ring_all_reduce(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def gather_sequence(x_local):
    """Puts the ranks' sequence slices (batch, sequence / world, features) back into the full sequence."""
    world = dist.get_world_size()
    bsz, shard, dim = x_local.shape
    flat = ring_all_gather(x_local.detach().reshape(-1))
    return flat.view(world, bsz, shard, dim).transpose(0, 1).reshape(bsz, world * shard, dim)


def sum_to_sequence_slice(x_full):
    """Sums a full-sequence tensor over the ranks; each rank keeps its own slice of the sequence."""
    world = dist.get_world_size()
    bsz, seq_len, dim = x_full.shape
    slices = x_full.reshape(bsz, world, seq_len // world, dim).transpose(0, 1).reshape(world, -1)
    # The ring hands out the slice after the rank's own, so the slices are shifted first.
    return ring_reduce_scatter(slices.roll(1, 0).reshape(-1)).view(bsz, seq_len // world, dim)


class _GatherSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_local):
        return gather_sequence(x_local)

    @staticmethod
    def backward(ctx, grad):
        return sum_to_sequence_slice(grad)


class _ScatterSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_full):
        return sum_to_sequence_slice(x_full)

    @staticmethod
    def backward(ctx, grad):
        return gather_sequence(grad)


def _rows(weight):
    rank, world = dist.get_rank(), dist.get_world_size()
    return weight[rank * weight.shape[0] // world : (rank + 1) * weight.shape[0] // world]


def _columns(weight):
    rank, world = dist.get_rank(), dist.get_world_size()
    return weight[:, rank * weight.shape[1] // world : (rank + 1) * weight.shape[1] // world]


class TensorParallelBlock:
    """One transformer block of the lab model with its weights split over the ranks.

    `block` is the unsplit reference and must be identical on every rank. Without sequence parallelism every rank
    receives and returns the full activations. With it every rank receives and returns its own slice of the sequence;
    the norm weights are then updated from slices of the data, so their gradients still need an allreduce.
    """

    def __init__(self, block, sequence_parallel=False):
        attention, feed_forward, world = block.attention, block.feed_forward, dist.get_world_size()
        plan = tensor_parallel_plan(attention.n_heads, attention.n_kv_heads, feed_forward.w1.weight.shape[1], feed_forward.w1.weight.shape[0], world)
        self.n_heads, self.n_kv_heads, self.head_dim = plan["n_heads"], plan["n_kv_heads"], attention.head_dim
        self.sequence_parallel = sequence_parallel
        self.shards = {
            "attention.wq.weight": _rows(attention.wq.weight).detach().clone().requires_grad_(),
            "attention.wk.weight": _rows(attention.wk.weight).detach().clone().requires_grad_(),
            "attention.wv.weight": _rows(attention.wv.weight).detach().clone().requires_grad_(),
            "attention.wo.weight": _columns(attention.wo.weight).detach().clone().requires_grad_(),
            "feed_forward.w1.weight": _rows(feed_forward.w1.weight).detach().clone().requires_grad_(),
            "feed_forward.w3.weight": _rows(feed_forward.w3.weight).detach().clone().requires_grad_(),
            "feed_forward.w2.weight": _columns(feed_forward.w2.weight).detach().clone().requires_grad_(),
        }
        # The norms act on the features of one token, so every rank needs the whole weight.
        self.norm_weights = {
            "attention_norm.weight": block.attention_norm.weight.detach().clone().requires_grad_(),
            "ffn_norm.weight": block.ffn_norm.weight.detach().clone().requires_grad_(),
        }
        self.eps = block.attention_norm.eps

    def parameters(self):
        return {**self.shards, **self.norm_weights}

    def __call__(self, x, cos, sin):
        x = x + self._sublayer(x, "attention_norm", self._attention, cos, sin)
        return x + self._sublayer(x, "ffn_norm", self._feed_forward)

    def _sublayer(self, x, norm_name, layer, *args):
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.norm_weights[norm_name + ".weight"]
        if self.sequence_parallel:
            # The projections need every token, but only of this layer's input; the residual stream stays split. The
            # backward pass of this gather sums the shares of the input gradient and scatters them again.
            normed = _GatherSequence.apply(normed)
        else:
            normed = _SumInputGradient.apply(normed)
        partial = layer(normed, *args)
        if self.sequence_parallel:
            return _ScatterSequence.apply(partial)
        return _AllReduce.apply(partial)

    def _attention(self, normed, cos, sin):
        bsz, seq_len, _ = normed.shape

        def split_heads(tensor, heads):
            return F.linear(normed, tensor).view(bsz, seq_len, heads, self.head_dim).transpose(1, 2)

        q, k, v = (split_heads(self.shards["attention.w{}.weight".format(name)], heads) for name, heads in (("q", self.n_heads), ("k", self.n_kv_heads), ("v", self.n_kv_heads)))
        return F.linear(eager_attention(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v), self.shards["attention.wo.weight"])

    def _feed_forward(self, normed):
        hidden = F.silu(F.linear(normed, self.shards["feed_forward.w1.weight"])) * F.linear(normed, self.shards["feed_forward.w3.weight"])
        return F.linear(hidden, self.shards["feed_forward.w2.weight"])

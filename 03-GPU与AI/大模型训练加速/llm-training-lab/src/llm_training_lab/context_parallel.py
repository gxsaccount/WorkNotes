"""Context parallelism: one long sequence is split between ranks, and every rank still attends over the whole sequence.

Two ways to do it. Ring attention keeps its own tokens on every rank and passes the key and value chunks around a ring.
Ulysses trades sequence for heads with an all-to-all, so that every rank holds the whole sequence for a few heads.
"""

import torch
import torch.distributed as dist

from llm_training_lab.collectives import TRAFFIC, all_to_all
from llm_training_lab.model import eager_attention

NEGATIVE_INFINITY = float("-inf")


def _pass(sends, receives):
    """Sends every tensor in `sends` ({rank: [tensor]}) and fills every tensor in `receives` ({rank: [tensor]})."""
    requests = []
    for other, tensors in sends.items():
        for tensor in tensors:
            requests.append(dist.isend(tensor, other))
            TRAFFIC.sent(tensor)
    for other, tensors in receives.items():
        for tensor in tensors:
            requests.append(dist.irecv(tensor, other))
    for request in requests:
        request.wait()


def _slots(rank, world, balanced):
    """Per chunk on this rank: (the direction in which its key and value travel, the chunk's number from its holder)."""
    if balanced:
        return [(1, lambda holder: holder), (-1, lambda holder: 2 * world - 1 - holder)]
    return [(1, lambda holder: holder)]


def _chunk(slots, index, rank, step):
    """The chunk that is on this rank at `step` in the slot `index`."""
    direction, first = slots[index]
    return first((rank - direction * step) % dist.get_world_size())


def _allowed(index, chunk, rank, slots, width):
    """Which (query, key) pairs of two chunks the causal mask keeps."""
    query_positions = slots[index][1](rank) * width + torch.arange(width)
    key_positions = chunk * width + torch.arange(width)
    return query_positions[:, None] >= key_positions[None, :]


def _every_head(tensor, queries):
    """One copy of each key or value head for every query head that uses it."""
    return tensor.repeat_interleave(queries.shape[0] // tensor.shape[0], dim=0)


def _scores(queries, keys):
    return queries @ _every_head(keys, queries).transpose(-1, -2)


def _rotate(keys, values, slots, rank, world):
    """Passes every key and value chunk on to the next rank along its way and stores what arrives in their place."""
    sends, receives, incoming = {}, {}, []
    for index, (direction, _) in enumerate(slots):
        sends.setdefault((rank + direction) % world, []).extend([keys[index].detach().contiguous(), values[index].detach().contiguous()])
        placeholders = [torch.empty_like(keys[index]), torch.empty_like(values[index])]
        incoming.append(placeholders)
        receives.setdefault((rank - direction) % world, []).extend(placeholders)
    _pass(sends, receives)
    for index in range(len(slots)):
        keys[index], values[index] = incoming[index]


def ring_attention(q, k, v, balanced=True):
    """Causal attention over a sequence that is split between the ranks.

    `q` holds this rank's tokens: (query heads, tokens, head dimension); `k` and `v` hold the same tokens with the key
    and value heads. With `balanced`, every rank holds one chunk from the first half of the sequence and one from the
    second half; otherwise it holds one contiguous part, and the ranks' parts follow each other in rank order.
    """
    return RingAttention.apply(q, k, v, balanced)


def _part(tensor, index, width):
    return tensor[:, index * width : (index + 1) * width]


class RingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, balanced):
        world, rank = dist.get_world_size(), dist.get_rank()
        slots = _slots(rank, world, balanced)
        width = q.shape[1] // len(slots)
        scale = q.shape[-1] ** -0.5
        keys = [_part(k, index, width) for index in range(len(slots))]
        values = [_part(v, index, width) for index in range(len(slots))]
        maximum = [torch.full((q.shape[0], width, 1), NEGATIVE_INFINITY) for _ in slots]
        total = [torch.zeros_like(part) for part in maximum]
        weighted = [torch.zeros_like(_part(q, index, width)) for index in range(len(slots))]
        for step in range(world):
            for held in range(len(slots)):
                chunk = _chunk(slots, held, rank, step)
                for index in range(len(slots)):
                    allowed = _allowed(index, chunk, rank, slots, width)
                    if not allowed.any():
                        continue
                    queries = _part(q, index, width)
                    scores = (_scores(queries, keys[held]) * scale).masked_fill(~allowed, NEGATIVE_INFINITY)
                    new_maximum = torch.maximum(maximum[index], scores.amax(dim=-1, keepdim=True))
                    correction = (maximum[index] - new_maximum).exp()
                    probabilities = (scores - new_maximum).exp()
                    total[index] = total[index] * correction + probabilities.sum(dim=-1, keepdim=True)
                    weighted[index] = weighted[index] * correction + probabilities @ _every_head(values[held], queries)
                    maximum[index] = new_maximum
            if step < world - 1:
                _rotate(keys, values, slots, rank, world)
        output = [weighted[index] / total[index] for index in range(len(slots))]
        ctx.save_for_backward(q, k, v, *maximum, *total, *output)
        ctx.slots, ctx.width, ctx.scale = slots, width, scale
        return torch.cat(output, dim=1)

    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, *saved = ctx.saved_tensors
        world, rank = dist.get_world_size(), dist.get_rank()
        slots, width, scale = ctx.slots, ctx.width, ctx.scale
        maximum, total, output = saved[: len(slots)], saved[len(slots) : 2 * len(slots)], saved[2 * len(slots) :]
        keys = [_part(k, index, width) for index in range(len(slots))]
        values = [_part(v, index, width) for index in range(len(slots))]
        grad_q = torch.zeros_like(q)
        # What this rank computes for a chunk joins the chunk's gradient on its way back to the rank that owns it.
        carried, rotated = {}, []
        for step in range(2 * world - 1):
            sends, receives, incoming = {}, {}, []
            if step < world:
                for held in range(len(slots)):
                    chunk = _chunk(slots, held, rank, step)
                    grad_key, grad_value = torch.zeros_like(keys[held]), torch.zeros_like(values[held])
                    for index in range(len(slots)):
                        queries = _part(q, index, width)
                        allowed = _allowed(index, chunk, rank, slots, width)
                        if not allowed.any():
                            continue
                        out = _part(grad_output, index, width)
                        scores = (_scores(queries, keys[held]) * scale).masked_fill(~allowed, NEGATIVE_INFINITY)
                        probabilities = (scores - maximum[index]).exp() / total[index]
                        # The gradient of a score needs the attention output of the whole row, not of this chunk alone.
                        whole = output[index]
                        grad_scores = probabilities * (out @ _every_head(values[held], queries).transpose(-1, -2) - (out * whole).sum(dim=-1, keepdim=True))
                        grad_scores = grad_scores * scale
                        grad_q[:, index * width : (index + 1) * width] += grad_scores @ _every_head(keys[held], queries)
                        heads = values[held].shape[0]
                        grad_key += (grad_scores.transpose(-1, -2) @ queries).view(heads, -1, width, queries.shape[-1]).sum(dim=1)
                        grad_value += (probabilities.transpose(-1, -2) @ out).view(heads, -1, width, queries.shape[-1]).sum(dim=1)
                    carried[chunk] = [mine + new for mine, new in zip(carried.get(chunk, [0, 0]), [grad_key, grad_value])]
            if step < world - 1:
                _rotate_in(keys, values, slots, rank, world, sends, receives, incoming)
            if step > 0:
                for index, (direction, first) in enumerate(slots):
                    # A gradient leaves a rank once that rank has added its own part to it: the owner passes it on after
                    # one step, every later rank one step after it arrived and after its own part is ready.
                    for hops in range(1, world):
                        if step == (world if hops == 1 else world + hops - 1):
                            sends.setdefault((rank - direction) % world, []).extend(carried[first((rank + direction * hops) % world)])
                            chunk = first((rank + direction * (hops + 1)) % world)
                            buffers = [torch.zeros_like(keys[index]), torch.zeros_like(values[index])]
                            incoming.append((chunk, buffers))
                            receives.setdefault((rank + direction) % world, []).extend(buffers)
            _pass(sends, receives)
            for chunk, buffers in incoming:
                if chunk is None:
                    rotated.append(buffers)
                else:
                    carried[chunk] = [mine + new for mine, new in zip(carried.get(chunk, [0, 0]), buffers)]
            for index, (keys_now, values_now) in enumerate(rotated):
                keys[index], values[index] = keys_now, values_now
            rotated = []
        grad_k, grad_v = torch.zeros_like(k), torch.zeros_like(v)
        for index, (_, first) in enumerate(slots):
            grad_key, grad_value = carried[first(rank)]
            grad_k[:, index * width : (index + 1) * width] = grad_key
            grad_v[:, index * width : (index + 1) * width] = grad_value
        return grad_q, grad_k, grad_v, None


def _rotate_in(keys, values, slots, rank, world, sends, receives, incoming):
    """The key and value pass of the backward pass: adds its transfers to `sends` and `receives`."""
    for index, (direction, _) in enumerate(slots):
        sends.setdefault((rank + direction) % world, []).extend([keys[index].detach().contiguous(), values[index].detach().contiguous()])
        buffers = [torch.empty_like(keys[index]), torch.empty_like(values[index])]
        incoming.append((None, buffers))
        receives.setdefault((rank - direction) % world, []).extend(buffers)


class _Scatter(torch.autograd.Function):
    """(heads, my tokens, dimension) becomes (heads / world, all tokens, dimension)."""

    @staticmethod
    def forward(ctx, x):
        ctx.world = dist.get_world_size()
        return _swap(x, True, ctx.world)

    @staticmethod
    def backward(ctx, grad_output):
        return _swap(grad_output, False, ctx.world)


class _Gather(torch.autograd.Function):
    """(heads / world, all tokens, dimension) becomes (heads, my tokens, dimension)."""

    @staticmethod
    def forward(ctx, x):
        ctx.world = dist.get_world_size()
        return _swap(x, False, ctx.world)

    @staticmethod
    def backward(ctx, grad_output):
        return _swap(grad_output, True, ctx.world)


def _swap(x, to_sequence, world):
    heads, tokens, dimension = x.shape
    if to_sequence:
        parts = x.reshape(world, heads // world, tokens, dimension).permute(2, 1, 0, 3)
        slices = [parts[:, :, rank, :].reshape(-1) for rank in range(world)]
        out = all_to_all(torch.stack(slices))
        return out.reshape(world, tokens, heads // world, dimension).permute(2, 0, 1, 3).reshape(heads // world, world * tokens, dimension)
    parts = x.reshape(heads, world, tokens // world, dimension).permute(1, 2, 0, 3)
    slices = [parts[rank].reshape(-1) for rank in range(world)]
    out = all_to_all(torch.stack(slices))
    return out.reshape(world, tokens // world, heads, dimension).permute(0, 2, 1, 3).reshape(world * heads, tokens // world, dimension)


def ulysses_attention(q, k, v):
    """Causal attention with the sequence split between the ranks: (heads, my tokens, head dimension) each.

    Every rank sends each part of its heads to one rank, attends over the whole sequence for the heads it received,
    and sends the results back. It needs at least as many heads (of each of q, k and v) as there are ranks.
    """
    if any(t.shape[0] < dist.get_world_size() for t in (q, k, v)):
        raise ValueError("ulysses_attention needs at least as many heads as ranks")
    whole = [_Scatter.apply(t) for t in (q, k, v)]
    out = eager_attention(whole[0][None], whole[1][None], whole[2][None])
    heads, dimension = whole[0].shape[0], whole[0].shape[2]
    return _Gather.apply(out.view(out.shape[1], heads, dimension).transpose(0, 1))


def ring_work(world, balanced=True):
    """Token pairs each rank scores at each step of the ring, in units of one pair of half-chunks.

    A chunk's key and value are compared with every chunk of queries on the rank that the causal mask allows.
    """
    chunks = 2 * world if balanced else world
    width = 1.0 if balanced else 2.0
    held = lambda rank: [rank, 2 * world - 1 - rank] if balanced else [rank]
    table = []
    for rank in range(world):
        per_step = []
        for step in range(world):
            pairs = 0
            for query in held(rank):
                for key in range(chunks):
                    on_this_rank = key in [(rank - step) % world, 2 * world - 1 - ((rank + step) % world)] if balanced else key == (rank - step) % world
                    if not on_this_rank or key > query:
                        continue
                    pairs += width * width if key < query else width * (width + 1) / 2
            per_step.append(pairs)
        table.append(per_step)
    return table


def reference_parts(rank, world, balanced, heads=8, kv_heads=4, dimension=8, tokens=8):
    """For checks: attention over a whole sequence of `world * tokens` tokens on one process, this rank's share of
    its inputs and gradients, and a fixed random weight per output element."""
    torch.manual_seed(3)
    q, k, v = (torch.randn(size, world * tokens, dimension, requires_grad=True) for size in (heads, kv_heads, kv_heads))
    out = eager_attention(q[None], k[None], v[None]).view(world * tokens, heads, dimension).transpose(0, 1)
    weights = torch.randn_like(out)
    (out * weights).sum().backward()
    if balanced:
        half = tokens // 2
        mine = torch.cat([torch.arange(rank * half, (rank + 1) * half), torch.arange((2 * world - 1 - rank) * half, (2 * world - rank) * half)])
    else:
        mine = torch.arange(rank * tokens, (rank + 1) * tokens)
    local = [t[:, mine].detach().clone().requires_grad_(True) for t in (q, k, v)]
    return local, [t.grad[:, mine] for t in (q, k, v)], out.detach()[:, mine], weights[:, mine]


def relative_error(got, expected):
    return ((got - expected).abs().max() / expected.abs().max()).item()

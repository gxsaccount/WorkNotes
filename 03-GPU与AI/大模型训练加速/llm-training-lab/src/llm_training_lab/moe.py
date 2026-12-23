"""Mixture-of-experts feed-forward layers: top-k routing, the load-balancing loss, token dropping, and expert parallelism
with hand-written all-to-all on CPU processes."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, TRAFFIC
from llm_training_lab.distributed import run_workers
from llm_training_lab.model import Llama, ModelConfig


def top_k_routing(logits, top_k):
    """`logits` is [tokens, experts]. Returns the index of the `top_k` experts chosen for every token and their weights:
    a softmax over the chosen logits only."""
    chosen = torch.topk(logits, top_k, dim=-1)
    return chosen.indices, torch.softmax(chosen.values.float(), dim=-1)


def load_balance_loss(logits, expert_index):
    """The auxiliary loss of Switch Transformers, divided by top_k so that uniform routing gives 1 for any top_k.

    For every expert it multiplies the share of assignments it received by the share of router probability it received.
    Both shares are 1 / experts when routing is uniform; an expert that is chosen often and also rated highly costs more.
    """
    n_experts = logits.shape[-1]
    assignments = F.one_hot(expert_index, n_experts).sum(dim=1).float()
    chosen_share = assignments / assignments.sum(dim=1, keepdim=True)
    probability_share = torch.softmax(logits.float(), dim=-1).mean(dim=0)
    return n_experts * (chosen_share.mean(dim=0) * probability_share).sum()


def expert_counts(expert_index, n_experts):
    """How many token-expert assignments each expert receives."""
    return torch.bincount(expert_index.reshape(-1), minlength=n_experts)


def dropped_assignments(counts, capacity_factor, top_k):
    """Assignments an expert cannot take once it holds `capacity_factor` times the uniform share.

    The uniform share is tokens * top_k / experts: what every expert would get if routing were perfectly even.
    """
    uniform = counts.sum().float() / counts.numel()
    return (counts.float() - capacity_factor * uniform).clamp(min=0)


class MoEFeedForward(nn.Module):
    """Several SwiGLU experts; every token goes to `top_k` of them and their outputs are mixed by the router weights.

    `capacity_factor` of None keeps every assignment. Otherwise an expert takes at most `capacity_factor` times the
    uniform share, the assignments with the highest router weight first; the dropped ones add nothing to the token.
    `last_counts` holds the assignments per expert of the last forward pass and `last_aux_loss` the load-balancing loss
    scaled by `aux_weight`: the layer returns its output only, so the surrounding block needs no change.
    """

    def __init__(self, dim, hidden_dim, n_experts=8, top_k=2, capacity_factor=None, aux_weight=0.0):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k must be between 1 and n_experts")
        self.n_experts, self.top_k, self.capacity_factor, self.aux_weight = n_experts, top_k, capacity_factor, aux_weight
        self.logit_bias = nn.Parameter(torch.zeros(n_experts))
        self.gate = nn.Linear(dim, n_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(n_experts, hidden_dim, dim))
        self.w3 = nn.Parameter(torch.empty(n_experts, hidden_dim, dim))
        self.w2 = nn.Parameter(torch.empty(n_experts, dim, hidden_dim))
        for weight in (self.w1, self.w3, self.w2):
            nn.init.normal_(weight, mean=0.0, std=0.02)
        self.last_counts = None
        self.last_aux_loss = None
        self.last_balance_loss = None

    def forward(self, x):
        bsz, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        logits = self.gate(flat) + self.logit_bias
        index, weight = top_k_routing(logits, self.top_k)
        counts = expert_counts(index, self.n_experts)
        self.last_counts = counts
        capacity = None if self.capacity_factor is None else self.capacity_factor * flat.shape[0] * self.top_k / self.n_experts
        out = torch.zeros_like(flat)
        self.last_kept = 0
        for expert in range(self.n_experts):
            tokens, slots = (index == expert).nonzero(as_tuple=True)
            if tokens.numel() == 0:
                continue
            if capacity is not None and tokens.numel() > capacity:
                keep = weight[tokens, slots].argsort(descending=True)[: int(capacity)]
                tokens, slots = tokens[keep], slots[keep]
            self.last_kept += tokens.numel()
            inputs = flat[tokens]
            hidden = F.silu(F.linear(inputs, self.w1[expert])) * F.linear(inputs, self.w3[expert])
            out.index_add_(0, tokens, F.linear(hidden, self.w2[expert]) * weight[tokens, slots, None])
        balance = load_balance_loss(logits, index)
        self.last_balance_loss = balance.detach()
        self.last_aux_loss = balance * self.aux_weight if self.aux_weight else out.new_zeros(())
        return out.view(bsz, seq_len, dim)


def moe_model(cfg, n_experts=8, top_k=2, expert_hidden=768, capacity_factor=None, aux_weight=0.0, layers=None):
    """The lab model with its feed-forward layers replaced by mixture-of-experts layers (`layers`: the indices to replace)."""
    model = Llama(cfg)
    for i, block in enumerate(model.layers):
        if layers is None or i in layers:
            block.feed_forward = MoEFeedForward(cfg.dim, expert_hidden, n_experts, top_k, capacity_factor, aux_weight)
    return model


def moe_loss(model, tokens, targets):
    """Cross-entropy plus the load-balancing losses of the mixture-of-experts layers, as stored by their last forward pass."""
    loss = model(tokens, targets)[1]
    for block in model.layers:
        if isinstance(block.feed_forward, MoEFeedForward) and block.feed_forward.last_aux_loss.requires_grad:
            loss = loss + block.feed_forward.last_aux_loss
    return loss


def routing_shares(model):
    """Per mixture-of-experts layer: the share of all assignments that went to its busiest and to its least used expert."""
    rows = []
    for block in model.layers:
        if isinstance(block.feed_forward, MoEFeedForward):
            counts = block.feed_forward.last_counts.float()
            rows.append({"max_share": (counts.max() / counts.sum()).item(), "min_share": (counts.min() / counts.sum()).item()})
    return rows


def expert_parallel_times(tokens_per_rank, hidden, expert_hidden, top_k, world, link, dtype_bytes=2, peak_flops=312e12):
    """Per rank and per mixture-of-experts layer: the time of the two all-to-alls (dispatch and combine) on `link`, and of the
    expert computation when every rank has the same number of assignments.

    Each all-to-all sends (world - 1) / world of the `top_k` vectors per token to other ranks, one link per rank sending
    and receiving at once. Each assignment costs 6 * hidden * expert_hidden floating-point operations.
    """
    sent = (world - 1) / world * top_k * tokens_per_rank * hidden * dtype_bytes
    all_to_all = LATENCY_S[link] + sent / BANDWIDTH_BYTES_PER_S[link]
    compute = top_k * tokens_per_rank * 6 * hidden * expert_hidden / peak_flops
    return {"communication_s": 2 * all_to_all, "compute_s": compute, "ratio": 2 * all_to_all / compute, "bytes_sent_per_all_to_all": sent, "time_per_assignment_s": 6 * hidden * expert_hidden / peak_flops}


def communication_compute_ratio(expert_hidden, link, dtype_bytes=2, peak_flops=312e12):
    """Communication time over computation time of a mixture-of-experts layer, leaving out the latency and the (world - 1) / world
    factor. It depends on the expert width alone: not on the number of tokens, of experts chosen per token, of ranks, nor on the hidden size."""
    return dtype_bytes * peak_flops / (3 * expert_hidden * BANDWIDTH_BYTES_PER_S[link])


def expert_stage_times(assignments_per_rank, time_per_assignment, dispatch_s, combine_s):
    """Timeline of one mixture-of-experts layer in expert parallelism: every rank waits for the dispatch, the busiest rank sets the
    time of the expert computation, then every rank waits for the combine."""
    busiest = max(assignments_per_rank)
    mean = sum(assignments_per_rank) / len(assignments_per_rank)
    expert = busiest * time_per_assignment
    return {"dispatch_s": dispatch_s, "expert_s": expert, "combine_s": combine_s, "total_s": dispatch_s + expert + combine_s, "imbalance": busiest / mean}


def _exchange(sending, receiving_counts, world, rank):
    """All-to-all written with point-to-point calls: sends `sending[target]` (rows; missing or empty for nothing) to every
    other rank, and receives from rank `source` a tensor with `receiving_counts[source]` rows of the same shape.
    Returns what was received, in rank order, with None where nothing came."""
    sample = next(iter(sending.values()), None)
    row_shape, dtype = ((), torch.float32) if sample is None else (sample.shape[1:], sample.dtype)
    requests, received = [], [None] * world
    for target in range(world):
        if target != rank and target in sending and sending[target].shape[0]:
            requests.append(dist.isend(sending[target].contiguous(), target))
            TRAFFIC.sent(sending[target])
    for source in range(world):
        if source != rank and receiving_counts[source] > 0:
            received[source] = torch.empty(int(receiving_counts[source]), *row_shape, dtype=dtype)
            requests.append(dist.irecv(received[source], source))
    for request in requests:
        request.wait()
    return received


def _exchange_counts(counts, world, rank):
    """Tells every other rank one number; returns the number every other rank told this one."""
    requests = []
    incoming = torch.zeros(world, dtype=torch.long)
    for other in range(world):
        if other != rank:
            requests.append(dist.isend(counts[other : other + 1].clone(), other))
            TRAFFIC.sent(counts[other : other + 1])
    for other in range(world):
        if other != rank:
            requests.append(dist.irecv(incoming[other : other + 1], other))
    for request in requests:
        request.wait()
    return incoming


def _expert_outputs(inputs, expert_ids, module):
    """Applies to every row the SwiGLU expert named by its `expert_ids` entry."""
    out = torch.zeros_like(inputs)
    for expert in expert_ids.unique().tolist():
        mask = expert_ids == expert
        hidden = torch.nn.functional.silu(torch.nn.functional.linear(inputs[mask], module.w1[expert])) * torch.nn.functional.linear(inputs[mask], module.w3[expert])
        out[mask] = torch.nn.functional.linear(hidden, module.w2[expert])
    return out


def _expert_parallel_worker(rank, world, module, tokens_per_rank, seed):
    """Rank `rank` of expert parallelism. It routes its own tokens with the same router every rank holds, sends each token vector
    to the ranks that hold its experts, applies the experts it holds to what it receives, and sends the results back.

    Expert e lives on rank e // (n_experts / world).
    """
    torch.manual_seed(seed + rank)
    n_experts, top_k, dim = module.n_experts, module.top_k, module.gate.in_features
    x = torch.randn(tokens_per_rank, dim)
    expected = module(x.unsqueeze(0))[0]
    index, weight = top_k_routing(module.gate(x) + module.logit_bias, top_k)
    flat_index = index.reshape(-1)
    destination = torch.div(flat_index, n_experts // world, rounding_mode="floor")
    TRAFFIC.reset()

    rows_to = {target: (destination == target).nonzero(as_tuple=True)[0] for target in range(world)}
    local = rows_to.pop(rank)
    counts = torch.tensor([rows_to[target].numel() if target in rows_to else 0 for target in range(world)], dtype=torch.long)

    # Dispatch: the counts first, then for every assignment the token vector and the number of its expert.
    incoming_counts = _exchange_counts(counts, world, rank)
    vectors = {target: x[rows // top_k] for target, rows in rows_to.items()}
    ids = {target: flat_index[rows] for target, rows in rows_to.items()}
    incoming_vectors = _exchange(vectors, incoming_counts, world, rank)
    incoming_ids = _exchange(ids, incoming_counts, world, rank)
    sources = [source for source in range(world) if incoming_vectors[source] is not None]
    received_vectors = torch.cat([incoming_vectors[source] for source in sources])
    received_ids = torch.cat([incoming_ids[source] for source in sources])

    output = torch.zeros_like(x)
    output.index_add_(0, local // top_k, _expert_outputs(x[local // top_k], flat_index[local], module) * weight.reshape(-1, 1)[local])

    # Combine: the results go back the way the vectors came, so both sides already know the row counts.
    start, results = 0, {}
    for source in sources:
        rows = int(incoming_counts[source])
        results[source] = _expert_outputs(received_vectors[start : start + rows], received_ids[start : start + rows], module)
        start += rows
    returned = _exchange(results, counts, world, rank)
    for target, rows in rows_to.items():
        output.index_add_(0, rows // top_k, returned[target] * weight.reshape(-1, 1)[rows])
    error = ((output - expected).norm() / expected.norm()).item()

    # The built-in all_to_all takes one equally sized part per rank: every rank pads every message to the longest one and
    # sends the padding too. gloo cannot run it, so it is only costed: the padding bytes are computed, not sent.
    longest = torch.tensor([max(tensor.shape[0] for tensor in vectors.values())])
    dist.all_reduce(longest, op=dist.ReduceOp.MAX)
    return {
        "relative_error": error,
        "bytes_sent": TRAFFIC.bytes,
        "messages_sent": TRAFFIC.messages,
        "assignments_sent": int(counts.sum()) + local.numel(),
        "assignments_sent_remote": int(counts.sum()),
        "assignments_received": received_ids.numel(),
        "longest_message": int(longest),
        "padded_vector_bytes": (world - 1) * int(longest) * dim * 4,
    }


def expert_parallel_moe(module, world=4, tokens_per_rank=64, seed=0):
    """Expert parallelism on `world` CPU processes. Per rank: the error against the same layer on one process, the bytes and
    messages it sent with point-to-point calls, and the bytes a padded built-in all_to_all would send for the vectors alone."""
    return run_workers(_expert_parallel_worker, world, module, tokens_per_rank, seed)



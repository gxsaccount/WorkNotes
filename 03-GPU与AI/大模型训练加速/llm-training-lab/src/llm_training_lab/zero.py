"""ZeRO by hand: the optimizer state split over the ranks (ZeRO-1 and ZeRO-2), and the parameters split as well (ZeRO-3, the idea behind FSDP)."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.autograd.graph import saved_tensors_hooks
from torch.func import functional_call

from llm_training_lab.collectives import TRAFFIC, ring_all_gather, ring_all_reduce, ring_reduce_scatter

MIXED_PRECISION_BYTES = 16  # per parameter: fp32 master copy 4, 16-bit copy 2, 16-bit gradient 2, Adam m 4, Adam v 4


def memory_ledger(parameters, world):
    """Bytes one rank holds for parameters and optimizer state in mixed precision; activations are not included.

    The optimizer state is 12 bytes per parameter (fp32 master copy, m, v). ZeRO-1 splits it, ZeRO-2 also the 16-bit
    gradients, ZeRO-3 also the parameters. Gradients are counted only where they stay after the step: a training loop
    that keeps `.grad` on every parameter adds 2 bytes per parameter to the first three rows.
    """
    full = MIXED_PRECISION_BYTES * parameters
    return {
        "DDP": full,
        "ZeRO-1": 4 * parameters + 12 * parameters / world,
        "ZeRO-2": 2 * parameters + 14 * parameters / world,
        "ZeRO-3": full / world,
    }


def gather_shards(shard):
    """Concatenates every rank's equally long shard, in rank order."""
    return ring_all_gather(shard).reshape(-1).contiguous()


def sum_to_shard(flat):
    """Sums `flat`, which is `world` times as long as a shard, over the ranks and returns the slice this rank owns.

    The ring in `collectives` hands out the slice after the rank's own, so the input is shifted first.
    """
    world = dist.get_world_size()
    return ring_reduce_scatter(flat.reshape(world, -1).roll(1, 0).reshape(-1))


def adamw_step(parameters, gradients, state, lr, betas, eps, weight_decay):
    """One AdamW update with the same arithmetic as torch.optim.AdamW; `state` keeps m, v and the step count by position."""
    for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
        if gradient is None:
            continue
        moment = state.setdefault(index, {"m": torch.zeros_like(parameter), "v": torch.zeros_like(parameter), "steps": 0})
        moment["steps"] += 1
        moment["m"].mul_(betas[0]).add_(gradient, alpha=1 - betas[0])
        moment["v"].mul_(betas[1]).addcmul_(gradient, gradient, value=1 - betas[1])
        m_hat = moment["m"] / (1 - betas[0] ** moment["steps"])
        v_hat = moment["v"] / (1 - betas[1] ** moment["steps"])
        parameter.mul_(1 - lr * weight_decay)
        parameter.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)


class ShardedAdamW:
    """AdamW whose m and v live only on the rank that owns the parameters they belong to.

    Stage 1 allreduces the gradients, as DeepSpeed does, so that the communication can start bucket by bucket during
    the backward pass. Stage 2 reduce-scatters them. Each rank then updates its own part of the parameters, and the
    parts are gathered so that every rank can run the next forward pass.
    """

    def __init__(self, stage, parameters, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        if stage not in (1, 2):
            raise ValueError("stage must be 1 or 2")
        self.stage, self.lr, self.betas, self.eps, self.weight_decay = stage, lr, betas, eps, weight_decay
        self.parameters = list(parameters)
        self.sizes = [parameter.numel() for parameter in self.parameters]
        self.world = dist.get_world_size()
        self.shard_size = math.ceil(sum(self.sizes) / self.world)
        self.state, self.bytes_sent, self.messages = {}, 0, 0

    def step(self):
        """Updates the parameters from their `.grad`, which hold this rank's own batch gradients."""
        TRAFFIC.reset()
        world, shard_size = self.world, self.shard_size
        start = dist.get_rank() * shard_size
        flat = torch.zeros(world * shard_size)
        offset = 0
        for size, parameter in zip(self.sizes, self.parameters):
            flat[offset : offset + size] = parameter.grad.reshape(-1)
            offset += size
        reduced = ring_all_reduce(flat) / world if self.stage == 1 else sum_to_shard(flat) / world
        gradient_start = 0 if self.stage == 1 else start

        # The owned part of every parameter, as views into one buffer so that the update is visible when it is gathered.
        updated = torch.zeros_like(flat)
        owned, gradients, offset = [], [], 0
        for size, parameter in zip(self.sizes, self.parameters):
            low, high = max(offset, start), min(offset + size, start + shard_size)
            if low < high:
                view = updated[low:high]
                view.copy_(parameter.detach().reshape(-1)[low - offset : high - offset])
                owned.append(view)
                gradients.append(reduced[low - gradient_start : high - gradient_start])
            else:
                owned.append(None)
                gradients.append(None)
            offset += size
        adamw_step(owned, gradients, self.state, self.lr, self.betas, self.eps, self.weight_decay)
        self.gradient_bytes = TRAFFIC.bytes

        gathered = gather_shards(updated[start : start + shard_size])
        offset = 0
        for size, parameter in zip(self.sizes, self.parameters):
            parameter.data.copy_(gathered[offset : offset + size].view_as(parameter))
            offset += size
        self.bytes_sent, self.messages = TRAFFIC.bytes, TRAFFIC.messages
        self.parameter_bytes = self.bytes_sent - self.gradient_bytes


def default_groups(module):
    """Parameter names grouped into units: the embedding, each transformer layer, the final norm, the output layer."""
    groups = {}
    for name, _ in module.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] == "layers" else parts[0]
        groups.setdefault(key, []).append(name)
    return list(groups.values())


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard):
        ctx.set_materialize_grads(False)
        return gather_shards(shard)

    @staticmethod
    def backward(ctx, grad_full):
        if grad_full is None:
            return None
        return sum_to_shard(grad_full)


class _Unit:
    """One group of parameters: every rank holds one equally long shard of their concatenation.

    `members` maps a module prefix, such as `layers.0`, to its parameters by name relative to that module.
    """

    def __init__(self, shard):
        self.shard, self.members, self.size = shard, {}, 0

    def add(self, prefix, name, shape):
        self.members.setdefault(prefix, {})[name[len(prefix) + 1 :]] = (self.size, shape, math.prod(shape))
        self.size += math.prod(shape)


def unit_prefix(name):
    parts = name.split(".")
    return ".".join(parts[:2]) if parts[0] == "layers" else parts[0]


class FSDPModel:
    """ZeRO-3 on one model. The parameters are grouped into units; each rank stores one shard of every unit.

    The forward pass gathers a unit right before the module that owns it runs, and drops the gathered copy afterwards.
    The backward pass needs the weights again: the saved-tensor hooks below gather a unit a second time when its first
    weight is needed. The gradient of a unit is summed over the ranks and split by the backward pass, so the optimizer
    step needs no communication at all.
    """

    def __init__(self, module, groups, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.module, self.lr, self.betas, self.eps, self.weight_decay = module, lr, betas, eps, weight_decay
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.groups, self.state, self._unit_of = [], {}, {}
        units_of = {}
        for names in groups:
            parameters = [module.get_parameter(name) for name in names]
            unit = _Unit(self._shard_of(parameters))
            for name, parameter in zip(names, parameters):
                unit.add(unit_prefix(name), name, tuple(parameter.shape))
                units_of[id(parameter)] = unit
                self._unit_of[unit_prefix(name)] = unit
            self.groups.append(unit)
        # A module whose only weight is another module's (the tied output layer) runs on that unit.
        for name, parameter in module.named_parameters(remove_duplicate=False):
            if unit_prefix(name) not in self._unit_of and id(parameter) in units_of:
                self._unit_of[unit_prefix(name)] = units_of[id(parameter)]
        # The full parameters give way to the shards.
        for parameter in module.parameters():
            parameter.data = torch.empty(0)
        self._live, self._cache, self._kept = [], {}, {}
        self.bytes_sent, self.messages = 0, 0

    def _shard_of(self, parameters):
        """The flat parameters, of which this rank keeps its slice; the rest of the shard stays zero."""
        flat = torch.cat([parameter.detach().reshape(-1) for parameter in parameters])
        shard_size = math.ceil(flat.numel() / self.world)
        shard = torch.zeros(shard_size)
        start = self.rank * shard_size
        end = min(start + shard_size, flat.numel())
        shard[: end - start] = flat[start:end]
        shard.requires_grad_()
        return shard

    def __call__(self, tokens, targets=None):
        """The model's forward pass, written out unit by unit.

        The embedding is gathered once for the whole pass: the output layer uses the same weight at the end, and
        gathering it twice would cost two reduce-scatters in the backward pass. This is the price of tied weights.
        """
        self._cache.clear()
        self._live = []
        module = self.module
        with saved_tensors_hooks(self._pack, self._unpack):
            hidden = self._run("tok_embeddings", tokens, keep=True)
            cos, sin = module.rope(tokens.shape[1])
            for index in range(len(module.layers)):
                hidden = self._run("layers.{}".format(index), hidden, cos, sin)
            hidden = self._run("norm", hidden)
            logits = self._run("lm_head", hidden)
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, module.cfg.vocab_size), targets.reshape(-1))

    def _run(self, prefix, *args, keep=False):
        unit = self._unit_of[prefix]
        index = self.groups.index(unit)
        full = self._kept.get(index)
        if full is None:
            full = self._kept[index] = _Gather.apply(unit.shard)
        # The units whose gathered copy exists right now. A unit's memory is reused by the next one, so entries for
        # units already dropped would match the wrong tensors.
        self._live = [(f.data_ptr(), f.numel() * f.element_size(), i) for i, f in self._kept.items()]
        if not keep:
            del self._kept[index]
        # A module that only borrows another module's weight (the tied output layer) runs with that module's parameters.
        members = unit.members.get(prefix) or next(iter(unit.members.values()))
        params = {name: full[offset : offset + size].view(shape) for name, (offset, shape, size) in members.items()}
        return functional_call(self.module.get_submodule(prefix), params, args)

    def _pack(self, tensor):
        address = tensor.data_ptr()
        for base, nbytes, index in self._live:
            if base <= address < base + nbytes:
                return (index, (address - base) // tensor.element_size(), tuple(tensor.shape), tuple(tensor.stride()))
        return tensor

    def _unpack(self, packed):
        if not isinstance(packed, tuple):
            return packed
        index, offset, shape, stride = packed
        if index not in self._cache:
            self._cache[index] = gather_shards(self.groups[index].shard.detach())
        return self._cache[index].as_strided(shape, stride, offset)

    def step(self):
        """AdamW on every shard; the gradients were already summed and split by the backward pass."""
        TRAFFIC.reset()
        with torch.no_grad():
            for index, unit in enumerate(self.groups):
                gradient = unit.shard.grad / self.world if unit.shard.grad is not None else None
                state = self.state.setdefault(index, {})
                adamw_step([unit.shard], [gradient], state, self.lr, self.betas, self.eps, self.weight_decay)
                unit.shard.grad = None
        self.bytes_sent, self.messages = 0, 0

"""Running one process per rank on the CPU. gloo stands in for NCCL: the collectives behave the same, their timing does not describe GPUs."""

import queue
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank, fn, world_size, init_method, results, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=180))
    try:
        results.put((rank, _plain(fn(rank, world_size, *args))))
    finally:
        dist.destroy_process_group()


def run_workers(fn, world_size, *args):
    """Runs fn(rank, world_size, *args) in one process per rank and returns what each rank returned, in rank order.

    An exception in any rank stops the run and is raised here.
    """
    context = mp.get_context("spawn")
    results = context.Queue()
    with tempfile.TemporaryDirectory() as directory:
        # Results are read while the workers run: a worker that put more than the pipe holds on the queue cannot exit otherwise.
        processes = mp.spawn(_worker, args=(fn, world_size, "file://{}/init".format(directory), results, args), nprocs=world_size, join=False)
        collected = {}
        while not processes.join(timeout=0.05):
            _drain(collected, results, world_size, 0)
        _drain(collected, results, world_size, 60)
    return [collected[rank] for rank in range(world_size)]


def _drain(collected, results, expected, timeout):
    while len(collected) < expected:
        try:
            rank, value = results.get(timeout=timeout)
        except queue.Empty:
            if timeout:
                raise TimeoutError("a rank did not return its result within {} seconds".format(timeout))
            return
        collected[rank] = value

def _plain(value):
    """Replaces every tensor by nested lists: a tensor put on the queue lives in shared memory that goes away with the worker."""
    if isinstance(value, torch.Tensor):
        return {"__tensor__": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    return value


def to_tensors(value):
    """The inverse of what a worker returns: turns the nested lists back into tensors."""
    if isinstance(value, dict) and "__tensor__" in value:
        return torch.tensor(value["__tensor__"], dtype=getattr(torch, value["dtype"].split(".")[-1]))
    if isinstance(value, dict):
        return {key: to_tensors(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_tensors(item) for item in value)
    return value

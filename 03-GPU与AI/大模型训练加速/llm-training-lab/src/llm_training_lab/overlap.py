"""Overlap of communication with computation: an event simulation of chunked communication against sequential computation on
two resources (a compute engine and a copy engine), and CUDA streams that put copies or kernels on separate GPU queues."""

import time

import torch

KINDS = ("compute", "copy")


def simulate_schedule(jobs, compute_slowdown=0.0, copy_slowdown=0.0):
    """Runs `jobs` on two resources, one job at a time on each: kind "compute" or "copy".

    A job is {"name", "kind", "ms", "after": [names]}: it starts once the jobs in `after` have finished and its resource is
    free; among the jobs that could start, the one listed first goes. While both resources are busy, the compute job takes
    1 + `compute_slowdown` times longer and the copy job 1 + `copy_slowdown` times longer. Times are in milliseconds.
    """
    slowdown = {"compute": compute_slowdown, "copy": copy_slowdown}
    index = {}
    for job in jobs:
        if job["kind"] not in KINDS:
            raise ValueError("unknown kind {}".format(job["kind"]))
        if job["name"] in index:
            raise ValueError("duplicate name {}".format(job["name"]))
        if job["ms"] < 0:
            raise ValueError("negative duration {}".format(job["name"]))
        index[job["name"]] = job
    for job in jobs:
        for name in job["after"]:
            if name not in index:
                raise ValueError("{} waits for the unknown job {}".format(job["name"], name))

    # Critical path: the longest chain of durations, whatever the resources do.
    path = {job["name"]: 0.0 for job in jobs}
    for _ in range(len(jobs)):  # a job may be listed before the jobs it waits for, so repeat until nothing changes
        changed = False
        for job in jobs:
            value = job["ms"] + max([path[name] for name in job["after"]] or [0.0])
            changed = changed or value > path[job["name"]]
            path[job["name"]] = value
        if not changed:
            break
    critical_path = max(path.values()) if path else 0.0

    pending = [job["name"] for job in jobs]
    waiting = {job["name"]: set(job["after"]) for job in jobs}  # jobs it still waits for
    start, end = {}, {}
    running = {kind: None for kind in KINDS}  # name, remaining base milliseconds
    now = 0.0
    while pending or any(running.values()):
        for kind in KINDS:
            if running[kind] is None:
                for name in pending:
                    if index[name]["kind"] == kind and not waiting[name]:
                        running[kind] = [name, index[name]["ms"]]
                        start[name] = now
                        pending.remove(name)
                        break
        active = [kind for kind in KINDS if running[kind] is not None]
        if not active:
            now = min(end[name] for job in pending for name in waiting[job])
            continue
        step = min(running[kind][1] * (1 + slowdown[kind]) if len(active) == 2 else running[kind][1] for kind in active)
        now += step
        for kind in active:
            running[kind][1] -= step / (1 + slowdown[kind]) if len(active) == 2 else step
            if running[kind][1] <= 1e-9:
                name = running[kind][0]
                end[name] = now
                running[kind] = None
                for other in waiting.values():
                    other.discard(name)
    lane_totals = [sum(job["ms"] for job in jobs if job["kind"] == kind) for kind in KINDS]
    return {
        "makespan_ms": max(end.values()) if end else 0.0,
        "start": start,
        "end": end,
        "critical_path_ms": critical_path,
        "lower_bound_ms": max([critical_path] + lane_totals),
    }


def chunked_comm_jobs(n_chunks, total_bytes, compute_ms, bandwidth, latency_ms):
    """`n_chunks` pieces of computation back to back, each followed by sending its share of `total_bytes` at `bandwidth`
    bytes per second after `latency_ms`. The copy of a piece waits for that piece's computation only."""
    jobs = [{"name": "compute {}".format(i), "kind": "compute", "ms": compute_ms / n_chunks, "after": ["compute {}".format(i - 1)] if i else []} for i in range(n_chunks)]
    for i in range(n_chunks):
        jobs.append({"name": "copy {}".format(i), "kind": "copy", "ms": latency_ms + total_bytes / n_chunks / bandwidth * 1000, "after": ["compute {}".format(i)]})
    return jobs


def serial_jobs(jobs):
    """The same jobs with every copy waiting for the last computation: nothing overlaps."""
    last = [job["name"] for job in jobs if job["kind"] == "compute"][-1]
    return [dict(job, after=[last] + job["after"]) if job["kind"] == "copy" else job for job in jobs]


def schedule_summary(schedule):
    """End of the last computation, end of the last copy, and how long copies still ran after the last computation ended."""
    compute_end = max([schedule["end"][name] for name in schedule["end"] if name.startswith("compute")] or [0.0])
    copy_end = max([schedule["end"][name] for name in schedule["end"] if name.startswith("copy")] or [0.0])
    return {"end_ms": schedule["makespan_ms"], "compute_end_ms": compute_end, "copy_end_ms": copy_end, "copy_after_compute_ms": max(0.0, copy_end - compute_end)}


def overlap_table(n_chunks, total_bytes, compute_ms, bandwidth, latency_ms, compute_slowdown, copy_slowdown=0.0):
    """One schedule without overlap, one with perfect overlap, and one where sharing memory slows the computation."""
    jobs = chunked_comm_jobs(n_chunks, total_bytes, compute_ms, bandwidth, latency_ms)
    table = {}
    for name, job_list, slow in (("不重叠", serial_jobs(jobs), (0.0, 0.0)), ("理想重叠", jobs, (0.0, 0.0)), ("有争用", jobs, (compute_slowdown, copy_slowdown))):
        schedule = simulate_schedule(job_list, *slow)
        table[name] = schedule_summary(schedule)
        table[name]["critical_path_ms"] = schedule["critical_path_ms"]
    table["saved_fraction"] = 1 - table["有争用"]["end_ms"] / table["不重叠"]["end_ms"] if table["不重叠"]["end_ms"] else 0.0
    return table


def intersection_ms(first, second):
    """Total length of the overlaps of two lists of (start, end) intervals in milliseconds."""
    total, i, j = 0.0, 0, 0
    first, second = sorted(first), sorted(second)
    while i < len(first) and j < len(second):
        total += max(0.0, min(first[i][1], second[j][1]) - max(first[i][0], second[j][0]))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


def run_streams(mode, compute, copy, stages):
    """Puts `stages` rounds of one `compute(stream)` and one `copy(stream)` call on GPU queues and measures them.

    mode "同一条流": both on the default queue, compute then copy, so nothing overlaps.
    mode "两条流，不加依赖": compute on one queue and copy on another, with no link between them.
    mode "两条流，用事件依赖": copy of a round waits with a CUDA event for the compute of the same round.

    Returns the time the CPU spent submitting, the time until the GPU finished everything, and from CUDA events the
    compute time, the copy time, and how long both ran at once.
    """
    queues = {"compute": torch.cuda.Stream(), "copy": torch.cuda.Stream()}
    events = []  # kind, start event, end event

    def marked(kind, operation, queue):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        with torch.cuda.stream(queue):
            start.record(queue)
            operation(queue)
            end.record(queue)
        events.append((kind, start, end))
        return end

    torch.cuda.synchronize()
    home = torch.cuda.current_stream()
    # One time zero per queue: intervals are measured on their own queue, from its zero to the start and to the end.
    zeros = {}
    for queue in queues.values():
        queue.wait_stream(home)
        zeros[queue] = torch.cuda.Event(enable_timing=True)
        zeros[queue].record(queue)
    zeros[home] = torch.cuda.Event(enable_timing=True)
    zeros[home].record(home)
    submitted = time.perf_counter()
    for index in range(stages):
        if mode == "同一条流":
            marked("compute", compute, home)
            marked("copy", copy, home)
        elif mode == "两条流，不加依赖":
            marked("compute", compute, queues["compute"])
            marked("copy", copy, queues["copy"])
        elif mode == "两条流，用事件依赖":
            done = marked("compute", compute, queues["compute"])
            queues["copy"].wait_event(done)
            marked("copy", copy, queues["copy"])
        else:
            raise ValueError("unknown mode {}".format(mode))
    for queue in queues.values():
        home.wait_stream(queue)
    submit_ms = (time.perf_counter() - submitted) * 1000
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - submitted) * 1000

    def span(kind, start, end):
        zero = zeros[home if mode == "同一条流" else queues[kind]]
        return zero.elapsed_time(start), zero.elapsed_time(end)

    spans = {kind: [span(kind_, start, end) for kind_, start, end in events if kind_ == kind] for kind in KINDS}
    busy = {kind: sum(end - start for start, end in spans[kind]) for kind in KINDS}
    return {
        "mode": mode,
        "submit_ms": submit_ms,
        "total_ms": total_ms,
        "compute_ms": busy["compute"],
        "copy_ms": busy["copy"],
        "both_ms": intersection_ms(spans["compute"], spans["copy"]),
    }


def gpu_ms(fn, warmup=3, reps=10):
    """GPU time of one call of `fn`, averaged over `reps`, from CUDA events."""
    for _ in range(warmup):
        fn()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps

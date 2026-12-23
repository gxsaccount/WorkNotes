"""Pipeline parallelism as a schedule: which stage runs which microbatch's forward and backward when, and what that costs.

Nothing here runs a model. Each stage is a worker that handles its list of operations one after another; an operation
also waits for the operation that produces its input. The result is a timeline, the bubble it contains, and the
number of microbatch activations alive at the peak."""

FORWARD, BACKWARD, WEIGHT = "F", "B", "W"


def orders(stages, microbatches, mode, extra_warmup=0):
    """The operations of each stage in the order it runs them: (kind, microbatch), forward first to last stage.

    `gpipe` runs every forward before any backward. `1f1b` runs as many forwards as fill the pipeline, then alternates.
    `defer_weights` is 1F1B with the weight gradient (W) taken out of the backward pass (B) and done at the very end.
    `extra_warmup` is how many more microbatches the first stage keeps in flight before its first backward; later
    stages get a proportional share, because their startup wait is shorter.
    """
    if mode not in ("gpipe", "1f1b", "defer_weights"):
        raise ValueError("unknown mode: {}".format(mode))
    plan = []
    for stage in range(stages):
        if mode == "gpipe":
            ops = [(FORWARD, i) for i in range(microbatches)] + [(BACKWARD, i) for i in range(microbatches)]
        else:
            warmup = min(stages - 1 - stage + extra_warmup * (stages - stage) // stages, microbatches)
            ops = [(FORWARD, i) for i in range(warmup)]
            ops += [op for i in range(warmup, microbatches) for op in ((FORWARD, i), (BACKWARD, i - warmup))]
            ops += [(BACKWARD, i) for i in range(microbatches - warmup, microbatches)]
        if mode == "defer_weights":
            ops += [(WEIGHT, i) for i in range(microbatches)]
        plan.append(ops)
    return plan


def _inputs(kind, microbatch, stage, stages):
    """The operations whose output an operation uses."""
    needs = []
    if kind == FORWARD and stage > 0:
        needs.append((FORWARD, stage - 1, microbatch))
    if kind == BACKWARD:
        needs.append((FORWARD, stage, microbatch))
        if stage < stages - 1:
            needs.append((BACKWARD, stage + 1, microbatch))
    if kind == WEIGHT:
        needs.append((BACKWARD, stage, microbatch))
    return needs


def _waiting(op, stage, stages, finished):
    """Whether an operation still waits for the operation that produces its input."""
    return any(need not in finished for need in _inputs(*op, stage, stages))


def simulate(plan, forward, backward, weight=0.0, fill_weights=False):
    """Runs the plan and returns the end time, the bubble and the peak activations of each stage.

    `forward` and `backward` are seconds per operation, one number or one per stage; `weight` is the time of one
    weight-gradient operation, which `defer_weights` runs separately. A plan that uses a result before it exists
    raises a ValueError, so a wrong schedule cannot pass silently. With `fill_weights`, a stage that waits runs a
    weight gradient that is ready instead of idling.
    """
    plan = [list(ops) for ops in plan]
    stages = len(plan)
    forward = _per_stage(forward, stages)
    backward = _per_stage(backward, stages)
    durations = {FORWARD: forward, BACKWARD: backward, WEIGHT: [weight] * stages}
    finished, free_at, peaks, bubbles, timeline = {}, [0.0] * stages, [], [], []
    live, busy, position = [set() for _ in range(stages)], [0.0] * stages, [0] * stages
    # Stages advance as far as their inputs allow; going round and round keeps a stage from running ahead of the others.
    remaining = sum(len(ops) for ops in plan)
    while remaining:
        progressed = False
        for stage in range(stages):
            while position[stage] < len(plan[stage]):
                op, filled = plan[stage][position[stage]], False
                if _waiting(op, stage, stages, finished):
                    ready = [candidate for candidate in plan[stage][position[stage]:] if candidate[0] == WEIGHT and not _waiting(candidate, stage, stages, finished)] if fill_weights else []
                    if not ready:
                        break
                    op = ready[0]
                    plan[stage].remove(op)
                    filled = True
                kind, microbatch = op
                start = max([free_at[stage]] + [finished[need] for need in _inputs(kind, microbatch, stage, stages)])
                duration = durations[kind][stage]
                free_at[stage] = start + duration
                finished[(kind, stage, microbatch)] = free_at[stage]
                timeline.append((kind, stage, microbatch, start, free_at[stage]))
                busy[stage] += duration
                if kind == FORWARD:
                    live[stage].add(microbatch)
                if kind == BACKWARD:
                    live[stage].discard(microbatch)
                peaks_per_stage = len(live[stage])
                if len(peaks) <= stage:
                    peaks.append(0)
                peaks[stage] = max(peaks[stage], peaks_per_stage)
                position[stage] += 0 if filled else 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise ValueError("the plan waits in a circle")
    bubbles = [free_at[stage] - busy[stage] for stage in range(stages)]
    return {"end": max(free_at), "bubble": bubbles, "peak_activations": peaks, "timeline": timeline}


def bubble_fraction(stages, microbatches, forward=1.0, backward=2.0):
    """The share of its time a stage spends waiting in 1F1B: filling and draining the pipeline cost p - 1 forward-plus-backward times."""
    fill = (stages - 1) * (forward + backward)
    return fill / (microbatches * (forward + backward) + fill)


def _per_stage(value, stages):
    return [value] * stages if isinstance(value, (int, float)) else list(value)

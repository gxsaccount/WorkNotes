import math

import pytest

from llm_training_lab.collectives import BANDWIDTH_BYTES_PER_S, LATENCY_S, ring_time
from llm_training_lab.pipeline import bubble_fraction
from llm_training_lab.scaling import (
    INFINIBAND,
    NVLINK,
    all_reduce_time,
    checkpoint_overhead,
    checkpoint_time,
    data_parallel_step,
    pipeline_data_parallel_step,
    step_time,
    training_with_failures,
    utilisation,
    young_interval,
)

# Step times of the lab model measured in weeks 5 and 8.
MEASURED = [(256, 18.83e-3), (1024, 25.28e-3), (2048, 43.13e-3), (4096, 80.54e-3), (8192, 148.12e-3)]
FLOPS_PER_TOKEN, PEAK = 972810092544 / 8192, 20.222e12


def lab_step(tokens):
    return step_time(tokens, MEASURED)


def test_step_time_interpolates_between_measured_points_and_extrapolates_with_the_last_slope():
    assert step_time(256, MEASURED) == 18.83e-3
    assert step_time(512, MEASURED) == pytest.approx(18.83e-3 + (25.28e-3 - 18.83e-3) * 256 / 768)
    # A batch smaller than the smallest measured one is not faster: launching kernels sets the floor.
    assert step_time(64, MEASURED) == 18.83e-3
    assert step_time(16384, MEASURED) == pytest.approx(148.12e-3 + 2 * (148.12e-3 - 80.54e-3))
    assert step_time(8192, list(reversed(MEASURED))) == 148.12e-3


def test_strong_scaling_of_the_lab_model_stops_at_the_smallest_measured_batch():
    one = data_parallel_step(1, 8192, 0.0, lab_step)
    few, many = data_parallel_step(32, 256, 0.0, lab_step), data_parallel_step(1024, 8, 0.0, lab_step)
    # 18.83 ms of compute and 0.26 ms of ring latency per step.
    assert one["step_s"] / few["step_s"] == pytest.approx(148.12 / (18.83 + 0.2640), rel=1e-3)
    assert one["step_s"] / few["step_s"] < 148.12 / 18.83 < 8
    assert one["step_s"] / many["step_s"] == pytest.approx(148.12 / (18.83 + all_reduce_time(0, 1024) * 1e3), rel=1e-3)


def test_all_reduce_time_adds_infiniband_once_there_is_more_than_one_machine():
    local = ring_time(14e9, 8, LATENCY_S[NVLINK], BANDWIDTH_BYTES_PER_S[NVLINK])
    assert all_reduce_time(14e9, 8) == pytest.approx(local)
    assert all_reduce_time(14e9, 16) == pytest.approx(local + ring_time(14e9, 2, LATENCY_S[INFINIBAND], BANDWIDTH_BYTES_PER_S[INFINIBAND]))
    # The slow link sets the time; past a few hundred GPUs it hardly grows, because a ring sends 2 (n - 1) / n copies.
    assert all_reduce_time(14e9, 16384) < 1.1 * all_reduce_time(14e9, 1024)
    assert all_reduce_time(14e9, 16384) > all_reduce_time(14e9, 1024)
    with pytest.raises(ValueError):
        all_reduce_time(14e9, 0)


def test_communication_delays_a_step_only_beyond_what_the_backward_pass_hides():
    gradient_bytes = 3e9
    communication = ring_time(gradient_bytes, 8, LATENCY_S[NVLINK], BANDWIDTH_BYTES_PER_S[NVLINK])
    assert communication == pytest.approx(14 * 10e-6 + 1.75 * 3e9 / 300e9)
    serial = data_parallel_step(8, 8192, gradient_bytes, lambda tokens: 0.010)
    assert serial["hidden_s"] == 0 and serial["step_s"] == pytest.approx(0.010 + communication)
    overlapped = data_parallel_step(8, 8192, gradient_bytes, lambda tokens: 0.010, 0.6)
    assert overlapped["hidden_s"] == pytest.approx(0.006)
    assert overlapped["step_s"] == pytest.approx(0.010 + communication - 0.006)
    long_step = data_parallel_step(8, 8192, gradient_bytes, lambda tokens: 1.0, 0.6)
    assert long_step["exposed_s"] == 0 and long_step["step_s"] == 1.0


def test_pipeline_step_pays_the_bubble_and_reduces_only_its_own_stage():
    step = pipeline_data_parallel_step(4, 2, 8192, 8, 3.2e9, lambda tokens: 2.0)
    busy = 8 * 2.0 / 4
    assert step["compute_s"] == pytest.approx(busy / (1 - bubble_fraction(4, 8)))
    assert step["communication_s"] == pytest.approx(all_reduce_time(3.2e9 / 4, 2))
    proportional = lambda tokens: tokens * 1e-6
    eight = pipeline_data_parallel_step(4, 2, 8192, 8, 3.2e9, proportional)["compute_s"]
    thirty_two = pipeline_data_parallel_step(4, 2, 8192, 32, 3.2e9, proportional)["compute_s"]
    assert eight == pytest.approx(8192e-6 / 4 / (1 - bubble_fraction(4, 8)))
    assert thirty_two < eight  # more micro-batches, a smaller share of the pipeline filling and draining


def test_hfu_counts_recomputed_flops_that_mfu_does_not():
    plain = utilisation(45143, FLOPS_PER_TOKEN, PEAK)
    recomputed = utilisation(33967, FLOPS_PER_TOKEN, PEAK, 1 + 52.97 / 144.53)
    assert plain["mfu"] == pytest.approx(45143 * FLOPS_PER_TOKEN / PEAK) == pytest.approx(0.265, abs=0.001)
    assert plain["hfu"] == plain["mfu"]
    assert recomputed["mfu"] == pytest.approx(0.199, abs=0.001)
    assert recomputed["hfu"] == pytest.approx(recomputed["mfu"] * 1.3666, rel=1e-3)
    assert recomputed["hfu"] > recomputed["mfu"]


def test_checkpoint_time_shards_the_bytes_and_the_overhead_falls_with_the_interval():
    assert checkpoint_time(112e9, 1, 1e9) == pytest.approx(112)
    assert checkpoint_time(112e9, 8, 1e9) == pytest.approx(14)
    assert checkpoint_overhead(900, 112) == pytest.approx(112 / 1012)
    assert checkpoint_overhead(1800, 112) < checkpoint_overhead(900, 112)
    with pytest.raises(ValueError):
        checkpoint_time(112e9, 0, 1e9)


def test_without_failures_only_saving_costs_time():
    result = training_with_failures(None, 1.0, 10, 2.0, 5.0, 1020)
    assert result["kept_steps"] == 850  # 85 cycles of ten steps and a two-second save
    assert result["efficiency"] == pytest.approx(850 / 1020)
    assert result["failures"] == 0
    assert result["shares"]["lost"] == result["shares"]["restarts"] == 0


def test_the_simulated_time_adds_up_and_slower_restarts_cost_throughput():
    quick = training_with_failures(1000.0, 1.0, 10, 2.0, 5.0, 1_000_000, seed=1)
    slow = training_with_failures(1000.0, 1.0, 10, 2.0, 500.0, 1_000_000, seed=1)
    assert sum(quick["shares"].values()) == pytest.approx(1.0)
    assert sum(slow["shares"].values()) == pytest.approx(1.0)
    assert 950 < quick["failures"] < 1000
    assert slow["efficiency"] < quick["efficiency"]


def test_a_failure_loses_at_most_the_steps_since_the_last_checkpoint():
    # A failure comes every 7 steps on average, so it always lands inside a 10-step interval.
    result = training_with_failures(7.0, 1.0, 10, 0.0, 0.0, 1_000_000)
    # A failure seven steps after the checkpoint on average loses min(age, 10) steps of work out of min(age, 10) steps plus the loss.
    age = 7.0 * (1 - math.exp(-10 / 7))
    lost = 7.0 * (1 - math.exp(-10 / 7) * (1 + 10 / 7))
    assert result["shares"]["lost"] == pytest.approx(lost / age, abs=0.005)


def test_the_best_interval_in_the_simulation_is_close_to_young_s_formula():
    mtbf, step, restart = 1000.0, 1.0, 10.0
    for save in (2.0, 20.0):
        intervals = (10, 20, 40, 63, 100, 160, 320, 630)
        efficiencies = [training_with_failures(mtbf, step, interval, save, restart, 200 * mtbf)["efficiency"] for interval in intervals]
        best = intervals[efficiencies.index(max(efficiencies))]
        formula = young_interval(save, mtbf)
        assert formula == pytest.approx(math.sqrt(2 * save * mtbf))
        assert 0.5 * formula <= best <= 2 * formula


def test_a_restart_longer_than_the_lost_work_caps_efficiency():
    mtbf = 500.0
    result = training_with_failures(mtbf, 1.0, 10, 0.0, 60.0, 1_000_000, seed=3)
    # A failure lands in the middle of a checkpoint interval on average, losing five steps, and then costs a 60-second restart.
    assert result["shares"]["lost"] == pytest.approx(result["failures"] * 5 / 1_000_000, rel=0.1)
    assert result["shares"]["restarts"] == pytest.approx(result["failures"] * 60 / 1_000_000)
    assert mtbf / (mtbf + 60) - 0.015 < result["efficiency"] < mtbf / (mtbf + 60)
    # Saving five times as often saves four of the five repeated steps and changes almost nothing.
    often = training_with_failures(mtbf, 1.0, 2, 0.0, 60.0, 1_000_000, seed=3)
    assert 0 < often["efficiency"] - result["efficiency"] < 0.012

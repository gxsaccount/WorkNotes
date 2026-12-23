import pytest
import torch

from llm_training_lab.overlap import (
    chunked_comm_jobs,
    gpu_ms,
    intersection_ms,
    overlap_table,
    run_streams,
    schedule_summary,
    serial_jobs,
    simulate_schedule,
)

TWO_CHUNKS = chunked_comm_jobs(2, 2 * 5 * 1e6, 20.0, 1e9, 0.0)  # two rounds of 10 ms computation and 5 ms copying


def ends(schedule):
    return {name: round(value, 6) for name, value in schedule["end"].items()}


def test_perfect_overlap_hides_the_first_copy_behind_the_second_computation():
    schedule = simulate_schedule(TWO_CHUNKS)

    assert ends(schedule) == {"compute 0": 10.0, "copy 0": 15.0, "compute 1": 20.0, "copy 1": 25.0}
    assert schedule_summary(schedule) == {"end_ms": 25.0, "compute_end_ms": 20.0, "copy_end_ms": 25.0, "copy_after_compute_ms": 5.0}
    # The critical path is all computations followed by the last copy: no schedule can finish sooner.
    assert schedule["critical_path_ms"] == pytest.approx(25.0)
    assert schedule["lower_bound_ms"] == pytest.approx(25.0)


def test_no_overlap_adds_the_two_times():
    schedule = simulate_schedule(serial_jobs(TWO_CHUNKS))

    assert schedule["makespan_ms"] == pytest.approx(30.0)
    assert schedule_summary(schedule)["copy_after_compute_ms"] == pytest.approx(10.0)
    # The critical path is unchanged (25 ms); the copies waiting for the last computation add the other 5 ms.
    assert schedule["critical_path_ms"] == pytest.approx(25.0)


def test_contention_that_slows_only_computation_keeps_part_of_the_gain():
    # From 10 to 15 ms both run and the computation goes at half speed: 2.5 of its 10 ms. It needs 7.5 ms more, so it ends
    # at 22.5 ms; the last copy then runs alone for 5 ms.
    schedule = simulate_schedule(TWO_CHUNKS, compute_slowdown=1.0)

    assert schedule["makespan_ms"] == pytest.approx(27.5)
    assert ends(schedule)["compute 1"] == pytest.approx(22.5)


def test_contention_that_slows_both_sides_cancels_the_gain():
    # From 10 to 20 ms both run at half speed: the first copy needs 10 ms, the second computation gets 5 of its 10 ms done.
    schedule = simulate_schedule(TWO_CHUNKS, compute_slowdown=1.0, copy_slowdown=1.0)

    assert ends(schedule) == {"compute 0": 10.0, "copy 0": 20.0, "compute 1": 25.0, "copy 1": 30.0}
    assert schedule["makespan_ms"] == pytest.approx(30.0)


def test_more_chunks_cannot_go_below_the_critical_path():
    table = {}
    for chunks in (1, 2, 4, 8):
        jobs = chunked_comm_jobs(chunks, 2 * 5 * 1e6, 20.0, 1e9, 0.0)
        table[chunks] = schedule_summary(simulate_schedule(jobs))["end_ms"]

    assert table == pytest.approx({1: 30.0, 2: 25.0, 4: 22.5, 8: 21.25})
    schedule = simulate_schedule(chunked_comm_jobs(8, 2 * 5 * 1e6, 20.0, 1e9, 0.0))
    assert schedule["makespan_ms"] >= schedule["lower_bound_ms"]


def test_overlap_table_compares_the_three_schedules():
    table = overlap_table(2, 2 * 5 * 1e6, 20.0, 1e9, 0.0, compute_slowdown=1.0)

    assert table["不重叠"]["end_ms"] == pytest.approx(30.0)
    assert table["理想重叠"]["end_ms"] == pytest.approx(25.0)
    assert table["有争用"]["end_ms"] == pytest.approx(27.5)
    assert table["saved_fraction"] == pytest.approx(1 - 27.5 / 30.0)
    assert table["不重叠"]["critical_path_ms"] == pytest.approx(25.0)
    assert table["理想重叠"]["critical_path_ms"] == pytest.approx(25.0)
    assert table["有争用"]["copy_after_compute_ms"] == pytest.approx(5.0)


def test_jobs_wait_for_what_they_depend_on():
    jobs = [
        {"name": "copy", "kind": "copy", "ms": 4.0, "after": ["second"]},
        {"name": "first", "kind": "compute", "ms": 3.0, "after": []},
        {"name": "second", "kind": "compute", "ms": 3.0, "after": ["first"]},
    ]
    schedule = simulate_schedule(jobs)

    assert ends(schedule) == {"first": 3.0, "second": 6.0, "copy": 10.0}
    assert schedule["critical_path_ms"] == pytest.approx(10.0)


def test_bad_job_lists_are_rejected():
    job = {"name": "a", "kind": "compute", "ms": 1.0, "after": []}
    with pytest.raises(ValueError, match="unknown job"):
        simulate_schedule([dict(job, after=["b"])])
    with pytest.raises(ValueError, match="duplicate"):
        simulate_schedule([job, job])
    with pytest.raises(ValueError, match="unknown kind"):
        simulate_schedule([dict(job, kind="network")])


def test_intersection_counts_only_shared_time():
    assert intersection_ms([(0, 10), (20, 30)], [(5, 25)]) == 10.0
    assert intersection_ms([(0, 1)], [(2, 3)]) == 0.0
    assert intersection_ms([], [(2, 3)]) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_streams_on_the_gpu():
    a = torch.randn(1024, 1024, device="cuda")
    host = torch.zeros(4 << 20, pin_memory=True)
    device = torch.empty_like(host, device="cuda")
    compute = lambda queue: torch.mm(a, a)
    copy = lambda queue: device.copy_(host, non_blocking=True)

    same = run_streams("同一条流", compute, copy, 4)
    linked = run_streams("两条流，用事件依赖", compute, copy, 4)

    assert same["both_ms"] == 0.0
    assert same["total_ms"] >= same["compute_ms"] + same["copy_ms"] - 0.5
    assert linked["total_ms"] >= max(linked["compute_ms"], linked["copy_ms"])
    assert gpu_ms(lambda: torch.mm(a, a)) > 0.0
    with pytest.raises(ValueError, match="unknown mode"):
        run_streams("three streams", compute, copy, 1)

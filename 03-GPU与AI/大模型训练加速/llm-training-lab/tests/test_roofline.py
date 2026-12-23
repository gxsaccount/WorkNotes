import pytest

from llm_training_lab.roofline import (
    attention_matmul_cost,
    arithmetic_intensity,
    bottleneck,
    elementwise_cost,
    linear_cost,
    roofline,
)


def test_linear_cost_matches_hand_count():
    # 8192 tokens, 512 -> 512: 2 * 8192 * 512 * 512 FLOPs; input, weight and output are each read or written once
    assert linear_cost(8192, 512, 512) == (4_294_967_296, 4 * (8192 * 512 + 512 * 512 + 8192 * 512))


def test_linear_arithmetic_intensity_grows_with_tokens_up_to_a_limit():
    # 2 * t * 512 * 512 FLOPs over 4 * (2t * 512 + 512 * 512) bytes = 256 * t / (2t + 512)
    small = arithmetic_intensity(*linear_cost(256, 512, 512))
    large = arithmetic_intensity(*linear_cost(65_536, 512, 512))
    assert small == pytest.approx(256 * 256 / (2 * 256 + 512))
    assert large == pytest.approx(256 * 65_536 / (2 * 65_536 + 512))
    assert large < 128  # the limit is in_features * out_features / (2 * (in_features + out_features) * bytes)
    assert small < large


def test_attention_matmul_cost_matches_hand_count():
    flops, moved = attention_matmul_cost(32, 8, 256, 64)
    assert flops == 2 * 32 * 8 * 256 * 256 * 64
    assert moved == 4 * (2 * 32 * 8 * 256 * 64 + 32 * 8 * 256 * 256)


def test_elementwise_cost_reads_inputs_once_and_writes_outputs_once():
    # residual add on [8192, 512]: two inputs read, one output written, one add per output
    assert elementwise_cost(2 * 8192 * 512, 8192 * 512, 1) == (8192 * 512, 4 * 3 * 8192 * 512)


def test_roofline_bound_follows_the_larger_time():
    peak_flops, peak_bytes = 2.45e12, 0.46e12
    gemm = roofline(*linear_cost(8192, 512, 512), peak_flops, peak_bytes)
    assert gemm["bound"] == "compute"
    assert gemm["min_ms"] == pytest.approx(gemm["compute_ms"])
    softmax = roofline(*elementwise_cost(32 * 8 * 256 * 256, 32 * 8 * 256 * 256, 5), peak_flops, peak_bytes)
    assert softmax["bound"] == "memory"
    assert softmax["min_ms"] == pytest.approx(softmax["memory_ms"])


def test_bottleneck_changes_from_compute_to_memory_when_the_compute_peak_rises():
    flops, moved = attention_matmul_cost(32, 8, 256, 64)
    assert roofline(flops, moved, 2.45e12, 0.46e12)["bound"] == "compute"
    assert roofline(flops, moved, 18.8e12, 0.46e12)["bound"] == "memory"


def test_bottleneck_is_below_roofline_when_the_operator_is_much_slower_than_its_bound():
    flops, moved = elementwise_cost(8192 * 512, 8192 * 512, 6)
    bound_ms = roofline(flops, moved, 2.45e12, 0.46e12)["min_ms"]
    assert bottleneck(bound_ms * 1.1, flops, moved, 2.45e12, 0.46e12) == "memory"
    assert bottleneck(bound_ms * 1.2, flops, moved, 2.45e12, 0.46e12) == "memory"
    assert bottleneck(bound_ms * 1.5, flops, moved, 2.45e12, 0.46e12) == "below_roofline"

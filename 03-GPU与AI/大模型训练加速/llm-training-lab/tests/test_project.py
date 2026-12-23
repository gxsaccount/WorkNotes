import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import project_bench  # noqa: E402

from llm_training_lab.model import Llama  # noqa: E402


def step_ms(value):
    return {"step_ms": value}


def test_singles_multiply_when_kernel_times_are_missing():
    variants = {"baseline": step_ms(120.0), "fused AdamW": step_ms(100.0), "bfloat16": step_ms(60.0), "torch.compile": step_ms(80.0), "all": step_ms(40.0)}
    gain = project_bench.gain_analysis(variants)
    assert gain["single_speedup"] == {"fused AdamW": 1.2, "bfloat16": 2.0, "torch.compile": 1.5}
    assert gain["speedup_predicted"] == pytest.approx(3.6)
    assert gain["speedup_measured"] == pytest.approx(3.0)
    assert "ms_predicted_by_kind" not in gain


def kernel_times(matmul, elementwise):
    return {"ms": {"matmul": matmul, "elementwise": elementwise}, "step_ms": matmul + elementwise}


def test_kernel_time_savings_are_added():
    # Baseline: 60 ms matmul + 60 ms elementwise. bfloat16 halves matmul, torch.compile removes elementwise, fused AdamW saves 5 ms of each.
    variants = {
        "baseline": kernel_times(60.0, 60.0),
        "fused AdamW": kernel_times(55.0, 55.0),
        "bfloat16": kernel_times(30.0, 60.0),
        "torch.compile": kernel_times(60.0, 0.0),
        "all": kernel_times(35.0, 0.0),
    }
    gain = project_bench.gain_analysis(variants)
    assert gain["ms_predicted_by_kind"] == pytest.approx(30.0)
    assert gain["ms_measured"] == pytest.approx(35.0)
    assert gain["kinds"]["matmul"] == {"baseline_ms": 60.0, "final_ms": 35.0, "largest_saving_ms": 30.0}
    assert gain["kinds"]["elementwise"]["largest_saving_ms"] == 60.0
    assert gain["ms_predicted_with_fused"] == pytest.approx(30.0)


def test_fused_kernels_created_by_compile_are_added_to_the_prediction():
    def kernel_times(matmul, elementwise, fused=0.0):
        return {"ms": {"matmul": matmul, "elementwise": elementwise, "fused": fused}, "step_ms": matmul + elementwise + fused}

    variants = {
        "baseline": kernel_times(60.0, 60.0),
        "fused AdamW": kernel_times(55.0, 55.0),
        "bfloat16": kernel_times(30.0, 60.0),
        "torch.compile": kernel_times(60.0, 0.0, fused=20.0),
        "all": kernel_times(30.0, 0.0, fused=15.0),
    }
    gain = project_bench.gain_analysis(variants)
    assert gain["ms_predicted_by_kind"] == pytest.approx(30.0)
    assert gain["fused_kernels_created_ms"] == 15.0
    assert gain["ms_predicted_with_fused"] == pytest.approx(45.0)


def test_means_averages_fixed_windows():
    assert project_bench.means([1.0, 2.0, 3.0, 5.0], 2) == [1.5, 4.0]


@pytest.mark.parametrize("variant", [variant for variant in project_bench.VARIANTS if not variant[1]], ids=[variant[0] for variant in project_bench.VARIANTS if not variant[1]])
def test_make_leaves_the_adamw_implementation_to_pytorch_on_cpu(variant):
    # Passing fused=False would select the single-tensor AdamW, about 450 kernels a step instead of 11.
    _, optimizer = project_bench.make(variant, torch.device("cpu"))
    group = optimizer.param_groups[0]
    assert group["fused"] is None
    assert group["foreach"] is None


def inputs(cfg):
    torch.manual_seed(1)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))
    return x, torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))


@pytest.mark.parametrize("bfloat16", [False, True])
def test_train_step_lowers_the_loss_on_repeated_steps(small_cfg, bfloat16):
    torch.manual_seed(0)
    model = Llama(small_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = inputs(small_cfg)
    first = project_bench.train_step(model, optimizer, x, y, bfloat16)[0]
    for _ in range(20):
        last, norm, phases = project_bench.train_step(model, optimizer, x, y, bfloat16)
    assert phases is None
    assert last < first
    assert norm > 0.0


def test_float32_step_matches_a_manual_step(small_cfg):
    torch.manual_seed(0)
    model = Llama(small_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = inputs(small_cfg)
    reference = Llama(small_cfg)
    reference.load_state_dict(model.state_dict())
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)

    loss, _, _ = project_bench.train_step(model, optimizer, x, y, False)

    # The same step written with PyTorch's own gradient clipping.
    expected = reference(x, y)[1]
    expected.backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    reference_optimizer.step()
    assert loss == pytest.approx(expected.item(), rel=1e-6)
    for actual, expected_param in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(actual, expected_param, rtol=1e-4, atol=1e-6)


def test_underlying_keeps_an_uncompiled_model(small_cfg):
    model = Llama(small_cfg)
    assert project_bench.underlying(model) is model


def fake_report():
    def variant(step_ms):
        return {"step_ms": step_ms, "mfu": None, "tokens_per_s": 8000.0, "peak_gb": 1.0, "total_kernels": 10, "first_step_s": 0.1, "phase_ms": dict.fromkeys(project_bench.PHASES, step_ms / 4), "ms": dict.fromkeys(project_bench.KINDS, step_ms / 8), "total_ms": step_ms, "launch_cpu_ms": 0.5, "loss_rel_diff": 0.0, "grad_rel_diff": 0.0, "grad_rel_diff_median": 0.0, "worst_grad_tensor": "w", "worst_grad_norm": 1.0}

    return {"batch": 2, "seq_len": 16, "timed_steps": 2, "steps": 2, "speed": {"variants": {name: variant(10.0 * (i + 1)) for i, name in enumerate(project_bench.VARIANT_NAMES)}}, "gain": {"single_speedup": {}, "speedup_predicted": 1.0, "speedup_measured": 2.0}, "training": {name: {"final_loss": 1.0, "val_loss": 1.0, "grad_norm_median": 0.1, "grad_norm_max": 1.0, "peak_gb": 1.0, "loss_windows": [1.0, 0.9]} for name in ("baseline", "all")}}


def test_markdown_lists_every_speed_row():
    text = project_bench.markdown(fake_report())
    for name in project_bench.VARIANT_NAMES:
        # Four speed tables, plus the two training tables for the baseline and the final configuration.
        expected = 6 if name in ("baseline", "all") else 4
        assert text.count(f"| {name} |") == expected

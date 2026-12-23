import pytest

from llm_training_lab.activation_memory import BYTES_PER_PARAM, activation_bytes, peak_bytes
from llm_training_lab.model import ModelConfig, param_count_formula

WEEK0_MEASURED_ACTIVATIONS = 2.685e9


def test_default_config_matches_measured_activations():
    cfg = ModelConfig()
    estimated = activation_bytes(cfg, 32, 256)["total"]
    assert estimated == pytest.approx(WEEK0_MEASURED_ACTIVATIONS, rel=0.05)


def test_activations_grow_linearly_with_batch_size():
    cfg = ModelConfig()
    single = activation_bytes(cfg, 1, 64)["total"]
    assert activation_bytes(cfg, 8, 64)["total"] == pytest.approx(8 * single)


def test_scores_grow_with_the_square_of_sequence_length():
    cfg = ModelConfig()
    short = activation_bytes(cfg, 4, 64)["scores"]
    assert activation_bytes(cfg, 4, 256)["scores"] == pytest.approx(16 * short)


def test_parts_add_up():
    cfg = ModelConfig()
    parts = activation_bytes(cfg, 4, 64)
    assert parts["total"] == sum(parts[name] for name in ("feed_forward", "attention", "scores", "outside_layers"))


def test_peak_adds_parameter_states():
    cfg = ModelConfig()
    peak = peak_bytes(cfg, 4, 64)
    states = param_count_formula(cfg) * BYTES_PER_PARAM
    assert peak["parameters_gradients_optimizer"] == states
    assert peak["total"] == states + activation_bytes(cfg, 4, 64)["total"] + peak["transient"]

import pytest
import torch

from llm_training_lab.model import Llama, ModelConfig
from llm_training_lab.perf import flops_per_token, mfu, peak_flops


def test_flops_per_token_matches_hand_count():
    model = Llama(ModelConfig())
    per_layer_weights = 2 * (512 * 512) + 2 * (512 * 128) + 3 * (512 * 1536)
    forward = 2 * (per_layer_weights * 6 + 256 * 512) + 2 * 2 * 8 * 64 * 256 * 6
    assert flops_per_token(model, 256) == 3 * forward
    assert flops_per_token(model, 256) == 118_751_232


def test_flops_grow_linearly_with_sequence_length_only_through_attention():
    model = Llama(ModelConfig())
    increase = flops_per_token(model, 512) - flops_per_token(model, 256)
    assert increase == 3 * 2 * 2 * 8 * 64 * 256 * 6


@pytest.mark.parametrize(
    ("name", "sms", "tf32", "expected"),
    [
        ("NVIDIA A100-SXM4-80GB", 108, False, 19.49e12),
        ("NVIDIA A100-SXM4-80GB MIG 1g.20gb", 14, False, 19.49e12 * 14 / 108),
        ("NVIDIA A100-SXM4-80GB MIG 1g.20gb", 14, True, 156e12 * 14 / 108),
    ],
)
def test_peak_flops_on_a100(name, sms, tf32, expected):
    assert peak_flops(name, sms, tf32) == pytest.approx(expected, rel=1e-3)


def test_peak_flops_is_unknown_on_other_gpus():
    assert peak_flops("NVIDIA H100", 132, False) is None


def test_mfu_is_achieved_over_peak():
    assert mfu(5e12, 1.0, 10e12) == pytest.approx(0.5)
    assert mfu(5e12, 1.0, None) is None

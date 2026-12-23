import pytest

from llm_training_lab.model import ModelConfig


@pytest.fixture
def small_cfg():
    return ModelConfig(
        vocab_size=256,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        max_seq_len=16,
    )

"""Estimates the memory one training step needs, from the model configuration and the batch shape."""

from llm_training_lab.model import ModelConfig, param_count_formula

BYTES_PER_PARAM = 16
"""Parameter, gradient and the two AdamW states, each one float32."""
TRANSIENT_SCORE_MATRICES = 1.5
"""Score-sized buffers that are alive only while one attention is computed. Fitted on the measured peaks in week 5."""


def score_matrix_bytes(cfg, batch_size, seq_len, dtype_bytes=4):
    return score_matrix_elements(cfg, batch_size, seq_len) * dtype_bytes


def score_matrix_elements(cfg, batch_size, seq_len):
    return batch_size * cfg.n_heads * seq_len * seq_len


def activation_bytes(cfg, batch_size, seq_len, dtype_bytes=4):
    """Intermediate results that autograd keeps from the forward pass until the backward pass needs them, in bytes.

    Counts the default attention implementation, which writes the attention scores to memory. Per layer: four feed-forward
    tensors of size hidden_dim, ten tensors of size dim, and one attention score matrix.
    """
    tokens = batch_size * seq_len
    parts = {
        "feed_forward": tokens * 4 * cfg.hidden_dim,
        "attention": tokens * 10 * cfg.dim,
        "scores": score_matrix_elements(cfg, batch_size, seq_len),
    }
    parts = {name: cfg.n_layers * elements * dtype_bytes for name, elements in parts.items()}
    parts["outside_layers"] = tokens * (2 * cfg.dim + 2 * cfg.vocab_size) * dtype_bytes
    parts["total"] = sum(parts.values())
    return parts


def peak_bytes(cfg, batch_size, seq_len, dtype_bytes=4):
    """Peak memory of a training step after the first one, when the optimizer states already exist, in bytes."""
    activations = activation_bytes(cfg, batch_size, seq_len, dtype_bytes)["total"]
    transient = TRANSIENT_SCORE_MATRICES * score_matrix_bytes(cfg, batch_size, seq_len, dtype_bytes)
    states = param_count_formula(cfg) * BYTES_PER_PARAM
    return {
        "parameters_gradients_optimizer": states,
        "activations": activations,
        "transient": transient,
        "total": states + activations + transient,
    }

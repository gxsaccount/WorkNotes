"""Analytic cost of an operator (FLOPs and bytes) and the time the hardware allows for it."""

BYTES_PER_ELEMENT = 4
NEAR_ROOF = 1.25


def linear_cost(tokens, in_features, out_features):
    """A linear layer without bias: tokens x in_features times a transposed weight."""
    flops = 2 * tokens * in_features * out_features
    moved = tokens * in_features + in_features * out_features + tokens * out_features
    return flops, BYTES_PER_ELEMENT * moved


def attention_matmul_cost(batch, heads, seq_len, head_dim):
    """q @ k^T or probs @ v: both move two [batch, heads, seq_len, head_dim] tensors and one score-sized tensor."""
    vectors = 2 * batch * heads * seq_len * head_dim
    scores = batch * heads * seq_len * seq_len
    return 2 * batch * heads * seq_len * seq_len * head_dim, BYTES_PER_ELEMENT * (vectors + scores)


def elementwise_cost(read_elements, write_elements, flops_per_output):
    """An ideal single pass: every input element is read once, every output element is written once."""
    return flops_per_output * write_elements, BYTES_PER_ELEMENT * (read_elements + write_elements)


def arithmetic_intensity(flops, moved):
    return flops / moved


def roofline(flops, moved, peak_flops, peak_bytes):
    """Lower bound on the time of an operator: the larger of its compute time and its memory time."""
    compute_s = flops / peak_flops
    memory_s = moved / peak_bytes
    return {
        "compute_ms": compute_s * 1000,
        "memory_ms": memory_s * 1000,
        "min_ms": max(compute_s, memory_s) * 1000,
        "bound": "compute" if compute_s >= memory_s else "memory",
    }


def bottleneck(measured_ms, flops, moved, peak_flops, peak_bytes, tolerance=NEAR_ROOF):
    """'compute' or 'memory' when the operator runs near that limit, otherwise 'below_roofline'."""
    bound = roofline(flops, moved, peak_flops, peak_bytes)
    if measured_ms > tolerance * bound["min_ms"]:
        return "below_roofline"
    return bound["bound"]

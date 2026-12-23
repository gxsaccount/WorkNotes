import pytest
import torch

from llm_training_lab.quantization import (
    amax_scale,
    expand_block_scale,
    expand_group_scale,
    fake_quantize,
    quantization_stats,
    token_group_scale,
    weight_block_scale,
)

e4m3, e5m2 = torch.float8_e4m3fn, torch.float8_e5m2


def test_rounding_keeps_representable_values_and_the_precision_of_the_format():
    values = torch.tensor([0.0, 0.25, 1.0, 448.0])

    torch.testing.assert_close(fake_quantize(values, e4m3), values)
    # e4m3 keeps three fraction bits: 1.1 is rounded to a multiple of 1/8 above 1.
    assert fake_quantize(torch.tensor([1.1]), e4m3).item() == 1.125
    # e5m2 keeps two.
    assert fake_quantize(torch.tensor([1.1]), e5m2).item() == 1.0


@pytest.mark.parametrize("dtype, largest", [(e4m3, 448.0), (e5m2, 57344.0)])
def test_reports_overflow_and_values_rounded_to_zero(dtype, largest):
    x = torch.tensor([largest, largest * 2, 1e-6, 1.0])
    stats = quantization_stats(x, dtype)

    assert stats["overflow_share"] == pytest.approx(0.25)
    assert stats["zeroed_share"] == pytest.approx(0.25)
    assert fake_quantize(x, dtype)[1] == 0


def test_scaling_moves_small_values_into_the_normal_range():
    x = torch.tensor([1e-4, 2e-4, 3e-4])
    scale = amax_scale(x, e4m3)

    assert scale.item() == pytest.approx(448.0 / 3e-4)
    assert quantization_stats(x, e4m3)["relative_error"] == 1.0
    assert quantization_stats(x, e4m3, scale)["relative_error"] < 0.06


def test_the_largest_value_keeps_its_own_scale():
    for seed in range(5):
        x = torch.randn(100000) * 10 ** seed
        stats = quantization_stats(x, e4m3, amax_scale(x, e4m3))
        assert stats["overflow_share"] == 0
        largest = fake_quantize(x, e4m3, amax_scale(x, e4m3)).abs().max().item()
        assert largest == pytest.approx(x.abs().max().item(), rel=1e-6)


def test_margin_leaves_room_above_the_largest_value():
    x = torch.tensor([100.0, -100.0, 3.0])

    assert amax_scale(x, e4m3).item() == pytest.approx(4.48)
    assert amax_scale(x, e4m3, margin=0.5).item() == pytest.approx(2.24)


def test_weight_blocks_and_token_groups_get_one_scale_each():
    torch.manual_seed(0)
    weight = torch.randn(256, 256)
    x = torch.randn(2, 5, 256)

    blocks = weight_block_scale(weight, e4m3, block=128)
    groups = token_group_scale(x, e4m3, group=128)
    assert blocks.shape == (2, 1, 2, 1)
    assert groups.shape == (2, 5, 2)
    top_left = weight[:128, :128]
    torch.testing.assert_close(blocks[0, 0, 0, 0], amax_scale(top_left, e4m3))
    torch.testing.assert_close(groups[1, 3, 0], amax_scale(x[1, 3, :128], e4m3))

    # One scale for the whole tensor must cover the range of every block, so blocks far below the largest values lose theirs.
    weight[128:] /= 1e5
    per_tensor = quantization_stats(weight, e4m3, amax_scale(weight, e4m3))
    per_block = quantization_stats(weight, e4m3, expand_block_scale(weight_block_scale(weight, e4m3), 128))
    assert per_tensor["zeroed_share"] > 0.1
    assert per_block["zeroed_share"] == per_block["overflow_share"] == 0

    # A scale per group keeps small groups representable: e4m3 covers a range of about 2e5, 1e6 is too wide for one scale.
    x[0, 0, :128] *= 1e6
    expanded = expand_group_scale(token_group_scale(x, e4m3), 128)
    assert expanded.shape == x.shape
    small = x[0, 0, 128:]
    per_tensor = fake_quantize(x, e4m3, amax_scale(x, e4m3))[0, 0, 128:]
    assert (per_tensor == 0).float().mean() > 0.99
    assert (fake_quantize(small, e4m3, expanded[0, 0, 128:]) == 0).float().mean() == 0


def test_rejects_shapes_without_whole_blocks():
    with pytest.raises(ValueError):
        weight_block_scale(torch.randn(100, 256), e4m3)
    with pytest.raises(ValueError):
        token_group_scale(torch.randn(4, 100), e4m3)

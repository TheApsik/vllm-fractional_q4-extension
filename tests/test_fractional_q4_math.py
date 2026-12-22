# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure-torch fractional_q4 math (no vLLM required)."""

import pytest
import torch

from vllm_fractional_q4.fractional_q4_math import (
    dequantize_fractional_q4,
    dequantize_from_parts,
    dequantize_int4_affine,
    dequantize_int8,
    int4_affine_to_fractional_q4,
    pack_codes,
    quantize_fractional_q4,
    unpack_codes,
)


def _make_weight(n: int, k: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g, dtype=torch.float32)


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_pack_unpack_round_trip(group_size):
    n, k = 4, 8
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack_codes(codes)
    assert packed.shape == (n, k // 2)
    assert packed.dtype == torch.uint8
    unpacked = unpack_codes(packed)
    assert torch.equal(unpacked, codes)


def test_pack_layout_low_nibble_even_col():
    # Even column -> low nibble, odd column -> high nibble.
    codes = torch.tensor([[0x01, 0x02, 0x03, 0x0F]], dtype=torch.uint8)
    packed = pack_codes(codes)
    # byte0 = col0 | col1<<4 = 0x01 | 0x02<<4 = 0x21
    # byte1 = col2 | col3<<4 = 0x03 | 0x0F<<4 = 0xF3
    assert packed.tolist() == [[0x21, 0xF3]]
    assert torch.equal(unpack_codes(packed), codes)


def test_pack_rejects_odd_k():
    with pytest.raises(ValueError):
        pack_codes(torch.zeros(2, 3, dtype=torch.uint8))


@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_quantize_dequantize_round_trip(group_size):
    n, k = 8, 512
    x = _make_weight(n, k)
    codes, scale, offset = quantize_fractional_q4(x, group_size)
    assert codes.shape == (n, k)
    assert codes.dtype == torch.uint8
    assert codes.min() >= 0 and codes.max() <= 15
    assert scale.shape == (n, k // group_size)
    assert scale.dtype == torch.float16
    assert offset.shape == (n, k // group_size)
    assert offset.dtype == torch.float16

    dequant = dequantize_from_parts(codes, scale, offset, group_size, torch.float32)
    assert dequant.shape == x.shape
    # Each weight is rounded to the nearest code, so the absolute error is
    # bounded by half a step (scale / 2) per group, up to fp16 rounding.
    step = scale.to(torch.float32).repeat_interleave(group_size, dim=1)
    err = (dequant - x).abs()
    assert (err <= step / 2 + 1e-3).all()


def test_quantize_dequantize_matches_packed_path():
    # dequantize_fractional_q4 (packed) must equal dequantize_from_parts (codes).
    n, k, group_size = 6, 256, 64
    x = _make_weight(n, k)
    codes, scale, offset = quantize_fractional_q4(x, group_size)
    packed = pack_codes(codes)
    via_packed = dequantize_fractional_q4(packed, scale, offset, group_size, torch.float32)
    via_codes = dequantize_from_parts(codes, scale, offset, group_size, torch.float32)
    assert torch.equal(via_packed, via_codes)


def test_quantize_rejects_bad_group_size():
    x = _make_weight(4, 100)
    with pytest.raises(ValueError):
        quantize_fractional_q4(x, 64)  # 100 % 64 != 0


def test_quantize_rejects_non_2d():
    with pytest.raises(ValueError):
        quantize_fractional_q4(torch.randn(4, 4, 4), 4)


def test_dequantize_rejects_bad_group_size():
    codes = torch.zeros(4, 8, dtype=torch.uint8)
    scale = torch.zeros(4, 2, dtype=torch.float16)
    offset = torch.zeros(4, 2, dtype=torch.float16)
    with pytest.raises(ValueError):
        dequantize_from_parts(codes, scale, offset, 3, torch.float32)


def test_dequantize_dtype():
    codes = torch.arange(16, dtype=torch.uint8).reshape(1, 16)
    scale = torch.full((1, 1), 2.0, dtype=torch.float16)
    offset = torch.full((1, 1), -1.0, dtype=torch.float16)
    out = dequantize_from_parts(codes, scale, offset, 16, torch.bfloat16)
    assert out.dtype == torch.bfloat16
    # (code + offset) * scale for code in [0,15], offset=-1, scale=2 -> [-2, 28]
    expected = (torch.arange(16, dtype=torch.float32) - 1.0) * 2.0
    assert torch.allclose(out.float(), expected.to(torch.bfloat16).float())


# ---------------------------------------------------------------------------
# int4 affine (vision encoder q/k/proj/fc1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_dequantize_int4_affine_matches_reference(group_size):
    n, k = 4, 256
    g = k // group_size
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack_codes(codes)
    scale = torch.rand(n, g, dtype=torch.float16) * 0.1 + 0.01
    minv = torch.randn(n, g, dtype=torch.float16) * 0.5

    out = dequantize_int4_affine(packed, scale, minv, group_size, torch.float32)
    assert out.shape == (n, k)

    # Reference: (code * scale + min) per group
    ref = (
        codes.to(torch.float32).view(n, g, group_size)
        * scale.to(torch.float32)[:, :, None]
        + minv.to(torch.float32)[:, :, None]
    ).view(n, k)
    assert torch.allclose(out, ref, atol=1e-6)


def test_dequantize_int4_affine_dtype():
    n, k, gs = 2, 64, 32
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack_codes(codes)
    scale = torch.full((n, k // gs), 1.0, dtype=torch.float16)
    minv = torch.zeros(n, k // gs, dtype=torch.float16)
    out = dequantize_int4_affine(packed, scale, minv, gs, torch.bfloat16)
    assert out.dtype == torch.bfloat16


def test_dequantize_int4_affine_rejects_bad_group_size():
    packed = torch.zeros(2, 16, dtype=torch.uint8)
    scale = torch.zeros(2, 2, dtype=torch.float16)
    minv = torch.zeros(2, 2, dtype=torch.float16)
    with pytest.raises(ValueError):
        dequantize_int4_affine(packed, scale, minv, 3, torch.float32)


# ---------------------------------------------------------------------------
# int8 symmetric (vision encoder v_proj/fc2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_dequantize_int8_matches_reference(group_size):
    n, k = 4, 256
    g = k // group_size
    weight = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scale = torch.rand(n, g, dtype=torch.float16) * 0.1 + 0.01

    out = dequantize_int8(weight, scale, group_size, torch.float32)
    assert out.shape == (n, k)

    ref = (
        weight.to(torch.float32).view(n, g, group_size)
        * scale.to(torch.float32)[:, :, None]
    ).view(n, k)
    assert torch.allclose(out, ref, atol=1e-6)


def test_dequantize_int8_dtype():
    n, k, gs = 2, 64, 32
    weight = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    scale = torch.full((n, k // gs), 1.0, dtype=torch.float16)
    out = dequantize_int8(weight, scale, gs, torch.bfloat16)
    assert out.dtype == torch.bfloat16


def test_dequantize_int8_rejects_bad_group_size():
    weight = torch.zeros(2, 32, dtype=torch.int8)
    scale = torch.zeros(2, 2, dtype=torch.float16)
    with pytest.raises(ValueError):
        dequantize_int8(weight, scale, 3, torch.float32)


# ---------------------------------------------------------------------------
# int4 affine -> fractional_q4 conversion
# ---------------------------------------------------------------------------


def test_int4_affine_to_fractional_q4_offset():
    scale = torch.tensor([[0.5, 1.0]], dtype=torch.float16)
    minv = torch.tensor([[-1.0, 2.0]], dtype=torch.float16)
    offset = int4_affine_to_fractional_q4(scale, minv)
    assert offset.dtype == torch.float16
    expected = (minv.float() / scale.float()).to(torch.float16)
    assert torch.equal(offset, expected)


def test_int4_affine_equivalent_to_fractional_q4():
    # dequantize_int4_affine(packed, scale, min) must equal
    # dequantize_fractional_q4(packed, scale, offset=min/scale)
    n, k, gs = 4, 256, 32
    codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
    packed = pack_codes(codes)
    scale = torch.rand(n, k // gs, dtype=torch.float16) * 0.1 + 0.01
    minv = torch.randn(n, k // gs, dtype=torch.float16) * 0.5

    via_affine = dequantize_int4_affine(
        packed, scale, minv, gs, torch.float32
    )
    offset = int4_affine_to_fractional_q4(scale, minv)
    via_fq4 = dequantize_fractional_q4(
        packed, scale, offset, gs, torch.float32
    )
    # fp16 rounding of offset introduces tiny error
    assert torch.allclose(via_affine, via_fq4, atol=1e-3)

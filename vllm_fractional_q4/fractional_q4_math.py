# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch reference math for the fractional_q4 weight format.

This module depends only on ``torch`` (no vLLM), so the quantize/dequantize
round-trip can be unit-tested on CPU. The vLLM-specific loading logic lives in
:mod:`vllm_fractional_q4.fractional_q4`.

fractional_q4 is a 4-bit affine weight quantization: each group of
``group_size`` consecutive columns along the last dimension shares one
``scale`` and one ``offset`` (both stored as float16), and each weight is
encoded as a 4-bit code in ``[0, 15]`` such that
``weight ~= (code + offset) * scale``.

Codes are packed two-per-byte: the low nibble holds the even column and the
high nibble holds the odd column (``packing_order = "low_nibble_even_col"``).
"""

from __future__ import annotations

import torch

__all__ = [
    "quantize_fractional_q4",
    "pack_codes",
    "unpack_codes",
    "dequantize_from_parts",
    "dequantize_fractional_q4",
    "dequantize_int4_affine",
    "dequantize_int8",
    "int4_affine_to_fractional_q4",
]


def quantize_fractional_q4(
    x: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D float tensor to fractional_q4.

    Mirrors the QAT reference ``fractional_q4_qdq``. Returns
    ``(codes, scale, offset)`` where ``codes`` is uint8 of shape ``(n, k)``
    with values in ``[0, 15]``, and ``scale``/``offset`` are float16 of shape
    ``(n, k // group_size)``.
    """
    if x.ndim != 2:
        raise ValueError(f"expected a 2-D tensor, got shape {tuple(x.shape)}")
    n, k = x.shape
    if k % group_size != 0:
        raise ValueError(f"k={k} is not divisible by group_size={group_size}")
    x = x.float()
    rows = x.unflatten(-1, (k // group_size, group_size))
    low = rows.amin(-1, keepdim=True)
    high = rows.amax(-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2.0**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0, 15).to(torch.uint8)
    codes = codes.flatten(1)
    return (
        codes,
        scale.squeeze(-1).to(torch.float16),
        offset.squeeze(-1).to(torch.float16),
    )


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``(n, k)`` uint8 codes into ``(n, k // 2)`` uint8.

    The low nibble of each byte holds the even column and the high nibble
    holds the odd column.
    """
    if codes.ndim != 2:
        raise ValueError(f"expected a 2-D tensor, got shape {tuple(codes.shape)}")
    n, k = codes.shape
    if k % 2 != 0:
        raise ValueError(f"k={k} is odd; cannot pack 2 codes per byte")
    codes = codes.to(torch.uint8)
    even = codes[:, 0::2]
    odd = codes[:, 1::2]
    return (even | (odd << 4)).to(torch.uint8)


def unpack_codes(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpack ``(n, k // 2)`` uint8 into ``(n, k)`` uint8 codes.

    Inverse of :func:`pack_codes`: the low nibble is the even column and the
    high nibble is the odd column.
    """
    if weight_packed.ndim != 2:
        raise ValueError(
            f"expected a 2-D tensor, got shape {tuple(weight_packed.shape)}"
        )
    n, k_half = weight_packed.shape
    lo = (weight_packed & 0x0F).to(torch.uint8)
    hi = (weight_packed >> 4).to(torch.uint8)
    return torch.stack((lo, hi), dim=-1).reshape(n, k_half * 2)


def dequantize_from_parts(
    codes: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize unpacked ``codes`` with per-group scale/offset."""
    n, k = codes.shape
    if k % group_size != 0:
        raise ValueError(f"k={k} is not divisible by group_size={group_size}")
    codes = codes.to(torch.float32)
    scale = weight_scale.to(torch.float32).repeat_interleave(group_size, dim=1)
    offset = weight_offset.to(torch.float32).repeat_interleave(group_size, dim=1)
    return ((codes + offset) * scale).to(dtype)


def dequantize_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a packed fractional_q4 weight to ``dtype``.

    ``weight_packed`` is uint8 of shape ``(n, k // 2)``; ``weight_scale`` and
    ``weight_offset`` are float16 of shape ``(n, k // group_size)``. Returns a
    tensor of shape ``(n, k)`` in ``dtype``.
    """
    return dequantize_from_parts(
        unpack_codes(weight_packed), weight_scale, weight_offset, group_size, dtype
    )


def dequantize_int4_affine(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_min: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize a packed int4 affine weight to ``dtype``.

    The Muse-Glimmer vision encoder stores ``attn.{q,k,proj}`` and ``mlp.fc1``
    as int4 affine (post-training quantization): each group of ``group_size``
    columns shares a float16 ``scale`` and a float16 ``min`` (the zero point),
    and each weight is ``code * scale + min`` with a 4-bit code in ``[0, 15]``.
    ``weight_packed`` is uint8 of shape ``(n, k // 2)`` (low nibble = even
    column); ``weight_scale``/``weight_min`` are float16 of shape
    ``(n, k // group_size)``. Returns a tensor of shape ``(n, k)`` in
    ``dtype``.
    """
    codes = unpack_codes(weight_packed)
    n, k = codes.shape
    if k % group_size != 0:
        raise ValueError(f"k={k} is not divisible by group_size={group_size}")
    codes = codes.to(torch.float32).view(n, k // group_size, group_size)
    scale = weight_scale.to(torch.float32)[..., None]
    minv = weight_min.to(torch.float32)[..., None]
    return (codes * scale + minv).view(n, k).to(dtype)


def dequantize_int8(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize an int8 symmetric weight to ``dtype``.

    The Muse-Glimmer vision encoder stores ``attn.v_proj`` and ``mlp.fc2`` as
    int8 symmetric (post-training quantization): each group of ``group_size``
    columns shares a float16 ``scale`` and each weight is ``code * scale``
    with an int8 code in ``[-127, 127]``. ``weight`` is int8 of shape
    ``(n, k)``; ``weight_scale`` is float16 of shape ``(n, k // group_size)``.
    Returns a tensor of shape ``(n, k)`` in ``dtype``.
    """
    n, k = weight.shape
    if k % group_size != 0:
        raise ValueError(f"k={k} is not divisible by group_size={group_size}")
    codes = weight.to(torch.float32).view(n, k // group_size, group_size)
    scale = weight_scale.to(torch.float32)[..., None]
    return (codes * scale).view(n, k).to(dtype)


def int4_affine_to_fractional_q4(
    weight_scale: torch.Tensor,
    weight_min: torch.Tensor,
) -> torch.Tensor:
    """Convert int4 affine ``(scale, min)`` to fractional_q4 ``(scale, offset)``.

    int4 affine: ``weight = code * scale + min``.
    fractional_q4: ``weight = (code + offset) * scale = code * scale + offset * scale``.
    So ``offset = min / scale``. Returns the offset as float16.
    """
    scale = weight_scale.to(torch.float32)
    minv = weight_min.to(torch.float32)
    return (minv / scale).to(torch.float16)

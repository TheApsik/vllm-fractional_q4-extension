# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""Fused fractional_q4 W4A16 GEMM kernel (Triton).

Keeps the 4-bit weights in memory (``weight_packed`` uint8, two codes per
byte) and dequantizes them on the fly inside the GEMM, so the layer never
materializes a BF16 copy of the weight. This mirrors how vLLM's other 4-bit
formats (GPTQ / AWQ) run: quantized weights in memory, fused dequant+GEMM.

fractional_q4 is an *asymmetric* (affine) 4-bit format: each weight is
``(code + offset) * scale`` with a float16 ``offset`` (the "fractional zero
point"). That continuous offset cannot be represented as a 4-bit zero point,
so the symmetric oneDNN ``int4_gemm_w4a16`` kernel cannot be reused; this
Triton kernel dequantizes with the float16 scale/offset instead.

Checkpoint layout (what the weight loader produces, no transpose needed):
  weight_packed: [N, K // 2]   uint8   (low nibble = even k, high = odd k)
  weight_scale:  [N, K // G]   float16
  weight_offset: [N, K // G]   float16

The GEMM computed is ``out[M, N] = x[M, K] @ W[K, N]`` where
``W[k, n] = (code(k, n) + offset[n, k // G]) * scale[n, k // G]`` and
``code(k, n)`` is unpacked from ``weight_packed[n, k // 2]``. This is the
same ``x @ weight`` (i.e. ``x @ weight.T``) that vLLM's linear and LM-head
layers compute, so one kernel serves column-parallel, row-parallel and
LM-head layers alike.

The K loop loads one contiguous ``[BLOCK_M, BLOCK_K]`` activation tile and
one ``[BLOCK_N, BLOCK_K // 2]`` packed-weight tile per iteration, dequantizes
the two nibble halves and interleaves them into a single ``[BLOCK_N,
BLOCK_K]`` tile, so each iteration issues exactly one ``tl.dot``. Loading
``x`` with stride 2 (even/odd halves separately) and issuing two half-K
dots per tile is measurably slower on XPU: the strided loads defeat
pipelining and the second dot pays a fresh setup cost per tile.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _fractional_q4_gemm_kernel(
        a_ptr,  # [M, K] bf16/fp16 activations
        b_ptr,  # [N, K // 2] uint8 packed codes (checkpoint layout)
        scale_ptr,  # [N, K // G] float16
        offset_ptr,  # [N, K // G] float16
        c_ptr,  # [M, N] bf16/fp16 output
        bias_ptr,  # [N] bf16/fp16, or 0 (dummy) when HAS_BIAS is False
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,  # = K // 2
        stride_bk,  # = 1
        stride_sn,  # = K // G
        stride_sg,  # = 1
        stride_on,  # = K // G
        stride_og,  # = 1
        stride_cm,
        stride_cn,
        group_size,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # BLOCK_K is a multiple of 2 and divides group_size, so each K tile
        # stays inside one scale/offset group. The packed tile holds
        # BLOCK_K // 2 bytes per row: low nibble = even k, high = odd k.
        offs_k = tl.arange(0, BLOCK_K)
        offs_kh = tl.arange(0, BLOCK_K // 2)

        for k_start in range(0, K, BLOCK_K):
            # One contiguous activation tile and one packed-weight tile per
            # iteration, so the compiler can pipeline both loads.
            mask_k = (k_start + offs_k) < K
            a_ptrs = (
                a_ptr + offs_m[:, None] * stride_am + (k_start + offs_k)[None, :] * stride_ak
            )
            a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

            b_ptrs = (
                b_ptr + offs_n[:, None] * stride_bn + (k_start // 2 + offs_kh)[None, :] * stride_bk
            )
            b = tl.load(
                b_ptrs,
                mask=mask_n[:, None] & (k_start // 2 + offs_kh[None, :] < K // 2),
                other=0,
            )
            low = (b & 0x0F).to(a.dtype)  # even k
            high = (b >> 4).to(a.dtype)  # odd k

            g = k_start // group_size
            scale = tl.load(
                scale_ptr + offs_n * stride_sn + g * stride_sg, mask=mask_n,
                other=0.0,
            ).to(a.dtype)
            offset = tl.load(
                offset_ptr + offs_n * stride_on + g * stride_og, mask=mask_n,
                other=0.0,
            ).to(a.dtype)
            # (code + offset) * scale == code * scale + offset * scale; the
            # second term is shared by the even and odd halves. bf16 rounding
            # of the product differs from the fp32 reference by <1 ulp of the
            # dequantized weight, far below sampling noise.
            base = offset * scale
            w_even = low * scale[:, None] + base[:, None]
            w_odd = high * scale[:, None] + base[:, None]
            w = tl.interleave(w_even, w_odd)
            accumulator += tl.dot(a, tl.trans(w), out_dtype=tl.float32)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
            accumulator += bias[None, :].to(tl.float32)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(
            c_ptrs,
            accumulator.to(c_ptr.type.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _int8_gemm_kernel(
        a_ptr,  # [M, K] bf16/fp16 activations
        b_ptr,  # [N, K] int8 weights
        scale_ptr,  # [N, K // G] float16
        c_ptr,  # [M, N] bf16/fp16 output
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,  # = K
        stride_bk,  # = 1
        stride_sn,  # = K // G
        stride_sg,  # = 1
        stride_cm,
        stride_cn,
        group_size,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K

            a_ptrs = (
                a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            a = tl.load(
                a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0
            )

            # int8 weights: [BLOCK_N, BLOCK_K] from weight[n, k].
            b_ptrs = (
                b_ptr + offs_n[:, None] * stride_bn + offs_k[None, :] * stride_bk
            )
            b = tl.load(
                b_ptrs,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            codes = tl.trans(b.to(tl.int32))  # [BLOCK_K, BLOCK_N]

            # One scale group per K tile (BLOCK_K divides group_size).
            g = k_start // group_size
            scale_ptrs = scale_ptr + offs_n * stride_sn + g * stride_sg
            scale = tl.load(scale_ptrs, mask=mask_n, other=0.0).to(tl.float32)
            scale_b = tl.broadcast_to(scale[None, :], (BLOCK_K, BLOCK_N))

            # Dequantize: code * scale, then accumulate the GEMM.
            w = codes.to(tl.float32) * scale_b
            w = w.to(a.dtype)
            accumulator += tl.dot(a, w, out_dtype=tl.float32)

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(
            c_ptrs,
            accumulator.to(c_ptr.type.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def fractional_q4_gemm(
    x: torch.Tensor,  # [M, K] bf16/fp16
    weight_packed: torch.Tensor,  # [N, K // 2] uint8
    weight_scale: torch.Tensor,  # [N, K // G] float16
    weight_offset: torch.Tensor,  # [N, K // G] float16
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused fractional_q4 dequant + GEMM: ``x @ dequant(weight)``.

    Returns ``[M, N]`` in ``x``'s dtype.
    """
    assert HAS_TRITON, "Triton is required for the fractional_q4 GEMM kernel"
    assert x.ndim == 2 and x.is_contiguous()
    assert weight_packed.ndim == 2 and weight_packed.is_contiguous()
    assert weight_scale.ndim == 2 and weight_scale.is_contiguous()
    assert weight_offset.ndim == 2 and weight_offset.is_contiguous()

    M, K = x.shape
    N = weight_packed.shape[0]
    assert weight_packed.shape == (N, K // 2)
    assert K % group_size == 0
    assert weight_scale.shape == (N, K // group_size)
    assert weight_offset.shape == (N, K // group_size)

    # BLOCK_K must be a power of two, <= group_size, and divide group_size so
    # each K tile stays within one scale/offset group.
    BLOCK_K = min(128, group_size)
    if M <= 32:
        # Decode is weight-bandwidth bound: narrow BLOCK_N doubles the grid
        # (e.g. 156 -> 312 programs for N=19968) so all 256 CUs get work,
        # and 4 warps keep the dequant pipeline short.
        BLOCK_M, BLOCK_N, num_warps = 16, 64, 4
    else:
        BLOCK_M, BLOCK_N, num_warps = 64, 128, 8

    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fractional_q4_gemm_kernel[grid](
        x,
        weight_packed,
        weight_scale,
        weight_offset,
        out,
        bias if bias is not None else x,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        weight_packed.stride(0),
        weight_packed.stride(1),
        weight_scale.stride(0),
        weight_scale.stride(1),
        weight_offset.stride(0),
        weight_offset.stride(1),
        out.stride(0),
        out.stride(1),
        group_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        HAS_BIAS=bias is not None,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


def int8_gemm(
    x: torch.Tensor,  # [M, K] bf16/fp16
    weight: torch.Tensor,  # [N, K] int8
    weight_scale: torch.Tensor,  # [N, K // G] float16
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused int8 dequant + GEMM: ``x @ dequant(weight)``.

    ``weight`` is int8 of shape ``(N, K)``; ``weight_scale`` is float16 of
    shape ``(N, K // group_size)``. Each weight is ``code * scale``. Returns
    ``[M, N]`` in ``x``'s dtype.
    """
    assert HAS_TRITON, "Triton is required for the int8 GEMM kernel"
    assert x.ndim == 2 and x.is_contiguous()
    assert weight.ndim == 2 and weight.is_contiguous()
    assert weight_scale.ndim == 2 and weight_scale.is_contiguous()

    M, K = x.shape
    N = weight.shape[0]
    assert weight.shape == (N, K)
    assert K % group_size == 0
    assert weight_scale.shape == (N, K // group_size)

    # BLOCK_K must be a power of two, <= group_size, and divide group_size so
    # each K tile stays within one scale group.
    BLOCK_K = min(128, group_size)
    BLOCK_M = 64 if M > 16 else 16
    BLOCK_N = 128

    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _int8_gemm_kernel[grid](
        x,
        weight,
        weight_scale,
        out,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        weight_scale.stride(0),
        weight_scale.stride(1),
        out.stride(0),
        out.stride(1),
        group_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    if bias is not None:
        out += bias
    return out

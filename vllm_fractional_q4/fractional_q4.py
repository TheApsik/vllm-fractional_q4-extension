# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""vLLM quantization plugin for the fractional_q4 weight format.

fractional_q4 is a 4-bit affine weight quantization used by the Muse-Glimmer
QAT checkpoints (e.g. ``meta-models/Muse-Glimmer-1.5-30B-INT4``). Each group of
``group_size`` columns along the last dimension shares a float16 ``scale`` and
``offset``; each weight is a 4-bit code in ``[0, 15]`` such that
``weight ~= (code + offset) * scale``. Codes are packed two-per-byte (low nibble
= even column).

This module registers a ``fractional_q4`` :class:`QuantizationConfig` with
vLLM. The checkpoint stores packed weights. Linear layers and the LM head keep
the 4-bit packed weights in memory and dequantize them on the fly inside a
fused Triton GEMM (the same approach vLLM uses for GPTQ/AWQ), so a 4-bit model
uses ~4-bit weight memory rather than a full BF16 copy. The token embedding is
a gather rather than a GEMM, so it dequantizes to the compute dtype at load
time (the dequantized copy is small relative to the transformer layers).

fractional_q4 is asymmetric (a continuous float16 offset), so the symmetric
oneDNN ``int4_gemm_w4a16`` kernel cannot be reused; the Triton kernel in
:mod:`.fractional_q4_kernel` dequantizes with the float16 scale/offset instead.
When Triton is unavailable, linear layers and the LM head fall back to
dequantizing to the compute dtype at load time.

The pure quantize/dequantize math lives in :mod:`.fractional_q4_math` and
depends only on ``torch``.
"""

from __future__ import annotations

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    BasevLLMParameter,
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    replace_parameter,
    retire_parameter,
    set_weight_attrs,
)
from vllm.triton_utils import HAS_TRITON
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from .fractional_q4_kernel import fractional_q4_gemm, int8_gemm
from .fractional_q4_math import (
    dequantize_fractional_q4,
    dequantize_int4_affine,
    dequantize_int8,
    int4_affine_to_fractional_q4,
)

logger = init_logger(__name__)

_PACKED_QUANT_CONFIG_FILE = "packed_quant_config.json"


def _create_packed_params(
    layer: nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    params_dtype: torch.dtype,
    group_size: int,
    weight_loader,
    extra_weight_attrs: dict,
) -> None:
    """Create and register the fractional_q4 packed parameters on ``layer``.

    Registers ``weight_packed`` (uint8, two codes per byte), ``weight_scale``
    and ``weight_offset`` (float16, one per group). All three use the layer's
    ``weight_loader`` so tensor-parallel sharding is handled by vLLM.
    """
    if input_size_per_partition % group_size != 0:
        raise ValueError(
            f"{getattr(layer, 'prefix', '?')}: input_size_per_partition="
            f"{input_size_per_partition} is not divisible by group_size="
            f"{group_size}; fractional_q4 requires the per-rank input size to "
            "be a multiple of the group size."
        )
    output_size_per_partition = sum(output_partition_sizes)
    num_groups = input_size_per_partition // group_size

    weight_packed = PackedvLLMParameter(
        data=torch.empty(
            output_size_per_partition,
            input_size_per_partition // 2,
            dtype=torch.uint8,
        ),
        input_dim=1,
        output_dim=0,
        packed_dim=1,
        packed_factor=2,
        weight_loader=weight_loader,
    )
    weight_scale = GroupQuantScaleParameter(
        data=torch.empty(
            output_size_per_partition, num_groups, dtype=torch.float16
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )
    weight_offset = GroupQuantScaleParameter(
        data=torch.empty(
            output_size_per_partition, num_groups, dtype=torch.float16
        ),
        input_dim=1,
        output_dim=0,
        weight_loader=weight_loader,
    )

    layer.register_parameter("weight_packed", weight_packed)
    layer.register_parameter("weight_scale", weight_scale)
    layer.register_parameter("weight_offset", weight_offset)
    set_weight_attrs(weight_packed, extra_weight_attrs)
    set_weight_attrs(weight_scale, extra_weight_attrs)
    set_weight_attrs(weight_offset, extra_weight_attrs)


def _dequantize_to_weight(
    layer: nn.Module, group_size: int, unquantized: QuantizeMethodBase
) -> None:
    """Dequantize the loaded packed parameters into a ``weight`` and retire them.

    The dequantized weight is registered as a plain parameter named ``weight``
    (the name the unquantized method reads), in the layer's compute dtype. The
    packed parameters are retired so they are skipped by the kernel-parameter
    bookkeeping but kept for a potential reload.
    """
    weight = dequantize_fractional_q4(
        layer.weight_packed.data,
        layer.weight_scale.data,
        layer.weight_offset.data,
        group_size,
        dtype=layer.params_dtype,
    )
    layer.register_parameter(
        "weight", nn.Parameter(weight, requires_grad=False)
    )
    retire_parameter(layer, "weight_packed")
    retire_parameter(layer, "weight_scale")
    retire_parameter(layer, "weight_offset")
    unquantized.process_weights_after_loading(layer)


def _use_onednn(x_dtype) -> bool:
    """True when the native oneDNN ``int4_gemm_w4a16`` op is available.

    ``vllm_xpu_kernels`` only registers ``torch.ops._xpu_C`` on import of
    its ``_xpu_C`` submodule, which the XPU platform does during engine
    startup; import it here too so the check is valid in any context.
    """
    if x_dtype not in (torch.bfloat16, torch.float16):
        return False
    try:
        import vllm_xpu_kernels._xpu_C  # noqa: F401
    except Exception:
        return False
    return hasattr(torch.ops._xpu_C, "int4_gemm_w4a16")


def _convert_to_onednn(layer: nn.Module, group_size: int) -> None:
    """Repack packed fractional_q4 weights for ``int4_gemm_w4a16``.

    The op computes ``sum((code - 8) * x) * scale`` with a symmetric
    zero-point of 8. fractional_q4 is ``(code + offset) * scale``; the
    difference is the correction ``(offset + 8) * scale * sum(x)`` over each
    scale group, applied cheaply in ``_apply_onednn``. So the codes are
    repacked losslessly into the op's sequential GPTQ layout (``int32``
    words, nibble ``i`` = k offset ``i`` within the word, stored as a
    ``.t()`` view of a ``[N, K // 8]`` tensor) and ``weight_scale`` is
    transposed to ``[num_groups, N]``.
    """
    # Snapshot the loaded tensors first: `replace_parameter` may copy the new
    # data into the existing parameter's storage when shapes match, so the
    # original data must not be read through `layer.*.data` after a replace.
    packed = layer.weight_packed.data.clone()
    scale = layer.weight_scale.data.clone()
    offset = layer.weight_offset.data.clone()
    n, k_half = packed.shape
    codes = torch.stack(
        [(packed & 0x0F).to(torch.uint8), (packed >> 4).to(torch.uint8)],
        dim=-1,
    ).reshape(n, k_half * 2)
    words = (
        (codes.reshape(n, -1, 8).to(torch.int32) & 0x0F)
        << torch.arange(0, 32, 4, dtype=torch.int32, device=codes.device)
    ).sum(dim=2, dtype=torch.int32)
    # Per-group correction, [num_groups, N] in fp32, from the original
    # [N, num_groups] scale/offset layout.
    correction = ((offset.float() + 8.0) * scale.float()).t().contiguous()
    replace_parameter(layer, "weight_packed", nn.Parameter(words.t(), requires_grad=False))
    replace_parameter(
        layer,
        "weight_scale",
        nn.Parameter(scale.t().contiguous().to(layer.params_dtype), requires_grad=False),
    )
    replace_parameter(
        layer, "weight_offset", nn.Parameter(correction, requires_grad=False)
    )
    # Preallocated zero-point: creating `torch.tensor(...)` inside _apply_onednn
    # allocates device memory on every call, which is illegal during
    # CUDA-graph capture (the draft model's graph capture crashed on it).
    layer.register_parameter(
        "zero_point",
        nn.Parameter(torch.tensor([8], dtype=torch.int8, device=packed.device),
                     requires_grad=False),
    )
    layer._fractional_q4_onednn = True


def _apply_onednn(layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None,
                  group_size: int) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, x.shape[-1])
    out = torch.ops._xpu_C.int4_gemm_w4a16(
        x2,
        layer.weight_packed,
        bias,
        layer.weight_scale,
        layer.zero_point,
        group_size,
        None,
    )
    # Correction for the asymmetric offset: (offset + 8) * scale * sum_g(x).
    # Stay in the input dtype (bf16/fp16) instead of fp32: the fp32 copies
    # of the output and of x blew up peak activation memory during encoder
    # profiling (15360-token batches). The per-group sum is a reduction over
    # `group_size` values, so bf16 rounding there is below sampling noise.
    x_sum = x2.view(x2.shape[0], -1, group_size).sum(dim=-1)
    out = out + (x_sum @ layer.weight_offset.to(x.dtype))
    return out.reshape(orig_shape[:-1] + (out.shape[-1],))


class FractionalQ4Config(QuantizationConfig):
    """Config for the fractional_q4 4-bit affine weight quantization."""

    GROUP_SIZES = (32, 64, 128, 256)

    def __init__(
        self,
        group_size: int | None,
        full_config: dict,
        vision_group_size: int | None = None,
    ):
        super().__init__()
        self.group_size = group_size
        self.full_config = full_config
        self.vision_group_size = vision_group_size

    def get_name(self) -> str:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Dequantizes to the compute dtype and uses the standard GEMM, so no
        # special kernel (and no minimum capability) is required.
        return 50

    @staticmethod
    def get_config_filenames() -> list[str]:
        return [_PACKED_QUANT_CONFIG_FILE]

    @classmethod
    def from_config(cls, config: dict) -> "FractionalQ4Config":
        quant_method = config.get("quant_method")
        if quant_method is not None and quant_method != "fractional_q4":
            raise ValueError(
                f"fractional_q4 config has quant_method={quant_method!r}"
            )
        bits = config.get("bits")
        if bits is not None and int(bits) != 4:
            raise ValueError(f"fractional_q4 requires bits=4, got {bits!r}")
        fmt = config.get("format")
        if fmt is not None and fmt != "packed":
            raise ValueError(
                f"fractional_q4 requires format='packed', got {fmt!r}"
            )
        # `group_size` is not part of config.json's quantization_config for the
        # Muse-Glimmer checkpoints; it lives in packed_quant_config.json and is
        # resolved in `maybe_update_config`. Accept it here when present (e.g.
        # when vLLM loads packed_quant_config.json directly).
        group_size = config.get("group_size")
        if group_size is not None:
            group_size = int(group_size)
            if group_size not in cls.GROUP_SIZES:
                raise ValueError(
                    f"fractional_q4 group_size must be one of "
                    f"{cls.GROUP_SIZES}, got {group_size}"
                )
        return cls(group_size, config)

    def maybe_update_config(
        self,
        model_name: str,
        hf_config=None,
        revision: str | None = None,
    ) -> None:
        """Resolve ``group_size`` from ``packed_quant_config.json`` if needed."""
        if self.group_size is None:
            packed = get_hf_file_to_dict(
                _PACKED_QUANT_CONFIG_FILE, model_name, revision
            )
            if packed:
                # group_size lives under the language_model scheme, not at
                # the top level of packed_quant_config.json.
                scheme = packed.get("language_model", packed)
                gs = scheme.get("group_size")
                if gs is not None:
                    self.group_size = int(gs)
        if self.group_size is None:
            raise ValueError(
                "fractional_q4: could not resolve group_size. It must be set "
                "in config.json's quantization_config or in "
                f"{_PACKED_QUANT_CONFIG_FILE}."
            )
        if self.group_size not in self.GROUP_SIZES:
            raise ValueError(
                f"fractional_q4 group_size must be one of "
                f"{self.GROUP_SIZES}, got {self.group_size}"
            )
        if self.vision_group_size is None:
            packed = get_hf_file_to_dict(
                _PACKED_QUANT_CONFIG_FILE, model_name, revision
            )
            if packed:
                vision = packed.get("vision_encoder", {})
                int4 = vision.get("int4_affine", {})
                gs = int4.get("group_size")
                if gs is not None:
                    self.vision_group_size = int(gs)
        if self.vision_group_size is not None and self.vision_group_size not in self.GROUP_SIZES:
            raise ValueError(
                f"fractional_q4 vision_group_size must be one of "
                f"{self.GROUP_SIZES}, got {self.vision_group_size}"
            )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            # DFlash2 drafters store the convolution kernel projections (and
            # other auxiliary linears) in bf16 even though their
            # quantization_config declares fractional_q4; only the packed
            # modules listed in packed_quant_config.json are quantized.
            if "kernel_projection" in prefix or "hidden_projection" in prefix:
                return UnquantizedLinearMethod()
            if (
                prefix.startswith("vision_encoder.")
                and self.vision_group_size is not None
            ):
                # qkv_proj mixes int4 (q/k) and int8 (v); it stays
                # unquantized (dequantized to bf16 at load time).
                if "qkv_proj" in prefix:
                    return None
                # c_proj (fc2) is int8 symmetric.
                if "c_proj" in prefix:
                    return Int8SymmetricLinearMethod(self)
                # o_proj (proj) and c_fc (fc1) are int4 affine; they reuse the
                # fractional_q4 kernel via min -> offset = min / scale.
                return FractionalQ4VisionInt4Method(self)
            return FractionalQ4LinearMethod(self)
        if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
            return FractionalQ4EmbeddingMethod(self)
        return None


class FractionalQ4LinearMethod(LinearMethodBase):
    """Linear method that keeps fractional_q4 weights 4-bit in memory.

    With Triton available the packed 4-bit weights stay in memory and are
    dequantized on the fly inside the fused GEMM (the same approach vLLM uses
    for GPTQ/AWQ), so the layer uses ~4-bit weight memory. Without Triton the
    weights are dequantized to the compute dtype at load time and the standard
    GEMM is used.
    """

    def __init__(
        self, quant_config: FractionalQ4Config, group_size: int | None = None
    ):
        self.quant_config = quant_config
        self.group_size = group_size or quant_config.group_size
        self._unquantized = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.pop("weight_loader")
        _create_packed_params(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            self.group_size,
            weight_loader,
            extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            return
        if _use_onednn(layer.params_dtype):
            _convert_to_onednn(layer, self.group_size)
            return
        if HAS_TRITON:
            return
        _dequantize_to_weight(layer, self.group_size, self._unquantized)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_fractional_q4_onednn", False):
            return _apply_onednn(layer, x, bias, self.group_size)
        if HAS_TRITON:
            return fractional_q4_gemm(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                self.group_size,
                bias,
            )
        return self._unquantized.apply(layer, x, bias)


class Int8SymmetricLinearMethod(LinearMethodBase):
    """Linear method that keeps int8 symmetric weights in memory.

    Used for the Muse-Glimmer vision encoder's ``v_proj`` and ``fc2``
    (``c_proj``) layers, which are post-training quantized to int8 with
    per-group scales. With Triton the int8 weights stay in memory and are
    dequantized on the fly in the fused GEMM.
    """

    def __init__(self, quant_config: FractionalQ4Config):
        self.quant_config = quant_config
        self.group_size = quant_config.vision_group_size
        self._unquantized = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.pop("weight_loader")
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"{getattr(layer, 'prefix', '?')}: input_size_per_partition="
                f"{input_size_per_partition} is not divisible by group_size="
                f"{self.group_size}."
            )
        output_size_per_partition = sum(output_partition_sizes)
        num_groups = input_size_per_partition // self.group_size

        weight = BasevLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=torch.int8,
            ),
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition, num_groups, dtype=torch.float16
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        layer.register_parameter("weight_scale", weight_scale)
        set_weight_attrs(weight, extra_weight_attrs)
        set_weight_attrs(weight_scale, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            return
        if HAS_TRITON:
            return
        weight = dequantize_int8(
            layer.weight.data,
            layer.weight_scale.data,
            self.group_size,
            dtype=layer.params_dtype,
        )
        layer.register_parameter("weight", nn.Parameter(weight, requires_grad=False))
        retire_parameter(layer, "weight_scale")
        self._unquantized.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if HAS_TRITON:
            return int8_gemm(
                x,
                layer.weight,
                layer.weight_scale,
                self.group_size,
                bias,
            )
        return self._unquantized.apply(layer, x, bias)

class FractionalQ4VisionInt4Method(LinearMethodBase):
    """Linear method for the vision encoder's int4 affine weights.

    The Muse-Glimmer vision encoder stores ``attn.{q,k,proj}`` and
    ``mlp.fc1`` as int4 affine (post-training quantization): each group of
    ``group_size`` columns shares a float16 ``scale`` and a float16 ``min``
    (the zero point), and each weight is ``code * scale + min``. This is
    algebraically identical to fractional_q4 with ``offset = min / scale``,
    so the existing fractional_q4 kernel is reused: at load time
    ``weight_min`` is converted to ``weight_offset`` and the 4-bit packed
    weights stay in memory, dequantized on the fly in the fused GEMM.
    """

    def __init__(self, quant_config: FractionalQ4Config):
        self.quant_config = quant_config
        self.group_size = quant_config.vision_group_size
        self._unquantized = UnquantizedLinearMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.pop("weight_loader")
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"{getattr(layer, 'prefix', '?')}: input_size_per_partition="
                f"{input_size_per_partition} is not divisible by group_size="
                f"{self.group_size}."
            )
        output_size_per_partition = sum(output_partition_sizes)
        num_groups = input_size_per_partition // self.group_size

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition, num_groups, dtype=torch.float16
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        weight_min = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition, num_groups, dtype=torch.float16
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_min", weight_min)
        set_weight_attrs(weight_packed, extra_weight_attrs)
        set_weight_attrs(weight_scale, extra_weight_attrs)
        set_weight_attrs(weight_min, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            return
        if _use_onednn(layer.params_dtype):
            # Convert min -> offset, then repack for the oneDNN op.
            offset = int4_affine_to_fractional_q4(
                layer.weight_scale.data, layer.weight_min.data
            )
            layer.register_parameter(
                "weight_offset", nn.Parameter(offset, requires_grad=False)
            )
            retire_parameter(layer, "weight_min")
            _convert_to_onednn(layer, self.group_size)
            return
        if HAS_TRITON:
            # Convert min -> offset so the fractional_q4 kernel can be
            # reused; keep the 4-bit packed weights in memory.
            offset = int4_affine_to_fractional_q4(
                layer.weight_scale.data, layer.weight_min.data
            )
            layer.register_parameter(
                "weight_offset", nn.Parameter(offset, requires_grad=False)
            )
            retire_parameter(layer, "weight_min")
            return
        weight = dequantize_int4_affine(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_min.data,
            self.group_size,
            dtype=layer.params_dtype,
        )
        layer.register_parameter("weight", nn.Parameter(weight, requires_grad=False))
        retire_parameter(layer, "weight_packed")
        retire_parameter(layer, "weight_scale")
        retire_parameter(layer, "weight_min")
        self._unquantized.process_weights_after_loading(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_fractional_q4_onednn", False):
            return _apply_onednn(layer, x, bias, self.group_size)
        if HAS_TRITON:
            return fractional_q4_gemm(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                self.group_size,
                bias,
            )
        return self._unquantized.apply(layer, x, bias)


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Embedding/LM-head method for fractional_q4 packed weights.

    Handles ``VocabParallelEmbedding`` (``embed_tokens``) and
    ``ParallelLMHead`` (``lm_head``), which the Muse-Glimmer checkpoints store
    in fractional_q4. The weight is sharded along the vocabulary (output)
    dimension, like a column-parallel linear.

    The LM head is a GEMM, so with Triton available it keeps the 4-bit packed
    weights in memory and dequantizes on the fly in the fused GEMM. The token
    embedding is a gather (not a GEMM), so it is dequantized to the compute
    dtype at load time; the dequantized copy is small relative to the
    transformer layers.
    """

    def __init__(self, quant_config: FractionalQ4Config):
        self.quant_config = quant_config
        self._unquantized = UnquantizedEmbeddingMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.pop("weight_loader")
        _create_packed_params(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            self.quant_config.group_size,
            weight_loader,
            extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if is_weights_pre_processed():
            return
        if isinstance(layer, ParallelLMHead) and _use_onednn(layer.params_dtype):
            _convert_to_onednn(layer, self.quant_config.group_size)
            return
        if HAS_TRITON and isinstance(layer, ParallelLMHead):
            # The LM head is a GEMM; keep the 4-bit packed weights in memory
            # and dequantize on the fly in apply().
            return
        # The token embedding is a gather; dequantize to the compute dtype so
        # the standard embedding lookup works.
        _dequantize_to_weight(
            layer, self.quant_config.group_size, self._unquantized
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_fractional_q4_onednn", False):
            return _apply_onednn(layer, x, bias, self.quant_config.group_size)
        if HAS_TRITON and isinstance(layer, ParallelLMHead):
            return fractional_q4_gemm(
                x,
                layer.weight_packed,
                layer.weight_scale,
                layer.weight_offset,
                self.quant_config.group_size,
                bias,
            )
        return self._unquantized.apply(layer, x, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return self._unquantized.embedding(layer, input_)

    def tie_weights(
        self, layer: torch.nn.Module, embed_tokens: torch.nn.Module
    ) -> torch.nn.Module:
        return self._unquantized.tie_weights(layer, embed_tokens)

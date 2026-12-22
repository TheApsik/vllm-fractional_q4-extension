# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0

"""Tests for the fractional_q4 vLLM plugin (requires vLLM to be installed)."""

import pytest

pytest.importorskip("vllm")  # skip the whole module when vLLM is not installed

import torch

from vllm_fractional_q4 import register
from vllm_fractional_q4.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4EmbeddingMethod,
    FractionalQ4LinearMethod,
    FractionalQ4VisionInt4Method,
    Int8SymmetricLinearMethod,
)
from vllm_fractional_q4.fractional_q4_math import (
    dequantize_fractional_q4,
    dequantize_int4_affine,
    dequantize_int8,
    int4_affine_to_fractional_q4,
    pack_codes,
    quantize_fractional_q4,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.triton_utils import HAS_TRITON


def _valid_config_dict(group_size=None):
    cfg = {"quant_method": "fractional_q4", "bits": 4, "format": "packed"}
    if group_size is not None:
        cfg["group_size"] = group_size
    return cfg


@pytest.fixture(scope="module", autouse=True)
def _init_tp():
    # vLLM's parameter classes (PackedvLLMParameter, GroupQuantScaleParameter)
    # read the tensor-parallel rank/size at construction, so the TP group must
    # exist. Initialize a single-rank group once for the whole module (same
    # pattern as vLLM's own quantization tests).
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:0",
            local_rank=0,
        )
        ensure_model_parallel_initialized(1, 1)
    yield


class TestRegistration:
    def test_register_is_idempotent(self):
        from vllm.model_executor.layers.quantization import (
            QUANTIZATION_METHODS,
            get_quantization_config,
        )

        register()
        register()  # second call must not raise
        assert "fractional_q4" in QUANTIZATION_METHODS
        assert get_quantization_config("fractional_q4") is FractionalQ4Config


class TestFromConfig:
    def test_valid_minimal(self):
        cfg = FractionalQ4Config.from_config(_valid_config_dict())
        assert cfg.get_name() == "fractional_q4"
        assert cfg.group_size is None  # resolved later in maybe_update_config

    def test_valid_with_group_size(self):
        cfg = FractionalQ4Config.from_config(_valid_config_dict(group_size=256))
        assert cfg.group_size == 256

    def test_supported_act_dtypes(self):
        cfg = FractionalQ4Config.from_config(_valid_config_dict())
        assert set(cfg.get_supported_act_dtypes()) == {
            torch.bfloat16,
            torch.float16,
        }

    def test_min_capability(self):
        assert FractionalQ4Config.get_min_capability() == 50

    def test_config_filenames(self):
        assert FractionalQ4Config.get_config_filenames() == [
            "packed_quant_config.json"
        ]

    def test_rejects_wrong_bits(self):
        with pytest.raises(ValueError):
            FractionalQ4Config.from_config(
                {"quant_method": "fractional_q4", "bits": 8, "format": "packed"}
            )

    def test_rejects_wrong_format(self):
        with pytest.raises(ValueError):
            FractionalQ4Config.from_config(
                {"quant_method": "fractional_q4", "bits": 4, "format": "raw"}
            )

    def test_rejects_bad_group_size(self):
        with pytest.raises(ValueError):
            FractionalQ4Config.from_config(_valid_config_dict(group_size=100))

    def test_accepts_missing_quant_method(self):
        # config.json may omit quant_method; only validate when present.
        cfg = FractionalQ4Config.from_config({"bits": 4, "format": "packed"})
        assert cfg.group_size is None


class TestMaybeUpdateConfig:
    def test_resolves_group_size_from_packed_config(self, monkeypatch):
        import vllm_fractional_q4.fractional_q4 as fq

        monkeypatch.setattr(
            fq,
            "get_hf_file_to_dict",
            lambda name, model, revision=None: {
                "language_model": {"group_size": 256}
            },
        )
        cfg = FractionalQ4Config.from_config(_valid_config_dict())
        cfg.maybe_update_config("some/model")
        assert cfg.group_size == 256

    def test_keeps_explicit_group_size(self, monkeypatch):
        import vllm_fractional_q4.fractional_q4 as fq

        monkeypatch.setattr(
            fq,
            "get_hf_file_to_dict",
            lambda name, model, revision=None: {
                "language_model": {"group_size": 32}
            },
        )
        cfg = FractionalQ4Config.from_config(_valid_config_dict(group_size=128))
        cfg.maybe_update_config("some/model")
        assert cfg.group_size == 128  # explicit value wins

    def test_raises_when_unresolvable(self, monkeypatch):
        import vllm_fractional_q4.fractional_q4 as fq

        monkeypatch.setattr(
            fq, "get_hf_file_to_dict", lambda name, model, revision=None: None
        )
        cfg = FractionalQ4Config.from_config(_valid_config_dict())
        with pytest.raises(ValueError):
            cfg.maybe_update_config("some/model")


class _FakeLinear(torch.nn.Module):
    """Minimal stand-in for a LinearBase: enough for create_weights."""

    def __init__(self, params_dtype=torch.bfloat16, prefix="model.layers.0.x"):
        super().__init__()
        self.params_dtype = params_dtype
        self.prefix = prefix


class TestCreateWeights:
    def test_column_parallel_shapes(self):
        layer = _FakeLinear()
        method = FractionalQ4LinearMethod(
            FractionalQ4Config(256, _valid_config_dict(group_size=256))
        )
        # n=64 output, k=512 input, group 256 -> 2 groups
        method.create_weights(
            layer,
            input_size_per_partition=512,
            output_partition_sizes=[64],
            input_size=512,
            output_size=64,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **k: None,
        )
        assert layer.weight_packed.shape == (64, 256)
        assert layer.weight_packed.dtype == torch.uint8
        assert layer.weight_scale.shape == (64, 2)
        assert layer.weight_scale.dtype == torch.float16
        assert layer.weight_offset.shape == (64, 2)
        assert layer.weight_offset.dtype == torch.float16

    def test_row_parallel_shapes(self):
        layer = _FakeLinear()
        method = FractionalQ4LinearMethod(
            FractionalQ4Config(256, _valid_config_dict(group_size=256))
        )
        # Row parallel: input sharded. n=128 output, k=256 per-partition.
        method.create_weights(
            layer,
            input_size_per_partition=256,
            output_partition_sizes=[128],
            input_size=512,
            output_size=128,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **k: None,
        )
        assert layer.weight_packed.shape == (128, 128)
        assert layer.weight_scale.shape == (128, 1)

    def test_rejects_non_divisible_input(self):
        layer = _FakeLinear()
        method = FractionalQ4LinearMethod(
            FractionalQ4Config(256, _valid_config_dict(group_size=256))
        )
        with pytest.raises(ValueError):
            method.create_weights(
                layer,
                input_size_per_partition=300,  # not divisible by 256
                output_partition_sizes=[64],
                input_size=300,
                output_size=64,
                params_dtype=torch.bfloat16,
                weight_loader=lambda *a, **k: None,
            )


class TestProcessWeightsAfterLoading:
    def _loaded_layer(self, n=8, k=256, group_size=64):
        layer = _FakeLinear()
        method = FractionalQ4LinearMethod(
            FractionalQ4Config(group_size, _valid_config_dict(group_size=group_size))
        )
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **k: None,
        )
        # Fill the packed params with a real quantized weight.
        x = torch.randn(n, k)
        codes, scale, offset = quantize_fractional_q4(x, group_size)
        layer.weight_packed.data.copy_(pack_codes(codes))
        layer.weight_scale.data.copy_(scale)
        layer.weight_offset.data.copy_(offset)
        return layer, method, x

    @pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
    def test_keeps_4bit_with_triton(self):
        # With Triton the linear method keeps the 4-bit packed weights in
        # memory (no BF16 copy) and dequantizes on the fly in apply().
        layer, method, _ = self._loaded_layer()
        method.process_weights_after_loading(layer)
        assert not hasattr(layer, "weight")
        assert not getattr(layer.weight_packed, "retired", False)
        assert not getattr(layer.weight_scale, "retired", False)
        assert not getattr(layer.weight_offset, "retired", False)

    @pytest.mark.skipif(HAS_TRITON, reason="Triton available; 4-bit path taken")
    def test_dequantizes_to_weight_without_triton(self, monkeypatch):
        # Without Triton the linear method dequantizes to the compute dtype at
        # load time and retires the packed params.
        layer, method, _ = self._loaded_layer()
        monkeypatch.setattr(
            method._unquantized,
            "process_weights_after_loading",
            lambda layer: None,
        )
        method.process_weights_after_loading(layer)
        assert hasattr(layer, "weight")
        assert layer.weight.shape == (8, 256)
        assert layer.weight.dtype == torch.bfloat16
        expected = dequantize_fractional_q4(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
            64,
            torch.float32,
        )
        assert torch.allclose(layer.weight.float(), expected.to(torch.bfloat16).float())
        assert getattr(layer.weight_packed, "retired", False)
        assert getattr(layer.weight_scale, "retired", False)
        assert getattr(layer.weight_offset, "retired", False)

    @pytest.mark.skipif(
        not HAS_TRITON or not torch.xpu.is_available(),
        reason="Triton/XPU not available",
    )
    def test_apply_matches_reference(self):
        # The fused GEMM must match a reference dequant + matmul. The kernel
        # dequantizes the 4-bit weights to bf16 (to feed tl.dot), so the
        # reference uses bf16 weights and an fp32 matmul on CPU.
        layer, method, _ = self._loaded_layer()
        method.process_weights_after_loading(layer)
        ref = dequantize_fractional_q4(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
            64,
            torch.bfloat16,
        )
        dev = torch.device("xpu")
        layer.weight_packed.data = layer.weight_packed.data.to(dev)
        layer.weight_scale.data = layer.weight_scale.data.to(dev)
        layer.weight_offset.data = layer.weight_offset.data.to(dev)
        x = torch.randn(16, 256, dtype=torch.bfloat16, device=dev)
        out = method.apply(layer, x)
        torch.xpu.synchronize()
        expected = (x.cpu().float() @ ref.float().t()).to(torch.bfloat16)
        assert out.shape == (16, 8)
        assert out.dtype == torch.bfloat16
        assert torch.allclose(out.cpu().float(), expected.float(), atol=1e-2, rtol=1e-2)

    @pytest.mark.skipif(
        not HAS_TRITON or not torch.xpu.is_available(),
        reason="Triton/XPU not available",
    )
    def test_apply_with_bias(self):
        layer, method, _ = self._loaded_layer()
        method.process_weights_after_loading(layer)
        ref = dequantize_fractional_q4(
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
            64,
            torch.bfloat16,
        )
        dev = torch.device("xpu")
        layer.weight_packed.data = layer.weight_packed.data.to(dev)
        layer.weight_scale.data = layer.weight_scale.data.to(dev)
        layer.weight_offset.data = layer.weight_offset.data.to(dev)
        x = torch.randn(16, 256, dtype=torch.bfloat16, device=dev)
        bias = torch.randn(8, dtype=torch.bfloat16, device=dev)
        out = method.apply(layer, x, bias)
        torch.xpu.synchronize()
        expected = (
            x.cpu().float() @ ref.float().t() + bias.cpu().float()
        ).to(torch.bfloat16)
        assert torch.allclose(out.cpu().float(), expected.float(), atol=1e-2, rtol=1e-2)


class _FakeLMHead(ParallelLMHead):
    """ParallelLMHead stand-in that skips the self-initializing __init__."""

    def __init__(self, params_dtype=torch.bfloat16):
        torch.nn.Module.__init__(self)
        self.params_dtype = params_dtype


class _FakeEmbed(VocabParallelEmbedding):
    """VocabParallelEmbedding stand-in that skips the self-initializing __init__."""

    def __init__(self, params_dtype=torch.bfloat16):
        torch.nn.Module.__init__(self)
        self.params_dtype = params_dtype


class TestEmbeddingMethod:
    def _loaded_layer(self, n=8, k=256, group_size=64, layer_cls=None):
        layer = layer_cls()
        method = FractionalQ4EmbeddingMethod(
            FractionalQ4Config(group_size, _valid_config_dict(group_size=group_size))
        )
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **k: None,
        )
        x = torch.randn(n, k)
        codes, scale, offset = quantize_fractional_q4(x, group_size)
        layer.weight_packed.data.copy_(pack_codes(codes))
        layer.weight_scale.data.copy_(scale)
        layer.weight_offset.data.copy_(offset)
        return layer, method, x

    @pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
    def test_lm_head_keeps_4bit(self):
        layer, method, _ = self._loaded_layer(layer_cls=_FakeLMHead)
        method.process_weights_after_loading(layer)
        # The LM head is a GEMM; it keeps the 4-bit packed weights in memory.
        assert not hasattr(layer, "weight")
        assert not getattr(layer.weight_packed, "retired", False)

    @pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
    def test_embed_tokens_dequantizes(self, monkeypatch):
        layer, method, _ = self._loaded_layer(layer_cls=_FakeEmbed)
        # Isolate from platform-specific handling in the unquantized method.
        monkeypatch.setattr(
            method._unquantized,
            "process_weights_after_loading",
            lambda layer: None,
        )
        method.process_weights_after_loading(layer)
        # The token embedding is a gather; it dequantizes to the compute dtype.
        assert hasattr(layer, "weight")
        assert layer.weight.dtype == torch.bfloat16
        assert getattr(layer.weight_packed, "retired", False)


class TestGetQuantMethod:
    def test_dispatch(self):
        from vllm.model_executor.layers.linear import ColumnParallelLinear
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        cfg = FractionalQ4Config(256, _valid_config_dict(group_size=256))

        class _Attn(torch.nn.Module):
            pass

        # LinearBase -> linear method
        assert isinstance(
            cfg.get_quant_method(ColumnParallelLinear(512, 64, 0), "p"),
            FractionalQ4LinearMethod,
        )
        # Embedding / LM head -> embedding method
        assert isinstance(
            cfg.get_quant_method(VocabParallelEmbedding(1000, 64), "p"),
            FractionalQ4EmbeddingMethod,
        )
        assert isinstance(
            cfg.get_quant_method(ParallelLMHead(1000, 64), "p"),
            FractionalQ4EmbeddingMethod,
        )
        # Other layers -> None
        assert cfg.get_quant_method(_Attn(), "p") is None

    def test_vision_dispatch(self):
        from vllm.model_executor.layers.linear import (
            ColumnParallelLinear,
            RowParallelLinear,
        )

        cfg = FractionalQ4Config(
            256, _valid_config_dict(group_size=256), vision_group_size=32
        )
        # vision_encoder o_proj (RowParallel) -> int4 vision method
        o_proj = RowParallelLinear(256, 256, 0)
        assert isinstance(
            cfg.get_quant_method(o_proj, "vision_encoder.transformer.0.attn.o_proj"),
            FractionalQ4VisionInt4Method,
        )
        # vision_encoder c_fc (ColumnParallel) -> int4 vision method
        c_fc = ColumnParallelLinear(256, 512, 0)
        assert isinstance(
            cfg.get_quant_method(c_fc, "vision_encoder.transformer.0.mlp.c_fc"),
            FractionalQ4VisionInt4Method,
        )
        # vision_encoder c_proj (RowParallel) -> int8 method
        c_proj = RowParallelLinear(512, 256, 0)
        assert isinstance(
            cfg.get_quant_method(c_proj, "vision_encoder.transformer.0.mlp.c_proj"),
            Int8SymmetricLinearMethod,
        )
        # vision_encoder qkv_proj -> None (mixed int4+int8, dequantized at load)
        from vllm.model_executor.layers.linear import QKVParallelLinear

        qkv = QKVParallelLinear(256, 32, 8, 8, 0)
        assert (
            cfg.get_quant_method(qkv, "vision_encoder.transformer.0.attn.qkv_proj")
            is None
        )
        # Non-vision linear -> standard fractional_q4 method
        lm = ColumnParallelLinear(512, 64, 0)
        assert isinstance(
            cfg.get_quant_method(lm, "model.layers.0.mlp.gate_proj"),
            FractionalQ4LinearMethod,
        )


class TestInt8SymmetricLinearMethod:
    def _loaded_layer(self, n=8, k=256, group_size=32):
        layer = _FakeLinear()
        method = Int8SymmetricLinearMethod(
            FractionalQ4Config(
                256, _valid_config_dict(group_size=256), vision_group_size=group_size
            )
        )
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **kw: None,
        )
        # Fill with a real int8 weight.
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
        scale = (torch.randn(n, k // group_size).abs() + 0.01).to(torch.float16)
        layer.weight.data.copy_(w)
        layer.weight_scale.data.copy_(scale)
        return layer, method, w, scale

    def test_create_weights_shapes(self):
        layer, _, _, _ = self._loaded_layer()
        assert layer.weight.shape == (8, 256)
        assert layer.weight.dtype == torch.int8
        assert layer.weight_scale.shape == (8, 8)
        assert layer.weight_scale.dtype == torch.float16

    @pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
    def test_keeps_int8_with_triton(self):
        layer, method, _, _ = self._loaded_layer()
        method.process_weights_after_loading(layer)
        assert not hasattr(layer, "weight_bf16")
        assert not getattr(layer.weight, "retired", False)
        assert not getattr(layer.weight_scale, "retired", False)

    @pytest.mark.skipif(
        not HAS_TRITON or not torch.xpu.is_available(),
        reason="Triton/XPU not available",
    )
    def test_apply_matches_reference(self):
        layer, method, w, scale = self._loaded_layer()
        method.process_weights_after_loading(layer)
        ref = dequantize_int8(w, scale, 32, torch.bfloat16)
        dev = torch.device("xpu")
        layer.weight.data = layer.weight.data.to(dev)
        layer.weight_scale.data = layer.weight_scale.data.to(dev)
        x = torch.randn(16, 256, dtype=torch.bfloat16, device=dev)
        out = method.apply(layer, x)
        torch.xpu.synchronize()
        expected = (x.cpu().float() @ ref.float().t()).to(torch.bfloat16)
        assert out.shape == (16, 8)
        assert torch.allclose(out.cpu().float(), expected.float(), atol=1e-2, rtol=1e-2)


class TestFractionalQ4VisionInt4Method:
    def _loaded_layer(self, n=8, k=256, group_size=32):
        layer = _FakeLinear()
        method = FractionalQ4VisionInt4Method(
            FractionalQ4Config(
                256, _valid_config_dict(group_size=256), vision_group_size=group_size
            )
        )
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *a, **kw: None,
        )
        # Fill with a real int4 affine weight.
        codes = torch.randint(0, 16, (n, k), dtype=torch.uint8)
        scale = (torch.randn(n, k // group_size).abs() + 0.01).to(torch.float16)
        minv = torch.randn(n, k // group_size).to(torch.float16)
        layer.weight_packed.data.copy_(pack_codes(codes))
        layer.weight_scale.data.copy_(scale)
        layer.weight_min.data.copy_(minv)
        return layer, method, codes, scale, minv

    def test_create_weights_shapes(self):
        layer, _, _, _, _ = self._loaded_layer()
        assert layer.weight_packed.shape == (8, 128)
        assert layer.weight_packed.dtype == torch.uint8
        assert layer.weight_scale.shape == (8, 8)
        assert layer.weight_min.shape == (8, 8)

    @pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
    def test_keeps_4bit_with_triton(self):
        layer, method, _, _, _ = self._loaded_layer()
        method.process_weights_after_loading(layer)
        # weight_offset is created from min/scale; weight_min is retired.
        assert hasattr(layer, "weight_offset")
        assert getattr(layer.weight_min, "retired", False)
        assert not getattr(layer.weight_packed, "retired", False)

    @pytest.mark.skipif(
        not HAS_TRITON or not torch.xpu.is_available(),
        reason="Triton/XPU not available",
    )
    def test_apply_matches_reference(self):
        layer, method, codes, scale, minv = self._loaded_layer()
        method.process_weights_after_loading(layer)
        # The kernel computes (code + offset) * scale with the fp16-rounded
        # offset = min / scale, so the reference must use the same formula.
        offset = int4_affine_to_fractional_q4(scale, minv)
        ref = dequantize_fractional_q4(
            layer.weight_packed.data, scale, offset, 32, torch.bfloat16
        )
        dev = torch.device("xpu")
        layer.weight_packed.data = layer.weight_packed.data.to(dev)
        layer.weight_scale.data = layer.weight_scale.data.to(dev)
        layer.weight_offset.data = layer.weight_offset.data.to(dev)
        x = torch.randn(16, 256, dtype=torch.bfloat16, device=dev)
        out = method.apply(layer, x)
        torch.xpu.synchronize()
        expected = (x.cpu().float() @ ref.float().t()).to(torch.bfloat16)
        assert out.shape == (16, 8)
        assert torch.allclose(out.cpu().float(), expected.float(), atol=1e-2, rtol=1e-2)

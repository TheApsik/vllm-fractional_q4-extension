import os
# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0
"""End-to-end vision-encoder weight-load verification against the REAL
shard-4 checkpoint.

Constructs the actual ``MuseGlimmerVisionEncoder`` (with the plugin's
``FractionalQ4Config``) and loads every shard-4 tensor through the real
``AutoWeightsLoader`` + ``hf_to_vllm_mapper`` + ``_dequantize_vision_encoder_weights``
path — exactly what ``MuseGlimmerForCausalLM.load_weights`` does. Then asserts
the final parameter dtypes on the loaded module:

  * attn.qkv_proj.weight  -> bf16   (q/k/v dequantized; mixed int4+int8)
  * attn.o_proj           -> weight_packed(uint8) + weight_scale + weight_offset
                             (int4 affine kept 4-bit; min -> offset)
  * mlp.c_fc              -> weight_packed(uint8) + weight_scale + weight_offset
                             (int4 affine kept 4-bit)
  * mlp.c_proj            -> weight(int8) + weight_scale   (int8 kept)

This is the test that would have caught the original
``AttributeError: ... object has no attribute 'data'`` in QKVParallelLinear.
"""

import sys

import torch

MODEL = os.environ.get("MODEL", "meta-models/Muse-Glimmer-1.5-30B-INT4")


def main() -> int:
    # Register the plugin so FractionalQ4Config is resolvable by name.
    import vllm_fractional_q4

    vllm_fractional_q4.register()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.models.muse_glimmer import (
        MuseGlimmerForCausalLM,
        MuseGlimmerVisionEncoder,
        _dequantize_vision_encoder_weights,
    )
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from safetensors import safe_open

    # Build the quant config the same way the engine would.
    from vllm_fractional_q4.fractional_q4 import FractionalQ4Config

    quant_config = FractionalQ4Config(
        256,
        {
            "quant_method": "fractional_q4",
            "format": "packed",
            "bits": 4,
            "group_size": 256,
        },
    )
    quant_config.maybe_update_config(MODEL)
    print(f"group_size={quant_config.group_size} "
          f"vision_group_size={quant_config.vision_group_size}")
    assert quant_config.vision_group_size == 32

    # Load the real shard-4 weights (CPU) before entering the config context.
    # Only the vision-tower weights belong to the encoder; the shard also holds
    # vision_adapter / vision_projection, which live on the top-level model.
    shard = f"{MODEL}/model-00004-of-00004.safetensors"
    raw = []
    with safe_open(shard, framework="pt") as f:
        for name in f.keys():
            if name.startswith("model.vision_tower."):
                raw.append((name, f.get_tensor(name)))
    print(f"shard-4 vision-tower raw tensors: {len(raw)}")

    # The vision encoder contains CustomOps (MMEncoderAttention) that require an
    # active vllm config at construction, so build + load inside the context.
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:0",
            local_rank=0,
        )
        ensure_model_parallel_initialized(1, 1)

        from transformers import AutoConfig

        hf_config = AutoConfig.from_pretrained(MODEL)
        encoder = MuseGlimmerVisionEncoder(
            hf_config,
            prefix="vision_encoder",
            quant_config=quant_config,
        )

        mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper
        weights = _dequantize_vision_encoder_weights(iter(raw))
        loader = AutoWeightsLoader(encoder)
        loaded = loader.load_weights(weights, mapper=mapper)
    print(f"loaded tensors: {len(loaded)}")

    # ---- Assertions on the loaded module ----
    errors = []
    block0 = encoder.transformer[0]

    def _check(tag, cond, detail):
        status = "OK " if cond else "FAIL"
        print(f"  [{status}] {tag}: {detail}")
        if not cond:
            errors.append(tag)

    qkv = block0.attn.qkv_proj.weight
    _check(
        "qkv_proj.weight bf16",
        qkv.dtype == torch.bfloat16,
        f"dtype={qkv.dtype} shape={tuple(qkv.shape)}",
    )

    o_proj = block0.attn.o_proj
    _check(
        "o_proj keeps 4-bit packed",
        hasattr(o_proj, "weight_packed")
        and o_proj.weight_packed.dtype == torch.uint8
        and hasattr(o_proj, "weight_offset"),
        f"packed={getattr(o_proj, 'weight_packed', None) is not None} "
        f"offset={getattr(o_proj, 'weight_offset', None) is not None} "
        f"min_retired={getattr(getattr(o_proj, 'weight_min', None), 'retired', 'n/a')}",
    )

    c_fc = block0.mlp.c_fc
    _check(
        "c_fc keeps 4-bit packed",
        hasattr(c_fc, "weight_packed")
        and c_fc.weight_packed.dtype == torch.uint8
        and hasattr(c_fc, "weight_offset"),
        f"packed={getattr(c_fc, 'weight_packed', None) is not None} "
        f"offset={getattr(c_fc, 'weight_offset', None) is not None}",
    )

    c_proj = block0.mlp.c_proj
    _check(
        "c_proj keeps int8",
        hasattr(c_proj, "weight")
        and c_proj.weight.dtype == torch.int8
        and hasattr(c_proj, "weight_scale"),
        f"weight_dtype={getattr(getattr(c_proj, 'weight', None), 'dtype', 'n/a')} "
        f"scale={getattr(c_proj, 'weight_scale', None) is not None}",
    )

    if errors:
        print("\n=== FAILURES ===")
        for e in errors:
            print("  " + e)
        return 1

    print("\nALL VISION-ENCODER LOAD ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

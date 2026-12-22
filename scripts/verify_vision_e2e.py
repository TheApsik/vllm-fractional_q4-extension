import os
# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0
"""End-to-end vision-encoder weight-load verification against the REAL
shard-4 checkpoint.

Builds the actual ``MuseGlimmerVisionEncoder`` with the plugin's
``FractionalQ4Config`` (resolved through the real ``from_config`` +
``maybe_update_config`` path), then loads every shard-4 tensor through the
real ``_dequantize_vision_encoder_weights`` generator + ``AutoWeightsLoader``
+ HF->vLLM mapper, exactly as ``MuseGlimmerForCausalLM.load_weights`` does.

After loading, ``process_weights_after_loading`` is run on each quantized
layer (as the model loader does) and the final in-memory parameter dtypes are
asserted:
  * attn.o_proj / mlp.c_fc  -> weight_packed(uint8) + weight_scale(fp16)
                               + weight_offset(fp16)   [4-bit, min->offset]
  * mlp.c_proj              -> weight(int8) + weight_scale(fp16)  [int8]
  * attn.qkv_proj           -> weight(bfloat16)          [dequantized]

This proves the original ``AttributeError: ... has no attribute 'data'`` is
gone and the vision encoder stays quantized in memory.
"""

import sys
from collections import defaultdict

import torch

MODEL = os.environ.get("MODEL", "meta-models/Muse-Glimmer-1.5-30B-INT4")


def main() -> int:
    # Register the plugin so `fractional_q4` resolves to our config class.
    import vllm_fractional_q4

    vllm_fractional_q4.register()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from transformers import MuseGlimmerConfig
    from safetensors import safe_open
    from vllm.model_executor.models.muse_glimmer import (
        MuseGlimmerForCausalLM,
        MuseGlimmerVisionEncoder,
        _dequantize_vision_encoder_weights,
    )
    from vllm.model_executor.models.utils import AutoWeightsLoader
    from vllm_fractional_q4.fractional_q4 import FractionalQ4Config

    # --- Build the quant config through the real resolution path. ---
    import json

    hf_cfg = json.load(open(f"{MODEL}/config.json"))
    quant_dict = dict(hf_cfg["quantization_config"])
    cfg = FractionalQ4Config.from_config(quant_dict)
    cfg.maybe_update_config(MODEL)
    print(f"group_size={cfg.group_size} vision_group_size={cfg.vision_group_size}")
    assert cfg.vision_group_size == 32

    # The vision encoder's MMEncoderAttention is a CustomOp that reads the
    # current vLLM config at construction, so the whole build + load +
    # process_weights sequence must run inside the config context.
    with set_current_vllm_config(VllmConfig()):
        # Single-rank TP group (the parameter classes read it at construction).
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:0",
            local_rank=0,
        )
        ensure_model_parallel_initialized(1, 1)

        # --- Build the real vision encoder with the quant config. ---
        torch.set_default_dtype(torch.bfloat16)
        muse_cfg = MuseGlimmerConfig.from_pretrained(MODEL)
        encoder = MuseGlimmerVisionEncoder(
            muse_cfg, prefix="vision_encoder", quant_config=cfg
        )
        # In the real model the encoder is a child named `vision_encoder` of
        # the top-level module, so the mapper's `vision_encoder.` prefix
        # resolves. Reproduce that by wrapping it in a parent module.
        root = torch.nn.Module()
        root.vision_encoder = encoder

        # --- Load the real shard-4 weights through the real load path. ---
        # The standalone encoder only contains the vision tower, so feed it
        # only the `model.vision_tower.*` tensors (shard 4 also holds the
        # vision_adapter / vision_projection, which live elsewhere).
        shard = f"{MODEL}/model-00004-of-00004.safetensors"
        raw = []
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                if name.startswith("model.vision_tower."):
                    raw.append((name, f.get_tensor(name)))
        print(f"vision-tower raw tensors: {len(raw)}")

        weights = _dequantize_vision_encoder_weights(iter(raw))
        loaded = AutoWeightsLoader(root).load_weights(
            weights, mapper=MuseGlimmerForCausalLM.hf_to_vllm_mapper
        )
        print(f"loaded tensors into vision encoder: {len(loaded)}")

        # --- Run process_weights_after_loading on the quantized layers. ---
        for module in root.modules():
            qm = getattr(module, "quant_method", None)
            if qm is not None and hasattr(qm, "process_weights_after_loading"):
                qm.process_weights_after_loading(module)

    # --- Assert the final in-memory dtypes. ---
    errors = []
    b0 = root.vision_encoder.transformer[0]

    def _check(tag, module, expect):
        for pname, (dtype, shape_ok) in expect.items():
            p = getattr(module, pname, None)
            if p is None:
                errors.append(f"{tag}: missing param {pname}")
                continue
            if p.dtype != dtype:
                errors.append(f"{tag}: {pname} dtype {p.dtype} != {dtype}")
            if not shape_ok(p.shape):
                errors.append(f"{tag}: {pname} shape {tuple(p.shape)} unexpected")
        print(f"[{tag}] " + ", ".join(
            f"{n}={tuple(getattr(module, n).shape)} {getattr(module, n).dtype}"
            for n in expect if getattr(module, n, None) is not None
        ))

    o_proj = b0.attn.o_proj
    _check(
        "o_proj (int4)",
        o_proj,
        {
            "weight_packed": (torch.uint8, lambda s: True),
            "weight_scale": (torch.float16, lambda s: True),
            "weight_offset": (torch.float16, lambda s: True),
        },
    )
    c_fc = b0.mlp.c_fc
    _check(
        "c_fc (int4)",
        c_fc,
        {
            "weight_packed": (torch.uint8, lambda s: True),
            "weight_scale": (torch.float16, lambda s: True),
            "weight_offset": (torch.float16, lambda s: True),
        },
    )
    c_proj = b0.mlp.c_proj
    _check(
        "c_proj (int8)",
        c_proj,
        {
            "weight": (torch.int8, lambda s: True),
            "weight_scale": (torch.float16, lambda s: True),
        },
    )
    qkv = b0.attn.qkv_proj
    _check(
        "qkv_proj (bf16)",
        qkv,
        {"weight": (torch.bfloat16, lambda s: True)},
    )

    # weight_min must be retired on the int4 layers (converted to offset).
    if getattr(o_proj.weight_min, "retired", False) is not True:
        errors.append("o_proj: weight_min not retired")

    if errors:
        print("\n=== ERRORS ===")
        for e in errors:
            print("  " + e)
        return 1

    print("\nALL END-TO-END VISION LOAD ASSERTIONS PASSED")
    print("Vision encoder stays quantized in memory; no AttributeError.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

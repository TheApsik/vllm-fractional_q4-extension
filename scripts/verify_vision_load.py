import os
# Copyright (c) TheApsik
# SPDX-License-Identifier: Apache-2.0
"""Verify the Muse-Glimmer vision-encoder dequant generator against the REAL
shard-4 checkpoint weights.

Runs every shard-4 tensor through ``_dequantize_vision_encoder_weights`` and
asserts the generator emits exactly the tensors the plugin's quant methods
expect:
  * attn.q_proj / attn.k_proj  -> single bf16 ``weight``   (qkv_proj, unquantized)
  * attn.v_proj                -> single bf16 ``weight``   (qkv_proj, unquantized)
  * attn.proj / mlp.fc1        -> weight_packed(uint8) + weight_scale(fp16)
                                  + weight_min(fp16)       (int4 affine, 4-bit)
  * mlp.fc2                    -> weight(int8) + weight_scale(fp16)  (int8)
  * everything else            -> passed through unchanged

This is the core new logic; the plugin quant methods themselves are covered by
the pytest suite, and the HF->vLLM name mapper is pre-existing tested logic.
"""

import sys
from collections import defaultdict

import torch

MODEL = os.environ.get("MODEL", "meta-models/Muse-Glimmer-1.5-30B-INT4")


def main() -> int:
    from vllm.model_executor.models.muse_glimmer import (
        _dequantize_vision_encoder_weights,
    )
    from safetensors import safe_open

    shard = f"{MODEL}/model-00004-of-00004.safetensors"
    raw = []
    with safe_open(shard, framework="pt") as f:
        for name in f.keys():
            raw.append((name, f.get_tensor(name)))
    print(f"shard-4 raw tensors: {len(raw)}")

    out = list(_dequantize_vision_encoder_weights(iter(raw)))
    print(f"generator output tensors: {len(out)}")

    by_module = defaultdict(dict)
    for name, tensor in out:
        module, suffix = name.rsplit(".", 1)
        by_module[module][suffix] = tensor

    counts = defaultdict(int)
    errors = []

    for module, parts in sorted(by_module.items()):
        suffixes = set(parts)
        if module.startswith("model.vision_tower."):
            # The checkpoint also stores bf16 biases for these modules; the
            # generator passes them through unchanged.
            if module.endswith((".q_proj", ".k_proj")):
                if not {"weight"} <= suffixes <= {"weight", "bias"}:
                    errors.append(f"{module}: expected {{weight[, bias]}}, got {suffixes}")
                elif parts["weight"].dtype != torch.bfloat16:
                    errors.append(f"{module}: weight dtype {parts['weight'].dtype}")
                else:
                    counts["qk->bf16"] += 1
            elif module.endswith(".v_proj"):
                if not {"weight"} <= suffixes <= {"weight", "bias"}:
                    errors.append(f"{module}: expected {{weight[, bias]}}, got {suffixes}")
                elif parts["weight"].dtype != torch.bfloat16:
                    errors.append(f"{module}: weight dtype {parts['weight'].dtype}")
                else:
                    counts["v->bf16"] += 1
            elif module.endswith((".proj", ".fc1")):
                if not {"weight_packed", "weight_scale", "weight_min"} <= suffixes <= {
                    "weight_packed",
                    "weight_scale",
                    "weight_min",
                    "bias",
                }:
                    errors.append(f"{module}: expected int4 triple, got {suffixes}")
                else:
                    counts["int4"] += 1
            elif module.endswith(".fc2"):
                if not {"weight", "weight_scale"} <= suffixes <= {
                    "weight",
                    "weight_scale",
                    "bias",
                }:
                    errors.append(f"{module}: expected int8 pair, got {suffixes}")
                else:
                    counts["int8"] += 1
            else:
                counts["passthrough"] += 1
        else:
            counts["non-vision"] += 1

    print("\n=== generator output breakdown ===")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")

    def _show(tag, module):
        parts = by_module.get(module)
        if parts is None:
            errors.append(f"missing module {module}")
            return
        desc = ", ".join(
            f"{s}={tuple(t.shape)} {t.dtype}" for s, t in sorted(parts.items())
        )
        print(f"\n[{tag}] {module}\n    {desc}")

    _show("int4 o_proj", "model.vision_tower.layers.0.attn.proj")
    _show("int4 c_fc", "model.vision_tower.layers.0.mlp.fc1")
    _show("int8 c_proj", "model.vision_tower.layers.0.mlp.fc2")
    _show("bf16 q_proj", "model.vision_tower.layers.0.attn.q_proj")

    if errors:
        print("\n=== ERRORS ===")
        for e in errors:
            print("  " + e)
        return 1

    # 50 vision layers: q/k (100) -> bf16, v (50) -> bf16,
    # proj+fc1 (100) -> int4, fc2 (50) -> int8.
    assert counts["int4"] == 100, f"expected 100 int4 modules, got {counts['int4']}"
    assert counts["int8"] == 50, f"expected 50 int8 modules, got {counts['int8']}"
    assert counts["qk->bf16"] == 100, f"expected 100 qk bf16, got {counts['qk->bf16']}"
    assert counts["v->bf16"] == 50, f"expected 50 v bf16, got {counts['v->bf16']}"

    print("\nALL GENERATOR ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

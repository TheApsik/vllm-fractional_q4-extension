"""Probe: how many tokens does the max video use, with default vs capped num_frames?

Confirms the KV-cache crash root cause (51191-token video profiling) and that
--mm-processor-kwargs '{"num_frames": 32}' caps it.
"""
import os
import sys

MODEL = os.environ.get("MODEL", "meta-models/Muse-Glimmer-1.5-30B-INT4")
SEQ_LEN = int(os.environ.get("SEQ_LEN", "4096"))

from vllm.model_executor.models.muse_glimmer import MuseGlimmerProcessingInfo
from vllm.config import ModelConfig, VllmConfig
from vllm.multimodal.processing import BaseProcessingInfo


def build_info(mm_processor_kwargs):
    model_config = ModelConfig(
        model=MODEL,
        tokenizer=MODEL,
        tokenizer_mode="auto",
        revision=None,
        tokenization_dtype="bfloat16",
        dtype="bfloat16",
        max_model_len=SEQ_LEN,
        multimodal_config=None,
    )
    # Inject the configured mm_processor_kwargs the way the engine would.
    from vllm.config import MultiModalConfig
    mm_config = MultiModalConfig(mm_processor_kwargs=mm_processor_kwargs)
    model_config.multimodal_config = mm_config
    vllm_config = VllmConfig(model_config=model_config)
    info = MuseGlimmerProcessingInfo(ctx=vllm_config, model_config=model_config)
    return info


def report(label, info):
    try:
        toks = info.get_mm_max_tokens_per_item(SEQ_LEN, {"video": 1})
        v = toks.get("video")
        giB = v * 1536 * 2 / 1e9  # hidden 1536, bf16, per token (rough)
        print(f"{label}: video max tokens = {v}  (~{giB:.2f} GiB of hidden states)")
    except Exception as e:
        print(f"{label}: ERROR {type(e).__name__}: {e}")


print("=== default (num_frames=600 from processor_config.json) ===")
report("default", build_info(None))

print("\n=== override num_frames=32 ===")
report("num_frames=32", build_info({"num_frames": 32}))

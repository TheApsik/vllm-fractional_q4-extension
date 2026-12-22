# vLLM plugin: `fractional_q4`

A vLLM plugin that adds support for the **fractional_q4** 4-bit weight format
used by the Muse-Glimmer quantization-aware-trained (QAT) checkpoints, e.g.
[`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4).

This is a **standalone package** that registers a `fractional_q4`
quantization method with vLLM through the `vllm.general_plugins` entry point.
It does not modify vLLM or any other repository — but serving the
Muse-Glimmer checkpoints does require the local vLLM patches described
below (see the model-side note).

## What is fractional_q4

fractional_q4 is a 4-bit **affine** weight quantization. Each group of
`group_size` consecutive columns along the last dimension shares one `scale`
and one `offset` (both stored as `float16`), and each weight is encoded as a
4-bit code in `[0, 15]` such that:

```
weight ~= (code + offset) * scale
```

Codes are packed two-per-byte: the **low nibble holds the even column** and
the **high nibble holds the odd column** (`packing_order = "low_nibble_even_col"`).

In a checkpoint, each quantized module stores three tensors:

| tensor          | dtype    | shape                    |
|-----------------|----------|--------------------------|
| `weight_packed` | `uint8`  | `(N, K // 2)`            |
| `weight_scale`  | `float16`| `(N, K // group_size)`   |
| `weight_offset` | `float16`| `(N, K // group_size)`   |

For the Muse-Glimmer language model, `group_size = 256` (the vision
encoder uses `group_size = 32`). The value is read from
`config.json`'s `quantization_config` when present; otherwise this plugin
resolves it from `packed_quant_config.json` under the `language_model`
scheme (and `vision_encoder.int4_affine` for the vision tower) at load
time.

## How it works

Linear layers and the LM head keep the 4-bit packed weights in memory and
dequantize them on the fly inside a fused Triton GEMM (the same approach
vLLM uses for GPTQ/AWQ); on XPU the native oneDNN `int4_gemm_w4a16` op is
used instead. The token embedding is a gather rather than a GEMM, so it is
dequantized to the compute dtype at load time. When neither Triton nor
oneDNN is available, linear layers and the LM head fall back to load-time
dequantization into the compute dtype.

Tensor-parallel sharding is handled by vLLM's existing parameter classes
(`PackedvLLMParameter` for the packed weight, `GroupQuantScaleParameter` for
the per-group scale/offset), so column-parallel, row-parallel and fused
(QKV / merged) layers all load correctly.

## Scope

**In scope**
- `LinearBase` layers: `QKVParallelLinear`, `MergedColumnParallelLinear`,
  `RowParallelLinear`, `ColumnParallelLinear`.
- `VocabParallelEmbedding` / `ParallelLMHead` (`lm_head`), which the
  Muse-Glimmer checkpoints store in fractional_q4.

**In scope (with the local vLLM patch)**
- The Muse-Glimmer **vision tower**: its `int4_affine` / `int8_symmetric`
  weights are handled by `FractionalQ4VisionInt4Method` /
  `Int8SymmetricLinearMethod`, but only after applying
  `patches/vllm-xpu-local.patch` (see the model-side note above), which
  builds the vision layers with `quant_config` and rewrites the packed
  checkpoint weights into the forms those methods expect. Without the
  patch, the vision tower is loaded unquantized (BF16).

**Out of scope**
- KV-cache quantization and MoE.

> **Model-side note.** In the current vLLM `MuseGlimmerForCausalLM`,
> `lm_head` is built with `quant_config` (so it is handled here), but
> `embed_tokens` is built *without* one. The checkpoint stores `embed_tokens`
> in fractional_q4, so a model-side change is needed for the embedding to
> load at all. This plugin provides the
> `FractionalQ4EmbeddingMethod` that such a change would dispatch to.
>
> Apply the one-line fix with the bundled script (idempotent, safe to
> re-run, `--check` only reports status):
>
> ```bash
> python3 scripts/patch_vllm_embed_tokens.py [--vllm-root /path/to/vllm]
> ```
>
> Run it after installing vLLM and again after pulling upstream changes.
> Without it, startup fails with
> `ValueError: There is no module or parameter named 'model.embed_tokens.weight_offset' ...`.
>
> The bundled script applies only that one-line fix. For the full set of
> local vLLM modifications developed alongside this plugin (vision-tower
> quantization, `num_frames` override, debug logging — see
> `patches/vllm-xpu-local.patch`), use:
>
> ```bash
> python3 scripts/apply_xpu_patches.py [--vllm-root /path/to/vllm]
> ```
>
> It applies `patches/*.patch` with `git apply`, is idempotent (already
> applied patches are skipped) and refuses patches that conflict with
> upstream drift. `--check` only reports status.

## Prerequisites

- Python >= 3.11.
- vLLM installed (the `[vllm]` extra in the install command below pulls it in;
  `vllm` must be available on `PATH` to use `serve.sh` / `serve-dflash.sh`).
- PyTorch matching the vLLM install (CPU-only is enough for the math tests).
- A GPU with enough memory for the packed 4-bit weights plus the
  dequantized embedding (and, on the load-time fallback path, the full
  BF16/FP16 weight set). NVIDIA CUDA (Triton) and Intel XPU (Triton or
  oneDNN) are supported.
- A checkpoint in the fractional_q4 format, e.g.
  [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
  (local path or Hugging Face id). The checkpoint must carry
  `packed_quant_config.json` with the per-scheme `group_size`, and
  `vllm` must ship a model implementation for its architecture
  (e.g. `MuseGlimmerForCausalLM`).
- For `serve-dflash.sh`: a compatible DFlash draft model and vLLM with the
  `dflash` speculative-decoding method.
- For the helper scripts: `bash` (no other shell dependencies).

> **Note.** The plugin must be installed into the *same* environment that
> provides the `vllm` binary used by the scripts (e.g. the `vllm` repo's
> `.venv`, not a different checkout's). Some vLLM versions validate the
> frontend / `ModelConfig` before loading general plugins, so a bare
> `vllm serve` may fail with `Unknown quantization method: fractional_q4`
> even after a successful install. The helper scripts therefore run a
> preflight check (`load_general_plugins()` + `fractional_q4 in
> QUANTIZATION_METHODS`) against the active environment and abort with an
> install hint instead of starting vLLM. If the check fails, reinstall
> with the active environment, e.g.
> `uv pip install -e . --no-deps --no-build-isolation`.

## Install

```bash
# from this folder
pip install .[vllm]
```

The `fractional_q4` method is registered automatically via the
`vllm.general_plugins` entry point. Importing the package never requires
vLLM; `register()` is a no-op when vLLM is not installed.

## Serve

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B-INT4
# or, explicitly:
vllm serve meta-models/Muse-Glimmer-1.5-30B-INT4 --quantization fractional_q4
```

### Example configurations

`serve.sh` and `serve-dflash.sh` accept their own options (`--model`,
`--dflash-model`, `--dflash-tokens`) and forward everything else to
`vllm serve`. Environment variables with the same names work as well.

Plain serving, long context with fp8 KV cache and KV offloading:

```bash
./serve.sh \
  --model meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 393216 \
  --kv-cache-dtype fp8 \
  --max-num-batched-tokens 8192 \
  --mm-processor-kwargs '{"num_frames": 120}' \
  --port 8010 \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 10737418240,
      "secondary_tiers": [
        {"type": "fs", "root_dir": "~/kv_cache", "n_read_threads": 32, "n_write_threads": 16}
      ]
    }
  }'
```

DFlash speculative decoding (15 speculative tokens, i.e. draft block size
minus one). On Intel XPU, if the model ships `.triton_ze/` / `.triton_libs/`,
the scripts pick them up automatically; the scripts also disable
`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` when `--max-model-len` is set,
because the throwaway CUDA-graph estimate over-reserves memory and can
starve the KV cache (see the Prerequisites note):

```bash
./serve-dflash.sh \
  --model meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --dflash-model meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --dflash-tokens 15 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 393216 \
  --kv-cache-dtype fp8 \
  --max-num-batched-tokens 8192 \
  --mm-processor-kwargs '{"num_frames": 120}' \
  --port 8010
```

Minimal form (env vars, defaults: port 8000, utilization 0.9, 2048 batched
tokens):

```bash
MODEL=<model-id-or-path> ./serve.sh
MODEL=<target> DFLASH_MODEL=<draft> ./serve-dflash.sh
```

See the header of each script for the full list of options and overrides.

## Performance

Numbers below come from a single production log
(`serve-dflash-20261222-110611.log`): the server started, CUDA-graph
capture completed, and requests were served end-to-end. The tok/s figures
are derived from the engine's per-iteration log lines (context /
generation token counts, 1-second timestamps), so they are wall-clock
averages over a real interactive session — not a controlled
`vllm bench serve` run, and no TTFT/ITL histograms are available.

### Setup

| | |
|---|---|
| Model | `muse-glimmer` (fractional_q4, bf16 compute) + `assistant` INT4 DFlash drafter |
| Hardware | Intel XPU (Battlemage), 31.25 GiB total, single device (`tensor_parallel_size=1`) |
| vLLM | `0.36.0rc1.dev461+gdd32042a1`, PyTorch 2.15.0+xpu, Python 3.14.4 |
| Speculative decoding | DFlash, 15 speculative tokens |
| Context / KV cache | `--max-model-len 393216`, fp8 KV cache, prefix caching on |
| Batching | `--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 8192`, `--max-num-seqs 64` |

### Observed

| Metric | Value |
|---|---|
| Checkpoint load (target, 4 shards) | ~2 s (1.86 it/s) |
| Memory profiling | 66.51 s |
| Weights in GPU memory | 20.2 GiB (non-KV total: 26.6 GiB) |
| Available KV cache | 3.09 GiB → 412,485 tokens, 1.05× concurrency at 393,216-token requests |
| CUDA-graph capture (PIECEWISE, 51 shapes) | ~11 s |
| First request | ~10 s after server start (`Iteration(0)`, 398 context tokens) |
| Total time to first request | ~2 min from process start (11:06:14 → 11:08:20) |

The 66.51 s profiling phase dominates startup; checkpoint loading itself is
negligible. Because the CUDA-graph memory estimate was disabled
(`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`), the full 3.09 GiB KV budget
was available instead of the ~1.49–1.75 GiB left when the estimate ran.

### Throughput (from iteration log lines)

The session ran from 11:08:20 to 12:02:04 — 3,402 s, 10,892 engine
iterations, all of them doing work (no idle gaps at 1-second resolution).
Derived averages over the whole session:

| Metric | Value | Basis |
|---|---|---|
| Prompt processing | **211 tok/s** | 717,934 context tokens / 3,402 s |
| Token generation | **54 tok/s** | 182,224 generation tokens / 3,402 s |
| Generation per iteration | 17.0 tokens | DFlash speculatively accepts ~17 tokens per step on average |
| Prompt per iteration | 3,452 tokens | 208 context iterations, up to 8,192 tokens (chunked prefill) |

These are **session averages under interactive chat load**, not peak
throughput: traffic was single-request (max 1 context / 2 generation
requests per iteration), so generation tok/s here reflects one decode
stream with DFlash, and prompt tok/s is diluted by decode time between
prompts. The prompt rate is therefore a lower bound on prefill speed;
a saturated `vllm bench serve` run (several concurrency levels, with and
without DFlash) is still to be run to measure peak prompt and generation
throughput.

## Intel XPU

The plugin works on Intel XPU via the native oneDNN `int4_gemm_w4a16` op
(when `vllm_xpu_kernels` is installed) or the Triton GEMM fallback; the
dequantization math itself is pure torch. Registering the method appends
`fractional_q4` to the platform's `supported_quantization` list, and the
minimum capability of 50 is met by any modern XPU. On XPU the Triton
backend additionally needs the Level Zero headers (`ze_api.h`) and an
unversioned `libze_loader.so`, which the system package usually lacks;
the helper scripts pick up a local `.triton_ze/` / `.triton_libs/` from
the model checkout when present.

Install vLLM for XPU from the pre-built wheels (no source build needed):

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install vllm \
  --extra-index-url https://wheels.vllm.ai/nightly/xpu \
  --extra-index-url https://download.pytorch.org/whl/xpu \
  --index-strategy unsafe-best-match
uv pip install -e .
```

Or use the official Docker image `vllm/vllm-openai-xpu` (install this plugin
inside the container). The local vLLM patches described above
(`scripts/apply_xpu_patches.py`) are applied to a source checkout, so
they need a vLLM build from source (e.g. `VLLM_TARGET_DEVICE=xpu pip
install --no-build-isolation -e .` in a `vllm` repo), not just the wheel.

## Layout

```
vllm_fractional_q4/
  __init__.py            # register() entry point (vllm.general_plugins)
  fractional_q4.py       # FractionalQ4Config + linear/embedding methods
  fractional_q4_kernel.py   # Triton fused dequant+GEMM kernel
  fractional_q4_math.py  # pure-torch quantize/dequantize math (no vLLM)
scripts/
  apply_xpu_patches.py      # apply patches/vllm-xpu-local.patch to a vLLM tree
  patch_vllm_embed_tokens.py  # one-line embed_tokens quant_config fix
tests/
  test_fractional_q4_math.py   # CPU-only tests for the QDQ math
  test_vllm_fractional_q4.py   # plugin tests (require vLLM)
```

## Tests

```bash
# pure math (CPU torch only)
pytest tests/test_fractional_q4_math.py

# full plugin (requires vLLM installed)
pytest tests/test_vllm_fractional_q4.py
```

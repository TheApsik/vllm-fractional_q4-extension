#!/usr/bin/env bash
# Launch vLLM with DFlash speculative decoding (method "dflash").
#
# Usage:
#   ./serve-dflash.sh --model <target> --dflash-model <draft>
#   MODEL=<target> DFLASH_MODEL=<draft> ./serve-dflash.sh
#   ./serve-dflash.sh --port 8020   # other args pass through to `vllm serve`
#
# Options (environment variables with the same names work as well):
#   --model <target>         Target model id or path (required).
#   --dflash-model <draft>   Draft model id or path (required).
#   --dflash-tokens <n>      --speculative-config num_speculative_tokens
#                            (default: 15, i.e. draft block size minus one).
#   --served-model-name <n>   Served model name (default: $MODEL).
#   --port <n>                Port (default: 8000).
#   --gpu-memory-utilization <f>  (default: 0.9)
#   --max-model-len <n>       Context length (default: model default).
#   --max-num-batched-tokens <n>  (default: 2048)
#   --kv-cache-dtype <dt>     (default: auto)
#   --mm-processor-kwargs <json>  (default: unset)
#   --kv-offload-dir <dir>    Enable TieringOffloadingSpec KV offload to a
#                             filesystem tier rooted there.
#   --kv-cpu-bytes-to-use <n> CPU-tier budget for KV offload (default: 10 GiB).
#   --log-file <path>         Tee stdout/stderr here (default: logs/serve-dflash-<ts>.log,
#                             or empty string to disable).
#   --debug / --no-debug      DEBUG logging + iteration details (default: off).
#   SERVED_MODEL_NAME, PORT, GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN,
#   MAX_NUM_BATCHED_TOKENS, KV_CACHE_DTYPE, MM_PROCESSOR_KWARGS,
#   KV_OFFLOAD_DIR, KV_CPU_BYTES_TO_USE, LOG_FILE, DEBUG
#                         See serve.sh.
set -euo pipefail
cd "$(dirname "$0")"

# Parse this script's own options; everything else passes through to `vllm serve`.
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)          MODEL="${2:?--model requires a value}"; shift 2 ;;
    --model=*)        MODEL="${1#*=}"; shift ;;
    --dflash-model)   DFLASH_MODEL="${2:?--dflash-model requires a value}"; shift 2 ;;
    --dflash-model=*) DFLASH_MODEL="${1#*=}"; shift ;;
    --dflash-tokens)  DFLASH_TOKENS="${2:?--dflash-tokens requires a value}"; shift 2 ;;
    --dflash-tokens=*) DFLASH_TOKENS="${1#*=}"; shift ;;
    --served-model-name) SERVED_MODEL_NAME="${2:?--served-model-name requires a value}"; shift 2 ;;
    --served-model-name=*) SERVED_MODEL_NAME="${1#*=}"; shift ;;
    --port)           PORT="${2:?--port requires a value}"; shift 2 ;;
    --port=*)         PORT="${1#*=}"; shift ;;
    --gpu-memory-utilization) GPU_MEMORY_UTILIZATION="${2:?--gpu-memory-utilization requires a value}"; shift 2 ;;
    --gpu-memory-utilization=*) GPU_MEMORY_UTILIZATION="${1#*=}"; shift ;;
    --max-model-len)  MAX_MODEL_LEN="${2:?--max-model-len requires a value}"; shift 2 ;;
    --max-model-len=*) MAX_MODEL_LEN="${1#*=}"; shift ;;
    --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="${2:?--max-num-batched-tokens requires a value}"; shift 2 ;;
    --max-num-batched-tokens=*) MAX_NUM_BATCHED_TOKENS="${1#*=}"; shift ;;
    --kv-cache-dtype) KV_CACHE_DTYPE="${2:?--kv-cache-dtype requires a value}"; shift 2 ;;
    --kv-cache-dtype=*) KV_CACHE_DTYPE="${1#*=}"; shift ;;
    --mm-processor-kwargs) MM_PROCESSOR_KWARGS="${2:?--mm-processor-kwargs requires a value}"; shift 2 ;;
    --mm-processor-kwargs=*) MM_PROCESSOR_KWARGS="${1#*=}"; shift ;;
    --kv-offload-dir) KV_OFFLOAD_DIR="${2:?--kv-offload-dir requires a value}"; shift 2 ;;
    --kv-offload-dir=*) KV_OFFLOAD_DIR="${1#*=}"; shift ;;
    --kv-cpu-bytes-to-use) KV_CPU_BYTES_TO_USE="${2:?--kv-cpu-bytes-to-use requires a value}"; shift 2 ;;
    --kv-cpu-bytes-to-use=*) KV_CPU_BYTES_TO_USE="${1#*=}"; shift ;;
    --log-file)       LOG_FILE="${2:?--log-file requires a value}"; shift 2 ;;
    --log-file=*)     LOG_FILE="${1#*=}"; shift ;;
    --debug)          DEBUG=1; shift ;;
    --no-debug)       DEBUG=0; shift ;;
    --) shift; PASSTHROUGH_ARGS+=("$@"); break ;;
    *) PASSTHROUGH_ARGS+=("$1"); shift ;;
  esac
done
: "${MODEL:?Set MODEL or pass --model}"

# Intel XPU / Level Zero support (best-effort, only when the model ships
# the local headers/libs). On XPU the Triton backend needs ze_api.h and an
# unversioned libze_loader.so, which the system package usually lacks
# (only libze_loader.so.1 is installed). A model checkout may carry them
# in .triton_ze/include and .triton_libs; point the scripts there when
# present. On CUDA hosts this block is a no-op.
if [[ -n "${MODEL:-}" && -d "$MODEL/.triton_libs" ]]; then
  export LIBRARY_PATH="$MODEL/.triton_libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$MODEL/.triton_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
if [[ -n "${MODEL:-}" && -d "$MODEL/.triton_ze/include" ]]; then
  export TRITON_CUDACRT_PATH="$MODEL/.triton_ze/include"
fi
: "${DFLASH_MODEL:?Set DFLASH_MODEL or pass --dflash-model}"

# The throwaway CUDA-graph capture estimate can starve the KV budget
# (it overestimates the real capture cost); disable it by default when
# a long context is requested. Override with
# VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1.
if [[ -n "${MAX_MODEL_LEN:-}" && -z "${VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS+x}" ]]; then
  export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
fi

EXTRA_DEBUG_ARGS=()
if [[ "${DEBUG:-0}" != "0" ]]; then
  export VLLM_LOGGING_LEVEL=DEBUG
  EXTRA_DEBUG_ARGS+=(--enable-logging-iteration-details)
fi

if [[ -z "${LOG_FILE+x}" ]]; then LOG_FILE="logs/serve-dflash-$(date +%Y%m%d-%H%M%S).log"; fi
if [[ -n "$LOG_FILE" ]]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  echo "Logging to $LOG_FILE"
  exec > >(tee "$LOG_FILE") 2>&1
fi

ARGS=(
  serve "$MODEL"
  --served-model-name "${SERVED_MODEL_NAME:-$MODEL}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-2048}"
  --enable-prefix-caching
  --port "${PORT:-8000}"
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DFLASH_MODEL\",\"num_speculative_tokens\":${DFLASH_TOKENS:-15}}"
  --max-num-seqs "${MAX_NUM_SEQS:-64}"
)
[[ -n "${MAX_MODEL_LEN:-}" ]] && ARGS+=(--max-model-len "$MAX_MODEL_LEN")
[[ -n "${KV_CACHE_DTYPE:-}" ]] && ARGS+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
[[ -n "${MM_PROCESSOR_KWARGS:-}" ]] && ARGS+=(--mm-processor-kwargs "$MM_PROCESSOR_KWARGS")
if [[ -n "${KV_OFFLOAD_DIR:-}" ]]; then
  ARGS+=(--kv-transfer-config "{
    \"kv_connector\": \"OffloadingConnector\",
    \"kv_role\": \"kv_both\",
    \"kv_connector_extra_config\": {
      \"spec_name\": \"TieringOffloadingSpec\",
      \"cpu_bytes_to_use\": ${KV_CPU_BYTES_TO_USE:-10737418240},
      \"secondary_tiers\": [
        {\"type\": \"fs\", \"root_dir\": \"$KV_OFFLOAD_DIR\", \"n_read_threads\": 32, \"n_write_threads\": 16}
      ]
    }
  }")
fi
# This version of vLLM validates the frontend (and ModelConfig) before
# loading general plugins, so a custom quantization method such as
# fractional_q4 must be registered explicitly first. Run this through
# the same interpreter that `vllm` uses, so the check validates the
# environment that will actually serve.
VLLM_PY="$(command -v python3 || true)"
if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  VLLM_PY="$VIRTUAL_ENV/bin/python"
fi
if [[ -n "$VLLM_PY" ]] && ! "$VLLM_PY" -c "
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.model_executor.layers import quantization as _q
raise SystemExit(0 if 'fractional_q4' in _q.QUANTIZATION_METHODS else 1)
" 2>/dev/null; then
  echo "ERROR: fractional_q4 is not registered in the active vLLM." >&2
  echo "Install this plugin into the active environment first, e.g.:" >&2
  echo "  uv pip install -e . --no-deps --no-build-isolation" >&2
  echo "or, without uv: pip install -e . --no-deps --no-build-isolation" >&2
  exit 1
fi

exec vllm "${ARGS[@]}" "${EXTRA_DEBUG_ARGS[@]}" "${PASSTHROUGH_ARGS[@]}"

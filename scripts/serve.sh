#!/usr/bin/env bash
# Launch the vLLM OpenAI-compatible server for Qwen3.6-35B-A3B.
#
#   ./serve.sh              # use the profile named in ../config.env
#   ./serve.sh awq          # override the profile for this run
#   QWEN_NO_SPEC=1 ./serve.sh   # disable speculative decoding (A/B testing)
set -euo pipefail

CQ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# The venv activate script reads $LD_LIBRARY_PATH without a default, which trips
# `set -u` under systemd's clean environment (an interactive shell happens to
# have it set, which is why this only breaks as a service).
set +u
source /opt/pytorch/bin/activate
set -u

source "$CQ_ROOT/config.env"
PROFILE="${1:-$QWEN_PROFILE}"
PROFILE_FILE="$CQ_ROOT/scripts/profiles/${PROFILE}.env"
[[ -f "$PROFILE_FILE" ]] || { echo "no such profile: $PROFILE ($PROFILE_FILE)" >&2; exit 1; }
source "$PROFILE_FILE"

# --- performance environment -------------------------------------------------
# Only 4 vCPU on g6e.xlarge, so host-side overhead is a real decode bottleneck.
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
# This image cannot JIT-compile anything through FlashInfer: /opt/pytorch/cuda
# ships CUDA 13.0 headers (CUDART_VERSION 13000) alongside an nvcc 13.2 binary,
# so CCCL aborts with "CUDA compiler and CUDA toolkit headers are incompatible".
# The mismatch is real, not a spurious guard -- forcing past the check fails
# later with 'macro "__cudaLaunch" requires 2 arguments'. So: keep sampling on
# vLLM's native PyTorch path, and keep attention on Triton. FlashInfer's
# precompiled cubins do not cover this model's head_dim 256 with fp8 KV, which
# is what pushed it into JIT in the first place.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Keep torch.compile artifacts on disk so restarts skip recompilation.
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CQ_ROOT/.vllm_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CQ_ROOT/.inductor_cache}"
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR"
[[ -n "${QWEN_API_KEY:-}" ]] && export VLLM_API_KEY="$QWEN_API_KEY"

ARGS=(
  "$MODEL"
  --served-model-name "$QWEN_SERVED_NAME"
  --host "$QWEN_HOST"
  --port "$QWEN_PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --attention-backend TRITON_ATTN
  --enable-prefix-caching
  --async-scheduling
  # Thinking mode: split reasoning_content out of content for API clients.
  --reasoning-parser qwen3
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  # Vision tower is resident either way; these caps bound per-request work
  # and the memory-profiling dummy inputs.
  --limit-mm-per-prompt '{"image":4,"video":1}'
)

if [[ -n "${SPEC_CONFIG:-}" && -z "${QWEN_NO_SPEC:-}" ]]; then
  ARGS+=(--speculative-config "$SPEC_CONFIG")
fi

echo "profile=$PROFILE model=$MODEL len=$MAX_MODEL_LEN spec=${SPEC_CONFIG:-none}" >&2
exec vllm serve "${ARGS[@]}"

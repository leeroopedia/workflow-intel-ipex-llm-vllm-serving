#!/bin/bash
# Start vLLM serving with IPEX-LLM backend on Intel XPU.
#
# Configure via environment variables:
#   MODEL_PATH              - HuggingFace model ID or local path (required)
#   SERVED_MODEL_NAME       - Model alias in API (default: derived from path)
#   TENSOR_PARALLEL_SIZE    - Number of GPUs (default: 1)
#   MAX_NUM_SEQS            - Max concurrent sequences (default: 256)
#   MAX_NUM_BATCHED_TOKENS  - Max tokens per batch (default: 4096)
#   MAX_MODEL_LEN           - Max sequence length (default: 2048)
#   LOAD_IN_LOW_BIT         - Quantization format (default: fp8)
#   PORT                    - Listening port (default: 8000)
#
# Usage:
#   MODEL_PATH=meta-llama/Llama-2-7b-chat-hf ./docker/start-vllm-service.sh

set -euo pipefail

MODEL_PATH=${MODEL_PATH:?"MODEL_PATH must be set"}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-$(basename "$MODEL_PATH")}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-4096}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-2048}
LOAD_IN_LOW_BIT=${LOAD_IN_LOW_BIT:-"fp8"}
PORT=${PORT:-8000}

echo "=========================================="
echo " IPEX-LLM vLLM Serving"
echo "=========================================="
echo "Model:                $MODEL_PATH"
echo "Served model name:    $SERVED_MODEL_NAME"
echo "Tensor parallel size: $TENSOR_PARALLEL_SIZE"
echo "Max num sequences:    $MAX_NUM_SEQS"
echo "Max batched tokens:   $MAX_NUM_BATCHED_TOKENS"
echo "Max model length:     $MAX_MODEL_LEN"
echo "Quantization:         $LOAD_IN_LOW_BIT"
echo "Port:                 $PORT"
echo "=========================================="

# Intel XPU runtime configuration
export USE_XETLA=OFF
export SYCL_CACHE_PERSISTENT=1
export SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=2
export FI_PROVIDER=shm
export TORCH_LLM_ALLREDUCE=0

# oneCCL communication settings
export CCL_WORKER_COUNT=2
export CCL_ATL_TRANSPORT=ofi
export CCL_ZE_IPC_EXCHANGE=sockets
export CCL_ATL_SHM=1
export CCL_SAME_STREAM=1
export CCL_BLOCKING_WAIT=0

# vLLM / IPEX-LLM settings
export VLLM_USE_V1=0
export IPEX_LLM_LOWBIT=$LOAD_IN_LOW_BIT

# Source oneAPI environment if available
if [ -f /opt/intel/1ccl-wks/setvars.sh ]; then
    source /opt/intel/1ccl-wks/setvars.sh
fi

python -m ipex_llm.vllm.xpu.entrypoints.openai.api_server \
  --served-model-name "$SERVED_MODEL_NAME" \
  --port "$PORT" \
  --model "$MODEL_PATH" \
  --trust-remote-code \
  --block-size 8 \
  --gpu-memory-utilization 0.95 \
  --device xpu \
  --dtype float16 \
  --enforce-eager \
  --load-in-low-bit "$LOAD_IN_LOW_BIT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" \
  --disable-async-output-proc \
  --distributed-executor-backend ray

# Dockerfile for IPEX-LLM vLLM Serving on Intel XPU
#
# Build:
#   docker build -t ipex-llm-vllm-serving -f docker/Dockerfile .
#
# Run (offline inference):
#   docker run --rm --device /dev/dri \
#     -v /path/to/models:/models \
#     ipex-llm-vllm-serving \
#     python scripts/offline_inference.py --model /models/Llama-2-7b-chat-hf
#
# Run (API server):
#   docker run --rm --device /dev/dri -p 8000:8000 \
#     -v /path/to/models:/models \
#     ipex-llm-vllm-serving \
#     python scripts/start_server.py --model /models/Llama-2-7b-chat-hf

FROM intel/intel-extension-for-pytorch:2.1.30-xpu

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir ipex-llm[xpu,serving] \
      --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/

# Copy application code
COPY . .

# Default environment variables for Intel XPU
ENV USE_XETLA=OFF \
    SYCL_CACHE_PERSISTENT=1 \
    SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS=2 \
    FI_PROVIDER=shm \
    TORCH_LLM_ALLREDUCE=0 \
    CCL_WORKER_COUNT=2 \
    CCL_ATL_TRANSPORT=ofi \
    CCL_ZE_IPC_EXCHANGE=sockets \
    CCL_ATL_SHM=1 \
    CCL_SAME_STREAM=1 \
    CCL_BLOCKING_WAIT=0 \
    VLLM_USE_V1=0

EXPOSE 8000

# Default command: start the API server
CMD ["python", "scripts/start_server.py", "--help"]

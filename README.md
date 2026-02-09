# IPEX-LLM vLLM Serving on Intel XPU

> High-throughput LLM inference serving on Intel GPUs using vLLM with IPEX-LLM low-bit quantization.

## Overview

### What is this?

A ready-to-use workflow for deploying Large Language Models as inference services on Intel GPU hardware. It combines [vLLM](https://docs.vllm.ai)'s continuous batching and PagedAttention with [IPEX-LLM](https://github.com/intel/ipex-llm)'s low-bit quantization (FP8/FP6/INT4) to serve models efficiently on Intel Arc, Flex, and Max GPUs.

### Why use this?

Running LLMs in production requires handling multiple concurrent requests with low latency and high throughput. Without a serving framework, you'd need to build request queuing, batching, memory management, and API layers from scratch. This workflow provides all of that out of the box, optimized for Intel hardware through IPEX-LLM's quantization kernels.

### When to use this?

Use this workflow when you need to:

- Deploy an LLM as a production REST API on Intel GPU infrastructure
- Serve concurrent users with OpenAI-compatible endpoints
- Run batch inference over large prompt sets without an API server
- Benchmark inference performance across quantization levels

**Example use cases:**

- Deploying a Llama 2 chatbot API on Intel Max GPUs
- Running batch text generation across thousands of prompts
- Comparing FP8 vs INT4 throughput for a specific model
- Multi-GPU serving of 13B+ parameter models with tensor parallelism

---

## Quick Start

### Prerequisites

- Python 3.10+
- Intel GPU (Arc, Flex, or Max series)
- Intel oneAPI Base Toolkit (for non-Docker deployments)
- `ipex-llm[xpu,serving]` installed ([installation guide](https://ipex-llm.readthedocs.io/en/latest/doc/LLM/Quickstart/install_linux_gpu.html))

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-intel-ipex-llm-vllm-serving.git
cd workflow-intel-ipex-llm-vllm-serving
pip install -r requirements.txt
```

For Intel XPU support, also install `ipex-llm`:

```bash
pip install ipex-llm[xpu,serving] --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
```

### Basic Usage

**Offline batch inference** (no server needed):

```bash
python scripts/offline_inference.py --model meta-llama/Llama-2-7b-chat-hf
```

**Start an OpenAI-compatible API server:**

```bash
python scripts/start_server.py --model meta-llama/Llama-2-7b-chat-hf --port 8000
```

**Test the running server:**

```bash
# In another terminal
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Llama-2-7b-chat-hf", "prompt": "Hello!", "max_tokens": 64}'
```

---

## Project Structure

```
workflow-intel-ipex-llm-vllm-serving/
├── README.md
├── requirements.txt
├── config/
│   └── serving_config.yaml        # Default configuration parameters
├── src/
│   ├── __init__.py
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── model_loader.py        # LLM engine initialization with IPEX-LLM
│   │   └── environment.py         # Intel XPU environment setup
│   └── serving/
│       ├── __init__.py
│       └── api_server.py          # OpenAI-compatible API server launcher
├── scripts/
│   ├── offline_inference.py       # Batch inference entry point
│   ├── start_server.py            # API server entry point
│   └── test_api.py                # Server health check / test client
├── benchmarks/
│   ├── benchmark_throughput.py    # Throughput measurement
│   └── benchmark_latency.py       # Latency measurement
├── docker/
│   ├── Dockerfile                 # Container image for XPU serving
│   └── start-vllm-service.sh     # Shell script for Docker/bare-metal launch
└── .gitignore
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around two concerns: the **engine** (model loading and quantization) and **serving** (API exposure). Scripts provide clear entry points for the three main use cases: offline inference, online serving, and benchmarking. Docker artifacts are separated for containerized deployments.

---

## Configuration

All defaults are in `config/serving_config.yaml`. Every parameter can be overridden via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model ID or local path | *(required)* |
| `--low-bit` | Quantization format: `fp8`, `fp6`, `fp4`, `sym_int4`, `fp16` | `fp8` |
| `--tensor-parallel-size` | Number of GPUs for tensor parallelism | `1` |
| `--max-model-len` | Maximum sequence length | `2048` |
| `--max-num-batched-tokens` | Maximum tokens processed per batch | `4096` |
| `--max-num-seqs` | Maximum concurrent sequences (online serving) | `256` |
| `--port` | API server port | `8000` |
| `--gpu-memory-utilization` | Fraction of GPU memory to allocate | `0.95` |

### Quantization Formats

| Format | Compression | Quality | Best For |
|--------|-------------|---------|----------|
| `fp16` | None | Highest | Baseline / quality-critical |
| `fp8` | 2x | Very high | Production serving (recommended) |
| `fp6` | 2.7x | High | Balanced compression |
| `sym_int4` | 4x | Good | Memory-constrained environments |
| `fp4` | 4x | Moderate | Maximum throughput |

---

## Detailed Usage

### Step 1: Environment Setup

For bare-metal deployments, source the oneAPI toolkit:

```bash
source /opt/intel/oneapi/setvars.sh
```

For Docker, use the provided Dockerfile which handles this automatically:

```bash
docker build -t ipex-llm-vllm-serving -f docker/Dockerfile .
docker run --rm --device /dev/dri -p 8000:8000 \
  -v /path/to/models:/models \
  ipex-llm-vllm-serving \
  python scripts/start_server.py --model /models/Llama-2-7b-chat-hf
```

### Step 2: Offline Batch Inference

Process a batch of prompts without running a server:

```bash
python scripts/offline_inference.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --low-bit fp8 \
  --temperature 0.8 \
  --top-p 0.95 \
  --max-tokens 256 \
  --prompts "What is AI?" "Explain quantum computing"
```

### Step 3: Online API Serving

Start the OpenAI-compatible server:

```bash
python scripts/start_server.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --low-bit fp8 \
  --port 8000 \
  --tensor-parallel-size 1
```

Or use the shell script for Docker/bare-metal:

```bash
MODEL_PATH=meta-llama/Llama-2-7b-chat-hf \
LOAD_IN_LOW_BIT=fp8 \
PORT=8000 \
  bash docker/start-vllm-service.sh
```

The server exposes:
- `POST /v1/completions` — text completions
- `POST /v1/chat/completions` — chat completions
- `GET /v1/models` — list served models

### Step 4: Test the Server

```bash
python scripts/test_api.py --base-url http://localhost:8000
```

### Step 5: Benchmarking

**Throughput benchmark:**

```bash
python benchmarks/benchmark_throughput.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --num-prompts 100 \
  --input-len 128 \
  --output-len 128 \
  --output-json results_throughput.json
```

**Latency benchmark:**

```bash
python benchmarks/benchmark_latency.py \
  --model meta-llama/Llama-2-7b-chat-hf \
  --batch-size 8 \
  --input-len 32 \
  --output-len 128 \
  --output-json results_latency.json
```

### Multi-GPU Serving

For models larger than a single GPU's memory, use tensor parallelism:

```bash
python scripts/start_server.py \
  --model meta-llama/Llama-2-70b-chat-hf \
  --tensor-parallel-size 4 \
  --low-bit sym_int4 \
  --max-model-len 4096
```

---

## References

- [IPEX-LLM GitHub Repository](https://github.com/intel/ipex-llm)
- [IPEX-LLM vLLM Quickstart](https://ipex-llm.readthedocs.io/en/latest/doc/LLM/Quickstart/vLLM_quickstart.html)
- [vLLM Documentation](https://docs.vllm.ai)
- [Intel oneAPI Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/toolkits.html)

---

## License

This project is licensed under the Apache License 2.0. See the original [IPEX-LLM repository](https://github.com/intel/ipex-llm) for upstream licensing.

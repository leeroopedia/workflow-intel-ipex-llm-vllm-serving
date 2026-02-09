"""
Launch an OpenAI-compatible API server using IPEX-LLM vLLM backend.

This module provides a helper to start the vLLM API server with the
correct IPEX-LLM entrypoint and Intel XPU configuration. The server
exposes /v1/completions and /v1/chat/completions endpoints compatible
with OpenAI client libraries.
"""

import logging
import subprocess
import sys
from typing import List, Optional

logger = logging.getLogger(__name__)


def build_server_command(
    model: str,
    served_model_name: Optional[str] = None,
    port: int = 8000,
    host: str = "0.0.0.0",
    load_in_low_bit: str = "fp8",
    tensor_parallel_size: int = 1,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 4096,
    max_num_seqs: int = 256,
    block_size: int = 8,
    gpu_memory_utilization: float = 0.95,
    dtype: str = "float16",
    device: str = "xpu",
) -> List[str]:
    """Build the command to launch the vLLM OpenAI API server.

    Args:
        model: HuggingFace model ID or local path.
        served_model_name: Alias for the model in the API. Defaults to model path.
        port: Port to listen on.
        host: Host to bind to.
        load_in_low_bit: IPEX-LLM quantization format.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        max_model_len: Maximum sequence length.
        max_num_batched_tokens: Maximum tokens per batch.
        max_num_seqs: Maximum concurrent sequences.
        block_size: KV cache block size.
        gpu_memory_utilization: Fraction of GPU memory to use.
        dtype: Compute data type.
        device: Target device.

    Returns:
        List of command-line arguments to launch the server.
    """
    if served_model_name is None:
        served_model_name = model.split("/")[-1]

    cmd = [
        sys.executable, "-m",
        "ipex_llm.vllm.xpu.entrypoints.openai.api_server",
        "--served-model-name", served_model_name,
        "--host", host,
        "--port", str(port),
        "--model", model,
        "--trust-remote-code",
        "--block-size", str(block_size),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--device", device,
        "--dtype", dtype,
        "--enforce-eager",
        "--load-in-low-bit", load_in_low_bit,
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--max-num-seqs", str(max_num_seqs),
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--disable-async-output-proc",
        "--distributed-executor-backend", "ray",
    ]
    return cmd


def launch_server(
    model: str,
    served_model_name: Optional[str] = None,
    port: int = 8000,
    host: str = "0.0.0.0",
    load_in_low_bit: str = "fp8",
    tensor_parallel_size: int = 1,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 4096,
    max_num_seqs: int = 256,
    block_size: int = 8,
    gpu_memory_utilization: float = 0.95,
    dtype: str = "float16",
    device: str = "xpu",
) -> None:
    """Launch the vLLM OpenAI-compatible API server.

    This blocks until the server process exits. The server exposes:
      - POST /v1/completions
      - POST /v1/chat/completions

    Args:
        model: HuggingFace model ID or local path.
        served_model_name: Alias for the model in the API.
        port: Port to listen on.
        host: Host to bind to.
        load_in_low_bit: IPEX-LLM quantization format.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        max_model_len: Maximum sequence length.
        max_num_batched_tokens: Maximum tokens per batch.
        max_num_seqs: Maximum concurrent sequences.
        block_size: KV cache block size.
        gpu_memory_utilization: Fraction of GPU memory to use.
        dtype: Compute data type.
        device: Target device.
    """
    cmd = build_server_command(
        model=model,
        served_model_name=served_model_name,
        port=port,
        host=host,
        load_in_low_bit=load_in_low_bit,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        block_size=block_size,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype=dtype,
        device=device,
    )

    logger.info("Starting vLLM API server on %s:%d", host, port)
    logger.info("Model: %s (served as: %s)", model, served_model_name or model.split("/")[-1])
    logger.info("Command: %s", " ".join(cmd))

    subprocess.run(cmd, check=True)

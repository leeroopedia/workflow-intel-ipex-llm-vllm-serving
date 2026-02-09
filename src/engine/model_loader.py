"""
Model loading and engine initialization for IPEX-LLM vLLM serving.

This module wraps the IPEXLLMClass engine to load models with low-bit
quantization on Intel XPU hardware. It handles device configuration,
quantization settings, and tensor parallelism.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def create_llm_engine(
    model: str,
    load_in_low_bit: str = "fp8",
    device: str = "xpu",
    dtype: str = "float16",
    tensor_parallel_size: int = 1,
    max_model_len: int = 2048,
    max_num_batched_tokens: int = 4096,
    max_num_seqs: int = 256,
    block_size: int = 8,
    gpu_memory_utilization: float = 0.95,
    trust_remote_code: bool = True,
    enforce_eager: bool = True,
    disable_async_output_proc: bool = True,
    distributed_executor_backend: str = "ray",
):
    """Create an IPEX-LLM vLLM engine instance.

    Loads the specified model with IPEX-LLM low-bit quantization and
    initializes the vLLM engine for inference on Intel XPU.

    Args:
        model: HuggingFace model ID or local path to model weights.
        load_in_low_bit: Quantization format. One of "fp8", "fp6", "fp4",
            "sym_int4", "woq_int4", "fp16".
        device: Target device. Use "xpu" for Intel GPU.
        dtype: Compute data type. Use "float16" for XPU compatibility.
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        max_model_len: Maximum sequence length the model can handle.
        max_num_batched_tokens: Maximum number of tokens processed in a batch.
        max_num_seqs: Maximum number of concurrent sequences.
        block_size: KV cache block size.
        gpu_memory_utilization: Fraction of GPU memory to allocate.
        trust_remote_code: Whether to trust remote code from HuggingFace.
        enforce_eager: Disable CUDA graph (required for XPU).
        disable_async_output_proc: Disable async output processing (required for XPU).
        distributed_executor_backend: Backend for multi-GPU distribution.

    Returns:
        An initialized LLM engine ready for inference.

    Example:
        >>> llm = create_llm_engine(
        ...     model="meta-llama/Llama-2-7b-chat-hf",
        ...     load_in_low_bit="fp8",
        ...     tensor_parallel_size=1,
        ... )
    """
    from ipex_llm.vllm.xpu.engine import IPEXLLMClass as LLM

    logger.info("Loading model: %s", model)
    logger.info("Quantization: %s", load_in_low_bit)
    logger.info("Device: %s, Tensor parallel size: %d", device, tensor_parallel_size)

    llm = LLM(
        model=model,
        device=device,
        dtype=dtype,
        enforce_eager=enforce_eager,
        load_in_low_bit=load_in_low_bit,
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        block_size=block_size,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=trust_remote_code,
        disable_async_output_proc=disable_async_output_proc,
        distributed_executor_backend=distributed_executor_backend,
    )

    logger.info("Model loaded successfully")
    return llm

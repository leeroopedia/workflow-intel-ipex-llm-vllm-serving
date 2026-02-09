"""
Environment configuration for IPEX-LLM vLLM serving on Intel XPU.

Sets the required SYCL, oneCCL, and vLLM environment variables for
running on Intel GPU hardware. Call `configure_environment()` before
initializing the engine.
"""

import logging
import os

logger = logging.getLogger(__name__)


def configure_environment(load_in_low_bit: str = "fp8") -> None:
    """Configure environment variables for Intel XPU serving.

    Sets SYCL runtime, oneCCL communication, and IPEX-LLM variables
    required for vLLM to operate on Intel GPU hardware.

    Args:
        load_in_low_bit: Quantization format, propagated to IPEX_LLM_LOWBIT
            for correct MoE kernel selection.
    """
    env_vars = {
        # SYCL / Level Zero runtime
        "USE_XETLA": "OFF",
        "SYCL_CACHE_PERSISTENT": "1",
        "SYCL_PI_LEVEL_ZERO_USE_IMMEDIATE_COMMANDLISTS": "2",
        # oneCCL communication (for tensor parallelism)
        "FI_PROVIDER": "shm",
        "TORCH_LLM_ALLREDUCE": "0",
        "CCL_WORKER_COUNT": "2",
        "CCL_ATL_TRANSPORT": "ofi",
        "CCL_ZE_IPC_EXCHANGE": "sockets",
        "CCL_ATL_SHM": "1",
        "CCL_SAME_STREAM": "1",
        "CCL_BLOCKING_WAIT": "0",
        # vLLM engine selection
        "VLLM_USE_V1": "0",
        # IPEX-LLM low-bit info for MoE kernels
        "IPEX_LLM_LOWBIT": load_in_low_bit,
    }

    for key, value in env_vars.items():
        os.environ[key] = value
        logger.debug("Set %s=%s", key, value)

    logger.info(
        "Environment configured for Intel XPU serving (low_bit=%s)",
        load_in_low_bit,
    )

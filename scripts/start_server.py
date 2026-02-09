#!/usr/bin/env python3
"""
Start the vLLM OpenAI-compatible API server with IPEX-LLM backend.

Launches a REST API server exposing /v1/completions and
/v1/chat/completions endpoints, compatible with OpenAI client libraries.

Usage:
    python scripts/start_server.py --model meta-llama/Llama-2-7b-chat-hf
    python scripts/start_server.py --model /path/to/model --port 8080 --low-bit sym_int4
    python scripts/start_server.py --help

Test with curl:
    curl http://localhost:8000/v1/completions \\
      -H "Content-Type: application/json" \\
      -d '{"model": "llama-2-7b", "prompt": "Hello, world!", "max_tokens": 64}'
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.environment import configure_environment
from src.serving.api_server import launch_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model ID or local path to model weights.",
    )
    parser.add_argument(
        "--served-model-name",
        type=str,
        default=None,
        help="Alias for the model exposed via API (default: derived from model path).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--low-bit",
        type=str,
        default="fp8",
        choices=["fp8", "fp6", "fp4", "sym_int4", "woq_int4", "fp16"],
        help="Quantization format (default: fp8).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=2048,
        help="Maximum sequence length (default: 2048).",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=4096,
        help="Maximum tokens per batch (default: 4096).",
    )
    parser.add_argument(
        "--max-num-seqs",
        type=int,
        default=256,
        help="Maximum concurrent sequences (default: 256).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.95,
        help="Fraction of GPU memory to allocate (default: 0.95).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Step 1: Configure environment
    configure_environment(load_in_low_bit=args.low_bit)

    # Step 2: Launch server
    logger.info("Launching vLLM API server...")
    launch_server(
        model=args.model,
        served_model_name=args.served_model_name,
        port=args.port,
        host=args.host,
        load_in_low_bit=args.low_bit,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )


if __name__ == "__main__":
    main()

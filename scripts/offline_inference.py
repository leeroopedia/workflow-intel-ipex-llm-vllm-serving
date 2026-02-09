#!/usr/bin/env python3
"""
Offline batch inference using IPEX-LLM vLLM engine on Intel XPU.

Loads a model with low-bit quantization and generates completions
for a batch of prompts in a single pass — no server required.

Usage:
    python scripts/offline_inference.py --model meta-llama/Llama-2-7b-chat-hf
    python scripts/offline_inference.py --model /path/to/local/model --low-bit sym_int4
    python scripts/offline_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.environment import configure_environment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Default sample prompts
DEFAULT_PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]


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
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (default: 0.8).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling threshold (default: 0.95).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per prompt (default: 256).",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=None,
        help="Custom prompts. If not provided, uses built-in examples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Step 1: Configure environment
    configure_environment(load_in_low_bit=args.low_bit)

    # Step 2: Import vLLM components (after environment is set)
    from vllm import SamplingParams
    from src.engine.model_loader import create_llm_engine

    # Step 3: Create sampling parameters
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    # Step 4: Load model
    logger.info("Initializing IPEX-LLM vLLM engine...")
    llm = create_llm_engine(
        model=args.model,
        load_in_low_bit=args.low_bit,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )

    # Step 5: Generate
    prompts = args.prompts if args.prompts else DEFAULT_PROMPTS
    logger.info("Generating completions for %d prompts...", len(prompts))

    outputs = llm.generate(prompts, sampling_params)

    # Step 6: Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"\nPrompt:    {prompt!r}")
        print(f"Generated: {generated_text!r}")

    logger.info("Completed successfully!")


if __name__ == "__main__":
    main()

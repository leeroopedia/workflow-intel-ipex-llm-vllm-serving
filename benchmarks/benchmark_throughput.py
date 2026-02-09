#!/usr/bin/env python3
"""
Benchmark throughput of IPEX-LLM vLLM inference on Intel XPU.

Generates synthetic prompts and measures tokens-per-second throughput
for the offline inference engine.

Usage:
    python benchmarks/benchmark_throughput.py --model meta-llama/Llama-2-7b-chat-hf
    python benchmarks/benchmark_throughput.py --model /path/to/model --num-prompts 50 --input-len 128 --output-len 128
    python benchmarks/benchmark_throughput.py --help
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.environment import configure_environment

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
    parser.add_argument("--model", type=str, required=True, help="Model path or HF ID.")
    parser.add_argument("--low-bit", type=str, default="fp8",
                        choices=["fp8", "fp6", "fp4", "sym_int4", "woq_int4", "fp16"],
                        help="Quantization format (default: fp8).")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism.")
    parser.add_argument("--num-prompts", type=int, default=100,
                        help="Number of prompts to generate (default: 100).")
    parser.add_argument("--input-len", type=int, default=128,
                        help="Input prompt length in tokens (default: 128).")
    parser.add_argument("--output-len", type=int, default=128,
                        help="Output length in tokens (default: 128).")
    parser.add_argument("--max-model-len", type=int, default=2048,
                        help="Maximum model sequence length (default: 2048).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Path to save results as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    configure_environment(load_in_low_bit=args.low_bit)

    from vllm import SamplingParams
    from src.engine.model_loader import create_llm_engine
    from transformers import AutoTokenizer

    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # Generate synthetic prompts
    logger.info("Generating %d synthetic prompts (input_len=%d)...",
                args.num_prompts, args.input_len)
    vocab_size = tokenizer.vocab_size
    prompts: List[str] = []
    for _ in range(args.num_prompts):
        token_ids = [random.randint(0, vocab_size - 1) for _ in range(args.input_len)]
        prompt = tokenizer.decode(token_ids)
        prompts.append(prompt)

    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.output_len,
    )

    logger.info("Initializing engine...")
    llm = create_llm_engine(
        model=args.model,
        load_in_low_bit=args.low_bit,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
    )

    logger.info("Running throughput benchmark...")
    start = time.perf_counter()
    llm.generate(prompts, sampling_params)
    elapsed = time.perf_counter() - start

    total_tokens = args.num_prompts * (args.input_len + args.output_len)
    output_tokens = args.num_prompts * args.output_len

    print("\n" + "=" * 60)
    print("THROUGHPUT BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Model:            {args.model}")
    print(f"  Quantization:     {args.low_bit}")
    print(f"  Num prompts:      {args.num_prompts}")
    print(f"  Input length:     {args.input_len}")
    print(f"  Output length:    {args.output_len}")
    print(f"  Elapsed time:     {elapsed:.2f} s")
    print(f"  Requests/s:       {args.num_prompts / elapsed:.2f}")
    print(f"  Total tokens/s:   {total_tokens / elapsed:.2f}")
    print(f"  Output tokens/s:  {output_tokens / elapsed:.2f}")
    print("=" * 60)

    if args.output_json:
        results = {
            "model": args.model,
            "quantization": args.low_bit,
            "num_prompts": args.num_prompts,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "elapsed_time": elapsed,
            "requests_per_second": args.num_prompts / elapsed,
            "total_tokens_per_second": total_tokens / elapsed,
            "output_tokens_per_second": output_tokens / elapsed,
        }
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()

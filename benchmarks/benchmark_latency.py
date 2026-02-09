#!/usr/bin/env python3
"""
Benchmark latency of processing a single batch with IPEX-LLM vLLM.

Measures per-request latency with warmup iterations, then computes
average and percentile statistics over multiple iterations.

Usage:
    python benchmarks/benchmark_latency.py --model meta-llama/Llama-2-7b-chat-hf
    python benchmarks/benchmark_latency.py --model /path/to/model --batch-size 4 --input-len 64 --output-len 128
    python benchmarks/benchmark_latency.py --help
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm import tqdm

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
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Number of prompts per batch (default: 8).")
    parser.add_argument("--input-len", type=int, default=32,
                        help="Input prompt length in tokens (default: 32).")
    parser.add_argument("--output-len", type=int, default=128,
                        help="Output length in tokens (default: 128).")
    parser.add_argument("--max-model-len", type=int, default=2048,
                        help="Maximum model sequence length (default: 2048).")
    parser.add_argument("--num-iters-warmup", type=int, default=3,
                        help="Warmup iterations (default: 3).")
    parser.add_argument("--num-iters", type=int, default=10,
                        help="Benchmark iterations (default: 10).")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Path to save results as JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    configure_environment(load_in_low_bit=args.low_bit)

    from vllm import SamplingParams
    from src.engine.model_loader import create_llm_engine

    sampling_params = SamplingParams(
        n=1,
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

    # Create dummy prompts from random token IDs
    dummy_token_ids = np.random.randint(
        10000, size=(args.batch_size, args.input_len)
    )
    dummy_prompts = [
        {"prompt_token_ids": batch.tolist()} for batch in dummy_token_ids
    ]

    def run_batch() -> float:
        start = time.perf_counter()
        llm.generate(dummy_prompts, sampling_params=sampling_params, use_tqdm=False)
        return time.perf_counter() - start

    # Warmup
    logger.info("Warming up (%d iterations)...", args.num_iters_warmup)
    for _ in tqdm(range(args.num_iters_warmup), desc="Warmup"):
        run_batch()

    # Benchmark
    logger.info("Benchmarking (%d iterations)...", args.num_iters)
    latencies: List[float] = []
    for _ in tqdm(range(args.num_iters), desc="Benchmark"):
        latencies.append(run_batch())

    latencies_np = np.array(latencies)
    percentages = [10, 25, 50, 75, 90, 99]
    percentiles = np.percentile(latencies_np, percentages)

    print("\n" + "=" * 60)
    print("LATENCY BENCHMARK RESULTS")
    print("=" * 60)
    print(f"  Model:          {args.model}")
    print(f"  Quantization:   {args.low_bit}")
    print(f"  Batch size:     {args.batch_size}")
    print(f"  Input length:   {args.input_len}")
    print(f"  Output length:  {args.output_len}")
    print(f"  Avg latency:    {np.mean(latencies_np):.4f} s")
    for pct, val in zip(percentages, percentiles):
        print(f"  P{pct:02d} latency:    {val:.4f} s")
    print("=" * 60)

    if args.output_json:
        results = {
            "model": args.model,
            "quantization": args.low_bit,
            "batch_size": args.batch_size,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "avg_latency": float(np.mean(latencies_np)),
            "latencies": latencies,
            "percentiles": dict(zip([str(p) for p in percentages],
                                     percentiles.tolist())),
        }
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()

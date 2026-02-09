#!/usr/bin/env python3
"""
Test a running vLLM API server with sample requests.

Sends completion and chat requests to a locally running server
to verify it is operational.

Usage:
    python scripts/test_api.py
    python scripts/test_api.py --base-url http://localhost:8080 --model my-model
    python scripts/test_api.py --help
"""

import argparse
import json
import logging
import sys

import requests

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
        "--base-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the vLLM API server (default: http://localhost:8000).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use in requests. If not set, queries /v1/models first.",
    )
    return parser.parse_args()


def test_completions(base_url: str, model: str) -> None:
    """Test the /v1/completions endpoint."""
    url = f"{base_url}/v1/completions"
    payload = {
        "model": model,
        "prompt": "The capital of France is",
        "max_tokens": 32,
        "temperature": 0.7,
    }

    logger.info("Testing POST %s", url)
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()

    result = resp.json()
    text = result["choices"][0]["text"]
    print(f"\n[Completions] Prompt: {payload['prompt']!r}")
    print(f"[Completions] Response: {text!r}")
    logger.info("Completions endpoint OK")


def test_chat_completions(base_url: str, model: str) -> None:
    """Test the /v1/chat/completions endpoint."""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "What is IPEX-LLM? Explain in one sentence."}
        ],
        "max_tokens": 64,
        "temperature": 0.7,
    }

    logger.info("Testing POST %s", url)
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()

    result = resp.json()
    text = result["choices"][0]["message"]["content"]
    print(f"\n[Chat] Question: {payload['messages'][0]['content']!r}")
    print(f"[Chat] Response: {text!r}")
    logger.info("Chat completions endpoint OK")


def get_model_name(base_url: str) -> str:
    """Query /v1/models to discover the served model name."""
    url = f"{base_url}/v1/models"
    logger.info("Querying %s for available models...", url)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    models = resp.json()["data"]
    if not models:
        logger.error("No models found on the server")
        sys.exit(1)
    name = models[0]["id"]
    logger.info("Found model: %s", name)
    return name


def main() -> None:
    args = parse_args()
    base_url = args.base_url.rstrip("/")

    model = args.model
    if model is None:
        model = get_model_name(base_url)

    print(f"\nTesting server at {base_url} with model {model!r}")
    print("=" * 60)

    test_completions(base_url, model)
    test_chat_completions(base_url, model)

    print("\n" + "=" * 60)
    print("All tests passed!")


if __name__ == "__main__":
    main()

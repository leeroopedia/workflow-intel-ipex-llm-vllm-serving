"""Engine initialization and model loading for IPEX-LLM vLLM serving."""

from src.engine.model_loader import create_llm_engine

__all__ = ["create_llm_engine"]

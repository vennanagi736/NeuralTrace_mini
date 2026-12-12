"""
Application configuration for NeuralTrace backend.
Uses environment variables with sensible defaults for offline-first local inference.
"""

import os
from typing import List, Dict, Any
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "NeuralTrace"
    APP_VERSION: str = "1.0.0"
    HOST: str = "127.0.0.1"
    PORT: int = 8000

    # Local offline model settings
    DEFAULT_MODEL_ID: str = "Qwen/Qwen2.5-1.5B-Instruct"
    SECONDARY_MODEL_ID: str = "Qwen/Qwen2.5-0.5B-Instruct"
    HF_CACHE_DIR: str = os.environ.get("NEURALTRACE_HF_CACHE", "")
    LOCAL_FILES_ONLY: bool = True
    DEFAULT_DTYPE: str = "bfloat16"  # bfloat16 on CPU/modern GPU, float16 on CUDA if preferred
    ATTN_IMPLEMENTATION: str = "eager"  # Required for output_attentions=True

    # Optional Ollama daemon URL (used only if locally running)
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"

    # Inference defaults
    DEFAULT_MAX_NEW_TOKENS: int = 128
    DEFAULT_TEMPERATURE: float = 0.7
    DEFAULT_TOP_K: int = 40
    DEFAULT_TOP_P: float = 0.9
    MAX_STORED_SESSIONS: int = 20
    TOP_CANDIDATES_PER_STEP: int = 10

    # CORS origins for local React dev/preview servers
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    model_config = {
        "env_prefix": "NEURALTRACE_",
        "env_file": ".env",
        "extra": "ignore",
    }


MODEL_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "name": "Qwen2.5-1.5B-Instruct",
        "provider": "transformers",
        "family": "qwen2",
        "size_label": "1.5B",
        "approx_ram_gb": 3.2,
        "description": "Primary lightweight instruction-tuned LLM with full hidden-state, attention, and logit inspection.",
        "capabilities": {
            "hidden_states": True,
            "attentions": True,
            "logits": True,
            "streaming": True,
            "seed": True,
        },
    },
    {
        "id": "Qwen/Qwen2.5-0.5B-Instruct",
        "name": "Qwen2.5-0.5B-Instruct",
        "provider": "transformers",
        "family": "qwen2",
        "size_label": "0.5B",
        "approx_ram_gb": 1.1,
        "description": "Compact Qwen2.5 instruction model for fast local inference and side-by-side model comparison.",
        "capabilities": {
            "hidden_states": True,
            "attentions": True,
            "logits": True,
            "streaming": True,
            "seed": True,
        },
    },
]

settings = Settings()

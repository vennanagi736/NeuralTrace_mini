"""
Local model resolution and PyTorch/Transformers loading utilities.
Supports strictly offline loading from ./models/<org>--<repo> or Hugging Face local cache.
"""

import os
from typing import Optional, Tuple, Dict, Any
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download

from app.config import settings


MODELS_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "models")
)


def resolve_local_model_path(model_id: str) -> Optional[str]:
    """Resolve a model ID to a local directory if downloaded."""
    # 1. Check direct filesystem path
    if os.path.isdir(model_id) and os.path.isfile(os.path.join(model_id, "config.json")):
        return model_id

    # 2. Check project-local ./models/<org>--<repo>
    safe_dir = os.path.join(MODELS_ROOT, model_id.replace("/", "--"))
    if os.path.isdir(safe_dir) and os.path.isfile(os.path.join(safe_dir, "config.json")):
        has_weights = any(
            f.endswith(".safetensors") or f.endswith(".bin")
            for f in os.listdir(safe_dir)
        )
        if has_weights:
            return safe_dir

    # 3. Check Hugging Face cache offline
    try:
        cache_dir = settings.HF_CACHE_DIR or None
        cached = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            local_files_only=True,
        )
        if os.path.isdir(cached) and os.path.isfile(os.path.join(cached, "config.json")):
            return cached
    except Exception:
        pass

    return None


def is_model_cached_locally(model_id: str) -> bool:
    return resolve_local_model_path(model_id) is not None


def resolve_torch_dtype(dtype_name: Optional[str] = None) -> torch.dtype:
    name = (dtype_name or settings.DEFAULT_DTYPE).lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16 if torch.cuda.is_available() else torch.bfloat16
    return torch.float32


def load_transformers_model(
    model_id: str,
    dtype_name: Optional[str] = None,
    local_files_only: bool = True,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """
    Load tokenizer, model, and architecture metadata from local weights.
    Uses attn_implementation='eager' so attention matrices can be extracted during inspection.
    """
    local_path = resolve_local_model_path(model_id)
    source = local_path if local_path else model_id

    if local_files_only and local_path is None:
        raise FileNotFoundError(
            f"Model '{model_id}' is not available locally. "
            f"Run backend/download_models.py {model_id} to download its weights."
        )

    dtype = resolve_torch_dtype(dtype_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = AutoConfig.from_pretrained(source, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_files_only)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=dtype,
        attn_implementation=settings.ATTN_IMPLEMENTATION,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    param_count = sum(p.numel() for p in model.parameters())
    arch = {
        "model_id": model_id,
        "local_path": source,
        "model_type": getattr(config, "model_type", "unknown"),
        "vocab_size": int(getattr(config, "vocab_size", tokenizer.vocab_size)),
        "hidden_size": int(getattr(config, "hidden_size", getattr(config, "n_embd", 0))),
        "num_hidden_layers": int(getattr(config, "num_hidden_layers", getattr(config, "n_layer", 0))),
        "num_attention_heads": int(getattr(config, "num_attention_heads", getattr(config, "n_head", 0))),
        "num_key_value_heads": getattr(config, "num_key_value_heads", None),
        "intermediate_size": getattr(config, "intermediate_size", None),
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "parameter_count": int(param_count),
        "dtype": str(dtype).replace("torch.", ""),
        "device": device,
    }
    return model, tokenizer, arch

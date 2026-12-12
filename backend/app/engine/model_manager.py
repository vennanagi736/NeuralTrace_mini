"""
Model Manager for NeuralTrace.
Handles loading, unloading, local availability checks, memory inspection,
and optional discovery of a running Ollama daemon.
"""

import os
import threading
from typing import Optional, Dict, Any, List
import httpx

from app.config import settings, MODEL_REGISTRY
from app.utils.model_loader import (
    load_transformers_model,
    is_model_cached_locally,
    resolve_local_model_path,
    MODELS_ROOT,
)
from app.utils.memory_monitor import get_memory_snapshot, free_torch_memory


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.model: Any = None
        self.tokenizer: Any = None
        self.current_model_id: Optional[str] = None
        self.current_provider: Optional[str] = None
        self.current_architecture: Optional[Dict[str, Any]] = None
        self.current_capabilities: Dict[str, bool] = {
            "hidden_states": False,
            "attentions": False,
            "logits": False,
            "streaming": True,
            "seed": False,
        }
        self.loading_status: str = "unloaded"  # unloaded | loading | ready | error
        self.last_error: Optional[str] = None

    def _discover_ollama_models(self) -> List[Dict[str, Any]]:
        """Check if a local Ollama daemon is running and list its models."""
        try:
            with httpx.Client(timeout=0.8) as client:
                resp = client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
                if resp.status_code != 200:
                    return []
                data = resp.json()
                items = []
                for m in data.get("models", []):
                    name = m.get("name", "")
                    size_gb = round(m.get("size", 0) / 1e9, 2)
                    items.append({
                        "id": f"ollama:{name}",
                        "name": f"{name} (Ollama)",
                        "provider": "ollama",
                        "family": (m.get("details") or {}).get("family", "ollama"),
                        "size_label": (m.get("details") or {}).get("parameter_size", f"{size_gb}GB"),
                        "approx_ram_gb": size_gb,
                        "description": "Local Ollama runtime model. Standard Ollama API does not expose hidden states, attention tensors, or full logits.",
                        "is_cached_locally": True,
                        "is_loaded": self.current_model_id == f"ollama:{name}",
                        "is_local": True,
                        "capabilities": {
                            "hidden_states": False,
                            "attentions": False,
                            "logits": False,
                            "streaming": True,
                            "seed": True,
                        },
                        "architecture": None,
                    })
                return items
        except Exception:
            return []

    def list_models(self) -> List[Dict[str, Any]]:
        """Return all registered local models plus any discovered cached or Ollama models."""
        seen_ids = set()
        models: List[Dict[str, Any]] = []

        for entry in MODEL_REGISTRY:
            mid = entry["id"]
            seen_ids.add(mid)
            cached = is_model_cached_locally(mid)
            is_loaded = self.current_model_id == mid and self.loading_status == "ready"
            models.append({
                **entry,
                "is_cached_locally": cached,
                "is_loaded": is_loaded,
                "is_local": True,
                "architecture": self.current_architecture if is_loaded else None,
            })

        # Discover any additional models placed in ./models/
        if os.path.isdir(MODELS_ROOT):
            for folder in sorted(os.listdir(MODELS_ROOT)):
                full_dir = os.path.join(MODELS_ROOT, folder)
                if not os.path.isdir(full_dir):
                    continue
                if not os.path.isfile(os.path.join(full_dir, "config.json")):
                    continue
                repo_guess = folder.replace("--", "/", 1)
                if repo_guess in seen_ids or full_dir in seen_ids:
                    continue
                seen_ids.add(repo_guess)
                is_loaded = self.current_model_id == repo_guess and self.loading_status == "ready"
                models.append({
                    "id": repo_guess,
                    "name": repo_guess.split("/")[-1],
                    "provider": "transformers",
                    "family": "local",
                    "size_label": "local",
                    "approx_ram_gb": 2.0,
                    "description": "Locally stored Hugging Face Transformers model.",
                    "is_cached_locally": True,
                    "is_loaded": is_loaded,
                    "is_local": True,
                    "capabilities": {
                        "hidden_states": True,
                        "attentions": True,
                        "logits": True,
                        "streaming": True,
                        "seed": True,
                    },
                    "architecture": self.current_architecture if is_loaded else None,
                })

        models.extend(self._discover_ollama_models())
        return models

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": self.loading_status,
            "current_model_id": self.current_model_id,
            "provider": self.current_provider,
            "is_local": True,
            "capabilities": self.current_capabilities,
            "architecture": self.current_architecture,
            "memory": get_memory_snapshot(),
            "last_error": self.last_error,
            "ollama_connected": len(self._discover_ollama_models()) > 0,
        }

    def unload_model(self) -> Dict[str, Any]:
        with self._lock:
            self.model = None
            self.tokenizer = None
            self.current_model_id = None
            self.current_provider = None
            self.current_architecture = None
            self.current_capabilities = {
                "hidden_states": False,
                "attentions": False,
                "logits": False,
                "streaming": True,
                "seed": False,
            }
            self.loading_status = "unloaded"
            self.last_error = None
            free_torch_memory()
            return self.get_status()

    def load_model(
        self,
        model_id: str,
        dtype: Optional[str] = None,
        local_files_only: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            if (
                self.current_model_id == model_id
                and self.loading_status == "ready"
                and (self.current_provider == "ollama" or self.model is not None)
            ):
                return self.get_status()

            # Unload previous PyTorch model first to protect host RAM
            if self.model is not None:
                self.unload_model()

            self.loading_status = "loading"
            self.last_error = None

            if model_id.startswith("ollama:"):
                ollama_models = {m["id"]: m for m in self._discover_ollama_models()}
                if model_id not in ollama_models:
                    self.loading_status = "error"
                    self.last_error = f"Ollama model '{model_id}' not found on {settings.OLLAMA_BASE_URL}"
                    raise RuntimeError(self.last_error)
                self.current_model_id = model_id
                self.current_provider = "ollama"
                self.current_capabilities = ollama_models[model_id]["capabilities"]
                self.current_architecture = None
                self.loading_status = "ready"
                return self.get_status()

            try:
                model, tokenizer, arch = load_transformers_model(
                    model_id=model_id,
                    dtype_name=dtype,
                    local_files_only=local_files_only,
                )
                self.model = model
                self.tokenizer = tokenizer
                self.current_model_id = model_id
                self.current_provider = "transformers"
                self.current_architecture = arch
                self.current_capabilities = {
                    "hidden_states": True,
                    "attentions": True,
                    "logits": True,
                    "streaming": True,
                    "seed": True,
                }
                self.loading_status = "ready"
                return self.get_status()
            except Exception as exc:
                self.model = None
                self.tokenizer = None
                self.current_model_id = None
                self.current_provider = None
                self.current_architecture = None
                self.loading_status = "error"
                self.last_error = str(exc)
                raise

    def ensure_loaded(self, model_id: Optional[str] = None) -> None:
        target = model_id or self.current_model_id or settings.DEFAULT_MODEL_ID
        if self.current_model_id != target or self.loading_status != "ready":
            self.load_model(target, local_files_only=settings.LOCAL_FILES_ONLY)

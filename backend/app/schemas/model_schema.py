"""Model management and architecture schemas."""

from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field


class ModelCapabilities(BaseModel):
    hidden_states: bool = False
    attentions: bool = False
    logits: bool = False
    streaming: bool = True
    seed: bool = False


class ModelArchitectureInfo(BaseModel):
    model_id: str
    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: Optional[int] = None
    intermediate_size: Optional[int] = None
    max_position_embeddings: Optional[int] = None
    parameter_count: int
    dtype: str
    device: str


class ModelInfo(BaseModel):
    id: str
    name: str
    provider: str
    family: str
    size_label: str
    approx_ram_gb: float
    description: str
    is_cached_locally: bool
    is_loaded: bool
    is_local: bool = True
    capabilities: ModelCapabilities
    architecture: Optional[ModelArchitectureInfo] = None


class LoadModelRequest(BaseModel):
    model_id: str
    dtype: Optional[str] = None
    local_files_only: bool = True


class DownloadModelRequest(BaseModel):
    model_id: str

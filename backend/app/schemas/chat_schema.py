"""Chat and inference request/response schemas."""

from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class InferenceConfig(BaseModel):
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    max_new_tokens: int = Field(default=128, ge=1, le=1024)
    sampling_strategy: Literal["sampling", "greedy", "top_k", "top_p"] = "sampling"
    seed: Optional[int] = Field(default=None)


class AnalysisConfig(BaseModel):
    selected_layer: int = Field(default=0, ge=0)
    inspect_hidden_states: bool = True
    inspect_attentions: bool = True
    inspect_probabilities: bool = True
    comparison_model_id: Optional[str] = None
    trace_mode: Literal["answer_first", "natural"] = "answer_first"
    selection_mode: Literal["most_likely", "sample"] = "most_likely"
    simulate_helper_failure: bool = False


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    history: List[ChatMessage] = Field(default_factory=list)
    model_id: Optional[str] = None
    inference_config: InferenceConfig = Field(default_factory=InferenceConfig)
    analysis_config: AnalysisConfig = Field(default_factory=AnalysisConfig)
    session_id: Optional[str] = None
    request_id: Optional[str] = None


class StopGenerationRequest(BaseModel):
    session_id: Optional[str] = None


class ComparisonRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model_ids: List[str] = Field(..., min_length=2)
    inference_config: InferenceConfig = Field(default_factory=InferenceConfig)


class PerturbationRequest(BaseModel):
    session_id: str
    modified_prompt: str = Field(..., min_length=1)
    inference_config: InferenceConfig = Field(default_factory=InferenceConfig)

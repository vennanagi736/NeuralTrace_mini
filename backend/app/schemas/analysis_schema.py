"""Analysis, prediction, attention, and explanation schemas."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel


class TokenCandidate(BaseModel):
    token_id: int
    token: str
    probability: float
    logit: float


class GenerationStepAnalysis(BaseModel):
    step: int
    selected_token_id: int
    selected_token: str
    selected_probability: float
    selected_logit: float
    entropy: float
    confidence_margin: float
    elapsed_ms: float
    candidates: List[TokenCandidate]


class LayerSummary(BaseModel):
    layer_index: int
    name: str
    shape: List[int]
    mean: float
    std: float
    min: float
    max: float
    l2_norm: float
    histogram_bins: List[float]
    histogram_counts: List[int]
    sample_values: List[float]


class SessionSummary(BaseModel):
    session_id: str
    model_id: str
    provider: str
    prompt: str
    response: str
    input_tokens: List[str]
    input_token_ids: List[int]
    output_tokens: List[str]
    output_token_ids: List[int]
    generation_steps: List[GenerationStepAnalysis]
    layer_summaries: List[LayerSummary]
    metrics: Dict[str, Any]
    capabilities: Dict[str, bool]
    unavailable_notes: List[str]


class InputWordItem(BaseModel):
    text: str
    tokens: List[str]


class HiddenSampleItem(BaseModel):
    index: int
    value: float


class HiddenContract(BaseModel):
    block: int
    blocks_total: int
    dim: int
    sampled: List[HiddenSampleItem]
    l2: float


class CandidateScoreItem(BaseModel):
    name: str
    score_logprob: float
    mean_logprob: Optional[float] = None
    sum_logprob: Optional[float] = None
    token_count: Optional[int] = None
    prob: float
    selected: bool


class ProvenanceContract(BaseModel):
    candidate_scores: str
    hidden_activations: str
    edges_input_hidden: str
    edges_hidden_output: str


class EntityTraceContract(BaseModel):
    input_words: List[InputWordItem]
    input_words_extra_count: int = 0
    hidden: Optional[HiddenContract] = None
    candidates: List[CandidateScoreItem]
    provenance: ProvenanceContract
    answer: str
    selected_entity: Optional[str] = None
    selected_model: Optional[str] = None
    entity_category: Optional[str] = None
    alternatives: List[str] = []
    extraction_method: str = ""
    grounded_in_response: bool = False
    no_discrete_entity: bool = False
    trace_mode: str = "answer_first"
    selection_mode: str = "most_likely"
    selected_before_reply: bool = False
    lower_scoring_chosen: bool = False
    verification_status: Optional[str] = None
    fallback_note: Optional[str] = None
    candidate_note: Optional[str] = None
    timings_ms: Dict[str, float] = {}

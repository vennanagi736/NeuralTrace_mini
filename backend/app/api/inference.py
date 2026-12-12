"""Inference configuration and direct tokenization preview endpoints."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from app.config import settings
from app.engine.tokenizer_engine import prepare_chat_inputs

router = APIRouter(prefix="/api/inference", tags=["inference"])


class TokenizePreviewRequest(BaseModel):
    prompt: str
    model_id: str | None = None


@router.get("/defaults")
def get_inference_defaults():
    return {
        "temperature": settings.DEFAULT_TEMPERATURE,
        "top_k": settings.DEFAULT_TOP_K,
        "top_p": settings.DEFAULT_TOP_P,
        "max_new_tokens": settings.DEFAULT_MAX_NEW_TOKENS,
        "sampling_strategy": "sampling",
        "seed": None,
    }


@router.post("/tokenize")
def tokenize_preview(body: TokenizePreviewRequest, request: Request):
    mm = request.app.state.model_manager
    try:
        mm.ensure_loaded(body.model_id)
        if mm.current_provider != "transformers" or mm.tokenizer is None:
            raise HTTPException(status_code=400, detail="Tokenization inspection requires a loaded Transformers model.")
        _, token_info = prepare_chat_inputs(mm.tokenizer, body.prompt, [], device=mm.current_architecture["device"])
        return token_info
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

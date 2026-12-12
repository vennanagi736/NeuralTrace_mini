"""Multi-model prompt comparison endpoint."""

from fastapi import APIRouter, HTTPException, Request
from app.schemas.chat_schema import ComparisonRequest

router = APIRouter(prefix="/api/comparison", tags=["comparison"])


@router.post("/run")
def run_comparison(body: ComparisonRequest, request: Request):
    ce = request.app.state.comparison_engine
    try:
        return ce.compare_models(
            prompt=body.prompt,
            model_ids=body.model_ids,
            inf_cfg=body.inference_config,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

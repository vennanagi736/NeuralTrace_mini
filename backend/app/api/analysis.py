"""Internal model inspection, layer statistics, attention heatmaps, and perturbation endpoints."""

from fastapi import APIRouter, HTTPException, Request, Query
from pydantic import BaseModel
from typing import Optional
from app.schemas.chat_schema import PerturbationRequest

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


class StartEntityJobRequest(BaseModel):
    request_id: Optional[str] = None
    block: int = 1
    stage_timeout_sec: float = 60.0
    simulate_fail_stage: Optional[int] = None


@router.get("/latest")
def get_latest_session(request: Request):
    ie = request.app.state.inference_engine
    sess = ie.get_latest_session()
    if not sess:
        return {"session": None}
    public = {k: v for k, v in sess.items() if not k.startswith("_") and k != "history"}
    return {"session": public}


@router.get("/session/{session_id}")
def get_session(session_id: str, request: Request):
    ie = request.app.state.inference_engine
    sess = ie.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    public = {k: v for k, v in sess.items() if not k.startswith("_") and k != "history"}
    return {"session": public}


@router.delete("/sessions")
def clear_sessions(request: Request):
    ie = request.app.state.inference_engine
    ie.clear_sessions()
    return {"cleared": True}


@router.get("/session/{session_id}/layer/{layer_index}")
def get_layer_detail(session_id: str, layer_index: int, request: Request):
    ie = request.app.state.inference_engine
    try:
        return ie.get_layer_detail(session_id, layer_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/session/{session_id}/attention")
def get_attention_heatmap(
    session_id: str,
    request: Request,
    layer: int = Query(default=0, ge=0),
    head: int = Query(default=0, ge=-1),
):
    ie = request.app.state.inference_engine
    try:
        return ie.get_attention_heatmap(session_id, layer_index=layer, head_index=head)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (IndexError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/perturbation")
def run_perturbation(body: PerturbationRequest, request: Request):
    ie = request.app.state.inference_engine
    try:
        return ie.run_perturbation(body.session_id, body.modified_prompt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/session/{session_id}/entities")
def get_session_entities(
    session_id: str,
    request: Request,
    block: int = Query(default=1, ge=0),
):
    ie = request.app.state.inference_engine
    try:
        return ie.get_entity_analysis(session_id, block=block)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/session/{session_id}/entity-job")
def start_entity_job(session_id: str, body: StartEntityJobRequest, request: Request):
    ie = request.app.state.inference_engine
    try:
        return ie.start_entity_job(
            session_id=session_id,
            request_id=body.request_id,
            block=body.block,
            stage_timeout_sec=body.stage_timeout_sec,
            simulate_fail_stage=body.simulate_fail_stage,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/entity-job/{job_id}")
def get_entity_job(
    job_id: str,
    request: Request,
    block: Optional[int] = Query(default=None, ge=0),
):
    ie = request.app.state.inference_engine
    try:
        return ie.get_entity_job(job_id, block=block)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/entity-job/{job_id}/cancel")
def cancel_entity_job(job_id: str, request: Request):
    ie = request.app.state.inference_engine
    return {"cancelled": ie.cancel_entity_job(job_id), "job_id": job_id}


@router.get("/session/{session_id}/why-answer")
def get_why_this_answer(session_id: str, request: Request):
    ie = request.app.state.inference_engine
    try:
        return ie.get_why_this_answer(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

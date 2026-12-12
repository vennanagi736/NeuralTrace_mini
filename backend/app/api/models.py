"""Model listing, loading, unloading, and status endpoints."""

from fastapi import APIRouter, HTTPException, Request
from app.schemas.model_schema import LoadModelRequest

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def list_models(request: Request):
    mm = request.app.state.model_manager
    return {"models": mm.list_models()}


@router.get("/status")
def model_status(request: Request):
    mm = request.app.state.model_manager
    return mm.get_status()


@router.post("/load")
def load_model(body: LoadModelRequest, request: Request):
    mm = request.app.state.model_manager
    try:
        status = mm.load_model(
            model_id=body.model_id,
            dtype=body.dtype,
            local_files_only=body.local_files_only,
        )
        return status
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/unload")
def unload_model(request: Request):
    mm = request.app.state.model_manager
    return mm.unload_model()

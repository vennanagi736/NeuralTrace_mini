"""Streaming chat and stop-generation endpoints."""

import json
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.schemas.chat_schema import ChatRequest, StopGenerationRequest

router = APIRouter(prefix="/api/chat", tags=["chat"])


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/stream")
def stream_chat(body: ChatRequest, request: Request):
    ie = request.app.state.inference_engine

    def event_generator():
        for evt in ie.stream_chat(body):
            yield _format_sse(evt["event"], evt["data"])

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/stop")
def stop_generation(body: StopGenerationRequest, request: Request):
    ie = request.app.state.inference_engine
    stopped = ie.request_stop(body.session_id)
    return {"stopped": stopped, "session_id": body.session_id}

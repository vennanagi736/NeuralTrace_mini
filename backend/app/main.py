"""
NeuralTrace FastAPI Application Entrypoint.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.engine.model_manager import ModelManager
from app.engine.inference_engine import InferenceEngine
from app.engine.comparison_engine import ComparisonEngine
from app.api import models, chat, inference, analysis, comparison


@asynccontextmanager
async def lifespan(app: FastAPI):
    mm = ModelManager()
    app.state.model_manager = mm
    app.state.inference_engine = InferenceEngine(mm)
    app.state.comparison_engine = ComparisonEngine(mm)

    # Auto-load primary local model on startup if cached locally
    try:
        if any(m["id"] == settings.DEFAULT_MODEL_ID and m["is_cached_locally"] for m in mm.list_models()):
            mm.load_model(settings.DEFAULT_MODEL_ID, local_files_only=settings.LOCAL_FILES_ONLY)
    except Exception:
        # Leave server healthy so user can inspect status or select another model
        pass

    yield
    mm.unload_model()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Interactive Neural Network Visualization, Prediction Analysis & Explainable AI Platform",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(models.router)
app.include_router(chat.router)
app.include_router(inference.router)
app.include_router(analysis.router)
app.include_router(comparison.router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }

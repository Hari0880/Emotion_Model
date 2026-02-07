"""
REST API for the Emotion Model - deployment-ready with API key authentication.
"""

import os
from contextlib import asynccontextmanager
from typing import Annotated, List, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pathlib import Path

from config import ALLOW_NO_AUTH, API_KEY
from emotion_model import EmotionModel

# Global model instance (loaded once at startup)
model: Optional[EmotionModel] = None


class PredictRequest(BaseModel):
    text: str
    top_k: Optional[int] = 1


class BatchPredictRequest(BaseModel):
    texts: List[str]
    top_k: Optional[int] = 1


def verify_api_key(x_api_key: Optional[str] = None) -> None:
    """Validate API key. Raises HTTPException if invalid."""
    if ALLOW_NO_AUTH and not API_KEY:
        return  # Dev mode: no key configured, allow all
    expected = API_KEY
    if not expected:
        raise HTTPException(
            status_code=500,
            detail="Server misconfiguration: API_KEY not set",
        )
    provided = (x_api_key or "").strip()
    if not provided or provided != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide X-API-Key header.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    global model
    model = EmotionModel()
    yield
    model = None


app = FastAPI(
    title="Emotion Model API",
    description="Predict emotions from text. Requires API key authentication.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Test UI - always register these first so / is never "not found"
STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/")
async def ui():
    """Test UI for emotion detection."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


@app.post("/ui/predict")
async def ui_predict(body: PredictRequest):
    """Predict emotion for the test UI - no API key required."""
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = model.predict(body.text.strip(), top_k=body.top_k or 1)
    return {"text": body.text, "emotions": result, "top": result[0] if result else None}


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/health")
async def health():
    """Health check - no auth required."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict(
    body: PredictRequest,
    x_api_key: Annotated[Optional[str], Header()] = None,
):
    """Predict emotion(s) for a single text. Requires X-API-Key header."""
    verify_api_key(x_api_key)
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = model.predict(body.text.strip(), top_k=body.top_k or 1)
    return {"text": body.text, "emotions": result, "top": result[0] if result else None}


@app.post("/predict/batch")
async def predict_batch(
    body: BatchPredictRequest,
    x_api_key: Annotated[Optional[str], Header()] = None,
):
    """Predict emotions for multiple texts. Requires X-API-Key header."""
    verify_api_key(x_api_key)
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not body.texts:
        return {"results": []}
    results = model.predict_batch(body.texts, top_k=body.top_k or 1)
    return {"results": [{"text": t, "emotions": r} for t, r in zip(body.texts, results)]}


@app.get("/predict")
async def predict_get(
    text: Annotated[str, Query(description="Text to analyze")],
    top_k: Annotated[int, Query(ge=1, le=7)] = 1,
    x_api_key: Annotated[Optional[str], Header()] = None,
):
    """Predict emotion via GET (convenient for testing). Requires X-API-Key header."""
    verify_api_key(x_api_key)
    if not model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = model.predict(text.strip(), top_k=top_k)
    return {"text": text, "emotions": result, "top": result[0] if result else None}

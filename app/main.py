"""FastAPI server for the Fake News Detector web app and Render deployment."""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.inference import FakeNewsOnnxPredictor

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESULTS_PATH = Path("artifacts/results/model_comparison.json")
DATASET_STATS_PATH = Path("data/processed/dataset_stats.json")

PRESET_ARTICLES = [
    {
        "id": "real_trade",
        "label": "[Real] Trade agreement to reduce tariffs",
        "title": "Trade agreement signed to lower agricultural tariffs",
        "text": (
            "The government signed a trade agreement with its neighbour to reduce "
            "tariffs on agricultural goods, the ministry said. Officials noted that "
            "the pact takes effect next quarter after parliamentary review and "
            "includes customs verification measures."
        ),
    },
    {
        "id": "real_budget",
        "label": "[Real] Federal budget committee review",
        "title": "Lawmakers debate spending limits ahead of budget deadline",
        "text": (
            "Members of the parliamentary finance committee met on Monday to review "
            "proposed adjustments to infrastructure and public health allocations "
            "before next month's fiscal deadline, according to a committee release."
        ),
    },
    {
        "id": "fake_miracle",
        "label": "[Fake] Secret cure suppressed by officials",
        "title": "SHOCKING: Officials caught hiding miracle cure that works overnight",
        "text": (
            "BREAKING!! Insider whistleblowers reveal that global elites secretly "
            "banned a 3-ingredient kitchen remedy that wipes out every chronic "
            "illness in 24 hours so big corporations can keep making billions. "
            "Share this before they delete it!!!"
        ),
    },
    {
        "id": "fake_conspiracy",
        "label": "[Fake] Unverified viral claim about currency ban",
        "title": "URGENT ALERT: Cash to be confiscated nationwide starting tomorrow",
        "text": (
            "Sources nobody is allowed to name claim every bank account will be "
            "frozen at midnight under a secret emergency decree. Mainstream outlets "
            "refuse to report this bombshell truth—warn everyone right now!"
        ),
    },
]

app = FastAPI(
    title="Transformer Fake News Detector",
    description="Binary Real vs Fake news classifier powered by quantized DistilBERT ONNX.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

predictor = FakeNewsOnnxPredictor()


class PredictRequest(BaseModel):
    title: str = Field(default="", max_length=500)
    text: str = Field(default="", max_length=20000)


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok" if predictor.ready else "model_missing",
        "ready": predictor.ready,
        "mode": "onnx-int8" if predictor.ready else "unavailable",
        "model": predictor.meta.get("source_checkpoint") if predictor.ready else None,
        "int8_size_mb": predictor.meta.get("int8_size_mb") if predictor.ready else None,
        "error": predictor.error,
    }


@app.get("/api/presets")
def get_presets() -> dict:
    return {"presets": PRESET_ARTICLES}


@app.get("/api/comparison")
def get_comparison() -> dict:
    comparison = {"models": []}
    if RESULTS_PATH.exists():
        comparison = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    dataset_stats = None
    if DATASET_STATS_PATH.exists():
        dataset_stats = json.loads(DATASET_STATS_PATH.read_text(encoding="utf-8"))
    return {**comparison, "dataset_stats": dataset_stats}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    if not req.title.strip() and not req.text.strip():
        raise HTTPException(
            status_code=400, detail="Please enter an article headline or body text."
        )
    if not predictor.ready:
        raise HTTPException(
            status_code=503,
            detail=predictor.error or "Model artifacts are not loaded yet.",
        )
    return predictor.predict(req.title, req.text)

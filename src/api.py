"""
api.py
------
FastAPI სერვისი EPL მატჩის შედეგის პროგნოზისთვის.

Endpoints:
  GET  /            — სერვისის info
  GET  /health      — health check
  GET  /teams       — ხელმისაწვდომი გუნდების სია
  POST /predict     — მატჩის შედეგის პროგნოზი (H / D / A) + ალბათობები

გაშვება:
  uvicorn src.api:app --reload
  Swagger UI:  http://localhost:8000/docs
"""

from __future__ import annotations
import json
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .features import match_features, LABEL_NAMES

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

app = FastAPI(
    title="EPL Match Result Predictor",
    description=(
        "ინგლისის პრემიერ-ლიგის მატჩის შედეგის პროგნოზი "
        "(Home Win / Draw / Away Win). Logistic Regression მოდელი, "
        "გავარჯიშებული 2021-24 სეზონების მონაცემებზე."
    ),
    version="1.0.0",
)

# --- მოდელისა და artifacts-ის ჩატვირთვა (ერთხელ, startup-ზე) ---
_model = None
_team_stats = None
_metadata = None


def _load_artifacts():
    global _model, _team_stats, _metadata
    model_path = MODELS_DIR / "model.joblib"
    if not model_path.exists():
        raise RuntimeError(
            "მოდელი ვერ მოიძებნა. ჯერ გაუშვით ვარჯიში: python -m src.train"
        )
    _model = joblib.load(model_path)
    _team_stats = json.loads((MODELS_DIR / "team_stats.json").read_text())
    _metadata = json.loads((MODELS_DIR / "metadata.json").read_text())


@app.on_event("startup")
def startup():
    _load_artifacts()


# ---------- Pydantic მოდელები (request / response სქემა) ----------
class MatchRequest(BaseModel):
    home_team: str = Field(..., examples=["Man City"], description="მასპინძელი გუნდი")
    away_team: str = Field(..., examples=["Liverpool"], description="სტუმარი გუნდი")

    model_config = {
        "json_schema_extra": {
            "examples": [{"home_team": "Man City", "away_team": "Liverpool"}]
        }
    }


class PredictionResponse(BaseModel):
    home_team: str
    away_team: str
    prediction: str                  # H / D / A
    prediction_label: str            # Home Win / Draw / Away Win
    probabilities: dict[str, float]  # {"H": 0.58, "D": 0.25, "A": 0.17}


# ---------------------- Endpoints ----------------------
@app.get("/")
def root():
    return {
        "service": "EPL Match Result Predictor",
        "model": "Logistic Regression",
        "docs": "/docs",
        "predict": "POST /predict",
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}


@app.get("/teams")
def teams():
    """ხელმისაწვდომი გუნდების სია (train მონაცემებიდან)."""
    names = sorted(t for t in _team_stats.keys() if not t.startswith("__"))
    return {"count": len(names), "teams": names}


@app.post("/predict", response_model=PredictionResponse)
def predict(match: MatchRequest):
    """
    მატჩის შედეგის პროგნოზი.

    მიიღებს JSON-ს: {"home_team": "Man City", "away_team": "Liverpool"}
    დააბრუნებს პროგნოზს (H/D/A) და თითო კლასის ალბათობას.

    უცნობი (ახლადამოსული) გუნდისთვის გამოიყენება ლიგის საშუალო პროფილი.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="მოდელი ჩატვირთული არ არის")

    # feature ვექტორი ორი გუნდის სახელიდან
    x = match_features(match.home_team, match.away_team, _team_stats)

    pred = _model.predict([x])[0]
    proba = _model.predict_proba([x])[0]
    classes = list(_model.classes_)
    probabilities = {c: round(float(p), 4) for c, p in zip(classes, proba)}

    return PredictionResponse(
        home_team=match.home_team,
        away_team=match.away_team,
        prediction=pred,
        prediction_label=LABEL_NAMES.get(pred, pred),
        probabilities=probabilities,
    )

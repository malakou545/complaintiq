"""API de prédictions ComplaintIQ (FastAPI).

Endpoints :
- POST /predict      → catégorisation + urgence pour une liste de textes
- GET  /health       → healthcheck
- GET  /model        → version du modèle chargé (depuis MLflow Registry)
- GET  /metrics      → métriques Prometheus

Sécurité : header ``X-API-Key`` obligatoire (env ``PREDICTION_API_KEY``).
Persistance : SQLite (prédictions + version du modèle utilisée).
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator

SEED = 42
DB_PATH = Path(os.getenv("PREDICTIONS_DB", "data/processed/predictions.db"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "complaintiq-classifier")
API_KEY = os.getenv("PREDICTION_API_KEY", "")

# ---------------------------------------------------------------- store SQLite

def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            pred_category TEXT,
            category_confidence REAL,
            urgency TEXT,
            model_version TEXT NOT NULL,
            prediction_ts TEXT NOT NULL
        )"""
    )
    return conn


def record_prediction(row: dict) -> None:
    with _db() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO predictions
               (id, text, pred_category, category_confidence, urgency,
                model_version, prediction_ts)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (row["id"], row["text"], row.get("pred_category"),
             row.get("category_confidence"), row.get("urgency"),
             row["model_version"], row["prediction_ts"]),
        )


def recent_predictions(limit: int = 100) -> list[dict]:
    with _db() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY prediction_ts DESC LIMIT ?",
            (limit,)).fetchall()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------- models

class _ModelHolder:
    """Conteneur du modèle actif + version (chargé au démarrage)."""

    def __init__(self):
        self.pipeline = None          # sklearn Pipeline TF-IDF + logreg
        self.classes_ = None
        self.version = "local"
        self.source = "none"


holder = _ModelHolder()


def _load_from_mlflow() -> bool:
    """Charge la version 'Production' du registry MLflow si dispo."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return False
    try:
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, "production") \
            if hasattr(client, "get_model_version_by_alias") else None
        if mv is None:
            versions = [v for v in client.search_model_versions(
                f"name='{MODEL_NAME}'") if v.current_stage == "Production"]
            if not versions:
                return False
            mv = max(versions, key=lambda v: int(v.version))
        local = mlflow.artifacts.download_artifacts(
            f"models:/{MODEL_NAME}/{mv.version}/model.joblib")
        holder.pipeline = joblib.load(local)
        holder.version = f"mlflow-v{mv.version}"
        holder.source = "mlflow-registry"
        return True
    except Exception:
        return False


def _load_local() -> bool:
    """Repli : charge le dernier modèle.joblib présent dans models/."""
    candidates = sorted(MODEL_DIR.rglob("model.joblib"))
    if not candidates:
        return False
    holder.pipeline = joblib.load(candidates[-1])
    holder.version = f"local-{candidates[-1].parent.name}"
    holder.source = "local"
    return True


def load_model() -> None:
    if not (_load_from_mlflow() or _load_local()):
        print("[warn] Aucun modèle trouvé — /predict renverra 503")


# ---------------------------------------------------------------------- app

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="ComplaintIQ Predictions", version="0.2.0",
              lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


# --------------------------------------------------------------------- auth

def require_api_key(x_api_key: str = Header(default="")) -> None:
    if not API_KEY:
        raise HTTPException(503, "PREDICTION_API_KEY non configurée côté serveur")
    if x_api_key != API_KEY:
        raise HTTPException(401, "Clé API invalide ou absente")


# ------------------------------------------------------------------- schemas

class ComplaintIn(BaseModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class PredictRequest(BaseModel):
    complaints: list[ComplaintIn] = Field(min_length=1, max_length=500)


class PredictionOut(BaseModel):
    id: str
    pred_category: str | None
    category_confidence: float | None
    urgency: str | None
    model_version: str


# ------------------------------------------------------------------- routes

_UI_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def ui() -> HTMLResponse:
    """Interface web du dashboard (une page, sans build)."""
    return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": holder.pipeline is not None,
            "model_version": holder.version}


@app.get("/model")
def model_info() -> dict:
    return {"version": holder.version, "source": holder.source,
            "model_name": MODEL_NAME}


@app.get("/predictions", dependencies=[Depends(require_api_key)])
def get_predictions(limit: int = 100) -> dict:
    return {"count": len(recent_predictions(limit)),
            "predictions": recent_predictions(limit)}


@app.post("/predict", response_model=list[PredictionOut],
          dependencies=[Depends(require_api_key)])
def predict(req: PredictRequest) -> list[PredictionOut]:
    if holder.pipeline is None:
        raise HTTPException(503, "Modèle non chargé")

    texts = [c.text for c in req.complaints]
    proba = holder.pipeline.predict_proba(texts)
    idx = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    classes = list(holder.pipeline.classes_)

    # Urgence : règles seules (léger, pas de second modèle requis)
    from src.urgency import rule_based_score, score_to_level

    out: list[PredictionOut] = []
    now = datetime.now(timezone.utc).isoformat()
    for c, i, cf in zip(req.complaints, idx, conf):
        rscore, _ = rule_based_score(c.text)
        urgency = score_to_level(rscore)
        pred = PredictionOut(
            id=c.id, pred_category=classes[int(i)],
            category_confidence=round(float(cf), 4),
            urgency=urgency, model_version=holder.version)
        out.append(pred)
        record_prediction({
            "id": c.id, "text": c.text, "pred_category": pred.pred_category,
            "category_confidence": pred.category_confidence,
            "urgency": urgency, "model_version": holder.version,
            "prediction_ts": now})
    return out


@app.exception_handler(Exception)
async def unhandled(request, exc):
    return JSONResponse(status_code=500, content={"error": str(exc)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

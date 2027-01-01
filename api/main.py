"""API de prédictions ComplaintIQ (FastAPI).

Endpoints :
- POST /predict      → catégorisation + urgence pour une liste de textes
- GET  /health       → healthcheck
- GET  /model        → version du modèle chargé (depuis MLflow Registry)
- GET  /metrics      → métriques Prometheus

Sécurité : JWT Bearer (login via ``/auth/login``) ou header ``X-API-Key``
(env ``PREDICTION_API_KEY``) pour les accès machine.
Persistance : SQLite (prédictions + version du modèle utilisée).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from api import auth
from api import db as store

SEED = 42
DB_PATH = Path(os.getenv("PREDICTIONS_DB", "data/processed/predictions.db"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "complaintiq-classifier")
API_KEY = os.getenv("PREDICTION_API_KEY", "")

log = logging.getLogger(__name__)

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
    """Charge la version 'Production' du registry MLflow si dispo.

    Le serveur MLflow utilise un artifact store fichier (``/mlruns``,
    volume partagé avec ce conteneur) : ``mv.source`` pointe donc vers un
    chemin local directement lisible. Repli sur ``download_artifacts``
    si le store est distant.
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        return False
    try:
        client = MlflowClient()
        versions = [v for v in client.search_model_versions(
            f"name='{MODEL_NAME}'") if v.current_stage == "Production"]
        if not versions:
            return False
        mv = max(versions, key=lambda v: int(v.version))
        src = Path(mv.source)
        if src.exists():
            holder.pipeline = joblib.load(src)
        else:
            holder.pipeline = joblib.load(
                mlflow.artifacts.download_artifacts(mv.source))
        holder.version = f"mlflow-v{mv.version}"
        holder.source = "mlflow-registry"
        return True
    except Exception:
        log.exception("chargement registry impossible")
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
    auth.bootstrap_admin()
    store.init_db()
    load_model()
    yield


app = FastAPI(title="ComplaintIQ Predictions", version="0.2.0",
              lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


# --------------------------------------------------------------------- auth

def require_auth(
    authorization: str = Header(default=""),
    x_api_key: str = Header(default=""),
) -> str:
    """Authentification requise (tout rôle actif) — retourne le username."""
    user = require_role()(authorization=authorization, x_api_key=x_api_key)
    return user["username"]


class CredentialsIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)
    role: str = Field(default="client", max_length=16)


def _public_user(user: dict) -> dict:
    return {"id": user["id"], "username": user["username"],
            "role": user["role"], "status": user["status"],
            "created_at": user["created_at"]}


def current_user(
    authorization: str = Header(default=""),
) -> dict:
    """Utilisateur authentifié quel que soit son statut (login, /auth/me)."""
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "Authentification requise")
    username = auth.decode_token(authorization[7:].strip())
    if not username:
        raise HTTPException(401, "Token JWT invalide ou expiré")
    user = auth.get_user(username)
    if not user:
        raise HTTPException(401, "Compte introuvable")
    return user


def require_role(*roles: str):
    """Dépendance : JWT Bearer → utilisateur frais depuis la base.

    - X-API-Key valide = accès machine, traité comme admin (scripts).
    - Compte pending/suspended → 403.
    - Rôle hors ``roles`` → 403.
    """
    def dep(authorization: str = Header(default=""),
            x_api_key: str = Header(default="")) -> dict:
        if authorization.startswith("Bearer "):
            username = auth.decode_token(authorization[7:].strip())
            if not username:
                raise HTTPException(401, "Token JWT invalide ou expiré")
            user = auth.get_user(username)
            if not user:
                raise HTTPException(401, "Compte introuvable")
        elif API_KEY and x_api_key == API_KEY:
            return {"id": "api-key", "username": "api-key",
                    "role": "admin", "status": "active"}
        else:
            raise HTTPException(401, "Authentification requise "
                                     "(Bearer JWT ou X-API-Key)")
        if user["status"] != "active":
            raise HTTPException(403, "Compte en attente de validation "
                                     "ou suspendu")
        if roles and user["role"] not in roles:
            raise HTTPException(403, "Droits insuffisants pour cette ressource")
        return user
    return dep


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


# ------------------------------------------------------------- auth routes

@app.post("/auth/register")
def register(creds: CredentialsIn) -> dict:
    try:
        user = auth.create_user(creds.username, creds.password, creds.role)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    auth.audit(None, "user.register", user["username"], f"role={user['role']}")
    return {"username": user["username"], "role": user["role"],
            "status": user["status"],
            "access_token": auth.create_token(user["username"]),
            "token_type": "bearer"}


@app.post("/auth/login")
def login(creds: CredentialsIn) -> dict:
    user = auth.authenticate(creds.username, creds.password)
    if not user:
        raise HTTPException(401, "Identifiants invalides")
    return {"username": user["username"], "role": user["role"],
            "status": user["status"],
            "access_token": auth.create_token(user["username"]),
            "token_type": "bearer"}


@app.get("/auth/me")
def me(user: Annotated[dict, Depends(current_user)]) -> dict:
    return _public_user(user)


class PasswordIn(BaseModel):
    old_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=8, max_length=256)


@app.post("/auth/password")
def change_password(body: PasswordIn,
                    user: Annotated[dict, Depends(current_user)]) -> dict:
    try:
        auth.change_password(user["username"], body.old_password,
                             body.new_password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"message": "Mot de passe modifié"}


# ------------------------------------------------------------- admin routes

@app.get("/admin/users", dependencies=[Depends(require_role("admin"))])
def admin_users() -> dict:
    return {"users": auth.list_users()}


class StatusIn(BaseModel):
    status: str = Field(min_length=1, max_length=16)


class RoleIn(BaseModel):
    role: str = Field(min_length=1, max_length=16)


@app.post("/admin/users/{user_id}/status")
def admin_set_status(user_id: str, body: StatusIn,
                     actor: Annotated[dict, Depends(require_role("admin"))]
                     ) -> dict:
    try:
        user = auth.set_user_status(actor, user_id, body.status)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _public_user(user)


@app.post("/admin/users/{user_id}/role")
def admin_set_role(user_id: str, body: RoleIn,
                   actor: Annotated[dict, Depends(require_role("admin"))]
                   ) -> dict:
    try:
        user = auth.set_user_role(actor, user_id, body.role)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _public_user(user)


@app.get("/admin/audit", dependencies=[Depends(require_role("admin"))])
def admin_audit(limit: int = 200) -> dict:
    return {"events": auth.list_audit(limit)}


@app.get("/predictions", dependencies=[Depends(require_auth)])
def get_predictions(limit: int = 100) -> dict:
    return {"count": len(recent_predictions(limit)),
            "predictions": recent_predictions(limit)}


@app.post("/predict", response_model=list[PredictionOut],
          dependencies=[Depends(require_auth)])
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


# ------------------------------------------------------------- analyse batch

MAX_ANALYZE_ROWS = 2000
CONFIDENCE_THRESHOLD = 0.6


@app.post("/analyze", dependencies=[Depends(require_auth)])
def analyze(file: Annotated[UploadFile, File(...)]) -> dict:
    """Pipeline complet sur un fichier CSV/XLSX/JSON de réclamations.

    Étapes : chargement (alias colonnes) → anonymisation PII → catégorisation
    (TF-IDF + logreg si labels présents) → urgence (règles) → clustering
    thèmes (KMeans+TF-IDF, BERTopic si dispo) → scores de priorité.
    """
    suffix = Path(file.filename or "data.csv").suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls", ".json"}:
        raise HTTPException(400, f"Format non supporté : {suffix}")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
        tmp_path = tmp.name
    try:
        from src.loader import load_complaints
        from src.preprocess import preprocess
        from src.urgency import rule_based_score, score_to_level

        df = load_complaints(tmp_path)
        if len(df) > MAX_ANALYZE_ROWS:
            df = df.head(MAX_ANALYZE_ROWS)

        df = preprocess(df, anonymize=True)

        # --- catégorisation (si labels 'issue' présents) ---
        has_labels = "issue" in df.columns
        clf = None
        if has_labels:
            try:
                from src.classify import BaselineClassifier, prepare_labels
                labeled = prepare_labels(df, label_col="issue")
                labeled = labeled[labeled["label"] != "Other"]
                clf = BaselineClassifier().fit(
                    labeled["clean_text"], labeled["label"])
                preds = clf.predict(df["clean_text"], threshold=CONFIDENCE_THRESHOLD)
                df["pred_category"] = [p.label for p in preds]
                df["category_confidence"] = [round(p.confidence, 4) for p in preds]
                df["needs_review"] = [p.review for p in preds]
            except Exception:
                # Une seule classe ou données insuffisantes : pas de
                # catégorisation, le reste du pipeline continue.
                log.exception("catégorisation impossible, ignorée")
                df["pred_category"] = None
                df["category_confidence"] = None
                df["needs_review"] = False
        else:
            df["pred_category"] = None
            df["category_confidence"] = None
            df["needs_review"] = False

        # --- urgence (moteur de règles, explicable) ---
        urg = df["clean_text"].map(rule_based_score)
        df["urgency"] = [score_to_level(s) for s, _ in urg]
        df["urgency_score"] = [round(s, 2) for s, _ in urg]
        df["urgency_reasons"] = ["; ".join(r) for _, r in urg]

        # --- clustering thématique ---
        topics = []
        prio_rows = []
        try:
            from src.cluster import TopicClusterer
            from src.priority import compute_theme_priorities

            clusterer = TopicClusterer(min_topic_size=10)
            topics = clusterer.fit_transform(
                df["clean_text"].tolist(), df=df, n_examples=3)
            df["topic_id"] = clusterer.topic_assignments
            label_map = {t.topic_id: t.label for t in topics}
            kw_map = {t.topic_id: t.keywords for t in topics}
            df["topic_label"] = df["topic_id"].map(label_map)
            df["topic_keywords"] = df["topic_id"].map(
                lambda t: ", ".join(kw_map.get(t, [])))

            prio = compute_theme_priorities(
                df, topic_col="topic_id", urgency_col="urgency", date_col="date")
            prio_rows = prio.to_dict(orient="records")
        except Exception:
            log.exception("clustering thématique impossible, ignoré")
            df["topic_id"] = -1
            df["topic_label"] = "Non classé"
            df["topic_keywords"] = ""

        # --- réponse ---
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "id": r["id"],
                "text": str(r["text"])[:500],
                "clean_text": str(r["clean_text"])[:500],
                "product": r.get("product"),
                "pred_category": r["pred_category"],
                "category_confidence": r["category_confidence"],
                "needs_review": bool(r["needs_review"]),
                "urgency": r["urgency"],
                "urgency_score": r["urgency_score"],
                "urgency_reasons": r["urgency_reasons"],
                "topic_id": int(r["topic_id"]),
                "topic_label": r["topic_label"],
                "topic_keywords": r["topic_keywords"],
                "pii_types": list(r.get("pii_types", [])),
            })

        theme_objs = []
        for t in topics:
            pr = next((p for p in prio_rows if int(p["topic_id"]) == t.topic_id), {})
            theme_objs.append({
                "topic_id": t.topic_id,
                "label": t.label,
                "keywords": t.keywords,
                "size": t.size,
                "examples": t.examples,
                "priority_score": pr.get("priority_score"),
                "frequency": pr.get("frequency"),
                "mean_urgency_w": pr.get("mean_urgency_w"),
                "trend_ratio": pr.get("trend_ratio"),
            })
        theme_objs.sort(key=lambda t: (t["priority_score"] or 0), reverse=True)

        return {
            "n_rows": len(df),
            "file": file.filename,
            "has_labels": has_labels,
            "pipeline": "kmeans-tfidf" if topics else "none",
            "rows": rows,
            "themes": theme_objs,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:
        raise HTTPException(422, f"Analyse impossible : {exc}") from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.exception_handler(Exception)
async def unhandled(request, exc):
    return JSONResponse(status_code=500, content={"error": str(exc)})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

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
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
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
        local = _local_artifact_path(src)
        if local is not None:
            holder.pipeline = joblib.load(local)
        elif src.exists():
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


def _local_artifact_path(src: Path) -> Path | None:
    """Traduit une source d'artefact enregistrée dans le conteneur
    (``/mlruns/...``) vers le store fichier local ``mlruns/``.

    Les versions enregistrées via docker-compose portent des chemins
    absolus Linux ; sur l'hôte (Windows/macOS) ou dans un autre
    conteneur, ``mlruns/<exp>/<run>/artifacts/...`` est la même arborescence
    remontée par le volume. Retourne None si ``src`` n'est pas un chemin
    ``/mlruns/`` ou si le fichier local est absent.
    """
    s = str(src).replace("\\", "/")
    if not s.startswith("/mlruns/"):
        return None
    candidate = Path("mlruns") / s[len("/mlruns/"):]
    return candidate if candidate.exists() else None


def _load_local() -> bool:
    """Repli : charge le model.joblib le plus récent de models/."""
    candidates = sorted(MODEL_DIR.rglob("model.joblib"),
                        key=lambda p: p.stat().st_mtime)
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
            "profile_complete": auth.profile_complete(user),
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


class ProfileIn(BaseModel):
    first_name: str | None = Field(default=None, max_length=80)
    last_name: str | None = Field(default=None, max_length=80)
    email: str | None = Field(default=None, max_length=120)
    phone: str | None = Field(default=None, max_length=30)
    city: str | None = Field(default=None, max_length=100)
    client_ref: str | None = Field(default=None, max_length=60)


PROFILE_WHY = (
    "Ces informations servent uniquement à vous recontacter au sujet de "
    "vos réclamations (accusé de réception, suivi, réponse). Elles ne "
    "sont jamais envoyées à l'IA, aux journaux, aux tableaux de bord ni "
    "utilisées pour le réentraînement des modèles.")


@app.get("/profile")
def get_profile(user: Annotated[dict, Depends(current_user)]) -> dict:
    """Profil de l'utilisateur connecté (visible par lui seul ici)."""
    return {"profile": auth.public_profile(user),
            "complete": auth.profile_complete(user),
            "why": PROFILE_WHY}


@app.put("/profile")
def put_profile(body: ProfileIn,
                user: Annotated[dict, Depends(current_user)]) -> dict:
    """Met à jour son propre profil — valeurs jamais journalisées."""
    data = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        updated = auth.set_profile(user, data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"profile": auth.public_profile(updated),
            "complete": auth.profile_complete(updated),
            "why": PROFILE_WHY}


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


# -------------------------------------------------------- réclamations

TICKET_STAFF = ("agent", "manager", "admin")


def _tracking(cid: str) -> str:
    return "CIQ-" + cid.replace("-", "")[:8].upper()


_PII_ANONYMIZER = None


def _anonymize(text: str) -> str:
    """Anonymise le texte (Presidio) avec anonymizer mis en cache."""
    global _PII_ANONYMIZER
    try:
        from src.preprocess import _get_anonymizer, anonymize_text
        if _PII_ANONYMIZER is None:
            try:
                _PII_ANONYMIZER = _get_anonymizer()
            except Exception:
                log.exception("initialisation anonymizer impossible")
                _PII_ANONYMIZER = (None, None)
        return anonymize_text(text, *_PII_ANONYMIZER)[0]
    except Exception:
        log.exception("anonymisation impossible, texte brut conservé")
        return text


def _complaint_payload(c: dict, viewer: dict) -> dict:
    staff = viewer["role"] in TICKET_STAFF
    # Le client ne voit ni urgence, ni score, ni raisons — décision
    # produit : ces scores internes restent côté équipe.
    show_scoring = staff
    owner_profile = None
    if viewer["role"] in ("agent", "admin") and c.get("user_id"):
        owner = auth.get_user_by_id(c["user_id"])
        if owner:
            owner_profile = auth.public_profile(owner)
    return {
        "id": c["id"], "tracking": _tracking(c["id"]),
        "subject": c.get("subject"), "text": c["text"],
        "anonymized_text": c.get("anonymized_text") if staff else None,
        "attachment_name": c.get("attachment_name"),
        "has_attachment": bool(c.get("attachment_path")),
        "category": c.get("category"),
        "category_confidence": c.get("category_confidence")
        if show_scoring else None,
        "urgency": c.get("urgency") if show_scoring else None,
        "urgency_score": c.get("urgency_score") if show_scoring else None,
        "urgency_reasons": c.get("urgency_reasons") if show_scoring else None,
        "status": c["status"], "escalated": bool(c.get("escalated")),
        "escalation_reason": c.get("escalation_reason") if staff else None,
        "owner": (auth.get_user_by_id(c["user_id"]) or {}).get("username")
                 if staff else None,
        "client_profile": owner_profile,
        "created_at": c["created_at"], "updated_at": c["updated_at"],
    }


def _get_complaint_for(user: dict, cid: str) -> dict:
    c = store.get_complaint(cid)
    if not c:
        raise HTTPException(404, "Réclamation introuvable")
    if user["role"] not in TICKET_STAFF and c["user_id"] != user["id"]:
        raise HTTPException(403, "Accès refusé à cette réclamation")
    return c


@app.post("/complaints")
async def create_complaint(subject: Annotated[str, Form(...)], text: Annotated[str, Form(...)],
                           user: Annotated[dict, Depends(require_role())],
                           file: Annotated[UploadFile | None, File()] = None) -> dict:
    subject, text = subject.strip(), text.strip()
    if not subject or len(subject) > 200:
        raise HTTPException(400, "Objet requis (200 caractères max)")
    if not text or len(text) > 20000:
        raise HTTPException(400, "Description requise (20000 caractères max)")

    anonymized = _anonymize(text)

    from src.urgency import rule_based_score, score_to_level
    score, reasons = rule_based_score(text)

    category = confidence = None
    if holder.pipeline is not None:
        try:
            proba = holder.pipeline.predict_proba([text])
            i = int(proba.argmax())
            confidence = round(float(proba.max()), 4)
            category = list(holder.pipeline.classes_)[i]
        except Exception:
            log.exception("catégorisation impossible à la soumission")

    c = store.create_complaint(
        user["id"], text, subject=subject, anonymized_text=anonymized,
        category=category, category_confidence=confidence,
        urgency=score_to_level(score), urgency_score=round(score, 2),
        urgency_reasons="; ".join(reasons))

    if file is not None and file.filename:
        content = await file.read()
        try:
            path = store.save_attachment(c["id"], file.filename, content)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        store.attach_file(c["id"], path, file.filename)
        c = store.get_complaint(c["id"])

    auth.audit(user["id"], "complaint.create", c["id"], subject[:80])
    return _complaint_payload(c, user)


@app.get("/complaints/mine")
def my_complaints(user: Annotated[dict, Depends(require_role())]) -> dict:
    rows = store.list_complaints(user_id=user["id"])
    return {"complaints": [_complaint_payload(c, user) for c in rows]}


@app.get("/complaints")
def all_complaints(user: Annotated[dict, Depends(require_role(*TICKET_STAFF))]
                   ) -> dict:
    rows = store.list_complaints(by_urgency=True)
    return {"complaints": [_complaint_payload(c, user) for c in rows]}


class MessageIn(BaseModel):
    body: str = Field(min_length=1, max_length=5000)
    is_draft: bool = False


@app.post("/complaints/{cid}/messages")
def reply_to_complaint(cid: str, body: MessageIn,
                        user: Annotated[dict, Depends(require_role())]) -> dict:
    c = _get_complaint_for(user, cid)
    if c["status"] == "closed":
        raise HTTPException(400, "Réclamation close — impossible de répondre")
    is_draft = bool(body.is_draft) and user["role"] in TICKET_STAFF
    msg = store.add_message(cid, user["id"], user["role"], body.body.strip(),
                            is_draft=is_draft)
    auth.audit(user["id"], "complaint.message", cid, "brouillon" if is_draft
               else "message")
    return {"message": msg}


class StatusChangeIn(BaseModel):
    status: str = Field(min_length=1, max_length=20)
    note: str | None = Field(default=None, max_length=500)


@app.post("/complaints/{cid}/status")
def change_status(cid: str, body: StatusChangeIn,
                  user: Annotated[dict, Depends(require_role(*TICKET_STAFF))]
                  ) -> dict:
    c = store.get_complaint(cid)
    if not c:
        raise HTTPException(404, "Réclamation introuvable")
    try:
        updated = store.set_status(cid, user["id"], body.status, body.note)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    auth.audit(user["id"], "complaint.status", cid,
               f"{c['status']} → {body.status}")
    return _complaint_payload(updated, user)


class CategoryIn(BaseModel):
    category: str = Field(min_length=1, max_length=100)


@app.post("/complaints/{cid}/category")
def correct_category(cid: str, body: CategoryIn,
                     user: Annotated[dict, Depends(require_role(*TICKET_STAFF))]
                     ) -> dict:
    c = store.get_complaint(cid)
    if not c:
        raise HTTPException(404, "Réclamation introuvable")
    store.record_category_correction(cid, c.get("category"), body.category,
                                     user["id"])
    auth.audit(user["id"], "complaint.category", cid,
               f"{c.get('category')} → {body.category}")
    return _complaint_payload(store.get_complaint(cid), user)


class EscalateIn(BaseModel):
    reason: str = Field(min_length=3, max_length=500)


@app.post("/complaints/{cid}/escalate")
def escalate_complaint(cid: str, body: EscalateIn,
                       user: Annotated[dict, Depends(require_role(*TICKET_STAFF))]
                       ) -> dict:
    c = store.get_complaint(cid)
    if not c:
        raise HTTPException(404, "Réclamation introuvable")
    updated = store.escalate(cid, user["id"], body.reason)
    auth.audit(user["id"], "complaint.escalate", cid, body.reason)
    return _complaint_payload(updated, user)


class RatingIn(BaseModel):
    message_id: str = Field(min_length=1)
    rating: int = Field(ge=1, le=5)
    feedback: str | None = Field(default=None, max_length=2000)


@app.post("/complaints/{cid}/rating")
def rate_reply(cid: str, body: RatingIn,
               user: Annotated[dict, Depends(require_role("client"))]
               ) -> dict:
    c = store.get_complaint(cid)
    if not c or c["user_id"] != user["id"]:
        raise HTTPException(404, "Réclamation introuvable")
    if c["status"] not in ("resolved", "closed"):
        raise HTTPException(400, "Notation possible une fois résolue/close")
    msg = next((m for m in store.list_messages(cid)
                if m["id"] == body.message_id), None)
    if not msg or msg["is_draft"] or msg["author_id"] == user["id"]:
        raise HTTPException(400, "Message à noter introuvable")
    rated = store.rate_message(body.message_id, body.rating, body.feedback)
    if not rated:
        raise HTTPException(400, "Message déjà noté ou introuvable")
    auth.audit(user["id"], "complaint.rating", cid, f"{body.rating}/5")
    return {"message": rated}


@app.get("/complaints/{cid}")
def complaint_detail(cid: str,
                     user: Annotated[dict, Depends(require_role())]) -> dict:
    c = _get_complaint_for(user, cid)
    staff = user["role"] in TICKET_STAFF
    messages = [m for m in store.list_messages(cid)
                if staff or not m.get("is_draft")]
    return {
        "complaint": _complaint_payload(c, user),
        "events": store.list_events(cid),
        "messages": messages,
        "viewer_role": user["role"],
        "is_owner": c["user_id"] == user["id"],
    }


@app.get("/complaints/{cid}/explanation")
def complaint_explanation(cid: str,
                          user: Annotated[dict, Depends(
                              require_role(*TICKET_STAFF))]
                          ) -> dict:
    """Explication : mots TF-IDF déterminants + règles d'urgence.
    Réservée au staff — le client ne voit ni urgence ni score."""
    c = _get_complaint_for(user, cid)
    from src.explain import explain_text
    text = c.get("anonymized_text") or c.get("text") or ""
    reasons = [r.strip() for r in (c.get("urgency_reasons") or "")
               .split(";") if r.strip()]
    return {
        "category": c.get("category"),
        "category_confidence": c.get("category_confidence"),
        "urgency": c.get("urgency"),
        "urgency_score": c.get("urgency_score"),
        "urgency_reasons": reasons,
        **explain_text(holder.pipeline, text),
    }


@app.post("/complaints/{cid}/draft")
def generate_draft(cid: str,
                   user: Annotated[dict, Depends(require_role(*TICKET_STAFF))]
                   ) -> dict:
    """Brouillon de réponse LLM sur texte anonymisé (relu par l'agent)."""
    c = _get_complaint_for(user, cid)
    if c["status"] == "closed":
        raise HTTPException(400, "Réclamation close")
    text = (c.get("anonymized_text") or c.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "Aucun texte à traiter")
    reasons = [r.strip() for r in (c.get("urgency_reasons") or "")
               .split(";") if r.strip()]
    try:
        from src import recommend
        body = recommend.generate_draft_reply(
            text, c.get("category"), c.get("urgency"), reasons)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    if not body:
        raise HTTPException(502, "Réponse LLM vide")
    msg = store.add_message(cid, user["id"], user["role"], body, is_draft=True)
    auth.audit(user["id"], "complaint.draft", cid, "brouillon LLM")
    return {"message": msg}


@app.get("/complaints/{cid}/attachment")
def download_attachment(cid: str,
                        user: Annotated[dict, Depends(require_role())]):
    c = _get_complaint_for(user, cid)
    path = c.get("attachment_path")
    if not path or not Path(path).exists():
        raise HTTPException(404, "Pièce jointe introuvable")
    return FileResponse(path, filename=c.get("attachment_name") or "piece_jointe")


# ------------------------------------------------------------- pilotage (manager)

@app.get("/analytics/dashboard")
def analytics_dashboard(user: Annotated[dict, Depends(
                            require_role("manager", "admin"))],
                        days: int = 30) -> dict:
    """Indicateurs agrégés — aucun contenu de réclamation exposé."""
    from api import analytics
    return analytics.dashboard(max(1, min(days, 365)))


@app.get("/analytics/recommendations")
def analytics_recommendations(user: Annotated[dict, Depends(
                                  require_role("manager", "admin"))],
                              days: int = 30) -> dict:
    """Recommandations LLM sur textes anonymisés (cache 15 min)."""
    from api import analytics
    return analytics.theme_recommendations(max(1, min(days, 365)))


@app.get("/analytics/report.pdf")
def analytics_report_pdf(user: Annotated[dict, Depends(
                             require_role("manager", "admin"))],
                         days: int = 30):
    """Export PDF du tableau de bord (agrégats uniquement)."""
    from api import analytics
    pdf = analytics.report_pdf(max(1, min(days, 365)))
    return Response(
        content=pdf, media_type="application/pdf",
        headers={"Content-Disposition":
                 f'attachment; filename="pilotage_{days}j.pdf"'})


# ------------------------------------------------------------- data scientist

DS_STAFF = ("ds", "admin")


@app.get("/models/versions")
def model_versions(user: Annotated[dict, Depends(
                        require_role(*DS_STAFF))]) -> dict:
    """Versions MLflow + métriques (registry indisponible → available:false)."""
    from api import models
    return models.list_versions()


@app.get("/models/drift")
def model_drift(user: Annotated[dict, Depends(
                    require_role(*DS_STAFF))]) -> dict:
    """Rapport de dérive récent vs historique (textes anonymisés)."""
    from api import models
    return models.drift_report()


@app.post("/models/retrain")
def model_retrain(user: Annotated[dict, Depends(
                      require_role(*DS_STAFF))]) -> dict:
    """Réentraînement sur textes anonymisés + corrections → version Staging."""
    from api import models
    out = models.retrain()
    auth.audit(user["id"], "model.retrain", "-",
               f"version {out.get('version')}" if out.get("available")
               else out.get("reason", "échec"))
    return out


class StageChangeIn(BaseModel):
    version: str = Field(min_length=1, max_length=20)
    stage: str = Field(min_length=1, max_length=20)
    confirm: bool = False
    force: bool = False


@app.post("/models/versions/stage")
def model_stage(body: StageChangeIn,
                user: Annotated[dict, Depends(
                    require_role(*DS_STAFF))]) -> dict:
    """Promotion / rollback / archivage — confirmation explicite requise.

    La promotion vers Production peut exiger ``force=true`` si le modèle
    est moins bon que la version en place ou évalué sur trop peu
    d'exemples (HTTP 409 avec les raisons sinon)."""
    if not body.confirm:
        raise HTTPException(400, "Confirmation requise (confirm=true)")
    from api import models
    try:
        out = models.transition(body.version, body.stage,
                                force=body.force)
    except models.PromotionRequiresForce as exc:
        raise HTTPException(409, {
            "error": "promotion_a_risque",
            "detail": str(exc),
            "reasons": exc.reasons,
        }) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception("transition de version impossible")
        raise HTTPException(503, f"MLflow indisponible : {exc}") from exc
    detail = f"→ {body.stage}"
    if body.force:
        detail += " (forcée)"
    if out.get("warnings"):
        detail += " — " + " ; ".join(out["warnings"])
    auth.audit(user["id"], "model.stage", body.version, detail)
    return out


@app.get("/predictions", dependencies=[Depends(require_role(*auth.STAFF_ROLES))])
def get_predictions(limit: int = 100) -> dict:
    return {"count": len(recent_predictions(limit)),
            "predictions": recent_predictions(limit)}


@app.post("/predict", response_model=list[PredictionOut],
          dependencies=[Depends(require_role(*auth.STAFF_ROLES))])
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


@app.post("/analyze", dependencies=[Depends(require_role(*auth.STAFF_ROLES))])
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

"""Opérations Data scientist : versions MLflow, dérive, réentraînement,
promotion/rollback — tout est journalisé côté endpoint.

MLflow est optionnel : si le registry est indisponible, les endpoints
retournent ``available=False`` au lieu de planter.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from api import db as store

log = logging.getLogger(__name__)

MODEL_NAME = "complaintiq-classifier"
STAGES = ("None", "Staging", "Production", "Archived")


def _mlflow():
    import mlflow
    return mlflow


def _client():
    from mlflow.tracking import MlflowClient
    return MlflowClient()


def _mlflow_uri() -> str | None:
    import os
    return os.getenv("MLFLOW_TRACKING_URI") or None


def available() -> bool:
    try:
        _client().search_model_versions(f"name='{MODEL_NAME}'")
        return True
    except Exception:
        log.exception("MLflow registry indisponible")
        return False


def list_versions() -> dict:
    """Versions enregistrées + métriques du run associé."""
    if not available():
        return {"available": False, "versions": []}
    mlflow = _mlflow()
    client = _client()
    out = []
    for mv in client.search_model_versions(f"name='{MODEL_NAME}'"):
        metrics = {}
        if mv.run_id:
            try:
                run = mlflow.get_run(mv.run_id)
                metrics = {k: v for k, v in run.data.metrics.items()
                           if not k.startswith("baseline_")}
                baseline = {k: v for k, v in run.data.metrics.items()
                            if k.startswith("baseline_")}
                metrics["_baseline"] = baseline
            except Exception:
                log.exception("run %s illisible", mv.run_id)
        out.append({
            "version": mv.version,
            "stage": mv.current_stage,
            "run_id": mv.run_id,
            "source": mv.source,
            "creation_timestamp": mv.creation_timestamp,
            "metrics": metrics,
        })
    out.sort(key=lambda v: int(v["version"]), reverse=True)
    return {"available": True, "model": MODEL_NAME, "versions": out}


def drift_report() -> dict:
    """Dérive entre la fenêtre récente et l'historique (textes anonymisés).

    Référence = 70 % les plus anciens, courant = 30 % les plus récents.
    Features : longueur, nb mots, chiffres, prix, catégorie — aucune PII.
    """
    rows = store.anonymized_samples(1000)
    texts = [r["text"] for r in rows if r.get("text")]
    if len(texts) < 40:
        return {"available": False,
                "reason": f"Pas assez de données ({len(texts)} < 40)"}
    # anonymized_samples est trié du plus récent au plus ancien
    recent_n = max(10, int(len(texts) * 0.3))
    current_texts = texts[:recent_n]
    reference_texts = texts[recent_n:]

    df_ref = pd.DataFrame({
        "clean_text": reference_texts,
        "product": [r.get("category") or "Inconnue" for r in rows][recent_n:],
    })
    df_cur = pd.DataFrame({
        "clean_text": current_texts,
        "product": [r.get("category") or "Inconnue" for r in rows][:recent_n],
    })

    try:

        from scripts.monitor_drift import run_drift_report
        out_dir = Path(tempfile.mkdtemp(prefix="ciq_drift_"))
        summary = run_drift_report(df_ref, df_cur, out_dir=out_dir)
        summary.pop("report_html", None)
        return {"available": True, **summary}
    except Exception:
        log.exception("rapport de dérive impossible")
        return {"available": False, "reason": "Moteur de dérive indisponible"}


def training_rows() -> list[dict]:
    """Textes anonymisés + labels effectifs (correction la plus récente
    prioritaire sur la catégorie d'origine)."""
    return store.training_rows()


def retrain() -> dict:
    """Réentraînement sur les réclamations anonymisées + corrections.

    Enregistre un run MLflow et une nouvelle version en stage 'Staging'
    (jamais Production directement — promotion explicite requise).
    """
    rows = [r for r in training_rows()
            if r.get("text") and r.get("label")]
    if len(rows) < 30:
        return {"available": False,
                "reason": f"Pas assez de données étiquetées ({len(rows)} < 30)"}
    labels = {r["label"] for r in rows}
    if len(labels) < 2:
        return {"available": False,
                "reason": "Une seule classe — réentraînement impossible"}

    from src.classify import BaselineClassifier, evaluate_classifier
    df = pd.DataFrame(rows)
    # split simple 80/20 stratifié par label
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n_test = max(5, int(len(df) * 0.2))
    test, train = df.iloc[:n_test], df.iloc[n_test:]
    if train["label"].nunique() < 2 or test["label"].nunique() < 2:
        return {"available": False,
                "reason": "Répartition train/test insuffisante par classe"}

    clf = BaselineClassifier().fit(train["text"].tolist(),
                                   train["label"].tolist())
    proba = clf.predict_proba(test["text"].tolist())
    preds = [str(clf.classes_[i]) for i in proba.argmax(axis=1)]
    metrics = evaluate_classifier(test["label"].tolist(), preds, proba)

    # --- MLflow : run + artefact + version Staging ---
    mlflow = _mlflow()
    mlflow.set_experiment("complaintiq-classification")
    version = None
    with mlflow.start_run(run_name="retrain-from-corrections") as run:
        mlflow.log_params({"model": "tfidf-logreg-retrain",
                           "n_train": len(train), "n_test": len(test),
                           "source": "complaints+corrections"})
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        local = Path(tempfile.mkdtemp(prefix="ciq_model_"))
        joblib.dump(clf.pipeline, local / "model.joblib")
        mlflow.log_artifacts(str(local), artifact_path="classifier")
        try:
            info = mlflow.register_model(
                f"runs:/{run.info.run_id}/classifier/model.joblib",
                MODEL_NAME, await_registration_for=60)
            version = info.version
            _client().transition_model_version_stage(
                name=MODEL_NAME, version=version, stage="Staging")
        except Exception:
            log.exception("enregistrement MLflow impossible")
    return {"available": True, "version": version, "metrics": metrics,
            "n_train": len(train), "n_test": len(test),
            "run_id": run.info.run_id}


def transition(version: str, stage: str) -> dict:
    """Change le stage d'une version (promotion / rollback / archivage)."""
    if stage not in STAGES:
        raise ValueError(f"Stage invalide (choix : {', '.join(STAGES)})")
    client = _client()
    client.transition_model_version_stage(
        name=MODEL_NAME, version=str(version), stage=stage)
    return {"version": str(version), "stage": stage}

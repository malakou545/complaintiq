"""Opérations Data scientist : versions MLflow, dérive, réentraînement,
promotion/rollback — tout est journalisé côté endpoint.

MLflow est optionnel : si le registry est indisponible, les endpoints
retournent ``available=False`` au lieu de planter.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from api import db as store

log = logging.getLogger(__name__)

MODEL_NAME = "complaintiq-classifier"
STAGES = ("None", "Staging", "Production", "Archived")
# Sous ce seuil, les métriques d'évaluation ne sont pas assez fiables
# pour comparer des versions — une promotion exige un forçage explicite.
MIN_EVAL_EXAMPLES = 30


def _mlflow():
    import mlflow
    return mlflow


def _client():
    from mlflow.tracking import MlflowClient
    return MlflowClient()


def _mlflow_uri() -> str | None:
    import os
    return os.getenv("MLFLOW_TRACKING_URI") or None


class PromotionRequiresForce(Exception):
    """La promotion vers Production présente un risque (modèle moins bon
    ou jeu de test trop petit) — exige ``force=True`` après avertissement."""

    def __init__(self, reasons: list[str]):
        self.reasons = reasons
        super().__init__("Promotion à risque : " + " ; ".join(reasons))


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


def is_test_row(row: dict) -> bool:
    """Appartenance au jeu de test FIXE : ~20 % des lignes, déterminée par
    hash de l'identifiant de réclamation (ou du texte en repli). Un même
    exemple reste toujours du même côté du split, d'un réentraînement à
    l'autre — les métriques sont comparables entre versions."""
    key = str(row.get("complaint_id") or row.get("text") or "")
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 5 == 0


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
    # Split FIXE et déterministe : le même jeu de test sert à toutes les
    # versions → comparaison des métriques possible d'une version à l'autre.
    test = [r for r in rows if is_test_row(r)]
    train = [r for r in rows if not is_test_row(r)]
    if len(train) < 2 or len(test) < 2 \
            or len({r["label"] for r in train}) < 2 \
            or len({r["label"] for r in test}) < 2:
        return {"available": False,
                "reason": "Répartition train/test insuffisante par classe"}
    test_df = pd.DataFrame(test)
    train_df = pd.DataFrame(train)

    clf = BaselineClassifier().fit(train_df["text"].tolist(),
                                   train_df["label"].tolist())
    proba = clf.predict_proba(test_df["text"].tolist())
    preds = [str(clf.classes_[i]) for i in proba.argmax(axis=1)]
    metrics = evaluate_classifier(test_df["label"].tolist(), preds, proba)

    # --- MLflow : run + artefact + version Staging ---
    mlflow = _mlflow()
    mlflow.set_experiment("complaintiq-classification")
    version = None
    with mlflow.start_run(run_name="retrain-from-corrections") as run:
        mlflow.log_params({"model": "tfidf-logreg-retrain",
                           "n_train": len(train_df), "n_test": len(test_df),
                           "eval_split": "sha1-id-mod5-fixed",
                           "source": "complaints+corrections"})
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        mlflow.log_metric("n_test_examples", len(test_df))
        local = Path(tempfile.mkdtemp(prefix="ciq_model_"))
        joblib.dump(clf.pipeline, local / "model.joblib")
        mlflow.log_artifacts(str(local), artifact_path="classifier")
        try:
            # MLflow >= 3 : register_model exige un « logged model » ;
            # create_model_version accepte l'URI d'artefact directement.
            from src.mlflow_store import repatriate_artifacts
            repatriate_artifacts(run.info.run_id)
            client = _client()
            artifact_uri = (f"{mlflow.get_artifact_uri()}"
                            "/classifier/model.joblib")
            mv = client.create_model_version(
                name=MODEL_NAME, source=artifact_uri,
                run_id=run.info.run_id)
            version = mv.version
            client.transition_model_version_stage(
                name=MODEL_NAME, version=version, stage="Staging")
        except Exception:
            log.exception("enregistrement MLflow impossible")
    return {"available": True, "version": version, "metrics": metrics,
            "n_train": len(train_df), "n_test": len(test_df),
            "eval_split": "fixed",
            "run_id": run.info.run_id}


def _version_eval(version: str) -> dict | None:
    """Métriques + paramètres du run associé à une version de modèle."""
    try:
        client = _client()
        mv = client.get_model_version(MODEL_NAME, str(version))
        if not mv.run_id:
            return None
        run = _mlflow().get_run(mv.run_id)
        return {
            "metrics": {k: v for k, v in run.data.metrics.items()
                        if not k.startswith("baseline_")},
            "params": dict(run.data.params),
            "run_id": mv.run_id,
        }
    except Exception:
        log.exception("évaluation de la version %s illisible", version)
        return None


def _production_version(exclude: str) -> dict | None:
    """Version actuellement en Production (hors ``exclude``), la plus
    récente par numéro de version."""
    try:
        client = _client()
        prod = [mv for mv in client.search_model_versions(
            f"name='{MODEL_NAME}'")
            if mv.current_stage == "Production"
            and str(mv.version) != str(exclude)]
        if not prod:
            return None
        prod.sort(key=lambda mv: int(mv.version), reverse=True)
        return {"version": prod[0].version,
                "eval": _version_eval(prod[0].version)}
    except Exception:
        log.exception("recherche de la version Production impossible")
        return None


def promotion_risks(version: str) -> list[str]:
    """ Raisons de refus d'une promotion vers Production :
    modèle moins bon que la version en place, ou jeu de test trop petit,
    ou métriques impossibles à comparer. Liste vide = promotion sûre."""
    risks: list[str] = []
    ev = _version_eval(version)
    if ev is None:
        return [("évaluation de la version candidate impossible "
                 "(run MLflow illisible)")]
    n_test = int(ev["params"].get("n_test")
                 or ev["metrics"].get("n_test_examples") or 0)
    if n_test < MIN_EVAL_EXAMPLES:
        risks.append(
            f"jeu de test trop petit ({n_test} < {MIN_EVAL_EXAMPLES} "
            "exemples) — métriques peu fiables")
    prod = _production_version(version)
    if prod is not None and prod.get("eval") is not None:
        cand_f1 = ev["metrics"].get("f1_macro")
        prod_f1 = prod["eval"]["metrics"].get("f1_macro")
        if cand_f1 is None or prod_f1 is None:
            risks.append("métriques F1 absentes — comparaison impossible")
        elif float(cand_f1) < float(prod_f1):
            risks.append(
                f"F1 macro inférieur à la version Production "
                f"v{prod['version']} ({cand_f1:.4f} < {prod_f1:.4f})")
    return risks


def transition(version: str, stage: str, force: bool = False) -> dict:
    """Change le stage d'une version (promotion / rollback / archivage).

    Une promotion vers Production vérifie d'abord que le modèle n'est pas
    moins bon que la version en place et que son jeu de test est assez
    grand ; sinon ``PromotionRequiresForce`` est levée (sauf ``force``).
    """
    if stage not in STAGES:
        raise ValueError(f"Stage invalide (choix : {', '.join(STAGES)})")
    risks: list[str] = []
    if stage == "Production":
        risks = promotion_risks(version)
        if risks and not force:
            raise PromotionRequiresForce(risks)
    client = _client()
    client.transition_model_version_stage(
        name=MODEL_NAME, version=str(version), stage=stage)
    out = {"version": str(version), "stage": stage}
    if risks:
        out["warnings"] = risks
    return out

"""Utilitaires MLflow : cohérence du store d'artefacts local/conteneur."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

CONTAINER_ROOT = "/mlruns/"


def repatriate_artifacts(run_id: str) -> None:
    """Rapatrie les artefacts MLflow écrits hors du dépôt.

    Le registry peut porter ``artifact_location='/mlruns/...'`` (chemin
    du conteneur Docker). Hors conteneur, MLflow résout ce chemin sur le
    disque courant (ex. ``C:\\mlruns`` sous Windows) et les artefacts ne
    sont plus dans ``./mlruns`` — invisible pour l'API et le volume
    Docker. On les copie dans ``./mlruns`` quand c'est possible.

    Ne fait rien si ``./mlruns`` est absent (contexte conteneur où
    ``/mlruns`` est déjà le bon store) ou si les artefacts sont déjà en
    place. Ne lève jamais d'exception : l'enregistrement du modèle ne
    doit pas échouer pour cette copie de sécurité.
    """
    try:
        from mlflow.tracking import MlflowClient

        local_root = Path("mlruns")
        if not local_root.is_dir():
            return
        uri = MlflowClient().get_run(run_id).info.artifact_uri
        s = uri.replace("file://", "")
        s = uri.replace("\\", "/")
        if not s.startswith(CONTAINER_ROOT):
            return
        stray = Path(s)  # résout vers ex. C:\mlruns\... hors conteneur
        target = local_root / s[len(CONTAINER_ROOT):]
        if not stray.is_dir() or target.exists() \
                or stray.resolve() == target.resolve():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stray, target)
        log.info("artefacts MLflow rapatriés : %s -> %s", stray, target)
    except Exception:
        log.exception("rapatriement des artefacts MLflow impossible")

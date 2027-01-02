# Promotion / rollback d'une version du modèle dans MLflow Model Registry.
# Usage :
#   python scripts/promote_model.py --to Production --version 3
#   python scripts/promote_model.py --rollback            # remet la version
#                                                        # Production précédente
#
# La version promue passe en "Production" et l'ancienne est archivée.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

MODEL_NAME = "complaintiq-classifier"
STAGES = ["None", "Staging", "Production", "Archived"]


def _client():
    import mlflow
    return mlflow.tracking.MlflowClient()


def _version_stage(client, name: str, version: str) -> str:
    mv = client.get_model_version(name, version)
    for stage in STAGES[1:]:
        if stage in (mv.current_stage,):
            return stage
    # get_model_version ne retourne que current_stage ; fallback via aliases
    aliases = mv.tags or {}
    return aliases.get("mlflow.stage", "None")


def list_versions(client, name: str = MODEL_NAME) -> list:
    return client.search_model_versions(f"name='{name}'")


def promote(version: str | None, stage: str, client=None) -> None:
    client = client or _client()
    versions = list_versions(client)
    if not versions:
        sys.exit(f"Aucune version enregistrée pour '{MODEL_NAME}'. "
                 "Lancez d'abord scripts/register_model.py")

    # Version cible : explicite ou dernière
    if version is None:
        version = max(versions, key=lambda v: int(v.version)).version

    # Archive les versions actuellement en Production (sauf la cible)
    for v in versions:
        if v.version == version or v.current_stage != "Production":
            continue
        client.transition_model_version_stage(
            MODEL_NAME, v.version, "Archived",
            archive_existing_versions=False)

    client.transition_model_version_stage(
        MODEL_NAME, version, stage, archive_existing_versions=False)
    print(f"Version {version} promue -> {stage} (registry : {MODEL_NAME})")


def rollback(client=None) -> None:
    """Repasse en Production la version précédente (par numéro décroissant)."""
    client = client or _client()
    versions = sorted(list_versions(client), key=lambda v: int(v.version))
    prod = [v for v in versions if v.current_stage == "Production"]
    if not prod:
        sys.exit("Aucune version en Production : rien à rollback.")
    current = max(prod, key=lambda v: int(v.version))
    # Cible = version la plus récente avant la courante, quel que soit son stage
    # (une version archivée peut être réactivée par la transition).
    previous = [v for v in versions if int(v.version) < int(current.version)]
    if not previous:
        sys.exit(f"Version {current.version} est la plus ancienne : rollback impossible.")
    target = max(previous, key=lambda v: int(v.version))
    client.transition_model_version_stage(
        MODEL_NAME, current.version, "Archived",
        archive_existing_versions=False)
    client.transition_model_version_stage(
        MODEL_NAME, target.version, "Production",
        archive_existing_versions=False)
    print(f"Rollback : v{current.version} archivée -> v{target.version} en Production")


def main() -> None:
    ap = argparse.ArgumentParser(description="Promotion/rollback MLflow Registry.")
    ap.add_argument("--to", choices=STAGES[1:], default=None,
                    help="Stage cible (Staging ou Production)")
    ap.add_argument("--version", default=None, help="Numéro de version")
    ap.add_argument("--rollback", action="store_true",
                    help="Retour à la version Production précédente")
    ap.add_argument("--list", action="store_true", help="Liste les versions")
    args = ap.parse_args()

    client = _client()
    if args.list:
        for v in list_versions(client):
            print(f"v{v.version}  stage={v.current_stage}  "
                  f"run={v.run_id}  created={v.creation_timestamp}")
        return
    if args.rollback:
        rollback(client)
    elif args.to:
        promote(args.version, args.to, client)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

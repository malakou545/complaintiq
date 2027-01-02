# Entraîne le modèle de catégorisation et l'enregistre dans MLflow Model Registry.
# Usage : python scripts/register_model.py data/raw/sample.csv
#
# Le modèle est loggé comme artefact MLflow, enregistré sous le nom
# "complaintiq-classifier", puis taggé avec ses métriques de test.
# Promotion vers Staging/Production : voir scripts/promote_model.py.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.classify import BaselineClassifier, evaluate_classifier, prepare_labels
from src.evaluate import evaluate_dummy_baseline, split_train_val_test
from src.loader import load_complaints
from src.mlflow_store import repatriate_artifacts
from src.preprocess import preprocess

MODEL_NAME = "complaintiq-classifier"
SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser(description="Entraîne + enregistre le modèle (MLflow).")
    ap.add_argument("input", help="CSV/Excel/JSON de réclamations")
    ap.add_argument("--label-col", default="issue")
    ap.add_argument("--model-uri", default=None,
                    help="URI de tracking MLflow (défaut : ./mlruns local)")
    args = ap.parse_args()

    try:
        import mlflow
    except ImportError:
        sys.exit("mlflow non installé : pip install mlflow")

    if args.model_uri:
        mlflow.set_tracking_uri(args.model_uri)

    df = preprocess(load_complaints(args.input), anonymize=True)
    df = prepare_labels(df, label_col=args.label_col)
    train, val, test = split_train_val_test(df, label_col="label")

    clf = BaselineClassifier().fit(train["clean_text"], train["label"])
    probs = clf.predict_proba(test["clean_text"])
    preds = [str(clf.classes_[i]) for i in probs.argmax(axis=1)]
    metrics = evaluate_classifier(test["label"].tolist(), preds, probs)
    baseline = evaluate_dummy_baseline(train, test)

    mlflow.set_experiment("complaintiq-classification")
    with mlflow.start_run(run_name="register-baseline") as run:
        mlflow.log_params({"model": "tfidf-logreg", "C": 4.0,
                           "seed": SEED, "label_col": args.label_col,
                           "n_train": len(train), "n_val": len(val),
                           "n_test": len(test)})
        for k in ("f1_macro", "precision_macro", "recall_macro", "log_loss"):
            if k in metrics:
                mlflow.log_metric(k, metrics[k])
        # Baseline DummyClassifier (stratified) : comparaison obligatoire
        for k in ("f1_macro", "precision_macro", "recall_macro", "log_loss"):
            if k in baseline:
                mlflow.log_metric(f"baseline_{k}", baseline[k])
        print(f"Baseline F1 macro : {baseline.get('f1_macro', float('nan')):.3f} "
              f"vs modèle : {metrics['f1_macro']:.3f}")

        # Sauvegarde locale puis log de l'artefact
        local = Path("models") / f"classifier_{run.info.run_id}"
        local.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf.pipeline, local / "model.joblib")
        pd.Series({"classes": clf.classes_.tolist()}).to_json(local / "classes.json")
        mlflow.log_artifacts(str(local), artifact_path="classifier")

        # Enregistrement dans le Model Registry.
        # MLflow >= 3 : register_model n'accepte que les « logged models » ;
        # pour un artefact brut on passe par create_model_version, avec la
        # même convention de source '/mlruns/<exp>/<run>/artifacts/...' que
        # les versions existantes.
        repatriate_artifacts(run.info.run_id)
        client = mlflow.tracking.MlflowClient()
        artifact_uri = (f"{mlflow.get_artifact_uri()}"
                        "/classifier/model.joblib")
        mv = client.create_model_version(
            name=MODEL_NAME, source=artifact_uri,
            run_id=run.info.run_id)
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=mv.version,
            stage="Staging",
        )
        print(f"Modèle v{mv.version} enregistré -> stage Staging")
        print(f"Run : {run.info.run_id} | F1 macro : {metrics['f1_macro']:.3f}")


if __name__ == "__main__":
    main()

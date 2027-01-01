"""Évaluation : catégorisation (baseline vs transformer) et urgence.

Sauvegarde les résultats en JSON/CSV dans ``data/processed/evaluation/``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from .classify import BaselineClassifier, TransformerClassifier, evaluate_classifier, prepare_labels

log = logging.getLogger(__name__)

SEED = 42


def split_train_test(df: pd.DataFrame, test_size: float = 0.2,
                     label_col: str = "label") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split stratifié sur la colonne label."""
    train, test = train_test_split(
        df, test_size=test_size, random_state=SEED, stratify=df[label_col])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def split_train_val_test(df: pd.DataFrame, val_size: float = 0.1,
                         test_size: float = 0.2, label_col: str = "label") -> tuple:
    """Split stratifié en 3 parties : train / validation / test.

    La validation sert au suivi MLflow (early stopping, métriques intermédiaires)
    et le test reste intouché jusqu'à l'évaluation finale — évite une évaluation
    trompeuse par réutilisation du même holdout.
    """
    train_val, test = train_test_split(
        df, test_size=test_size, random_state=SEED, stratify=df[label_col])
    train, val = train_test_split(
        train_val, test_size=val_size / (1 - test_size), random_state=SEED,
        stratify=train_val[label_col])
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def evaluate_dummy_baseline(train: pd.DataFrame, test: pd.DataFrame,
                            text_col: str = "clean_text",
                            label_col: str = "label") -> dict:
    """Baseline de référence : DummyClassifier (classe majoritaire / stratifié).

    Sert de point de comparaison : un modèle qui ne bat pas ce seuil n'apporte
    rien. Stratégie 'stratified' = proportions des classes du train.
    """
    from sklearn.dummy import DummyClassifier

    dummy = DummyClassifier(strategy="stratified", random_state=SEED)
    dummy.fit(train[[text_col]], train[label_col])
    probs = dummy.predict_proba(test[[text_col]])
    pred_labels = [dummy.classes_[i] for i in probs.argmax(axis=1)]
    metrics = evaluate_classifier(test[label_col].tolist(), pred_labels, probs)
    metrics["n_train"], metrics["n_test"] = len(train), len(test)
    return metrics


def log_eval_to_mlflow(results: dict, params: dict | None = None,
                       run_name: str = "classification-eval") -> str | None:
    """Log les métriques d'évaluation dans MLflow tracking.

    Retourne l'URI du run, ou None si MLflow est indisponible.
    Nécessite un serveur/SQLite backend : ``mlflow ui`` ou tracking URI configuré.
    """
    try:
        import mlflow
    except ImportError:
        return None
    try:
        mlflow.set_experiment("complaintiq-classification")
        with mlflow.start_run(run_name=run_name):
            if params:
                mlflow.log_params(params)
            for model_name, m in results.items():
                if isinstance(m, dict) and "f1_macro" in m:
                    prefix = model_name.lower().replace("_", "-")
                    mlflow.log_metric(f"{prefix}.f1_macro", m["f1_macro"])
                    mlflow.log_metric(f"{prefix}.precision_macro", m["precision_macro"])
                    mlflow.log_metric(f"{prefix}.recall_macro", m["recall_macro"])
                    if "log_loss" in m:
                        mlflow.log_metric(f"{prefix}.log_loss", m["log_loss"])
            return mlflow.active_run().info.run_id
    except Exception:
        log.exception("MLflow indisponible, métriques non loguées")
        return None


def run_classification_eval(df: pd.DataFrame, text_col: str = "clean_text",
                            label_col: str = "issue", out_dir: str | Path = "data/processed/evaluation",
                            use_transformer: bool = True) -> dict:
    """Compare baseline TF-IDF vs DistilBERT sur un split train/test.

    Returns:
        Dict de métriques ``{"dummy_baseline": {...}, "baseline": {...},
        "transformer": {...}|None}``.
    """
    df = prepare_labels(df, label_col=label_col)
    results: dict = {}

    # --- Split 3-way : train / val / test ---
    train, val, test = split_train_val_test(df, label_col="label")

    # --- Baseline de référence (DummyClassifier stratifié) ---
    results["dummy_baseline"] = evaluate_dummy_baseline(train, test)

    # --- Baseline TF-IDF ---
    base = BaselineClassifier().fit(train[text_col], train["label"])
    probs = base.predict_proba(test[text_col])
    preds = [str(base.classes_[i]) for i in probs.argmax(axis=1)]
    results["baseline"] = evaluate_classifier(test["label"].tolist(), preds, probs)
    results["baseline"]["n_train"], results["baseline"]["n_test"] = (
        len(train), len(test))

    # --- Tracking MLflow (si configuré) ---
    run_id = log_eval_to_mlflow(results, params={
        "label_col": label_col, "seed": SEED,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
    })
    if run_id:
        results["mlflow_run_id"] = run_id

    # --- Transformer (optionnel) ---
    results["transformer"] = None
    if use_transformer and TransformerClassifier.available():
        try:
            clf = TransformerClassifier(epochs=2)
            clf.fit(train[text_col], train["label"], eval_split=0.1)
            tprobs = clf.predict_proba(test[text_col])
            tpreds = [clf.id2label[int(i)] for i in tprobs.argmax(axis=1)]
            results["transformer"] = evaluate_classifier(test["label"].tolist(), tpreds, tprobs)
            clf.save(Path(out_dir) / "transformer_model")
        except Exception as exc:  # modèle indisponible / pas de GPU → baseline seule
            log.exception("éval transformer impossible")
            results["transformer_error"] = str(exc)

    save_eval(results, out_dir)
    return results


def run_urgency_eval(df: pd.DataFrame, y_true: list[str] | pd.Series,
                     y_pred: list[str] | pd.Series,
                     out_dir: str | Path = "data/processed/evaluation") -> dict:
    """Évalue l'urgence : rappel sur la classe 'high' en priorité + F1 macro."""
    labels = ["high", "medium", "low"]
    high_idx = labels.index("high") if "high" in set(y_true) | set(y_pred) else None
    metrics = {
        "recall_high": float(recall_score(y_true, y_pred, labels=["high"],
                                          average=None, zero_division=0)[0])
        if high_idx is not None else None,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels).to_csv(
        Path(out_dir) / "urgency_confusion.csv")
    with open(Path(out_dir) / "urgency_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def save_eval(results: dict, out_dir: str | Path) -> None:
    """Persiste les métriques de catégorisation en JSON + CSV."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "classification_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    rows = []
    for model, m in results.items():
        if isinstance(m, dict) and "f1_macro" in m:
            rows.append({"model": model, "f1_macro": m["f1_macro"],
                         "precision_macro": m["precision_macro"],
                         "recall_macro": m["recall_macro"]})
    if rows:
        pd.DataFrame(rows).to_csv(out / "classification_summary.csv", index=False)

"""Évaluation : catégorisation (baseline vs transformer) et urgence.

Sauvegarde les résultats en JSON/CSV dans ``data/processed/evaluation/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

from .classify import (BaselineClassifier, TransformerClassifier,
                       evaluate_classifier, prepare_labels)

SEED = 42


def split_train_test(df: pd.DataFrame, test_size: float = 0.2,
                     label_col: str = "label") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split stratifié sur la colonne label."""
    train, test = train_test_split(
        df, test_size=test_size, random_state=SEED, stratify=df[label_col])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def run_classification_eval(df: pd.DataFrame, text_col: str = "clean_text",
                            label_col: str = "issue", out_dir: str | Path = "data/processed/evaluation",
                            use_transformer: bool = True) -> dict:
    """Compare baseline TF-IDF vs DistilBERT sur un split train/test.

    Returns:
        Dict de métriques ``{"baseline": {...}, "transformer": {...}|None}``.
    """
    df = prepare_labels(df, label_col=label_col)
    train, test = split_train_test(df)
    results: dict = {}

    # --- Baseline ---
    base = BaselineClassifier().fit(train[text_col], train["label"])
    probs = base.predict_proba(test[text_col])
    preds = [str(base.classes_[i]) for i in probs.argmax(axis=1)]
    results["baseline"] = evaluate_classifier(test["label"].tolist(), preds, probs)
    results["baseline"]["n_train"], results["baseline"]["n_test"] = len(train), len(test)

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

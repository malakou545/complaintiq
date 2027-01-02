# Évaluation sur ground truth : quand les vraies catégories/urgences des
# réclamations prédites deviennent disponibles, on mesure la qualité réelle
# du modèle en production (et on peut déclencher un retrain si dérive).
#
# Entrées :
#   --labels  CSV avec colonnes id, true_category (et optionnel true_urgency)
#   --db      base SQLite des prédictions (défaut data/processed/predictions.db)
#
# Usage : python scripts/eval_ground_truth.py --labels data/annotations/labeled.csv

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent.parent))

OUT_DIR = Path("data/processed/evaluation")


def load_predictions(db_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query(
            "SELECT id, pred_category, category_confidence, urgency, "
            "model_version, prediction_ts FROM predictions", conn)
    except Exception as exc:
        log.exception("lecture de %s impossible", db_path)
        sys.exit(f"Impossible de lire {db_path} : {exc}")
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Éval ground truth des prédictions.")
    ap.add_argument("--labels", required=True,
                    help="CSV : id + true_category (+ true_urgency optionnel)")
    ap.add_argument("--db", default="data/processed/predictions.db")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    preds = load_predictions(args.db)
    # Les id peuvent être numériques dans le CSV de labels et texte dans
    # la base de prédictions : on normalise tout en str avant le merge.
    labels["id"] = labels["id"].astype(str).str.strip()
    preds["id"] = preds["id"].astype(str).str.strip()
    merged = preds.merge(labels, on="id", how="inner")
    if merged.empty:
        sys.exit("Aucune correspondance entre prédictions et labels (vérifiez les id).")

    results: dict = {"n_evaluated": len(merged)}

    if "true_category" in merged.columns:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        y_true = merged["true_category"].astype(str)
        y_pred = merged["pred_category"].astype(str)
        results["category"] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(
                y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(
                y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(
                y_true, y_pred, average="macro", zero_division=0)),
        }

    if "true_urgency" in merged.columns and merged["urgency"].notna().any():
        from sklearn.metrics import f1_score, precision_score, recall_score
        mask = merged["true_urgency"].notna() & merged["urgency"].notna()
        y_true = merged.loc[mask, "true_urgency"].astype(str)
        y_pred = merged.loc[mask, "urgency"].astype(str)
        results["urgency"] = {
            "precision_macro": float(precision_score(
                y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(
                y_true, y_pred, average="macro", zero_division=0)),
            "recall_high": float(recall_score(
                y_true, y_pred, labels=["high"], average=None,
                zero_division=0)[0]) if "high" in set(y_true) else None,
            "f1_macro": float(f1_score(
                y_true, y_pred, average="macro", zero_division=0)),
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ground_truth_metrics.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSauvegardé : {out}")
    print("Si f1_macro < seuil -> relancer scripts/register_model.py puis "
          "promote_model.py")


if __name__ == "__main__":
    main()

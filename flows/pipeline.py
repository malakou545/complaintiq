"""Orchestration Prefect du pipeline ComplaintIQ.

Chaque étape du pipeline est une tâche ; le flow complet enchaîne :
load → validate → preprocess → train → cluster → priority → recommend → export.

Lancement :
    prefect server start                      # UI locale (http://localhost:4200)
    python flows/pipeline.py --input data/raw/sample.csv
    prefect deploy -f flows/pipeline.py       # déploiement (optionnel)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from prefect import flow, task

from src.loader import load_complaints, sample_cfpb
from src.preprocess import preprocess
from src.schemas import validate_processed, validate_raw


@task(name="load-data", retries=2, retry_delay_seconds=10)
def load_data(input_path: str | None, n_sample: int = 8000) -> pd.DataFrame:
    if input_path:
        return load_complaints(input_path)
    return sample_cfpb(n=n_sample)


@task(name="validate-raw")
def validate_raw_task(df: pd.DataFrame) -> pd.DataFrame:
    return validate_raw(df)


@task(name="preprocess")
def preprocess_task(df: pd.DataFrame) -> pd.DataFrame:
    return validate_processed(preprocess(df, anonymize=True))


@task(name="train-models")
def train_models(df: pd.DataFrame, label_col: str = "issue") -> pd.DataFrame:
    from src.classify import BaselineClassifier, prepare_labels
    from src.urgency import UrgencyModel

    labeled = prepare_labels(df, label_col=label_col)
    model = BaselineClassifier().fit(labeled["clean_text"], labeled["label"])
    preds = model.predict(labeled["clean_text"])
    df["pred_category"] = [p.label for p in preds]
    df["category_confidence"] = [p.confidence for p in preds]
    df["needs_review"] = [p.review for p in preds]

    ann_path = Path("data/annotations/urgency_annotations.csv")
    if ann_path.exists():
        ann = pd.read_csv(ann_path)
        ann = ann[ann["urgency"].isin(["high", "medium", "low"])]
        texts = ann.merge(df[["id", "clean_text"]], on="id", how="left")
        urg = UrgencyModel().fit(texts["clean_text"].fillna(""), texts["urgency"])
        res = urg.predict(df["clean_text"])
        df["urgency"] = [r.level for r in res]
        df["urgency_reasons"] = ["; ".join(r.reasons) for r in res]
    return df


@task(name="cluster-topics")
def cluster_topics(df: pd.DataFrame) -> pd.DataFrame:
    from src.cluster import TopicClusterer

    clusterer = TopicClusterer(min_topic_size=max(10, len(df) // 100))
    topics = clusterer.fit_transform(df["clean_text"], df=df, n_examples=3)
    df["topic_id"] = clusterer.topic_assignments
    label_map = {t.topic_id: t.label for t in topics}
    df["topic_label"] = [label_map.get(t, "Non classé")
                         for t in clusterer.topic_assignments]
    return df


@task(name="compute-priorities")
def compute_priorities(df: pd.DataFrame) -> pd.DataFrame:
    from src.priority import compute_theme_priorities
    if "urgency" not in df.columns:
        # Même repli que app.py : urgence par règles seules
        from src.urgency import rule_based_score, score_to_level
        scores = [rule_based_score(t) for t in df["clean_text"]]
        df["urgency"] = [score_to_level(s) for s, _ in scores]
    return compute_theme_priorities(df)


@task(name="export-results")
def export_results(df: pd.DataFrame, prio: pd.DataFrame) -> dict:
    from src.export import export_excel
    out = export_excel(df, Path("data/processed/complaintiq_results.xlsx"),
                       priority_df=prio)
    return {"excel": str(out), "n_rows": len(df)}


@flow(name="complaintiq-pipeline", log_prints=True)
def complaintiq_pipeline(input_path: str | None = None,
                         n_sample: int = 8000,
                         label_col: str = "issue") -> dict:
    df = load_data(input_path, n_sample)
    df = validate_raw_task(df)
    df = preprocess_task(df)
    df = train_models(df, label_col)
    df = cluster_topics(df)
    prio = compute_priorities(df)
    result = export_results(df, prio)
    result["n_themes"] = int(prio["topic_id"].nunique()) if not prio.empty else 0
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="CSV/Excel/JSON source")
    ap.add_argument("--sample", type=int, default=8000)
    ap.add_argument("--label-col", default="issue")
    args = ap.parse_args()
    result = complaintiq_pipeline(args.input, args.sample, args.label_col)
    print("Pipeline terminé :", result)


if __name__ == "__main__":
    main()

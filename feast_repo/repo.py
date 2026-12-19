"""Feature store Feast — ComplaintIQ.

Caractéristiques partagées entre entraînement et serving :
agrégats par produit (volume de réclamations, urgence moyenne) calculés
sur une fenêtre glissante. Permet de servir des features online à
l'API et de garantir la même définition train/serve.

Usage :
    cd feast_repo && feast apply
    python feast_repo/repo.py          # materialize + test get_online_features
"""

from datetime import timedelta
from pathlib import Path

import pandas as pd
from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64
from feast.value_type import ValueType

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ entités
product = Entity(name="product", join_keys=["product"], value_type=ValueType.STRING)

# ------------------------------------------------------- source de features
# Agrégat : stats par produit sur les dernières 30 jours glissantes.
# En production, ce parquet serait produit par un job batch (Prefect).
FEATURES_PATH = DATA_DIR / "product_features.parquet"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construit le dataset de features à partir des réclamations traitées.

    Attendu : colonnes product, urgency (low/medium/high), date.
    Retourne : product, event_timestamp, complaint_count_30d, urgency_mean_30d.
    """
    urg_map = {"low": 1.0, "medium": 2.0, "high": 4.0}
    work = df.copy()
    work["urgency_w"] = work["urgency"].map(urg_map).fillna(2.0)
    work["date"] = pd.to_datetime(work["date"], errors="coerce")

    rows = []
    ref = work["date"].max()
    for prod, g in work.groupby("product"):
        window = g[(g["date"] >= ref - timedelta(days=30))]
        rows.append({
            "product": prod,
            "event_timestamp": ref,
            "complaint_count_30d": len(window),
            "urgency_mean_30d": float(window["urgency_w"].mean()) if len(window) else 0.0,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- views
product_features_source = FileSource(
    path=str(FEATURES_PATH),
    timestamp_field="event_timestamp",
)

product_features = FeatureView(
    name="product_complaint_stats",
    entities=[product],
    ttl=None,  # stats agrégées rafraîchies par job batch ; pas d'expiration online
    schema=[
        Field(name="complaint_count_30d", dtype=Int64),
        Field(name="urgency_mean_30d", dtype=Float32),
    ],
    source=product_features_source,
)


def get_historical_features(entity_df: pd.DataFrame) -> pd.DataFrame:
    """Features offline pour l'entraînement (point-in-time correct)."""
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(Path(__file__).parent))
    return store.get_historical_features(
        entity_df=entity_df, features=[
            "product_complaint_stats:complaint_count_30d",
            "product_complaint_stats:urgency_mean_30d",
        ]).to_df()


def get_online_features(products: list[str]) -> pd.DataFrame:
    """Features online pour le serving temps réel (API)."""
    from feast import FeatureStore

    store = FeatureStore(repo_path=str(Path(__file__).parent))
    entity_df = pd.DataFrame({"product": products})
    return store.get_online_features(
        features=[
            "product_complaint_stats:complaint_count_30d",
            "product_complaint_stats:urgency_mean_30d",
        ],
        entity_rows=entity_df.to_dict(orient="records"),
    ).to_df()


if __name__ == "__main__":
    # Démo : génère des features synthétiques si le parquet n'existe pas
    if not FEATURES_PATH.exists():
        demo = pd.DataFrame({
            "product": ["Credit card", "Mortgage", "Checking or savings account"] * 10,
            "urgency": ["high", "medium", "low"] * 10,
            "date": pd.date_range("2025-11-01", periods=30, freq="D"),
        })
        build_features(demo).to_parquet(FEATURES_PATH, index=False)
        print(f"Features démo écrites : {FEATURES_PATH}")
    print("Lancez : feast -c feast_repo apply && feast -c feast_repo materialize")

"""Score de priorité par thème : fréquence × urgence moyenne × tendance.

Tendance = part de réclamations des 3 derniers mois vs 3 mois précédents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

URGENCY_WEIGHT = {"low": 1.0, "medium": 2.0, "high": 4.0}
TREND_WINDOW_MONTHS = 3
MIN_TREND_SHARE = 0.05  # sous ce seuil de volume, tendance fixée à 1.0 (neutre)


@dataclass
class ThemePriority:
    """Priorité calculée pour un thème."""

    topic_id: int
    label: str
    priority_score: float
    frequency: int
    mean_urgency: float
    trend_ratio: float  # >1 = en hausse, <1 = en baisse
    components: dict


def _trend_ratio(dates: pd.Series, ref_date: pd.Timestamp | None = None) -> float:
    """Ratio volume récent / volume précédent sur fenêtres de 3 mois."""
    ref = ref_date or pd.Timestamp.now()
    recent_start = ref - pd.DateOffset(months=TREND_WINDOW_MONTHS)
    prev_start = ref - pd.DateOffset(months=2 * TREND_WINDOW_MONTHS)
    valid = dates.dropna()
    if valid.empty:
        return 1.0
    recent = ((valid >= recent_start) & (valid < ref)).sum()
    prev = ((valid >= prev_start) & (valid < recent_start)).sum()
    # Lissage : +1 pour éviter division par zéro et surestimer les petits volumes
    return float((recent + 1) / (prev + 1))


def compute_theme_priorities(df: pd.DataFrame, topic_col: str = "topic_id",
                             urgency_col: str = "urgency",
                             date_col: str = "date") -> pd.DataFrame:
    """Calcule le score de priorité pour chaque thème.

    score = fréquence_normalisée × urgence_moyenne_normalisée × tendance
    (tendance bornée entre 0.5 et 2.0 pour éviter les extrêmes).

    Args:
        df: DataFrame avec colonnes topic_id, urgency (low/medium/high), date.
        topic_col/urgency_col/date_col: noms de colonnes.

    Returns:
        DataFrame trié par priorité décroissante.
    """
    if topic_col not in df.columns:
        raise ValueError(f"Colonne '{topic_col}' absente : lancez d'abord le clustering.")

    work = df.copy()
    work["urgency_w"] = work[urgency_col].map(URGENCY_WEIGHT).fillna(2.0)
    work["date"] = pd.to_datetime(work[date_col], errors="coerce")

    ref = work["date"].max() if work["date"].notna().any() else pd.Timestamp.now()

    rows = []
    for tid, g in work.groupby(topic_col):
        freq = len(g)
        mean_urg = float(g["urgency_w"].mean())
        trend = _trend_ratio(g["date"], ref)
        trend_bounded = float(np.clip(trend, 0.5, 2.0))
        # Normalisation : fréquence ramenée à [0,1] sur le plus gros thème
        rows.append({
            "topic_id": tid,
            "frequency": freq,
            "mean_urgency_w": mean_urg,
            "trend_ratio": trend,
            "trend_bounded": trend_bounded,
        })

    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["freq_norm"] = res["frequency"] / res["frequency"].max()
    urg_min, urg_max = res["mean_urgency_w"].min(), res["mean_urgency_w"].max()
    res["urg_norm"] = ((res["mean_urgency_w"] - urg_min) / (urg_max - urg_min)
                       if urg_max > urg_min else 1.0)
    res["priority_score"] = (res["freq_norm"] * res["urg_norm"] * res["trend_bounded"])

    # Rattache le libellé du thème si présent
    if "topic_label" in work.columns:
        labels = work.groupby(topic_col)["topic_label"].first()
        res["label"] = res["topic_id"].map(labels)

    return res.sort_values("priority_score", ascending=False).reset_index(drop=True)


def to_theme_priorities(prio_df: pd.DataFrame) -> list[ThemePriority]:
    """Convertit le DataFrame en objets ThemePriority."""
    out = []
    for r in prio_df.itertuples():
        out.append(ThemePriority(
            topic_id=int(r.topic_id),
            label=str(getattr(r, "label", f"Thème {r.topic_id}")),
            priority_score=float(r.priority_score),
            frequency=int(r.frequency),
            mean_urgency=float(r.mean_urgency_w),
            trend_ratio=float(r.trend_ratio),
            components={
                "freq_norm": float(r.freq_norm),
                "urg_norm": float(r.urg_norm),
                "trend_bounded": float(r.trend_bounded),
            },
        ))
    return out

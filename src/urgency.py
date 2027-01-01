"""Détection d'urgence : classifieur scikit-learn + règles métier.

Les règles peuvent RELEVER le niveau (jamais l'abaisser) : mots-clés
(lawyer, fraud, cancel...), durées ("for X months"), montants élevés.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

SEED = 42
URGENCY_LEVELS = ["low", "medium", "high"]  # ordre croissant de sévérité

# Mots-clés pondérés : chaque match ajoute des points d'urgence.
KEYWORD_WEIGHTS = {
    "lawyer": 3, "attorney": 3, "sue": 3, "lawsuit": 3, "court": 2,
    "fraud": 3, "scam": 3, "stolen": 3, "theft": 3, "hacked": 2,
    "cancel": 1, "cancellation": 1, "cancelled": 1, "closed account": 2,
    "deceased": 3, "death": 3, "bankruptcy": 3, "eviction": 2,
    "threat": 2, "harass": 2, "discriminat": 2,
    "immediately": 1, "urgent": 2, "asap": 1, "emergency": 2,
    "violat": 2, "illegal": 2,
}

DURATION_RE = re.compile(r"\b(?:for|since|over|past)\s+(\d{1,3})\s+(day|week|month|year)s?\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"\$\s?([\d,]+(?:\.\d{1,2})?)\b")

# Seuils de montée en urgence
HIGH_THRESHOLD = 3
MEDIUM_THRESHOLD = 1
DURATION_MONTHS_MEDIUM = 3
AMOUNT_HIGH = 10_000


@dataclass
class UrgencyResult:
    """Urgence prédite + explication traçable."""

    level: str
    score: float
    reasons: list[str] = field(default_factory=list)


def _extract_durations(text: str) -> tuple[int, list[str]]:
    """Somme les durées exprimées en mois (approximation week=0.25, year=12)."""
    mult = {"day": 1 / 30, "week": 1 / 4.3, "month": 1.0, "year": 12.0}
    total, reasons = 0.0, []
    for m in DURATION_RE.finditer(text):
        n, unit = int(m.group(1)), m.group(2).lower()
        total += n * mult[unit]
        reasons.append(f"durée mentionnée : {m.group(0)}")
    return total, reasons


def _extract_amounts(text: str) -> list[float]:
    return [float(m.group(1).replace(",", "")) for m in AMOUNT_RE.finditer(text)]


def rule_based_score(text: str) -> tuple[float, list[str]]:
    """Score d'urgence par règles. Retourne (score, raisons)."""
    t = text.lower()
    score, reasons = 0.0, []
    for kw, w in KEYWORD_WEIGHTS.items():
        if kw in t:
            score += w
            reasons.append(f"mot-clé « {kw} » (+{w})")
    months, dur_reasons = _extract_durations(t)
    score += min(months / 6, 3)  # 6 mois de problème ≈ +3
    reasons.extend(dur_reasons)
    amounts = _extract_amounts(t)
    if amounts and max(amounts) >= AMOUNT_HIGH:
        score += 2
        reasons.append(f"montant élevé : ${max(amounts):,.0f} (+2)")
    elif amounts and max(amounts) >= 1000:
        score += 1
        reasons.append(f"montant : ${max(amounts):,.0f} (+1)")
    return score, reasons


def score_to_level(score: float) -> str:
    """Convertit un score de règles en niveau low/medium/high."""
    if score >= HIGH_THRESHOLD:
        return "high"
    if score >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


class UrgencyModel:
    """Classifieur TF-IDF + régression logistique pour l'urgence.

    Entraîné sur la colonne ``urgency`` d'un fichier d'annotation
    (voir ``make_annotation_file``). À l'inférence, les règles peuvent
    relever le niveau prédit par le modèle.
    """

    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30_000,
                                     sublinear_tf=True, strip_accents="unicode")),
            ("clf", LogisticRegression(C=2.0, max_iter=1000,
                                      class_weight="balanced", random_state=SEED)),
        ])
        self.classes_: np.ndarray | None = None
        self.trained = False

    def fit(self, texts: list[str] | pd.Series, labels: list[str] | pd.Series) -> UrgencyModel:
        """Entraîne sur des labels 'high'/'medium'/'low'."""
        labels = [str(l).lower().strip() for l in labels]
        bad = set(labels) - set(URGENCY_LEVELS)
        if bad:
            raise ValueError(f"Labels d'urgence invalides : {bad}. Attendu : {URGENCY_LEVELS}")
        self.pipeline.fit(texts, labels)
        self.classes_ = self.pipeline.classes_
        self.trained = True
        return self

    def predict_proba(self, texts: list[str] | pd.Series) -> np.ndarray:
        if not self.trained:
            raise RuntimeError("Modèle non entraîné : appelez fit() ou chargez une sauvegarde.")
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: list[str] | pd.Series,
                apply_rules: bool = True) -> list[UrgencyResult]:
        """Prédit l'urgence par réclamation. Les règles ne font que monter."""
        proba = self.predict_proba(texts)
        idx = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        results: list[UrgencyResult] = []
        for i, c in zip(idx, conf):
            model_level = str(self.classes_[i])
            results.append(UrgencyResult(level=model_level, score=float(c)))

        if apply_rules:
            for res, text in zip(results, texts):
                rscore, reasons = rule_based_score(str(text))
                rule_level = score_to_level(rscore)
                if URGENCY_LEVELS.index(rule_level) > URGENCY_LEVELS.index(res.level):
                    res.level = rule_level
                    res.reasons = reasons
                    res.score = max(res.score, rscore / (HIGH_THRESHOLD + 1))
                elif reasons:
                    res.reasons = reasons
        return results

    def save(self, path: str) -> None:
        import joblib
        joblib.dump(self.pipeline, path)

    def load(self, path: str) -> UrgencyModel:
        import joblib
        self.pipeline = joblib.load(path)
        self.classes_ = self.pipeline.classes_
        self.trained = True
        return self


def make_annotation_file(df: pd.DataFrame, out_path: str,
                         n: int = 150, seed: int = SEED) -> pd.DataFrame:
    """Crée un fichier CSV d'annotation manuelle de l'urgence.

    Échantillonne ``n`` réclamations (stratifié par produit si possible) et
    ajoute une colonne ``urgency`` vide à remplir avec high/medium/low.
    Le champ ``issue`` n'est PAS inclus pour éviter le biais d'annotation.
    """
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    ann = sample[["id", "product", "date", "clean_text"]].copy()
    ann["urgency"] = ""
    ann["notes"] = ""
    ann.to_csv(out_path, index=False, encoding="utf-8-sig")
    return ann

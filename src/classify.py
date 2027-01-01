"""Catégorisation des réclamations : baseline TF-IDF + régression logistique,
puis DistilBERT fine-tuné (optionnel). Le champ ``issue`` n'est jamais utilisé
comme entrée du modèle — uniquement comme étiquette (train) ou référence (éval)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
CONFIDENCE_THRESHOLD = 0.6  # sous ce seuil → "à relire"


@dataclass
class Prediction:
    """Résultat de catégorisation pour une réclamation."""

    label: str
    confidence: float
    review: bool
    model: str  # "baseline" | "transformer"


def prepare_labels(df: pd.DataFrame, label_col: str = "issue", top_k: int = 12) -> pd.DataFrame:
    """Construit une colonne ``label`` à partir de ``issue`` (ou label_col).

    Les catégories trop rares sont regroupées dans "Other". Si la colonne est
    absente, une erreur claire est levée : l'utilisateur doit fournir des
    étiquettes (annotation manuelle ou issue CFPB).
    """
    if label_col not in df.columns:
        raise ValueError(
            f"Colonne '{label_col}' absente : impossible de catégoriser sans étiquettes. "
            "Utilisez un export CFPB (colonne 'Issue') ou annotez manuellement."
        )
    out = df.copy()
    out["label"] = out[label_col].fillna("Unknown").astype(str).str.strip()
    out.loc[out["label"] == "", "label"] = "Unknown"
    counts = out["label"].value_counts()
    keep = set(counts[counts >= max(5, len(out) * 0.005)].index[:top_k])
    out["label"] = out["label"].where(out["label"].isin(keep), "Other")
    return out


class BaselineClassifier:
    """TF-IDF (1-2 grammes) + régression logistique multiclasse."""

    def __init__(self, C: float = 4.0, max_features: int = 50_000):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), max_features=max_features,
                sublinear_tf=True, strip_accents="unicode",
            )),
            ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced",
                                      random_state=SEED)),
        ])
        self.classes_: np.ndarray | None = None

    def fit(self, texts: list[str] | pd.Series, labels: list[str] | pd.Series) -> BaselineClassifier:
        self.pipeline.fit(texts, labels)
        self.classes_ = self.pipeline.classes_
        return self

    def predict_proba(self, texts: list[str] | pd.Series) -> np.ndarray:
        return self.pipeline.predict_proba(texts)

    def predict(self, texts: list[str] | pd.Series,
                threshold: float = CONFIDENCE_THRESHOLD) -> list[Prediction]:
        proba = self.predict_proba(texts)
        idx = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        return [
            Prediction(label=str(self.classes_[i]), confidence=float(c),
                       review=bool(c < threshold), model="baseline")
            for i, c in zip(idx, conf)
        ]


class TransformerClassifier:
    """DistilBERT fine-tuné pour la catégorisation (chargement lazy).

    Nécessite torch + transformers + un GPU de préférence. Si les dépendances
    ou le modèle sont indisponibles, ``available()`` retourne False et l'app
    doit retomber sur le baseline.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 max_length: int = 256, epochs: int = 3, batch_size: int = 16):
        self.model_name = model_name
        self.max_length = max_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.tokenizer = None
        self.id2label: dict[int, str] = {}
        self.label2id: dict[str, int] = {}

    @staticmethod
    def available() -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def fit(self, texts: list[str] | pd.Series, labels: list[str] | pd.Series,
            eval_split: float = 0.1) -> TransformerClassifier:
        import torch
        from torch.optim import AdamW
        from torch.utils.data import DataLoader, Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        texts = list(texts)
        labels = list(labels)
        classes = sorted(set(labels))
        self.label2id = {c: i for i, c in enumerate(classes)}
        self.id2label = {i: c for c, i in self.label2id.items()}

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=len(classes), id2label=self.id2label,
            label2id=self.label2id,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)

        class ComplaintsDataset(Dataset):
            def __init__(self, texts, labels):
                self.texts, self.labels = texts, labels

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, i):
                enc = self.tokenizer(self.texts[i], truncation=True,
                                     max_length=self.max_length, padding="max_length")
                return {
                    "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
                    "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
                    "labels": torch.tensor(self.labels[i], dtype=torch.long),
                }

        train_texts, val_texts, train_y, val_y = train_test_split(
            texts, [self.label2id[l] for l in labels],
            test_size=eval_split, random_state=SEED, stratify=[self.label2id[l] for l in labels],
        )
        train_loader = DataLoader(ComplaintsDataset(train_texts, train_y),
                                  batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(ComplaintsDataset(val_texts, val_y),
                                batch_size=self.batch_size)

        opt = AdamW(self.model.parameters(), lr=2e-5, weight_decay=0.01)
        total_steps = len(train_loader) * self.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

        self.model.train()
        for _ in range(self.epochs):
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                opt.step()
                sched.step()
                opt.zero_grad()
            self._eval_loss(val_loader, device)
        self.model.eval()
        return self

    def _eval_loss(self, loader, device) -> float:
        import torch

        total, n = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                total += self.model(**batch).loss.item() * len(batch["labels"])
                n += len(batch["labels"])
        return total / max(n, 1)

    def predict_proba(self, texts: list[str] | pd.Series, batch_size: int = 32) -> np.ndarray:
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Modèle non entraîné : appelez fit() ou load() d'abord.")
        device = next(self.model.parameters()).device
        probs = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                     padding=True, return_tensors="pt").to(device)
                logits = self.model(**enc).logits
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, texts: list[str] | pd.Series,
                threshold: float = CONFIDENCE_THRESHOLD) -> list[Prediction]:
        proba = self.predict_proba(texts)
        idx = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        return [
            Prediction(label=self.id2label[int(i)], confidence=float(c),
                       review=bool(c < threshold), model="transformer")
            for i, c in zip(idx, conf)
        ]

    def save(self, path: str | Path) -> None:
        """Sauvegarde modèle + tokenizer + mappings."""
        if self.model is None:
            raise RuntimeError("Rien à sauvegarder : modèle non entraîné.")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        pd.Series({"label2id": self.label2id, "id2label": self.id2label}).to_json(
            path / "label_map.json")

    def load(self, path: str | Path) -> TransformerClassifier:
        """Charge un modèle fine-tuné sauvegardé par ``save``."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        mapping = pd.read_json(path / "label_map.json", typ="series")
        self.label2id = mapping["label2id"]
        self.id2label = {int(k): v for k, v in mapping["id2label"].items()}
        return self


def evaluate_classifier(y_true: list[str], y_pred: list[str],
                        probs: np.ndarray | None = None) -> dict:
    """Métriques de catégorisation : précision, rappel, F1 macro, log-loss."""
    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    metrics = {
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "labels": sorted(set(y_true) | set(y_pred)),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0),
    }
    if probs is not None and len(probs):
        try:
            metrics["log_loss"] = float(log_loss(y_true, probs, labels=sorted(set(y_true))))
        except ValueError:
            pass
    return metrics

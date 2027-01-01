"""Clustering thématique : embeddings sentence-transformers + BERTopic.

Regroupe les réclamations en thèmes et extrait des exemples représentatifs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SEED = 42
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class Topic:
    """Un thème de réclamations récurrentes."""

    topic_id: int
    label: str
    keywords: list[str]
    size: int
    examples: list[dict] = field(default_factory=list)  # {id, text, score}


def _shorten(text: str, max_chars: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


class TopicClusterer:
    """Wrapper BERTopic avec repli sur KMeans si BERTopic est indisponible."""

    def __init__(self, n_topics: int | None = None, min_topic_size: int = 15,
                 embedding_model: str = EMBEDDING_MODEL, seed: int = SEED):
        self.n_topics = n_topics
        self.min_topic_size = min_topic_size
        self.embedding_model = embedding_model
        self.seed = seed
        self.topics_: list[Topic] = []
        self.topic_assignments: np.ndarray | None = None
        self._bertopic = None
        self._fallback_labels: np.ndarray | None = None

    # ------------------------- BERTopic -------------------------

    def _build_bertopic(self):
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sentence_transformers import SentenceTransformer
        from umap import UMAP

        embeddings_model = SentenceTransformer(self.embedding_model)
        umap = UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                    metric="cosine", random_state=self.seed)
        hdbscan = HDBSCAN(min_cluster_size=self.min_topic_size,
                          metric="euclidean", cluster_selection_method="eom")
        return BERTopic(
            embedding_model=embeddings_model,
            umap_model=umap,
            hdbscan_model=hdbscan,
            language="multilingual",
            calculate_probabilities=True,
            verbose=False,
        )

    def fit_transform(self, texts: list[str] | pd.Series,
                      df: pd.DataFrame | None = None,
                      n_examples: int = 3) -> list[Topic]:
        """Clusterise les textes et retourne la liste des thèmes.

        Args:
            texts: Textes nettoyés (clean_text).
            df: DataFrame aligné avec ``texts`` (colonnes id, clean_text...).
            n_examples: Nombre d'exemples par thème.

        Returns:
            Liste de ``Topic`` triée par taille décroissante.
        """
        texts = [str(t) for t in texts]
        try:
            self._bertopic = self._build_bertopic()
            topics, probs = self._bertopic.fit_transform(texts)
            self.topic_assignments = np.array(topics)
            self.topics_ = self._topics_from_bertopic(texts, df, n_examples, probs)
        except Exception:
            # Repli : KMeans sur embeddings sentence-transformers.
            log.exception("BERTopic indisponible, repli KMeans")
            self.topics_ = self._fallback_cluster(texts, df, n_examples)
        return self.topics_

    def _topics_from_bertopic(self, texts, df, n_examples, probs) -> list[Topic]:
        topic_info = self._bertopic.get_topic_info()
        topics_out: list[Topic] = []
        for row in topic_info.itertuples():
            tid = int(row.Topic)
            if tid == -1:
                label = "Non classé"
            else:
                words = self._bertopic.get_topic(tid)
                label = " / ".join(w for w, _ in (words or [])[:5]) or f"Thème {tid}"
            mask = self.topic_assignments == tid
            examples = self._pick_examples(texts, df, mask, probs, n_examples)
            topics_out.append(Topic(
                topic_id=tid,
                label=label if tid != -1 else "Non classé",
                keywords=[w for w, _ in (self._bertopic.get_topic(tid) or [])][:10],
                size=int(mask.sum()),
                examples=examples,
            ))
        return sorted(topics_out, key=lambda t: t.size, reverse=True)

    def _pick_examples(self, texts, df, mask, probs, n) -> list[dict]:
        idxs = np.where(mask)[0]
        if probs is not None and len(idxs):
            # Exemples les plus représentatifs = probabilité la plus haute
            order = idxs[np.argsort(-probs[idxs])][:n]
        else:
            order = idxs[:n]
        out = []
        for i in order:
            row = df.iloc[i] if df is not None else None
            out.append({
                "id": getattr(row, "id", f"row-{i}"),
                "text": texts[i],
            })
        return out

    def _fallback_cluster(self, texts, df, n_examples) -> list[Topic]:
        """KMeans + TF-IDF keywords si BERTopic/UMAP indisponible."""
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2),
                              sublinear_tf=True, strip_accents="unicode")
        X = vec.fit_transform(texts)
        k = min(self.n_topics or max(5, len(texts) // 200), max(2, len(set(texts))))
        labels = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit_predict(X)
        self.topic_assignments = labels
        terms = np.array(vec.get_feature_names_out())

        topics_out = []
        for c in range(k):
            mask = labels == c
            if not mask.any():
                continue
            centroid = X[mask].mean(axis=0).A1
            top_idx = centroid.argsort()[::-1][:10]
            keywords = terms[top_idx].tolist()
            topics_out.append(Topic(
                topic_id=c,
                label=" / ".join(keywords[:5]),
                keywords=keywords,
                size=int(mask.sum()),
                examples=self._pick_examples(texts, df, mask, None, n_examples),
            ))
        return sorted(topics_out, key=lambda t: t.size, reverse=True)

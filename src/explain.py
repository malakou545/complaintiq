"""Explication des prédictions de catégorie.

Pour un pipeline sklearn ``TF-IDF + régression logistique``, calcule la
contribution de chaque terme au score de la classe prédite
(``x_j * coef_[classe, j]``) et retourne les mots les plus déterminants.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

TOP_WORDS_DEFAULT = 8


def _steps(pipeline: Any) -> dict:
    steps = getattr(pipeline, "named_steps", None)
    return dict(steps) if steps is not None else {}


def explain_text(pipeline: Any, text: str, top_n: int = TOP_WORDS_DEFAULT) -> dict:
    """Explique la prédiction de catégorie pour ``text``.

    Retourne ``{"top_words": [{"word", "weight"}], "predicted": label|None}``.
    ``weight`` est la contribution (tf-idf × coefficient) — positif = pousse
    vers la classe prédite. Retourne des listes vides si le pipeline n'est
    pas un TF-IDF + logreg sklearn (ex. transformer).
    """
    out = {"top_words": [], "predicted": None}
    if pipeline is None or not text:
        return out

    steps = _steps(pipeline)
    tfidf, clf = steps.get("tfidf"), steps.get("clf")
    if tfidf is None or clf is None or not hasattr(clf, "coef_"):
        return out

    try:
        proba = pipeline.predict_proba([text])[0]
        pred_idx = int(proba.argmax())
        classes = list(getattr(pipeline, "classes_", clf.classes_))
        out["predicted"] = str(classes[pred_idx])

        vec = tfidf.transform([text]).toarray().ravel()
        coef_all = clf.coef_
        if coef_all.shape[0] == 1 and len(classes) == 2:
            # binaire : une seule direction (classes_[1] vs classes_[0])
            coef = coef_all[0] if pred_idx == 1 else -coef_all[0]
        else:
            coef = coef_all[pred_idx]
        contrib = vec * coef

        feature_names = list(tfidf.get_feature_names_out())
        order = sorted(range(len(contrib)), key=lambda i: contrib[i], reverse=True)
        seen: set[str] = set()
        for i in order:
            w = float(contrib[i])
            if w <= 0 or len(out["top_words"]) >= top_n:
                break
            word = feature_names[i]
            if word in seen:
                continue
            seen.add(word)
            out["top_words"].append({"word": word, "weight": round(w, 4)})
    except Exception:
        log.exception("explication impossible pour ce pipeline")
    return out

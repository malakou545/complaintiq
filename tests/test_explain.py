"""Tests de l'explication des prédictions (mots TF-IDF déterminants)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classify import BaselineClassifier  # noqa: E402
from src.explain import explain_text  # noqa: E402


def _fitted_pipeline():
    texts = (["remboursement facture erreur banque"] * 8
             + ["livraison retardée colis perdu transport"] * 8)
    labels = ["facturation"] * 8 + ["livraison"] * 8
    return BaselineClassifier(max_features=500).fit(
        texts, labels).pipeline


def test_explain_top_words():
    pipe = _fitted_pipeline()
    out = explain_text(pipe, "erreur de facturation sur ma facture")
    assert out["top_words"], "aucun mot explicatif retourné"
    words = [w["word"] for w in out["top_words"]]
    assert all("word" in w and "weight" in w for w in out["top_words"])
    # les termes de facturation doivent dominer
    assert any("factur" in w or "rembours" in w or "banque" in w
               or "erreur" in w for w in words)


def test_explain_empty_and_none():
    assert explain_text(None, "texte") == {"top_words": [], "predicted": None}
    pipe = _fitted_pipeline()
    out = explain_text(pipe, "")
    assert out["top_words"] == []


def test_explain_unknown_pipeline():
    class Fake:
        pass
    assert explain_text(Fake(), "texte") == {"top_words": [], "predicted": None}

"""Tests d'anonymisation française : plancher regex garanti même sans
Presidio/spaCy (cas CI et image Docker sans modèle)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import anonymize_text


def test_french_email_phone_masked():
    out, detected = anonymize_text(
        "Je suis Marie, joignable au 06 12 34 56 78 "
        "ou marie.dupont@example.fr pour ma commande.")
    assert "marie.dupont@example.fr" not in out
    assert "06 12 34 56 78" not in out
    assert "EMAIL_ADDRESS" in detected and "PHONE_NUMBER" in detected


def test_french_nir_masked():
    out, detected = anonymize_text(
        "Mon numéro de sécu est le 1 84 10 75 312 456 82, merci.")
    assert "184107531245682" not in out.replace(" ", "")
    assert "FR_NIR" in detected


def test_french_honorific_name_masked():
    out, detected = anonymize_text(
        "M. Bernard Lefebvre signale un prélèvement abusif.")
    assert "Bernard Lefebvre" not in out
    assert "FR_PERSON" in detected


def test_no_pii_text_unchanged():
    text = "Ma commande n'arrive pas depuis deux semaines."
    out, detected = anonymize_text(text)
    assert out == text
    assert detected == []


def test_credit_card_masked():
    out, _ = anonymize_text("Ma carte 4111 1111 1111 1111 a été débitée.")
    assert "4111 1111 1111 1111" not in out


def test_presidio_engine_masks_bare_name():
    """Avec le vrai moteur Presidio + modèle spaCy français, un nom propre
    SANS civilité (« Marie Dupont ») doit être masqué par le NER."""
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("presidio_anonymizer")
    try:
        import spacy
        spacy.load("fr_core_news_md")
    except (OSError, ImportError):
        pytest.skip("modèle spaCy fr_core_news_md non installé")
    from src.preprocess import _get_anonymizer
    analyzer, anonymizer = _get_anonymizer()
    assert analyzer is not None, "Presidio n'a pas démarré"
    out, detected = anonymize_text(
        "Mon nom est Marie Dupont et je conteste ce prélèvement.",
        analyzer, anonymizer)
    assert "Marie Dupont" not in out
    assert "PERSON" in detected

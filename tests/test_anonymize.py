"""Tests d'anonymisation française : plancher regex garanti même sans
Presidio/spaCy (cas CI et image Docker sans modèle)."""

import sys
from pathlib import Path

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

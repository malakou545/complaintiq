"""Prétraitement : nettoyage du texte et masquage des données personnelles (PII)."""

from __future__ import annotations

import logging
import re
import unicodedata

import pandas as pd

log = logging.getLogger(__name__)

# Regex de secours si Presidio n'est pas disponible (e-mails, téléphones, IBAN, cartes).
_FALLBACK_PATTERNS = {
    "EMAIL_ADDRESS": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "PHONE_NUMBER": r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)",
    "CREDIT_CARD": r"\b(?:\d[ -]*?){13,16}\b",
    "IBAN_CODE": r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b",
}


def _get_anonymizer():
    """Construit un anonymizer Presidio avec entities par défaut + regex fallback."""
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_anonymizer import AnonymizerEngine

        analyzer = AnalyzerEngine()
        for entity, pattern in _FALLBACK_PATTERNS.items():
            recognizer = PatternRecognizer(
                supported_entity=entity,
                patterns=[Pattern(name=entity.lower(), regex=pattern, score=0.5)],
            )
            analyzer.registry.add_recognizer(recognizer)
        return analyzer, AnonymizerEngine()
    except Exception:
        log.exception("Presidio indisponible, anonymisation désactivée")
        return None, None


def normalize_text(text: str) -> str:
    """Normalise un texte : NFKC, minuscules, espaces compressés, ponctuation conservée."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def anonymize_text(text: str, analyzer=None, anonymizer=None) -> tuple[str, list[str]]:
    """Masque les données personnelles (noms, e-mails, téléphones, IBAN, cartes).

    Returns:
        Tuple (texte anonymisé, liste des types d'entités détectées).
    """
    if analyzer is None or anonymizer is None:
        analyzer, anonymizer = _get_anonymizer()

    text = normalize_text(text)
    if analyzer is None:
        # Mode dégradé : regex simples uniquement.
        detected = []
        for entity, pattern in _FALLBACK_PATTERNS.items():
            if re.search(pattern, text):
                detected.append(entity)
                text = re.sub(pattern, f"<{entity.lower()}>", text)
        return text, detected

    try:
        results = analyzer.analyze(text=text, language="en", score_threshold=0.4)
        if not results:
            return text, []
        anonymized = anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators={"DEFAULT": {"type": "replace", "new_value": "<REDACTED>"}},
        )
        return anonymized.text, sorted({r.entity_type for r in results})
    except Exception:
        log.exception("anonymisation impossible sur un texte")
        return text, []


def preprocess(df: pd.DataFrame, anonymize: bool = True, batch_size: int = 500) -> pd.DataFrame:
    """Nettoie et anonymise un DataFrame de réclamations.

    Ajoute les colonnes ``clean_text`` et ``pii_types``. Le texte original est
    conservé dans ``text`` pour traçabilité, mais ``clean_text`` est la seule
    entrée autorisée pour l'analyse et les appels LLM.

    Args:
        df: DataFrame issu de ``loader.load_complaints``.
        anonymize: Si False, saute le masquage PII (déconseillé avant LLM).
        batch_size: Taille des lots pour l'anonymisation (mémoire).

    Returns:
        DataFrame enrichi, index préservé.
    """
    out = df.copy()
    out["clean_text"] = ""
    out["pii_types"] = [[] for _ in range(len(out))]

    analyzer, anonymizer = _get_anonymizer() if anonymize else (None, None)

    texts = out["text"].astype(str).tolist()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for i, t in enumerate(batch):
            idx = start + i
            clean = normalize_text(t)
            if anonymize:
                clean, pii = anonymize_text(clean, analyzer, anonymizer)
                out.iat[idx, out.columns.get_loc("pii_types")] = pii
            out.iat[idx, out.columns.get_loc("clean_text")] = clean
    return out

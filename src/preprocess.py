"""Prétraitement : nettoyage du texte et masquage des données personnelles (PII)."""

from __future__ import annotations

import logging
import re
import unicodedata

import pandas as pd

log = logging.getLogger(__name__)

# Regex de secours si Presidio n'est pas disponible (e-mails, téléphones,
# IBAN, cartes, NIR français, civilité + nom). Appliquées aussi APRÈS
# Presidio pour garantir un plancher de masquage.
_FALLBACK_PATTERNS = {
    "EMAIL_ADDRESS": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    # NIR / numéro de sécurité sociale français : 15 chiffres (espaces
    # tolérés). Placé avant PHONE/CREDIT_CARD qui matcheraient aussi.
    "FR_NIR": r"\b(?:\d[\s-]?){15}\b",
    "PHONE_NUMBER": r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)",
    "CREDIT_CARD": r"\b(?:\d[ -]*?){13,16}\b",
    "IBAN_CODE": r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b",
    # Civilité + nom propre français : « M. Dupont », « Madame Marie Curie »…
    "FR_PERSON": (
        r"\b(?:M|Mme|Mlle|Monsieur|Madame)\.?\s+"
        r"[A-ZÀ-Þ][a-zà-ÿ'’-]+(?:[ -][A-ZÀ-Þ][a-zà-ÿ'’-]+){0,3}"
    ),
}

# Modèles spaCy essayés pour le NER Presidio, dans l'ordre de préférence.
# Le mapping langue → modèle est passé explicitement à NlpEngineProvider :
# Presidio ne devine pas le modèle à partir de la langue.
_PRESIDIO_MODELS = (
    ("fr", "fr_core_news_md"),
    ("en", "en_core_web_lg"),
    ("en", "en_core_web_sm"),
)


def _get_anonymizer():
    """Construit un anonymizer Presidio (fr de préférence) + regex fallback."""
    try:
        from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine

        analyzer, lang = None, None
        for candidate_lang, model_name in _PRESIDIO_MODELS:
            try:
                provider = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": candidate_lang,
                                "model_name": model_name}],
                })
                analyzer = AnalyzerEngine(
                    supported_languages=[candidate_lang],
                    nlp_engine=provider.create_engine())
                lang = candidate_lang
                break
            except Exception:
                log.exception(
                    "Presidio indisponible (langue '%s', modèle '%s')",
                    candidate_lang, model_name)
        if analyzer is None:
            return None, None
        analyzer._ciq_language = lang
        for entity, pattern in _FALLBACK_PATTERNS.items():
            recognizer = PatternRecognizer(
                supported_entity=entity,
                patterns=[Pattern(name=entity.lower(), regex=pattern, score=0.5)],
                supported_language=lang,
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
    detected: list[str] = []

    if analyzer is not None:
        lang = getattr(analyzer, "_ciq_language", "en")
        try:
            from presidio_anonymizer.entities.engine.operator_config import (
                OperatorConfig,
            )
            results = analyzer.analyze(
                text=text, language=lang, score_threshold=0.4)
            if results:
                anonymized = anonymizer.anonymize(
                    text=text,
                    analyzer_results=results,
                    operators={"DEFAULT": OperatorConfig(
                        "replace", {"new_value": "<REDACTED>"})},
                )
                text = anonymized.text
                detected = sorted({r.entity_type for r in results})
        except Exception:
            log.exception("anonymisation Presidio impossible sur un texte")

    # Plancher regex : garantit le masquage des formats sensibles
    # (e-mail, téléphone, NIR, carte, IBAN, civilité+nom) même si le NER
    # Presidio est absent, échoue ou ne couvre pas le français.
    for entity, pattern in _FALLBACK_PATTERNS.items():
        if re.search(pattern, text):
            detected.append(entity)
            text = re.sub(pattern, f"<{entity.lower()}>", text)
    return text, sorted(set(detected))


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

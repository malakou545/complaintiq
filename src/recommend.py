"""Recommandations LLM (Claude) par thème prioritaire.

Un appel API par thème. Prompt strict : n'utiliser QUE les réclamations
fournies, ne rien inventer. Sortie JSON validée par Pydantic ; les ids cités
sont vérifiés contre les réclamations sources.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

MAX_EXAMPLES_PER_CALL = 12
MAX_CHARS_PER_COMPLAINT = 1200
DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")


class Recommendation(BaseModel):
    """Recommandation structurée pour un thème."""

    summary: str = Field(description="Résumé du problème récurrent (2-3 phrases).")
    probable_cause: str = Field(description="Cause probable, déduite uniquement des plaintes.")
    proposed_action: str = Field(description="Action concrète proposée.")
    source_ids: list[str] = Field(description="Ids des réclamations utilisées comme sources.")


@dataclass
class ThemeReport:
    """Recommandation enrichie pour un thème."""

    topic_id: int
    label: str
    priority_score: float
    recommendation: Recommendation | None
    complaints_used: int
    error: str | None = None
    raw_response: str = ""


def _client():
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY manquante. Copiez .env.example vers .env et renseignez la clé."
        )
    return anthropic.Anthropic(api_key=api_key)


def build_prompt(theme_label: str, keywords: list[str], complaints: list[dict]) -> str:
    """Construit le prompt strict pour un thème.

    ``complaints`` : liste de {"id": ..., "text": ...} — texte DÉJÀ anonymisé.
    """
    blocks = []
    for c in complaints[:MAX_EXAMPLES_PER_CALL]:
        text = str(c["text"])[:MAX_CHARS_PER_COMPLAINT]
        blocks.append(f"[{c['id']}] {text}")
    complaints_text = "\n\n".join(blocks)

    return f"""Tu es un analyste qualité client. À partir UNIQUEMENT des réclamations ci-dessous,
produis une recommandation structurée.

Règles STRICTES :
- N'utilise QUE les réclamations fournies. N'invente aucun fait, chiffre ou citation.
- Si l'information est insuffisante, dis-le dans le champ concerné.
- source_ids : liste les ids [XXX-XXXXX] des réclamations réellement exploitées (2 à {min(len(complaints), MAX_EXAMPLES_PER_CALL)} ids).

Thème : {theme_label}
Mots-clés du thème : {", ".join(keywords) if keywords else "n/a"}

Réclamations :
{complaints_text}

Réponds UNIQUEMENT avec un objet JSON au format :
{{"summary": "...", "probable_cause": "...", "proposed_action": "...", "source_ids": ["..."]}}"""


def parse_response(raw: str, valid_ids: set[str]) -> Recommendation:
    """Parse la réponse JSON du LLM et valide les ids sources."""
    # Tolère un éventuel bloc ```json ... ``` autour du JSON.
    text = raw.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.lower().startswith("json"):
            text = text[4:]
    data = json.loads(text)
    rec = Recommendation(**data)
    # Vérification : les ids cités doivent exister.
    rec.source_ids = [i for i in rec.source_ids if i in valid_ids]
    return rec


def recommend_for_theme(client, theme_label: str, keywords: list[str],
                        complaints: list[dict], model: str = DEFAULT_MODEL,
                        max_retries: int = 2) -> tuple[Recommendation | None, str]:
    """Appelle Claude pour un thème. Retourne (recommandation|None, réponse brute).

    Lève une exception claire si l'API est indisponible après les retries.
    """
    prompt = build_prompt(theme_label, keywords, complaints)
    last_err = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            valid_ids = {c["id"] for c in complaints}
            return parse_response(raw, valid_ids), raw
        except (json.JSONDecodeError, ValidationError) as exc:
            last_err = exc
            prompt += "\n\nIMPORTANT : réponds UNIQUEMENT avec le JSON demandé, sans texte autour."
        except Exception as exc:  # erreur API anthropic
            last_err = exc
            if attempt >= max_retries:
                raise RuntimeError(f"API Anthropic indisponible : {exc}") from exc
    raise RuntimeError(f"Réponse LLM invalide après retries : {last_err}")


def generate_recommendations(themes: list, df: pd.DataFrame | None = None,
                              topic_col: str = "topic_id",
                              top_n: int = 5,
                              model: str = DEFAULT_MODEL) -> list[ThemeReport]:
    """Génère une recommandation pour les ``top_n`` thèmes prioritaires.

    Args:
        themes: Liste de ThemePriority (priority.py) triée par score.
        df: DataFrame avec colonnes id, clean_text, topic_id (optionnel :
            les thèmes peuvent déjà contenir ``examples``).
        top_n: Nombre de thèmes traités (1 appel LLM chacun).

    Returns:
        Liste de ThemeReport. Les erreurs API sont capturées par thème.
    """
    client = _client()
    reports: list[ThemeReport] = []

    for theme in themes[:top_n]:
        report = ThemeReport(topic_id=theme.topic_id, label=theme.label,
                             priority_score=theme.priority_score,
                             recommendation=None, complaints_used=0)
        # Réclamations du thème : exemples du cluster ou filtre sur df.
        complaints = []
        if hasattr(theme, "examples") and theme.examples:
            complaints = [{"id": e["id"], "text": e["text"]} for e in theme.examples]
        elif df is not None and topic_col in df.columns:
            sub = df[df[topic_col] == theme.topic_id].head(MAX_EXAMPLES_PER_CALL)
            complaints = [{"id": r["id"], "text": r.get("clean_text", r.get("text", ""))}
                          for _, r in sub.iterrows()]

        if not complaints:
            report.error = "Aucune réclamation disponible pour ce thème."
            reports.append(report)
            continue

        report.complaints_used = len(complaints)
        try:
            rec, raw = recommend_for_theme(
                client, theme.label, getattr(theme, "keywords", []),
                complaints, model=model)
            report.recommendation = rec
            report.raw_response = raw
        except Exception as exc:
            report.error = str(exc)
        reports.append(report)
    return reports

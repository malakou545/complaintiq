"""Recommandations LLM par thème prioritaire.

Un appel API par thème. Prompt strict : n'utiliser QUE les réclamations
fournies, ne rien inventer. Sortie JSON validée par Pydantic ; les ids cités
sont vérifiés contre les réclamations sources.

Providers supportés (par ordre de priorité) :
- Anthropic (Claude) via ``ANTHROPIC_API_KEY``
- Groq (API compatible OpenAI) via ``GROQ_API_KEY`` — fallback sans dépendance
  supplémentaire (appels HTTP via ``requests``).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

log = logging.getLogger(__name__)

MAX_EXAMPLES_PER_CALL = 12
MAX_CHARS_PER_COMPLAINT = 1200
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def _provider() -> str:
    """Retourne 'anthropic' ou 'groq' selon la clé configurée."""
    for var, provider in (("ANTHROPIC_API_KEY", "anthropic"), ("GROQ_API_KEY", "groq")):
        key = os.getenv(var, "").strip()
        if key and "..." not in key and "xxx" not in key.lower():
            return provider
    raise RuntimeError(
        "Aucune clé LLM configurée. Renseignez ANTHROPIC_API_KEY ou GROQ_API_KEY dans .env."
    )


def _default_model() -> str:
    if _provider() == "groq":
        return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")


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


class _GroqResponse:
    """Réponse au format minimal attendu par recommend_for_theme."""

    def __init__(self, text: str):
        self.content = [type("Block", (), {"type": "text", "text": text})()]


class _GroqMessages:
    def __init__(self, api_key: str):
        self._api_key = api_key

    def create(self, model: str, max_tokens: int, messages: list[dict], **_):
        import requests

        resp = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": model, "messages": messages, "max_tokens": max_tokens,
                  "temperature": 0.2},
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
        return _GroqResponse(text)


class _GroqClient:
    """Shim compatible avec l'interface anthropic.Anthropic.messages.create."""

    def __init__(self, api_key: str):
        self.messages = _GroqMessages(api_key)


def _client():
    provider = _provider()
    if provider == "anthropic":
        import anthropic

        return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"].strip())
    return _GroqClient(os.environ["GROQ_API_KEY"].strip())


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
                        complaints: list[dict], model: str | None = None,
                        max_retries: int = 2) -> tuple[Recommendation | None, str]:
    """Appelle le LLM pour un thème. Retourne (recommandation|None, réponse brute).

    Lève une exception claire si l'API est indisponible après les retries.
    """
    model = model or _default_model()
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
                raise RuntimeError(f"API LLM ({_provider()}) indisponible : {exc}") from exc
    raise RuntimeError(f"Réponse LLM invalide après retries : {last_err}")


def generate_draft_reply(text: str, category: str | None = None,
                         urgency: str | None = None,
                         urgency_reasons: list[str] | None = None,
                         model: str | None = None) -> str:
    """Rédige un brouillon de réponse client à partir du texte DÉJÀ anonymisé.

    Retourne le corps du message (texte brut, pas de JSON). Lève
    ``RuntimeError`` si aucune clé LLM n'est configurée ou si l'API échoue.
    """
    client = _client()
    model = model or _default_model()
    reasons = "; ".join(urgency_reasons or []) or "n/a"
    prompt = f"""Tu es un agent du service client. Rédige une réponse à la réclamation ci-dessous.

Règles STRICTES :
- Réponds en français, ton professionnel et empathique, 3 à 6 phrases.
- Le texte est ANONYMISÉ : ne demande jamais de données personnelles et ne cite aucun nom.
- N'invente aucun fait (montant, délai, remboursement) absent de la réclamation.
- Propose des prochaines étapes concrètes.
- Réponds UNIQUEMENT avec le corps du message : pas de JSON, pas de titre, pas de guillemets.

Catégorie : {category or "inconnue"}
Niveau d'urgence : {urgency or "inconnue"}
Règles d'urgence déclenchées : {reasons}
Réclamation : {text[:MAX_CHARS_PER_COMPLAINT]}

Réponse :"""
    resp = client.messages.create(
        model=model, max_tokens=500,
        messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in resp.content
                   if getattr(b, "type", "") == "text").strip()


def generate_recommendations(themes: list, df: pd.DataFrame | None = None,
                              topic_col: str = "topic_id",
                              top_n: int = 5,
                              model: str | None = None) -> list[ThemeReport]:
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
            log.exception("recommandation LLM impossible pour le thème %s", theme.label)
            report.error = str(exc)
        reports.append(report)
    return reports

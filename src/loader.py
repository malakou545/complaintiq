"""Chargement et validation des fichiers de réclamations (CSV / Excel / JSON)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# Colonnes attendues : texte de la réclamation, produit, date.
# Les alias couvrent les exports CFPB (Consumer Complaint Narrative, Product, Date received)
# et leurs traductions françaises.
TEXT_ALIASES = [
    "Consumer complaint narrative",
    "Complaint narrative",
    "Complaint text",
    "Complaint",
    "Narrative",
    "Description",
    "Texte de la réclamation",
    "Reclamation",
    "Réclamation",
    "Narratif",
]
PRODUCT_ALIASES = ["Product", "Produit", "Type de produit", "Type de réclamation"]
DATE_ALIASES = ["Date received", "Date", "Date de réception", "Date de reception", "Date de dépôt"]
# Jamais utilisé comme entrée du modèle : source de vérité pour la catégorisation.
ISSUE_ALIASES = ["Issue", "Problem", "Probleme", "Problème", "Sub-issue", "Sous-problème"]

REQUIRED_COLUMNS = {"text": TEXT_ALIASES, "product": PRODUCT_ALIASES, "date": DATE_ALIASES}
OPTIONAL_COLUMNS = {"issue": ISSUE_ALIASES, "company": ["Company", "Company name", "Entreprise", "Compagnie"]}


def find_column(columns: list[str], aliases: list[str]) -> str | None:
    """Retourne la première colonne du DataFrame correspondant à un alias connu."""
    lower_map = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    # Recherche partielle tolérante
    for alias in aliases:
        for col in columns:
            if alias.lower() in col.lower():
                return col
    return None


class InvalidFileError(ValueError):
    """Fichier de réclamations invalide ou colonnes manquantes."""


def _read_and_rename(path: Path) -> pd.DataFrame:
    """Lit le fichier et normalise les colonnes (sans filtrer les vides)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise InvalidFileError(f"Format non supporté : {suffix}. Utilisez CSV, XLSX ou JSON.")

    if df.empty:
        raise InvalidFileError("Le fichier ne contient aucune ligne.")

    renames: dict[str, str] = {}
    for target, aliases in REQUIRED_COLUMNS.items():
        col = find_column(list(df.columns), aliases)
        if col is None:
            raise InvalidFileError(
                f"Colonne requise '{target}' introuvable. Colonnes attendues (au moins une) : {aliases}. "
                f"Colonnes détectées : {list(df.columns)}"
            )
        renames[col] = target

    for target, aliases in OPTIONAL_COLUMNS.items():
        col = find_column(list(df.columns), aliases)
        if col is not None:
            renames[col] = target

    df = df.rename(columns=renames)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["text"] = df["text"].fillna("").astype(str)
    df["product"] = df["product"].fillna("Unknown").astype(str)
    return df


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Filtre les textes vides, attribue les id et réinitialise l'index."""
    df = df[df["text"].str.strip() != ""].copy()
    if df.empty:
        raise InvalidFileError("Aucune réclamation exploitable (textes vides).")
    df.insert(0, "id", [f"CMP-{i:05d}" for i in range(len(df))])
    return df.reset_index(drop=True)


def load_complaints(path: str | Path) -> pd.DataFrame:
    """Charge un fichier CSV, Excel (.xlsx) ou JSON de réclamations.

    Normalise les colonnes en ``text``, ``product``, ``date`` (et ``issue``,
    ``company`` si présents). Lève ``InvalidFileError`` si le texte ou le
    produit est absent.

    Args:
        path: Chemin du fichier source.

    Returns:
        DataFrame normalisé avec une colonne ``id`` unique.
    """
    return _finalize(_read_and_rename(Path(path)))


def load_complaints_detailed(path: str | Path) -> tuple[pd.DataFrame, list[dict]]:
    """Comme ``load_complaints`` + liste des lignes rejetées.

    Returns:
        ``(df, rejected)`` où ``rejected`` décrit chaque ligne écartée
        (texte vide) avec son numéro dans le fichier et la raison.
    """
    raw = _read_and_rename(Path(path))
    rejected = [
        {"row": int(idx) + 2, "reason": "texte vide"}
        for idx, t in enumerate(raw["text"].tolist())
        if not str(t).strip()
    ]
    return _finalize(raw), rejected


def sample_cfpb(n: int = 8000, seed: int = 42, products: list[str] | None = None) -> pd.DataFrame:
    """Télécharge un échantillon du CFPB Consumer Complaint Database.

    Utilise l'API publique data.consumerfinance.gov. Le champ ``issue`` est
    conservé pour l'évaluation, jamais comme entrée du modèle.

    Args:
        n: Nombre de lignes visées.
        seed: Graine aléatoire.
        products: Filtre optionnel sur les produits (ex. ["Mortgage", "Credit card"]).

    Returns:
        DataFrame normalisé compatible avec ``load_complaints``.
    """
    import requests

    products = products or ["Mortgage", "Credit card", "Checking or savings account",
                            "Debt collection", "Credit reporting", "Money transfer"]
    frames = []
    per_product = max(500, n // len(products))
    for product in products:
        url = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"
        params = {
            "product": product,
            "size": min(per_product, 10000),
            "sort": "created_date_desc",
            "no_aggs": "true",
            "format": "json",
        }
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        hits = resp.json().get("hits", {}).get("hits", [])
        rows = []
        for h in hits:
            src = h.get("_source", {})
            text = src.get("consumer_complaint_narrative") or ""
            if not text.strip():
                continue
            rows.append({
                "id": str(h.get("_id", "")),
                "text": text,
                "product": src.get("product", product),
                "date": src.get("date_received", ""),
                "issue": src.get("issue", ""),
                "company": src.get("company", ""),
            })
        frames.append(pd.DataFrame(rows))

    df = pd.concat(frames, ignore_index=True).sample(n=min(n, len(frames) * per_product),
                                                   random_state=seed)
    df = df.reset_index(drop=True)
    df["id"] = [f"CMP-{i:05d}" for i in range(len(df))]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df

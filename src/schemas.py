"""Validation des données avec Pandera.

Deux points de contrôle :
- ``RawComplaintsSchema`` : sortie de ``loader.load_complaints`` / ``sample_cfpb``
- ``ProcessedComplaintsSchema`` : sortie de ``preprocess.preprocess``

Utilisation dans le pipeline / les flows Prefect :
    validate_raw(df); validate_processed(df)
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

URGENCY_LEVELS = ["low", "medium", "high"]


class RawComplaintsSchema(pa.DataFrameModel):
    """Colonnes minimales produites par le loader."""

    id: str = pa.Field(unique=True, str_length={"min_value": 1})
    text: str = pa.Field(str_length={"min_value": 1})
    product: str = pa.Field(str_length={"min_value": 1})
    date: pa.DateTime
    issue: str = pa.Field(nullable=True, required=False)
    company: str = pa.Field(nullable=True, required=False)

    class Config:
        strict = False
        coerce = True


class ProcessedComplaintsSchema(pa.DataFrameModel):
    """Colonnes attendues après preprocessing (+ prédictions optionnelles)."""

    id: str = pa.Field(unique=True)
    text: str = pa.Field(str_length={"min_value": 1})
    clean_text: str = pa.Field(str_length={"min_value": 1})
    product: str
    date: pa.DateTime

    class Config:
        strict = False
        coerce = True


class PredictionsSchema(pa.DataFrameModel):
    """Sortie de prédiction de l'API : une ligne par réclamation."""

    id: str
    pred_category: str = pa.Field(nullable=True)
    category_confidence: float = pa.Field(ge=0.0, le=1.0, nullable=True)
    urgency: str = pa.Field(isin=URGENCY_LEVELS, nullable=True)
    model_version: str = pa.Field(str_length={"min_value": 1})
    prediction_ts: pa.DateTime

    class Config:
        strict = False
        coerce = True


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un DataFrame brut ; lève SchemaError si invalide."""
    return RawComplaintsSchema.validate(df)


def validate_processed(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un DataFrame preprocessé ; lève SchemaError si invalide."""
    return ProcessedComplaintsSchema.validate(df)


def validate_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Valide les prédictions avant insertion SQLite ; lève SchemaError si invalide."""
    return PredictionsSchema.validate(df)


def check_schema(df: pd.DataFrame, schema: pa.DataFrameModel) -> list[str]:
    """Retourne la liste des erreurs de validation (vide si OK)."""
    try:
        schema.validate(df, lazy=True)
        return []
    except SchemaErrors as exc:
        return [str(failure) for failure in exc.failure_cases.itertuples()]
    except SchemaError as exc:
        return [str(exc.failure_cases or exc)]

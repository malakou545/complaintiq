import pandas as pd
import pytest
from pandera.errors import SchemaError

from src.schemas import (
    ProcessedComplaintsSchema,
    RawComplaintsSchema,
    check_schema,
    validate_processed,
    validate_raw,
)


def _raw_df():
    return pd.DataFrame({
        "id": ["CMP-00001", "CMP-00002"],
        "text": ["charged wrongly", "fraud claim"],
        "product": ["Credit card", "Mortgage"],
        "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "issue": ["Billing", "Fraud"],
    })


def test_raw_schema_valid():
    out = validate_raw(_raw_df())
    assert len(out) == 2


def test_raw_schema_missing_column():
    bad = _raw_df().drop(columns=["text"])
    with pytest.raises(SchemaError):
        validate_raw(bad)


def test_raw_schema_duplicate_ids():
    df = _raw_df()
    df.loc[1, "id"] = "CMP-00001"
    errors = check_schema(df, RawComplaintsSchema)
    assert errors  # unicité violée


def test_processed_schema_requires_clean_text():
    df = _raw_df()
    with pytest.raises(SchemaError):
        validate_processed(df)

    df["clean_text"] = df["text"]
    out = validate_processed(df)
    assert "clean_text" in out.columns


def test_processed_schema_empty_text_rejected():
    df = _raw_df()
    df["clean_text"] = ["ok", ""]
    errors = check_schema(df, ProcessedComplaintsSchema)
    assert errors

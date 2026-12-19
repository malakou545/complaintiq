import pandas as pd
import pytest

from src.evaluate import (evaluate_dummy_baseline, split_train_val_test)


def _df(n=200):
    labels = ["A", "B", "C", "D"] * (n // 4)
    return pd.DataFrame({
        "clean_text": [f"sample text number {i} {labels[i]}" for i in range(n)],
        "label": labels,
        "issue": labels,
    })


def test_split_train_val_test_sizes():
    df = _df()
    train, val, test = split_train_val_test(df)
    total = len(train) + len(val) + len(test)
    assert total == len(df)
    # test ≈ 20 %, val ≈ 10 % du total
    assert abs(len(test) / len(df) - 0.2) < 0.05
    assert abs(len(val) / len(df) - 0.1) < 0.05
    assert set(train["label"]) == set(val["label"]) == set(test["label"])


def test_dummy_baseline_metrics():
    df = _df()
    train, _, test = split_train_val_test(df)
    metrics = evaluate_dummy_baseline(train, test)
    assert 0.0 <= metrics["f1_macro"] <= 1.0
    assert metrics["n_test"] == len(test)

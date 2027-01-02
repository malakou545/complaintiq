import pandas as pd
import pytest

from src.classify import BaselineClassifier, evaluate_classifier, prepare_labels
from src.loader import InvalidFileError, find_column
from src.priority import compute_theme_priorities
from src.recommend import parse_response
from src.urgency import UrgencyModel, make_annotation_file, rule_based_score, score_to_level


def _synthetic_df(n=120):
    issues = ["Billing", "Fraud", "Mortgage", "Debt"]
    texts = []
    for i in range(n):
        lab = issues[i % 4]
        texts.append(f"{lab.lower()} problem number {i} charged wrongly")
    return pd.DataFrame({
        "id": [f"CMP-{i:05d}" for i in range(n)],
        "text": texts,
        "clean_text": texts,
        "product": ["Credit card"] * n,
        "date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "issue": [issues[i % 4] for i in range(n)],
    })


def test_prepare_labels_groups_rare():
    df = _synthetic_df()
    df.loc[0, "issue"] = "Ultra rare issue xyz"
    out = prepare_labels(df)
    assert "label" in out.columns
    assert set(out["label"]) <= {"Billing", "Fraud", "Mortgage", "Debt", "Other"}


def test_baseline_classifier_predict():
    df = _synthetic_df()
    out = prepare_labels(df)
    clf = BaselineClassifier().fit(out["clean_text"], out["label"])
    preds = clf.predict(out["clean_text"].head(10))
    assert len(preds) == 10
    assert all(0 <= p.confidence <= 1 for p in preds)
    assert all(p.model == "baseline" for p in preds)
    metrics = evaluate_classifier(out["label"].head(10), [p.label for p in preds])
    assert "f1_macro" in metrics


def test_rule_based_score_keywords():
    score, reasons = rule_based_score("I will hire a lawyer, this is fraud since 8 months ago")
    assert score >= 3
    assert score_to_level(score) == "high"
    assert any("lawyer" in r for r in reasons)


def test_rule_based_score_low():
    score, _ = rule_based_score("question about my statement please")
    assert score_to_level(score) in {"low", "medium"}


def test_urgency_model_rules_escalate():
    texts = ["billing question", "fraud lawyer court since 12 months $50000"]
    labels = ["low", "high"]
    model = UrgencyModel().fit(texts * 10, labels * 10)
    preds = model.predict(texts)
    assert preds[0].level == "low"
    assert preds[1].level == "high"


def test_urgency_model_rejects_bad_labels():
    with pytest.raises(ValueError):
        UrgencyModel().fit(["a", "b"], ["low", "urgent"])


def test_compute_theme_priorities():
    df = _synthetic_df()
    df["topic_id"] = [i % 3 for i in range(len(df))]
    df["urgency"] = ["high" if i % 4 == 0 else "low" for i in range(len(df))]
    prio = compute_theme_priorities(df)
    assert len(prio) == 3
    assert prio["priority_score"].is_monotonic_decreasing
    assert set(prio.columns) >= {"topic_id", "frequency", "mean_urgency_w", "trend_ratio"}


def test_priority_requires_topic():
    with pytest.raises(ValueError):
        compute_theme_priorities(_synthetic_df())


def test_parse_response_validates_ids():
    raw = ('```json\n{"summary": "s", "probable_cause": "c", '
           '"proposed_action": "a", "source_ids": ["CMP-00001", "FAKE-999"]}\n```')
    rec = parse_response(raw, {"CMP-00001", "CMP-00002"})
    assert rec.source_ids == ["CMP-00001"]


def test_parse_response_invalid_json():
    with pytest.raises(ValueError):
        parse_response("not json at all", set())


def test_find_column_aliases():
    assert find_column(["Consumer complaint narrative", "Product"], ["Narrative"]) \
        == "Consumer complaint narrative"
    assert find_column(["Foo", "Bar"], ["Narrative"]) is None


def test_load_complaints_missing_column(tmp_path):
    bad = pd.DataFrame({"foo": ["a"], "bar": ["b"]})
    p = tmp_path / "bad.csv"
    bad.to_csv(p, index=False)
    from src.loader import load_complaints
    with pytest.raises(InvalidFileError):
        load_complaints(p)


def test_load_complaints_with_existing_id_column(tmp_path):
    """Un CSV contenant déjà une colonne « id » ne doit pas planter :
    elle est remplacée par les ids internes CMP-XXXXX."""
    from src.loader import load_complaints
    df = pd.DataFrame({
        "id": ["ABC-1", "ABC-2"],
        "Text": ["premier texte de réclamation", "second texte"],
        "Product": ["Card", "Loan"],
        "Date": ["2024-01-01", "2024-01-02"],
    })
    p = tmp_path / "avec_id.csv"
    df.to_csv(p, index=False)
    out = load_complaints(p)
    assert list(out.columns).count("id") == 1
    assert out["id"].tolist() == ["CMP-00000", "CMP-00001"]


def test_load_complaints_text_column_alias(tmp_path):
    """La colonne « Text » (anglaise) est acceptée comme texte."""
    from src.loader import load_complaints
    df = pd.DataFrame({
        "Text": ["un texte de réclamation"],
        "Product": ["Card"],
        "Date": ["2024-01-01"],
    })
    p = tmp_path / "text_col.csv"
    df.to_csv(p, index=False)
    out = load_complaints(p)
    assert len(out) == 1 and out.iloc[0]["text"] == "un texte de réclamation"


def test_make_annotation_file(tmp_path):
    df = _synthetic_df(160)
    out = tmp_path / "ann.csv"
    ann = make_annotation_file(df, str(out), n=50)
    assert len(ann) == 50
    assert "urgency" in ann.columns
    assert (ann["urgency"] == "").all()

import numpy as np
import pandas as pd

from dataguard.profile import build_dataset_profile, profile_summary_for_ai


def _issue_types(column):
    return {issue["type"] for issue in column["issues"]}


def test_profile_counts_rows_columns_missing_and_duplicates():
    frame = pd.DataFrame({
        "id": [1, 2, 2, 4],
        "amount": [10.0, None, None, 10.0],
    })
    profile = build_dataset_profile(frame, "test.csv")
    assert profile["row_count"] == 4
    assert profile["column_count"] == 2
    assert profile["duplicates"] == 1
    assert profile["nulls"]["amount"] == 2
    assert profile["source_name"] == "test.csv"


def test_detects_whitespace_case_and_negative_values():
    frame = pd.DataFrame({
        "status": [" Oui ", "oui", "Non", "NON"],
        "montant": [10, -2, 4, 7],
    })
    profile = build_dataset_profile(frame)
    status = next(column for column in profile["columns"] if column["name"] == "status")
    amount = next(column for column in profile["columns"] if column["name"] == "montant")
    assert "whitespace" in _issue_types(status)
    assert "case_inconsistency" in _issue_types(status)
    assert "negative_values" in _issue_types(amount)


def test_detects_outliers_and_infinite_values():
    frame = pd.DataFrame({"score": [1, 2, 3, 4, 5, 100, np.inf]})
    profile = build_dataset_profile(frame)
    column = profile["columns"][0]
    assert "outliers" in _issue_types(column)
    assert "infinite_values" in _issue_types(column)


def test_detects_constant_and_high_cardinality_columns():
    frame = pd.DataFrame({
        "constant": ["A"] * 12,
        "identifier": [f"ID-{i}" for i in range(12)],
    })
    profile = build_dataset_profile(frame)
    constant = next(column for column in profile["columns"] if column["name"] == "constant")
    identifier = next(column for column in profile["columns"] if column["name"] == "identifier")
    assert "constant_column" in _issue_types(constant)
    assert "high_cardinality" in _issue_types(identifier)


def test_detects_mixed_python_types_in_object_column():
    series = pd.Series([1, "1", 2, "deux"], dtype=object)
    profile = build_dataset_profile(pd.DataFrame({"mixed": series}))
    assert "mixed_types" in _issue_types(profile["columns"][0])


def test_profile_summary_is_compact_and_json_friendly():
    frame = pd.DataFrame({"value": [1, 2, 3], "label": ["alpha", "beta", "gamma"]})
    profile = build_dataset_profile(frame)
    summary = profile_summary_for_ai(profile)
    assert summary["row_count"] == 3
    assert len(summary["columns"]) == 2
    assert all(len(column["sample_values"]) <= 3 for column in summary["columns"])
    assert "shape" not in summary


def test_empty_dataframe_raises():
    try:
        build_dataset_profile(pd.DataFrame())
    except ValueError:
        return
    raise AssertionError("Un DataFrame sans colonnes doit être refusé.")


def test_profile_handles_nested_json_values():
    frame = pd.DataFrame({"tags": [["a", "b"], ["a", "b"], ["c"]]})
    profile = build_dataset_profile(frame)
    assert profile["columns"][0]["distinct"] == 2
    assert profile["duplicates"] == 1

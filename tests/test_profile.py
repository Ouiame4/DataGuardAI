import pandas as pd

from dataguard.profile import build_dataset_profile, build_report_prompt


def test_profile_counts_missing_duplicates_and_formats():
    df = pd.DataFrame({
        "Transaction Type": [" Transfer ", "transfer", "Payment", "Payment"],
        "Amount": [10.0, -2.0, None, 10.0],
        "Status": ["Completed", "completed", None, "Completed"],
    })
    profile = build_dataset_profile(df)

    assert profile["row_count"] == 4
    assert profile["column_count"] == 3
    assert profile["duplicates"] == 0
    assert profile["nulls"]["Amount"] == 1
    assert "Transaction Type" in profile["format_issues"]
    assert "Amount" in profile["negative_issues"]
    assert profile["null_complete"]["has_nulls"] == 1


def test_report_prompt_does_not_include_overall_scoring():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    prompt = build_report_prompt(build_dataset_profile(df))
    assert "exactly 5 actions" in prompt
    assert "Do NOT add an overall quality score" in prompt
    assert '"quality_score"' not in prompt

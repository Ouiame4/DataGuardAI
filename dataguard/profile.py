from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd


def build_dataset_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Build a lightweight profile of the uploaded dataset."""
    nulls = df.isna().sum().to_dict()
    null_pct = (df.isna().mean() * 100).round(1).to_dict()
    dtypes = df.dtypes.astype(str).to_dict()
    duplicates = int(df.duplicated().sum())
    shape = df.shape
    columns = list(df.columns)
    samples = {
        str(col): df[col].dropna().head(3).tolist()
        for col in df.columns
    }

    format_issues: dict[str, list[str]] = {}
    object_columns = df.select_dtypes(include=["object", "string"]).columns
    special_char_pattern = re.compile(r"[!@#$%^&*(){}\[\]<>]")

    for col in object_columns:
        issues: list[str] = []
        values = df[col].dropna().astype(str)
        if values.empty:
            continue

        if values.str.strip().ne(values).any():
            issues.append("leading/trailing whitespace")

        if values.map(lambda value: bool(special_char_pattern.search(value))).any():
            issues.append("special characters")

        normalized_values: dict[str, set[str]] = {}
        for value in values.unique():
            normalized_values.setdefault(value.strip().casefold(), set()).add(value)
        if any(len(variants) > 1 for variants in normalized_values.values()):
            issues.append("case/whitespace inconsistency")

        if issues:
            format_issues[str(col)] = sorted(set(issues))

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    negative_issues: dict[str, str] = {}
    infinite_issues: dict[str, str] = {}

    for col in numeric_columns:
        series = df[col].dropna()
        negative_count = int((series < 0).sum())
        if negative_count:
            negative_issues[str(col)] = f"{negative_count} negative values"

        infinite_count = int(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).sum())
        if infinite_count:
            infinite_issues[str(col)] = f"{infinite_count} infinite values"

    null_complete = {
        "complete": int(df.notna().all(axis=1).sum()),
        "has_nulls": int(df.isna().any(axis=1).sum()),
    }

    return {
        "shape": shape,
        "row_count": int(shape[0]),
        "column_count": int(shape[1]),
        "columns": columns,
        "nulls": nulls,
        "null_pct": null_pct,
        "dtypes": dtypes,
        "duplicates": duplicates,
        "samples": samples,
        "numeric_columns": [str(col) for col in numeric_columns],
        "format_issues": format_issues,
        "negative_issues": negative_issues,
        "infinite_issues": infinite_issues,
        "null_complete": null_complete,
    }



def build_context_prompt(profile: dict[str, Any]) -> str:
    """Ask the model for dataset-specific data quality context without assuming a domain."""
    import json

    context = {
        "rows": profile["row_count"],
        "columns": profile["column_count"],
        "column_names": [str(column) for column in profile["columns"]],
        "data_types": {str(key): value for key, value in profile["dtypes"].items()},
        "missing_percentages": {str(key): value for key, value in profile["null_pct"].items()},
        "duplicate_rows": profile["duplicates"],
        "formatting_issues": profile["format_issues"],
        "negative_value_issues": profile["negative_issues"],
        "infinite_value_issues": profile["infinite_issues"],
    }

    return f"""
You are a data quality specialist. Review the following dataset profile and provide a concise context analysis.

Dataset profile:
{json.dumps(context, ensure_ascii=False, indent=2, default=str)}

Instructions:
- Identify the 3 data quality risks that are most relevant to THIS dataset.
- Do not assume that the dataset belongs to a particular industry or business domain.
- Base your observations on the available column names, data types and profiling statistics.
- For each risk, explain what it means, the evidence visible in the profile, its possible impact, and how it can be prevented.
- Clearly distinguish observed problems from hypotheses that require domain knowledge.
- Keep the answer practical and concise.
""".strip()

def build_report_prompt(profile: dict[str, Any]) -> str:
    """Build the structured data quality report prompt for the uploaded dataset."""
    import json

    return f"""
You are a data quality inspector. Analyze this dataset and return a full data quality report.

Dataset: {profile['row_count']} rows x {profile['column_count']} columns
Columns: {profile['columns']}
Duplicate rows: {profile['duplicates']}

Null counts per column:
{json.dumps(profile['nulls'], ensure_ascii=False, indent=2, default=str)}

Null percentages per column:
{json.dumps(profile['null_pct'], ensure_ascii=False, indent=2, default=str)}

Data types per column:
{json.dumps(profile['dtypes'], ensure_ascii=False, indent=2, default=str)}

Sample values per column (first 3 non-null values):
{json.dumps(profile['samples'], ensure_ascii=False, indent=2, default=str)}

Formatting issues detected:
{json.dumps(profile['format_issues'], ensure_ascii=False, indent=2)}

Negative value issues:
{json.dumps(profile['negative_issues'], ensure_ascii=False, indent=2)}

Infinite value issues:
{json.dumps(profile['infinite_issues'], ensure_ascii=False, indent=2)}

Complete rows / rows containing nulls:
{json.dumps(profile['null_complete'], ensure_ascii=False, indent=2)}

Return ONLY valid JSON with this exact structure:
{{
  "dataset_description": "2-3 sentence description of what this dataset likely contains based on column names and sample values",
  "total_issues": 0,
  "columns": [
    {{
      "name": "column name",
      "dtype": "data type",
      "description": "one sentence explaining what this column represents",
      "null_count": 0,
      "null_pct": 0.0,
      "issues": ["specific issue description"],
      "severity": "critical | moderate | minor | passed",
      "steps": [
        {{
          "text": "plain English cleaning action",
          "command": "a valid and relevant pandas example"
        }}
      ]
    }}
  ],
  "priority_actions": [
    {{
      "rank": 1,
      "action": "cleaning action title",
      "command": "a valid pandas example",
      "columns_affected": ["column name"]
    }}
  ]
}}

Rules:
- Include ALL columns from the dataset, exactly once.
- Do NOT add an overall quality score, percentage score, rating, or scoring formula.
- Column severity must be one of: critical, moderate, minor, passed.
- Use issues=[] and steps=[] when no issue is detected for a column.
- For columns with issues, provide 1-3 practical cleaning steps with plain text and a relevant pandas command.
- priority_actions must contain exactly 5 actions, ranked by impact, each with a relevant pandas command.
- Detect and explain missing values, inconsistent formatting/casing, duplicates, suspicious or invalid values, negative values, infinite values, and possible outliers when evidence is available.
- Do not invent business rules. Clearly label assumptions that require domain confirmation.
- Do not claim that duplicates should automatically be deleted; recommend review when they may be legitimate.
- Do not claim that a value is invalid only because it is unusual. Explain the evidence and uncertainty.
- Ensure all commands refer to the actual column names and use safe, illustrative Pandas operations.
""".strip()

"""Profilage déterministe et local de la qualité des données."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

SPECIAL_CHARS_RE = re.compile(r"[^\w\s\u00C0-\u017F'.\-/@]")
SEVERITY_ORDER = {"critical": 0, "moderate": 1, "minor": 2, "passed": 3}


def build_dataset_profile(df: pd.DataFrame, source_name: str = "") -> dict[str, Any]:
    """Calcule les indicateurs qualité sans envoyer les données sur un réseau."""
    if df is None or not isinstance(df, pd.DataFrame) or df.shape[1] == 0:
        raise ValueError("Le jeu de données est vide ou invalide.")

    df = df.copy()
    df.columns = _unique_names(df.columns)
    row_count, column_count = map(int, df.shape)
    null_series = df.isna().sum()
    total_cells = int(df.size)
    total_nulls = int(null_series.sum())
    nulls = {str(col): int(null_series[col]) for col in df.columns}
    null_pct = {
        str(col): round(nulls[str(col)] / row_count * 100, 2) if row_count else 0.0
        for col in df.columns
    }
    duplicates = int(df.duplicated().sum())
    duplicate_pct = round(duplicates / row_count * 100, 2) if row_count else 0.0
    rows_with_nulls = int(df.isna().any(axis=1).sum())
    complete_rows = row_count - rows_with_nulls

    columns = [_profile_column(df[col], str(col), row_count) for col in df.columns]
    dataset_issues: list[dict[str, Any]] = []
    if duplicates:
        dataset_issues.append({
            "type": "duplicates",
            "severity": _severity_from_pct(duplicate_pct),
            "message": f"{duplicates} ligne(s) dupliquée(s) ({duplicate_pct:.2f} % des lignes).",
            "affected": duplicates,
        })

    issue_counts = {"critical": 0, "moderate": 0, "minor": 0}
    for column in columns:
        for issue in column["issues"]:
            issue_counts[issue["severity"]] += 1
    for issue in dataset_issues:
        issue_counts[issue["severity"]] += 1

    return {
        "source_name": source_name,
        "shape": [row_count, column_count],
        "row_count": row_count,
        "column_count": column_count,
        "duplicates": duplicates,
        "duplicate_pct": duplicate_pct,
        "total_cells": total_cells,
        "total_nulls": total_nulls,
        "total_null_pct": round(total_nulls / total_cells * 100, 2) if total_cells else 0.0,
        "complete_rows": complete_rows,
        "rows_with_nulls": rows_with_nulls,
        "nulls": nulls,
        "null_pct": null_pct,
        "dtypes": {str(col): str(df[col].dtype) for col in df.columns},
        "columns": columns,
        "dataset_issues": dataset_issues,
        "issue_counts": issue_counts,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
    }


def _stable_value(value) -> str:
    """Représentation stable des objets non hashables issus de JSON."""
    try:
        import json
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(value)


def _unique_names(columns) -> list[str]:
    seen: dict[str, int] = {}
    output = []
    for raw in columns:
        base = str(raw).strip() or "colonne_sans_nom"
        number = seen.get(base, 0)
        seen[base] = number + 1
        output.append(base if number == 0 else f"{base}_{number + 1}")
    return output


def _severity_from_pct(pct: float) -> str:
    if pct <= 5:
        return "minor"
    if pct <= 20:
        return "moderate"
    return "critical"


def _issue(kind: str, severity: str, message: str, affected: int) -> dict[str, Any]:
    return {"type": kind, "severity": severity, "message": message, "affected": int(affected)}


def _profile_column(series: pd.Series, name: str, row_count: int) -> dict[str, Any]:
    nulls = int(series.isna().sum())
    null_pct = round(nulls / row_count * 100, 2) if row_count else 0.0
    non_null = series.dropna()
    try:
        distinct = int(non_null.nunique(dropna=True))
    except TypeError:
        # Les cellules JSON peuvent contenir des listes ou des objets non hashables.
        distinct = int(non_null.map(_stable_value).nunique(dropna=True))
    unique_pct = round(distinct / len(non_null) * 100, 2) if len(non_null) else 0.0
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)

    info: dict[str, Any] = {
        "name": name,
        "dtype": str(series.dtype),
        "nulls": nulls,
        "null_pct": null_pct,
        "distinct": distinct,
        "unique_pct": unique_pct,
        "sample_values": _sample_values(non_null, 3),
        "numeric": bool(numeric),
        "stats": None,
        "issues": [],
    }
    issues = info["issues"]
    if nulls:
        issues.append(_issue(
            "missing_values", _severity_from_pct(null_pct),
            f"{nulls} valeur(s) manquante(s) ({null_pct:.2f} %).", nulls,
        ))

    if numeric:
        numeric_values = pd.to_numeric(series, errors="coerce")
        finite = numeric_values[np.isfinite(numeric_values)]
        info["stats"] = _numeric_stats(finite)
        negative_count = int((finite < 0).sum())
        if negative_count:
            issues.append(_issue(
                "negative_values", "moderate",
                f"{negative_count} valeur(s) négative(s). À vérifier selon le sens métier de la colonne.",
                negative_count,
            ))
        infinite_count = int(np.isinf(numeric_values).sum())
        if infinite_count:
            issues.append(_issue(
                "infinite_values", "critical",
                f"{infinite_count} valeur(s) infinie(s) détectée(s).", infinite_count,
            ))
        if len(finite) >= 4:
            q1, q3 = finite.quantile(0.25), finite.quantile(0.75)
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_count = int(((finite < lower) | (finite > upper)).sum())
                if outlier_count:
                    issues.append(_issue(
                        "outliers", "moderate",
                        f"{outlier_count} valeur(s) hors des bornes IQR [{lower:.4g}, {upper:.4g}].",
                        outlier_count,
                    ))
    else:
        text = non_null.astype(str)
        whitespace_count = int((text.str.strip() != text).sum())
        if whitespace_count:
            issues.append(_issue(
                "whitespace", "minor",
                f"{whitespace_count} valeur(s) avec des espaces au début ou à la fin.",
                whitespace_count,
            ))

        # La vérification de casse est limitée aux colonnes de cardinalité raisonnable.
        if distinct <= 5000 and distinct > 1:
            lower = text.str.casefold()
            grouped_variants = text.groupby(lower).nunique()
            inconsistent_keys = set(grouped_variants[grouped_variants > 1].index)
            case_count = int(lower.isin(inconsistent_keys).sum())
            if case_count:
                issues.append(_issue(
                    "case_inconsistency", "minor",
                    f"{case_count} valeur(s) présentent des variations de majuscules/minuscules.",
                    case_count,
                ))

        special_count = int(text.str.contains(SPECIAL_CHARS_RE, na=False).sum())
        if special_count:
            issues.append(_issue(
                "special_chars", "minor",
                f"{special_count} valeur(s) contiennent des caractères spéciaux à examiner.",
                special_count,
            ))

        if series.dtype == object and len(non_null):
            type_count = int(non_null.map(lambda value: type(value).__name__).nunique())
            if type_count > 1:
                issues.append(_issue(
                    "mixed_types", "moderate",
                    f"La colonne contient {type_count} types Python différents.", len(non_null),
                ))

    if distinct == 1 and len(non_null) > 1:
        issues.append(_issue(
            "constant_column", "minor",
            "Colonne constante : une seule valeur distincte est présente.", len(non_null),
        ))
    elif unique_pct >= 99 and len(non_null) > 10:
        issues.append(_issue(
            "high_cardinality", "minor",
            f"Forte cardinalité ({unique_pct:.1f} % de valeurs distinctes), colonne potentiellement identifiante.",
            distinct,
        ))

    issues.sort(key=lambda item: SEVERITY_ORDER.get(item["severity"], 3))
    return info


def _numeric_stats(series: pd.Series) -> dict[str, float | None] | None:
    if series.empty:
        return None
    return {
        "min": _clean_float(series.min()),
        "max": _clean_float(series.max()),
        "mean": _clean_float(series.mean()),
        "median": _clean_float(series.median()),
        "std": _clean_float(series.std()),
        "q1": _clean_float(series.quantile(0.25)),
        "q3": _clean_float(series.quantile(0.75)),
    }


def _clean_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, 4)


def _sample_values(series: pd.Series, limit: int = 3) -> list[str]:
    values: list[str] = []
    for value in series.dropna().drop_duplicates().head(limit):
        rendered = str(value)
        values.append(rendered[:60] + ("…" if len(rendered) > 60 else ""))
    return values


def profile_summary_for_ai(profile: dict[str, Any]) -> dict[str, Any]:
    """Prépare un résumé compact ; aucune ligne brute n'est transmise au modèle."""
    summary = {
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "duplicates": profile["duplicates"],
        "duplicate_pct": profile["duplicate_pct"],
        "total_nulls": profile["total_nulls"],
        "total_null_pct": profile["total_null_pct"],
        "columns": [],
        "dataset_issues": [issue["type"] for issue in profile["dataset_issues"]],
    }
    for column in profile["columns"]:
        item = {
            "name": column["name"],
            "dtype": column["dtype"],
            "nulls": column["nulls"],
            "null_pct": column["null_pct"],
            "distinct": column["distinct"],
            "sample_values": column["sample_values"][:3],
            "issues": [issue["type"] for issue in column["issues"]],
        }
        if column.get("stats"):
            item["stats"] = column["stats"]
        summary["columns"].append(item)
    return summary

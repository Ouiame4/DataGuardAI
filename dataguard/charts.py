"""Graphiques Matplotlib utilisés dans l'interface et les rapports HTML."""
from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_BG = "#111827"
_PANEL = "#1f2937"
_TEXT = "#e5e7eb"
_MUTED = "#9ca3af"
_ACCENT = "#60a5fa"


def _new_fig(figsize=(9, 4.5)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=_BG)
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_TEXT)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.title.set_color(_TEXT)
    for spine in ax.spines.values():
        spine.set_color("#374151")
    return fig, ax


def _style_ax(ax):
    ax.tick_params(colors=_TEXT)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.title.set_color(_TEXT)
    ax.grid(axis="y", color="#374151", alpha=0.5, linewidth=0.7)


def missing_values_figure(profile: dict):
    data = [
        (column["name"], column["null_pct"])
        for column in profile.get("columns", [])
        if column.get("nulls", 0) > 0
    ]
    data = sorted(data, key=lambda item: item[1], reverse=True)[:15]
    fig, ax = _new_fig((9, max(3.4, 0.38 * len(data))))
    ax.set_title("Valeurs manquantes par colonne", pad=14, fontsize=12, fontweight="bold")
    if not data:
        ax.text(0.5, 0.5, "Aucune valeur manquante", color=_TEXT, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        names, percentages = zip(*data)
        positions = np.arange(len(names))
        ax.barh(positions, percentages, color=_ACCENT, alpha=0.9)
        ax.set_yticks(positions, labels=names)
        ax.invert_yaxis()
        ax.set_xlabel("Valeurs manquantes (%)")
        ax.set_xlim(0, max(100, max(percentages) * 1.15))
        _style_ax(ax)
    fig.tight_layout()
    return fig


def issues_per_column_figure(profile: dict):
    data = [(column["name"], len(column.get("issues", []))) for column in profile.get("columns", [])]
    data = sorted(data, key=lambda item: item[1], reverse=True)[:15]
    fig, ax = _new_fig((9, max(3.4, 0.38 * len(data))))
    ax.set_title("Problèmes détectés par colonne", pad=14, fontsize=12, fontweight="bold")
    if not data or max(value for _, value in data) == 0:
        ax.text(0.5, 0.5, "Aucun problème détecté", color=_TEXT, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        names, counts = zip(*data)
        y = np.arange(len(names))
        ax.barh(y, counts, color="#a78bfa", alpha=0.9)
        ax.set_yticks(y, labels=names)
        ax.invert_yaxis()
        ax.set_xlabel("Nombre de types de problèmes")
        _style_ax(ax)
    fig.tight_layout()
    return fig


def severity_figure(report: dict | None):
    counts = {"critical": 0, "moderate": 0, "minor": 0, "passed": 0}
    if report:
        for column in report.get("columns", []):
            severity = column.get("severity", "passed")
            counts[severity if severity in counts else "passed"] += 1
    fig, ax = _new_fig((6, 4.5))
    ax.set_title("Sévérité estimée par l'IA", color=_TEXT, pad=14, fontsize=12, fontweight="bold")
    values = [counts[key] for key in ("critical", "moderate", "minor", "passed")]
    labels = ["Critique", "Modérée", "Mineure", "Aucun problème"]
    if sum(values) == 0:
        ax.text(0.5, 0.5, "Lancez l'analyse IA pour voir cette répartition", color=_TEXT, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        wedges, _ = ax.pie(values, startangle=90, wedgeprops={"width": 0.38, "edgecolor": _BG})
        ax.legend(wedges, [f"{label} · {value}" for label, value in zip(labels, values)], loc="center left", bbox_to_anchor=(0.88, 0.5), frameon=False, labelcolor=_TEXT)
    fig.tight_layout()
    return fig


def numeric_distributions_figure(df: pd.DataFrame, max_cols: int = 4):
    numeric = df.select_dtypes(include="number").columns[:max_cols].tolist()
    if not numeric:
        return None
    fig, axes = plt.subplots(1, len(numeric), figsize=(5 * len(numeric), 3.8), squeeze=False, facecolor=_BG)
    for ax, column in zip(axes[0], numeric):
        ax.set_facecolor(_PANEL)
        series = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if not series.empty:
            ax.hist(series, bins=min(30, max(8, int(np.sqrt(len(series))))), color=_ACCENT, alpha=0.85, edgecolor=_BG)
        ax.set_title(str(column), color=_TEXT)
        ax.set_ylabel("Fréquence", color=_TEXT)
        ax.tick_params(colors=_TEXT)
        ax.grid(axis="y", color="#374151", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_color("#374151")
    fig.suptitle("Distributions des colonnes numériques", color=_TEXT, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def outliers_boxplot_figure(df: pd.DataFrame, max_cols: int = 6):
    numeric = df.select_dtypes(include="number").columns[:max_cols].tolist()
    if not numeric:
        return None
    clean = []
    labels = []
    for column in numeric:
        values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if not values.empty:
            clean.append(values.to_numpy())
            labels.append(str(column))
    if not clean:
        return None
    fig, ax = _new_fig((max(7, len(clean) * 1.4), 4.2))
    ax.boxplot(clean, labels=labels, patch_artist=True, boxprops={"facecolor": _ACCENT, "alpha": 0.65}, medianprops={"color": "white"})
    ax.set_title("Distribution et valeurs extrêmes", pad=14, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelrotation=25)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def correlation_heatmap_figure(df: pd.DataFrame):
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        return None
    numeric = numeric.iloc[:, :15]
    corr = numeric.corr(numeric_only=True)
    if corr.empty:
        return None
    fig, ax = _new_fig((max(6, 0.65 * len(corr.columns)), max(5, 0.55 * len(corr.columns))))
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), labels=[str(c) for c in corr.columns], rotation=45, ha="right", color=_TEXT)
    ax.set_yticks(range(len(corr.index)), labels=[str(c) for c in corr.index], color=_TEXT)
    ax.set_title("Matrice de corrélation", color=_TEXT, pad=14, fontsize=12, fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def figure_to_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor=fig.get_facecolor())
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")

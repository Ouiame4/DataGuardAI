from __future__ import annotations

import base64
import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BG = "#08080F"
SURFACE = "#0D0D18"
BORDER = "#1A1A2E"
TEXT = "#C8D0F0"
MUTED = "#7D84A8"


def _style_ax(ax) -> None:
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.set_axisbelow(True)


def missing_values_figure(profile: dict[str, Any]):
    null_data = {
        str(col): float(pct)
        for col, pct in profile["null_pct"].items()
        if float(pct) > 0
    }
    fig, ax = plt.subplots(figsize=(8, max(2.8, len(null_data) * 0.42)))
    fig.patch.set_facecolor(BG)
    _style_ax(ax)
    if null_data:
        columns = sorted(null_data, key=null_data.get, reverse=True)
        values = [null_data[col] for col in columns]
        bars = ax.barh(columns, values, color="#6D75C7", height=0.55)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + 0.25, bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}%", va="center", color=TEXT, fontsize=8)
        ax.set_xlim(0, max(values) * 1.25 + 1)
        ax.invert_yaxis()
    else:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center",
                color="#4CAF7D", fontsize=11, transform=ax.transAxes)
    ax.set_xlabel("Missing (%)", color=MUTED, fontsize=8)
    ax.set_title("Missing values by column", color=TEXT, fontsize=10, loc="left", pad=8)
    ax.xaxis.grid(True, color=BORDER, linewidth=0.6)
    fig.tight_layout()
    return fig


def severity_figure(report: dict[str, Any]):
    counts = {"critical": 0, "moderate": 0, "minor": 0, "passed": 0}
    for col in report.get("columns", []):
        severity = str(col.get("severity", "passed")).lower()
        if severity in counts:
            counts[severity] += 1
    labels = [key for key, value in counts.items() if value > 0 and key != "passed"]
    values = [counts[key] for key in labels]
    palette = {"critical": "#D4506A", "moderate": "#7B4FD4", "minor": "#4A90D9"}

    fig, ax = plt.subplots(figsize=(5, 4.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    if values:
        wedges, _, autotexts = ax.pie(
            values,
            labels=None,
            colors=[palette[label] for label in labels],
            autopct="%1.0f%%",
            startangle=90,
            pctdistance=0.72,
            wedgeprops={"width": 0.42, "linewidth": 2, "edgecolor": BG},
        )
        for item in autotexts:
            item.set_color("white")
            item.set_fontsize(8)
        legend_labels = [f"{label.title()}  {counts[label]}" for label in labels]
        ax.legend(wedges, legend_labels, loc="lower center", bbox_to_anchor=(0.5, -0.12),
                  ncol=2, frameon=False, fontsize=8, labelcolor=MUTED)
    else:
        ax.text(0.5, 0.5, "No issues reported", ha="center", va="center",
                color="#4CAF7D", fontsize=10, transform=ax.transAxes)
    ax.set_title("Issue severity distribution", color=TEXT, fontsize=10, pad=10)
    fig.tight_layout()
    return fig


def numeric_distributions_figure(df: pd.DataFrame):
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()[:4]
    if not numeric_columns:
        return None
    count = len(numeric_columns)
    fig, axes = plt.subplots(1, count, figsize=(5 * count, 4.2), squeeze=False)
    fig.patch.set_facecolor(BG)
    palette = ["#4A90D9", "#7B4FD4", "#6B7FD4", "#9B6FE4"]

    for index, (column, ax) in enumerate(zip(numeric_columns, axes[0])):
        _style_ax(ax)
        values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if not values.empty:
            upper = values.quantile(0.99)
            shown = values[values <= upper]
            if shown.empty:
                shown = values
            ax.hist(shown, bins=25, color=palette[index % len(palette)], alpha=0.82,
                    edgecolor=BG, linewidth=0.3)
            mean_value = shown.mean()
            ax.axvline(mean_value, color="#E8A838", linewidth=1.2, linestyle="--", alpha=0.8)
            ax.text(mean_value, ax.get_ylim()[1] * 0.9,
                    f"mean\n{mean_value:.1f}", color="#E8A838", fontsize=7, va="top")
        ax.set_title(str(column), color=TEXT, fontsize=9)
        ax.set_ylabel("Count", color=MUTED, fontsize=8)
        ax.xaxis.grid(True, color=BORDER, linewidth=0.4)

    fig.suptitle("Numeric column distributions", color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def figure_to_base64(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight", facecolor=BG)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("ascii")

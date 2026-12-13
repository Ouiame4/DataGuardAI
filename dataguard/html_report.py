from __future__ import annotations

import html
import json
from typing import Any

from dataguard.charts import (
    BG, BORDER, TEXT, MUTED,
    figure_to_base64,
    missing_values_figure,
    numeric_distributions_figure,
    severity_figure,
)


def build_html_report(filename: str, df, profile: dict[str, Any], report: dict[str, Any]) -> str:
    missing_fig = missing_values_figure(profile)
    severity_fig = severity_figure(report)
    distribution_fig = numeric_distributions_figure(df)
    missing_img = figure_to_base64(missing_fig)
    severity_img = figure_to_base64(severity_fig)
    distribution_html = ""
    if distribution_fig is not None:
        distribution_img = figure_to_base64(distribution_fig)
        distribution_html = f'''<section><h2>Numeric distributions</h2><img class="chart wide" src="data:image/png;base64,{distribution_img}" alt="Numeric distributions"></section>'''

    import matplotlib.pyplot as plt
    plt.close(missing_fig)
    plt.close(severity_fig)
    if distribution_fig is not None:
        plt.close(distribution_fig)

    dataset_description = html.escape(str(report.get("dataset_description", "")))
    column_rows = []
    for column in report.get("columns", []):
        name = html.escape(str(column.get("name", "")))
        dtype = html.escape(str(column.get("dtype", "")))
        description = html.escape(str(column.get("description", "")))
        null_count = html.escape(str(column.get("null_count", "")))
        null_pct = html.escape(str(column.get("null_pct", "")))
        severity = html.escape(str(column.get("severity", "passed")).upper())
        issues = html.escape("; ".join(map(str, column.get("issues", []))) or "None detected")
        steps = "".join(
            f"<li><strong>{html.escape(str(step.get('text', '')))}</strong>"
            f"<code>{html.escape(str(step.get('command', '')))}</code></li>"
            for step in column.get("steps", []) if isinstance(step, dict)
        ) or "<li>No action needed</li>"
        column_rows.append(
            f"<tr><td><strong>{name}</strong><small>{description}</small></td>"
            f"<td>{dtype}</td><td>{null_count} ({null_pct}%)</td><td><span class='severity'>{severity}</span></td>"
            f"<td>{issues}<details><summary>Steps to fix</summary><ul>{steps}</ul></details></td></tr>"
        )

    actions = []
    for action in report.get("priority_actions", []):
        actions.append(
            "<article class='action'><div class='rank'>"
            + html.escape(str(action.get("rank", "")))
            + "</div><div><strong>"
            + html.escape(str(action.get("action", "")))
            + "</strong><small>"
            + html.escape(", ".join(map(str, action.get("columns_affected", []))))
            + "</small><code>"
            + html.escape(str(action.get("command", "")))
            + "</code></div></article>"
        )

    total_missing = int(sum(int(value) for value in profile["nulls"].values()))
    complete_rows = int(profile["null_complete"]["complete"])
    rows = int(profile["row_count"])
    duplicates = int(profile["duplicates"])
    total_issues = int(report.get("total_issues", len(report.get("columns", []))))

    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Data Quality Report</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0A0008;color:#F0D6E8;font:14px/1.6 Arial,sans-serif}}
header{{padding:28px 34px;background:#120010;border-bottom:1px solid {BORDER}}}header small{{color:#C070A0;text-transform:uppercase;letter-spacing:.15em}}
h1{{margin:8px 0;color:#FFD6EC;font-size:30px}}header p{{max-width:800px;color:#C080A0}}
main{{max-width:1440px;margin:auto;padding:28px 34px}}section{{margin-bottom:30px}}h2{{font-size:13px;text-transform:uppercase;letter-spacing:.14em;color:#C070A0;border-bottom:1px solid {BORDER};padding-bottom:8px}}
.metrics{{display:flex;flex-wrap:wrap;gap:34px;padding:18px 34px;background:#120010;border-bottom:1px solid {BORDER}}}.metric b{{display:block;font-size:26px;color:#FFD6EC}}.metric span{{font-size:11px;color:#C070A0;text-transform:uppercase}}
.charts{{display:grid;grid-template-columns:2fr 1fr;gap:16px}}.chart{{width:100%;background:#120010;padding:14px;border:1px solid {BORDER};border-radius:8px}}.wide{{display:block}}
table{{width:100%;border-collapse:collapse;background:#120010}}th,td{{padding:11px;text-align:left;vertical-align:top;border-bottom:1px solid #271020}}th{{font-size:10px;color:#C070A0;text-transform:uppercase}}td small{{display:block;color:#C080A0;margin-top:4px}}td code, .action code{{display:block;white-space:pre-wrap;overflow-wrap:anywhere;background:#1E0518;color:#FF9ECC;padding:7px;margin-top:7px;border-left:2px solid #8B2060}}
.severity{{font-size:10px;font-weight:bold;letter-spacing:.05em}}details{{margin-top:8px;color:#FF9ECC}}summary{{cursor:pointer}}.actions{{display:grid;gap:9px}}.action{{display:flex;gap:14px;padding:14px;background:#120010;border:1px solid {BORDER};border-radius:7px}}.rank{{width:28px;height:28px;flex-shrink:0;border-radius:50%;display:grid;place-items:center;background:#1E0518;color:#FF9ECC;font-weight:bold}}.action small{{display:block;color:#FF6EB4;margin-top:3px}}
@media(max-width:850px){{main{{padding:18px}}header{{padding:20px}}.charts{{grid-template-columns:1fr}}table{{font-size:12px}}th,td{{padding:7px}}}}
</style></head><body>
<header><small>Data Quality Report · {html.escape(filename)}</small><h1>{rows:,} rows × {int(profile['column_count'])} columns</h1><p>{dataset_description}</p></header>
<div class="metrics"><div class="metric"><b>{duplicates:,}</b><span>Duplicate rows</span></div><div class="metric"><b>{total_missing:,}</b><span>Missing values</span></div><div class="metric"><b>{complete_rows:,}</b><span>Complete rows</span></div><div class="metric"><b>{total_issues:,}</b><span>Issues</span></div></div>
<main><section><h2>Visualizations</h2><div class="charts"><img class="chart" src="data:image/png;base64,{missing_img}" alt="Missing values"><img class="chart" src="data:image/png;base64,{severity_img}" alt="Issue severity"></div></section>
{distribution_html}
<section><h2>Column analysis</h2><div style="overflow-x:auto"><table><thead><tr><th>Column</th><th>Type</th><th>Missing</th><th>Severity</th><th>Issues and cleaning steps</th></tr></thead><tbody>{''.join(column_rows)}</tbody></table></div></section>
<section><h2>Top 5 priority cleaning actions</h2><div class="actions">{''.join(actions)}</div></section>
</main></body></html>'''


def build_json_report(filename: str, profile: dict[str, Any], report: dict[str, Any]) -> str:
    payload = {
        "dataset": {
            "filename": filename,
            "rows": profile["row_count"],
            "columns_count": profile["column_count"],
            "columns": profile["columns"],
            "duplicate_rows": profile["duplicates"],
            "missing_values": int(sum(int(value) for value in profile["nulls"].values())),
        },
        "data_quality_report": report,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)

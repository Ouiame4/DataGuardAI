"""Construction des exports JSON et HTML autonomes."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone

import pandas as pd

from .charts import (
    correlation_heatmap_figure,
    figure_to_base64,
    issues_per_column_figure,
    missing_values_figure,
    severity_figure,
)
from .profile import profile_summary_for_ai


def build_json_report(profile: dict, report: dict | None, context_answer: str | None, provider_info: str | None) -> str:
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source_name": profile.get("source_name", ""),
            "rows": profile.get("row_count", 0),
            "columns": profile.get("column_count", 0),
            "duplicates": profile.get("duplicates", 0),
            "total_nulls": profile.get("total_nulls", 0),
            "total_null_pct": profile.get("total_null_pct", 0),
            "memory_usage_mb": profile.get("memory_usage_mb", 0),
        },
        "profile": profile_summary_for_ai(profile),
        "local_issue_counts": profile.get("issue_counts", {}),
        "ai_context": context_answer,
        "ai_report": report,
        "provider": provider_info,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def build_html_report(
    profile: dict,
    report: dict | None,
    context_answer: str | None,
    provider_info: str | None,
    df: pd.DataFrame,
) -> str:
    figures = {
        "missing": figure_to_base64(missing_values_figure(profile)),
        "issues": figure_to_base64(issues_per_column_figure(profile)),
    }
    severity = severity_figure(report) if report else None
    if severity is not None:
        figures["severity"] = figure_to_base64(severity)
    correlation = correlation_heatmap_figure(df)
    if correlation is not None:
        figures["correlation"] = figure_to_base64(correlation)

    esc = html.escape
    column_rows = []
    for column in (report or {}).get("columns", []):
        issue_text = ", ".join(str(issue) for issue in column.get("issues", [])) or "Aucun"
        column_rows.append(
            "<tr>"
            f"<td>{esc(str(column.get('name', '')))}</td>"
            f"<td>{esc(str(column.get('severity', 'passed')))}</td>"
            f"<td>{esc(issue_text)}</td>"
            f"<td>{esc(str(column.get('recommendation', '')))}</td>"
            "</tr>"
        )
    action_items = "".join(
        f"<li><strong>{int(action.get('rank', index))}.</strong> {esc(str(action.get('action', '')))}</li>"
        for index, action in enumerate((report or {}).get("priority_actions", []), start=1)
    )
    chart_blocks = "".join(
        f'<section><h2>{esc(title)}</h2><img alt="{esc(title)}" src="data:image/png;base64,{image}" /></section>'
        for key, title in (("missing", "Valeurs manquantes"), ("issues", "Problèmes par colonne"), ("severity", "Sévérité IA"), ("correlation", "Corrélations"))
        if (image := figures.get(key))
    )
    context_html = esc(context_answer or "Aucune analyse contextuelle IA n'a été générée.").replace("\n", "<br>")
    provider_html = esc(provider_info or "Aucun fournisseur IA utilisé.")
    rows = int(profile.get("row_count", 0))
    cols = int(profile.get("column_count", 0))
    nulls = int(profile.get("total_nulls", 0))
    duplicates = int(profile.get("duplicates", 0))
    title = esc(str(profile.get("source_name") or "Jeu de données"))
    description = esc(str((report or {}).get("dataset_description", "")))

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rapport DataGuard AI · {title}</title>
<style>
:root{{--bg:#f4f6fb;--panel:#fff;--text:#192334;--muted:#607086;--accent:#3157d5;--border:#e1e7f0}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.6 Arial,sans-serif}}
main{{max-width:1100px;margin:32px auto;padding:0 22px}}header{{padding:28px;background:#182544;color:#fff;border-radius:18px}}
header h1{{margin:0 0 6px}}header p{{color:#d7e0f5;margin:0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:18px 0}}
.metric,section{{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px;margin:14px 0}}
.metric strong{{display:block;font-size:26px;color:var(--accent)}}h2{{font-size:19px;margin:0 0 12px}}h3{{margin-bottom:8px}}.muted{{color:var(--muted)}}
img{{display:block;max-width:100%;height:auto;margin:12px auto;border-radius:8px}}table{{width:100%;border-collapse:collapse;font-size:14px;display:block;overflow-x:auto}}
th,td{{text-align:left;padding:10px;border-bottom:1px solid var(--border);vertical-align:top}}th{{background:#eef2fb}}
li{{margin:8px 0}}.context{{white-space:normal}}footer{{color:var(--muted);font-size:12px;padding:18px 0}}
@media print{{body{{background:white}}main{{margin:0 auto}}header,section,.metric{{break-inside:avoid}}}}
</style></head><body><main>
<header><h1>🛡️ DataGuard AI</h1><p>Rapport de qualité des données · {title}</p></header>
<div class="metrics">
<div class="metric"><span class="muted">Lignes</span><strong>{rows:,}</strong></div>
<div class="metric"><span class="muted">Colonnes</span><strong>{cols:,}</strong></div>
<div class="metric"><span class="muted">Valeurs manquantes</span><strong>{nulls:,}</strong></div>
<div class="metric"><span class="muted">Doublons exacts</span><strong>{duplicates:,}</strong></div>
</div>
<section><h2>Profil local</h2><p>Cellules manquantes : {profile.get('total_null_pct', 0):.2f} % · Lignes complètes : {profile.get('complete_rows', 0):,} · Mémoire estimée : {profile.get('memory_usage_mb', 0):.2f} Mo.</p>
<p class="muted">L'analyse locale est calculée à partir du fichier importé.</p></section>
<section><h2>Synthèse IA</h2><p>{description}</p><div class="context">{context_html}</div><p class="muted">{provider_html}</p></section>
<section><h2>Analyse des colonnes</h2>{'<p>Aucun rapport IA généré.</p>' if not column_rows else '<table><thead><tr><th>Colonne</th><th>Sévérité</th><th>Problèmes</th><th>Recommandation</th></tr></thead><tbody>' + ''.join(column_rows) + '</tbody></table>'}</section>
<section><h2>Actions prioritaires</h2>{'<p>Aucune action IA générée.</p>' if not action_items else '<ol>' + action_items + '</ol>'}</section>
{chart_blocks}
<footer>Généré par DataGuard AI · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Vérifiez les recommandations avant toute modification de données.</footer>
</main></body></html>"""

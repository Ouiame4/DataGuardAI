from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from dataguard.ai import AIProviderError, generate_with_fallback, parse_json_response, validate_report
from dataguard.charts import missing_values_figure, numeric_distributions_figure, severity_figure
from dataguard.html_report import build_html_report, build_json_report
from dataguard.profile import build_dataset_profile, build_context_prompt, build_report_prompt


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

st.set_page_config(page_title="DataGuard AI", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1450px; padding-top: 1.6rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {background:#f7f8fc; padding:12px 14px; border:1px solid #e7ebf2; border-radius:10px;}
    .subtle {color:#667085; font-size:.88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ DataGuard AI")
st.caption("Analyse de la qualité des données · Profiling, détection des anomalies et recommandations de nettoyage")

with st.sidebar:
    st.header("Importer un dataset")
    uploaded_file = st.file_uploader(
        "Choisir un fichier CSV",
        type=["csv"],
        help="Fichiers CSV uniquement · Taille maximale : 50 MB.",
    )

if uploaded_file is None:
    st.info("Importe ton fichier CSV pour commencer l’analyse de sa qualité.")
    st.markdown(
        "**Workflow**\n\n"
        "1. Profiling avec Pandas : dimensions, types, valeurs manquantes, doublons et échantillons.\n"
        "2. Analyse IA du contexte et des risques de qualité pertinents pour le dataset importé.\n"
        "3. Génération d’un rapport JSON détaillé, colonne par colonne, avec cinq actions prioritaires.\n"
        "4. Dashboard interactif et export HTML/JSON."
    )
    st.stop()

raw_bytes = uploaded_file.getvalue()
if len(raw_bytes) > 50 * 1024 * 1024:
    st.error("Le fichier dépasse la limite de 50 MB.")
    st.stop()

try:
    df = pd.read_csv(uploaded_file, low_memory=False)
except UnicodeDecodeError:
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin-1", low_memory=False)
    except Exception as exc:
        st.error(f"Impossible de lire le fichier CSV : {exc}")
        st.stop()
except Exception as exc:
    st.error(f"Impossible de lire le fichier CSV : {exc}")
    st.stop()

if df.empty or df.shape[1] == 0:
    st.error("Le dataset est vide ou ne contient aucune colonne exploitable.")
    st.stop()

profile = build_dataset_profile(df)
file_key = f"{uploaded_file.name}:{len(raw_bytes)}:{hash(raw_bytes)}"
if st.session_state.get("file_key") != file_key:
    st.session_state["file_key"] = file_key
    st.session_state.pop("ai_report", None)
    st.session_state.pop("context_answer", None)
    st.session_state.pop("provider_info", None)
    st.session_state.pop("ai_error", None)

st.subheader("Vue d’ensemble du dataset")
metric_cols = st.columns(4)
metric_cols[0].metric("Lignes", f"{profile['row_count']:,}")
metric_cols[1].metric("Colonnes", f"{profile['column_count']:,}")
metric_cols[2].metric("Valeurs manquantes", f"{sum(profile['nulls'].values()):,}")
metric_cols[3].metric("Lignes dupliquées", f"{profile['duplicates']:,}")

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Valeurs manquantes par colonne")
    fig = missing_values_figure(profile)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
with right:
    st.subheader("Aperçu du dataset")
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

with st.expander("Détails du profiling"):
    profile_rows = []
    for column in df.columns:
        series = df[column]
        profile_rows.append({
            "Colonne": str(column),
            "Type de données": str(series.dtype),
            "Valeurs manquantes": int(series.isna().sum()),
            "% manquantes": round(float(series.isna().mean() * 100), 1),
            "Valeurs distinctes": int(series.nunique(dropna=True)),
        })
    st.dataframe(pd.DataFrame(profile_rows), use_container_width=True, hide_index=True)
    if profile["format_issues"]:
        st.write("**Incohérences de format détectées**")
        st.json(profile["format_issues"])
    if profile["negative_issues"]:
        st.write("**Valeurs négatives détectées**")
        st.json(profile["negative_issues"])

st.divider()
st.header("Analyse Data Quality avec l’IA")
st.markdown(
    "L'agent analyse d'abord le contexte du dataset à partir de son profil, puis génère un rapport JSON détaillé "
    "avec les problèmes détectés, leur niveau de sévérité et cinq actions de nettoyage prioritaires."
)
st.info(
    "Pour respecter la confidentialité, le fichier complet n'est pas envoyé au modèle. "
    "Seuls les statistiques, les noms/types de colonnes, les problèmes pré-détectés et jusqu'à 3 valeurs d'exemple par colonne sont transmis."
)
consent = st.checkbox(
    "J'autorise l'envoi de ces statistiques et exemples limités au fournisseur IA configuré dans .env.",
    value=False,
)

if st.button("Analyser le dataset avec l'IA", type="primary", disabled=not consent):
    try:
        with st.spinner("Étape 1/2 : analyse du contexte Data Quality..."):
            context_prompt = build_context_prompt(profile)
            context_response = generate_with_fallback(context_prompt)

        with st.spinner("Étape 2/2 : génération du rapport Data Quality..."):
            report_prompt = build_report_prompt(profile)
            report_response = generate_with_fallback(report_prompt, json_mode=True)
            report = parse_json_response(report_response.text)
            report = validate_report(report, [str(col) for col in df.columns])

        st.session_state["context_answer"] = context_response.text
        st.session_state["ai_report"] = report
        st.session_state["provider_info"] = {
            "context_provider": context_response.provider,
            "context_model": context_response.model,
            "report_provider": report_response.provider,
            "report_model": report_response.model,
            "fallback_used": context_response.fallback_used or report_response.fallback_used,
            "fallback_reason": report_response.fallback_reason or context_response.fallback_reason,
        }
        st.session_state.pop("ai_error", None)
    except AIProviderError as exc:
        st.session_state["ai_error"] = str(exc)
        st.session_state.pop("ai_report", None)
    except Exception as exc:
        st.session_state["ai_error"] = f"Erreur inattendue : {exc}"
        st.session_state.pop("ai_report", None)

if st.session_state.get("ai_error"):
    st.error(st.session_state["ai_error"])

report = st.session_state.get("ai_report")
if report:
    provider_info = st.session_state.get("provider_info", {})
    st.success(
        f"Rapport généré · Contexte : {provider_info.get('context_provider', 'N/A')} "
        f"· Rapport : {provider_info.get('report_provider', 'N/A')}"
    )
    if provider_info.get("fallback_used"):
        st.warning("Gemini était indisponible. OpenRouter a été utilisé en secours.")
        if provider_info.get("fallback_reason"):
            st.caption(f"Motif du fallback : {provider_info['fallback_reason']}")

    with st.expander("Étape 1 · Analyse du contexte et des risques de Data Quality"):
        st.markdown(st.session_state.get("context_answer", "Aucun résultat."))

    st.subheader("Description du dataset")
    st.write(report.get("dataset_description", "Description non fournie."))

    st.subheader(f"Analyse détaillée par colonne ({len(report.get('columns', []))} colonnes)")
    column_data = []
    for item in report.get("columns", []):
        column_data.append({
            "Colonne": item.get("name", ""),
            "Type": item.get("dtype", ""),
            "Valeurs manquantes": f"{item.get('null_count', 0)} ({item.get('null_pct', 0)}%)",
            "Sévérité": str(item.get("severity", "passed")).upper(),
            "Problèmes détectés": "; ".join(item.get("issues", [])) or "Aucun problème détecté",
        })
    st.dataframe(pd.DataFrame(column_data), use_container_width=True, hide_index=True)

    for item in report.get("columns", []):
        name = str(item.get("name", "Unnamed column"))
        with st.expander(f"{name} · {str(item.get('severity', 'passed')).upper()}"):
            st.write(item.get("description", ""))
            if item.get("issues"):
                st.markdown("**Problèmes détectés**")
                for issue in item["issues"]:
                    st.write(f"- {issue}")
            if item.get("steps"):
                st.markdown("**Étapes de correction suggérées**")
                for step in item["steps"]:
                    st.write(step.get("text", ""))
                    if step.get("command"):
                        st.code(step["command"], language="python")
            if not item.get("issues") and not item.get("steps"):
                st.success("Aucun problème signalé pour cette colonne.")

    st.subheader("Répartition des niveaux de sévérité")
    fig_severity = severity_figure(report)
    st.pyplot(fig_severity, use_container_width=True)
    plt.close(fig_severity)

    fig_distributions = numeric_distributions_figure(df)
    if fig_distributions is not None:
        st.subheader("Distribution des colonnes numériques")
        st.pyplot(fig_distributions, use_container_width=True)
        plt.close(fig_distributions)

    st.subheader("Les 5 actions de nettoyage prioritaires")
    for action in sorted(report.get("priority_actions", []), key=lambda item: item.get("rank", 999)):
        with st.container(border=True):
            st.markdown(f"**{action.get('rank', '')}. {action.get('action', '')}**")
            affected = ", ".join(map(str, action.get("columns_affected", [])))
            if affected:
                st.caption(f"Colonnes concernées : {affected}")
            if action.get("command"):
                st.code(action["command"], language="python")

    st.divider()
    st.subheader("Exporter le rapport")
    json_report = build_json_report(uploaded_file.name, profile, report)
    html_report = build_html_report(uploaded_file.name, df, profile, report)
    export_col1, export_col2 = st.columns(2)
    with export_col1:
        st.download_button(
            "Télécharger le rapport JSON",
            data=json_report,
            file_name=f"{Path(uploaded_file.name).stem}_data_quality_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with export_col2:
        st.download_button(
            "Télécharger le dashboard HTML",
            data=html_report.encode("utf-8"),
            file_name=f"{Path(uploaded_file.name).stem}_data_quality_dashboard.html",
            mime="text/html",
            use_container_width=True,
        )

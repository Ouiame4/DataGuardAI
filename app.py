"""Interface Streamlit de DataGuard AI."""
from __future__ import annotations

import hashlib

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dataguard.ai import AIProviderError, chat_answer, generate_report, generate_with_fallback
from dataguard.charts import (
    correlation_heatmap_figure,
    issues_per_column_figure,
    missing_values_figure,
    numeric_distributions_figure,
    outliers_boxplot_figure,
    severity_figure,
)
from dataguard.config import describe_providers, get_provider_configs
from dataguard.html_report import build_html_report, build_json_report
from dataguard.loader import SUPPORTED_EXTENSIONS, load_any_file
from dataguard.profile import build_dataset_profile
from dataguard.prompts import build_context_prompt

st.set_page_config(page_title="DataGuard AI", page_icon="🛡️", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 3rem; max-width: 1500px;}
    .dg-subtitle {color: #718096; margin-top: -10px; margin-bottom: 22px;}
    .dg-note {font-size: .9rem; color: #718096;}
    div[data-testid="stMetric"] {background: rgba(125, 140, 165, .08); padding: 14px; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)

_DEFAULTS = {
    "upload_key": None,
    "frames": None,
    "source_name": None,
    "source_format": None,
    "load_notes": [],
    "selected_sheet": None,
    "profile_key": None,
    "profile": None,
    "context_answer": None,
    "ai_report": None,
    "provider_info": None,
    "ai_error": None,
    "consent": False,
    "chat_history": [],
    "load_error": None,
}
for _key, _value in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


def _reset_ai_state() -> None:
    st.session_state.context_answer = None
    st.session_state.ai_report = None
    st.session_state.provider_info = None
    st.session_state.ai_error = None
    st.session_state.chat_history = []


def _display_dataframe(frame: pd.DataFrame, height: int | None = None, **kwargs):
    """Compatibilité Streamlit récent (width) et versions plus anciennes."""
    try:
        return st.dataframe(frame, width="stretch", height=height, **kwargs)
    except TypeError:
        return st.dataframe(frame, use_container_width=True, height=height, **kwargs)


def _download_button(label: str, **kwargs):
    """Compatibilité avec les versions Streamlit utilisant width ou use_container_width."""
    try:
        return st.download_button(label, width="stretch", **kwargs)
    except TypeError:
        return st.download_button(label, use_container_width=True, **kwargs)


def _render_figure(figure) -> None:
    if figure is not None:
        st.pyplot(figure, clear_figure=False)
        plt.close(figure)


def _provider_summary(response) -> str:
    detail = f"{response.provider} · `{response.model}`"
    if response.fallback_used:
        detail += " · fournisseur de secours utilisé"
        if response.fallback_reason:
            detail += f" · motif : {response.fallback_reason}"
    return detail


def _run_analysis(profile: dict) -> None:
    st.session_state.ai_error = None
    context_response = None
    report_response = None

    with st.spinner("Analyse des principaux risques…"):
        try:
            context_response = generate_with_fallback(build_context_prompt(profile), json_mode=False)
            st.session_state.context_answer = context_response.text
        except AIProviderError as exc:
            st.session_state.ai_error = f"Synthèse contextuelle : {exc}"

    with st.spinner("Génération du rapport détaillé…"):
        try:
            report, report_response = generate_report(profile)
            st.session_state.ai_report = report
        except AIProviderError as exc:
            existing = st.session_state.ai_error
            st.session_state.ai_error = f"{existing}\nRapport détaillé : {exc}" if existing else f"Rapport détaillé : {exc}"

    parts = []
    if context_response:
        parts.append("Synthèse : " + _provider_summary(context_response))
    if report_response:
        parts.append("Rapport : " + _provider_summary(report_response))
    st.session_state.provider_info = " | ".join(parts) if parts else None


def _handle_chat(profile: dict, question: str) -> None:
    if not st.session_state.consent:
        st.warning("Active d'abord le consentement dans la barre latérale. Aucune donnée n'a été envoyée.")
        return

    st.session_state.chat_history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analyse de la question…"):
            try:
                response = chat_answer(profile, st.session_state.chat_history[:-1], question)
                st.markdown(response.text)
                st.session_state.chat_history.append({"role": "assistant", "content": response.text})
                st.caption(_provider_summary(response))
            except AIProviderError as exc:
                st.error(str(exc))


def _render_ai_report(report: dict) -> None:
    st.markdown(f"**Description :** {report.get('dataset_description', 'Non fournie')}")
    table = []
    for column in report.get("columns", []):
        table.append({
            "Colonne": column.get("name", ""),
            "Type": column.get("dtype", ""),
            "Sévérité": column.get("severity", "passed"),
            "Problèmes": " ; ".join(column.get("issues", [])) or "Aucun signalé",
            "Recommandation": column.get("recommendation", ""),
        })
    if table:
        _display_dataframe(pd.DataFrame(table), height=420)

    st.markdown("#### Actions prioritaires")
    for action in report.get("priority_actions", []):
        st.markdown(f"**{action.get('rank', '•')}.** {action.get('action', '')}")
    st.caption(f"Problèmes signalés par l'IA : {report.get('total_issues', 'non précisé')}")


# Barre latérale : import, feuilles, confidentialité et fournisseurs.
with st.sidebar:
    st.title("🛡️ DataGuard AI")
    st.caption("Analyse de la qualité des données assistée par IA")
    st.divider()
    uploaded = st.file_uploader(
        "Importer un fichier de données",
        type=None,
        accept_multiple_files=False,
        help="Importe un CSV, Excel, JSON, Parquet, Feather, Pickle ou fichier texte délimité.",
        key="data_file",
    )

    if uploaded is not None:
        upload_key = getattr(uploaded, "file_id", None) or hashlib.sha256(
            f"{uploaded.name}:{uploaded.size}".encode("utf-8")
        ).hexdigest()
        if upload_key != st.session_state.upload_key:
            try:
                loaded = load_any_file(uploaded.name, uploaded.getvalue())
                st.session_state.frames = loaded.frames
                st.session_state.source_name = loaded.source_name
                st.session_state.source_format = loaded.format
                st.session_state.load_notes = loaded.notes
                st.session_state.upload_key = upload_key
                st.session_state.selected_sheet = next(iter(loaded.frames))
                st.session_state.profile_key = None
                st.session_state.profile = None
                st.session_state.load_error = None
                st.session_state.pop("sheet_selector", None)
                _reset_ai_state()
            except Exception as exc:  # noqa: BLE001
                st.session_state.frames = None
                st.session_state.source_name = None
                st.session_state.profile = None
                st.session_state.upload_key = upload_key
                st.session_state.load_error = str(exc)
                _reset_ai_state()

    if st.session_state.load_error:
        st.error(st.session_state.load_error)

    frames = st.session_state.frames
    if frames:
        if len(frames) > 1:
            selected_sheet = st.selectbox("Feuille à analyser", list(frames), key="sheet_selector")
        else:
            selected_sheet = next(iter(frames))
            st.caption(f"Feuille : {selected_sheet}")
        st.session_state.selected_sheet = selected_sheet
        df = frames[selected_sheet]
        profile_key = f"{st.session_state.upload_key}:{selected_sheet}"
        if st.session_state.profile_key != profile_key or st.session_state.profile is None:
            st.session_state.profile = build_dataset_profile(df, st.session_state.source_name or "")
            st.session_state.profile_key = profile_key
            _reset_ai_state()

        st.success(f"{df.shape[0]:,} lignes · {df.shape[1]:,} colonnes")
        st.caption(f"Format détecté : {st.session_state.source_format}")
        for note in st.session_state.load_notes:
            st.caption(f"ℹ️ {note}")

    st.divider()
    st.subheader("Confidentialité")
    st.checkbox(
        "J'autorise l'envoi du profil agrégé à un fournisseur d'IA pour l'analyse et le chat.",
        key="consent",
        help="Aucune ligne brute du fichier n'est transmise. Le consentement est désactivé par défaut.",
    )
    st.caption("Sans consentement, le profilage local reste disponible et aucune requête IA n'est lancée.")

    st.divider()
    st.subheader("Modèle IA")
    for description in describe_providers():
        st.caption(description)
    configured_count = sum(provider.configured for provider in get_provider_configs())
    if configured_count:
        st.success("Modèle IA configuré")
    else:
        st.warning("Clé OpenRouter absente. Configure OPENROUTER_API_KEY dans .env pour activer l'IA.")

    if st.button("Effacer l'historique du chat", use_container_width=True):
        st.session_state.chat_history = []

st.title("DataGuard AI")
st.markdown("<p class='dg-subtitle'>Profilez vos données, détectez les anomalies et obtenez des recommandations de nettoyage.</p>", unsafe_allow_html=True)

if not st.session_state.frames:
    st.info("Importe un fichier depuis la barre latérale pour commencer.")
    st.markdown("### Formats pris en charge")
    st.write(", ".join(f"`{extension}`" for extension in sorted(SUPPORTED_EXTENSIONS)))
    st.markdown(
        """
        **Étapes :**
        1. Importe un fichier de données.
        2. Consulte le profil calculé localement : valeurs manquantes, doublons, types et valeurs extrêmes.
        3. Active le consentement pour lancer l'analyse IA ou poser des questions dans le chat.
        4. Exporte le rapport en JSON ou en HTML.

        **Note de sécurité :** les fichiers Pickle (`.pkl`, `.pickle`) ne doivent provenir que de sources de confiance.
        """
    )
    st.stop()

current_df = st.session_state.frames[st.session_state.selected_sheet]
profile = st.session_state.profile

# Indicateurs globaux calculés localement.
metric_columns = st.columns(5)
metric_columns[0].metric("Lignes", f"{profile['row_count']:,}")
metric_columns[1].metric("Colonnes", f"{profile['column_count']:,}")
metric_columns[2].metric("Cellules manquantes", f"{profile['total_nulls']:,}", f"{profile['total_null_pct']:.1f} %")
metric_columns[3].metric("Doublons exacts", f"{profile['duplicates']:,}")
metric_columns[4].metric("Mémoire estimée", f"{profile['memory_usage_mb']:.2f} Mo")


tab_overview, tab_quality, tab_charts, tab_ai, tab_export = st.tabs(
    ["📋 Aperçu", "🔍 Qualité", "📊 Graphiques", "🤖 Analyse IA", "📦 Export"]
)

with tab_overview:
    st.subheader("Aperçu du jeu de données")
    st.caption(f"Fichier : {st.session_state.source_name} · Format : {st.session_state.source_format}")
    _display_dataframe(current_df.head(250), height=440)
    if len(current_df) > 250:
        st.caption("Aperçu limité aux 250 premières lignes. Le profilage utilise l'ensemble du jeu de données.")
    dtype_table = pd.DataFrame([
        {"Colonne": column["name"], "Type détecté": column["dtype"], "Valeurs distinctes": column["distinct"]}
        for column in profile["columns"]
    ])
    st.markdown("#### Types et cardinalité")
    _display_dataframe(dtype_table, height=320)

with tab_quality:
    st.subheader("Résultats du profilage local")
    severity = profile["issue_counts"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Critiques", severity["critical"])
    c2.metric("Modérés", severity["moderate"])
    c3.metric("Mineurs", severity["minor"])

    if profile["dataset_issues"]:
        st.markdown("#### Problèmes au niveau du jeu de données")
        for issue in profile["dataset_issues"]:
            st.warning(f"**{issue['type']}** · {issue['message']}")

    st.markdown("#### Détail par colonne")
    any_issue = False
    for column in profile["columns"]:
        if not column["issues"]:
            continue
        any_issue = True
        with st.expander(f"{column['name']} · {len(column['issues'])} problème(s)"):
            st.write(f"Type : `{column['dtype']}` · Manquants : {column['nulls']} ({column['null_pct']:.2f} %) · Distincts : {column['distinct']}")
            if column.get("stats"):
                st.json(column["stats"])
            for issue in column["issues"]:
                symbol = {"critical": "🔴", "moderate": "🟠", "minor": "🟡"}.get(issue["severity"], "⚪")
                st.markdown(f"{symbol} **{issue['type']}** · *{issue['severity']}* · {issue['message']}")
    if not any_issue and not profile["dataset_issues"]:
        st.success("Aucun problème de qualité détecté par les contrôles locaux.")
    st.caption("Les anomalies comme les valeurs négatives ou extrêmes doivent être interprétées selon le contexte métier.")

with tab_charts:
    st.subheader("Visualisations")
    left, right = st.columns(2)
    with left:
        _render_figure(missing_values_figure(profile))
        _render_figure(issues_per_column_figure(profile))
    with right:
        if st.session_state.ai_report:
            _render_figure(severity_figure(st.session_state.ai_report))
        correlation = correlation_heatmap_figure(current_df)
        if correlation is not None:
            _render_figure(correlation)
        else:
            st.info("La matrice de corrélation nécessite au moins deux colonnes numériques.")
    distributions = numeric_distributions_figure(current_df)
    if distributions is not None:
        _render_figure(distributions)
    else:
        st.info("Aucune colonne numérique à représenter.")
    outliers = outliers_boxplot_figure(current_df)
    if outliers is not None:
        _render_figure(outliers)

with tab_ai:
    st.subheader("Analyse IA du profil")
    st.caption("Seul le profil agrégé est envoyé au fournisseur IA : dimensions, types, statistiques, problèmes et quelques exemples courts.")
    if not st.session_state.consent:
        st.info("Active le consentement dans la barre latérale pour autoriser les requêtes IA.")
    else:
        if st.button("🚀 Lancer l'analyse automatique", type="primary"):
            _run_analysis(profile)
        if st.session_state.ai_error:
            st.error(st.session_state.ai_error)
        if st.session_state.context_answer:
            st.markdown("### Synthèse des risques")
            st.markdown(st.session_state.context_answer)
        if st.session_state.ai_report:
            st.markdown("### Rapport détaillé")
            _render_ai_report(st.session_state.ai_report)
        if st.session_state.provider_info:
            st.caption(st.session_state.provider_info)

with tab_export:
    st.subheader("Exporter le rapport")
    st.write("L'export JSON contient le profil local. Le rapport HTML intègre les graphiques et les résultats IA lorsqu'ils sont disponibles.")
    json_report = build_json_report(
        profile,
        st.session_state.ai_report,
        st.session_state.context_answer,
        st.session_state.provider_info,
    )
    _download_button(
        "⬇️ Télécharger le rapport JSON",
        data=json_report,
        file_name="dataguard_rapport.json",
        mime="application/json",
    )
    html_report = build_html_report(
        profile,
        st.session_state.ai_report,
        st.session_state.context_answer,
        st.session_state.provider_info,
        current_df,
    )
    _download_button(
        "⬇️ Télécharger le rapport HTML",
        data=html_report,
        file_name="dataguard_rapport.html",
        mime="text/html",
    )

# Chat placé hors des onglets pour garder une barre de saisie accessible en bas de page.
st.divider()
st.subheader("💬 Assistant chat")
st.caption("Pose des questions sur la structure et les problèmes détectés. L'IA n'a pas accès aux lignes brutes du fichier.")
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
question = st.chat_input("Pose une question sur tes données…")
if question:
    _handle_chat(profile, question)

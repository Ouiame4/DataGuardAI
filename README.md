# DataGuard AI 🛡️

DataGuard AI est une application **Streamlit** qui profile des jeux de données tabulaires, détecte les problèmes courants de qualité et utilise un modèle d'IA pour expliquer les résultats, proposer des actions de nettoyage et répondre aux questions via un chat.

## Fonctionnalités

- **Import multi-format** : CSV, TSV, TXT délimité, Excel (`.xlsx`, `.xlsm`, `.xls`), JSON, Parquet, Feather et Pickle.
- **Détection automatique** de l'encodage et du séparateur pour les fichiers texte.
- **Gestion des classeurs Excel** avec sélection de feuille.
- **Profilage local** : dimensions, types, valeurs manquantes, doublons exacts, espaces parasites, variations de casse, caractères spéciaux, valeurs négatives, infinis, valeurs aberrantes avec la méthode IQR, colonnes constantes et forte cardinalité.
- **Assistant IA** : synthèse des principaux risques, rapport structuré par colonne et cinq actions prioritaires.
- **Chat** : questions/réponses à partir du profil agrégé.
- **Graphiques** : valeurs manquantes, problèmes par colonne, distributions, boîtes à moustaches, corrélations et sévérités estimées par l'IA.
- **Exports** : rapport JSON et rapport HTML autonome avec graphiques intégrés.

> **Limite de l'import :** le sélecteur Streamlit accepte tout fichier, mais l'application ne peut analyser que les formats tabulaires pris en charge ci-dessus. Pour une extension inconnue, elle tente de lire le contenu comme texte délimité ou JSON. Un PDF, une image, un document Word ou un fichier binaire arbitraire n'est pas automatiquement converti en table.

## Modèle IA 

DataGuard AI utilise **un seul modèle via OpenRouter**, avec l'identifiant `z-ai/glm-5.3:free`. C'est un modèle de raisonnement gratuit avec une fenêtre de contexte annoncée de 1 million de tokens et une prise en charge des sorties structurées JSON. Il n'y a pas de bascule vers Gemini, Groq, un routeur de modèles ou un fournisseur payant.

Ce modèle sert à produire la synthèse, le rapport de qualité structuré et les réponses du chat. Le profilage statistique et la détection des anomalies restent effectués localement avec Pandas : l'IA interprète les résultats et recommande les actions à mener.

L'accès gratuit est soumis à des limites de débit et de disponibilité. La disponibilité du modèle gratuit et ses limites dépendent du fournisseur qui le sert. En cas de limite atteinte ou d'indisponibilité, l'IA affichera une erreur et ne passera pas à un autre modèle.

## Confidentialité

Le profilage est effectué localement avec Pandas. **Aucune ligne brute du fichier n'est envoyée au fournisseur IA.** Après activation explicite du consentement dans la barre latérale, l'application transmet un profil agrégé contenant notamment les noms et types de colonnes, des statistiques, les anomalies détectées et jusqu'à trois valeurs d'exemple par colonne. Ces exemples peuvent contenir des données sensibles : vérifie le profil avant d'autoriser l'envoi.

Le consentement est désactivé par défaut. Désactive-le pour conserver un usage entièrement local.

## Sécurité des fichiers Pickle

Les fichiers `.pkl` et `.pickle` peuvent exécuter du code pendant leur chargement. N'importe jamais de fichier Pickle provenant d'une source non fiable. Préfère CSV, JSON ou Parquet lorsque c'est possible.

## Installation sous Windows

Python 3.10 ou supérieur est recommandé.

```powershell
cd DataGuardAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Renseigne ta clé OpenRouter dans `.env` :

```dotenv
OPENROUTER_API_KEY=ta_cle_openrouter
OPENROUTER_MODEL=z-ai/glm-5.3:free
```dotenv
GEMINI_API_KEY=ta_cle_api
GEMINI_MODEL=gemini-3.5-flash

# Facultatif : fournisseur de secours
OPENROUTER_API_KEY=ta_cle_openrouter
OPENROUTER_MODEL=deepseek/deepseek-chat-v3-0324:free

# Secours supplémentaire optionnel (Groq)
# GROQ_API_KEY=ta_cle_groq
# GROQ_MODEL=llama-3.3-70b-versatile

# Endpoint local compatible OpenAI (exemple Ollama) : une clé "local" est utilisée si elle est omise
# OPENAI_BASE_URL=http://localhost:11434/v1
# OPENAI_MODEL=llama3.2
```

Puis démarre l'application :

```powershell
python -m streamlit run app.py
```

## Installation sous macOS / Linux

```bash
cd DataGuardAI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python -m streamlit run app.py
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Les tests sont locaux et ne nécessitent aucune clé API. Certains formats optionnels nécessitent leurs dépendances correspondantes, installées avec `requirements.txt`.

## Arborescence

```text
DataGuardAI/
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── dataguard/
│   ├── __init__.py
│   ├── config.py
│   ├── loader.py
│   ├── profile.py
│   ├── prompts.py
│   ├── ai.py
│   ├── charts.py
│   └── html_report.py
└── tests/
    ├── test_loader.py
    ├── test_profile.py
    ├── test_ai.py
    └── test_reports.py
```

## Références des modèles

- OpenRouter, modèles gratuits : https://openrouter.ai/collections/free-models

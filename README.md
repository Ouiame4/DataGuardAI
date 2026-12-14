# DataGuard AI

DataGuard AI est une application développée avec Streamlit qui permet de profiler des jeux de données CSV, de détecter les problèmes courants de qualité des données et d'utiliser un modèle d'IA pour expliquer les résultats et recommander des actions de nettoyage.

## Fonctionnalités

- Importer un fichier CSV depuis la barre latérale de Streamlit.
- Examiner les dimensions du jeu de données, les noms des colonnes et leurs types de données.
- Analyser les valeurs manquantes, les lignes dupliquées et les valeurs d'exemple.
- Détecter les incohérences de format, les espaces en début et en fin de texte, les variations de casse, les caractères spéciaux, les valeurs négatives et les valeurs numériques infinies.
- Demander à un modèle d'IA d'identifier les risques liés à la qualité des données les plus pertinents pour le jeu de données importé, sans supposer un secteur d'activité particulier.
- Générer un rapport JSON structuré contenant une description du jeu de données, une analyse détaillée de chaque colonne, des niveaux de gravité et exactement cinq actions prioritaires de nettoyage.
- Explorer des graphiques présentant les valeurs manquantes, la gravité des problèmes détectés et la distribution des variables numériques.
- Exporter le rapport au format JSON ou sous forme de tableau de bord HTML interactif.

## Fournisseurs d'IA

DataGuard AI essaie d'abord d'utiliser Gemini. Si Gemini n'est pas disponible, l'application utilise OpenRouter comme solution de secours.

Les clés API sont récupérées depuis le fichier `.env` local et ne sont jamais affichées dans l'application.

Exemple de configuration :

```env
GEMINI_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openrouter/free
```

La disponibilité des modèles gratuits, les quotas et les identifiants des modèles peuvent évoluer. Si un modèle n'est plus disponible, consulte la documentation officielle du fournisseur concerné.

## Gestion des données

Le jeu de données importé est traité localement à l'aide de Pandas. Le fichier complet n'est jamais envoyé au fournisseur d'IA.

Après avoir obtenu le consentement de l'utilisateur, l'application transmet uniquement un profil agrégé contenant :

- Les noms des colonnes et leurs types de données.
- Les statistiques issues du profilage.
- Les résumés des problèmes détectés.
- Jusqu'à trois valeurs d'exemple par colonne.

Évite d'utiliser des données confidentielles ou personnelles avec des services d'IA hébergés, sauf si les conditions de traitement des données du fournisseur sont adaptées à cet usage.

## Prérequis

- Windows 10/11 (64 bits).
- Python 3.12 (64 bits).
- Une connexion Internet pour les requêtes vers les services d'IA hébergés.
- Une clé API Gemini, une clé API OpenRouter ou les deux.

## Installation sous Windows

Ouvre PowerShell dans le dossier du projet et exécute les commandes suivantes :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Ajoute tes clés API dans le fichier `.env`, puis enregistre-le.

Pour lancer l'application, exécute :

```powershell
python -m streamlit run app.py
```

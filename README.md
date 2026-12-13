# DataGuard AI

DataGuard AI is a Streamlit application that profiles CSV datasets, detects common data quality issues, and uses an AI model to explain the findings and recommend cleaning actions.

## Features

- Upload a CSV file from the Streamlit sidebar.
- Inspect the dataset dimensions, column names and data types.
- Profile missing values, duplicate rows and sample values.
- Detect formatting inconsistencies, leading/trailing whitespace, casing variants, special characters, negative values and infinite numeric values.
- Ask an AI model to identify the data quality risks that are most relevant to the uploaded dataset, without assuming a specific industry.
- Generate a structured JSON report containing a dataset description, a column-by-column analysis, severity labels and exactly five priority cleaning actions.
- Explore missing-value, issue-severity and numeric-distribution charts.
- Export the report as JSON or as an interactive HTML dashboard.


## AI providers

DataGuard AI tries Gemini first. If Gemini is unavailable, it tries OpenRouter. API keys are read from the local `.env` file and are not displayed in the application.

Example configuration:

```env
GEMINI_API_KEY=your_gemini_key
GEMINI_MODEL=gemini-3.5-flash-lite
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MODEL=openrouter/free
```

Free model availability, quotas and model identifiers may change. Check the provider's current documentation if a model is unavailable.

## Data handling

The uploaded dataset is processed locally with Pandas. The full dataset is not sent to the AI provider. After the user gives consent, the application sends an aggregated profile containing column names and types, profiling statistics, detected issue summaries and up to three sample values per column. Avoid using confidential or personal data with hosted AI services unless the provider's data terms are appropriate for that use.

## Requirements

- Windows 10/11 (64-bit)
- Python 3.12 (64-bit)
- Internet access for hosted AI requests
- A Gemini API key, an OpenRouter API key, or both

## Installation on Windows

Open PowerShell in the project folder and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Add your provider keys to `.env`, save the file, then start the app:

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

## Tests

Install the development dependencies and run:

```powershell
pip install -r requirements-dev.txt
pytest -q
```

## Project structure

```text
DataGuardAI/
├── app.py
├── dataguard/
│   ├── ai.py
│   ├── charts.py
│   ├── html_report.py
│   └── profile.py
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

import pytest

from dataguard.ai import (
    AIProviderError,
    AIResponse,
    generate_with_fallback,
    parse_json_response,
    validate_report,
)
from dataguard.config import ProviderConfig


def test_parse_json_with_markdown_fence():
    response = '```json\n{"a": 1}\n```'
    assert parse_json_response(response) == {"a": 1}


def test_parse_json_with_text_prefix_and_trailing_comma():
    response = 'Voici le résultat : {"a": 1, "b": [2, 3,],}'
    assert parse_json_response(response) == {"a": 1, "b": [2, 3]}


def test_validate_report_adds_missing_columns_and_five_actions():
    report = {
        "dataset_description": "Test",
        "total_issues": 1,
        "columns": [{"name": "a", "severity": "minor", "issues": ["x"], "recommendation": "r"}],
        "priority_actions": [{"action": "Vérifier la colonne a"}],
    }
    validated = validate_report(report, ["a", "b"])
    assert [column["name"] for column in validated["columns"]] == ["a", "b"]
    assert len(validated["priority_actions"]) == 5
    assert [action["rank"] for action in validated["priority_actions"]] == [1, 2, 3, 4, 5]


def test_validate_report_removes_global_scores_and_normalizes_severity():
    report = {
        "dataset_description": "Test",
        "columns": [{"name": "a", "severity": "unknown", "issues": "one issue"}],
        "priority_actions": [{"action": str(i)} for i in range(5)],
        "quality_score": 95,
    }
    validated = validate_report(report, ["a"])
    assert "quality_score" not in validated
    assert validated["columns"][0]["severity"] == "passed"
    assert validated["columns"][0]["issues"] == ["one issue"]


def test_invalid_json_raises():
    with pytest.raises(AIProviderError):
        parse_json_response("pas du JSON")


def test_single_openrouter_provider_is_used(monkeypatch):
    provider = ProviderConfig("openrouter", "OpenRouter", "key", "z-ai/glm-5.3:free", "https://example.test")
    attempts = []

    def fake_generate(config, prompt, json_mode):
        attempts.append(config.key)
        return "réponse"

    monkeypatch.setattr("dataguard.ai._generate", fake_generate)
    result = generate_with_fallback("prompt", providers=[provider])
    assert result.text == "réponse"
    assert result.provider == "OpenRouter"
    assert result.model == "z-ai/glm-5.3:free"
    assert result.fallback_used is False
    assert attempts == ["openrouter"]


def test_no_provider_configured_raises():
    with pytest.raises(AIProviderError, match="OPENROUTER_API_KEY"):
        generate_with_fallback("prompt", providers=[ProviderConfig("openrouter", "OpenRouter", None, "z-ai/glm-5.3:free")])


def test_validate_report_handles_non_numeric_issue_total():
    report = {
        "dataset_description": "Test",
        "total_issues": "inconnu",
        "columns": [{"name": "x", "issues": ["nulls"]}],
        "priority_actions": [{"action": str(i)} for i in range(5)],
    }
    validated = validate_report(report, ["x"])
    assert validated["total_issues"] == 1

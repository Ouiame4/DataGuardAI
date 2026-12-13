from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class AIResponse:
    text: str
    provider: str
    model: str
    fallback_used: bool = False
    fallback_reason: str | None = None


class AIProviderError(RuntimeError):
    pass


def _gemini_generate(prompt: str, *, json_mode: bool = False) -> tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise AIProviderError("GEMINI_API_KEY is missing.")

    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        config = None
        if json_mode:
            config = types.GenerateContentConfig(response_mime_type="application/json")
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        text = getattr(response, "text", None)
        if not text:
            raise AIProviderError("Gemini returned an empty response.")
        return text, model
    except AIProviderError:
        raise
    except Exception as exc:
        raise AIProviderError(f"Gemini request failed: {exc}") from exc


def _openrouter_generate(prompt: str, *, json_mode: bool = False) -> tuple[str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise AIProviderError("OPENROUTER_API_KEY is missing.")

    model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://localhost",
                "X-Title": "DataGuard AI",
            },
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful data quality analyst. Follow the user's instructions exactly.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content
        if not text:
            raise AIProviderError("OpenRouter returned an empty response.")
        return text, model
    except AIProviderError:
        raise
    except Exception as exc:
        message = str(exc)
        if "401" in message or "authentication" in message.lower() or "api key" in message.lower():
            message = (
                "OpenRouter authentication failed (401). Check OPENROUTER_API_KEY in the project's .env file. "
                "Create the key at https://openrouter.ai/keys. Details: " + message
            )
        raise AIProviderError(f"OpenRouter request failed: {message}") from exc


def generate_with_fallback(prompt: str, *, json_mode: bool = False) -> AIResponse:
    """Try Gemini first, then OpenRouter when Gemini is unavailable."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    errors: list[str] = []

    if gemini_key:
        try:
            text, model = _gemini_generate(prompt, json_mode=json_mode)
            return AIResponse(text=text, provider="Gemini", model=model)
        except Exception as exc:
            errors.append(str(exc))

    if openrouter_key:
        try:
            text, model = _openrouter_generate(prompt, json_mode=json_mode)
            return AIResponse(
                text=text,
                provider="OpenRouter",
                model=model,
                fallback_used=bool(gemini_key),
                fallback_reason=errors[-1] if errors else None,
            )
        except Exception as exc:
            errors.append(str(exc))

    if not gemini_key and not openrouter_key:
        raise AIProviderError(
            "No AI API key configured. Add GEMINI_API_KEY and/or OPENROUTER_API_KEY to the .env file."
        )

    raise AIProviderError("Both AI providers failed:\n- " + "\n- ".join(errors))


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Parse JSON even if a model wraps it in Markdown fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise AIProviderError("The AI response does not contain a valid JSON object.")
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise AIProviderError(f"The AI returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise AIProviderError("The AI JSON response must be an object.")
    return data


def validate_report(report: dict[str, Any], expected_columns: list[str]) -> dict[str, Any]:
    required = {"dataset_description", "total_issues", "columns", "priority_actions"}
    missing_keys = required - set(report)
    if missing_keys:
        raise AIProviderError("The AI report is missing keys: " + ", ".join(sorted(missing_keys)))

    if not isinstance(report["columns"], list):
        raise AIProviderError("The 'columns' field must be a list.")
    if not isinstance(report["priority_actions"], list) or len(report["priority_actions"]) != 5:
        raise AIProviderError("The report must contain exactly 5 priority cleaning actions.")

    returned_names = [str(item.get("name", "")) for item in report["columns"] if isinstance(item, dict)]
    missing_columns = [col for col in expected_columns if col not in returned_names]
    if missing_columns:
        raise AIProviderError(
            "The report does not include all dataset columns: " + ", ".join(missing_columns)
        )

    # Explicitly discard any score fields if a model ignores the prompt.
    for key in ("quality_score", "overall_rating", "score", "rating"):
        report.pop(key, None)
    return report

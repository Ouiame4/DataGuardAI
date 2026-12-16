"""Configuration de l'unique modèle IA via OpenRouter."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


@dataclass(frozen=True)
class ProviderConfig:
    key: str
    name: str
    api_key: str | None
    model: str
    base_url: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def get_provider_configs() -> list[ProviderConfig]:
    """Retourne un seul fournisseur : le routeur de modèles gratuits OpenRouter."""
    return [ProviderConfig(
        key="openrouter",
        name="OpenRouter · modèle gratuit automatique",
        api_key=_env("OPENROUTER_API_KEY"),
        model=_env("OPENROUTER_MODEL", "z-ai/glm-5.3:free") or "z-ai/glm-5.3:free",
        base_url="https://openrouter.ai/api/v1",
    )]


def describe_providers() -> list[str]:
    config = get_provider_configs()[0]
    status = "configuré" if config.configured else "non configuré"
    return [f"{config.name} · `{config.model}` · {status}"]

from dataguard.config import get_provider_configs


def test_only_one_free_openrouter_model_is_configured(monkeypatch):
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(key, raising=False)

    providers = get_provider_configs()
    assert len(providers) == 1
    assert providers[0].key == "openrouter"
    assert providers[0].model == "z-ai/glm-5.3:free"
    assert providers[0].base_url == "https://openrouter.ai/api/v1"

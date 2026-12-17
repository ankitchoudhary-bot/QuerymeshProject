"""LLM provider factory.

Resolves a concrete `LLM` implementation from `Settings` so callers never
construct providers directly. This is the *only* place in the codebase
allowed to import concrete provider classes.
"""

from __future__ import annotations

from querymesh.config import Settings, get_settings
from querymesh.llm.base import LLM, LLMConfigurationError
from querymesh.llm.fake import FakeLLM
from querymesh.llm.ollama import OllamaLLM
from querymesh.llm.openai_compat import OpenAICompatibleLLM

_SUPPORTED_PROVIDERS = {"fake", "ollama", "openai_compatible"}


def get_llm(settings: Settings | None = None) -> LLM:
    """Construct the configured LLM provider.

    Falls back to the `fake` provider when no provider is configured, so
    the rest of the system (agents, graph nodes) can be built and tested
    against a real object satisfying the `LLM` protocol before any real
    provider credentials exist.
    """
    settings = settings or get_settings()
    provider = (settings.llm_provider or "fake").lower()

    if provider not in _SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Unknown LLM_PROVIDER={provider!r}. Supported: {sorted(_SUPPORTED_PROVIDERS)}"
        )

    if provider == "fake":
        return FakeLLM(model=settings.llm_model or "fake-echo-v1")

    if provider == "ollama":
        if not settings.llm_model:
            raise LLMConfigurationError("LLM_MODEL must be set when LLM_PROVIDER=ollama")
        return OllamaLLM(model=settings.llm_model)

    if provider == "openai_compatible":
        # Hosted chat-completions API (OpenRouter, OpenAI, Groq, Together, vLLM,
        # Ollama's /v1 ...) -- the option to use when deployed (no local Ollama).
        missing = [
            name
            for name, value in (
                ("LLM_MODEL", settings.llm_model),
                ("LLM_API_KEY", settings.llm_api_key),
                ("LLM_BASE_URL", settings.llm_base_url),
            )
            if not value
        ]
        if missing:
            raise LLMConfigurationError(
                f"{', '.join(missing)} must be set when LLM_PROVIDER=openai_compatible"
            )
        return OpenAICompatibleLLM(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            max_retries=settings.llm_max_retries,
        )

    # Unreachable given the membership check above, but keeps type-checkers happy.
    raise LLMConfigurationError(f"Unhandled provider: {provider}")

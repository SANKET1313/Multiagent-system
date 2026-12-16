"""Factory for creating and overriding LLM provider adapters."""

from __future__ import annotations

from typing import Optional

from app.providers.anthropic_provider import AnthropicProvider
from app.providers.base import BaseProvider
from app.providers.ollama_provider import OllamaProvider
from app.providers.openai_provider import OpenAIProvider
from app.services.configuration_service import ConfigurationService


class ProviderFactory:
    """Resolves provider adapters from configuration and supports test overrides."""

    def __init__(
        self,
        config_service: ConfigurationService,
        overrides: Optional[dict[str, BaseProvider]] = None,
    ) -> None:
        self.config_service = config_service
        self._providers: dict[str, BaseProvider] = {}
        self._build_default_providers()
        if overrides:
            self._providers.update(overrides)

    def _build_default_providers(self) -> None:
        creds = self.config_service.get_provider_credentials()
        self._providers = {
            "openai": OpenAIProvider(
                api_key=creds["openai"].get("api_key"),
                base_url=creds["openai"].get("base_url", "https://api.openai.com/v1"),
            ),
            "anthropic": AnthropicProvider(
                api_key=creds["anthropic"].get("api_key"),
                base_url=creds["anthropic"].get("base_url", "https://api.anthropic.com"),
            ),
            "ollama": OllamaProvider(
                base_url=creds["ollama"].get("base_url", "http://localhost:11434"),
            ),
        }

    def register_provider(self, name: str, provider: BaseProvider) -> None:
        self._providers[name] = provider

    def get(self, name: str) -> BaseProvider:
        if name not in self._providers:
            raise KeyError(f"Unknown provider '{name}'. Available: {sorted(self._providers.keys())}")
        return self._providers[name]

    def all_providers(self) -> dict[str, BaseProvider]:
        return dict(self._providers)

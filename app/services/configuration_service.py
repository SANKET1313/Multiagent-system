"""Application configuration loading, validation, and secret access."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
import yaml

from app.models.schemas import ModelConfigEntry, ModelsConfigFile, RoutingConfigSchema


class AppSettings(BaseSettings):
    """Environment-backed application settings (no hardcoded secrets)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="LLM Cost Autopilot", alias="APP_NAME")
    environment: str = Field(default="development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")

    admin_api_key: Optional[str] = Field(default=None, alias="ADMIN_API_KEY")
    database_url: str = Field(default="sqlite:///./data/autopilot.db", alias="DATABASE_URL")

    store_raw_prompts: Optional[bool] = Field(default=None, alias="STORE_RAW_PROMPTS")
    log_raw_prompts: Optional[bool] = Field(default=None, alias="LOG_RAW_PROMPTS")
    log_prompts: bool = Field(default=False, alias="LOG_PROMPTS")
    verification_async: Optional[bool] = Field(default=None, alias="VERIFICATION_ASYNC")
    llm_judge_enabled: Optional[bool] = Field(default=None, alias="LLM_JUDGE_ENABLED")
    llm_judge_model: Optional[str] = Field(default=None, alias="LLM_JUDGE_MODEL")

    routing_config_path: str = Field(default="config/routing.yaml", alias="ROUTING_CONFIG_PATH")
    models_config_path: str = Field(default="config/models.yaml", alias="MODELS_CONFIG_PATH")
    classifier_model_path: str = Field(
        default="data/models/complexity_classifier.joblib", alias="CLASSIFIER_MODEL_PATH"
    )
    classifier_metadata_path: str = Field(
        default="data/models/classifier_metadata.json", alias="CLASSIFIER_METADATA_PATH"
    )

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_base_url: str = Field(default="https://api.anthropic.com", alias="ANTHROPIC_BASE_URL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")


class ConfigurationError(RuntimeError):
    """Raised when startup configuration validation fails."""


class ConfigurationService:
    """Loads, validates, and manages runtime YAML and environment configuration."""

    def __init__(
        self,
        *,
        settings: Optional[AppSettings] = None,
        routing_config_path: Optional[str] = None,
        models_config_path: Optional[str] = None,
    ) -> None:
        load_dotenv(override=False)
        self.settings = settings or AppSettings()
        self.routing_config_path = Path(routing_config_path or self.settings.routing_config_path)
        self.models_config_path = Path(models_config_path or self.settings.models_config_path)

        self.routing_config: RoutingConfigSchema = self._load_and_validate_routing()
        self.models_config: list[ModelConfigEntry] = self._load_and_validate_models()
        self.litellm_routing_config = self._load_and_validate_litellm_routing()
        self.playground_routing_config = self._load_and_validate_playground_routing()
        self._apply_env_overrides()
        self._cross_validate()

    def _load_yaml(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise ConfigurationError(f"Required configuration file not found: {path}")
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigurationError(f"Configuration file {path} must contain a top-level mapping.")
        return data

    def _load_and_validate_routing(self) -> RoutingConfigSchema:
        raw = self._load_yaml(self.routing_config_path)
        try:
            return RoutingConfigSchema.model_validate(raw)
        except Exception as exc:
            raise ConfigurationError(f"Routing configuration validation failed: {exc}") from exc

    def _load_and_validate_models(self) -> list[ModelConfigEntry]:
        raw = self._load_yaml(self.models_config_path)
        try:
            parsed = ModelsConfigFile.model_validate(raw)
        except Exception as exc:
            raise ConfigurationError(f"Models configuration validation failed: {exc}") from exc
        return parsed.models

    def _load_and_validate_litellm_routing(self):
        from router.config import LiteLLMRoutingConfig, RoutingConfigError, format_validation_error
        from pydantic import ValidationError

        raw = self._load_yaml(self.routing_config_path)
        section = raw.get("litellm_routing")
        if section is None:
            return None
        if not isinstance(section, dict):
            raise ConfigurationError("litellm_routing section in routing.yaml must be a mapping.")
        try:
            return LiteLLMRoutingConfig.model_validate(section)
        except ValidationError as exc:
            raise ConfigurationError(format_validation_error(exc)) from exc
        except RoutingConfigError as exc:
            raise ConfigurationError(str(exc)) from exc

    def _load_and_validate_playground_routing(self):
        from pydantic import ValidationError
        from router.intelligent_model_router import (
            PlaygroundRoutingConfig,
            default_playground_routing_config,
        )

        raw = self._load_yaml(self.routing_config_path)
        section = raw.get("playground_routing")
        if section is None:
            return default_playground_routing_config()
        if not isinstance(section, dict):
            raise ConfigurationError("playground_routing section in routing.yaml must be a mapping.")
        try:
            return PlaygroundRoutingConfig.model_validate(section)
        except ValidationError as exc:
            raise ConfigurationError(f"Playground routing configuration validation failed: {exc}") from exc

    def _apply_env_overrides(self) -> None:
        if self.settings.store_raw_prompts is not None:
            self.routing_config.privacy.store_raw_prompt = self.settings.store_raw_prompts
        if self.settings.log_raw_prompts is not None:
            self.routing_config.privacy.log_raw_prompt = self.settings.log_raw_prompts
        if os.getenv("LOG_PROMPTS") is not None:
            self.routing_config.privacy.log_raw_prompt = self.settings.log_prompts
        if self.settings.verification_async is not None:
            self.routing_config.verification.async_verification = self.settings.verification_async
        if self.settings.llm_judge_enabled is not None:
            self.routing_config.verification.llm_judge_enabled = self.settings.llm_judge_enabled

    def _cross_validate(self) -> None:
        seen: set[tuple[str, str]] = set()
        for entry in self.models_config:
            key = (entry.provider.value, entry.model_name)
            if key in seen:
                raise ConfigurationError(f"Duplicate model entry in models.yaml: {key}")
            seen.add(key)

        if not any(m.enabled for m in self.models_config):
            raise ConfigurationError("At least one model must be enabled in models.yaml.")

    def update_routing_config(self, new_config: RoutingConfigSchema, persist: bool = True) -> RoutingConfigSchema:
        self.routing_config = new_config
        if persist:
            dumped = new_config.model_dump(mode="json")
            if self.litellm_routing_config is not None:
                dumped["litellm_routing"] = self.litellm_routing_config.model_dump(mode="json")
            if getattr(self, "playground_routing_config", None) is not None:
                dumped["playground_routing"] = self.playground_routing_config.model_dump(mode="json")
            with self.routing_config_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(dumped, fh, sort_keys=False)
        return self.routing_config

    def update_playground_routing_config(self, new_config: Any, persist: bool = True) -> Any:
        from router.intelligent_model_router import (
            PlaygroundRoutingConfig,
            save_playground_routing_config,
        )

        validated = (
            new_config
            if isinstance(new_config, PlaygroundRoutingConfig)
            else PlaygroundRoutingConfig.model_validate(new_config)
        )
        self.playground_routing_config = validated
        if persist:
            save_playground_routing_config(validated, self.routing_config_path)
        return self.playground_routing_config

    def reload(self) -> None:
        self.routing_config = self._load_and_validate_routing()
        self.models_config = self._load_and_validate_models()
        self.litellm_routing_config = self._load_and_validate_litellm_routing()
        self.playground_routing_config = self._load_and_validate_playground_routing()
        self._apply_env_overrides()
        self._cross_validate()

    def get_provider_credentials(self) -> dict[str, dict[str, Any]]:
        """Read provider credentials dynamically from environment / settings."""
        return {
            "openai": {
                "api_key": os.getenv("OPENAI_API_KEY") or self.settings.openai_api_key,
                "base_url": os.getenv("OPENAI_BASE_URL") or self.settings.openai_base_url,
            },
            "anthropic": {
                "api_key": os.getenv("ANTHROPIC_API_KEY") or self.settings.anthropic_api_key,
                "base_url": os.getenv("ANTHROPIC_BASE_URL") or self.settings.anthropic_base_url,
            },
            "ollama": {
                "base_url": os.getenv("OLLAMA_BASE_URL") or self.settings.ollama_base_url,
            },
        }

    def get_admin_api_key(self) -> Optional[str]:
        return os.getenv("ADMIN_API_KEY") or self.settings.admin_api_key

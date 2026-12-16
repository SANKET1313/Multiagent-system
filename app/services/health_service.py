"""Health check service evaluating database, classifier, and provider readiness."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.agents.observability_agent import ObservabilityAgent
from app.ai.classifier import PromptComplexityClassifier
from app.infrastructure.database import DatabaseManager
from app.models.schemas import HealthResponse
from app.repositories.model_repository import ModelRepository
from app.services.configuration_service import ConfigurationService
from app.services.model_registry import ModelRegistryService


class HealthService:
    """Computes application and provider health without failing when external providers are down."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        config_service: ConfigurationService,
        classifier: PromptComplexityClassifier,
        observability_agent: ObservabilityAgent,
    ) -> None:
        self.db_manager = db_manager
        self.config_service = config_service
        self.classifier = classifier
        self.observability_agent = observability_agent

    async def check_health(self, *, check_providers: bool = False) -> HealthResponse:
        db_ok = self.db_manager.check_connection()
        classifier_ok = self.classifier.is_loaded

        providers_status: dict[str, dict[str, Any]] = {}
        if check_providers:
            with self.db_manager.session_scope() as session:
                registry = ModelRegistryService(ModelRepository(session))
                providers_status = await self.observability_agent.check_all_providers(registry)
        else:
            creds = self.config_service.get_provider_credentials()
            for pname, pinfo in creds.items():
                if pname == "ollama":
                    providers_status[pname] = {
                        "configured": True,
                        "base_url": pinfo.get("base_url"),
                        "checked": False,
                    }
                else:
                    key = pinfo.get("api_key") or ""
                    configured = bool(key and not key.startswith("your-"))
                    providers_status[pname] = {
                        "configured": configured,
                        "checked": False,
                    }

        overall_status = "ok" if db_ok else "degraded"
        return HealthResponse(
            status=overall_status,
            environment=self.config_service.settings.environment,
            database_connected=db_ok,
            classifier_loaded=classifier_ok,
            providers=providers_status,
            timestamp=datetime.now(timezone.utc),
        )

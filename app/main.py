"""FastAPI application entrypoint for LLM Cost Autopilot."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional
import uuid

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.dependencies import AppContainer, get_container
from app.api.routes_completion import router as completion_router
from app.api.routes_config import router as config_router
from app.api.routes_metrics import router as metrics_router
from app.api.routes_models import router as models_router
from app.infrastructure.logging import configure_logging
from app.api.routes_playground import router as playground_router
from app.models.schemas import HealthResponse, StandardErrorResponse
from router.gateway import v1_router


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    """Application factory supporting dependency injection for tests and production."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app.state, "container") or app.state.container is None:
            app.state.container = container or AppContainer.build()
        configure_logging(app.state.container.config_service.settings.log_level)
        yield

    application = FastAPI(
        title="LLM Cost Autopilot",
        version="1.0.0",
        description=(
            "Intelligent multi-agent LLM routing gateway with prompt complexity classification, "
            "cost/latency optimization, cross-provider failover, async quality verification, "
            "bounded escalation, and operational analytics."
        ),
        lifespan=lifespan,
    )

    if container is not None:
        application.state.container = container

    @application.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        err = StandardErrorResponse(
            request_id=str(uuid.uuid4()),
            correlation_id=request.headers.get("X-Correlation-ID"),
            error_code=f"http_{exc.status_code}",
            message=str(exc.detail),
            retryable=exc.status_code >= 500,
            provider=None,
        )
        return JSONResponse(status_code=exc.status_code, content=err.model_dump(mode="json"))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        err = StandardErrorResponse(
            request_id=str(uuid.uuid4()),
            correlation_id=request.headers.get("X-Correlation-ID"),
            error_code="validation_error",
            message=str(exc.errors()),
            retryable=False,
            provider=None,
        )
        return JSONResponse(status_code=422, content=err.model_dump(mode="json"))

    application.include_router(completion_router)
    application.include_router(models_router)
    application.include_router(metrics_router)
    application.include_router(config_router)
    application.include_router(playground_router)
    application.include_router(v1_router)

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health(
        check_providers: bool = Query(default=False),
        active_container: AppContainer = Depends(get_container),
    ) -> HealthResponse:
        return await active_container.health_service.check_health(check_providers=check_providers)

    return application


app = create_app()

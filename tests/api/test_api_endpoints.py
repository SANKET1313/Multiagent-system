"""API endpoint validation, auth, error handling, and metrics tests."""

from fastapi.testclient import TestClient

from app.api.dependencies import AppContainer
from app.models.schemas import ProviderRequest, ProviderResponse


def test_health_and_models_endpoints(api_client: TestClient) -> None:
    resp = api_client.get("/health?check_providers=true")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert "openai" in body["providers"]
    assert body["providers"]["openai"]["healthy"] is True

    models_resp = api_client.get("/api/v1/models")
    assert models_resp.status_code == 200
    models = models_resp.json()
    assert len(models) >= 6


def test_admin_protected_endpoints_require_key(api_client: TestClient) -> None:
    new_model = {
        "provider": "openai",
        "model_name": "gpt-4.1-mini",
        "display_name": "GPT-4.1 Mini",
        "tier": "medium",
        "capability_score": 0.78,
        "input_cost_per_1k": 0.0004,
        "output_cost_per_1k": 0.0016,
        "avg_latency_ms": 850.0,
        "max_context_tokens": 128000,
        "supports_json": True,
        "supports_reasoning": True,
        "supported_tasks": ["general", "coding", "qa"],
        "enabled": True,
    }
    unauth = api_client.post("/api/v1/models", json=new_model)
    assert unauth.status_code == 401

    wrong = api_client.post("/api/v1/models", json=new_model, headers={"X-Admin-Key": "wrong"})
    assert wrong.status_code == 401

    ok = api_client.post(
        "/api/v1/models",
        json=new_model,
        headers={"X-Admin-Key": "test-admin-secret"},
    )
    assert ok.status_code == 201
    assert ok.json()["model_name"] == "gpt-4.1-mini"

    # Routing config GET & PUT
    cfg_get = api_client.get("/api/v1/config/routing")
    assert cfg_get.status_code == 200
    cfg_data = cfg_get.json()

    unauth_put = api_client.put("/api/v1/config/routing", json=cfg_data)
    assert unauth_put.status_code == 401

    cfg_data["constraints"]["default_max_latency_ms"] = 12000
    ok_put = api_client.put(
        "/api/v1/config/routing",
        json=cfg_data,
        headers={"X-Admin-Key": "test-admin-secret"},
    )
    assert ok_put.status_code == 200
    assert ok_put.json()["constraints"]["default_max_latency_ms"] == 12000


def test_completion_validation_and_all_providers_failed_error(
    api_client: TestClient, test_container: AppContainer
) -> None:
    # Empty prompt/messages rejected by Pydantic validation using StandardErrorResponse
    bad_req = api_client.post("/api/v1/completions", json={"task_type": "qa"})
    assert bad_req.status_code == 422
    assert bad_req.json()["error_code"] == "validation_error"
    assert "timestamp" in bad_req.json()

    # Tight budget returns 422 with StandardErrorResponse fields
    tight_budget = api_client.post(
        "/api/v1/completions",
        json={
            "prompt": "Design a distributed database consensus protocol step-by-step.",
            "task_type": "reasoning",
            "max_budget_usd": 0.000001,
        },
    )
    assert tight_budget.status_code == 422
    tight_body = tight_budget.json()
    assert tight_body["error_code"] == "no_eligible_model"
    assert tight_body["request_id"]
    assert tight_body["message"]
    assert tight_body["retryable"] is False
    assert "timestamp" in tight_body

    # All providers fail returns 502 with stable error & persisted failure
    for prov_name in ("openai", "anthropic", "ollama"):
        mock = test_container.provider_factory.get(prov_name)
        mock.handler = lambda req, n, pn=prov_name: ProviderResponse(
            provider=pn,
            model=req.model,
            raw_status="503",
            success=False,
            error_code="provider_unavailable",
            error_message="Upstream down",
            retryable=False,
        )

    fail_resp = api_client.post(
        "/api/v1/completions",
        json={"prompt": "What is 2 + 2?", "task_type": "qa"},
    )
    assert fail_resp.status_code == 502
    fail_body = fail_resp.json()
    assert fail_body["status"] == "failed"
    assert fail_body["request_id"]
    assert fail_body["error_code"] == "provider_unavailable"
    assert fail_body["message"] == "Upstream down"
    assert fail_body["retryable"] is False
    assert fail_body["provider"] in {"openai", "anthropic", "ollama"}
    assert "timestamp" in fail_body

    detail = api_client.get(f"/api/v1/requests/{fail_body['request_id']}")
    assert detail.status_code == 200
    assert detail.json()["status"] == "failed"
    assert detail.json()["completed_at"] is not None


def test_classifier_status_and_retrain_endpoint(api_client: TestClient) -> None:
    status_resp = api_client.get("/api/v1/classifier/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["fallback_enabled"] is True

    unauth_retrain = api_client.post("/api/v1/classifier/retrain")
    assert unauth_retrain.status_code == 401

    retrain_resp = api_client.post(
        "/api/v1/classifier/retrain",
        headers={"X-Admin-Key": "test-admin-secret"},
    )
    assert retrain_resp.status_code == 200
    body = retrain_resp.json()
    assert body["promoted"] is True
    assert body["candidate_metrics"]["accuracy"] >= 0.75

    status_after = api_client.get("/api/v1/classifier/status")
    assert status_after.json()["model_loaded"] is True

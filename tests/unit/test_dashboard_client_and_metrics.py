"""Unit tests for Streamlit dashboard API client and DB-to-metrics consistency."""

import httpx
import pytest
from fastapi.testclient import TestClient

from dashboard.api_client import AutopilotAPIClient


def test_dashboard_api_client_handles_errors_gracefully() -> None:
    client = AutopilotAPIClient(base_url="http://127.0.0.1:59999", timeout=0.2)
    data, err = client.get_health()
    assert data is None
    assert err is not None


def test_dashboard_client_filter_params_and_db_consistency(api_client: TestClient) -> None:
    # Seed 2 requests via FastAPI
    r1 = api_client.post(
        "/api/v1/completions",
        json={"prompt": "What is 1+1?", "task_type": "qa", "sync_verify": True},
    )
    r2 = api_client.post(
        "/api/v1/completions",
        json={"prompt": "Extract name as JSON", "task_type": "extraction", "require_json": True, "sync_verify": True},
    )
    assert r1.status_code == 200
    assert r2.status_code == 200

    # Verify filter params serialization
    params = AutopilotAPIClient.build_filter_params(
        provider="openai",
        complexity="simple",
        status="completed",
        verification_status="passed",
    )
    assert params["provider"] == "openai"
    assert params["complexity"] == "simple"

    # Cross-check summary and cost totals against individual persisted requests
    requests_data = api_client.get("/api/v1/requests").json()
    summary = api_client.get("/api/v1/metrics/summary").json()
    costs = api_client.get("/api/v1/metrics/costs").json()

    assert summary["total_requests"] == len(requests_data)
    expected_total_cost = round(sum(r["actual_cost_usd"] for r in requests_data), 8)
    assert summary["total_cost_usd"] == pytest.approx(expected_total_cost)
    assert costs["total_actual_cost_usd"] == pytest.approx(expected_total_cost)

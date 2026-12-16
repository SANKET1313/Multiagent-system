"""End-to-end integration, regression, and lightweight load tests using mocked providers."""

import concurrent.futures
import json

from fastapi.testclient import TestClient

from app.api.dependencies import AppContainer
from app.models.schemas import ProviderResponse


def test_end_to_end_completion_verification_escalation_and_metrics(
    api_client: TestClient,
    test_container: AppContainer,
) -> None:
    # 1. Normal simple completion -> triage -> routing -> execution -> persistence -> verification
    resp1 = api_client.post(
        "/api/v1/completions",
        json={
            "prompt": "What is the capital of France?",
            "task_type": "qa",
            "sync_verify": True,
        },
        headers={"X-Correlation-ID": "corr-e2e-1"},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["status"] == "completed"
    assert data1["correlation_id"] == "corr-e2e-1"
    assert data1["verification_status"] == "passed"
    assert data1["escalated"] is False

    # Inspect persisted audit trail
    detail1 = api_client.get(f"/api/v1/requests/{data1['request_id']}").json()
    assert detail1["prompt_hash"]
    assert len(detail1["agent_traces"]) >= 4
    assert len(detail1["routing_events"]) >= 1
    assert len(detail1["verification_results"]) == 1

    # 2. Low-quality primary response triggers escalation to higher-tier model
    ollama_mock = test_container.provider_factory.get("ollama")
    openai_mock = test_container.provider_factory.get("openai")
    anthropic_mock = test_container.provider_factory.get("anthropic")

    # Force ollama and openai low-tier models to return invalid non-JSON while claude returns valid JSON
    ollama_mock.queue_response(
        "llama3.2:3b",
        ProviderResponse(
            provider="ollama",
            model="llama3.2:3b",
            content="bad output",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            latency_ms=50.0,
            raw_status="200",
            success=True,
        ),
    )
    openai_mock.queue_response(
        "gpt-4o-mini",
        ProviderResponse(
            provider="openai",
            model="gpt-4o-mini",
            content="still not json",
            input_tokens=15,
            output_tokens=5,
            total_tokens=20,
            latency_ms=60.0,
            raw_status="200",
            success=True,
        ),
    )
    anthropic_mock.default_content = '{"company": "Acme Corp", "total": 1250}'

    resp2 = api_client.post(
        "/api/v1/completions",
        json={
            "prompt": "Extract company and total from invoice Acme Corp $1250 as JSON.",
            "task_type": "extraction",
            "require_json": True,
            "required_fields": ["company", "total"],
            "sync_verify": True,
        },
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["escalated"] is True
    assert data2["status"] == "escalated"
    assert data2["verification_status"] == "passed"
    assert data2["escalation_model"] in {
        "openai/gpt-4o",
        "anthropic/claude-3-7-sonnet-latest",
        "anthropic/claude-3-5-haiku-latest",
    }
    parsed = json.loads(data2["content"])
    assert "company" in parsed and "total" in parsed

    # 3. Verify all metrics endpoints match database state
    summary = api_client.get("/api/v1/metrics/summary").json()
    costs = api_client.get("/api/v1/metrics/costs").json()
    quality = api_client.get("/api/v1/metrics/quality").json()
    escalations = api_client.get("/api/v1/metrics/escalations").json()

    assert summary["total_requests"] == 2
    assert summary["escalated_requests"] == 1
    assert summary["verification_pass_rate"] == 1.0
    assert costs["total_actual_cost_usd"] == summary["total_cost_usd"]
    assert quality["passed_count"] >= 2
    assert escalations["escalated_count"] == 1


def test_async_background_verification_and_concurrent_load(
    api_client: TestClient,
) -> None:
    # Train classifier first via API so ML path is active under load
    retrain = api_client.post(
        "/api/v1/classifier/retrain",
        headers={"X-Admin-Key": "test-admin-secret"},
    )
    assert retrain.status_code == 200

    prompts = [
        ("What is the capital of Japan?", "qa"),
        ("Write a Python function to reverse a list.", "coding"),
        ("Compare SQL and NoSQL consistency models step-by-step.", "reasoning"),
        ("Extract name and email in JSON.", "extraction"),
    ]

    def send_one(idx: int) -> int:
        prompt, task = prompts[idx % len(prompts)]
        r = api_client.post(
            "/api/v1/completions",
            json={
                "prompt": f"{prompt} (#{idx})",
                "task_type": task,
                "sync_verify": False,
            },
        )
        return r.status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(send_one, range(16)))

    assert all(code == 200 for code in statuses)

    summary = api_client.get("/api/v1/metrics/summary").json()
    assert summary["total_requests"] == 16
    assert summary["successful_requests"] == 16

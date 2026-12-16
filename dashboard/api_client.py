"""HTTP API client used by the Streamlit dashboard."""

from __future__ import annotations

from datetime import datetime
import os
from typing import Any, Optional

import httpx


class AutopilotAPIClient:
    """Resilient REST client for LLM Cost Autopilot backend APIs."""

    def __init__(self, base_url: Optional[str] = None, timeout: float = 10.0) -> None:
        self.base_url = (base_url or os.getenv("API_BASE_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout

    def _get(
        self, path: str, params: Optional[dict[str, Any]] = None
    ) -> tuple[Optional[Any], Optional[str]]:
        clean_params = {k: v for k, v in (params or {}).items() if v not in (None, "", "All")}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.get(f"{self.base_url}{path}", params=clean_params)
            if resp.status_code >= 400:
                return None, f"API returned HTTP {resp.status_code}: {resp.text[:250]}"
            return resp.json(), None
        except httpx.TimeoutException:
            return None, f"Timed out connecting to API at {self.base_url}{path}"
        except httpx.HTTPError as exc:
            return None, f"Unable to reach API at {self.base_url}: {exc}"
        except Exception as exc:
            return None, f"Unexpected API client error: {exc}"

    def _post(
        self,
        path: str,
        payload: dict[str, Any],
        headers: Optional[dict[str, str]] = None,
    ) -> tuple[Optional[Any], Optional[str]]:
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(f"{self.base_url}{path}", json=payload, headers=headers or {})
            if resp.status_code >= 400:
                return None, f"API returned HTTP {resp.status_code}: {resp.text[:300]}"
            return resp.json(), None
        except Exception as exc:
            return None, f"API request failed: {exc}"

    def _put(
        self,
        path: str,
        payload: dict[str, Any],
        params: Optional[dict[str, Any]] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> tuple[Optional[Any], Optional[str]]:
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.put(
                    f"{self.base_url}{path}",
                    json=payload,
                    params=params,
                    headers=headers or {},
                )
            if resp.status_code >= 400:
                return None, f"API returned HTTP {resp.status_code}: {resp.text[:300]}"
            return resp.json(), None
        except Exception as exc:
            return None, f"API request failed: {exc}"

    @staticmethod
    def build_filter_params(
        *,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        complexity: Optional[str] = None,
        status: Optional[str] = None,
        verification_status: Optional[str] = None,
    ) -> dict[str, Any]:
        return {
            "start_date": start_date.isoformat() if start_date else None,
            "end_date": end_date.isoformat() if end_date else None,
            "provider": provider,
            "model": model,
            "complexity": complexity,
            "status": status,
            "verification_status": verification_status,
        }

    def get_health(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/health")

    def get_models(self) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
        return self._get("/api/v1/models")

    def get_summary(self, **filters: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/metrics/summary", self.build_filter_params(**filters))

    def get_costs(self, **filters: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/metrics/costs", self.build_filter_params(**filters))

    def get_quality(self, **filters: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/metrics/quality", self.build_filter_params(**filters))

    def get_escalations(self, **filters: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/metrics/escalations", self.build_filter_params(**filters))

    def get_complexity_routing_metrics(
        self, **filters: Any
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/metrics/complexity-routing", self.build_filter_params(**filters))

    def preview_routing(
        self, payload: dict[str, Any]
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._post("/v1/routing/preview", payload)

    def get_routing_info(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/v1/routing/info")

    def get_requests(
        self, limit: int = 100, **filters: Any
    ) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
        params = self.build_filter_params(**filters)
        params["limit"] = limit
        return self._get("/api/v1/requests", params)

    def get_request_detail(self, request_id: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get(f"/api/v1/requests/{request_id}")

    def get_classifier_status(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/classifier/status")

    def get_routing_config(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/v1/config/routing")

    def update_routing_config(
        self,
        payload: dict[str, Any],
        *,
        admin_api_key: Optional[str] = None,
        persist: bool = True,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        headers = {"X-Admin-Key": admin_api_key} if admin_api_key else {}
        return self._put(
            "/api/v1/config/routing",
            payload,
            params={"persist": persist},
            headers=headers,
        )

    def send_completion(self, payload: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._post("/api/v1/completions", payload)

    def submit_feedback(
        self,
        request_id: str,
        corrected_label: str,
        *,
        review_status: str = "approved",
        notes: Optional[str] = None,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        payload: dict[str, Any] = {
            "corrected_label": corrected_label,
            "review_status": review_status,
        }
        if notes:
            payload["notes"] = notes
        return self._post(f"/api/v1/requests/{request_id}/feedback", payload)

    def retrain_classifier(
        self,
        *,
        admin_api_key: Optional[str] = None,
        force_promote: bool = False,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        headers = {"X-Admin-Key": admin_api_key} if admin_api_key else {}
        path = f"/api/v1/classifier/retrain?force_promote={'true' if force_promote else 'false'}"
        return self._post(path, {}, headers=headers)

    def playground_classify(
        self, payload: dict[str, Any]
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._post("/api/playground/classify", payload)

    def playground_chat(
        self, payload: dict[str, Any]
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(f"{self.base_url}/api/playground/chat", json=payload)
            data: Optional[dict[str, Any]] = None
            try:
                parsed = resp.json()
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None
            if resp.status_code >= 400:
                detail = (
                    (data or {}).get("detail")
                    or (data or {}).get("message")
                    or resp.text[:300]
                )
                return data, f"API returned HTTP {resp.status_code}: {detail}"
            return data, None
        except httpx.TimeoutException:
            return None, f"Timed out connecting to API at {self.base_url}/api/playground/chat"
        except httpx.HTTPError as exc:
            return None, f"Unable to reach API at {self.base_url}: {exc}"
        except Exception as exc:
            return None, f"Unexpected API client error: {exc}"

    def get_playground_models(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/playground/models")

    def get_playground_routing_config(self) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        return self._get("/api/playground/routing-config")

    def update_playground_routing_config(
        self,
        payload: dict[str, Any],
        *,
        admin_api_key: Optional[str] = None,
        persist: bool = True,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        headers = {"X-Admin-Key": admin_api_key} if admin_api_key else {}
        return self._put(
            "/api/playground/routing-config",
            payload,
            params={"persist": persist},
            headers=headers,
        )

    def get_playground_analytics(
        self, **filters: Any
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        params = {
            k: v
            for k, v in filters.items()
            if v not in (None, "", "All", "ALL")
        }
        return self._get("/api/playground/analytics", params=params)

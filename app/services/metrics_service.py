"""Operational metrics aggregation service for API and dashboard analytics."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Optional

from app.models.database_models import PromptExecutionLogRecord, RequestRecord
from app.repositories.event_repository import EventRepository
from app.repositories.playground_repository import PlaygroundLogRepository
from app.repositories.request_repository import RequestRepository
from app.repositories.verification_repository import VerificationRepository


def compute_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return round(sorted_vals[f], 3)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 3)


class MetricsService:
    """Computes summary, cost, quality, and escalation metrics from persisted records."""

    def __init__(
        self,
        request_repo: RequestRepository,
        event_repo: EventRepository,
        verification_repo: Optional[VerificationRepository] = None,
    ) -> None:
        self.request_repo = request_repo
        self.event_repo = event_repo
        self.verification_repo = verification_repo or VerificationRepository(event_repo.session)

    def _filtered_requests(
        self,
        *,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        complexity: Optional[str] = None,
        status: Optional[str] = None,
        verification_status: Optional[str] = None,
        limit: int = 5000,
    ) -> list[RequestRecord]:
        return self.request_repo.list_requests(
            start_date=start_date,
            end_date=end_date,
            provider=provider,
            model=model,
            complexity=complexity,
            status=status,
            verification_status=verification_status,
            limit=limit,
        )

    def get_summary(self, **filters: Any) -> dict[str, Any]:
        rows = self._filtered_requests(**filters)
        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "escalated_requests": 0,
                "total_cost_usd": 0.0,
                "average_cost_usd": 0.0,
                "baseline_highest_tier_cost_usd": 0.0,
                "estimated_savings_usd": 0.0,
                "estimated_savings_pct": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "verification_pass_rate": 0.0,
                "escalation_rate": 0.0,
                "fallback_rate": 0.0,
                "provider_error_rate": 0.0,
                "complexity_distribution": {},
                "provider_distribution": {},
                "model_distribution": {},
                "volume_over_time": [],
            }

        successful = [r for r in rows if r.status in {"completed", "escalated"}]
        failed = [r for r in rows if r.status == "failed"]
        escalated = [r for r in rows if r.escalated]
        fallbacks = [r for r in rows if r.fallback_used]
        provider_errors = [r for r in rows if r.error_code is not None]

        verified_rows = [r for r in rows if r.verification_status in {"passed", "failed"}]
        passed_rows = [r for r in verified_rows if r.verification_status == "passed"]

        total_cost = round(sum(r.actual_cost_usd for r in rows), 8)
        baseline_cost = round(sum(r.baseline_highest_tier_cost_usd for r in rows), 8)
        savings = round(max(0.0, baseline_cost - total_cost), 8)
        savings_pct = round((savings / baseline_cost) * 100.0, 2) if baseline_cost > 0 else 0.0

        latencies = [r.latency_ms for r in rows if r.latency_ms > 0]
        avg_latency = round(sum(latencies) / len(latencies), 3) if latencies else 0.0
        p95_latency = compute_percentile(latencies, 95.0)

        complexity_dist = dict(Counter(r.complexity for r in rows))
        provider_dist = dict(Counter(r.selected_provider or "none" for r in rows))
        model_dist = dict(Counter(r.selected_model or "none" for r in rows))

        by_day: dict[str, int] = defaultdict(int)
        for r in rows:
            day_key = r.created_at.strftime("%Y-%m-%d") if r.created_at else "unknown"
            by_day[day_key] += 1
        volume_over_time = [{"date": k, "count": by_day[k]} for k in sorted(by_day.keys())]

        return {
            "total_requests": total,
            "successful_requests": len(successful),
            "failed_requests": len(failed),
            "escalated_requests": len(escalated),
            "total_cost_usd": total_cost,
            "average_cost_usd": round(total_cost / total, 8),
            "baseline_highest_tier_cost_usd": baseline_cost,
            "estimated_savings_usd": savings,
            "estimated_savings_pct": savings_pct,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "verification_pass_rate": round(len(passed_rows) / len(verified_rows), 4) if verified_rows else 0.0,
            "escalation_rate": round(len(escalated) / total, 4),
            "fallback_rate": round(len(fallbacks) / total, 4),
            "provider_error_rate": round(len(provider_errors) / total, 4),
            "complexity_distribution": complexity_dist,
            "provider_distribution": provider_dist,
            "model_distribution": model_dist,
            "volume_over_time": volume_over_time,
        }

    def get_cost_metrics(self, **filters: Any) -> dict[str, Any]:
        rows = self._filtered_requests(**filters)
        by_provider: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"requests": 0, "actual_cost_usd": 0.0, "baseline_cost_usd": 0.0, "tokens": 0}
        )
        by_model: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"requests": 0, "actual_cost_usd": 0.0, "baseline_cost_usd": 0.0, "tokens": 0}
        )
        by_complexity: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"requests": 0, "actual_cost_usd": 0.0, "baseline_cost_usd": 0.0}
        )

        total_actual = 0.0
        total_baseline = 0.0
        for r in rows:
            prov = r.selected_provider or "none"
            mod = r.selected_model or "none"
            comp = r.complexity or "unknown"
            total_actual += r.actual_cost_usd
            total_baseline += r.baseline_highest_tier_cost_usd

            by_provider[prov]["requests"] += 1
            by_provider[prov]["actual_cost_usd"] += r.actual_cost_usd
            by_provider[prov]["baseline_cost_usd"] += r.baseline_highest_tier_cost_usd
            by_provider[prov]["tokens"] += r.total_tokens

            by_model[mod]["requests"] += 1
            by_model[mod]["actual_cost_usd"] += r.actual_cost_usd
            by_model[mod]["baseline_cost_usd"] += r.baseline_highest_tier_cost_usd
            by_model[mod]["tokens"] += r.total_tokens

            by_complexity[comp]["requests"] += 1
            by_complexity[comp]["actual_cost_usd"] += r.actual_cost_usd
            by_complexity[comp]["baseline_cost_usd"] += r.baseline_highest_tier_cost_usd

        savings = max(0.0, total_baseline - total_actual)
        return {
            "total_actual_cost_usd": round(total_actual, 8),
            "total_baseline_highest_tier_cost_usd": round(total_baseline, 8),
            "estimated_savings_usd": round(savings, 8),
            "estimated_savings_pct": round((savings / total_baseline) * 100.0, 2) if total_baseline > 0 else 0.0,
            "by_provider": [
                {
                    "provider": k,
                    "requests": v["requests"],
                    "actual_cost_usd": round(v["actual_cost_usd"], 8),
                    "baseline_cost_usd": round(v["baseline_cost_usd"], 8),
                    "tokens": v["tokens"],
                }
                for k, v in sorted(by_provider.items())
            ],
            "by_model": [
                {
                    "model": k,
                    "requests": v["requests"],
                    "actual_cost_usd": round(v["actual_cost_usd"], 8),
                    "baseline_cost_usd": round(v["baseline_cost_usd"], 8),
                    "tokens": v["tokens"],
                }
                for k, v in sorted(by_model.items())
            ],
            "by_complexity": [
                {
                    "complexity": k,
                    "requests": v["requests"],
                    "actual_cost_usd": round(v["actual_cost_usd"], 8),
                    "baseline_cost_usd": round(v["baseline_cost_usd"], 8),
                }
                for k, v in sorted(by_complexity.items())
            ],
        }

    def get_quality_metrics(self, **filters: Any) -> dict[str, Any]:
        rows = self._filtered_requests(**filters)
        req_ids = {r.id for r in rows}
        ver_results = [v for v in self.verification_repo.list_recent(limit=5000) if v.request_id in req_ids]

        status_counts = dict(Counter(r.verification_status for r in rows))
        scores = [v.quality_score for v in ver_results]
        failure_reasons: Counter[str] = Counter()
        for v in ver_results:
            for reason in (v.failure_reasons or []):
                failure_reasons[reason] += 1

        passed_count = sum(1 for v in ver_results if v.passed)
        total_ver = len(ver_results)
        return {
            "total_verified": total_ver,
            "passed_count": passed_count,
            "failed_count": total_ver - passed_count,
            "pass_rate": round(passed_count / total_ver, 4) if total_ver else 0.0,
            "avg_quality_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "verification_status_counts": status_counts,
            "top_failure_reasons": [
                {"reason": reason, "count": count}
                for reason, count in failure_reasons.most_common(10)
            ],
        }

    def get_escalation_metrics(self, **filters: Any) -> dict[str, Any]:
        rows = self._filtered_requests(**filters)
        total = len(rows)
        escalated_rows = [r for r in rows if r.escalated]
        fallback_rows = [r for r in rows if r.fallback_used]
        failed_rows = [r for r in rows if r.status == "failed"]

        esc_by_target = dict(Counter(r.escalation_model or "unknown" for r in escalated_rows))
        err_by_code = dict(Counter(r.error_code for r in rows if r.error_code))

        req_ids = {r.id for r in rows}
        ver_results = [
            v
            for v in self.verification_repo.list_recent(limit=5000)
            if v.request_id in req_ids and v.escalation_triggered
        ]
        esc_reasons = dict(Counter(v.escalation_reason or "quality_threshold" for v in ver_results))

        return {
            "total_requests": total,
            "escalated_count": len(escalated_rows),
            "escalation_rate": round(len(escalated_rows) / total, 4) if total else 0.0,
            "fallback_count": len(fallback_rows),
            "fallback_rate": round(len(fallback_rows) / total, 4) if total else 0.0,
            "failed_count": len(failed_rows),
            "provider_error_rate": round(sum(err_by_code.values()) / total, 4) if total else 0.0,
            "escalations_by_target_model": esc_by_target,
            "escalation_reasons": esc_reasons,
            "errors_by_code": err_by_code,
        }

    def get_complexity_routing_metrics(self, **filters: Any) -> dict[str, Any]:
        """Return analytics for the Complexity & Routing dashboard view."""
        rows = self._filtered_requests(**filters)
        total = len(rows)

        tier_counts: Counter[str] = Counter()
        model_counts: Counter[str] = Counter()
        mode_counts: Counter[str] = Counter()
        confidences: list[float] = []
        scores: list[float] = []
        latencies: list[float] = []

        actual_cost_total = 0.0
        baseline_cost_total = 0.0
        escalated_count = 0
        fallback_count = 0

        recent_requests: list[dict[str, Any]] = []
        for r in rows:
            tier_val = r.tier or ("medium" if r.complexity == "moderate" else (r.complexity or "medium"))
            tier_counts[tier_val] += 1

            model_val = r.routed_model or (
                f"{r.selected_provider}/{r.selected_model}"
                if r.selected_provider and r.selected_model and "/" not in r.selected_model
                else (r.selected_model or "unknown")
            )
            model_counts[model_val] += 1
            mode_counts[getattr(r, "routing_mode", None) or r.classifier_used or "classifier"] += 1

            conf = float(r.confidence if r.confidence is not None else (r.complexity_confidence or 0.0))
            confidences.append(conf)
            score_val = (
                float(r.complexity_score)
                if r.complexity_score is not None
                else (0.15 if tier_val == "simple" else 0.85 if tier_val == "complex" else 0.50)
            )
            scores.append(score_val)
            latencies.append(float(r.latency_ms or 0.0))

            cost_val = float(r.cost_usd if getattr(r, "cost_usd", 0.0) else (r.actual_cost_usd or 0.0))
            base_val = float(
                r.baseline_cost_usd
                if getattr(r, "baseline_cost_usd", 0.0)
                else (r.baseline_highest_tier_cost_usd or 0.0)
            )
            actual_cost_total += cost_val
            baseline_cost_total += base_val

            is_escalated = bool(r.escalated or getattr(r, "classifier_escalated", False))
            if is_escalated:
                escalated_count += 1
            if r.fallback_used:
                fallback_count += 1

            if len(recent_requests) < 100:
                recent_requests.append(
                    {
                        "request_id": r.id,
                        "created_at": r.created_at.isoformat() if r.created_at else None,
                        "tier": tier_val,
                        "complexity_score": round(score_val, 4),
                        "confidence": round(conf, 4),
                        "routed_model": model_val,
                        "fallback_used": bool(r.fallback_used),
                        "escalated": is_escalated,
                        "routing_mode": getattr(r, "routing_mode", None) or "classifier",
                        "prompt_tokens": int(r.prompt_tokens or r.input_tokens or 0),
                        "completion_tokens": int(r.completion_tokens or r.output_tokens or 0),
                        "cost_usd": round(cost_val, 6),
                        "baseline_cost_usd": round(base_val, 6),
                        "latency_ms": round(float(r.latency_ms or 0.0), 2),
                        "status": r.status,
                    }
                )

        cost_saved = max(0.0, baseline_cost_total - actual_cost_total)
        savings_pct = (
            round((cost_saved / baseline_cost_total) * 100.0, 2)
            if baseline_cost_total > 0
            else 0.0
        )

        # Build 10-bin confidence histogram [0.0-0.1, ..., 0.9-1.0] for charting.
        bin_edges = [(i * 0.1, (i + 1) * 0.1) for i in range(10)]
        confidence_histogram = []
        for lo, hi in bin_edges:
            if hi >= 1.0:
                cnt = sum(1 for c in confidences if lo <= c <= 1.0)
            else:
                cnt = sum(1 for c in confidences if lo <= c < hi)
            confidence_histogram.append(
                {"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt}
            )

        return {
            "total_requests": total,
            "tier_distribution": dict(tier_counts),
            "model_distribution": dict(model_counts),
            "routing_mode_distribution": dict(mode_counts),
            "actual_cost_usd": round(actual_cost_total, 6),
            "baseline_cost_usd": round(baseline_cost_total, 6),
            "cost_saved_usd": round(cost_saved, 6),
            "savings_pct": savings_pct,
            "avg_confidence": round(sum(confidences) / total, 4) if total else 0.0,
            "avg_complexity_score": round(sum(scores) / total, 4) if total else 0.0,
            "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
            "escalation_count": escalated_count,
            "escalation_rate": round(escalated_count / total, 4) if total else 0.0,
            "fallback_count": fallback_count,
            "fallback_rate": round(fallback_count / total, 4) if total else 0.0,
            "confidence_scores": confidences,
            "confidence_histogram": confidence_histogram,
            "recent_requests": recent_requests,
        }

    def get_playground_analytics(
        self,
        *,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        complexity_level: Optional[str] = None,
        provider: Optional[str] = None,
        selected_model: Optional[str] = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Aggregate complexity classification, routing, cost, latency, and fallback analytics from `prompt_execution_logs`."""
        playground_repo = PlaygroundLogRepository(self.request_repo.session)
        rows: list[PromptExecutionLogRecord] = playground_repo.list_logs(
            start_date=start_date,
            end_date=end_date,
            complexity_level=complexity_level,
            provider=provider,
            selected_model=selected_model,
            limit=limit,
        )
        total = len(rows)
        base_dist = {"SIMPLE": 0, "MEDIUM": 0, "COMPLEX": 0, "REASONING": 0}
        if total == 0:
            return {
                "total_classified_prompts": 0,
                "completed_executions": 0,
                "failed_executions": 0,
                "complexity_distribution": base_dist,
                "model_selection_frequency": {},
                "provider_usage": {},
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_tokens": 0,
                "total_estimated_cost_usd": 0.0,
                "total_actual_cost_usd": 0.0,
                "avg_execution_time_ms": 0.0,
                "avg_confidence": 0.0,
                "fallback_count": 0,
                "fallback_frequency": 0.0,
                "classification_failure_count": 0,
                "routing_failure_count": 0,
                "recent_executions": [],
            }

        comp_counts: Counter[str] = Counter(base_dist)
        model_counts: Counter[str] = Counter()
        provider_stats: dict[str, dict[str, Any]] = {}

        total_in_toks = 0
        total_out_toks = 0
        total_est_cost = 0.0
        total_actual_cost = 0.0
        exec_times: list[float] = []
        confidences: list[float] = []
        completed_count = 0
        failed_count = 0
        fallback_count = 0
        clf_failures = 0
        routing_failures = 0

        for row in rows:
            cat = str(row.complexity_level or "MEDIUM").upper()
            comp_counts[cat] = comp_counts.get(cat, 0) + 1
            model_key = str(row.selected_model or "unknown")
            prov_key = str(row.provider or "unknown").lower()
            model_counts[model_key] += 1

            p_bucket = provider_stats.setdefault(
                prov_key,
                {
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "actual_cost_usd": 0.0,
                },
            )
            in_t = int(row.input_tokens or 0)
            out_t = int(row.output_tokens or 0)
            est_c = float(row.estimated_cost or 0.0)
            act_c = float(row.actual_cost or 0.0)

            p_bucket["requests"] += 1
            p_bucket["input_tokens"] += in_t
            p_bucket["output_tokens"] += out_t
            p_bucket["estimated_cost_usd"] = round(p_bucket["estimated_cost_usd"] + est_c, 8)
            p_bucket["actual_cost_usd"] = round(p_bucket["actual_cost_usd"] + act_c, 8)

            total_in_toks += in_t
            total_out_toks += out_t
            total_est_cost += est_c
            total_actual_cost += act_c

            if float(row.execution_time or 0.0) > 0:
                exec_times.append(float(row.execution_time))
            confidences.append(float(row.classification_confidence or 0.0))

            if row.execution_status == "failed":
                failed_count += 1
            else:
                completed_count += 1
            if row.fallback_used:
                fallback_count += 1
            if row.classification_failed:
                clf_failures += 1
            if row.routing_failed:
                routing_failures += 1

        recent_executions = [
            {
                "id": r.id,
                "created_at": r.created_at.isoformat() if r.created_at else None,
                "complexity_level": r.complexity_level,
                "classification_confidence": round(float(r.classification_confidence or 0.0), 4),
                "selected_model": r.selected_model,
                "provider": r.provider,
                "input_tokens": int(r.input_tokens or 0),
                "output_tokens": int(r.output_tokens or 0),
                "estimated_cost": round(float(r.estimated_cost or 0.0), 8),
                "actual_cost": round(float(r.actual_cost or 0.0), 8),
                "execution_time_ms": round(float(r.execution_time or 0.0), 2),
                "fallback_used": bool(r.fallback_used),
                "fallback_reason": r.fallback_reason,
                "execution_status": r.execution_status,
                "classification_failed": bool(r.classification_failed),
                "routing_failed": bool(r.routing_failed),
                "routing_reason": r.routing_reason,
                "error_message": r.error_message,
            }
            for r in rows[:50]
        ]

        return {
            "total_classified_prompts": total,
            "completed_executions": completed_count,
            "failed_executions": failed_count,
            "complexity_distribution": dict(comp_counts),
            "model_selection_frequency": dict(model_counts),
            "provider_usage": provider_stats,
            "total_input_tokens": total_in_toks,
            "total_output_tokens": total_out_toks,
            "total_tokens": total_in_toks + total_out_toks,
            "total_estimated_cost_usd": round(total_est_cost, 8),
            "total_actual_cost_usd": round(total_actual_cost, 8),
            "avg_execution_time_ms": round(sum(exec_times) / len(exec_times), 2) if exec_times else 0.0,
            "avg_confidence": round(sum(confidences) / total, 4),
            "fallback_count": fallback_count,
            "fallback_frequency": round(fallback_count / total, 4),
            "classification_failure_count": clf_failures,
            "routing_failure_count": routing_failures,
            "recent_executions": recent_executions,
        }

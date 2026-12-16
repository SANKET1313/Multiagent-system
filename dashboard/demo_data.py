"""Pure-Python data models, scenario generator, and routing simulator ported from the React UI."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any, Callable, Optional

TIER_ORDER: tuple[str, ...] = ("Simple", "Moderate", "Complex")

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "model": "llama3.1:8b",
        "provider": "Local (Ollama)",
        "input_per_1m": 0.0,
        "output_per_1m": 0.0,
        "avg_quality": 0.90,
        "base_latency_ms": 420,
    },
    {
        "model": "gpt-4o-mini",
        "provider": "OpenAI",
        "input_per_1m": 0.15,
        "output_per_1m": 0.60,
        "avg_quality": 0.85,
        "base_latency_ms": 1100,
    },
    {
        "model": "claude-haiku",
        "provider": "Anthropic",
        "input_per_1m": 0.80,
        "output_per_1m": 4.00,
        "avg_quality": 0.82,
        "base_latency_ms": 950,
    },
    {
        "model": "claude-sonnet",
        "provider": "Anthropic",
        "input_per_1m": 3.00,
        "output_per_1m": 15.00,
        "avg_quality": 0.86,
        "base_latency_ms": 1700,
    },
]

MODEL_OPTIONS: list[str] = [m["model"] for m in MODEL_CATALOG]

CLASSIFIER_OPTIONS: list[str] = [
    "Prompt features plus small model",
    "Prompt features only (rule-based)",
    "ML classifier (Random Forest)",
    "ML classifier (Logistic Regression)",
]

ROUTING_MODES: list[str] = [
    "Autopilot (route by tier)",
    "Force Simple tier",
    "Force Moderate tier",
    "Force Complex (baseline)",
    "Cost-first (prefer local/cheapest)",
]

SCENARIO_ORDER: list[str] = ["balanced", "support-bot", "code-assistant"]

DEFAULT_ROUTING_CONFIG: dict[str, Any] = {
    "tier_rules": {
        "Simple": {
            "tier": "Simple",
            "primary_model": "llama3.1:8b",
            "escalation_model": "gpt-4o-mini",
            "quality_floor": 0.80,
            "max_cost_per_request": 0.002,
            "active": True,
        },
        "Moderate": {
            "tier": "Moderate",
            "primary_model": "gpt-4o-mini",
            "escalation_model": "claude-sonnet",
            "quality_floor": 0.82,
            "max_cost_per_request": 0.010,
            "active": True,
        },
        "Complex": {
            "tier": "Complex",
            "primary_model": "claude-sonnet",
            "escalation_model": "None",
            "quality_floor": 0.85,
            "max_cost_per_request": 0.050,
            "active": True,
        },
    },
    "escalation_policy": {
        "escalate_below_floor": True,
        "retry_on_errors": True,
        "escalate_low_confidence": True,
        "notify_unresolved": False,
        "max_escalation_steps": 1,
    },
    "classifier": {
        "mode": "Prompt features plus small model",
        "moderate_threshold": 0.35,
        "complex_threshold": 0.70,
    },
}

INITIAL_BALANCED_REQUESTS: list[dict[str, Any]] = [
    {
        "id": "req-0001",
        "time": "20:41:12",
        "prompt": "Summarize this support ticket",
        "tier": "Simple",
        "model": "llama3.1:8b",
        "cost": 0.0,
        "quality": 0.91,
        "status": "Passed",
    },
    {
        "id": "req-0002",
        "time": "20:40:47",
        "prompt": "Classify email sentiment",
        "tier": "Simple",
        "model": "llama3.1:8b",
        "cost": 0.0,
        "quality": 0.93,
        "status": "Passed",
    },
    {
        "id": "req-0003",
        "time": "20:39:58",
        "prompt": "Draft a refund policy reply",
        "tier": "Moderate",
        "model": "gpt-4o-mini",
        "cost": 0.0011,
        "quality": 0.86,
        "status": "Passed",
    },
    {
        "id": "req-0004",
        "time": "20:38:30",
        "prompt": "Debug a race condition in Go",
        "tier": "Complex",
        "model": "claude-sonnet",
        "cost": 0.0142,
        "quality": 0.89,
        "status": "Passed",
    },
    {
        "id": "req-0005",
        "time": "20:37:05",
        "prompt": "Extract invoice fields to JSON",
        "tier": "Moderate",
        "model": "claude-haiku",
        "cost": 0.0019,
        "quality": 0.83,
        "status": "Passed",
    },
    {
        "id": "req-0006",
        "time": "20:35:51",
        "prompt": "Compare two vendor contracts",
        "tier": "Complex",
        "model": "claude-sonnet",
        "cost": 0.0187,
        "quality": 0.87,
        "status": "Escalated",
    },
    {
        "id": "req-0007",
        "time": "20:34:19",
        "prompt": "Translate greeting to French",
        "tier": "Simple",
        "model": "llama3.1:8b",
        "cost": 0.0,
        "quality": 0.95,
        "status": "Passed",
    },
    {
        "id": "req-0008",
        "time": "20:33:02",
        "prompt": "Write SQL for monthly churn",
        "tier": "Moderate",
        "model": "gpt-4o-mini",
        "cost": 0.0014,
        "quality": 0.84,
        "status": "Passed",
    },
    {
        "id": "req-0009",
        "time": "20:31:44",
        "prompt": "Rewrite paragraph more formally",
        "tier": "Simple",
        "model": "gpt-4o-mini",
        "cost": 0.0004,
        "quality": 0.88,
        "status": "Passed",
    },
    {
        "id": "req-0010",
        "time": "20:30:10",
        "prompt": "Plan a database migration",
        "tier": "Complex",
        "model": "claude-sonnet",
        "cost": 0.0163,
        "quality": 0.85,
        "status": "Escalated",
    },
    {
        "id": "req-0011",
        "time": "20:28:56",
        "prompt": "Tag product reviews by topic",
        "tier": "Moderate",
        "model": "claude-haiku",
        "cost": 0.0016,
        "quality": 0.81,
        "status": "Passed",
    },
]

PROMPTS_BY_TIER: dict[str, list[str]] = {
    "Simple": [
        "Summarize this support ticket",
        "Classify email sentiment",
        "Translate greeting to French",
        "Rewrite paragraph more formally",
        "Format phone number to E.164",
        "Extract order ID from message",
        "Fix grammar in customer reply",
        "Detect language of short note",
        "Convert bullet list to CSV",
        "Generate subject line for email",
        "Normalize shipping address text",
        "Categorize inbound lead source",
    ],
    "Moderate": [
        "Draft a refund policy reply",
        "Extract invoice fields to JSON",
        "Write SQL for monthly churn",
        "Tag product reviews by topic",
        "Summarize weekly standup notes",
        "Compare pricing tier features",
        "Generate unit tests for parser",
        "Explain API rate limit headers",
        "Draft release notes from commits",
        "Parse webhook payload schema",
        "Create FAQ answer for billing",
        "Refactor helper function cleanly",
    ],
    "Complex": [
        "Debug a race condition in Go",
        "Compare two vendor contracts",
        "Plan a database migration",
        "Design multi-region failover plan",
        "Audit OAuth2 token refresh flow",
        "Optimize slow Postgres join query",
        "Review distributed lock strategy",
        "Architect event-driven billing sync",
        "Analyze memory leak in worker pool",
        "Evaluate zero-downtime deploy plan",
    ],
}


def _imul(a: int, b: int) -> int:
    """32-bit signed integer multiplication matching JS Math.imul."""
    res = (a & 0xFFFFFFFF) * (b & 0xFFFFFFFF) & 0xFFFFFFFF
    return res - 0x100000000 if res & 0x80000000 else res


def mulberry32(seed: int) -> Callable[[], float]:
    """Deterministic PRNG matching the React frontend generator."""
    state = seed & 0xFFFFFFFF

    def _next() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & 0xFFFFFFFF
        t = _imul(state ^ (state >> 15), state | 1)
        t = (t ^ (t + _imul(t ^ ((t & 0xFFFFFFFF) >> 7), t | 61))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    return _next


def format_seconds_as_time(total_seconds: int) -> str:
    wrapped = total_seconds % 86400
    h = wrapped // 3600
    m = (wrapped % 3600) // 60
    s = wrapped % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def generate_requests(
    count: int,
    seed: int,
    tier_weights: dict[str, float],
    escalation_probability: float,
    pinned_head: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Generate deterministic demo request logs."""
    pinned = list(pinned_head or [])
    rand = mulberry32(seed)
    rows: list[dict[str, Any]] = deepcopy(pinned)
    current_sec = 73736 - 78 if pinned else (20 * 3600 + 45 * 60)

    for i in range(len(pinned), count):
        current_sec -= int(rand() * 95) + 18
        r_tier = rand()
        if r_tier >= tier_weights["Simple"] + tier_weights["Moderate"]:
            tier = "Complex"
        elif r_tier >= tier_weights["Simple"]:
            tier = "Moderate"
        else:
            tier = "Simple"

        is_escalated = rand() < escalation_probability

        if tier == "Simple":
            if is_escalated:
                model = "gpt-4o-mini"
                cost = round(0.0003 + rand() * 0.0005, 4)
                base_quality = 0.85 + rand() * 0.07
            elif rand() < 0.68:
                model = "llama3.1:8b"
                cost = 0.0
                base_quality = 0.87 + rand() * 0.09
            else:
                model = "gpt-4o-mini"
                cost = round(0.0002 + rand() * 0.0004, 4)
                base_quality = 0.85 + rand() * 0.08
        elif tier == "Moderate":
            if is_escalated:
                model = "claude-sonnet"
                cost = round(0.0075 + rand() * 0.0055, 4)
                base_quality = 0.83 + rand() * 0.08
            elif rand() < 0.62:
                model = "gpt-4o-mini"
                cost = round(0.0009 + rand() * 0.0011, 4)
                base_quality = 0.82 + rand() * 0.08
            else:
                model = "claude-haiku"
                cost = round(0.0012 + rand() * 0.0013, 4)
                base_quality = 0.79 + rand() * 0.08
        else:
            model = "claude-sonnet"
            cost = round(0.0115 + rand() * 0.0095, 4)
            base_quality = 0.83 + rand() * 0.09

        prompt_list = PROMPTS_BY_TIER[tier]
        prompt = prompt_list[int(rand() * len(prompt_list))]

        rows.append(
            {
                "id": f"req-{i + 1:04d}",
                "time": format_seconds_as_time(current_sec),
                "prompt": prompt,
                "tier": tier,
                "model": model,
                "cost": cost,
                "quality": round(min(0.98, max(0.75, base_quality)), 2),
                "status": "Escalated" if is_escalated else "Passed",
            }
        )

    return rows


def build_initial_scenarios() -> dict[str, dict[str, Any]]:
    """Build fresh copies of the three Demo Mode scenarios."""
    return {
        "balanced": {
            "id": "balanced",
            "name": "Balanced",
            "description": "Typical mix of simple, moderate and complex requests.",
            "window_days": 14,
            "kpis": {
                "requests": 1500,
                "actual_spend": 3.42,
                "est_savings": 17.80,
                "savings_percent": 84,
                "avg_quality": 0.87,
                "escalation_rate": 6.1,
            },
            "daily_costs": [
                {"day": 1, "autopilot": 0.22, "baseline": 1.40},
                {"day": 2, "autopilot": 0.27, "baseline": 1.60},
                {"day": 3, "autopilot": 0.24, "baseline": 1.50},
                {"day": 4, "autopilot": 0.31, "baseline": 1.70},
                {"day": 5, "autopilot": 0.26, "baseline": 1.50},
                {"day": 6, "autopilot": 0.19, "baseline": 1.30},
                {"day": 7, "autopilot": 0.23, "baseline": 1.40},
                {"day": 8, "autopilot": 0.28, "baseline": 1.60},
                {"day": 9, "autopilot": 0.25, "baseline": 1.50},
                {"day": 10, "autopilot": 0.30, "baseline": 1.80},
                {"day": 11, "autopilot": 0.21, "baseline": 1.40},
                {"day": 12, "autopilot": 0.27, "baseline": 1.60},
                {"day": 13, "autopilot": 0.24, "baseline": 1.50},
                {"day": 14, "autopilot": 0.25, "baseline": 1.50},
            ],
            "traffic_by_tier": [
                {"tier": "Simple", "percentage": 50},
                {"tier": "Moderate", "percentage": 33},
                {"tier": "Complex", "percentage": 17},
            ],
            "model_scorecard": [
                {"model": "llama3.1:8b", "requests": 390, "quality": 0.90},
                {"model": "gpt-4o-mini", "requests": 640, "quality": 0.85},
                {"model": "claude-haiku", "requests": 240, "quality": 0.82},
                {"model": "claude-sonnet", "requests": 230, "quality": 0.86},
            ],
            "requests": generate_requests(
                1500,
                101,
                {"Simple": 0.50, "Moderate": 0.33, "Complex": 0.17},
                0.061,
                INITIAL_BALANCED_REQUESTS,
            ),
        },
        "support-bot": {
            "id": "support-bot",
            "name": "Support bot",
            "description": "High volume of short, simple questions.",
            "window_days": 14,
            "kpis": {
                "requests": 2400,
                "actual_spend": 2.15,
                "est_savings": 31.45,
                "savings_percent": 94,
                "avg_quality": 0.90,
                "escalation_rate": 3.4,
            },
            "daily_costs": [
                {"day": 1, "autopilot": 0.13, "baseline": 2.20},
                {"day": 2, "autopilot": 0.16, "baseline": 2.45},
                {"day": 3, "autopilot": 0.15, "baseline": 2.35},
                {"day": 4, "autopilot": 0.18, "baseline": 2.60},
                {"day": 5, "autopilot": 0.15, "baseline": 2.40},
                {"day": 6, "autopilot": 0.12, "baseline": 2.10},
                {"day": 7, "autopilot": 0.14, "baseline": 2.30},
                {"day": 8, "autopilot": 0.17, "baseline": 2.55},
                {"day": 9, "autopilot": 0.16, "baseline": 2.40},
                {"day": 10, "autopilot": 0.19, "baseline": 2.75},
                {"day": 11, "autopilot": 0.14, "baseline": 2.25},
                {"day": 12, "autopilot": 0.16, "baseline": 2.45},
                {"day": 13, "autopilot": 0.15, "baseline": 2.35},
                {"day": 14, "autopilot": 0.15, "baseline": 2.45},
            ],
            "traffic_by_tier": [
                {"tier": "Simple", "percentage": 74},
                {"tier": "Moderate", "percentage": 20},
                {"tier": "Complex", "percentage": 6},
            ],
            "model_scorecard": [
                {"model": "llama3.1:8b", "requests": 1280, "quality": 0.92},
                {"model": "gpt-4o-mini", "requests": 760, "quality": 0.88},
                {"model": "claude-haiku", "requests": 215, "quality": 0.84},
                {"model": "claude-sonnet", "requests": 145, "quality": 0.89},
            ],
            "requests": generate_requests(
                2400,
                202,
                {"Simple": 0.74, "Moderate": 0.20, "Complex": 0.06},
                0.034,
            ),
        },
        "code-assistant": {
            "id": "code-assistant",
            "name": "Code assistant",
            "description": "More complex prompts and more escalations.",
            "window_days": 14,
            "kpis": {
                "requests": 980,
                "actual_spend": 6.84,
                "est_savings": 14.16,
                "savings_percent": 67,
                "avg_quality": 0.85,
                "escalation_rate": 11.2,
            },
            "daily_costs": [
                {"day": 1, "autopilot": 0.44, "baseline": 1.35},
                {"day": 2, "autopilot": 0.52, "baseline": 1.55},
                {"day": 3, "autopilot": 0.48, "baseline": 1.45},
                {"day": 4, "autopilot": 0.56, "baseline": 1.68},
                {"day": 5, "autopilot": 0.49, "baseline": 1.50},
                {"day": 6, "autopilot": 0.39, "baseline": 1.28},
                {"day": 7, "autopilot": 0.46, "baseline": 1.42},
                {"day": 8, "autopilot": 0.53, "baseline": 1.60},
                {"day": 9, "autopilot": 0.47, "baseline": 1.48},
                {"day": 10, "autopilot": 0.58, "baseline": 1.74},
                {"day": 11, "autopilot": 0.43, "baseline": 1.38},
                {"day": 12, "autopilot": 0.51, "baseline": 1.56},
                {"day": 13, "autopilot": 0.48, "baseline": 1.49},
                {"day": 14, "autopilot": 0.50, "baseline": 1.52},
            ],
            "traffic_by_tier": [
                {"tier": "Simple", "percentage": 22},
                {"tier": "Moderate", "percentage": 38},
                {"tier": "Complex", "percentage": 40},
            ],
            "model_scorecard": [
                {"model": "llama3.1:8b", "requests": 140, "quality": 0.87},
                {"model": "gpt-4o-mini", "requests": 310, "quality": 0.84},
                {"model": "claude-haiku", "requests": 155, "quality": 0.81},
                {"model": "claude-sonnet", "requests": 375, "quality": 0.88},
            ],
            "requests": generate_requests(
                980,
                303,
                {"Simple": 0.22, "Moderate": 0.38, "Complex": 0.40},
                0.112,
            ),
        },
    }


def run_scenario_simulation(base: dict[str, Any], iteration: int) -> dict[str, Any]:
    """Append 24 simulated requests and update KPIs, daily costs, and scorecard."""
    rand = mulberry32(400 + iteration * 37 + base["kpis"]["requests"])
    added_count = 24
    tier_weights = {
        "Simple": base["traffic_by_tier"][0]["percentage"] / 100.0,
        "Moderate": base["traffic_by_tier"][1]["percentage"] / 100.0,
        "Complex": base["traffic_by_tier"][2]["percentage"] / 100.0,
    }
    raw_new = generate_requests(
        added_count,
        700 + iteration * 53,
        tier_weights,
        base["kpis"]["escalation_rate"] / 100.0,
    )
    new_requests: list[dict[str, Any]] = []
    for idx, req in enumerate(raw_new):
        updated = dict(req)
        updated["id"] = f"sim-{iteration}-{idx}"
        updated["time"] = format_seconds_as_time(20 * 3600 + 42 * 60 + (added_count - idx) * 19)
        new_requests.append(updated)

    added_spend = round(sum(r["cost"] for r in new_requests), 2)
    added_baseline = round(added_count * 0.014, 2)
    next_requests_count = base["kpis"]["requests"] + added_count
    next_spend = round(base["kpis"]["actual_spend"] + added_spend, 2)
    next_savings = round(
        base["kpis"]["est_savings"] + max(0.08, added_baseline - added_spend), 2
    )
    total_baseline = next_spend + next_savings
    next_savings_pct = round((next_savings / total_baseline) * 100) if total_baseline > 0 else 0
    escalations_added = sum(1 for r in new_requests if r["status"] == "Escalated")
    prev_escalations = round((base["kpis"]["escalation_rate"] / 100.0) * base["kpis"]["requests"])
    next_escalation_rate = round(((prev_escalations + escalations_added) / next_requests_count) * 100.0, 1)

    next_daily_costs = []
    last_idx = len(base["daily_costs"]) - 1
    for idx, pt in enumerate(base["daily_costs"]):
        if idx == last_idx:
            next_daily_costs.append(
                {
                    **pt,
                    "autopilot": round(pt["autopilot"] + added_spend, 2),
                    "baseline": round(pt["baseline"] + added_baseline * 0.35, 2),
                }
            )
        else:
            next_daily_costs.append(dict(pt))

    model_additions: dict[str, int] = {m: 0 for m in MODEL_OPTIONS}
    for r in new_requests:
        model_additions[r["model"]] = model_additions.get(r["model"], 0) + 1

    next_scorecard = []
    for row in base["model_scorecard"]:
        next_scorecard.append(
            {
                "model": row["model"],
                "requests": row["requests"] + model_additions.get(row["model"], 0),
                "quality": round(
                    min(0.95, max(0.78, row["quality"] + (rand() - 0.48) * 0.01)),
                    2,
                ),
            }
        )

    result = deepcopy(base)
    result["kpis"] = {
        **base["kpis"],
        "requests": next_requests_count,
        "actual_spend": next_spend,
        "est_savings": next_savings,
        "savings_percent": next_savings_pct,
        "escalation_rate": next_escalation_rate,
    }
    result["daily_costs"] = next_daily_costs
    result["model_scorecard"] = next_scorecard
    result["requests"] = new_requests + base["requests"]
    return result


def compute_tier_split(
    moderate_threshold: float,
    complex_threshold: float,
    base_split: Optional[dict[str, int]] = None,
) -> dict[str, int]:
    """Compute resulting Simple/Moderate/Complex traffic percentages from classifier thresholds."""
    base = base_split or {"Simple": 50, "Moderate": 33, "Complex": 17}
    delta_mod = moderate_threshold - 0.35
    delta_comp = complex_threshold - 0.70

    simple = round(base["Simple"] + delta_mod * 85)
    complex_pct = round(base["Complex"] - delta_comp * 85)
    simple = max(5, min(88, simple))
    complex_pct = max(4, min(85, complex_pct))
    if simple + complex_pct > 95:
        excess = simple + complex_pct - 95
        simple = max(5, simple - (excess + 1) // 2)
        complex_pct = max(4, complex_pct - excess // 2)
    moderate = 100 - simple - complex_pct
    return {"Simple": simple, "Moderate": moderate, "Complex": complex_pct}


def get_model_roles(model: str, tier_rules: dict[str, dict[str, Any]]) -> list[str]:
    """Return dynamic catalog role labels based on current tier rules."""
    roles: list[str] = []
    for tier in TIER_ORDER:
        if tier_rules[tier]["primary_model"] == model:
            suffix = ", baseline" if model == "claude-sonnet" else ""
            roles.append(f"{tier} primary{suffix}")
    if not roles:
        roles.append("Baseline" if model == "claude-sonnet" else "Spare")
    return roles


PINNED_BALANCED_ESCALATIONS: list[dict[str, Any]] = [
    {
        "id": "req_7f3a91",
        "time": "20:12",
        "prompt": "Translate this contract clause into legal French with preserved liability terms",
        "tier": "Moderate",
        "reason": "Quality below floor",
        "quality_from": 0.74,
        "quality_to": 0.89,
        "status": "Fixed",
    },
    {
        "id": "req_7f3a64",
        "time": "19:58",
        "prompt": "Draft a polite follow-up to a late invoice without sounding confrontational",
        "tier": "Simple",
        "reason": "Quality below floor",
        "quality_from": 0.76,
        "quality_to": 0.86,
        "status": "Fixed",
    },
    {
        "id": "req_7f39e0",
        "time": "19:41",
        "prompt": "Extract all dates and amounts from this remittance notice into JSON",
        "tier": "Simple",
        "reason": "Provider timeout",
        "quality_from": None,
        "quality_to": 0.91,
        "status": "Fixed",
    },
    {
        "id": "req_7f3902",
        "time": "18:55",
        "prompt": "Compare two pricing plans and recommend a migration path for enterprise seats",
        "tier": "Moderate",
        "reason": "Quality below floor",
        "quality_from": 0.79,
        "quality_to": 0.80,
        "status": "Review",
    },
    {
        "id": "req_7f38a7",
        "time": "18:20",
        "prompt": "Write a regex that matches ISO-8601 timestamps with optional timezone offsets",
        "tier": "Simple",
        "reason": "Quality below floor",
        "quality_from": 0.71,
        "quality_to": 0.88,
        "status": "Fixed",
    },
    {
        "id": "req_7f3855",
        "time": "17:46",
        "prompt": "Explain why this unit test fails intermittently under parallel execution",
        "tier": "Moderate",
        "reason": "Low classifier confidence",
        "quality_from": 0.78,
        "quality_to": 0.90,
        "status": "Fixed",
    },
    {
        "id": "req_7f37c3",
        "time": "17:02",
        "prompt": "Summarize this 12-page incident postmortem into three executive takeaways",
        "tier": "Moderate",
        "reason": "Quality below floor",
        "quality_from": 0.72,
        "quality_to": 0.78,
        "status": "Review",
    },
]

EXTRA_ESCALATION_PROMPTS: dict[str, list[str]] = {
    "Simple": [
        "Normalize customer shipping addresses from raw form text",
        "Classify support ticket urgency and extract order ID",
        "Rewrite onboarding welcome email with friendlier tone",
        "Convert markdown bullet summary into structured JSON",
        "Translate product return instructions into Spanish",
    ],
    "Moderate": [
        "Generate unit tests for webhook signature verification",
        "Summarize weekly engineering release notes cleanly",
        "Write SQL query for 30-day cohort retention breakdown",
        "Compare two vendor SLA clauses for uptime penalties",
        "Explain OAuth2 refresh token rotation edge cases",
    ],
}

BALANCED_DAILY_COUNTS: list[int] = [6, 7, 5, 8, 6, 5, 9, 7, 6, 8, 7, 5, 6, 6]


def get_escalations_overview(
    scenario: dict[str, Any],
    routing_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute demo escalation KPIs, daily counts, reason breakdowns, and rows."""
    kpis = scenario["kpis"]
    total_requests = kpis["requests"]
    total_escalations = max(1, int((kpis["escalation_rate"] / 100.0) * total_requests + 0.499999))
    fixed_count = round(total_escalations * (83 / 91))
    needs_review_count = max(0, total_escalations - fixed_count)
    fixed_percent = round((fixed_count / total_escalations) * 100)

    total_spend = kpis["actual_spend"]
    extra_cost = round(total_escalations * 0.0067, 2)
    extra_cost_percent = round((extra_cost / total_spend) * 100) if total_spend > 0 else 0

    if scenario["id"] == "balanced" and total_escalations == 91:
        daily_counts = list(BALANCED_DAILY_COUNTS)
    else:
        base_sum = sum(BALANCED_DAILY_COUNTS)
        daily_counts = [
            max(1, round((v / base_sum) * total_escalations))
            for v in BALANCED_DAILY_COUNTS
        ]
        diff = total_escalations - sum(daily_counts)
        daily_counts[-1] = max(1, daily_counts[-1] + diff)

    quality_count = round(total_escalations * 0.64)
    timeout_count = round(total_escalations * 0.21)
    confidence_count = max(0, total_escalations - quality_count - timeout_count)

    simple_ratio = (
        0.68
        if scenario["id"] == "support-bot"
        else 0.34
        if scenario["id"] == "code-assistant"
        else 49 / 91
    )
    simple_count = round(total_escalations * simple_ratio)
    moderate_count = max(0, total_escalations - simple_count)

    tier_rules = routing_config["tier_rules"]
    simple_esc_model = tier_rules["Simple"]["escalation_model"]
    mod_esc_model = tier_rules["Moderate"]["escalation_model"]
    comp_esc_model = tier_rules["Complex"]["escalation_model"]

    simple_path = (
        f"{tier_rules['Simple']['primary_model']} to "
        f"{tier_rules['Simple']['primary_model'] if simple_esc_model == 'None' else simple_esc_model}"
    )
    moderate_path = (
        f"{tier_rules['Moderate']['primary_model']} to "
        f"{'claude-sonnet' if mod_esc_model == 'None' else mod_esc_model}"
    )

    pinned = (
        [
            {
                **entry,
                "path": simple_path if entry["tier"] == "Simple" else moderate_path,
            }
            for entry in PINNED_BALANCED_ESCALATIONS
        ]
        if scenario["id"] == "balanced"
        else []
    )
    rows: list[dict[str, Any]] = list(pinned)

    rem_review = max(0, needs_review_count - sum(1 for r in pinned if r["status"] == "Review"))
    rem_simple = max(0, simple_count - sum(1 for r in pinned if r["tier"] == "Simple"))
    rem_quality = max(0, quality_count - sum(1 for r in pinned if r["reason"] == "Quality below floor"))
    rem_timeout = max(0, timeout_count - sum(1 for r in pinned if r["reason"] == "Provider timeout"))

    seed = 111 if scenario["id"] == "balanced" else (222 if scenario["id"] == "support-bot" else 333)
    rand = mulberry32(seed)
    minutes = 16 * 60 + 48

    for i in range(len(pinned), total_escalations):
        minutes -= int(rand() * 19) + 6
        if minutes < 0:
            minutes += 24 * 60
        hh, mm = divmod(minutes, 60)

        rem_total = total_escalations - i
        if rem_simple > 0 and (rem_simple >= rem_total or rand() < rem_simple / rem_total):
            tier = "Simple"
            rem_simple -= 1
        else:
            tier = "Moderate"

        if rem_review > 0 and (rem_review >= rem_total or rand() < rem_review / rem_total):
            status = "Review"
            rem_review -= 1
        else:
            status = "Fixed"

        if rem_quality > 0 and rand() < (rem_quality / rem_total) + 0.15:
            reason = "Quality below floor"
            rem_quality -= 1
        elif rem_timeout > 0 and rand() < (rem_timeout / rem_total) + 0.10:
            reason = "Provider timeout"
            rem_timeout -= 1
        elif rem_quality > 0:
            reason = "Quality below floor"
            rem_quality -= 1
        elif rem_timeout > 0:
            reason = "Provider timeout"
            rem_timeout -= 1
        else:
            reason = "Low classifier confidence"

        prompts = EXTRA_ESCALATION_PROMPTS[tier]
        prompt = prompts[i % len(prompts)]
        hex_id = format(0x7F3700 - i * 29, "x")
        quality_from = None if reason == "Provider timeout" else round(0.68 + rand() * 0.11, 2)
        quality_to = (
            round(0.74 + rand() * 0.06, 2)
            if status == "Review"
            else round(0.84 + rand() * 0.10, 2)
        )

        rows.append(
            {
                "id": f"req_{hex_id}",
                "time": f"{hh:02d}:{mm:02d}",
                "prompt": prompt,
                "tier": tier,
                "path": simple_path if tier == "Simple" else moderate_path,
                "reason": reason,
                "quality_from": quality_from,
                "quality_to": quality_to,
                "status": status,
            }
        )

    q_pct = round((quality_count / total_escalations) * 100)
    t_pct = round((timeout_count / total_escalations) * 100)
    c_pct = max(0, 100 - q_pct - t_pct)

    return {
        "total_escalations": total_escalations,
        "total_requests": total_requests,
        "escalation_rate": round((total_escalations / total_requests) * 100.0, 1),
        "fixed_count": fixed_count,
        "fixed_percent": fixed_percent,
        "needs_review_count": needs_review_count,
        "extra_cost": extra_cost,
        "total_spend": total_spend,
        "extra_cost_percent": extra_cost_percent,
        "daily_counts": [{"day": str(idx + 1), "count": val} for idx, val in enumerate(daily_counts)],
        "reasons": [
            {"label": "Quality below floor", "count": quality_count, "percentage": q_pct},
            {"label": "Provider error or timeout", "count": timeout_count, "percentage": t_pct},
            {"label": "Low classifier confidence", "count": confidence_count, "percentage": c_pct},
        ],
        "where_they_went": [
            {
                "tier": "Simple",
                "description": "top tier, no escalation" if simple_esc_model == "None" else f"to {simple_esc_model}",
                "count": simple_count,
            },
            {
                "tier": "Moderate",
                "description": "top tier, no escalation" if mod_esc_model == "None" else f"to {mod_esc_model}",
                "count": moderate_count,
            },
            {
                "tier": "Complex",
                "description": "top tier, no escalation" if comp_esc_model == "None" else f"to {comp_esc_model}",
                "count": 0,
            },
        ],
        "rows": rows,
    }


SAMPLE_PROMPTS: list[dict[str, str]] = [
    {"prompt": "What is the capital of Australia?", "tier": "Simple"},
    {
        "prompt": "Summarize the key differences between REST and GraphQL in three bullet points.",
        "tier": "Moderate",
    },
    {
        "prompt": "Review this SQL migration for lock contention and propose a zero-downtime rollout plan.",
        "tier": "Complex",
    },
]

INITIAL_PLAYGROUND_RUNS: list[dict[str, Any]] = [
    {
        "id": "pg-1",
        "time": "20:24",
        "prompt": "Summarize the key differences between REST and GraphQL in three bullet points.",
        "tier": "Moderate",
        "complexity_score": 0.62,
        "model_display": "gpt-4o-mini",
        "final_model": "gpt-4o-mini",
        "escalated": False,
        "cost": 0.00011,
        "baseline_cost": 0.00278,
        "saved_percent": 96,
        "quality": 0.88,
        "latency_seconds": 1.2,
        "tokens_in": 31,
        "tokens_out": 164,
        "steps": [
            {"step": 1, "title": "Classify complexity", "detail": "Prompt features plus a small classifier", "right_text": "Moderate, 0.62"},
            {"step": 2, "title": "Pick model", "detail": "Moderate tier routes to gpt-4o-mini first", "right_text": "14 ms"},
            {"step": 3, "title": "Generate", "detail": "31 tokens in, 164 tokens out", "right_text": "1.1 s"},
            {"step": 4, "title": "Score quality", "detail": "0.88 is above the 0.80 floor, so no escalation", "right_text": "0.88"},
        ],
        "response_paragraphs": [
            "• Data fetching: REST exposes fixed endpoints that return set payloads, while GraphQL lets clients ask a single endpoint for exactly the fields they need.",
            "• Evolution: REST APIs usually add versions such as /v2 as they change, while GraphQL grows a typed schema and deprecates fields in place.",
            "• Caching and tooling: REST works naturally with HTTP caching, while GraphQL needs client-side or persisted-query caching but offers introspection and typed tooling.",
        ],
        "source": "demo",
    },
    {
        "id": "pg-2",
        "time": "20:17",
        "prompt": "What is the capital of Australia?",
        "tier": "Simple",
        "complexity_score": 0.14,
        "model_display": "llama3.1:8b",
        "final_model": "llama3.1:8b",
        "escalated": False,
        "cost": 0.0,
        "baseline_cost": 0.00072,
        "saved_percent": 100,
        "quality": 0.94,
        "latency_seconds": 0.5,
        "tokens_in": 11,
        "tokens_out": 42,
        "steps": [
            {"step": 1, "title": "Classify complexity", "detail": "Prompt features plus a small classifier", "right_text": "Simple, 0.14"},
            {"step": 2, "title": "Pick model", "detail": "Simple tier routes to llama3.1:8b first", "right_text": "9 ms"},
            {"step": 3, "title": "Generate", "detail": "11 tokens in, 42 tokens out", "right_text": "0.4 s"},
            {"step": 4, "title": "Score quality", "detail": "0.94 is above the 0.80 floor, so no escalation", "right_text": "0.94"},
        ],
        "response_paragraphs": [
            "The capital of Australia is Canberra.",
            "Selected as a compromise between Sydney and Melbourne in 1908, Canberra sits within the Australian Capital Territory and serves as the seat of the federal government.",
        ],
        "source": "demo",
    },
    {
        "id": "pg-3",
        "time": "20:09",
        "prompt": "Review this SQL migration for lock contention and propose a zero-downtime rollout plan.",
        "tier": "Complex",
        "complexity_score": 0.89,
        "model_display": "claude-sonnet",
        "final_model": "claude-sonnet",
        "escalated": False,
        "cost": 0.00940,
        "baseline_cost": 0.00940,
        "saved_percent": 0,
        "quality": 0.91,
        "latency_seconds": 2.3,
        "tokens_in": 148,
        "tokens_out": 412,
        "steps": [
            {"step": 1, "title": "Classify complexity", "detail": "Prompt features plus a small classifier", "right_text": "Complex, 0.89"},
            {"step": 2, "title": "Pick model", "detail": "Complex tier routes to claude-sonnet first", "right_text": "16 ms"},
            {"step": 3, "title": "Generate", "detail": "148 tokens in, 412 tokens out", "right_text": "2.1 s"},
            {"step": 4, "title": "Score quality", "detail": "0.91 is above the 0.80 floor, so no escalation", "right_text": "0.91"},
        ],
        "response_paragraphs": [
            "• Lock risk: Avoid ALTER TABLE ... ADD COLUMN ... NOT NULL DEFAULT with volatile expressions or unindexed foreign-key validation, which acquires an ACCESS EXCLUSIVE lock.",
            "• Expand-and-contract: First add the nullable column and CREATE INDEX CONCURRENTLY, backfill in throttled batches, then add a NOT VALID check constraint followed by VALIDATE CONSTRAINT.",
            "• Rollout guardrails: Set lock_timeout = '2s' and statement_timeout = '10s' on migration sessions so blocked DDL fails fast instead of queuing production reads.",
        ],
        "source": "demo",
    },
    {
        "id": "pg-4",
        "time": "19:58",
        "prompt": "Draft a polite follow-up to a late invoice.",
        "tier": "Simple",
        "complexity_score": 0.28,
        "model_display": "llama3.1:8b, then gpt-4o-mini",
        "final_model": "gpt-4o-mini",
        "escalated": True,
        "cost": 0.00006,
        "baseline_cost": 0.00185,
        "saved_percent": 97,
        "quality": 0.86,
        "latency_seconds": 1.5,
        "tokens_in": 22,
        "tokens_out": 112,
        "steps": [
            {"step": 1, "title": "Classify complexity", "detail": "Prompt features plus a small classifier", "right_text": "Simple, 0.28"},
            {"step": 2, "title": "Pick model", "detail": "Simple tier routes to llama3.1:8b first", "right_text": "11 ms"},
            {"step": 3, "title": "Generate (primary)", "detail": "22 tokens in, 96 tokens out · initial quality 0.74", "right_text": "0.4 s"},
            {"step": 4, "title": "Escalate to gpt-4o-mini", "detail": "0.74 fell below 0.80 floor; re-ran and improved to 0.86", "right_text": "0.86"},
        ],
        "response_paragraphs": [
            "Subject: Friendly reminder regarding Invoice #1042",
            "Hi [Name], I hope your week is going well. I wanted to send a quick note to check on Invoice #1042, which came due on [Date]. If payment is already in progress, please disregard this message—otherwise, let me know if you need another copy or any updated details.",
        ],
        "source": "demo",
    },
]


def _compute_prompt_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    entry = next((m for m in MODEL_CATALOG if m["model"] == model), MODEL_CATALOG[1])
    raw = (tokens_in / 1_000_000.0) * entry["input_per_1m"] + (tokens_out / 1_000_000.0) * entry["output_per_1m"]
    return round(raw, 5)


def _estimate_complexity_score(prompt: str) -> float:
    lower = prompt.lower()
    words = [w for w in prompt.strip().split() if w]
    score = min(0.45, len(words) * 0.015)

    moderate_hints = ("summarize", "compare", "difference", "json", "extract", "bullet", "draft", "explain", "sql", "regex")
    complex_hints = (
        "migration",
        "lock",
        "contention",
        "zero-downtime",
        "architecture",
        "failover",
        "race condition",
        "distributed",
        "security",
        "audit",
        "refactor",
    )
    for kw in moderate_hints:
        if kw in lower:
            score += 0.14
    for kw in complex_hints:
        if kw in lower:
            score += 0.24
    if "capital of" in lower or len(words) <= 8:
        score = min(score, 0.24)
    return round(min(0.96, max(0.08, score)), 2)


def _build_tailored_response(prompt: str, tier: str) -> list[str]:
    lower = prompt.lower()
    if "rest" in lower and "graphql" in lower:
        return list(INITIAL_PLAYGROUND_RUNS[0]["response_paragraphs"])
    if "capital of australia" in lower:
        return list(INITIAL_PLAYGROUND_RUNS[1]["response_paragraphs"])
    if "sql migration" in lower or "lock contention" in lower:
        return list(INITIAL_PLAYGROUND_RUNS[2]["response_paragraphs"])
    if "invoice" in lower:
        return list(INITIAL_PLAYGROUND_RUNS[3]["response_paragraphs"])

    snippet = prompt.strip()[:72] + ("..." if len(prompt.strip()) > 72 else "")
    if tier == "Simple":
        return [
            f'Direct response for: "{prompt.strip()}"',
            "Handled cleanly at the lowest tier with deterministic feature checks passing above the quality floor.",
        ]
    if tier == "Moderate":
        return [
            f'• Key summary: Structured response generated for "{snippet}".',
            "• Efficiency: Balanced model tier met formatting and completeness constraints without escalating to the frontier baseline.",
            "• Verification: Quality score exceeded the configured floor.",
        ]
    return [
        f'• Deep analysis: Evaluated constraints, edge cases, and failure modes for "{snippet}".',
        "• Recommendation: Apply staged rollout guardrails, explicit timeouts, and automated verification checks before promoting changes.",
        "• Observability: Track latency, token cost, and post-change quality metrics in the request log.",
    ]


def simulate_playground_run(
    *,
    prompt: str,
    routing_mode: str,
    quality_floor: float,
    include_baseline: bool,
    routing_config: dict[str, Any],
) -> dict[str, Any]:
    """Run deterministic local playground simulation using the active routing config."""
    trimmed = prompt.strip()
    complexity_score = _estimate_complexity_score(trimmed)
    cls_cfg = routing_config["classifier"]

    if routing_mode == "Force Simple tier":
        tier = "Simple"
    elif routing_mode == "Force Moderate tier":
        tier = "Moderate"
    elif routing_mode == "Force Complex (baseline)":
        tier = "Complex"
    elif complexity_score >= cls_cfg["complex_threshold"]:
        tier = "Complex"
    elif complexity_score >= cls_cfg["moderate_threshold"]:
        tier = "Moderate"
    else:
        tier = "Simple"

    rule = routing_config["tier_rules"][tier]
    if routing_mode == "Force Complex (baseline)":
        primary_model = "claude-sonnet"
    elif routing_mode == "Cost-first (prefer local/cheapest)":
        primary_model = "llama3.1:8b"
    else:
        primary_model = rule["primary_model"]

    tokens_in = max(8, round(len(trimmed.split()) * 1.45) + 12)
    tokens_out = 56 if tier == "Simple" else (164 if tier == "Moderate" else 340)

    primary_cat = next((m for m in MODEL_CATALOG if m["model"] == primary_model), MODEL_CATALOG[1])
    if tier == "Complex" and primary_model == "llama3.1:8b":
        raw_quality = 0.72
    elif tier == "Moderate" and primary_model == "llama3.1:8b":
        raw_quality = 0.76
    else:
        raw_quality = primary_cat["avg_quality"] + (0.03 if complexity_score > 0.5 else 0.04)
    initial_quality = round(min(0.95, max(0.68, raw_quality)), 2)

    esc_model = (
        rule["primary_model"]
        if routing_mode == "Cost-first (prefer local/cheapest)" and rule["primary_model"] != primary_model
        else rule["escalation_model"]
    )
    can_escalate = (
        routing_config["escalation_policy"]["escalate_below_floor"]
        and esc_model != "None"
        and esc_model != primary_model
        and routing_mode != "Force Complex (baseline)"
    )
    should_escalate = can_escalate and initial_quality < quality_floor
    final_model = esc_model if should_escalate else primary_model
    final_cat = next((m for m in MODEL_CATALOG if m["model"] == final_model), primary_cat)

    final_quality = (
        round(min(0.96, max(quality_floor + 0.04, final_cat["avg_quality"] + 0.03)), 2)
        if should_escalate
        else initial_quality
    )

    primary_cost = _compute_prompt_cost(primary_model, tokens_in, tokens_out)
    esc_cost = _compute_prompt_cost(final_model, tokens_in, tokens_out) if should_escalate else 0.0
    total_cost = round(primary_cost + esc_cost, 5)

    baseline_cost = _compute_prompt_cost("claude-sonnet", tokens_in, tokens_out) if include_baseline else None
    saved_percent = (
        max(0, round(((baseline_cost - total_cost) / baseline_cost) * 100))
        if baseline_cost is not None and baseline_cost > 0
        else (100 if baseline_cost is not None and total_cost == 0 else None)
    )

    primary_lat = round(primary_cat["base_latency_ms"] / 1000.0, 1)
    total_lat = (
        round((primary_cat["base_latency_ms"] + final_cat["base_latency_ms"]) / 1000.0, 1)
        if should_escalate
        else primary_lat
    )

    now_str = datetime.now().strftime("%H:%M")
    steps = [
        {"step": 1, "title": "Classify complexity", "detail": cls_cfg["mode"], "right_text": f"{tier}, {complexity_score:.2f}"},
        {
            "step": 2,
            "title": "Pick model",
            "detail": (
                f"Cost-first routes to {primary_model}"
                if routing_mode == "Cost-first (prefer local/cheapest)"
                else f"{tier} tier routes to {primary_model} first"
            ),
            "right_text": "14 ms",
        },
        {
            "step": 3,
            "title": "Generate (primary)" if should_escalate else "Generate",
            "detail": f"{tokens_in} tokens in, {tokens_out} tokens out",
            "right_text": f"{primary_lat:.1f} s",
        },
        (
            {
                "step": 4,
                "title": f"Escalate to {final_model}",
                "detail": f"{initial_quality:.2f} fell below {quality_floor:.2f} floor; re-ran and improved to {final_quality:.2f}",
                "right_text": f"{final_quality:.2f}",
            }
            if should_escalate
            else {
                "step": 4,
                "title": "Score quality",
                "detail": (
                    f"{final_quality:.2f} is above the {quality_floor:.2f} floor, so no escalation"
                    if final_quality >= quality_floor
                    else f"{final_quality:.2f} is below the {quality_floor:.2f} floor (no escalation target)"
                ),
                "right_text": f"{final_quality:.2f}",
            }
        ),
    ]

    return {
        "id": f"pg-{int(datetime.now().timestamp() * 1000)}",
        "time": now_str,
        "prompt": trimmed,
        "tier": tier,
        "complexity_score": complexity_score,
        "model_display": f"{primary_model}, then {final_model}" if should_escalate else final_model,
        "final_model": final_model,
        "escalated": should_escalate,
        "cost": total_cost,
        "baseline_cost": baseline_cost,
        "saved_percent": saved_percent,
        "quality": final_quality,
        "latency_seconds": total_lat,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "steps": steps,
        "response_paragraphs": _build_tailored_response(trimmed, tier),
        "source": "demo",
    }


def completion_response_to_playground_run(
    prompt: str,
    completion: dict[str, Any],
    detail: Optional[dict[str, Any]] = None,
    *,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Convert a live FastAPI CompletionResponse (and optional RequestDetailResponse) into Playground UI shape."""
    tier = str(completion.get("complexity") or "simple").capitalize()
    final_model = str(completion.get("escalation_model") or completion.get("model") or "unknown")
    primary_model = str(completion.get("model") or final_model)
    escalated = bool(completion.get("escalated", False))
    actual_cost = float(completion.get("actual_cost_usd") or 0.0)
    baseline_cost = float(completion.get("baseline_highest_tier_cost_usd") or 0.0) if include_baseline else None
    saved_percent = (
        max(0, round(((baseline_cost - actual_cost) / baseline_cost) * 100))
        if baseline_cost is not None and baseline_cost > 0
        else (100 if baseline_cost == 0 and actual_cost == 0 else None)
    )
    quality = completion.get("quality_score")
    quality_val = float(quality) if quality is not None else 0.0
    latency_s = round(float(completion.get("latency_ms") or 0.0) / 1000.0, 2)
    tokens_in = int(completion.get("input_tokens") or 0)
    tokens_out = int(completion.get("output_tokens") or 0)
    conf = float(completion.get("complexity_confidence") or 0.0)

    steps: list[dict[str, Any]] = []
    traces = (detail or {}).get("agent_traces") or []
    if traces:
        for idx, tr in enumerate(traces, start=1):
            steps.append(
                {
                    "step": idx,
                    "title": str(tr.get("agent_name", f"Step {idx}")),
                    "detail": str(tr.get("status", "")),
                    "right_text": f"{float(tr.get('duration_ms') or 0.0):.1f} ms",
                }
            )
    else:
        steps = [
            {
                "step": 1,
                "title": "Classify complexity",
                "detail": "Classifier fallback" if completion.get("classifier_fallback_used") else "ML + rule classifier",
                "right_text": f"{tier}, {conf:.2f}",
            },
            {
                "step": 2,
                "title": "Route & pick model",
                "detail": str(completion.get("routing_reason") or f"Routed to {primary_model}"),
                "right_text": f"{completion.get('provider') or '-'}",
            },
            {
                "step": 3,
                "title": "Execute & verify",
                "detail": f"{tokens_in} tokens in, {tokens_out} tokens out · {completion.get('verification_status')}",
                "right_text": f"{latency_s:.2f} s",
            },
        ]

    content = str(completion.get("content") or "")
    paragraphs = [line for line in content.splitlines() if line.strip()] or [content or "(Empty response)"]

    return {
        "id": str(completion.get("request_id") or f"live-{int(datetime.now().timestamp())}"),
        "time": datetime.now().strftime("%H:%M"),
        "prompt": prompt.strip(),
        "tier": tier if tier in TIER_ORDER else "Moderate",
        "complexity_score": conf,
        "model_display": f"{primary_model}, then {final_model}" if escalated and primary_model != final_model else final_model,
        "final_model": final_model,
        "escalated": escalated,
        "cost": actual_cost,
        "baseline_cost": baseline_cost,
        "saved_percent": saved_percent,
        "quality": quality_val,
        "latency_seconds": latency_s,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "steps": steps,
        "response_paragraphs": paragraphs,
        "source": "live",
    }

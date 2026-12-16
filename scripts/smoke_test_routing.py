"""10-prompt routing smoke test (3 simple, 4 medium, 3 complex)."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from classifier.model import ComplexityClassifier
from router.config import load_litellm_routing_config
from router.litellm_router import TierRouter

SAMPLE_PROMPTS: list[tuple[str, str]] = [
    # 3 simple
    ("simple", "Hi, how are you?"),
    ("simple", "What is the capital of Japan?"),
    ("simple", "What does HTTP stand for?"),
    # 4 medium
    (
        "medium",
        "Summarize the differences between PostgreSQL and SQLite for an MVP API in 4 bullet points.",
    ),
    (
        "medium",
        "Write a Python function to validate email addresses with regex and include two unit test cases.",
    ),
    (
        "medium",
        "Extract company name, invoice total, and due date from this email text into valid JSON.",
    ),
    (
        "medium",
        "Write a SQL query joining orders and customers to return the top 5 spenders over the last 90 days.",
    ),
    # 3 complex
    (
        "complex",
        "Design a production-ready multi-agent LLM routing gateway architecture with step-by-step data flow, failure modes, database schema, security boundaries, and capacity estimates.",
    ),
    (
        "complex",
        "Prove mathematically why greedy per-request cost minimization can violate global SLA latency bounds under M/M/1 queue congestion, and derive a hysteresis-aware stability bound.",
    ),
    (
        "complex",
        "Debug and refactor this asynchronous SQLAlchemy pipeline suffering from SQLite database locks and orphaned background tasks; analyze every concurrency bug step-by-step and provide idempotent code.",
    ),
]


def main() -> int:
    cfg = load_litellm_routing_config("config/routing.yaml")
    classifier = ComplexityClassifier(confidence_threshold=cfg.confidence_threshold)
    tier_router = TierRouter(config=cfg, classifier=classifier)

    print(
        f"{'#':<3} {'Expected':<9} {'Tier':<9} {'Conf':<7} {'Model Alias':<14} "
        f"{'Routed Model':<34} {'Latency(ms)':<12} Prompt"
    )
    print("-" * 115)

    matches = 0
    latencies: list[float] = []
    for idx, (expected, prompt) in enumerate(SAMPLE_PROMPTS, start=1):
        dec = tier_router.classify_and_select(prompt=prompt)
        latencies.append(dec.classifier_latency_ms)
        if dec.tier == expected:
            matches += 1
        short_prompt = (prompt[:48] + "...") if len(prompt) > 48 else prompt
        print(
            f"{idx:<3} {expected:<9} {dec.tier:<9} {dec.confidence:<7.3f} "
            f"{dec.selection.target_alias:<14} {dec.selection.primary_model:<34} "
            f"{dec.classifier_latency_ms:<12.3f} {short_prompt}"
        )

    avg_ms = sum(latencies) / len(latencies)
    max_ms = max(latencies)
    print("-" * 115)
    print(
        f"Summary: {matches}/{len(SAMPLE_PROMPTS)} expected tier matches | "
        f"classifier mean latency={avg_ms:.3f} ms, max={max_ms:.3f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

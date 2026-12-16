"""Model catalog metadata for the LLM Playground, grounded in config/models.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODELS_YAML_PATH = _REPO_ROOT / "config" / "models.yaml"

_MODEL_METADATA: dict[str, dict[str, Any]] = {
    "gpt-4o": {
        "description": (
            "Flagship multimodal OpenAI model built for complex multi-step reasoning, "
            "coding, vision analysis, and structured tool workflows."
        ),
        "max_output": 16384,
        "capabilities": ["Reasoning", "Vision", "Tools", "Streaming", "JSON"],
        "paid": True,
        "logo_text": "OA",
        "logo_bg": "#10a37f",
    },
    "gpt-4o-mini": {
        "description": (
            "Fast, cost-efficient OpenAI model supporting text and vision inputs, "
            "function calling, and low-latency structured extraction."
        ),
        "max_output": 16384,
        "capabilities": ["Vision", "Tools", "Streaming", "JSON"],
        "paid": True,
        "logo_text": "OA",
        "logo_bg": "#10a37f",
    },
    "claude-3-7-sonnet-latest": {
        "description": (
            "High-capability Anthropic model combining extended reasoning, strong code "
            "generation, vision understanding, and reliable tool use."
        ),
        "max_output": 16384,
        "capabilities": ["Reasoning", "Vision", "Tools", "Streaming", "JSON"],
        "paid": True,
        "logo_text": "AN",
        "logo_bg": "#d97757",
    },
    "claude-3-5-haiku-latest": {
        "description": (
            "Compact Anthropic model tuned for rapid conversational responses, "
            "classification, and lightweight agent tasks."
        ),
        "max_output": 8192,
        "capabilities": ["Vision", "Tools", "Streaming", "JSON"],
        "paid": True,
        "logo_text": "AN",
        "logo_bg": "#d97757",
    },
    "qwen2.5:14b": {
        "description": (
            "Local Ollama 14B model suited for private coding, structured JSON "
            "generation, and multi-step reasoning with zero per-token cost."
        ),
        "max_output": 8192,
        "capabilities": ["Reasoning", "Tools", "Streaming", "JSON"],
        "paid": False,
        "logo_text": "OL",
        "logo_bg": "#4f46e5",
    },
    "llama3.2:3b": {
        "description": (
            "Lightweight local Ollama model optimized for fast summaries, simple Q&A, "
            "and offline development without API billing."
        ),
        "max_output": 4096,
        "capabilities": ["Streaming", "JSON"],
        "paid": False,
        "logo_text": "OL",
        "logo_bg": "#4f46e5",
    },
}

_FALLBACK_YAML_ENTRIES: list[dict[str, Any]] = [
    {
        "provider": "openai",
        "model_name": "gpt-4o",
        "display_name": "GPT-4o",
        "max_context_tokens": 128000,
        "supports_json": True,
        "supports_reasoning": True,
        "input_cost_per_1k": 0.0025,
        "enabled": True,
    },
    {
        "provider": "anthropic",
        "model_name": "claude-3-7-sonnet-latest",
        "display_name": "Claude 3.7 Sonnet",
        "max_context_tokens": 200000,
        "supports_json": True,
        "supports_reasoning": True,
        "input_cost_per_1k": 0.0030,
        "enabled": True,
    },
    {
        "provider": "openai",
        "model_name": "gpt-4o-mini",
        "display_name": "GPT-4o Mini",
        "max_context_tokens": 128000,
        "supports_json": True,
        "supports_reasoning": False,
        "input_cost_per_1k": 0.00015,
        "enabled": True,
    },
    {
        "provider": "anthropic",
        "model_name": "claude-3-5-haiku-latest",
        "display_name": "Claude 3.5 Haiku",
        "max_context_tokens": 200000,
        "supports_json": True,
        "supports_reasoning": False,
        "input_cost_per_1k": 0.00080,
        "enabled": True,
    },
    {
        "provider": "ollama",
        "model_name": "qwen2.5:14b",
        "display_name": "Qwen 2.5 14B (Local)",
        "max_context_tokens": 32768,
        "supports_json": True,
        "supports_reasoning": True,
        "input_cost_per_1k": 0.0,
        "enabled": True,
    },
    {
        "provider": "ollama",
        "model_name": "llama3.2:3b",
        "display_name": "Llama 3.2 3B (Local)",
        "max_context_tokens": 8192,
        "supports_json": True,
        "supports_reasoning": False,
        "input_cost_per_1k": 0.0,
        "enabled": True,
    },
]


def _format_context_window(tokens: int) -> str:
    if tokens >= 1_000_000:
        millions = tokens / 1_000_000
        return f"{millions:g} Million tokens"
    if tokens >= 1_000:
        return f"{tokens:,} tokens"
    return f"{tokens} tokens"


def load_models() -> list[dict[str, Any]]:
    """Load enabled models from config/models.yaml enriched with playground metadata."""
    entries: list[dict[str, Any]] = []
    if _MODELS_YAML_PATH.exists():
        try:
            raw = yaml.safe_load(_MODELS_YAML_PATH.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict) and isinstance(raw.get("models"), list):
                entries = raw["models"]
        except Exception:
            entries = []

    if not entries:
        entries = list(_FALLBACK_YAML_ENTRIES)

    models: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.get("enabled", True):
            continue
        model_id = str(entry["model_name"])
        provider = str(entry.get("provider", "openai"))
        meta = _MODEL_METADATA.get(model_id, {})

        ctx_tokens = int(entry.get("max_context_tokens", 128000))
        caps = list(meta.get("capabilities") or [])
        if not caps:
            if entry.get("supports_reasoning"):
                caps.append("Reasoning")
            caps.append("Streaming")
            if entry.get("supports_json"):
                caps.append("JSON")

        paid = meta.get("paid")
        if paid is None:
            paid = float(entry.get("input_cost_per_1k", 0.0)) > 0.0

        models.append(
            {
                "id": model_id,
                "name": str(entry.get("display_name") or model_id),
                "description": meta.get(
                    "description",
                    f"{provider.capitalize()} model configured in models.yaml.",
                ),
                "context_window": ctx_tokens,
                "context_label": _format_context_window(ctx_tokens),
                "max_output": int(meta.get("max_output", min(16384, ctx_tokens))),
                "capabilities": caps,
                "paid": bool(paid),
                "provider": provider,
                "logo_text": meta.get("logo_text", provider[:2].upper()),
                "logo_bg": meta.get("logo_bg", "#6c5ce7"),
            }
        )

    # Order flagship frontier models first so defaults have Vision/Reasoning/Tools/16384 max_output.
    preferred_order = [
        "gpt-4o",
        "claude-3-7-sonnet-latest",
        "gpt-4o-mini",
        "claude-3-5-haiku-latest",
        "qwen2.5:14b",
        "llama3.2:3b",
    ]
    rank = {mid: idx for idx, mid in enumerate(preferred_order)}
    models.sort(key=lambda m: rank.get(m["id"], 99))
    return models


MODELS: list[dict[str, Any]] = load_models()


def get_model_by_id(model_id: str) -> dict[str, Any]:
    """Return the model dict matching `model_id`, falling back to the first model."""
    for model in MODELS:
        if model["id"] == model_id:
            return model
    return MODELS[0]

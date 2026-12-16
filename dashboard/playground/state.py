"""Session state initialization and JSON disk persistence for the Playground."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any
import uuid

import streamlit as st

from dashboard.playground.models import MODELS, get_model_by_id

_REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_FILE_PATH = _REPO_ROOT / ".playground_state.json"

DEFAULT_SETTINGS: dict[str, Any] = {
    "model": MODELS[0]["id"],
    "auto_routing": True,
    "temperature": 0.7,
    "max_tokens": min(16384, int(MODELS[0]["max_output"])),
    "top_p": 0.25,
    "system_prompt": "",
    "search_enabled": False,
}


def format_timestamp(dt: datetime | None = None) -> str:
    """Format timestamp like '11:31 am'."""
    now = dt or datetime.now()
    hour = now.strftime("%I").lstrip("0") or "12"
    return f"{hour}:{now.strftime('%M %p').lower()}"


def _sanitize_settings(raw: Any) -> dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        for key in merged:
            if key in raw and raw[key] is not None:
                merged[key] = raw[key]

    model = get_model_by_id(str(merged["model"]))
    merged["model"] = model["id"]
    merged["temperature"] = round(min(2.0, max(0.0, float(merged["temperature"]))), 1)
    merged["top_p"] = round(min(1.0, max(0.0, float(merged["top_p"]))), 2)
    merged["max_tokens"] = min(int(model["max_output"]), max(256, int(merged["max_tokens"])))
    merged["system_prompt"] = str(merged.get("system_prompt") or "")
    merged["search_enabled"] = bool(merged.get("search_enabled", False))
    merged["auto_routing"] = bool(merged.get("auto_routing", True))
    return merged


def _sanitize_messages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role not in {"user", "assistant"}:
            continue
        cleaned.append(
            {
                "id": str(item.get("id") or uuid.uuid4().hex),
                "role": role,
                "content": str(item.get("content") or ""),
                "timestamp": str(item.get("timestamp") or format_timestamp()),
                "model": str(item.get("model") or DEFAULT_SETTINGS["model"]),
                "status": str(item.get("status") or "ok"),
                "attachments": list(item.get("attachments") or []),
                "analysis": dict(item["analysis"]) if isinstance(item.get("analysis"), dict) else None,
            }
        )
    return cleaned


def load_persisted_state(state_path: Path | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load persisted Playground settings and messages from disk."""
    target = state_path or STATE_FILE_PATH
    if not target.exists():
        return dict(DEFAULT_SETTINGS), []
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return dict(DEFAULT_SETTINGS), []
        return _sanitize_settings(payload.get("settings")), _sanitize_messages(payload.get("messages"))
    except Exception:
        return dict(DEFAULT_SETTINGS), []


def save_persisted_state(
    settings: dict[str, Any],
    messages: list[dict[str, Any]],
    state_path: Path | None = None,
) -> None:
    """Persist Playground settings and conversation history to JSON on disk."""
    target = state_path or STATE_FILE_PATH
    safe_messages = [
        {
            "id": m["id"],
            "role": m["role"],
            "content": m["content"],
            "timestamp": m["timestamp"],
            "model": m.get("model", settings["model"]),
            "status": m.get("status", "ok"),
            "attachments": [str(a) for a in (m.get("attachments") or [])],
        }
        for m in messages
    ]
    payload = {
        "settings": _sanitize_settings(settings),
        "messages": safe_messages,
    }
    try:
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError:
        pass


def init_playground_state() -> None:
    """Initialize Playground session state once from .playground_state.json."""
    if "playground_initialized" not in st.session_state:
        loaded_settings, loaded_messages = load_persisted_state()
        st.session_state.settings = loaded_settings
        st.session_state.messages = loaded_messages
        st.session_state.playground_initialized = True
    else:
        st.session_state.settings = _sanitize_settings(st.session_state.get("settings"))
        st.session_state.messages = _sanitize_messages(st.session_state.get("messages"))

    st.session_state.setdefault("show_settings_panel", True)
    st.session_state.setdefault("pg_theme_mode", "dark")
    st.session_state.setdefault("pg_stop_requested", False)
    st.session_state.setdefault("pg_is_streaming", False)
    st.session_state.setdefault("pg_regenerate_trigger", False)
    st.session_state.setdefault("pg_pending_retry", False)
    st.session_state.setdefault("pg_conversation_id", uuid.uuid4().hex)


def sync_and_save() -> None:
    """Persist the active settings and messages in session_state."""
    save_persisted_state(st.session_state.settings, st.session_state.messages)


def create_message(
    *,
    role: str,
    content: str,
    model: str,
    status: str = "ok",
    attachments: list[str] | None = None,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a normalized message record."""
    return {
        "id": uuid.uuid4().hex,
        "role": role,
        "content": content,
        "timestamp": format_timestamp(),
        "model": model,
        "status": status,
        "attachments": list(attachments or []),
        "analysis": dict(analysis) if isinstance(analysis, dict) else None,
    }


def delete_message_by_id(message_id: str) -> None:
    """Remove a message by ID and persist."""
    st.session_state.messages = [
        m for m in st.session_state.messages if m.get("id") != message_id
    ]
    sync_and_save()


def clear_conversation() -> None:
    """Clear all conversation messages and persist."""
    st.session_state.messages = []
    st.session_state.pg_stop_requested = False
    st.session_state.pg_is_streaming = False
    st.session_state.pg_pending_retry = False
    st.session_state.pg_conversation_id = uuid.uuid4().hex
    sync_and_save()

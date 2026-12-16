"""Unit and AppTest suite for the rebuilt three-zone Streamlit LLM Playground."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard.playground.components import _build_code_snippets
from dashboard.playground.llm import format_provider_error, stream_completion
from dashboard.playground.models import MODELS, get_model_by_id
from dashboard.playground.state import (
    DEFAULT_SETTINGS,
    load_persisted_state,
    save_persisted_state,
)

ENTRYPOINT = str(Path(__file__).resolve().parents[2] / "dashboard" / "streamlit_app.py")


def test_models_catalog_loads_from_repo_config() -> None:
    assert len(MODELS) >= 6
    ids = {m["id"] for m in MODELS}
    assert {"gpt-4o", "gpt-4o-mini", "claude-3-7-sonnet-latest", "llama3.2:3b"}.issubset(ids)
    for model in MODELS:
        assert model["context_window"] > 0
        assert model["max_output"] >= 256
        assert isinstance(model["paid"], bool)
        assert isinstance(model["capabilities"], list)

    assert get_model_by_id("non-existent-model")["id"] == MODELS[0]["id"]


def test_playground_state_json_persistence_and_clamping(tmp_path: Path) -> None:
    state_file = tmp_path / ".playground_state.json"
    bad_settings = {
        "model": "llama3.2:3b",  # max_output = 4096
        "temperature": 9.9,
        "max_tokens": 99999,
        "top_p": -1.0,
        "system_prompt": "Be brief.",
        "search_enabled": True,
    }
    msgs = [
        {"id": "m1", "role": "user", "content": "Hi", "timestamp": "11:31 am", "model": "llama3.2:3b", "status": "ok"},
        {"id": "m2", "role": "assistant", "content": "Hello!", "timestamp": "11:31 am", "model": "llama3.2:3b", "status": "ok"},
    ]
    save_persisted_state(bad_settings, msgs, state_path=state_file)
    loaded_settings, loaded_msgs = load_persisted_state(state_path=state_file)

    assert loaded_settings["model"] == "llama3.2:3b"
    assert loaded_settings["temperature"] == 2.0
    assert loaded_settings["max_tokens"] == 4096
    assert loaded_settings["top_p"] == 0.0
    assert loaded_settings["system_prompt"] == "Be brief."
    assert loaded_settings["search_enabled"] is True
    assert len(loaded_msgs) == 2
    assert loaded_msgs[0]["content"] == "Hi"


def test_error_formatting_links_billing_for_paid_402_403() -> None:
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(402, request=req)
    exc = httpx.HTTPStatusError("Payment required", request=req, response=resp)

    msg = format_provider_error("openai", "gpt-4o", exc)
    assert "HTTP 402" in msg
    assert "https://platform.openai.com/account/billing" in msg


def test_stream_completion_missing_key_yields_readable_error(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    meta: dict[str, object] = {}
    with patch("dashboard.playground.llm._read_secret", return_value=None):
        chunks = list(
            stream_completion(
                settings={**DEFAULT_SETTINGS, "model": "gpt-4o"},
                history=[{"role": "user", "content": "Hello"}],
                result_meta=meta,
            )
        )
    text = "".join(chunks)
    assert meta["status"] == "error"
    assert "OPENAI_API_KEY" in text
    assert "https://platform.openai.com/api-keys" in text


def test_stream_completion_openai_sdk_and_early_stop() -> None:
    fake_chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="!"))]),
    ]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = iter(fake_chunks)

    meta: dict[str, object] = {}
    seen = 0

    def _stop_after_two() -> bool:
        nonlocal seen
        seen += 1
        return seen > 2

    with (
        patch("dashboard.playground.llm._read_secret", side_effect=lambda k, d=None: "sk-real-key" if k == "OPENAI_API_KEY" else d),
        patch("dashboard.playground.llm.openai.OpenAI", return_value=fake_client),
    ):
        output = list(
            stream_completion(
                settings={**DEFAULT_SETTINGS, "model": "gpt-4o", "system_prompt": "Be concise."},
                history=[{"role": "user", "content": "Hi"}],
                should_stop=_stop_after_two,
                result_meta=meta,
            )
        )

    assert "".join(output) == "Hello world"
    assert meta["status"] == "stopped"


def test_code_snippets_use_env_vars_never_hardcoded_keys() -> None:
    snippets = _build_code_snippets(
        {**DEFAULT_SETTINGS, "model": "claude-3-7-sonnet-latest", "system_prompt": "Answer concisely"},
        [{"role": "user", "content": "Explain SSE", "status": "ok"}],
    )
    assert "$ANTHROPIC_API_KEY" in snippets["cURL"]
    assert 'os.environ["ANTHROPIC_API_KEY"]' in snippets["Python"]
    assert "process.env.ANTHROPIC_API_KEY" in snippets["JavaScript"]
    assert "sk-" not in snippets["Python"]


def test_playground_v2_apptest_chat_settings_actions_and_persistence(tmp_path: Path) -> None:
    state_file = tmp_path / ".playground_state.json"
    offline_client = MagicMock()
    offline_client.base_url = "http://127.0.0.1:8000"
    offline_client.get_health.return_value = (None, "offline")

    def _fake_stream(**kwargs):
        yield "Streamed "
        yield "assistant reply."

    st.cache_resource.clear()
    st.cache_data.clear()
    with (
        patch("dashboard.state.AutopilotAPIClient", return_value=offline_client),
        patch("dashboard.playground.state.STATE_FILE_PATH", state_file),
        patch("dashboard.playground.page.stream_completion", side_effect=_fake_stream),
    ):
        at = AppTest.from_file(ENTRYPOINT, default_timeout=15).run()
        at.switch_page("app_pages/playground.py").run()
        assert not at.exception

        # Update sliders & system prompt & search toggle
        at.slider(key="pg_set_temp").set_value(1.1).run()
        at.slider(key="pg_set_top_p").set_value(0.5).run()
        at.text_area(key="pg_set_sys_prompt").set_value("Answer with code first.").run()
        at.toggle(key="pg_search_toggle").set_value(True).run()
        assert not at.exception
        assert at.session_state["settings"]["temperature"] == 1.1
        assert at.session_state["settings"]["top_p"] == 0.5
        assert at.session_state["settings"]["search_enabled"] is True

        # Submit a prompt via chat_input and verify streaming + persistence
        at.chat_input(key="pg_chat_input").set_value("Write a Python hello world").run()
        assert not at.exception
        msgs = at.session_state["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == "Streamed assistant reply."
        assert state_file.exists()

        # Regenerate assistant reply
        assistant_id = msgs[1]["id"]
        at.button(key=f"regen_{assistant_id}").click().run()
        assert not at.exception
        assert len(at.session_state["messages"]) == 2

        # Open Get code dialog & toggle Parameters sidebar
        at.button(key="pg_get_code_btn").click().run()
        assert not at.exception
        at.button(key="pg_toggle_params_btn").click().run()
        assert not at.exception
        assert at.session_state["show_settings_panel"] is False

        # Clear conversation
        at.button(key="pg_clear_chat_btn").click().run()
        assert not at.exception
        assert at.session_state["messages"] == []


def test_playground_auto_routing_and_complexity_analyzer_ui(tmp_path: Path) -> None:
    """Verify Auto Routing classifies first, routes selected model to execution, handles fallback, and honors manual mode."""
    state_file = tmp_path / ".playground_auto_state.json"
    offline_client = MagicMock()
    offline_client.base_url = "http://127.0.0.1:8000"
    offline_client.get_health.return_value = (None, "offline")

    executed_models: list[str] = []
    fail_once_for_complex = {"flag": True}

    def _model_aware_stream(*, settings, result_meta=None, **kwargs):
        chosen = str(settings["model"])
        executed_models.append(chosen)
        if chosen == "gpt-4o" and fail_once_for_complex["flag"]:
            fail_once_for_complex["flag"] = False
            if result_meta is not None:
                result_meta["status"] = "error"
            yield "Simulated 402 billing failure on gpt-4o"
            return
        if result_meta is not None:
            result_meta["status"] = "ok"
        yield f"Executed cleanly on {chosen}"

    st.cache_resource.clear()
    st.cache_data.clear()
    with (
        patch("dashboard.state.AutopilotAPIClient", return_value=offline_client),
        patch("dashboard.playground.state.STATE_FILE_PATH", state_file),
        patch("dashboard.playground.page.stream_completion", side_effect=_model_aware_stream),
    ):
        at = AppTest.from_file(ENTRYPOINT, default_timeout=20).run()
        at.switch_page("app_pages/playground.py").run()
        assert not at.exception
        assert at.session_state["settings"]["auto_routing"] is True

        # 1. Simple prompt -> SIMPLE -> routes to llama3.2:3b
        at.chat_input(key="pg_chat_input").set_value("What is the capital of Japan?").run()
        assert not at.exception
        msg1 = at.session_state["messages"][-1]
        assert msg1["analysis"]["complexity_level"] == "SIMPLE"
        assert msg1["analysis"]["selected_model"] == "ollama/llama3.2:3b"
        assert executed_models[-1] == "llama3.2:3b"

        # 2. Complex prompt -> gpt-4o fails once -> automatic runtime fallback executes claude-3-7-sonnet-latest
        at.chat_input(key="pg_chat_input").set_value(
            "Build a production-ready FastAPI + PostgreSQL REST API microservice with JWT auth, "
            "rate limiting, Alembic migrations, Docker Compose, and pytest integration tests."
        ).run()
        assert not at.exception
        msg2 = at.session_state["messages"][-1]
        assert msg2["analysis"]["complexity_level"] == "COMPLEX"
        assert msg2["analysis"]["fallback_used"] is True
        assert msg2["analysis"]["execution_status"] == "fallback_completed"
        assert msg2["analysis"]["selected_model"] == "anthropic/claude-3-7-sonnet-latest"
        assert "gpt-4o" in executed_models
        assert executed_models[-1] == "claude-3-7-sonnet-latest"

        # 3. Disable Auto Routing -> honors manual selection directly
        at.toggle(key="pg_auto_routing_toggle").set_value(False).run()
        assert at.session_state["settings"]["auto_routing"] is False
        at.session_state["settings"]["model"] = "gpt-4o"
        at.chat_input(key="pg_chat_input").set_value("What is 2 + 2?").run()
        assert not at.exception
        msg3 = at.session_state["messages"][-1]
        assert msg3["analysis"]["auto_routed"] is False
        assert msg3["analysis"]["selected_model"] == "openai/gpt-4o"
        assert executed_models[-1] == "gpt-4o"

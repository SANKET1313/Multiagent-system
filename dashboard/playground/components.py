"""UI components for the dark three-zone LLM Playground."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from dashboard.playground.analyzer import render_prompt_complexity_analyzer
from dashboard.playground.models import MODELS, get_model_by_id
from dashboard.playground.state import (
    clear_conversation,
    delete_message_by_id,
    format_timestamp,
    sync_and_save,
)

_STYLES_PATH = Path(__file__).resolve().parent / "styles.css"

_CAP_ICONS: dict[str, str] = {
    "Reasoning": "&#9889;",
    "Vision": "&#128065;",
    "Tools": "&#9881;",
    "Streaming": "&#8644;",
    "JSON": "&#123;&#125;",
}


def load_styles(*, light_mode: bool = False) -> None:
    """Inject playground styles.css once per render, plus optional light override."""
    css = _STYLES_PATH.read_text(encoding="utf-8")
    if light_mode:
        css += """
[data-testid="stAppViewContainer"], .stApp {
  background-color: #f8f9fc !important;
  color: #161822 !important;
}
.pg-model-card, .st-key-pg_settings_panel, .st-key-pg_composer_box {
  background: #ffffff !important;
  border-color: #dce0ec !important;
  color: #161822 !important;
}
.pg-model-name, .pg-assistant-name, .pg-context-val, .pg-param-label {
  color: #161822 !important;
}
.pg-analyzer-card {
  background: #ffffff !important;
  border-color: #d6dae8 !important;
}
.pg-an-model, .pg-an-model code, .pg-an-metric strong {
  color: #161822 !important;
}
.pg-an-mode {
  color: #5b21b6 !important;
  background: rgba(124, 108, 240, 0.12) !important;
}
.pg-an-factor {
  color: #334155 !important;
}
.pg-cap-pill {
  background: #eef0f7 !important;
  border-color: #d4d9ea !important;
  color: #2b3042 !important;
}
.pg-user-bubble {
  background: #6c5ce7 !important;
  color: #ffffff !important;
}
"""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _capability_pills_html(capabilities: list[str]) -> str:
    pills: list[str] = []
    for cap in capabilities:
        icon = _CAP_ICONS.get(cap, "&bull;")
        safe_cap = html.escape(cap)
        pills.append(
            f'<span class="pg-cap-pill" aria-label="{safe_cap} capability">'
            f"<span>{icon}</span><span>{safe_cap}</span></span>"
        )
    return "".join(pills)


def _logo_tile_html(model: dict[str, Any], small: bool = False) -> str:
    cls = "pg-model-logo pg-model-logo-sm" if small else "pg-model-logo"
    bg = html.escape(str(model.get("logo_bg", "#6c5ce7")))
    txt = html.escape(str(model.get("logo_text", "AI")))
    return f'<span class="{cls}" style="background:{bg};" aria-hidden="true">{txt}</span>'


def _select_model(model_id: str) -> None:
    model = get_model_by_id(model_id)
    st.session_state.settings["model"] = model["id"]
    max_out = int(model["max_output"])
    if int(st.session_state.settings["max_tokens"]) > max_out:
        st.session_state.settings["max_tokens"] = max_out
    st.session_state["pg_set_max_tokens"] = int(st.session_state.settings["max_tokens"])
    sync_and_save()


def _sync_widget_keys_from_settings() -> None:
    s = st.session_state.settings
    st.session_state.setdefault("pg_set_temp", float(s["temperature"]))
    st.session_state.setdefault("pg_set_max_tokens", int(s["max_tokens"]))
    st.session_state.setdefault("pg_set_top_p", float(s["top_p"]))
    st.session_state.setdefault("pg_set_sys_prompt", str(s.get("system_prompt") or ""))
    st.session_state.setdefault("pg_search_toggle", bool(s.get("search_enabled", False)))
    st.session_state.setdefault("pg_auto_routing_toggle", bool(s.get("auto_routing", True)))

    # Clamp max_tokens slider session value if active model changed
    model = get_model_by_id(s["model"])
    max_out = int(model["max_output"])
    if int(st.session_state["pg_set_max_tokens"]) > max_out:
        st.session_state["pg_set_max_tokens"] = max_out


def _on_param_change() -> None:
    s = st.session_state.settings
    s["temperature"] = round(float(st.session_state.pg_set_temp), 1)
    s["max_tokens"] = int(st.session_state.pg_set_max_tokens)
    s["top_p"] = round(float(st.session_state.pg_set_top_p), 2)
    s["system_prompt"] = str(st.session_state.pg_set_sys_prompt)
    sync_and_save()


def _on_search_toggle() -> None:
    st.session_state.settings["search_enabled"] = bool(st.session_state.pg_search_toggle)
    sync_and_save()


def _on_auto_routing_toggle() -> None:
    st.session_state.settings["auto_routing"] = bool(st.session_state.pg_auto_routing_toggle)
    st.session_state.pop("pg_live_preview", None)
    sync_and_save()


def _build_code_snippets(settings: dict[str, Any], messages: list[dict[str, Any]]) -> dict[str, str]:
    model = get_model_by_id(settings["model"])
    provider = model["provider"]
    model_id = model["id"]
    temp = float(settings["temperature"])
    max_toks = int(settings["max_tokens"])
    top_p = float(settings["top_p"])
    sys_prompt = str(settings.get("system_prompt") or "").strip()

    chat_turns = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m.get("status") != "error" and m.get("content")
    ] or [{"role": "user", "content": "Hello!"}]

    if provider == "anthropic":
        payload = {
            "model": model_id,
            "max_tokens": max_toks,
            "temperature": temp,
            "top_p": top_p,
            "stream": True,
            "messages": chat_turns,
        }
        if sys_prompt:
            payload["system"] = sys_prompt
        json_body = json.dumps(payload, indent=2)
        curl_code = (
            "curl https://api.anthropic.com/v1/messages \\\n"
            '  -H "x-api-key: $ANTHROPIC_API_KEY" \\\n'
            '  -H "anthropic-version: 2023-06-01" \\\n'
            '  -H "content-type: application/json" \\\n'
            f"  -d '{json_body}'"
        )
        py_code = (
            "import os\nimport anthropic\n\n"
            'client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])\n'
            f"with client.messages.stream(\n"
            f"    model={model_id!r},\n"
            f"    max_tokens={max_toks},\n"
            f"    temperature={temp},\n"
            f"    top_p={top_p},\n"
            + (f"    system={sys_prompt!r},\n" if sys_prompt else "")
            + f"    messages={json.dumps(chat_turns, indent=4)},\n"
            ") as stream:\n"
            '    for text in stream.text_stream:\n        print(text, end="", flush=True)'
        )
        js_code = (
            'import Anthropic from "@anthropic-ai/sdk";\n\n'
            "const client = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });\n"
            f"const stream = await client.messages.stream({json_body});\n"
            'for await (const event of stream) {\n'
            '  if (event.type === "content_block_delta") process.stdout.write(event.delta.text ?? "");\n'
            "}"
        )
        return {"cURL": curl_code, "Python": py_code, "JavaScript": js_code}

    full_msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + chat_turns
    if provider == "ollama":
        payload = {
            "model": model_id,
            "messages": full_msgs,
            "stream": True,
            "options": {"temperature": temp, "num_predict": max_toks, "top_p": top_p},
        }
        json_body = json.dumps(payload, indent=2)
        curl_code = (
            "curl http://localhost:11434/api/chat \\\n"
            '  -H "Content-Type: application/json" \\\n'
            f"  -d '{json_body}'"
        )
        py_code = (
            "import httpx, json\n\n"
            f"payload = {json_body}\n"
            'with httpx.Client() as client:\n'
            '    with client.stream("POST", "http://localhost:11434/api/chat", json=payload) as r:\n'
            '        for line in r.iter_lines():\n'
            '            if line:\n'
            '                print(json.loads(line).get("message", {}).get("content", ""), end="")'
        )
        js_code = (
            'const res = await fetch("http://localhost:11434/api/chat", {\n'
            '  method: "POST",\n'
            '  headers: { "Content-Type": "application/json" },\n'
            f"  body: JSON.stringify({json_body}),\n"
            "});"
        )
        return {"cURL": curl_code, "Python": py_code, "JavaScript": js_code}

    payload = {
        "model": model_id,
        "messages": full_msgs,
        "temperature": temp,
        "max_tokens": max_toks,
        "top_p": top_p,
        "stream": True,
    }
    json_body = json.dumps(payload, indent=2)
    curl_code = (
        "curl https://api.openai.com/v1/chat/completions \\\n"
        '  -H "Authorization: Bearer $OPENAI_API_KEY" \\\n'
        '  -H "Content-Type: application/json" \\\n'
        f"  -d '{json_body}'"
    )
    py_code = (
        "import os\nfrom openai import OpenAI\n\n"
        'client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])\n'
        "stream = client.chat.completions.create(\n"
        f"    model={model_id!r},\n"
        f"    messages={json.dumps(full_msgs, indent=4)},\n"
        f"    temperature={temp},\n"
        f"    max_tokens={max_toks},\n"
        f"    top_p={top_p},\n"
        "    stream=True,\n"
        ")\n"
        'for chunk in stream:\n    print(chunk.choices[0].delta.content or "", end="", flush=True)'
    )
    js_code = (
        'import OpenAI from "openai";\n\n'
        "const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });\n"
        f"const stream = await client.chat.completions.create({json_body});\n"
        'for await (const chunk of stream) {\n'
        '  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");\n'
        "}"
    )
    return {"cURL": curl_code, "Python": py_code, "JavaScript": js_code}


@st.dialog("Get code", width="large")
def show_get_code_dialog(settings: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    """Display copyable cURL, Python, and JavaScript snippets for the current session."""
    snippets = _build_code_snippets(settings, messages)
    tab_curl, tab_py, tab_js = st.tabs(["cURL", "Python", "JavaScript"])
    with tab_curl:
        st.code(snippets["cURL"], language="bash")
    with tab_py:
        st.code(snippets["Python"], language="python")
    with tab_js:
        st.code(snippets["JavaScript"], language="javascript")


@st.dialog("Change model", width="large")
def show_change_model_dialog(active_model_id: str) -> None:
    """Modal model picker displaying full metadata, capabilities, and pricing tier."""
    for model in MODELS:
        is_current = model["id"] == active_model_id
        with st.container(border=True):
            cols = st.columns([4, 1.3], vertical_alignment="center")
            with cols[0]:
                caps_html = _capability_pills_html(model["capabilities"])
                tier_label = "Paid API" if model["paid"] else "Local / Free"
                st.markdown(
                    f'<div class="pg-model-card-head">'
                    f'{_logo_tile_html(model)}'
                    f'<div><div class="pg-model-name">{html.escape(model["name"])} · {tier_label}</div>'
                    f'<div class="pg-model-id">{html.escape(model["id"])} · {html.escape(model["context_label"])}</div></div>'
                    f"</div>"
                    f'<div class="pg-model-desc">{html.escape(model["description"])}</div>'
                    f'<div class="pg-cap-row">{caps_html}</div>',
                    unsafe_allow_html=True,
                )
            with cols[1]:
                if st.button(
                    "Selected" if is_current else "Select",
                    key=f"dlg_pick_model_{model['id']}",
                    type="primary" if is_current else "secondary",
                    width="stretch",
                ):
                    _select_model(model["id"])
                    st.rerun()


def render_top_bar(settings: dict[str, Any], messages: list[dict[str, Any]]) -> None:
    """Render top bar: model selector popover + capability chips on left; actions on right."""
    _sync_widget_keys_from_settings()
    model = get_model_by_id(settings["model"])
    top_caps = [c for c in model["capabilities"] if c in {"Reasoning", "Vision", "Tools"}]

    left_col, right_col = st.columns([3.2, 2.8], vertical_alignment="center")

    with left_col:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.toggle(
                "Auto Routing",
                key="pg_auto_routing_toggle",
                on_change=_on_auto_routing_toggle,
                help="Classify every prompt (SIMPLE, MEDIUM, COMPLEX, REASONING) and automatically select the best model.",
            )
            with st.popover(
                f"{model['name']}",
                icon=":material/smart_toy:",
                help="Select active fallback/manual LLM model",
            ):
                for m in MODELS:
                    is_active = m["id"] == model["id"]
                    tier_tag = "Paid" if m["paid"] else "Free"
                    label = f"**{m['name']}** (`{m['id']}`) · {tier_tag}"
                    if st.button(
                        label,
                        key=f"pop_model_{m['id']}",
                        type="primary" if is_active else "tertiary",
                        width="stretch",
                    ):
                        _select_model(m["id"])
                        st.rerun()

            if top_caps:
                st.markdown(
                    f'<div class="pg-cap-row" aria-label="Selected model capabilities">{_capability_pills_html(top_caps)}</div>',
                    unsafe_allow_html=True,
                )

    with right_col:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            if st.button(
                "Parameters",
                icon=":material/tune:",
                type="tertiary",
                key="pg_toggle_params_btn",
                help="Show or hide the right-hand settings panel",
            ):
                st.session_state.show_settings_panel = not st.session_state.show_settings_panel
                st.rerun()

            if st.button(
                "Get code",
                icon=":material/code:",
                type="tertiary",
                key="pg_get_code_btn",
                help="View cURL, Python, and JavaScript snippets",
            ):
                show_get_code_dialog(settings, messages)

            if st.button(
                "Clear",
                key="pg_clear_chat_btn",
                help="Clear the current conversation",
            ):
                clear_conversation()
                st.rerun()

            is_dark = st.session_state.get("pg_theme_mode", "dark") == "dark"
            if st.button(
                "",
                icon=":material/light_mode:" if is_dark else ":material/dark_mode:",
                key="pg_theme_toggle_btn",
                help="Toggle Playground dark or light surface appearance",
            ):
                st.session_state.pg_theme_mode = "light" if is_dark else "dark"
                st.rerun()


def _trigger_copy(text: str) -> None:
    st.html(
        f"<script>if (navigator.clipboard) {{ navigator.clipboard.writeText({json.dumps(text)}); }}</script>",
        unsafe_allow_javascript=True,
    )
    st.toast("Copied message to clipboard", icon=":material/content_copy:")


def render_message_list(
    messages: list[dict[str, Any]],
    *,
    on_regenerate: Callable[[str], None],
) -> None:
    """Render all persisted messages inside the scrollable chat container."""
    if not messages:
        st.caption(
            "Start a conversation below. Choose models, adjust parameters, and inspect code snippets from the top bar."
        )
        return

    for msg in messages:
        msg_id = msg["id"]
        role = msg["role"]
        content = msg["content"]
        ts = msg.get("timestamp") or format_timestamp()

        if role == "user":
            with st.chat_message("user", avatar=":material/person:"):
                attachments_html = ""
                if msg.get("attachments"):
                    names = ", ".join(html.escape(a) for a in msg["attachments"])
                    attachments_html = f'<div class="pg-user-attachments">Attached: {names}</div>'

                st.markdown(
                    f'<div class="pg-user-row">'
                    f'<div class="pg-user-bubble">{html.escape(content)}{attachments_html}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.container(horizontal=True, horizontal_alignment="right"):
                    if st.button(
                        "Copy",
                        icon=":material/content_copy:",
                        type="tertiary",
                        key=f"copy_{msg_id}",
                    ):
                        _trigger_copy(content)
                    if st.button(
                        "Delete",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"del_{msg_id}",
                    ):
                        delete_message_by_id(msg_id)
                        st.rerun()
        else:
            model_info = get_model_by_id(msg.get("model") or st.session_state.settings["model"])
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(
                    f'<div class="pg-assistant-head">'
                    f'<div class="pg-assistant-meta">'
                    f'{_logo_tile_html(model_info, small=True)}'
                    f'<span class="pg-assistant-name">{html.escape(model_info["name"])}</span>'
                    f"</div>"
                    f'<span class="pg-timestamp">{html.escape(ts)}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                if msg.get("analysis"):
                    render_prompt_complexity_analyzer(msg["analysis"])
                if msg.get("status") == "error":
                    st.error("Execution error on selected model/provider:", icon=":material/error:")
                st.markdown(content)
                if msg.get("status") == "stopped":
                    st.caption("Generation stopped early.")

                with st.container(horizontal=True):
                    if st.button(
                        "Copy",
                        icon=":material/content_copy:",
                        type="tertiary",
                        key=f"copy_{msg_id}",
                    ):
                        _trigger_copy(content)
                    if st.button(
                        "Regenerate",
                        icon=":material/refresh:",
                        type="tertiary",
                        key=f"regen_{msg_id}",
                    ):
                        on_regenerate(msg_id)
                        st.rerun()
                    if st.button(
                        "Delete",
                        icon=":material/delete:",
                        type="tertiary",
                        key=f"del_{msg_id}",
                    ):
                        delete_message_by_id(msg_id)
                        st.rerun()


def render_composer(settings: dict[str, Any]) -> Any:
    """Render pinned bottom composer with Search pill, live parameter status, and st.chat_input."""
    _sync_widget_keys_from_settings()
    model = get_model_by_id(settings["model"])
    has_vision = "Vision" in model["capabilities"]

    with st.container(key="pg_composer_box"):
        s_col, status_col = st.columns([1.3, 2.7], vertical_alignment="center")
        with s_col:
            st.toggle(
                ":material/public: Search",
                key="pg_search_toggle",
                on_change=_on_search_toggle,
                help="Include web search instructions/options when supported",
            )
        with status_col:
            vision_tag = " · vision on" if has_vision else " · text only"
            route_tag = "auto routing · " if settings.get("auto_routing", True) else "manual model · "
            st.markdown(
                f'<div class="pg-status-mono">'
                f"{route_tag}temp {float(settings['temperature']):.1f} · max {int(settings['max_tokens'])} tokens{vision_tag}"
                f"</div>",
                unsafe_allow_html=True,
            )

        submission = st.chat_input(
            "Message the model… (Shift + Enter for a new line)",
            key="pg_chat_input",
            accept_file="multiple" if has_vision else False,
            file_type=["png", "jpg", "jpeg", "webp"] if has_vision else None,
            submit_mode="stop",
        )
    return submission


def render_settings_panel(settings: dict[str, Any], *, in_container: bool = True) -> None:
    """Render right-hand model card and parameter controls."""
    _sync_widget_keys_from_settings()
    model = get_model_by_id(settings["model"])

    wrapper = (
        st.container(height=620, border=True, key="pg_settings_panel")
        if in_container
        else st.container(border=False)
    )

    with wrapper:
        st.markdown('<div class="pg-section-label">MODEL</div>', unsafe_allow_html=True)
        if settings.get("auto_routing", True):
            st.caption("Auto Routing ON — Complexity Classifier selects the optimal model per prompt.")
        else:
            st.caption("Manual mode — prompts execute on the model selected below.")
        caps_html = _capability_pills_html(model["capabilities"])
        st.markdown(
            f'<div class="pg-model-card">'
            f'<div class="pg-model-card-head">'
            f'{_logo_tile_html(model)}'
            f'<div><div class="pg-model-name">{html.escape(model["name"])}</div>'
            f'<div class="pg-model-id">{html.escape(model["id"])}</div></div>'
            f"</div>"
            f'<div class="pg-model-desc">{html.escape(model["description"])}</div>'
            f'<div class="pg-cap-row">{caps_html}</div>'
            f'<div class="pg-context-row">'
            f'<span class="pg-context-label">Context</span>'
            f'<span class="pg-context-val">{html.escape(model["context_label"])}</span>'
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if st.button(
            "Change model",
            key="pg_change_model_btn",
            width="stretch",
        ):
            show_change_model_dialog(model["id"])

        st.divider()

        st.markdown(
            f'<div class="pg-param-head">'
            f'<span class="pg-param-label">Temperature</span>'
            f'<span class="pg-param-value">{float(settings["temperature"]):.1f}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            step=0.1,
            key="pg_set_temp",
            on_change=_on_param_change,
            label_visibility="collapsed",
        )

        st.divider()

        max_out = int(model["max_output"])
        st.markdown(
            f'<div class="pg-param-head">'
            f'<span class="pg-param-label">Max output tokens</span>'
            f'<span class="pg-param-value">{int(settings["max_tokens"])}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.slider(
            "Max output tokens",
            min_value=256,
            max_value=max_out,
            step=256,
            key="pg_set_max_tokens",
            on_change=_on_param_change,
            label_visibility="collapsed",
        )

        st.divider()

        st.markdown(
            f'<div class="pg-param-head">'
            f'<span class="pg-param-label">Top P</span>'
            f'<span class="pg-param-value">{float(settings["top_p"]):.2f}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.slider(
            "Top P",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="pg_set_top_p",
            on_change=_on_param_change,
            label_visibility="collapsed",
        )

        st.divider()

        st.text_area(
            "System prompt",
            placeholder="e.g. You are a concise senior engineer. Answer with code first.",
            height=110,
            key="pg_set_sys_prompt",
            on_change=_on_param_change,
        )

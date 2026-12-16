"""Main orchestration and layout for the dark-themed LLM Playground page."""

from __future__ import annotations

import html
import time
from typing import Any

import streamlit as st

from classifier.prompt_complexity_classifier import (
    EmptyPromptError,
    PromptClassificationOutput,
    PromptComplexityClassifierEngine,
)
from dashboard.playground.analyzer import (
    COMPLEXITY_VISUALS,
    render_prompt_complexity_analyzer,
)
from dashboard.playground.components import (
    _logo_tile_html,
    load_styles,
    render_composer,
    render_message_list,
    render_settings_panel,
    render_top_bar,
)
from dashboard.playground.llm import stream_completion
from dashboard.playground.models import MODELS, get_model_by_id
from dashboard.playground.state import (
    create_message,
    format_timestamp,
    init_playground_state,
    sync_and_save,
)
from dashboard.state import get_active_api_client
from router.intelligent_model_router import (
    IntelligentModelRouter,
    ModelSelectionResult,
    NoEligiblePlaygroundModelError,
)
from router.pricing import ModelPricingPer1M, compute_token_cost_usd


@st.cache_resource
def _get_local_classifier_and_router() -> tuple[PromptComplexityClassifierEngine, IntelligentModelRouter]:
    """Cache local 4-tier classifier and intelligent router across Streamlit reruns."""
    return PromptComplexityClassifierEngine(), IntelligentModelRouter()


def _estimate_tokens(text: str) -> int:
    clean = (text or "").strip()
    return max(1, len(clean) // 4) if clean else 0


def _request_stop() -> None:
    st.session_state.pg_stop_requested = True


def _handle_regenerate(assistant_msg_id: str) -> None:
    msgs = st.session_state.messages
    target_idx = next((i for i, m in enumerate(msgs) if m.get("id") == assistant_msg_id), None)
    if target_idx is not None:
        st.session_state.messages = msgs[:target_idx]
        sync_and_save()
    st.session_state.pg_regenerate_trigger = True


def _trigger_retry_last() -> None:
    st.session_state.pg_pending_retry = True


def _record_session_run(analysis: dict[str, Any]) -> None:
    runs = st.session_state.setdefault("pg_session_analytics", [])
    runs.append(dict(analysis))
    if len(runs) > 200:
        del runs[:-200]


def _classify_and_route_locally(
    *,
    prompt: str,
    prior_history: list[dict[str, Any]],
    settings: dict[str, Any],
    require_vision: bool,
) -> tuple[dict[str, Any], ModelSelectionResult, bool]:
    """Run local Prompt Complexity Classifier and IntelligentModelRouter before generation."""
    clf, router = _get_local_classifier_and_router()
    classification: PromptClassificationOutput | None = None
    classification_failed = False
    classification_err: str | None = None

    try:
        classification = clf.classify(
            prompt,
            messages=prior_history,
            system_prompt=str(settings.get("system_prompt") or "") or None,
        )
    except EmptyPromptError:
        raise
    except Exception as exc:
        classification_failed = True
        classification_err = str(exc)

    est_in = _estimate_tokens(prompt) + sum(
        _estimate_tokens(str(m.get("content", ""))) for m in prior_history
    )
    sys_txt = str(settings.get("system_prompt") or "")
    if sys_txt:
        est_in += _estimate_tokens(sys_txt)

    selection = router.select_model(
        classification=classification,
        estimated_input_tokens=est_in,
        max_tokens=int(settings.get("max_tokens", 2048)),
        auto_routing=bool(settings.get("auto_routing", True)),
        manual_model=str(settings.get("model") or ""),
        require_vision=require_vision,
        classification_failed=classification_failed,
    )

    if classification is not None:
        cls_dict = classification.to_dict()
    else:
        cls_dict = {
            "complexity": selection.complexity,
            "confidence": 0.0,
            "reason": (
                f"Classification failed ({classification_err}); fell back to safe default "
                f"'{selection.selected_model}'."
            ),
            "factors": {},
            "probabilities": {},
            "method": "classification_error_safe_default",
            "latency_ms": 0.0,
            "fallback_used": True,
            "model_used": None,
            "description": "Classification fallback",
        }
    return cls_dict, selection, classification_failed


def _model_exists_in_ui(model_name: str) -> bool:
    return any(m["id"] == model_name for m in MODELS)


def render_playground_page() -> None:
    """Render the three-zone LLM Playground (top bar, chat area + composer, right settings panel)."""
    init_playground_state()
    is_light = st.session_state.get("pg_theme_mode", "dark") == "light"
    load_styles(light_mode=is_light)

    settings = st.session_state.settings
    messages = st.session_state.messages
    show_panel = bool(st.session_state.get("show_settings_panel", True))

    if show_panel:
        left_col, right_col = st.columns([3, 1], gap="medium")
    else:
        left_col = st.container()
        right_col = None

    with left_col:
        render_top_bar(settings, messages)

        chat_box = st.container(height=500, border=False, key="pg_chat_scroll")

        # Draw composer below chat area
        submission = render_composer(settings)

        prompt_text = ""
        uploaded_files: list[Any] = []
        if isinstance(submission, str):
            prompt_text = submission.strip()
        elif submission is not None:
            prompt_text = str(getattr(submission, "text", "") or "").strip()
            uploaded_files = list(getattr(submission, "files", None) or [])

        if submission is not None and not prompt_text and not uploaded_files:
            st.warning("Please enter a non-empty prompt.", icon=":material/warning:")

        retrying = bool(st.session_state.pop("pg_pending_retry", False))
        regenerating = bool(st.session_state.pop("pg_regenerate_trigger", False))
        should_stream = bool(prompt_text) or retrying or regenerating

        if prompt_text:
            attachment_names = [getattr(f, "name", "attachment") for f in uploaded_files]
            user_msg = create_message(
                role="user",
                content=prompt_text,
                model=settings["model"],
                attachments=attachment_names,
            )
            st.session_state.messages.append(user_msg)
            sync_and_save()

        with chat_box:
            render_message_list(
                st.session_state.messages,
                on_regenerate=_handle_regenerate,
            )

            history = st.session_state.messages
            interrupted = (
                not should_stream
                and bool(history)
                and history[-1]["role"] == "user"
            )
            if interrupted:
                with st.chat_message("assistant", avatar=":material/smart_toy:"):
                    st.caption("This response was interrupted before completion.")
                    st.button(
                        "Try again",
                        icon=":material/refresh:",
                        type="tertiary",
                        key="pg_retry_interrupted_btn",
                        on_click=_trigger_retry_last,
                    )

            if should_stream and st.session_state.messages:
                active_prompt = str(st.session_state.messages[-1].get("content") or "").strip()
                prior_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ]
                if not active_prompt:
                    st.warning("Cannot execute an empty prompt.", icon=":material/warning:")
                    return

                demo_enabled = bool(st.session_state.get("demo_enabled", True))
                client = get_active_api_client()
                use_backend_api = (
                    (not demo_enabled)
                    and (not uploaded_files)
                    and callable(getattr(client, "playground_chat", None))
                )

                handled_via_backend = False
                if use_backend_api:
                    with st.status(
                        "Analyzing prompt complexity & routing request...",
                        state="running",
                        type="compact",
                        expanded=True,
                    ) as status_box:
                        api_payload = {
                            "prompt": active_prompt,
                            "messages": prior_history,
                            "system_prompt": str(settings.get("system_prompt") or ""),
                            "auto_routing": bool(settings.get("auto_routing", True)),
                            "selected_model": None
                            if settings.get("auto_routing", True)
                            else str(settings.get("model")),
                            "temperature": float(settings.get("temperature", 0.7)),
                            "max_tokens": int(settings.get("max_tokens", 2048)),
                            "top_p": float(settings.get("top_p", 0.25)),
                            "search_enabled": bool(settings.get("search_enabled", False)),
                            "require_vision": bool(uploaded_files),
                            "conversation_id": st.session_state.get("pg_conversation_id"),
                        }
                        chat_res = client.playground_chat(api_payload)
                        if isinstance(chat_res, tuple) and len(chat_res) == 2:
                            resp, err = chat_res
                        else:
                            resp, err = None, "Unable to reach API"
                        is_conn_err = bool(
                            err
                            and (
                                "Unable to reach API" in err
                                or "Timed out connecting to API" in err
                            )
                        )
                        if isinstance(resp, dict) and "classification" in resp and not is_conn_err:
                            handled_via_backend = True
                            if err is None and resp.get("execution_status") != "failed":
                                status_box.update(
                                    label=(
                                        f"{resp.get('complexity_level', 'MEDIUM')} · "
                                        f"{resp.get('selected_model')} · "
                                        f"{float(resp.get('execution_time_ms', 0.0)):.0f} ms"
                                    ),
                                    state="complete",
                                    expanded=False,
                                )
                                active_model_name = str(resp.get("model_name") or settings["model"])
                                if settings.get("auto_routing", True) and _model_exists_in_ui(active_model_name):
                                    settings["model"] = active_model_name
                                assistant_msg = create_message(
                                    role="assistant",
                                    content=str(resp.get("response") or ""),
                                    model=active_model_name,
                                    status="ok",
                                    analysis=resp,
                                )
                            else:
                                status_box.update(
                                    label=f"Execution failed ({resp.get('selected_model', 'unknown')})",
                                    state="error",
                                    expanded=True,
                                )
                                detail_txt = str(resp.get("detail") or err or "Execution failed.")
                                fail_analysis = {
                                    **resp,
                                    "complexity_level": (resp.get("classification") or {}).get(
                                        "complexity", "MEDIUM"
                                    ),
                                    "classification_confidence": (resp.get("classification") or {}).get(
                                        "confidence", 0.0
                                    ),
                                    "execution_status": "failed",
                                    "actual_cost": 0.0,
                                }
                                assistant_msg = create_message(
                                    role="assistant",
                                    content=detail_txt,
                                    model=str(settings["model"]),
                                    status="error",
                                    analysis=fail_analysis,
                                )
                                resp = fail_analysis

                            _record_session_run(assistant_msg["analysis"] or resp)
                            st.session_state.messages.append(assistant_msg)
                            sync_and_save()
                            st.rerun()

                if not handled_via_backend:
                    st.session_state.pg_stop_requested = False
                    st.session_state.pg_is_streaming = True
                    started = time.perf_counter()

                    with st.status(
                        "Prompt Complexity Analyzer running...",
                        state="running",
                        type="compact",
                        expanded=True,
                    ) as status_box:
                        try:
                            cls_dict, selection, cls_failed = _classify_and_route_locally(
                                prompt=active_prompt,
                                prior_history=prior_history,
                                settings=settings,
                                require_vision=bool(uploaded_files),
                            )
                        except NoEligiblePlaygroundModelError as exc:
                            status_box.update(
                                label="Routing failed: no eligible model",
                                state="error",
                                expanded=True,
                            )
                            st.error(str(exc), icon=":material/error:")
                            st.session_state.pg_is_streaming = False
                            return

                        vis = COMPLEXITY_VISUALS.get(selection.complexity, COMPLEXITY_VISUALS["MEDIUM"])
                        conf_pct = float(cls_dict.get("confidence", 0.0)) * 100.0
                        status_box.update(
                            label=(
                                f"{vis['icon']} {selection.complexity} ({conf_pct:.0f}%) "
                                f"→ {selection.selected_model}"
                            ),
                            state="running",
                            expanded=False,
                        )

                    # Execute on the ACTUALLY SELECTED model (+ fallbacks on error when Auto Routing is ON)
                    candidates = [selection.selected_entry]
                    if settings.get("auto_routing", True):
                        candidates.extend(selection.fallback_chain)

                    actual_entry = selection.selected_entry
                    final_text = ""
                    final_status = "ok"
                    attempt_errors: list[str] = []

                    with st.chat_message("assistant", avatar=":material/smart_toy:"):
                        model_info = get_model_by_id(actual_entry.model_name)
                        st.markdown(
                            f'<div class="pg-assistant-head">'
                            f'<div class="pg-assistant-meta">'
                            f'{_logo_tile_html(model_info, small=True)}'
                            f'<span class="pg-assistant-name">{html.escape(model_info["name"])}</span>'
                            f"</div>"
                            f'<span class="pg-timestamp">{html.escape(format_timestamp())}</span>'
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        pre_analysis = {
                            "classification": cls_dict,
                            "complexity_level": selection.complexity,
                            "classification_confidence": float(cls_dict.get("confidence", 0.0)),
                            "classification_failed": cls_failed,
                            "selected_model": selection.selected_model,
                            "model_name": selection.model_name,
                            "provider": selection.provider,
                            "auto_routed": selection.auto_routed,
                            "estimated_cost": selection.estimated_cost_usd,
                            "routing_reason": selection.routing_reason,
                            "fallback_used": selection.fallback_used,
                            "fallback_reason": selection.fallback_reason,
                            "execution_status": "running",
                        }
                        render_prompt_complexity_analyzer(pre_analysis)
                        st.button(
                            "Stop",
                            icon=":material/stop_circle:",
                            key="pg_stop_streaming_btn",
                            on_click=_request_stop,
                        )

                        for idx, cand in enumerate(candidates):
                            turn_settings = {
                                **settings,
                                "model": cand.model_name,
                            }
                            result_meta: dict[str, Any] = {}
                            try:
                                if idx == 0:
                                    streamed = st.write_stream(
                                        stream_completion(
                                            settings=turn_settings,
                                            history=st.session_state.messages,
                                            uploaded_files=uploaded_files,
                                            should_stop=lambda: bool(
                                                st.session_state.get("pg_stop_requested", False)
                                            ),
                                            result_meta=result_meta,
                                        ),
                                        cursor=":primary[▍]",
                                    )
                                else:
                                    chunks = list(
                                        stream_completion(
                                            settings=turn_settings,
                                            history=st.session_state.messages,
                                            uploaded_files=uploaded_files,
                                            should_stop=lambda: bool(
                                                st.session_state.get("pg_stop_requested", False)
                                            ),
                                            result_meta=result_meta,
                                        )
                                    )
                                    streamed = "".join(str(x) for x in chunks)
                                cand_text = (
                                    streamed
                                    if isinstance(streamed, str)
                                    else "".join(str(x) for x in streamed)
                                )
                                cand_status = str(result_meta.get("status", "ok"))
                            except Exception as exc:
                                cand_text = f"Provider error on {cand.full_id}: {exc}"
                                cand_status = "error"

                            actual_entry = cand
                            final_text = cand_text
                            final_status = cand_status

                            if cand_status != "error" or st.session_state.get("pg_stop_requested", False):
                                break
                            attempt_errors.append(f"{cand.full_id}: {cand_text[:120]}")

                    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    in_toks = _estimate_tokens(active_prompt) + sum(
                        _estimate_tokens(str(m.get("content", ""))) for m in prior_history
                    )
                    out_toks = 0 if final_status == "error" else _estimate_tokens(final_text)
                    pricing = ModelPricingPer1M(
                        model=actual_entry.litellm_model,
                        input_cost_per_1m_usd=round(actual_entry.input_cost_per_1k * 1000.0, 6),
                        output_cost_per_1m_usd=round(actual_entry.output_cost_per_1k * 1000.0, 6),
                        source="local_registry",
                    )
                    actual_cost_usd = (
                        0.0
                        if final_status == "error"
                        else compute_token_cost_usd(
                            prompt_tokens=in_toks,
                            completion_tokens=out_toks,
                            pricing=pricing,
                        )
                    )
                    runtime_fb = actual_entry.full_id != selection.selected_model
                    fallback_used = bool(selection.fallback_used or runtime_fb)
                    fb_reason_parts = []
                    if selection.fallback_reason:
                        fb_reason_parts.append(selection.fallback_reason)
                    if runtime_fb and attempt_errors:
                        fb_reason_parts.append("; ".join(attempt_errors))

                    routing_reason = selection.routing_reason
                    if runtime_fb:
                        routing_reason = (
                            f"{routing_reason} Runtime fallback switched to '{actual_entry.full_id}'."
                        )

                    final_analysis = {
                        "classification": cls_dict,
                        "complexity_level": selection.complexity,
                        "classification_confidence": float(cls_dict.get("confidence", 0.0)),
                        "classification_failed": cls_failed,
                        "selected_model": actual_entry.full_id,
                        "model_name": actual_entry.model_name,
                        "provider": actual_entry.provider,
                        "auto_routed": selection.auto_routed,
                        "input_tokens": in_toks,
                        "output_tokens": out_toks,
                        "estimated_cost": selection.estimated_cost_usd,
                        "actual_cost": actual_cost_usd,
                        "execution_time_ms": elapsed_ms,
                        "routing_reason": routing_reason,
                        "fallback_used": fallback_used,
                        "fallback_reason": " | ".join(fb_reason_parts) if fb_reason_parts else None,
                        "execution_status": (
                            "failed"
                            if final_status == "error"
                            else ("fallback_completed" if fallback_used else "completed")
                        ),
                    }

                    if settings.get("auto_routing", True) and _model_exists_in_ui(actual_entry.model_name):
                        settings["model"] = actual_entry.model_name

                    assistant_msg = create_message(
                        role="assistant",
                        content=final_text,
                        model=actual_entry.model_name,
                        status=final_status,
                        analysis=final_analysis,
                    )
                    _record_session_run(final_analysis)
                    st.session_state.messages.append(assistant_msg)
                    st.session_state.pg_is_streaming = False
                    st.session_state.pg_stop_requested = False
                    sync_and_save()
                    st.rerun()

    if right_col is not None:
        with right_col:
            render_settings_panel(settings, in_container=True)

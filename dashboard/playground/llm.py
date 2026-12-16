"""Streaming LLM client wrapping OpenAI, Anthropic, and Ollama with error handling."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Callable, Iterator, Optional

import anthropic
from dotenv import load_dotenv
import httpx
import openai
import streamlit as st

from dashboard.playground.models import get_model_by_id


def _read_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a credential from environment variables or st.secrets without hardcoding."""
    load_dotenv(override=False)
    env_val = os.getenv(name)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(name)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass
    return default


def _is_valid_api_key(key: Optional[str]) -> bool:
    return bool(key and not key.startswith("your-") and key != "change-me")


def _encode_uploaded_images(uploaded_files: list[Any]) -> list[dict[str, str]]:
    encoded: list[dict[str, str]] = []
    for f in uploaded_files:
        mime = getattr(f, "type", None) or "image/png"
        if not str(mime).startswith("image/"):
            continue
        raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
        encoded.append(
            {
                "name": getattr(f, "name", "image"),
                "mime": str(mime),
                "b64": base64.b64encode(raw).decode("ascii"),
            }
        )
    return encoded


def format_provider_error(provider: str, model_id: str, exc: Exception) -> str:
    """Convert provider SDK or HTTP exceptions into readable markdown with clickable links."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None and isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code

    billing_urls = {
        "openai": "https://platform.openai.com/account/billing",
        "anthropic": "https://console.anthropic.com/settings/billing",
        "ollama": "https://ollama.com/download",
    }
    docs_url = billing_urls.get(provider, "https://platform.openai.com/docs")

    if status_code in (402, 403):
        return (
            f"**HTTP {status_code} ({provider} / `{model_id}`):** Access denied or billing/quota required for this paid model.\n\n"
            f"Details: `{exc}`\n\n"
            f"Check your plan or billing settings at {docs_url}"
        )
    if status_code == 401:
        return (
            f"**HTTP 401 ({provider} / `{model_id}`):** Authentication failed. Verify your API key in `.env` or `.streamlit/secrets.toml`.\n\n"
            f"Manage API keys at {docs_url}"
        )
    if status_code == 429:
        return f"**HTTP 429 ({provider} / `{model_id}`):** Rate limit exceeded. Wait briefly or switch models. (`{exc}`)"
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return f"**Request timed out ({provider} / `{model_id}`):** `{exc}`"
    if isinstance(exc, (httpx.ConnectError, ConnectionError)):
        hint = (
            f"Ensure Ollama is running locally or check `{docs_url}`."
            if provider == "ollama"
            else f"Verify network access and `{provider.upper()}_BASE_URL`."
        )
        return f"**Connection error ({provider} / `{model_id}`):** `{exc}`. {hint}"
    return f"**Provider error ({provider} / `{model_id}`):** `{exc}`"


def _build_chat_messages(
    history: list[dict[str, Any]],
    *,
    system_prompt: str,
    search_enabled: bool,
    image_attachments: list[dict[str, str]],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    sys_parts: list[str] = []
    if system_prompt.strip():
        sys_parts.append(system_prompt.strip())
    if search_enabled:
        sys_parts.append(
            "Web search context mode is enabled; clearly cite sources or state when live search results are unavailable."
        )
    if sys_parts:
        messages.append({"role": "system", "content": "\n\n".join(sys_parts)})

    valid_turns = [m for m in history if m.get("status") != "error" and m.get("content")]
    for idx, msg in enumerate(valid_turns):
        is_last_user = idx == len(valid_turns) - 1 and msg["role"] == "user"
        if is_last_user and image_attachments:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": msg["content"]}]
            for img in image_attachments:
                content_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{img['mime']};base64,{img['b64']}"},
                    }
                )
            messages.append({"role": "user", "content": content_parts})
        else:
            messages.append({"role": msg["role"], "content": msg["content"]})

    return messages


def stream_completion(
    *,
    settings: dict[str, Any],
    history: list[dict[str, Any]],
    uploaded_files: list[Any] | None = None,
    should_stop: Optional[Callable[[], bool]] = None,
    result_meta: Optional[dict[str, Any]] = None,
) -> Iterator[str]:
    """Yield streamed text chunks using OpenAI, Anthropic, or Ollama clients."""
    meta = result_meta if result_meta is not None else {}
    meta["status"] = "ok"

    model_info = get_model_by_id(settings["model"])
    provider = model_info["provider"]
    model_id = model_info["id"]
    temperature = float(settings["temperature"])
    max_tokens = int(settings["max_tokens"])
    top_p = float(settings["top_p"])
    system_prompt = str(settings.get("system_prompt") or "")
    search_enabled = bool(settings.get("search_enabled", False))

    images = _encode_uploaded_images(uploaded_files or [])
    messages = _build_chat_messages(
        history,
        system_prompt=system_prompt,
        search_enabled=search_enabled,
        image_attachments=images,
    )

    def _stopped() -> bool:
        return bool(should_stop and should_stop())

    try:
        if provider == "openai":
            api_key = _read_secret("OPENAI_API_KEY")
            base_url = _read_secret("OPENAI_BASE_URL", "https://api.openai.com/v1")
            if not _is_valid_api_key(api_key):
                meta["status"] = "error"
                yield (
                    f"**Missing credentials (`OPENAI_API_KEY`):** Configure `OPENAI_API_KEY` in `.env` or "
                    f"`.streamlit/secrets.toml` to call `{model_id}`.\n\n"
                    f"Get an API key at https://platform.openai.com/api-keys"
                )
                return

            client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "stream": True,
            }
            if search_enabled:
                kwargs["extra_body"] = {"web_search_options": {}} if "search" in model_id else None
                if kwargs["extra_body"] is None:
                    kwargs.pop("extra_body")

            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                if _stopped():
                    meta["status"] = "stopped"
                    break
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    text = getattr(delta, "content", None)
                    if text:
                        yield text
            return

        if provider == "anthropic":
            api_key = _read_secret("ANTHROPIC_API_KEY")
            base_url = _read_secret("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
            if not _is_valid_api_key(api_key):
                meta["status"] = "error"
                yield (
                    f"**Missing credentials (`ANTHROPIC_API_KEY`):** Configure `ANTHROPIC_API_KEY` in `.env` or "
                    f"`.streamlit/secrets.toml` to call `{model_id}`.\n\n"
                    f"Manage API keys at https://console.anthropic.com/settings/keys"
                )
                return

            anth_messages: list[dict[str, Any]] = []
            sys_blocks: list[str] = []
            for m in messages:
                if m["role"] == "system":
                    sys_blocks.append(str(m["content"]))
                elif isinstance(m["content"], list):
                    blocks: list[dict[str, Any]] = []
                    for part in m["content"]:
                        if part.get("type") == "text":
                            blocks.append({"type": "text", "text": part["text"]})
                        elif part.get("type") == "image_url":
                            url = part["image_url"]["url"]
                            header, b64 = url.split(",", 1)
                            mime = header.split(";")[0].replace("data:", "")
                            blocks.append(
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": mime, "data": b64},
                                }
                            )
                    anth_messages.append({"role": m["role"], "content": blocks})
                else:
                    anth_messages.append({"role": m["role"], "content": str(m["content"])})

            client = anthropic.Anthropic(api_key=api_key, base_url=base_url, timeout=60.0)
            req_kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": anth_messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            }
            if sys_blocks:
                req_kwargs["system"] = "\n\n".join(sys_blocks)

            with client.messages.stream(**req_kwargs) as stream:
                for text in stream.text_stream:
                    if _stopped():
                        meta["status"] = "stopped"
                        break
                    if text:
                        yield text
            return

        # Local Ollama streaming over HTTP NDJSON
        ollama_url = (_read_secret("OLLAMA_BASE_URL", "http://localhost:11434") or "http://localhost:11434").rstrip("/")
        ollama_messages: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m["content"], list):
                text_parts = [p["text"] for p in m["content"] if p.get("type") == "text"]
                img_b64s = [
                    p["image_url"]["url"].split(",", 1)[1]
                    for p in m["content"]
                    if p.get("type") == "image_url"
                ]
                msg_obj: dict[str, Any] = {"role": m["role"], "content": "\n".join(text_parts)}
                if img_b64s:
                    msg_obj["images"] = img_b64s
                ollama_messages.append(msg_obj)
            else:
                ollama_messages.append({"role": m["role"], "content": str(m["content"])})

        payload = {
            "model": model_id,
            "messages": ollama_messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": top_p,
            },
        }
        with httpx.Client(timeout=60.0) as http_client:
            with http_client.stream("POST", f"{ollama_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if _stopped():
                        meta["status"] = "stopped"
                        break
                    if not line:
                        continue
                    data = json.loads(line)
                    msg = data.get("message") or {}
                    chunk = msg.get("content") or ""
                    if chunk:
                        yield chunk
                    if data.get("done"):
                        break

    except Exception as exc:
        meta["status"] = "error"
        yield format_provider_error(provider, model_id, exc)

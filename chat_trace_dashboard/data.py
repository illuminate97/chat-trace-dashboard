from __future__ import annotations

import os
from typing import Any, Callable, TypeVar
from urllib.parse import quote

import streamlit as st
from langfuse import get_client
from langfuse.api.core.api_error import ApiError
from langfuse.api.prompts.types.chat_message import ChatMessage
from langfuse.api.prompts.types.create_chat_prompt_request import CreateChatPromptRequest

from .transforms import normalize_observation, normalize_session, normalize_trace

PAGE_SIZE = 50
MAX_SESSIONS = 500
EMPTY_PAYLOAD: dict[str, list[dict[str, Any]]] = {
    "sessions": [],
    "traces": [],
    "observations": [],
}
T = TypeVar("T")


class LangfuseApiError(RuntimeError):
    pass


def _client() -> Any:
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret_key = os.getenv("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        raise LangfuseApiError(
            "Langfuse is not configured. Set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."
        )
    try:
        return get_client()
    except (ApiError, AttributeError, RuntimeError) as exc:
        raise _friendly_error(exc) from exc


def _sdk_call(operation: Callable[[], T]) -> T:
    try:
        return operation()
    except (ApiError, AttributeError, RuntimeError) as exc:
        raise _friendly_error(exc) from exc


def _friendly_error(exc: Exception) -> LangfuseApiError:
    message = str(exc).strip()
    lowered = message.lower()
    if "401" in lowered or "403" in lowered or "unauthorized" in lowered:
        return LangfuseApiError("Langfuse rejected the configured API keys.")
    if message:
        return LangfuseApiError(f"Could not load data from Langfuse: {message}")
    return LangfuseApiError("Could not load data from Langfuse.")


def _model_dump(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="python", by_alias=True)
    if isinstance(value, dict):
        return dict(value)
    raise LangfuseApiError("Langfuse returned an unexpected response shape.")


@st.cache_data(ttl=60, show_spinner=False)
def list_sessions() -> list[dict[str, Any]]:
    client = _client()
    sessions: list[dict[str, Any]] = []
    page = 1
    while len(sessions) < MAX_SESSIONS:
        response = _sdk_call(
            lambda page=page: client.api.sessions.list(page=page, limit=PAGE_SIZE)
        )
        page_items = [_model_dump(item) for item in response.data]
        sessions.extend(normalize_session(item) for item in page_items)
        total_pages = int(response.meta.total_pages or page)
        if not page_items or page >= total_pages:
            break
        page += 1
    return sessions[:MAX_SESSIONS]


@st.cache_data(ttl=60, show_spinner=False)
def get_session(session_id: str) -> dict[str, Any]:
    client = _client()
    response = _sdk_call(lambda: client.api.sessions.get(session_id))
    raw = _model_dump(response)
    session = normalize_session(raw)
    session["traces"] = [normalize_trace(item) for item in raw.get("traces", [])]
    session["raw"] = raw
    return session


@st.cache_data(ttl=60, show_spinner=False)
def get_trace(trace_id: str) -> dict[str, Any]:
    client = _client()
    response = _sdk_call(lambda: client.api.trace.get(trace_id))
    raw = _model_dump(response)
    trace = normalize_trace(raw)
    trace["html_path"] = raw.get("htmlPath") or raw.get("html_path") or ""
    trace["scores"] = list(raw.get("scores") or [])
    trace["observations"] = [
        normalize_observation(item) for item in raw.get("observations", [])
    ]
    trace["raw"] = raw
    return trace


@st.cache_data(ttl=60, show_spinner=False)
def fetch_langfuse_data() -> dict[str, list[dict[str, Any]]]:
    sessions = list_sessions()
    traces: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for session_summary in sessions:
        session = get_session(session_summary["id"])
        for trace in session["traces"]:
            traces.append(trace)
            detail = get_trace(trace["id"])
            observations.extend(detail["observations"])
    return {"sessions": sessions, "traces": traces, "observations": observations}


def list_starter_prompts() -> list[dict[str, Any]]:
    client = _client()
    items: list[dict[str, Any]] = []
    page = 1
    while True:
        response = _sdk_call(
            lambda page=page: client.api.prompts.list(page=page, limit=PAGE_SIZE)
        )
        items.extend(_model_dump(item) for item in response.data)
        total_pages = int(response.meta.total_pages or page)
        if page >= total_pages:
            break
        page += 1
    return [normalize_prompt(item) for item in items]


def get_starter_prompt(name: str) -> dict[str, Any]:
    client = _client()
    encoded_name = quote(name, safe="")
    response = _sdk_call(lambda: client.api.prompts.get(encoded_name, label="latest"))
    return normalize_prompt(_model_dump(response))


def create_chat_prompt(
    name: str,
    content: str,
    config: Any | None = None,
) -> dict[str, Any]:
    client = _client()
    request_args: dict[str, Any] = {
        "name": name,
        "type": "chat",
        "prompt": [ChatMessage(role="user", content=content)],
    }
    if config is not None:
        request_args["config"] = config
    request = CreateChatPromptRequest(**request_args)
    response = _sdk_call(lambda: client.api.prompts.create(request=request))
    return normalize_prompt(_model_dump(response))


def normalize_prompt(item: dict[str, Any]) -> dict[str, Any]:
    name = str(item.get("name") or "")
    folder, _, prompt_name = name.rpartition("/")
    prompt = item.get("prompt", [])
    content = ""
    if isinstance(prompt, list) and prompt:
        first = prompt[0]
        if isinstance(first, dict):
            content = str(first.get("content") or "")
    return {
        "name": name,
        "folder": folder,
        "label": prompt_name or name,
        "version": item.get("version"),
        "prompt": content,
        "config": item.get("config"),
        "created_at": item.get("createdAt") or item.get("created_at"),
        "updated_at": item.get("updatedAt") or item.get("updated_at"),
        "raw": item,
    }


def clear_data_cache() -> None:
    list_sessions.clear()
    get_session.clear()
    get_trace.clear()
    fetch_langfuse_data.clear()

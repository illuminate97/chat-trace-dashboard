from __future__ import annotations

import os
import re
from typing import Any, Callable, TypeVar
from urllib.parse import urljoin

import streamlit as st
from langfuse import get_client
from langfuse.api.core.api_error import ApiError
from langfuse.api.prompts.types.chat_message import ChatMessage
from langfuse.api.prompts.types.create_chat_prompt_request import CreateChatPromptRequest
from langfuse.api.prompts.types.create_chat_prompt_type import CreateChatPromptType

from .transforms import normalize_observation, normalize_session, normalize_trace

PAGE_SIZE = 50
MAX_SESSIONS = 500
STARTER_PROMPT_PREFIX = "starter/"
STARTER_PROMPT_PREFIX_ENV = "STARTER_PROMPT_PREFIX"
STARTER_PROMPT_PREFIXES_ENV = "STARTER_PROMPT_PREFIXES"
DEFAULT_STARTER_PROMPT_PREFIXES = (
    STARTER_PROMPT_PREFIX,
    "mubof-welcome-starters-",
)
DEFAULT_LANGFUSE_HOST = "https://cloud.langfuse.com"
STARTER_LABEL_PATTERN = re.compile(r"[^a-z0-9._-]+")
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
    status_code = getattr(exc, "status_code", None)
    if status_code == 401 or "unauthorized" in lowered:
        return LangfuseApiError("Langfuse rejected the configured API keys.")
    if status_code == 403 or "forbidden" in lowered:
        return LangfuseApiError(
            "Langfuse denied access to this endpoint. Check the API key permissions for this project."
        )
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


def langfuse_trace_url(trace: dict[str, Any]) -> str:
    html_path = str(trace.get("html_path") or "").strip()
    project_id = str(trace.get("project_id") or "").strip()
    trace_id = str(trace.get("id") or "").strip()
    host = (
        os.getenv("LANGFUSE_HOST")
        or os.getenv("LANGFUSE_BASE_URL")
        or DEFAULT_LANGFUSE_HOST
    ).strip()
    if html_path.startswith(("http://", "https://")):
        return html_path
    if not html_path and project_id and trace_id:
        html_path = f"/project/{project_id}/traces/{trace_id}"
    if not html_path:
        return ""
    return urljoin(host.rstrip("/") + "/", html_path.lstrip("/"))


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


def configured_starter_prompt_prefixes() -> list[str]:
    raw_prefixes = os.getenv(STARTER_PROMPT_PREFIXES_ENV)
    if raw_prefixes:
        prefixes = raw_prefixes.split(",")
    else:
        prefixes = [
            os.getenv(STARTER_PROMPT_PREFIX_ENV, STARTER_PROMPT_PREFIX),
            *DEFAULT_STARTER_PROMPT_PREFIXES[1:],
        ]

    normalized: list[str] = []
    for prefix in prefixes:
        clean_prefix = normalize_starter_prompt_prefix(prefix)
        if clean_prefix and clean_prefix not in normalized:
            normalized.append(clean_prefix)
    return normalized or [STARTER_PROMPT_PREFIX]


def normalize_starter_prompt_prefix(prefix: str) -> str:
    return prefix.strip()


def matching_starter_prompt_prefix(name: str, prefixes: list[str] | None = None) -> str:
    candidates = prefixes or configured_starter_prompt_prefixes()
    for prefix in sorted(candidates, key=len, reverse=True):
        if name.startswith(prefix):
            return prefix
    return STARTER_PROMPT_PREFIX


def list_starter_prompts(prefix: str | None = None) -> list[dict[str, Any]]:
    client = _client()
    items: list[dict[str, Any]] = []
    page = 1
    prefixes = [normalize_starter_prompt_prefix(prefix)] if prefix else configured_starter_prompt_prefixes()
    while True:
        response = _sdk_call(
            lambda page=page: client.api.prompts.list(page=page, limit=PAGE_SIZE)
        )
        items.extend(_model_dump(item) for item in response.data)
        total_pages = int(response.meta.total_pages or page)
        if page >= total_pages:
            break
        page += 1
    return [
        normalize_prompt(item)
        for item in items
        if any(str(item.get("name", "")).startswith(prefix) for prefix in prefixes)
    ]


def get_starter_prompt(name: str) -> dict[str, Any]:
    client = _client()
    response = _sdk_call(lambda: client.api.prompts.get(name, label="latest"))
    return normalize_prompt(_model_dump(response))


def create_chat_prompt(name: str, content: str) -> dict[str, Any]:
    client = _client()
    request = CreateChatPromptRequest(
        name=name,
        type=CreateChatPromptType.CHAT,
        prompt=[ChatMessage(role="user", content=content)],
    )
    response = _sdk_call(lambda: client.api.prompts.create(request=request))
    clear_prompt_cache()
    return normalize_prompt(_model_dump(response))


def starter_prompt_name(label: str, prefix: str | None = None) -> str:
    slug = STARTER_LABEL_PATTERN.sub("-", label.strip().lower()).strip("-._")
    clean_prefix = normalize_starter_prompt_prefix(prefix or STARTER_PROMPT_PREFIX)
    return f"{clean_prefix}{slug}" if slug else clean_prefix


def normalize_prompt(item: dict[str, Any]) -> dict[str, Any]:
    name = str(item.get("name") or "")
    prefix = matching_starter_prompt_prefix(name)
    prompt = item.get("prompt", [])
    content = ""
    if isinstance(prompt, list) and prompt:
        first = prompt[0]
        if isinstance(first, dict):
            content = str(first.get("content") or "")
    return {
        "name": name,
        "label": name.removeprefix(prefix),
        "prefix": prefix,
        "version": item.get("version"),
        "prompt": content,
        "created_at": item.get("createdAt") or item.get("created_at"),
        "updated_at": item.get("updatedAt") or item.get("updated_at"),
        "raw": item,
    }


def clear_data_cache() -> None:
    list_sessions.clear()
    get_session.clear()
    get_trace.clear()
    fetch_langfuse_data.clear()
    clear_prompt_cache()


def clear_prompt_cache() -> None:
    # Prompts are not cached here yet, but create/update flows should have a
    # single invalidation point if Streamlit caching is added later.
    return None

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from .data import (
    LangfuseApiError,
    clear_data_cache,
    fetch_langfuse_data,
    get_session,
    get_trace,
    list_sessions,
)
from .views import (
    inject_css,
    render_header,
    render_overview,
    render_session_turns,
    render_starter_prompts,
    render_trace_detail,
)

load_dotenv()

CHAT_PAGE: Any = None
TRACE_PAGE: Any = None


def run() -> None:
    global CHAT_PAGE, TRACE_PAGE

    st.set_page_config(
        page_title="Chat Trace Dashboard",
        page_icon=":material/chat:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    CHAT_PAGE = st.Page(
        render_chats_page,
        title="Chats",
        icon=":material/chat:",
        default=True,
    )
    overview_page = st.Page(
        render_overview_page,
        title="Overview",
        icon=":material/analytics:",
    )
    prompts_page = st.Page(
        render_prompts_page,
        title="Starter Prompts",
        icon=":material/auto_awesome:",
    )
    TRACE_PAGE = st.Page(
        render_trace_page,
        title="Turn Details",
        icon=":material/search:",
        url_path="trace",
        visibility="hidden",
    )
    navigation = st.navigation(
        [CHAT_PAGE, overview_page, prompts_page, TRACE_PAGE],
        position="sidebar",
    )
    navigation.run()


def render_shell() -> str:
    mode = st.session_state.setdefault("theme_mode", "light")
    inject_css(mode)
    configured = bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )
    host = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "")
    render_header(configured, host)
    st.sidebar.divider()
    st.sidebar.subheader("Appearance")
    st.sidebar.segmented_control(
        "Theme",
        options=["light", "dark"],
        format_func=str.capitalize,
        key="theme_mode",
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.subheader("Data source")
    if configured:
        st.sidebar.success("Langfuse configured")
        if host:
            st.sidebar.caption(host.rstrip("/"))
    else:
        st.sidebar.warning("Langfuse environment variables are missing.")
    if st.sidebar.button("Refresh data", width="stretch"):
        clear_data_cache()
        st.rerun()
    return mode


def render_chats_page() -> None:
    render_shell()
    try:
        sessions = list_sessions()
    except LangfuseApiError as exc:
        st.error(str(exc))
        return
    if not sessions:
        st.info("No conversations were returned.")
        return

    selected_id = render_session_selector(sessions)
    try:
        with st.spinner("Loading conversation..."):
            session = get_session(selected_id)
    except LangfuseApiError as exc:
        st.error(str(exc))
        return
    render_session_turns(session, TRACE_PAGE)


def render_overview_page() -> None:
    mode = render_shell()
    try:
        with st.spinner("Loading workspace activity..."):
            data = fetch_langfuse_data()
    except LangfuseApiError as exc:
        st.error(str(exc))
        return

    sessions_df = pd.DataFrame(data["sessions"])
    traces_df = frame_with_columns(
        data["traces"],
        ["id", "session_id", "name", "timestamp", "latency_s", "cost", "tokens"],
    )
    observations_df = frame_with_columns(
        data["observations"],
        ["trace_id", "type", "model", "cost", "tokens", "timestamp", "raw"],
    )
    if sessions_df.empty:
        st.info("No conversations were returned.")
        return
    selected_id = render_session_selector(data["sessions"])
    selected_traces = traces_df[traces_df["session_id"] == selected_id]
    selected_observations = observations_df[
        observations_df["trace_id"].isin(selected_traces["id"].tolist())
    ]
    render_overview(
        sessions_df,
        traces_df,
        observations_df,
        selected_traces,
        selected_observations,
        mode,
    )


def render_prompts_page() -> None:
    render_shell()
    render_starter_prompts()


def render_trace_page() -> None:
    render_shell()
    trace_id = query_value("trace_id")
    session_id = query_value("session_id")
    if CHAT_PAGE is not None:
        params = {"session_id": session_id} if session_id else None
        st.page_link(CHAT_PAGE, label="<- Back to conversation", query_params=params)
    if not trace_id:
        st.warning("No turn was selected.")
        return
    try:
        with st.spinner("Loading turn details..."):
            trace = get_trace(trace_id)
    except LangfuseApiError as exc:
        st.error(str(exc))
        return
    render_trace_detail(trace)


def render_session_selector(sessions: list[dict[str, Any]]) -> str:
    ordered = sorted(
        sessions,
        key=lambda item: (
            item["created_at"].timestamp() if item.get("created_at") else float("-inf")
        ),
        reverse=True,
    )
    session_map = {item["id"]: item for item in ordered}
    ids = list(session_map)
    requested = query_value("session_id")
    index = ids.index(requested) if requested in session_map else 0
    st.sidebar.divider()
    st.sidebar.subheader("Conversation")
    st.sidebar.caption("Choose a conversation to see its messages and activity.")
    selected_id = st.sidebar.selectbox(
        "Conversation",
        ids,
        index=index,
        format_func=lambda value: session_label(session_map[value]),
        help="A conversation groups every message exchange between the user and the assistant.",
    )
    selected = session_map[str(selected_id)]
    st.sidebar.caption(f"Conversation `{selected['id']}`  \nStarted {session_date_label(selected.get('created_at'))}")
    st.query_params["session_id"] = selected_id
    return str(selected_id)


def session_label(session: dict[str, Any]) -> str:
    created = session.get("created_at")
    date_label = session_date_label(created)
    environment = session.get("environment") or "default"
    return f"{date_label} | {environment} | {session['id'][:8]}"


def session_date_label(created: Any) -> str:
    if not created:
        return "Date unavailable"
    return created.astimezone().strftime("%d %b %Y, %H:%M")


def query_value(name: str) -> str:
    value = st.query_params.get(name, "")
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def frame_with_columns(
    items: list[dict[str, Any]],
    columns: list[str],
) -> pd.DataFrame:
    frame = pd.DataFrame(items)
    for column in columns:
        if column not in frame:
            frame[column] = pd.Series(dtype="object")
    return frame

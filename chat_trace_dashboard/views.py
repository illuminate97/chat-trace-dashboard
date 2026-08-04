from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any, cast

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .data import (
    LangfuseApiError,
    configured_starter_prompt_prefixes,
    create_chat_prompt,
    get_starter_prompt,
    langfuse_trace_url,
    list_starter_prompts,
    starter_prompt_name,
)
from .transforms import (
    extract_messages,
    select_latest_trace,
    stringify_content,
    tool_display_data,
)

COLORS = {
    "model": "#60a5fa",
    "agent": "#f472b6",
    "chain": "#22d3ee",
    "retriever": "#2dd4bf",
    "evaluator": "#fbbf24",
    "embedding": "#818cf8",
    "guardrail": "#fb7185",
    "tool": "#34d399",
    "span": "#a78bfa",
    "event": "#f59e0b",
    "other": "#94a3b8",
}

THEMES: dict[str, dict[str, str]] = {
    "light": {
        "panel": "#ffffff",
        "panel-soft": "#f8fafc",
        "border": "rgba(15, 23, 42, .10)",
        "text": "#0f172a",
        "muted": "#64748b",
        "accent": "#2563eb",
        "bg-base": "#f8fafc",
        "bg-tint": "rgba(37, 99, 235, .07)",
        "sidebar-bg": "#ffffff",
        "sidebar-border": "rgba(15, 23, 42, .08)",
        "user-bubble-bg": "rgba(37, 99, 235, .08)",
        "user-bubble-border": "rgba(37, 99, 235, .28)",
        "system-bubble-bg": "rgba(124, 58, 237, .08)",
        "pill-bg": "rgba(37, 99, 235, .08)",
        "pill-color": "#1d4ed8",
        "trace-number-bg": "rgba(37, 99, 235, .08)",
        "trace-number-border": "rgba(37, 99, 235, .28)",
        "trace-number-color": "#1d4ed8",
    },
    "dark": {
        "panel": "rgba(17, 24, 39, .82)",
        "panel-soft": "rgba(30, 41, 59, .58)",
        "border": "rgba(148, 163, 184, .16)",
        "text": "#e5edf7",
        "muted": "#94a3b8",
        "accent": "#60a5fa",
        "bg-base": "#0b1120",
        "bg-tint": "rgba(59, 130, 246, .13)",
        "sidebar-bg": "rgba(15, 23, 42, .96)",
        "sidebar-border": "transparent",
        "user-bubble-bg": "rgba(59, 130, 246, .16)",
        "user-bubble-border": "rgba(96, 165, 250, .34)",
        "system-bubble-bg": "rgba(167, 139, 250, .12)",
        "pill-bg": "rgba(59, 130, 246, .12)",
        "pill-color": "#bfdbfe",
        "trace-number-bg": "rgba(96, 165, 250, .14)",
        "trace-number-border": "rgba(96, 165, 250, .28)",
        "trace-number-color": "#bfdbfe",
    },
}

PLOT_THEMES: dict[str, dict[str, str]] = {
    "light": {"font": "#334155", "grid": "rgba(15, 23, 42, .08)"},
    "dark": {"font": "#cbd5e1", "grid": "rgba(148, 163, 184, .10)"},
}


def inject_css(mode: str) -> None:
    theme = THEMES.get(mode, THEMES["light"])
    st.markdown(
        f"""
        <style>
        :root {{
          --panel: {theme["panel"]};
          --panel-soft: {theme["panel-soft"]};
          --border: {theme["border"]};
          --text: {theme["text"]};
          --muted: {theme["muted"]};
          --accent: {theme["accent"]};
        }}
        .stApp {{
          background:
            radial-gradient(circle at 15% 0%, {theme["bg-tint"]}, transparent 30rem),
            {theme["bg-base"]};
          color: var(--text);
        }}
        .block-container {{ max-width: 1440px; padding-top: 2rem; padding-bottom: 4rem; }}
        h1, h2, h3 {{ letter-spacing: -.025em; }}
        h1 {{ font-size: 2.15rem !important; margin-bottom: .15rem !important; }}
        [data-testid="stSidebar"] {{
          background: {theme["sidebar-bg"]};
          border-right: 1px solid {theme["sidebar-border"]};
        }}
        [data-testid="stSidebar"] [data-testid="stHeading"],
        [data-testid="stSidebar"] [data-testid="stSidebarNavLink"],
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
          color: var(--text) !important;
        }}
        [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid^="stBaseButton-segmented_control"] [data-testid="stMarkdownContainer"] {{
          color: inherit !important;
        }}
        [data-testid="stMetric"], .surface, .trace-card, .step-row {{
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: 12px;
        }}
        [data-testid="stMetric"] {{ padding: 1rem 1.1rem; min-height: 106px; }}
        [data-testid="stMetricLabel"] {{ color: var(--muted); }}
        .scope-label {{
          color: var(--accent);
          font-size: .72rem;
          font-weight: 700;
          letter-spacing: .08em;
          margin-bottom: .35rem;
          text-transform: uppercase;
        }}
        .section-heading {{ margin: 1.6rem 0 .8rem; }}
        .section-heading h3 {{ margin: 0; font-size: 1.15rem; }}
        .section-heading p, .muted {{ color: var(--muted); font-size: .86rem; margin: .25rem 0 0; }}
        .status-pill, .badge {{
          border: 1px solid var(--border);
          border-radius: 999px;
          display: inline-block;
          font-size: .7rem;
          font-weight: 700;
          letter-spacing: .04em;
          padding: 3px 9px;
          text-transform: uppercase;
        }}
        .status-pill {{ color: {theme["pill-color"]}; background: {theme["pill-bg"]}; }}
        div[data-testid="stPlotlyChart"] {{
          background: var(--panel-soft);
          border: 1px solid var(--border);
          border-radius: 12px;
          padding: .55rem;
        }}
        .trace-card {{
          align-items: flex-start;
          display: flex;
          justify-content: space-between;
          gap: 1rem;
          margin: .6rem 0 1rem;
          padding: .9rem 1rem;
        }}
        .trace-number {{
          background: {theme["trace-number-bg"]};
          border: 1px solid {theme["trace-number-border"]};
          border-radius: 999px;
          color: {theme["trace-number-color"]};
          display: inline-block;
          font-size: .72rem;
          font-weight: 700;
          padding: .2rem .55rem;
        }}
        .step-row {{
          display: grid;
          grid-template-columns: 4px minmax(0, 1fr);
          gap: .85rem;
          margin: .55rem 0;
          overflow: hidden;
          padding: .85rem 1rem .85rem 0;
        }}
        .rail {{ border-radius: 0 4px 4px 0; }}
        .step-heading {{ align-items: center; display: flex; flex-wrap: wrap; gap: .55rem; }}
        .turn-label {{
          color: var(--muted);
          font-size: .72rem;
          font-weight: 700;
          letter-spacing: .06em;
          margin: 1.25rem 0 .35rem;
          text-transform: uppercase;
        }}
        .chat-row {{ display: flex; margin: .4rem 0; }}
        .chat-row.user {{ justify-content: flex-end; }}
        .chat-bubble {{
          border: 1px solid var(--border);
          border-radius: 14px;
          max-width: 78%;
          padding: .7rem .9rem;
        }}
        .chat-bubble.user {{
          background: {theme["user-bubble-bg"]};
          border-color: {theme["user-bubble-border"]};
          border-bottom-right-radius: 4px;
        }}
        .chat-bubble.assistant {{ background: var(--panel); border-bottom-left-radius: 4px; }}
        .chat-bubble.system {{ background: {theme["system-bubble-bg"]}; border-bottom-left-radius: 4px; }}
        .chat-role {{
          color: var(--muted);
          font-size: .66rem;
          font-weight: 700;
          letter-spacing: .06em;
          margin-bottom: .2rem;
          text-transform: uppercase;
        }}
        .chat-content {{ line-height: 1.5; white-space: pre-wrap; word-break: break-word; }}
        @media (max-width: 800px) {{
          .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
          .chat-bubble {{ max-width: 92%; }}
          .trace-card {{ align-items: flex-start; flex-direction: column; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(connected: bool, host: str) -> None:
    st.title("Chat Trace Dashboard")
    left, right = st.columns([5, 1])
    with left:
        st.caption("Understand conversations, usage, and agent execution in one place.")
    with right:
        label = "Connected" if connected else "Not connected"
        st.markdown(f'<div style="text-align:right"><span class="status-pill">{label}</span></div>', unsafe_allow_html=True)
    if connected:
        st.caption(f"Connected to {host.rstrip('/')}")


def section_heading(scope: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="section-heading">
          <div class="scope-label">{escape(scope)}</div>
          <h3>{escape(title)}</h3>
          <p>{escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(
    sessions_df: pd.DataFrame,
    all_traces_df: pd.DataFrame,
    all_observations_df: pd.DataFrame,
    selected_traces_df: pd.DataFrame,
    selected_observations_df: pd.DataFrame,
    mode: str,
) -> None:
    traces_df = all_traces_df
    observations_df = all_observations_df
    section_heading("All sessions", "Workspace activity", "A quick view across every loaded conversation.")
    global_cols = st.columns(3)
    global_cols[0].metric("Sessions", f"{len(sessions_df):,}")
    global_cols[1].metric("Total traces", f"{len(traces_df):,}")
    global_cols[2].metric("Total observations", f"{len(observations_df):,}")

    activity = sessions_df.copy()
    activity["day"] = pd.to_datetime(activity["created_at"], utc=True).dt.date
    activity = activity.groupby("day", as_index=False).size()
    fig = px.bar(activity, x="day", y="size", labels={"size": "Sessions", "day": ""})
    fig.update_traces(marker_color="#60a5fa", hovertemplate="%{x}<br>%{y} sessions<extra></extra>")
    style_fig(fig, 260, mode)
    st.plotly_chart(fig, width='stretch', key="session-activity")

    section_heading("Selected chat", "Conversation health", "Usage and execution signals for the session selected in the sidebar.")
    render_selected_metrics(selected_traces_df, selected_observations_df)

    left, right = st.columns(2)
    with left:
        st.markdown("#### Observation mix")
        render_type_mix(selected_observations_df, mode)
    with right:
        st.markdown("#### Trace latency")
        render_latency(selected_traces_df, mode)

    st.markdown("#### Model usage")
    render_model_usage(selected_observations_df, mode)


def render_selected_metrics(traces_df: pd.DataFrame, observations_df: pd.DataFrame) -> None:
    model_calls = int((observations_df["type"] == "model").sum()) if not observations_df.empty else 0
    tool_calls = int((observations_df["type"] == "tool").sum()) if not observations_df.empty else 0
    total_cost = float(observations_df["cost"].sum()) if not observations_df.empty else float(traces_df["cost"].sum())
    tokens = int(observations_df["tokens"].sum()) if not observations_df.empty else int(traces_df["tokens"].sum())
    latency = float(traces_df["latency_s"].mean()) if not traces_df.empty else 0

    first_row = st.columns(3)
    first_row[0].metric("Turns", f"{len(traces_df):,}")
    first_row[1].metric("Model calls", f"{model_calls:,}")
    first_row[2].metric("Tool calls", f"{tool_calls:,}")
    second_row = st.columns(3)
    second_row[0].metric("Tokens", f"{tokens:,}")
    second_row[1].metric("Cost", f"${total_cost:,.4f}")
    second_row[2].metric("Average latency", f"{latency:.2f}s")


def render_type_mix(observations_df: pd.DataFrame, mode: str) -> None:
    if observations_df.empty:
        st.info("No observations available for this chat.")
        return
    counts = observations_df.groupby("type", as_index=False).size()
    fig = px.pie(counts, names="type", values="size", hole=.62, color="type", color_discrete_map=COLORS)
    fig.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value}<extra></extra>")
    style_fig(fig, 280, mode)
    st.plotly_chart(fig, width='stretch', key="type-mix")


def render_latency(traces_df: pd.DataFrame, mode: str) -> None:
    if traces_df.empty:
        st.info("No traces available for this chat.")
        return
    fig = px.bar(
        traces_df.sort_values(by="timestamp"),
        x="name",
        y="latency_s",
        labels={"name": "", "latency_s": "Seconds"},
    )
    fig.update_traces(marker_color="#a78bfa", hovertemplate="%{x}<br>%{y:.2f}s<extra></extra>")
    style_fig(fig, 280, mode)
    st.plotly_chart(fig, width='stretch', key="trace-latency")


def render_model_usage(observations_df: pd.DataFrame, mode: str) -> None:
    model_df = observations_df[observations_df["model"] != ""] if not observations_df.empty else observations_df
    if model_df.empty:
        st.info("No model usage available for this chat.")
        return
    usage = model_df.groupby("model", as_index=False).agg({"cost": "sum", "tokens": "sum"})
    fig = go.Figure()
    fig.add_bar(x=usage["model"], y=usage["tokens"], name="Tokens", marker_color="#60a5fa")
    fig.add_scatter(x=usage["model"], y=usage["cost"], name="Cost", yaxis="y2", mode="lines+markers", line={"color": "#f59e0b", "width": 3})
    fig.update_layout(yaxis2={"overlaying": "y", "side": "right", "title": "Cost (USD)"})
    style_fig(fig, 300, mode)
    st.plotly_chart(fig, width='stretch', key="model-usage")


def render_session_turns(session: dict[str, Any], trace_page: Any) -> None:
    traces = sorted(
        session.get("traces", []),
        key=lambda trace: (
            trace["timestamp"].timestamp()
            if trace.get("timestamp")
            else float("inf")
        ),
    )
    title = f"Conversation {session['id'][:8]}"
    description = (
        f"{session.get('environment', 'default')} | "
        f"started {format_dt(session.get('created_at'))}"
    )
    section_heading("Selected chat", title, description)
    summary = st.columns(3)
    summary[0].metric("Chat turns", f"{len(traces):,}")
    summary[1].metric("Started", format_dt(session.get("created_at")))
    summary[2].metric("Environment", session.get("environment") or "default")
    st.caption(f"Session ID · {session['id']}")

    if not traces:
        st.info("No chat turns were recorded for this session.")
        return

    st.markdown("### Conversation turns")
    st.caption("Each turn is one Langfuse trace. Open it to inspect model calls, tools, timing, and raw data.")
    for position, trace in enumerate(traces, start=1):
        with st.container(border=True):
            heading, action = st.columns([5, 1.35], vertical_alignment="center")
            with heading:
                st.markdown(
                    f'<span class="trace-number">Turn {position}</span>&nbsp;&nbsp;'
                    f'<strong>{escape(str(trace.get("name") or "Chat turn"))}</strong>',
                    unsafe_allow_html=True,
                )
                st.caption(f"{format_dt(trace.get('timestamp'))} · Trace {trace['id'][:10]}…")
            with action:
                st.page_link(
                    trace_page,
                    label="Inspect execution",
                    icon=":material/account_tree:",
                    width="stretch",
                    query_params={"trace_id": trace["id"], "session_id": session["id"]},
                )
                trace_url = langfuse_trace_url(trace)
                if trace_url:
                    st.link_button(
                        "Open in Langfuse",
                        trace_url,
                        icon=":material/open_in_new:",
                        width="stretch",
                    )
            st.divider()
            render_trace_messages(trace)


def render_trace_messages(trace: dict[str, Any]) -> None:
    user_messages = extract_messages(trace.get("input"), None)
    assistant_messages = extract_messages(None, trace.get("output"))
    if user_messages:
        for message in user_messages:
            with st.chat_message("user"):
                st.markdown(stringify_content(message.get("content", "")))
    else:
        with st.chat_message("user"):
            st.caption("User input was not recorded.")
    if assistant_messages:
        for message in assistant_messages:
            with st.chat_message("assistant"):
                st.markdown(stringify_content(message.get("content", "")))
    else:
        with st.chat_message("assistant"):
            st.caption("Assistant output was not recorded.")


def render_trace_detail(trace: dict[str, Any]) -> None:
    header, action = st.columns([5, 1.4], vertical_alignment="bottom")
    with header:
        section_heading(
            "Trace details",
            str(trace.get("name") or "Chat turn"),
            f"{format_dt(trace.get('timestamp'))} | {trace.get('environment') or 'default'}",
        )
        st.caption(f"Trace ID · {trace['id']}  |  Session ID · {trace.get('session_id') or 'none'}")
    trace_url = langfuse_trace_url(trace)
    if trace_url:
        with action:
            st.link_button(
                "Open in Langfuse",
                trace_url,
                icon=":material/open_in_new:",
                width="stretch",
            )

    observations = trace.get("observations", [])
    generations = [item for item in observations if item.get("type") == "model"]
    total_tokens = int(trace.get("tokens") or sum(int(item.get("tokens") or 0) for item in generations))
    metrics = st.columns(4)
    metrics[0].metric("Latency", f"{trace.get('latency_s', 0):.2f}s")
    metrics[1].metric("Cost", "$" + f"{trace.get('cost', 0):,.5f}")
    metrics[2].metric("Tokens", f"{total_tokens:,}")
    metrics[3].metric("Execution steps", f"{len(observations):,}")

    st.markdown("### Conversation result")
    render_trace_messages(trace)

    scores = trace.get("scores", [])
    if scores:
        with st.expander(f"Scores · {len(scores)}"):
            for score in scores:
                name = score.get("name") or score.get("id") or "Score"
                st.markdown(f"**{name}:** {score.get('value')}")
                if score.get("comment"):
                    st.caption(str(score["comment"]))

    st.markdown("### Execution tree")
    st.caption("Expand a step to inspect its input, output, timing, usage, and raw Langfuse data.")
    if not observations:
        st.info("No execution steps were recorded for this trace.")
    else:
        ordered = sorted(
            observations,
            key=lambda item: (item.get("timestamp") is None, item.get("timestamp")),
        )
        depths = observation_depths(ordered)
        for observation in ordered:
            render_trace_observation(observation, depths.get(observation["id"], 0))

    with st.expander("Trace attributes"):
        attributes, metadata = st.columns(2)
        with attributes:
            st.json(
                {
                    "project_id": trace.get("project_id"),
                    "session_id": trace.get("session_id"),
                    "user_id": trace.get("user_id"),
                    "environment": trace.get("environment"),
                    "release": trace.get("release"),
                    "version": trace.get("version"),
                    "tags": trace.get("tags"),
                    "public": trace.get("public"),
                },
                expanded=False,
            )
        with metadata:
            st.json(trace.get("metadata") or {}, expanded=False)
    with st.expander("Raw trace JSON"):
        st.json(trace.get("raw", {}), expanded=False)


def observation_depths(observations: list[dict[str, Any]]) -> dict[str, int]:
    parents = {item["id"]: item.get("parent_id") for item in observations}
    depths: dict[str, int] = {}
    for observation_id in parents:
        depth = 0
        parent_id = parents[observation_id]
        visited = {observation_id}
        while parent_id and parent_id in parents and parent_id not in visited:
            visited.add(parent_id)
            depth += 1
            parent_id = parents[parent_id]
        depths[observation_id] = min(depth, 5)
    return depths


def render_trace_observation(observation: dict[str, Any], depth: int) -> None:
    color = COLORS.get(observation["type"], COLORS["other"])
    details = [f"{observation.get('latency_s', 0):.2f}s"]
    if observation.get("model"):
        details.insert(0, str(observation["model"]))
    if observation.get("tokens"):
        details.append(f"{observation['tokens']:,} tokens")
    if observation.get("cost"):
        details.append("$" + f"{observation['cost']:.5f}")
    branch = "↳ " * depth
    label = f"{branch}{observation['name']}  ·  {' · '.join(details)}"
    with st.expander(label):
        raw_type = str(observation.get("raw_type") or observation["type"]).lower()
        st.markdown(
            f'<span class="badge" style="color:{color};border-color:{color}">'
            f'{escape(raw_type)}</span>',
            unsafe_allow_html=True,
        )
        level = str(observation.get("level") or "DEFAULT").upper()
        status_message = str(observation.get("status_message") or "")
        if level in {"ERROR", "WARNING"}:
            st.warning(status_message or level)

        facts = st.columns(4)
        facts[0].caption("Started")
        facts[0].write(format_dt(observation.get("timestamp")))
        facts[1].caption("Environment")
        facts[1].write(observation.get("environment") or "default")
        facts[2].caption("Input / output tokens")
        facts[2].write(
            f"{observation.get('input_tokens', 0):,} / "
            f"{observation.get('output_tokens', 0):,}"
        )
        facts[3].caption("Time to first token")
        ttft = float(observation.get("time_to_first_token_s") or 0)
        facts[3].write(f"{ttft:.2f}s" if ttft else "—")

        input_tab, output_tab, technical_tab = st.tabs(["Input", "Output", "Technical"])
        with input_tab:
            render_payload(observation.get("input"), "No input recorded.")
        with output_tab:
            render_payload(observation.get("output"), "No output recorded.")
        with technical_tab:
            st.json(
                {
                    "id": observation.get("id"),
                    "parent_id": observation.get("parent_id"),
                    "level": level,
                    "status_message": status_message,
                    "model_parameters": observation.get("model_parameters") or {},
                    "prompt_name": observation.get("prompt_name") or None,
                    "prompt_version": observation.get("prompt_version"),
                    "raw": observation.get("raw", {}),
                },
                expanded=False,
            )


def render_payload(value: Any, empty_message: str) -> None:
    if value in (None, "", {}, []):
        st.caption(empty_message)
    elif isinstance(value, str):
        st.code(value, language=None, wrap_lines=True)
    else:
        st.json(value, expanded=False)


def render_chat_details(
    session: dict[str, Any],
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    section_heading("Selected chat", str(session["name"]), f"{session['user_id']} · started {format_dt(session['created_at'])}")
    # Metrics should reflect the full session across all traces
    render_selected_metrics(traces_df, observations_df)

    # Chat insight (Conversation + Execution timeline) should use only the latest trace
    latest_traces_df = traces_df
    latest_observations_df = observations_df
    latest_trace = select_latest_trace(traces_df.to_dict(orient="records"))
    if latest_trace:
        latest_trace_id = latest_trace["id"]
        latest_traces_df = traces_df.loc[traces_df["id"] == latest_trace_id].copy()
        latest_observations_df = observations_df.loc[observations_df["trace_id"] == latest_trace_id].copy()

    conversation_tab, timeline_tab = st.tabs(["Conversation", "Execution timeline"])
    with conversation_tab:
        # Show chat messages only for the latest trace
        render_conversation(latest_traces_df, latest_observations_df)
    with timeline_tab:
        # Keep full set so users can inspect any turn's execution
        render_execution_timeline(traces_df, observations_df)


def render_conversation(traces_df: pd.DataFrame, observations_df: pd.DataFrame) -> None:
    if traces_df.empty:
        st.info("No message content was recorded. Use the execution timeline to inspect this chat."); return
    trace = traces_df.iloc[0].to_dict()
    trace_obs = observations_df[observations_df["trace_id"] == trace["id"]].sort_values(by=["timestamp"])
    messages = extract_messages(trace.get("input"), trace.get("output"))
    if not messages:
        for observation in trace_obs[trace_obs["type"] == "model"].to_dict(orient="records"):
            messages.extend(extract_messages(observation.get("input"), observation.get("output")))
    if not messages:
        st.info("No message content was recorded. Use the execution timeline to inspect this chat."); return
    st.markdown(f'<div class="turn-label">{escape(str(trace["name"]))} | {format_dt(trace["timestamp"])}</div>', unsafe_allow_html=True)
    has_tools = False
    for message in messages:
        if str(message.get("role", "")).lower() in {"tool", "function"}:
            has_tools = True; render_tool_message(message)
        else: render_bubble(message)
    if not has_tools:
        tools = trace_obs[trace_obs["type"] == "tool"].to_dict(orient="records")
        if tools:
            with st.expander("Tool activity", expanded=False):
                for observation in tools:
                    st.markdown(f"**{escape(str(observation['name']))}**"); render_io(observation.get("input"), observation.get("output"))


def render_tool_message(message: dict[str, Any]) -> None:
    name, content = tool_display_data(message)
    with st.expander(name, expanded=False):
        if isinstance(content, (dict, list)): st.json(content, expanded=False)
        else: st.text(str(content))


def render_bubble(message: dict[str, str]) -> None:
    role = message["role"].lower()
    if role in {"user", "human", "customer"}:
        side, label = "user", "User"
    elif role in {"system", "developer", "tool", "function"}:
        side, label = "system", "System" if role in {"system", "developer"} else "Tool"
    else:
        side, label = "assistant", "Assistant"
    content = message["content"].strip()
    if content:
        st.markdown(
            f'<div class="chat-row {side}"><div class="chat-bubble {side}">'
            f'<div class="chat-role">{escape(label)}</div><div class="chat-content">{escape(content)}</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )


def render_turn_meta(trace: dict[str, Any], trace_obs: pd.DataFrame) -> None:
    if trace_obs.empty:
        return
    model_obs = trace_obs[trace_obs["type"] == "model"].to_dict(orient="records")
    tool_obs = trace_obs[trace_obs["type"] == "tool"].to_dict(orient="records")
    summary = [f"{len(tool_obs)} tools", f"{len(model_obs)} models", f"{trace['latency_s']:.2f}s"]
    if trace["cost"]:
        summary.append(f"${trace['cost']:.5f}")
    with st.expander("Turn details · " + " · ".join(summary)):
        for heading, items in (("Tool calls", tool_obs), ("Model calls", model_obs)):
            if not items:
                continue
            st.caption(heading)
            for observation in items:
                details = [observation["model"] or observation["name"], f"{observation['latency_s']:.2f}s"]
                if observation["tokens"]:
                    details.append(f"{observation['tokens']:,} tokens")
                if observation["cost"]:
                    details.append(f"${observation['cost']:.5f}")
                st.markdown(f"**{escape(' · '.join(details))}**")
                if heading == "Tool calls":
                    render_io(observation.get("input"), observation.get("output"))


def render_io(input_value: Any, output_value: Any) -> None:
    if input_value not in (None, "", {}, []):
        st.caption("Input")
        st.json(input_value, expanded=False)
    if output_value not in (None, "", {}, []):
        st.caption("Output")
        st.json(output_value, expanded=False)


def render_execution_timeline(traces_df: pd.DataFrame, observations_df: pd.DataFrame) -> None:
    if traces_df.empty:
        st.info("No traces available for this chat.")
        return
    trace_options = traces_df.sort_values(by=["timestamp"])["id"].tolist()
    trace_id = st.selectbox("Trace", trace_options, format_func=lambda value: trace_label(traces_df, value))
    active_trace = traces_df[traces_df["id"] == trace_id].iloc[0].to_dict()
    active_observations = observations_df[observations_df["trace_id"] == trace_id].sort_values(by=["timestamp"])
    st.markdown(
        f'<div class="trace-card"><div><span class="badge">Trace</span> '
        f'<strong>{escape(str(active_trace["name"]))}</strong></div>'
        f'<div class="muted">{format_dt(active_trace["timestamp"])} · '
        f'{active_trace["latency_s"]:.2f}s · ${active_trace["cost"]:.4f}</div></div>',
        unsafe_allow_html=True,
    )
    if active_observations.empty:
        st.info("No observations were recorded for this trace.")
    for observation in active_observations.to_dict(orient="records"):
        render_observation(observation)
    raw_trace, raw_observations = st.columns(2)
    with raw_trace:
        with st.expander("Raw trace JSON"):
            st.json(active_trace["raw"])
    with raw_observations:
        with st.expander("Raw observations JSON"):
            st.json(active_observations["raw"].tolist() if not active_observations.empty else [])


def render_observation(observation: dict[str, Any]) -> None:
    color = COLORS.get(observation["type"], COLORS["other"])
    details = []
    if observation["model"]:
        details.append(observation["model"])
    if observation["tokens"]:
        details.append(f"{observation['tokens']:,} tokens")
    if observation["cost"]:
        details.append(f"${observation['cost']:.5f}")
    details.append(f"{observation['latency_s']:.2f}s")
    st.markdown(
        f'<div class="step-row"><div class="rail" style="background:{color}"></div><div>'
        f'<div class="step-heading"><span class="badge" style="color:{color};border-color:{color}">'
        f'{escape(observation["type"])}</span><strong>{escape(str(observation["name"]))}</strong>'
        f'<span class="muted">{format_dt(observation["timestamp"])}</span></div>'
        f'<div class="muted">{escape(" · ".join(details))}</div></div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int, mode: str) -> None:
    plot_theme = PLOT_THEMES.get(mode, PLOT_THEMES["light"])
    fig.update_layout(
        height=height,
        margin={"l": 14, "r": 14, "t": 12, "b": 22},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": plot_theme["font"], "family": "Inter, ui-sans-serif, system-ui"},
        legend={"orientation": "h", "y": -0.18},
    )
    fig.update_xaxes(gridcolor=plot_theme["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=plot_theme["grid"], zeroline=False)


def trace_label(traces_df: pd.DataFrame, trace_id: str) -> str:
    row = traces_df[traces_df["id"] == trace_id].iloc[0]
    name = str(row["name"])
    return name if len(name) <= 40 else f"{name[:37]}..."


def format_dt(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    return value.strftime("%b %d, %H:%M") if isinstance(value, datetime) else "unknown time"


def render_starter_prompts() -> None:
    section_heading("Langfuse", "Starter Prompts", "Create and revise reusable single-message chat starters.")
    prefixes = configured_starter_prompt_prefixes()
    selected_prefix = cast(str, st.selectbox("Bot profile prefix", prefixes, format_func=lambda prefix: prefix.rstrip("/")))
    st.caption(f"Labels are saved as {selected_prefix}<label>. This proof of concept stores one user chat message.")
    if confirmation := st.session_state.pop("starter_prompt_confirmation", None):
        st.success(confirmation)
    try: prompts = list_starter_prompts(selected_prefix)
    except LangfuseApiError as exc: st.error(str(exc)); return
    names = {item["name"] for item in prompts}
    with st.form("create-starter"):
        label = st.text_input("Label", placeholder="Welcome message")
        content = st.text_area("Prompt", placeholder="Greet the user and ask what they want to explore first.")
        create = st.form_submit_button("Create starter prompt", type="primary")
    if create:
        name = starter_prompt_name(label, selected_prefix)
        if not label.strip() or not content.strip(): st.error("Label and Prompt are required.")
        elif name == selected_prefix: st.error("Label must include at least one letter or number.")
        elif name in names: st.error("A starter prompt with this label already exists.")
        else:
            try: create_chat_prompt(name, content.strip()); st.session_state["starter_prompt_confirmation"] = "Starter prompt created."; st.rerun()
            except LangfuseApiError as exc: st.error(str(exc))
    if not prompts:
        st.info(f"No {selected_prefix} prompts exist yet."); return
    selected_name = cast(str, st.selectbox("Starter prompt", [item["name"] for item in prompts], format_func=lambda name: next(item["label"] for item in prompts if item["name"] == name)))
    try: selected = get_starter_prompt(selected_name)
    except LangfuseApiError as exc: st.error(str(exc)); return
    selected_version = selected.get("version") or "latest"
    st.caption(f"Read-only name: {selected_name} | latest version {selected_version}")
    with st.form(f"edit-{selected_name}-{selected_version}"):
        edited = st.text_area("Prompt text", value=selected["prompt"], height=180)
        save = st.form_submit_button("Save new version", type="primary")
    if save:
        if not edited.strip(): st.error("Prompt text is required.")
        else:
            try: create_chat_prompt(selected_name, edited.strip()); st.session_state["starter_prompt_confirmation"] = "New prompt version saved."; st.rerun()
            except LangfuseApiError as exc: st.error(str(exc))

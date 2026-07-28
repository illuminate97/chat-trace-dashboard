from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


PAGE_SIZE = 100


class LangfuseApiError(RuntimeError):
    pass


def main() -> None:
    st.set_page_config(
        page_title="Chat Trace Dashboard",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    st.title("Chat Trace Dashboard")

    settings = render_sidebar()
    data, error = load_dashboard_data(settings)

    if error:
        st.error(error)

    sessions_df = pd.DataFrame(data["sessions"])
    traces_df = pd.DataFrame(data["traces"])
    observations_df = pd.DataFrame(data["observations"])

    if sessions_df.empty:
        st.warning("No sessions found.")
        return

    selected_session = render_session_picker(sessions_df)
    selected_traces = traces_df[traces_df["session_id"] == selected_session]
    selected_observations = observations_df[
        observations_df["trace_id"].isin(selected_traces["id"].tolist())
    ]

    render_metrics(sessions_df, selected_traces, selected_observations)
    render_charts(sessions_df, selected_traces, selected_observations)
    render_session_detail(selected_session, selected_traces, selected_observations)


def render_sidebar() -> dict[str, Any]:
    st.sidebar.header("Connection")
    host = st.sidebar.text_input(
        "Langfuse host",
        value=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        placeholder="https://cloud.langfuse.com",
    )
    public_key = st.sidebar.text_input(
        "Public key",
        value=os.getenv("LANGFUSE_PUBLIC_KEY", ""),
        type="password",
    )
    secret_key = st.sidebar.text_input(
        "Secret key",
        value=os.getenv("LANGFUSE_SECRET_KEY", ""),
        type="password",
    )
    use_demo = st.sidebar.toggle(
        "Use demo data",
        value=not (public_key and secret_key),
        help="Turn this off to fetch from your Langfuse instance.",
    )
    fetch_clicked = st.sidebar.button("Fetch sessions", type="primary", use_container_width=True)

    st.sidebar.divider()
    st.sidebar.caption("Expected mapping: one Langfuse session is one chat.")

    return {
        "host": host,
        "public_key": public_key,
        "secret_key": secret_key,
        "use_demo": use_demo,
        "fetch_clicked": fetch_clicked,
    }


@st.cache_data(ttl=60, show_spinner=False)
def fetch_langfuse_data(host: str, public_key: str, secret_key: str) -> dict[str, list[dict[str, Any]]]:
    client = LangfuseClient(host, public_key, secret_key)
    sessions = client.get_many("/sessions", params={"limit": PAGE_SIZE})
    traces: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []

    for session in sessions:
        session_id = first_value(session, "id", "sessionId", "session_id")
        if not session_id:
            continue

        session_traces = client.get_many(
            "/traces",
            params={"sessionId": session_id, "limit": PAGE_SIZE},
        )
        for trace in session_traces:
            trace["sessionId"] = trace.get("sessionId") or session_id
        traces.extend(session_traces)

        for trace in session_traces:
            trace_id = first_value(trace, "id", "traceId", "trace_id")
            if not trace_id:
                continue
            trace_observations = client.get_observations(str(trace_id))
            observations.extend(trace_observations)

    return normalize_payload(sessions, traces, observations)


def load_dashboard_data(settings: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]], str | None]:
    if settings["use_demo"]:
        return normalize_payload(*demo_payload()), None

    if not settings["public_key"] or not settings["secret_key"]:
        return normalize_payload(*demo_payload()), "Add Langfuse API keys or enable demo data."

    if not settings["fetch_clicked"]:
        return normalize_payload(*demo_payload()), None

    try:
        return fetch_langfuse_data(
            settings["host"],
            settings["public_key"],
            settings["secret_key"],
        ), None
    except LangfuseApiError as exc:
        return normalize_payload(*demo_payload()), f"{exc} Showing demo data instead."


class LangfuseClient:
    def __init__(self, host: str, public_key: str, secret_key: str) -> None:
        clean_host = host.strip().rstrip("/")
        if not clean_host.startswith(("http://", "https://")):
            clean_host = f"https://{clean_host}"
        self.base_url = f"{clean_host}/api/public"
        self.auth = (public_key, secret_key)

    def get_many(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        page = 1
        cursor: str | None = None
        params = dict(params or {})

        while len(items) < 500:
            page_params = dict(params)
            page_params.setdefault("page", page)
            if cursor:
                page_params["cursor"] = cursor

            payload = self.get_json(path, page_params)
            page_items = extract_items(payload)
            items.extend(page_items)

            next_page = extract_next_page(payload)
            cursor = extract_cursor(payload)
            if not page_items or not (next_page or cursor):
                break
            page = next_page or page + 1

        return items

    def get_observations(self, trace_id: str) -> list[dict[str, Any]]:
        attempts = [
            ("/observations", {"traceId": trace_id, "fields": "core,basic,usage,io", "limit": PAGE_SIZE}),
            ("/observations", {"traceId": trace_id, "limit": PAGE_SIZE}),
            ("/observations", {"trace_id": trace_id, "limit": PAGE_SIZE}),
        ]
        last_error: LangfuseApiError | None = None

        for path, params in attempts:
            try:
                observations = self.get_many(path, params=params)
            except LangfuseApiError as exc:
                last_error = exc
                continue
            for observation in observations:
                observation["traceId"] = observation.get("traceId") or trace_id
            return observations

        if last_error:
            raise last_error
        return []

    def get_json(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = urljoin(f"{self.base_url}/", path.lstrip("/"))
        try:
            response = requests.get(url, auth=self.auth, params=params, timeout=20)
        except requests.RequestException as exc:
            raise LangfuseApiError(f"Could not reach Langfuse at {self.base_url}: {exc}") from exc

        if response.status_code in {401, 403}:
            raise LangfuseApiError("Langfuse rejected the API keys.")
        if response.status_code == 404:
            raise LangfuseApiError(f"Langfuse endpoint was not found: {url}")
        if response.status_code >= 400:
            raise LangfuseApiError(f"Langfuse API returned HTTP {response.status_code}: {response.text[:180]}")

        try:
            payload = response.json()
        except ValueError as exc:
            raise LangfuseApiError("Langfuse returned a non-JSON response.") from exc

        if not isinstance(payload, dict):
            raise LangfuseApiError("Langfuse returned an unexpected response shape.")
        return payload


def normalize_payload(
    raw_sessions: list[dict[str, Any]],
    raw_traces: list[dict[str, Any]],
    raw_observations: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    sessions = [normalize_session(item) for item in raw_sessions]
    traces = [normalize_trace(item) for item in raw_traces]
    observations = [normalize_observation(item) for item in raw_observations]

    trace_session_map = {trace["id"]: trace["session_id"] for trace in traces}
    for observation in observations:
        observation["session_id"] = trace_session_map.get(observation["trace_id"], observation.get("session_id", ""))

    return {"sessions": sessions, "traces": traces, "observations": observations}


def normalize_session(item: dict[str, Any]) -> dict[str, Any]:
    session_id = str(first_value(item, "id", "sessionId", "session_id") or "unknown-session")
    started_at = parse_time(first_value(item, "createdAt", "startedAt", "startTime", "timestamp"))
    return {
        "id": session_id,
        "name": str(first_value(item, "name", "userId", "user_id") or session_id),
        "created_at": started_at,
        "user_id": str(first_value(item, "userId", "user_id") or "unknown"),
        "raw": item,
    }


def normalize_trace(item: dict[str, Any]) -> dict[str, Any]:
    trace_id = str(first_value(item, "id", "traceId", "trace_id") or "unknown-trace")
    start_time = parse_time(first_value(item, "timestamp", "createdAt", "startTime"))
    end_time = parse_time(first_value(item, "endTime", "updatedAt"))
    latency = numeric(first_value(item, "latency", "duration"))
    if latency == 0 and start_time and end_time:
        latency = max((end_time - start_time).total_seconds(), 0)

    return {
        "id": trace_id,
        "session_id": str(first_value(item, "sessionId", "session_id") or ""),
        "name": str(first_value(item, "name", "input", "metadata.intent") or trace_id),
        "timestamp": start_time,
        "latency_s": latency,
        "level": str(first_value(item, "level", "status") or "DEFAULT"),
        "cost": numeric(first_value(item, "totalCost", "costDetails.total", "calculatedTotalCost")),
        "tokens": int(numeric(first_value(item, "usage.total", "usageDetails.total", "totalTokens"))),
        "input": first_value(item, "input"),
        "output": first_value(item, "output"),
        "raw": item,
    }


def normalize_observation(item: dict[str, Any]) -> dict[str, Any]:
    observation_id = str(first_value(item, "id", "observationId") or "unknown-observation")
    trace_id = str(first_value(item, "traceId", "trace_id") or "")
    obs_type = str(first_value(item, "type", "observationType") or "SPAN").upper()
    start_time = parse_time(first_value(item, "startTime", "createdAt", "timestamp"))
    end_time = parse_time(first_value(item, "endTime", "completionStartTime"))
    latency = numeric(first_value(item, "latency", "duration"))
    if latency == 0 and start_time and end_time:
        latency = max((end_time - start_time).total_seconds(), 0)

    usage = first_value(item, "usage", "usageDetails") or {}
    if not isinstance(usage, dict):
        usage = {}

    total_tokens = numeric(
        first_value(item, "usage.total", "usageDetails.total", "totalTokens")
        or usage.get("total")
        or usage.get("totalTokens")
    )

    return {
        "id": observation_id,
        "trace_id": trace_id,
        "parent_id": str(first_value(item, "parentObservationId", "parent_observation_id") or ""),
        "name": str(first_value(item, "name", "model", "providedModelName") or observation_id),
        "type": classify_observation(obs_type, item),
        "raw_type": obs_type,
        "model": str(first_value(item, "providedModelName", "model") or ""),
        "timestamp": start_time,
        "latency_s": latency,
        "level": str(first_value(item, "level", "statusMessage", "status") or "DEFAULT"),
        "cost": numeric(first_value(item, "totalCost", "calculatedTotalCost", "costDetails.total")),
        "tokens": int(total_tokens),
        "input": first_value(item, "input"),
        "output": first_value(item, "output"),
        "raw": item,
    }


def render_session_picker(sessions_df: pd.DataFrame) -> str:
    sessions_df = sessions_df.sort_values("created_at", ascending=False)
    labels = {
        row.id: f"{row.name} | {row.user_id} | {format_dt(row.created_at)}"
        for row in sessions_df.itertuples()
    }
    selected = st.selectbox(
        "Session",
        options=list(labels.keys()),
        format_func=lambda value: labels.get(value, value),
    )
    return str(selected)


def render_metrics(
    sessions_df: pd.DataFrame,
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    model_calls = int((observations_df["type"] == "model").sum()) if not observations_df.empty else 0
    tool_calls = int((observations_df["type"] == "tool").sum()) if not observations_df.empty else 0
    total_cost = observations_df["cost"].sum() if not observations_df.empty else traces_df["cost"].sum()
    tokens = observations_df["tokens"].sum() if not observations_df.empty else traces_df["tokens"].sum()
    latency = traces_df["latency_s"].mean() if not traces_df.empty else 0

    cols = st.columns(7)
    metrics = [
        ("Sessions", len(sessions_df), None),
        ("Traces", len(traces_df), None),
        ("Steps", len(observations_df), None),
        ("Model calls", model_calls, None),
        ("Tool calls", tool_calls, None),
        ("Cost", f"${total_cost:,.4f}", None),
        ("Avg latency", f"{latency:.2f}s", None),
    ]
    for col, (label, value, delta) in zip(cols, metrics):
        with col:
            st.metric(label, value, delta)

    st.caption(f"{int(tokens):,} tokens in the selected chat")


def render_charts(
    sessions_df: pd.DataFrame,
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    left, middle, right = st.columns([1.1, 1, 1])

    with left:
        st.subheader("Session Activity")
        session_activity = sessions_df.copy()
        session_activity["day"] = pd.to_datetime(session_activity["created_at"], utc=True).dt.date
        activity = session_activity.groupby("day", as_index=False).size()
        fig = px.bar(activity, x="day", y="size", labels={"size": "sessions", "day": ""})
        style_fig(fig, height=290)
        st.plotly_chart(fig, use_container_width=True)

    with middle:
        st.subheader("Type Mix")
        if observations_df.empty:
            st.info("No observations for this session.")
        else:
            type_counts = observations_df.groupby("type", as_index=False).size()
            fig = px.pie(
                type_counts,
                names="type",
                values="size",
                hole=0.58,
                color="type",
                color_discrete_map=color_map(),
            )
            style_fig(fig, height=290)
            st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Trace Latency")
        if traces_df.empty:
            st.info("No traces for this session.")
        else:
            fig = px.histogram(traces_df, x="latency_s", nbins=12, labels={"latency_s": "seconds"})
            style_fig(fig, height=290)
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Usage")
    if observations_df.empty or observations_df[observations_df["model"] != ""].empty:
        st.info("No model usage found for this session.")
    else:
        model_df = observations_df[observations_df["model"] != ""]
        model_usage = model_df.groupby("model", as_index=False).agg({"cost": "sum", "tokens": "sum"})
        fig = go.Figure()
        fig.add_bar(x=model_usage["model"], y=model_usage["tokens"], name="Tokens", marker_color="#64d2ff")
        fig.add_scatter(
            x=model_usage["model"],
            y=model_usage["cost"],
            name="Cost",
            yaxis="y2",
            mode="lines+markers",
            line={"color": "#ffb86b", "width": 3},
        )
        fig.update_layout(yaxis2={"overlaying": "y", "side": "right", "title": "cost"})
        style_fig(fig, height=310)
        st.plotly_chart(fig, use_container_width=True)


def render_session_detail(
    selected_session: str,
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    st.subheader("Selected Chat")
    if traces_df.empty:
        st.info("No traces found for this session.")
        return

    conversation_tab, timeline_tab = st.tabs(["Conversation", "Execution timeline"])
    with conversation_tab:
        render_conversation(traces_df, observations_df)
    with timeline_tab:
        render_execution_timeline(traces_df, observations_df)


def render_conversation(
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    turns = traces_df.sort_values("timestamp").to_dict("records")
    rendered_any = False

    for trace in turns:
        trace_obs = observations_df[observations_df["trace_id"] == trace["id"]]
        trace_obs = trace_obs.sort_values("timestamp")

        messages = extract_messages(trace.get("input"), trace.get("output"))
        if not messages:
            model_obs = trace_obs[trace_obs["type"] == "model"]
            for observation in model_obs.to_dict("records"):
                messages.extend(extract_messages(observation.get("input"), observation.get("output")))

        if not messages:
            continue

        rendered_any = True
        st.markdown(
            f'<div class="turn-label">{escape_html(str(trace["name"]))} · {format_dt(trace["timestamp"])}</div>',
            unsafe_allow_html=True,
        )
        for message in messages:
            render_bubble(message)
        render_turn_meta(trace, trace_obs)

    if not rendered_any:
        st.info(
            "No message content found on these traces. "
            "Open the Execution timeline tab, or fetch with input/output enabled."
        )


def render_bubble(message: dict[str, str]) -> None:
    role = message["role"].lower()
    if role in {"user", "human", "customer"}:
        side, label = "user", "User"
    elif role in {"assistant", "ai", "model", "bot"}:
        side, label = "assistant", "Assistant"
    elif role in {"system", "developer"}:
        side, label = "system", "System"
    elif role in {"tool", "function"}:
        side, label = "system", "Tool"
    else:
        side, label = "assistant", message["role"].title() or "Message"

    content = message["content"].strip()
    if not content:
        return

    st.markdown(
        f"""
        <div class="chat-row {side}">
          <div class="chat-bubble {side}">
            <div class="chat-role">{escape_html(label)}</div>
            <div class="chat-content">{escape_html(content)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_turn_meta(trace: dict[str, Any], trace_obs: pd.DataFrame) -> None:
    if trace_obs.empty:
        return

    model_obs = trace_obs[trace_obs["type"] == "model"].to_dict("records")
    tool_obs = trace_obs[trace_obs["type"] == "tool"].to_dict("records")

    summary = []
    if tool_obs:
        summary.append(f"{len(tool_obs)} tool call{'s' if len(tool_obs) != 1 else ''}")
    if model_obs:
        summary.append(f"{len(model_obs)} model call{'s' if len(model_obs) != 1 else ''}")
    summary.append(f"{trace['latency_s']:.2f}s")
    if trace["cost"]:
        summary.append(f"${trace['cost']:.5f}")

    with st.expander("Turn details · " + " · ".join(summary)):
        if tool_obs:
            st.caption("Tool calls")
            for observation in tool_obs:
                detail = [observation["name"], f"{observation['latency_s']:.2f}s"]
                if observation["cost"]:
                    detail.append(f"${observation['cost']:.5f}")
                st.markdown(f"**{escape_html(' · '.join(str(d) for d in detail))}**")
                render_io(observation.get("input"), observation.get("output"))

        if model_obs:
            st.caption("Model calls")
            for observation in model_obs:
                detail = [observation["model"] or observation["name"]]
                if observation["tokens"]:
                    detail.append(f"{observation['tokens']:,} tokens")
                if observation["cost"]:
                    detail.append(f"${observation['cost']:.5f}")
                detail.append(f"{observation['latency_s']:.2f}s")
                st.markdown(f"**{escape_html(' · '.join(str(d) for d in detail))}**")


def render_io(input_value: Any, output_value: Any) -> None:
    if input_value not in (None, "", {}, []):
        st.caption("input")
        st.json(input_value, expanded=False)
    if output_value not in (None, "", {}, []):
        st.caption("output")
        st.json(output_value, expanded=False)


def render_execution_timeline(
    traces_df: pd.DataFrame,
    observations_df: pd.DataFrame,
) -> None:
    trace_options = traces_df.sort_values("timestamp")["id"].tolist()
    trace_id = st.selectbox(
        "Trace",
        options=trace_options,
        format_func=lambda value: trace_label(traces_df, value),
        index=0,
    )

    active_trace = traces_df[traces_df["id"] == trace_id].iloc[0].to_dict()
    active_observations = observations_df[observations_df["trace_id"] == trace_id].sort_values("timestamp")

    st.markdown(
        f"""
        <div class="trace-card">
          <div>
            <span class="badge">trace</span>
            <strong>{escape_html(str(active_trace["name"]))}</strong>
          </div>
          <div class="muted">{format_dt(active_trace["timestamp"])} · {active_trace["latency_s"]:.2f}s · ${active_trace["cost"]:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for observation in active_observations.to_dict("records"):
        render_observation(observation)

    raw_left, raw_right = st.columns(2)
    with raw_left:
        with st.expander("Raw trace JSON"):
            st.json(active_trace["raw"])
    with raw_right:
        with st.expander("Raw observations JSON"):
            st.json(active_observations["raw"].tolist())


def render_observation(observation: dict[str, Any]) -> None:
    obs_type = observation["type"]
    badge_color = color_map().get(obs_type, "#9ca3af")
    detail = []
    if observation["model"]:
        detail.append(observation["model"])
    if observation["tokens"]:
        detail.append(f"{observation['tokens']:,} tokens")
    if observation["cost"]:
        detail.append(f"${observation['cost']:.5f}")
    detail.append(f"{observation['latency_s']:.2f}s")

    st.markdown(
        f"""
        <div class="step-row">
          <div class="rail" style="background:{badge_color}"></div>
          <div class="step-body">
            <div class="step-heading">
              <span class="badge" style="border-color:{badge_color};color:{badge_color}">{obs_type}</span>
              <strong>{escape_html(str(observation["name"]))}</strong>
              <span class="muted">{format_dt(observation["timestamp"])}</span>
            </div>
            <div class="muted">{escape_html(" · ".join(detail))}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def trace_label(traces_df: pd.DataFrame, trace_id: str) -> str:
    row = traces_df[traces_df["id"] == trace_id].iloc[0]
    name = str(row["name"])
    return name if len(name) <= 28 else f"{name[:25]}..."


def extract_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("data", "items", "sessions", "traces", "observations"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    if all(isinstance(value, dict) for value in payload.values()):
        return [payload]
    return []


def extract_next_page(payload: dict[str, Any]) -> int | None:
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    page = numeric(meta.get("page") or payload.get("page"))
    total_pages = numeric(meta.get("totalPages") or payload.get("totalPages"))
    next_page = meta.get("nextPage") or payload.get("nextPage")
    if next_page:
        return int(next_page)
    if total_pages and page and page < total_pages:
        return int(page + 1)
    return None


def extract_cursor(payload: dict[str, Any]) -> str | None:
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    cursor = meta.get("nextCursor") or payload.get("nextCursor")
    return str(cursor) if cursor else None


def first_value(source: dict[str, Any], *paths: str) -> Any:
    for path in paths:
        current: Any = source
        for part in path.split("."):
            if not isinstance(current, dict) or part not in current:
                current = None
                break
            current = current[part]
        if current not in (None, ""):
            return current
    return None


def extract_messages(input_value: Any, output_value: Any) -> list[dict[str, str]]:
    messages = parse_messages(input_value, "user")
    messages.extend(parse_messages(output_value, "assistant"))
    return messages


def parse_messages(value: Any, default_role: str) -> list[dict[str, str]]:
    if value is None or value == "" or value == {} or value == []:
        return []

    if isinstance(value, str):
        return [{"role": default_role, "content": value}]

    if isinstance(value, list):
        messages: list[dict[str, str]] = []
        for item in value:
            messages.extend(parse_messages(item, default_role))
        return messages

    if isinstance(value, dict):
        if isinstance(value.get("messages"), list):
            return parse_messages(value["messages"], default_role)

        if isinstance(value.get("choices"), list):
            messages = []
            for choice in value["choices"]:
                if isinstance(choice, dict) and isinstance(choice.get("message"), dict):
                    messages.extend(parse_messages(choice["message"], "assistant"))
            if messages:
                return messages

        content = value.get("content", value.get("text"))
        if content is None:
            content = json.dumps(value, ensure_ascii=False, indent=2)
        role = value.get("role") or default_role
        return [{"role": str(role), "content": stringify_content(content)}]

    return [{"role": default_role, "content": str(value)}]


def stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("content") or json.dumps(part, ensure_ascii=False)))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or json.dumps(content, ensure_ascii=False, indent=2))
    return str(content)


def parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000 if value > 10_000_000_000 else value, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def numeric(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return 0.0
    return 0.0


def classify_observation(obs_type: str, item: dict[str, Any]) -> str:
    name = str(first_value(item, "name") or "").lower()
    raw_type = obs_type.lower()
    if raw_type in {"generation", "llm"} or first_value(item, "model", "providedModelName"):
        return "model"
    if "tool" in raw_type or "tool" in name or first_value(item, "metadata.toolName", "metadata.tool"):
        return "tool"
    if raw_type == "event":
        return "event"
    if raw_type == "span":
        return "span"
    return "other"


def color_map() -> dict[str, str]:
    return {
        "model": "#64d2ff",
        "tool": "#7dd87d",
        "span": "#b39ddb",
        "event": "#ffb86b",
        "other": "#a3a3a3",
    }


def style_fig(fig: go.Figure, height: int) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 12, "r": 12, "t": 8, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d7dee8", "family": "Inter, ui-sans-serif, system-ui"},
        legend={"orientation": "h", "y": -0.18},
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.12)")


def format_dt(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, datetime):
        return value.strftime("%b %d, %H:%M")
    return "unknown time"


def escape_html(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
          --bg: #0f1419;
          --panel: #151c24;
          --panel-2: #1d2732;
          --text: #e7edf5;
          --muted: #95a3b4;
        }
        .stApp {
          background:
            radial-gradient(circle at 10% 10%, rgba(100, 210, 255, .11), transparent 28rem),
            linear-gradient(135deg, #0f1419 0%, #12171e 48%, #17181d 100%);
          color: var(--text);
        }
        h1 {
          font-size: 2.2rem !important;
          letter-spacing: 0;
        }
        h2, h3 {
          letter-spacing: 0;
        }
        [data-testid="stMetric"] {
          background: rgba(21, 28, 36, .86);
          border: 1px solid rgba(255, 255, 255, .08);
          border-radius: 8px;
          padding: 14px 16px;
        }
        .trace-card, .step-row {
          background: rgba(21, 28, 36, .82);
          border: 1px solid rgba(255, 255, 255, .08);
          border-radius: 8px;
          margin: 10px 0;
          padding: 14px 16px;
        }
        .trace-card {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
        }
        .step-row {
          display: grid;
          grid-template-columns: 5px minmax(0, 1fr);
          gap: 14px;
          padding-left: 0;
        }
        .rail {
          border-radius: 8px 0 0 8px;
        }
        .step-body {
          min-width: 0;
        }
        .step-heading {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 10px;
          margin-bottom: 6px;
        }
        .badge {
          border: 1px solid rgba(255,255,255,.22);
          border-radius: 999px;
          color: #dce7f5;
          display: inline-block;
          font-size: .72rem;
          font-weight: 700;
          letter-spacing: .04em;
          padding: 2px 8px;
          text-transform: uppercase;
        }
        .muted {
          color: var(--muted);
          font-size: .88rem;
        }
        div[data-testid="stPlotlyChart"] {
          background: rgba(21, 28, 36, .55);
          border: 1px solid rgba(255,255,255,.06);
          border-radius: 8px;
          padding: 10px;
        }
        .turn-label {
          color: var(--muted);
          font-size: .76rem;
          font-weight: 700;
          letter-spacing: .05em;
          text-transform: uppercase;
          margin: 18px 0 4px;
        }
        .chat-row {
          display: flex;
          margin: 6px 0;
        }
        .chat-row.user {
          justify-content: flex-end;
        }
        .chat-row.assistant, .chat-row.system {
          justify-content: flex-start;
        }
        .chat-bubble {
          border: 1px solid rgba(255,255,255,.08);
          border-radius: 14px;
          max-width: 78%;
          padding: 10px 14px;
        }
        .chat-bubble.user {
          background: rgba(100, 210, 255, .14);
          border-color: rgba(100, 210, 255, .35);
          border-bottom-right-radius: 4px;
        }
        .chat-bubble.assistant {
          background: rgba(21, 28, 36, .92);
          border-bottom-left-radius: 4px;
        }
        .chat-bubble.system {
          background: rgba(179, 157, 219, .12);
          border-color: rgba(179, 157, 219, .3);
        }
        .chat-role {
          color: var(--muted);
          font-size: .68rem;
          font-weight: 700;
          letter-spacing: .06em;
          text-transform: uppercase;
          margin-bottom: 4px;
        }
        .chat-content {
          color: var(--text);
          font-size: .92rem;
          line-height: 1.5;
          white-space: pre-wrap;
          word-break: break-word;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def demo_payload() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    now = datetime.now(timezone.utc).replace(microsecond=0)
    sessions = [
        {
            "id": "sess-onboarding",
            "name": "Onboarding setup",
            "userId": "maya@example.com",
            "createdAt": (now - timedelta(hours=4)).isoformat(),
        },
        {
            "id": "sess-analytics",
            "name": "Revenue analytics",
            "userId": "liam@example.com",
            "createdAt": (now - timedelta(days=1, hours=2)).isoformat(),
        },
        {
            "id": "sess-support",
            "name": "Support escalation",
            "userId": "nora@example.com",
            "createdAt": (now - timedelta(days=2, hours=5)).isoformat(),
        },
    ]
    traces = [
        demo_trace(
            "tr-onboard-1", "sess-onboarding", "Collect requirements", now - timedelta(hours=4), 2.4, 0.0062, 2480,
            "Hi, I'd like to set up the analytics dashboard for my team.",
            "Happy to help! How many people are on the team, and which areas do they work in?",
        ),
        demo_trace(
            "tr-onboard-2", "sess-onboarding", "Generate setup checklist", now - timedelta(hours=3, minutes=54), 4.9, 0.0191, 7120,
            "We're 12 people, mostly marketing with a couple of analysts.",
            "Great. I've created your workspace and emailed a setup checklist: 1) invite the 12 members, "
            "2) connect your data source, 3) pick the marketing dashboard template. Want me to pre-fill the invites?",
        ),
        demo_trace(
            "tr-analytics-1", "sess-analytics", "Query monthly revenue", now - timedelta(days=1, hours=2), 6.1, 0.0142, 5311,
            "What was our revenue last month and how does it compare to the month before?",
            "Last month's revenue was $128,400, up 9.2% from $117,600 the previous month. The growth was driven "
            "mostly by the enterprise tier. Want a chart of the trend?",
        ),
        demo_trace(
            "tr-support-1", "sess-support", "Classify issue", now - timedelta(days=2, hours=5), 1.8, 0.0035, 1203,
            "I was charged twice for my subscription this month and need a refund.",
            "I'm sorry about that. I can see two charges on your account — let me check the details and sort out a refund.",
        ),
        demo_trace(
            "tr-support-2", "sess-support", "Draft resolution", now - timedelta(days=2, hours=4, minutes=52), 7.2, 0.0222, 8500,
            "Yes please, the duplicate charge was on the 3rd.",
            "Confirmed the duplicate charge from the 3rd. I've issued a refund of $49.00 (3-5 business days) and "
            "escalated the billing glitch to our team so it doesn't recur. Anything else I can help with?",
        ),
    ]
    observations = [
        demo_obs("obs-1", "tr-onboard-1", "system prompt", "SPAN", now - timedelta(hours=4), 0.08),
        demo_obs("obs-2", "tr-onboard-1", "requirements extraction", "GENERATION", now - timedelta(hours=4, seconds=-1), 1.6, "gpt-4.1-mini", 1580, 0.0041),
        demo_obs(
            "obs-3", "tr-onboard-1", "crm_lookup", "TOOL", now - timedelta(hours=4, seconds=-2), 0.42,
            tool_input={"email": "maya@example.com"},
            tool_output={"account": "acme-co", "plan": "team", "seats": 12},
        ),
        demo_obs("obs-4", "tr-onboard-2", "plan generation", "GENERATION", now - timedelta(hours=3, minutes=54), 3.9, "claude-3-5-sonnet", 6120, 0.0168),
        demo_obs(
            "obs-5", "tr-onboard-2", "send_email", "TOOL", now - timedelta(hours=3, minutes=53), 0.74,
            tool_input={"to": "maya@example.com", "subject": "Your setup checklist"},
            tool_output={"status": "sent", "messageId": "msg_8841"},
        ),
        demo_obs(
            "obs-6", "tr-analytics-1", "sql_query", "TOOL", now - timedelta(days=1, hours=2), 2.8,
            tool_input={"sql": "SELECT month, SUM(amount) FROM revenue GROUP BY month ORDER BY month DESC LIMIT 2"},
            tool_output=[{"month": "2026-05", "total": 128400}, {"month": "2026-04", "total": 117600}],
        ),
        demo_obs("obs-7", "tr-analytics-1", "chart reasoning", "GENERATION", now - timedelta(days=1, hours=1, minutes=59), 2.5, "gpt-4.1", 5110, 0.0137),
        demo_obs("obs-8", "tr-support-1", "intent classifier", "GENERATION", now - timedelta(days=2, hours=5), 1.2, "gpt-4.1-mini", 1203, 0.0035),
        demo_obs(
            "obs-9", "tr-support-2", "knowledge_search", "TOOL", now - timedelta(days=2, hours=4, minutes=52), 1.1,
            tool_input={"query": "duplicate charge refund policy"},
            tool_output={"article": "kb-204", "title": "Refunding duplicate charges"},
        ),
        demo_obs("obs-10", "tr-support-2", "resolution draft", "GENERATION", now - timedelta(days=2, hours=4, minutes=51), 5.6, "claude-3-5-sonnet", 8500, 0.0222),
        demo_obs("obs-11", "tr-support-2", "handoff event", "EVENT", now - timedelta(days=2, hours=4, minutes=50), 0.01),
    ]
    return sessions, traces, observations


def demo_trace(
    trace_id: str,
    session_id: str,
    name: str,
    timestamp: datetime,
    latency: float,
    cost: float,
    tokens: int,
    user_message: str = "",
    assistant_message: str = "",
) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "id": trace_id,
        "sessionId": session_id,
        "name": name,
        "timestamp": timestamp.isoformat(),
        "latency": latency,
        "totalCost": cost,
        "usage": {"total": tokens},
    }
    if user_message:
        trace["input"] = {"messages": [{"role": "user", "content": user_message}]}
    if assistant_message:
        trace["output"] = {"role": "assistant", "content": assistant_message}
    return trace


def demo_obs(
    observation_id: str,
    trace_id: str,
    name: str,
    obs_type: str,
    timestamp: datetime,
    latency: float,
    model: str = "",
    tokens: int = 0,
    cost: float = 0,
    tool_input: Any = None,
    tool_output: Any = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": observation_id,
        "traceId": trace_id,
        "name": name,
        "type": obs_type,
        "startTime": timestamp.isoformat(),
        "latency": latency,
        "usage": {"total": tokens},
        "totalCost": cost,
    }
    if model:
        item["model"] = model
    if obs_type == "TOOL":
        item["metadata"] = {"toolName": name}
    if tool_input is not None:
        item["input"] = tool_input
    if tool_output is not None:
        item["output"] = tool_output
    return item


if __name__ == "__main__":
    main()

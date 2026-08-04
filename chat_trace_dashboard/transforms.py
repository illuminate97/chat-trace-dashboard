from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any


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
        observation["session_id"] = trace_session_map.get(
            observation["trace_id"], observation.get("session_id", "")
        )

    return {"sessions": sessions, "traces": traces, "observations": observations}


def normalize_session(item: dict[str, Any]) -> dict[str, Any]:
    session_id = str(first_value(item, "id", "sessionId", "session_id") or "unknown-session")
    return {
        "id": session_id,
        "name": str(first_value(item, "name", "userId", "user_id") or session_id),
        "created_at": parse_time(
            first_value(
                item, "createdAt", "created_at", "startedAt", "started_at",
                "startTime", "start_time", "timestamp", "updatedAt", "updated_at",
            )
        ),
        "user_id": str(first_value(item, "userId", "user_id") or "unknown"),
        "project_id": str(first_value(item, "projectId", "project_id") or ""),
        "environment": str(first_value(item, "environment") or "default"),
        "raw": item,
    }


def normalize_trace(item: dict[str, Any]) -> dict[str, Any]:
    trace_id = str(first_value(item, "id", "traceId", "trace_id") or "unknown-trace")
    start_time = parse_time(first_value(item, "timestamp", "createdAt", "created_at", "startTime", "start_time"))
    end_time = parse_time(first_value(item, "endTime", "end_time", "updatedAt", "updated_at"))
    latency = numeric(first_value(item, "latency", "duration"))
    if latency == 0 and start_time and end_time:
        latency = max((end_time - start_time).total_seconds(), 0)

    return {
        "id": trace_id,
        "session_id": str(first_value(item, "sessionId", "session_id") or ""),
        "project_id": str(first_value(item, "projectId", "project_id") or ""),
        "name": str(first_value(item, "name", "metadata.intent") or "Chat turn"),
        "timestamp": start_time,
        "latency_s": latency,
        "level": str(first_value(item, "level", "status") or "DEFAULT"),
        "cost": numeric(first_value(item, "totalCost", "costDetails.total", "calculatedTotalCost")),
        "tokens": int(numeric(first_value(item, "usage.total", "usageDetails.total", "totalTokens"))),
        "input": first_value(item, "input"),
        "output": first_value(item, "output"),
        "metadata": first_value(item, "metadata") or {},
        "tags": first_value(item, "tags") or [],
        "release": str(first_value(item, "release") or ""),
        "version": first_value(item, "version"),
        "user_id": str(first_value(item, "userId", "user_id") or ""),
        "environment": str(first_value(item, "environment") or "default"),
        "public": bool(first_value(item, "public") or False),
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

    total_tokens = numeric(first_value(item, "usage.total", "usageDetails.total", "totalTokens"))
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
        "level": str(first_value(item, "level", "status") or "DEFAULT"),
        "status_message": str(first_value(item, "statusMessage", "status_message") or ""),
        "cost": numeric(first_value(item, "totalCost", "calculatedTotalCost", "costDetails.total")),
        "tokens": int(total_tokens),
        "input_tokens": int(numeric(first_value(item, "usage.input", "usageDetails.input", "promptTokens"))),
        "output_tokens": int(numeric(first_value(item, "usage.output", "usageDetails.output", "completionTokens"))),
        "time_to_first_token_s": numeric(first_value(item, "timeToFirstToken", "time_to_first_token")),
        "model_parameters": first_value(item, "modelParameters", "model_parameters") or {},
        "prompt_name": str(first_value(item, "promptName", "prompt_name") or ""),
        "prompt_version": first_value(item, "promptVersion", "prompt_version"),
        "environment": str(first_value(item, "environment") or "default"),
        "input": first_value(item, "input"),
        "output": first_value(item, "output"),
        "raw": item,
    }


VISIBLE_ROLES = {"user", "human", "assistant", "tool", "function"}

def extract_messages(input_value: Any, output_value: Any) -> list[dict[str, Any]]:
    messages = parse_messages(input_value, "user")
    output_messages = parse_messages(output_value, "assistant")
    if messages and output_messages and _same_assistant_message(messages[-1], output_messages[-1]): output_messages.pop()
    return filter_visible_messages(messages + output_messages)

def select_latest_trace(traces: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not traces: return None
    timestamped = [trace for trace in traces if trace.get("timestamp") is not None]
    return max(timestamped, key=lambda trace: trace["timestamp"]) if timestamped else traces[-1]

def filter_visible_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [message for message in messages if str(message.get("role", "")).lower() in VISIBLE_ROLES]

def _same_assistant_message(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return (str(left.get("role", "")).lower() == "assistant" and str(right.get("role", "")).lower() == "assistant" and stringify_content(left.get("content", "")).strip() == stringify_content(right.get("content", "")).strip())

def tool_display_data(message: dict[str, Any]) -> tuple[str, Any]:
    name = str(message.get("name") or message.get("tool_name") or "Tool")
    content = message.get("content", "")
    if isinstance(content, str):
        try: return name, json.loads(content)
        except (TypeError, ValueError): pass
    return name, content


def parse_messages(value: Any, default_role: str) -> list[dict[str, Any]]:
    if value in (None, "", {}, []):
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
        message = {"role": str(value.get("role") or default_role), "content": stringify_content(content)}
        if value.get("name"): message["name"] = str(value["name"])
        return [message]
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
    if isinstance(value, (bool, int, float)):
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
    if raw_type in {"agent", "chain", "retriever", "evaluator", "embedding", "guardrail"}:
        return raw_type
    return "other"

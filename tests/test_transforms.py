from datetime import datetime, timezone

from chat_trace_dashboard.transforms import (
    extract_messages,
    normalize_observation,
    normalize_payload,
    normalize_session,
    normalize_trace,
    parse_messages,
)


def test_normalize_session_accepts_snake_case_sdk_timestamp() -> None:
    session = normalize_session({"id": "session-1", "created_at": "2026-07-28T08:00:00Z"})
    assert session["created_at"] == datetime(2026, 7, 28, 8, tzinfo=timezone.utc)


def test_normalize_trace_does_not_use_payload_as_its_name() -> None:
    trace = normalize_trace({"id": "trace-1", "input": {"question": "Hello"}})
    assert trace["name"] == "Chat turn"


def test_normalize_payload_links_observation_to_trace_session() -> None:
    payload = normalize_payload(
        [{"id": "session-1", "createdAt": "2026-07-28T08:00:00Z"}],
        [{"id": "trace-1", "sessionId": "session-1"}],
        [{"id": "observation-1", "traceId": "trace-1", "type": "SPAN"}],
    )
    assert payload["observations"][0]["session_id"] == "session-1"


def test_normalize_trace_uses_alternate_fields_and_computes_latency() -> None:
    trace = normalize_trace(
        {
            "trace_id": "trace-1",
            "session_id": "session-1",
            "project_id": "project-1",
            "startTime": "2026-07-28T08:00:00Z",
            "endTime": "2026-07-28T08:00:02.500Z",
            "usageDetails": {"total": 42},
            "costDetails": {"total": "0.012"},
        }
    )
    assert trace["timestamp"] == datetime(2026, 7, 28, 8, tzinfo=timezone.utc)
    assert trace["latency_s"] == 2.5
    assert trace["project_id"] == "project-1"
    assert trace["tokens"] == 42
    assert trace["cost"] == 0.012


def test_normalize_observation_classifies_models_and_tools() -> None:
    model = normalize_observation({"id": "model-1", "type": "GENERATION", "model": "gpt-test"})
    tool = normalize_observation(
        {"id": "tool-1", "type": "SPAN", "metadata": {"toolName": "search"}}
    )
    assert model["type"] == "model"
    assert tool["type"] == "tool"


def test_normalize_observation_preserves_agent_details() -> None:
    observation = normalize_observation(
        {
            "id": "agent-1",
            "type": "AGENT",
            "modelParameters": {"temperature": 0},
            "usageDetails": {"input": 12, "output": 3, "total": 15},
            "timeToFirstToken": 0.4,
            "statusMessage": "complete",
        }
    )

    assert observation["type"] == "agent"
    assert observation["input_tokens"] == 12
    assert observation["output_tokens"] == 3
    assert observation["time_to_first_token_s"] == 0.4
    assert observation["model_parameters"] == {"temperature": 0}
    assert observation["status_message"] == "complete"


def test_extract_messages_combines_input_and_output() -> None:
    messages = extract_messages(
        {"messages": [{"role": "user", "content": "Hello"}]},
        {"role": "assistant", "content": "Hi"},
    )
    assert messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]


def test_parse_messages_handles_openai_choices_and_multimodal_text() -> None:
    messages = parse_messages(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "First"},
                            {"type": "text", "text": "Second"},
                        ],
                    }
                }
            ]
        },
        "assistant",
    )
    assert messages == [{"role": "assistant", "content": "First\nSecond"}]


def test_parse_messages_preserves_unknown_json() -> None:
    messages = parse_messages({"answer": 42}, "assistant")
    assert messages[0]["role"] == "assistant"
    assert '"answer": 42' in messages[0]["content"]

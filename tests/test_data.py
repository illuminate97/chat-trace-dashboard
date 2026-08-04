from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from chat_trace_dashboard import data
from chat_trace_dashboard.data import LangfuseApiError


class ApiException(Exception):
    def __init__(self, status_code=None, message=""):
        super().__init__(message)
        self.status_code = status_code


class Model:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self, **kwargs):
        return self.payload


@pytest.fixture(autouse=True)
def configured(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    data.clear_data_cache()
    yield
    data.clear_data_cache()


def test_list_sessions_uses_sdk_and_paginates(monkeypatch):
    client = Mock()
    client.api.sessions.list.side_effect = [
        SimpleNamespace(
            data=[Model({"id": "session-2", "createdAt": "2026-07-02T10:00:00Z"})],
            meta=SimpleNamespace(total_pages=2),
        ),
        SimpleNamespace(
            data=[Model({"id": "session-1", "createdAt": "2026-07-01T10:00:00Z"})],
            meta=SimpleNamespace(total_pages=2),
        ),
    ]
    monkeypatch.setattr(data, "get_client", lambda: client)

    sessions = data.list_sessions()

    assert [item["id"] for item in sessions] == ["session-2", "session-1"]
    assert client.api.sessions.list.call_args_list[0].kwargs == {
        "page": 1,
        "limit": data.PAGE_SIZE,
    }
    assert client.api.sessions.list.call_count == 2


def test_get_session_returns_embedded_chat_turns(monkeypatch):
    client = Mock()
    client.api.sessions.get.return_value = Model(
        {
            "id": "session-1",
            "environment": "default",
            "traces": [
                {
                    "id": "trace-1",
                    "sessionId": "session-1",
                    "input": "Hello",
                    "output": "Hi",
                }
            ],
        }
    )
    monkeypatch.setattr(data, "get_client", lambda: client)

    session = data.get_session("session-1")

    assert session["traces"][0]["input"] == "Hello"
    assert session["traces"][0]["output"] == "Hi"
    client.api.sessions.get.assert_called_once_with("session-1")


def test_get_trace_returns_full_observations_and_scores(monkeypatch):
    client = Mock()
    client.api.trace.get.return_value = Model(
        {
            "id": "trace-1",
            "sessionId": "session-1",
            "input": "Question",
            "output": "Answer",
            "latency": 1.25,
            "totalCost": 0.004,
            "htmlPath": "/project/project-1/traces/trace-1",
            "scores": [{"id": "score-1", "name": "helpful", "value": 1}],
            "observations": [
                {
                    "id": "generation-1",
                    "traceId": "trace-1",
                    "type": "GENERATION",
                    "model": "gpt-test",
                    "usageDetails": {"total": 12},
                }
            ],
        }
    )
    monkeypatch.setattr(data, "get_client", lambda: client)

    trace = data.get_trace("trace-1")

    assert trace["cost"] == 0.004
    assert trace["html_path"] == "/project/project-1/traces/trace-1"
    assert trace["scores"][0]["name"] == "helpful"
    assert trace["observations"][0]["type"] == "model"
    assert trace["observations"][0]["tokens"] == 12
    client.api.trace.get.assert_called_once_with("trace-1")


def test_langfuse_trace_url_joins_host_and_html_path(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    trace_url = data.langfuse_trace_url(
        {"html_path": "/project/project-1/traces/trace-1"}
    )

    assert trace_url == "https://cloud.langfuse.com/project/project-1/traces/trace-1"


def test_langfuse_trace_url_defaults_to_cloud_host(monkeypatch):
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)

    trace_url = data.langfuse_trace_url(
        {"html_path": "/project/project-1/traces/trace-1"}
    )

    assert trace_url == "https://cloud.langfuse.com/project/project-1/traces/trace-1"


def test_langfuse_trace_url_keeps_absolute_html_path(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    trace_url = data.langfuse_trace_url(
        {"html_path": "https://self-hosted.example.com/project/project-1/traces/trace-1"}
    )

    assert trace_url == "https://self-hosted.example.com/project/project-1/traces/trace-1"


def test_langfuse_trace_url_falls_back_to_project_and_trace_id(monkeypatch):
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    trace_url = data.langfuse_trace_url(
        {"id": "trace-1", "project_id": "project-1", "html_path": ""}
    )

    assert trace_url == "https://cloud.langfuse.com/project/project-1/traces/trace-1"


def test_prompt_create_uses_typed_sdk_request(monkeypatch):
    client = Mock()
    client.api.prompts.create.return_value = Model(
        {
            "name": "starter/hello",
            "version": 1,
            "prompt": [{"role": "user", "content": "Hello"}],
        }
    )
    monkeypatch.setattr(data, "get_client", lambda: client)

    result = data.create_chat_prompt("starter/hello", "Hello")

    request = client.api.prompts.create.call_args.kwargs["request"]
    assert request.name == "starter/hello"
    assert request.prompt[0].content == "Hello"
    assert result["label"] == "hello"


def test_list_starter_prompts_includes_configured_bot_profile_prefixes(monkeypatch):
    client = Mock()
    client.api.prompts.list.return_value = SimpleNamespace(
        data=[
            Model({"name": "starter/hello", "prompt": []}),
            Model({"name": "mubof-welcome-starters-psp", "prompt": []}),
            Model({"name": "mubof-welcome-starters-mucki", "prompt": []}),
            Model({"name": "mubof-welcome-starters-kiform", "prompt": []}),
            Model({"name": "mubof-welcome-starters-kifor", "prompt": []}),
            Model({"name": "unrelated/hello", "prompt": []}),
        ],
        meta=SimpleNamespace(total_pages=1),
    )
    monkeypatch.setattr(data, "get_client", lambda: client)

    prompts = data.list_starter_prompts()

    assert [item["name"] for item in prompts] == [
        "starter/hello",
        "mubof-welcome-starters-psp",
        "mubof-welcome-starters-mucki",
        "mubof-welcome-starters-kiform",
        "mubof-welcome-starters-kifor",
    ]
    assert [item["label"] for item in prompts] == [
        "hello", "psp", "mucki", "kiform", "kifor"
    ]


def test_list_starter_prompts_can_filter_to_one_prefix(monkeypatch):
    client = Mock()
    client.api.prompts.list.return_value = SimpleNamespace(
        data=[
            Model({"name": "mubof-welcome-starters-psp", "prompt": []}),
            Model({"name": "mubof-welcome-starters-mucki", "prompt": []}),
        ],
        meta=SimpleNamespace(total_pages=1),
    )
    monkeypatch.setattr(data, "get_client", lambda: client)

    prompts = data.list_starter_prompts("mubof-welcome-starters-")

    assert [item["name"] for item in prompts] == [
        "mubof-welcome-starters-psp",
        "mubof-welcome-starters-mucki",
    ]


def test_starter_prompt_name_slugifies_label():
    assert data.starter_prompt_name(" Welcome message! ") == "starter/welcome-message"


def test_starter_prompt_name_uses_selected_prefix():
    assert data.starter_prompt_name(" PSP ", "mubof-welcome-starters-") == "mubof-welcome-starters-psp"


def test_configured_starter_prompt_prefixes_accepts_environment_override(monkeypatch):
    monkeypatch.setenv("STARTER_PROMPT_PREFIXES", "custom-a-, custom-b/")

    assert data.configured_starter_prompt_prefixes() == ["custom-a-", "custom-b/"]


def test_friendly_error_distinguishes_forbidden_from_bad_keys():
    friendly = data._friendly_error(ApiException(403, "Forbidden"))

    assert "denied access" in str(friendly)


def test_missing_environment_configuration_is_friendly(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    data.clear_data_cache()

    with pytest.raises(LangfuseApiError, match="not configured"):
        data.list_sessions()

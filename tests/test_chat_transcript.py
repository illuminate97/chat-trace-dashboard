from datetime import datetime, timezone

from chat_trace_dashboard.transforms import extract_messages, select_latest_trace, tool_display_data
from chat_trace_dashboard.views import observation_depths


def test_latest_trace_prefers_newest_valid_timestamp_and_falls_back_to_last():
    old = {"id": "old", "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc)}
    missing = {"id": "missing", "timestamp": None}
    new = {"id": "new", "timestamp": datetime(2026, 2, 1, tzinfo=timezone.utc)}
    assert select_latest_trace([old, missing, new])["id"] == "new"
    assert select_latest_trace([{"id": "a"}, {"id": "b"}])["id"] == "b"


def test_transcript_filters_internal_roles_and_deduplicates_final_response():
    history = {"messages": [{"role": "system", "content": "hidden"}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]}
    assert extract_messages(history, {"role": "assistant", "content": "Hello"}) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]


def test_tool_display_parses_structured_content():
    assert tool_display_data({"role": "tool", "name": "search", "content": '{"hits": 2}'}) == ("search", {"hits": 2})


def test_observation_depths_follow_parents_and_stop_cycles():
    observations = [
        {"id": "root", "parent_id": ""},
        {"id": "child", "parent_id": "root"},
        {"id": "grandchild", "parent_id": "child"},
        {"id": "cycle-a", "parent_id": "cycle-b"},
        {"id": "cycle-b", "parent_id": "cycle-a"},
    ]
    depths = observation_depths(observations)
    assert depths["root"] == 0
    assert depths["child"] == 1
    assert depths["grandchild"] == 2
    assert depths["cycle-a"] == 1

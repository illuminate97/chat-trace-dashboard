# Conversation View (Speech Bubbles)

## Goal

Add a per-chat view that reconstructs a Langfuse session as the end user saw it:
user and assistant turns rendered as speech bubbles, with expandable per-turn
metadata (which tools the agent called, model calls, tokens, cost, latency).

This sits alongside the existing developer-oriented execution timeline. The
timeline answers "what ran"; the conversation answers "what was said".

## Where the conversation data comes from

Langfuse has no dedicated "conversation API". The message content lives in the
`input` / `output` fields of traces and observations, served by the same public
API on Langfuse Cloud and self-hosted instances:

- `GET /api/public/traces?sessionId=...` — list traces (turns). Includes
  `input`/`output`, though some versions truncate them on the list endpoint.
- `GET /api/public/observations?traceId=...&fields=...,io` — per-step `input`/
  `output`. Generation observations carry the prompt/response; tool
  observations carry the call args/result.

Strategy for robustness across self-hosted versions:

1. Primary source: trace-level `input` (user message / message list) and
   `output` (assistant reply).
2. Fallback: if the trace has no usable `input`/`output`, reconstruct messages
   from the `model` observations of that trace (their `input`/`output`).
3. Per-turn metadata (tools + model calls) is derived from the observations we
   already fetch.

To make the fallback work, the observations fetch now requests the `io` field.

## Message-shape handling

`input`/`output` in the wild take many shapes. The parser normalizes all of:

- plain string -> single message with a default role
- `{"messages": [{role, content}, ...]}` (chat-completions input)
- bare list of `{role, content}` dicts
- `{"role", "content"}` single message
- OpenAI response shape `{"choices": [{"message": {...}}]}`
- multimodal `content` as a list of `{type: "text", text: ...}` parts
- anything else -> compact JSON string, so nothing is silently dropped

## Implementation steps

1. Capture content in the data model.
   - `normalize_trace`: keep `input` and `output`.
   - Observations already keep `input`/`output`; request `io` in the fetch so
     they are populated.

2. Add message extraction helpers.
   - `parse_messages(value, default_role)` -> list of `{role, content}`.
   - `stringify_content(content)` -> flatten multimodal/list/dict content.
   - `extract_messages(input, output)` -> ordered messages for one turn.

3. Render the conversation.
   - `render_conversation(traces_df, observations_df)`: iterate traces in time
     order; each trace is a turn. Render user/system/assistant bubbles
     (user right-aligned, assistant/system left-aligned).
   - `render_turn_meta(trace, trace_obs)`: an expander under each turn listing
     model calls (model, tokens, cost, latency) and tool calls (name, latency,
     and args/result when available).

4. Wire into the UI.
   - `render_session_detail` becomes two tabs: "Conversation" and
     "Execution timeline" (the existing trace/timeline/raw-JSON view, moved to
     `render_execution_timeline`).
   - Add chat-bubble CSS to `inject_css`.

5. Demo + test.
   - Enrich demo traces with realistic `input`/`output` message pairs and tool
     observations with `input`/`output`, so the conversation view is populated
     without credentials.
   - Verify with `python -m py_compile main.py` and a local Streamlit run.
   - For a real self-hosted instance: disable demo data, fetch a session, and
     confirm bubbles + tool metadata render from live `input`/`output`.

## Out of scope

- Streaming/token-level replay.
- Editing or re-running turns.
- Attachments/image rendering beyond extracting their text parts.

# Langfuse Chat Insights POC

## Goal

Build a small Streamlit app that connects to a Langfuse instance, lists chat sessions, loads the traces and observations for a selected session, and turns them into visual insights.

## Constraints

- Keep the implementation simple enough for a hackathon POC.
- Use Langfuse public API Basic Auth with public key as username and secret key as password.
- Do not require credentials to explore the UI; include demo data as a fallback.
- Treat a Langfuse session as one chat.
- Treat each trace inside a session as a chat turn or related run.
- Treat observations/spans/generations as the detailed execution timeline, including model calls and tool calls.

## Implementation Steps

1. Update project dependencies.
   - Add Streamlit for the app shell.
   - Add Requests for Langfuse API calls.
   - Add Pandas and Plotly for charts and tabular transformations.

2. Create a Langfuse API client.
   - Normalize the host so both `https://cloud.langfuse.com` and full URLs work.
   - Use `GET /api/public/sessions` to load sessions.
   - Use `GET /api/public/traces?sessionId=...` to load traces for a session.
   - Use observation endpoints for each trace, trying the newer observations API shape first and accepting legacy response shapes.
   - Handle pagination defensively for common `data`, `items`, `meta`, `nextPage`, and `page` response styles.
   - Return friendly errors for invalid host, auth failure, missing keys, or API mismatch.

3. Model and normalize data.
   - Convert sessions, traces, and observations into flat dictionaries.
   - Extract timestamps, latency, cost, token usage, level/status, observation type, model, and parent/child relationships where present.
   - Infer display labels for traces and observations from names, IDs, models, and metadata.
   - Classify observations as model, tool, span, event, or other.

4. Build the dashboard layout.
   - Sidebar connection controls: host, public key, secret key, fetch button, demo data switch.
   - Session selector with searchable labels.
   - Top metric strip: sessions, traces, observations, model calls, tool calls, total cost, tokens, latency.
   - Charts:
     - Session activity over time.
     - Cost and token usage by model.
     - Observation type mix.
     - Trace latency distribution.
   - Selected chat detail:
     - Trace list.
     - Timeline of spans/generations/tool calls.
     - Expandable raw JSON for debugging.

5. Add visual polish.
   - Use a restrained dark dashboard theme.
   - Use compact cards, color-coded badges, and readable charts.
   - Keep interactions direct and avoid explanatory marketing text.

6. Add demo data.
   - Include several sessions, traces, model calls, tool calls, errors, and costs.
   - Make demo data representative enough that every visual has content.

7. Verify locally.
   - Run Python syntax checks.
   - Start Streamlit if dependencies are available.
   - Document how to run the app and which environment variables are supported.

## Environment Variables

- `LANGFUSE_HOST`
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`

## Open Risks

- Langfuse self-hosted instances may run older API versions, so endpoint compatibility needs real-instance validation.
- Observation API v2 availability can differ between Cloud and self-hosted versions.
- Session-to-chat mapping depends on the emitting application consistently setting `sessionId`.

# Chat Trace Dashboard

A Streamlit POC for exploring Langfuse chat sessions as visual trace dashboards.

## What It Shows

- All Langfuse sessions as chats.
- Traces for the selected chat.
- A **Conversation** view that reconstructs each session as speech bubbles
  (user vs. assistant), with a per-turn "Turn details" expander showing which
  tools the agent called (args/result), model calls, tokens, cost, and latency.
- An **Execution timeline** view of observations/spans/generations/tool calls.
- Cost, token, latency, model usage, and tool usage summaries.
- Demo data mode so the UI can be explored without Langfuse credentials.

## Demo run (no credentials)

The app ships with demo data, so you can explore every view — including the
Conversation speech bubbles — without connecting to Langfuse.

```bash
uv run streamlit run main.py
```

`Use demo data` is on by default. Open the **Selected Chat** section and switch
to the **Conversation** tab to see the rendered chat plus per-turn tool/model
metadata.

If you prefer pip over uv:

```bash
pip install -e .
streamlit run main.py
```

## Test against a self-hosted Langfuse instance

There is no dedicated "conversation API" in Langfuse — message content lives in
the `input`/`output` of traces and observations, served by the standard
`/api/public/...` endpoints. These are identical on Langfuse Cloud and
self-hosted, so the Conversation view works against a self-hosted instance with
no special configuration.

1. Provide your instance host and API keys, either via environment variables:

   ```bash
   export LANGFUSE_HOST="https://langfuse.your-company.internal"
   export LANGFUSE_PUBLIC_KEY="pk-lf-..."
   export LANGFUSE_SECRET_KEY="sk-lf-..."
   uv run streamlit run main.py
   ```

   ...or by typing them into the sidebar after launching.

2. In the sidebar, turn off `Use demo data` and click `Fetch sessions`.
3. Pick a session, then open the **Conversation** tab.

Notes for live data:

- The observations fetch requests the `io` field so message and tool-call
  content is populated.
- Some self-hosted versions truncate `input`/`output` on the trace *list*
  endpoint. When that happens the Conversation view falls back to
  reconstructing messages from each turn's model observations, so bubbles still
  render.
- If a session was logged without any message `input`/`output`, the
  Conversation tab shows a hint and the **Execution timeline** tab still works.
  The raw trace/observation JSON is available in the timeline tab's expanders
  for debugging shape mismatches.

## Notes

The app uses the Langfuse public API with Basic Auth (public key as username,
secret key as password). It expects each chat to be represented by a Langfuse
session and fetches traces plus observations for that session.

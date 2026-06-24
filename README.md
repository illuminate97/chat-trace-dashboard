# Chat Trace Dashboard

A Streamlit POC for exploring Langfuse chat sessions as visual trace dashboards.

## What It Shows

- All Langfuse sessions as chats.
- Traces for the selected chat.
- Observations/spans/generations/tool calls as an execution timeline.
- Cost, token, latency, model usage, and tool usage summaries.
- Demo data mode so the UI can be explored without Langfuse credentials.

## Run

```bash
pip install -e .
streamlit run main.py
```

Or with environment variables:

```bash
export LANGFUSE_HOST="https://cloud.langfuse.com"
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
streamlit run main.py
```

In the sidebar, turn off `Use demo data` and click `Fetch sessions` to query Langfuse.

## Notes

The app uses the Langfuse public API with Basic Auth. It expects each chat to be represented by a Langfuse session and fetches traces plus observations for that session.

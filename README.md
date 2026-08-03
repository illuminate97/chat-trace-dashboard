# Chat Trace Dashboard

A structured Streamlit dashboard for exploring Langfuse chat sessions, usage,
and agent execution.

## What It Shows

- **Chats** as the default page, showing every session trace as a user/assistant chat turn.
- A dedicated internal **Trace Details** page for each turn, with a readable execution timeline and expandable technical data.
- An **Overview** with workspace activity and selected-chat metrics.
- Conversation, token, cost, model, tool, and latency insights.
- A **Chat Details** view with speech bubbles and per-turn metadata.
- An execution timeline with raw trace and observation JSON.
- A **Starter Prompts** page for creating and revising Langfuse chat prompts.

## Run Locally

Use Python 3.10 or newer:

```bash
uv sync
uv run streamlit run main.py
```

Use **Chats** for the canonical conversation, **Overview** for analytics, and the secondary execution tab for trace details.

If you prefer pip:

```bash
pip install -e .
streamlit run main.py
```

## Tests

```bash
uv run pytest
```

Tests cover normalization and message parsing without requiring Langfuse
credentials.

## Container Image

The app can be built as an OpenShift-compatible container image. The image runs
Streamlit on port `8501` and expects Langfuse configuration from runtime
environment variables, not from values baked into the image.

Build locally with Docker or Podman:

```bash
docker build -t chat-trace-dashboard:local .
docker run --rm -p 8501:8501 --env-file .env chat-trace-dashboard:local
```

In the internal GitLab mirror, `.gitlab-ci.yml` builds the image with Kaniko and
pushes it to capquay. Configure these GitLab CI/CD variables in the mirrored
project:

```text
CAPQUAY_REGISTRY=capquay.example.internal
CAPQUAY_IMAGE=capquay.example.internal/team/chat-trace-dashboard
CAPQUAY_USERNAME=<robot-or-service-account>
CAPQUAY_PASSWORD=<secret-token>
```

`CAPQUAY_PASSWORD` should be masked and protected. The pipeline publishes the
commit hash tag as `$CAPQUAY_IMAGE:$CI_COMMIT_SHA`; Git tag pipelines also push
`$CAPQUAY_IMAGE:$CI_COMMIT_TAG`.

The chatbot framework should deploy the capquay image into its OpenShift
namespace and inject `LANGFUSE_BASE_URL`, `LANGFUSE_PUBLIC_KEY`, and
`LANGFUSE_SECRET_KEY` from an OpenShift Secret. See
`deploy/openshift-deployment.example.yaml` for a minimal deployment and service
example.

## Connect to Langfuse

Provide connection details through environment variables or a local `.env` file. Copy `.env.example` to `.env` and set:

```dotenv
LANGFUSE_BASE_URL=https://langfuse.your-company.internal
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```

Then start the dashboard with `uv run streamlit run main.py`. Real `.env` files are ignored by Git, and existing process environment variables take precedence over values in `.env`.

When the environment variables are configured, the dashboard connects on startup. The sidebar shows the active host and provides a refresh action, but never accepts or displays API keys. The deprecated `LANGFUSE_HOST` variable remains accepted by the SDK for compatibility.

The app uses the Langfuse Python SDK's generated `api` namespace. It treats one
Langfuse session as one chat and each embedded trace as one chat turn. Sessions
are loaded with `api.sessions.list` and `api.sessions.get`; full trace details
are loaded with `api.trace.get` only when needed. Conversation content comes
from each trace's `input` and `output`. The trace page includes observations,
scores, usage, cost, metadata, and raw data returned by the SDK.

Starter prompts use the reserved `starter/<label>` naming convention. The PoC stores one `user` chat message. Creating or editing uses the Langfuse SDK; editing the same name creates an immutable new version and moves Langfuse's automatic `latest` label to it.

## Structure

The thin `main.py` entry point delegates to `chat_trace_dashboard/`, where data
access, transforms, application flow, and views are separated for easier reuse
in another repository.

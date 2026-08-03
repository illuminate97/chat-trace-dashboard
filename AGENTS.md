# Repository Guidelines

## Project Structure & Module Organization

The application uses a small package with focused responsibilities:

- `main.py` is the Streamlit entry point.
- `chat_trace_dashboard/application.py` coordinates state and navigation.
- `chat_trace_dashboard/data.py` contains Langfuse access and demo data.
- `chat_trace_dashboard/transforms.py` contains pure normalization and parsing.
- `chat_trace_dashboard/views.py` renders the dashboard and its styling.
- `tests/` contains pytest coverage for pure data behavior.

Keep requests, transforms, and Streamlit rendering separate. Avoid additional
abstraction layers unless they support a concrete integration need.

## Build, Test, and Development Commands

Use Python 3.10 or newer and prefer the committed `uv` lockfile:

```bash
uv sync
uv run streamlit run main.py
uv run pytest
```

`uv sync` installs locked dependencies. The Streamlit command launches demo
mode by default. There is no build step. When dependencies change, update both
`pyproject.toml` and `uv.lock`.

## Coding Style & Naming Conventions

Use four-space indentation, type hints on public helpers, `snake_case` for
functions and variables, `PascalCase` for classes, and `UPPER_SNAKE_CASE` for
constants. Prefer small functions with explicit return types. Group imports as
standard library, third-party, then local. No formatter or linter is currently
configured, so match the surrounding Python style.

## Testing Guidelines

Add focused pytest tests for new non-UI behavior under `tests/`, named
`test_<behavior>.py`. Never require real Langfuse credentials; use representative
fixtures or mocked responses. Run `uv run pytest`, then manually exercise the
Overview, Conversation, and Execution timeline views for UI changes.

## Commit & Pull Request Guidelines

Recent history uses short, imperative summaries, such as `Add conversation
speech-bubble view for chat sessions`. Keep commits focused on one outcome.

Pull requests should explain the change, list verification steps, and link
relevant files in `issues/`. Include screenshots or a recording for UI changes.
Call out configuration or dependency changes, and never commit API keys.

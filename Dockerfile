FROM python:3.12-slim

WORKDIR /app

ENV HOME=/tmp \
    PATH=/opt/chat-trace-dashboard-venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    UV_PROJECT_ENVIRONMENT=/opt/chat-trace-dashboard-venv

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev && \
    rm -rf /root/.cache/uv /tmp/uv-cache

COPY main.py ./
COPY chat_trace_dashboard ./chat_trace_dashboard

EXPOSE 8501

CMD ["streamlit", "run", "main.py", "--server.address=0.0.0.0", "--server.port=8501"]

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.13-slim-bookworm

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/model-cache/hf HF_HUB_DISABLE_TELEMETRY=1 RAGAS_DO_NOT_TRACK=true \
    GRADIO_ANALYTICS_ENABLED=false GRADIO_TEMP_DIR=/tmp/campus-gradio \
    PATH="/app/.venv/bin:$PATH"

RUN groupadd -g 10001 campus && useradd --no-log-init -u 10001 -g campus -m campus \
    && install -d -o campus -g campus /app /model-cache /model-cache/hf /model-cache/hf/hub
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra frontend --extra evaluation --extra openai
COPY src ./src
COPY alembic.ini ./
COPY migrations ./migrations
COPY data ./data
COPY frontend ./frontend
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable --extra frontend --extra evaluation --extra openai
USER campus
EXPOSE 8000 7860
CMD ["uvicorn", "campus_copilot.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--no-proxy-headers"]

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.3 /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    EMBEDDING_CACHE=/models \
    PATH=/app/.venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
RUN python -c "from digest.config import Settings, make_embedder; make_embedder(Settings(_env_file=None)).embed(['warmup'])"

EXPOSE 8000
CMD ["uvicorn", "--factory", "digest.api:create_app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

FROM python:3.12-slim

# uv only for the build; the runtime uses the venv directly.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first: cached until pyproject/uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src
RUN uv sync --frozen --no-dev
RUN uv run python -m spacy download en_core_web_sm fr_core_news_sm

RUN useradd -m appuser
USER appuser

# stdio MCP server: the client (e.g. Claude Desktop) spawns this container.
# Point OPENAI_BASE_URL at the host's LLM, e.g.
#   -e OPENAI_BASE_URL=http://host.docker.internal:9931/v1
ENTRYPOINT ["/app/.venv/bin/python", "-m", "src.server"]

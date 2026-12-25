# AgentCore Runtime needs linux/arm64 and port 8080. The platform is set at build time.
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project
COPY src ./src
COPY main.py ./
RUN uv sync --frozen --no-dev --all-extras
RUN useradd --create-home agent
USER agent
EXPOSE 8080
CMD ["python", "main.py"]

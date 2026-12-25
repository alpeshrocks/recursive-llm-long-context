# Runs the offline demo and the tests. The sandbox's operating-system layer is macOS
# sandbox-exec; inside Linux containers the REPL falls back to resource limits and the
# audit hook, and refuses model-written code unless an OS layer is present.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.16 /uv /usr/local/bin/
WORKDIR /app
ENV UV_LINK_MODE=copy PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock .python-version README.md ./
COPY src ./src
COPY tests ./tests
COPY results ./results
RUN uv sync --frozen
RUN useradd --create-home app && chown -R app /app
USER app
CMD ["/app/.venv/bin/rlmlab", "demo"]

# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------- builder
# Dependencies are resolved from uv.lock, never from a loose requirements file, so the image
# gets byte-identical versions to the ones the model was trained and tested with.
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, in their own layer: editing source code must not re-resolve or
# re-download anything.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Only then the project itself. README.md and LICENSE are required because `pyproject.toml`
# declares them as the package readme and license files, so the wheel build fails without them;
# they belong in this layer rather than the dependency layer above so that editing them does not
# force a dependency re-resolution.
COPY README.md LICENSE ./
COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------------------------------------------------------------------------- api
FROM python:3.12-slim AS api

# libgomp1 is LightGBM's OpenMP runtime; python:3.12-slim does not ship it and the import
# fails at start-up without it.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root from here on. The fixed uid is only the default: a bind-mounted logs/ directory keeps
# the host's ownership, so compose overrides the user with the host's uid (see DOCKER_UID).
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/artifacts/model \
    INCOME_MLOPS_CONFIG=/app/configs/config.yaml

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app src/ ./src/
COPY --chown=app:app configs/ ./configs/
# Produced by `make export`. The build fails here if the model has not been exported, which is
# the right moment to find out.
COPY --chown=app:app artifacts/model/ ./artifacts/model/

RUN mkdir -p /app/logs && chown app:app /app/logs

USER app
EXPOSE 8000

# No curl in the image: urllib is already there and keeps the surface smaller.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "income_mlops.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------- mlflow ui
# A separate target rather than a separate image: the tracking UI needs the training extra,
# which the API deliberately does not install.
FROM python:3.12-slim AS mlflow

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra training --no-install-project

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --create-home --shell /usr/sbin/nologin app \
    && chown -R app:app /app

USER app
EXPOSE 5000

CMD ["mlflow", "ui", "--backend-store-uri", "sqlite:///mlflow.db", \
     "--host", "0.0.0.0", "--port", "5000"]

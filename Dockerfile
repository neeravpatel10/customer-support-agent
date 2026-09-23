# ============================================================================
#  Dockerfile  -  Main app (api.py), the customer-facing FastAPI service
# ============================================================================
#
# Pattern: uv's own official multi-stage Docker guide
# (docs.astral.sh/uv/guides/integration/docker/), confirmed current
# 2026-09-21. Copy the
# `uv` binary from its own distroless image rather than pip-installing it;
# sync dependencies in a builder stage BEFORE copying app code, so editing
# api.py doesn't invalidate the (slow) dependency-install layer; copy only
# the finished .venv + source into a clean runtime stage - the builder
# stage's apt cache, uv cache, and pip metadata never reach the final image.
#
# Why NOT run.py or `uvicorn --reload` here (see run.py's own docstring for
# the full story): run.py's uvicorn.run(reload=True) is a workaround for a
# WINDOWS-only bug (psycopg's async mode can't use Windows' hardcoded
# ProactorEventLoop unless reached through --reload's use_subprocess path).
# Linux containers have no ProactorEventLoop at all - the bug this file
# works around doesn't exist here - and --reload is a dev-loop convenience
# that has no place in a production container regardless of OS. This CMD
# is the plain, direct, production shape: one process, no reload, no
# event-loop-policy workaround needed.
#
# Why billing_server.py is NOT started from here: see config.py's
# LAUNCH_BILLING_SUBPROCESS and api.py's own module docstring
# ("WHY billing_server.py IS ONLY SOMETIMES A SUBPROCESS") - a container
# has no business spawning a second, independently-deployed service as a
# child process. docker-compose.yml sets LAUNCH_BILLING_SUBPROCESS=false
# and BILLING_URL=http://billing:8901/mcp for this service; billing runs
# as its own separate container, built from Dockerfile.billing.

# ── Builder stage ───────────────────────────────────────────────────────────
FROM python:3.14-slim-trixie AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependency layer only - no app source yet, so `docker build` skips this
# entire (slow) layer on every rebuild that only touches api.py/graph.py/etc.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-editable

# App code layer - only the files api.py's import chain actually needs
# (db, auth, config, graph, hitl, tools, mcp_bridge, logger, prompts,
# state, rag/) - main.py/run.py/seed.py/setup.py/schema.sql/frontend are
# dev-only or one-off admin scripts, excluded via .dockerignore too.
COPY api.py auth.py config.py db.py graph.py hitl.py tools.py mcp_bridge.py logger.py prompts.py state.py ./
COPY rag ./rag

# ── Runtime stage - clean, no uv, no build tooling, no apt/uv caches ───────
FROM python:3.14-slim-trixie AS runtime

RUN groupadd --system app && useradd --system --gid app --no-create-home app

WORKDIR /app
COPY --from=builder --chown=app:app /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER app

EXPOSE 8000

# Plain, direct, production-shaped - no --reload (see docstring above).
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

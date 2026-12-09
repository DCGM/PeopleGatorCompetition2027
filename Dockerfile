# syntax=docker/dockerfile:1
# Runtime for the PeopleGator competition evaluator.
#
#   docker build -t peoplegator-eval .
#   docker run --rm -v "$PWD/data:/data" peoplegator-eval \
#       peoplegator-evaluate /data/gt /data/pred -m /data/public/metadata.jsonl -o /data/report.json
#
# No ENTRYPOINT: platforms such as Codabench run their own command in the image, so both
# `peoplegator-evaluate` and `python3` (with the package importable) are on PATH.

ARG PYTHON_VERSION=3.13

# ---- build: install the locked dependencies and the package into /opt/venv with uv ----
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /src

# Dependencies first: this layer is reused as long as pyproject.toml and uv.lock do not change.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

# Then the package itself, installed non-editable so /opt/venv does not need /src.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

# ---- runtime: plain Python with the finished environment ----
FROM python:${PYTHON_VERSION}-slim-bookworm

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
CMD ["peoplegator-evaluate", "--help"]

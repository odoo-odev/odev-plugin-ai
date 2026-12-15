# Image for the Apple container (Linux microVM) AI sandbox backend, common/sandbox/apple_container.py.
# Build with `container build -t odev-ai-sandbox:latest -f Dockerfile .` from this directory.

# Pin these at build time for a reproducible image, e.g. `--build-arg UV_VERSION=<x.y.z>`.
ARG UV_VERSION=latest
ARG CLAUDE_CODE_VERSION=latest
ARG COPILOT_VERSION=latest
ARG OPENCODE_VERSION=latest

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM debian:bookworm-slim

ARG CLAUDE_CODE_VERSION
ARG COPILOT_VERSION
ARG OPENCODE_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_PYTHON_INSTALL_DIR=/opt/python-toolchains \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash ca-certificates curl git ripgrep jq xz-utils \
    gcc g++ libc6-dev libpq-dev libldap2-dev libsasl2-dev libssl-dev libffi-dev \
    libxml2 libxslt1.1 postgresql-client chromium fonts-liberation gh pre-commit \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/

# On PATH under their versioned names, where odev looks for them to create its environments.
RUN uv python install 3.10 3.12 \
    && ln -s "$(uv python find 3.10)" /usr/local/bin/python3.10 \
    && ln -s "$(uv python find 3.12)" /usr/local/bin/python3.12

# The Node.js tarball is checked against the SHA-256 published next to it before extraction.
RUN set -e \
    && NODE_BASE=https://nodejs.org/dist/latest-v22.x \
    && cd /tmp \
    && curl -fsSLO "${NODE_BASE}/SHASUMS256.txt" \
    && NODE_TAR=$(awk '/linux-arm64\.tar\.xz$/ {print $2; exit}' SHASUMS256.txt) \
    && curl -fsSLO "${NODE_BASE}/${NODE_TAR}" \
    && grep " ${NODE_TAR}\$" SHASUMS256.txt | sha256sum -c - \
    && tar -xJf "${NODE_TAR}" -C /usr/local --strip-components=1 \
    && rm -f "${NODE_TAR}" SHASUMS256.txt \
    && npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" "@github/copilot@${COPILOT_VERSION}" "opencode-ai@${OPENCODE_VERSION}" \
    && npm cache clean --force \
    && rm -rf /root/.npm

WORKDIR /workspace

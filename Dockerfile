FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache

RUN apt-get update && \
    apt-get install -y --no-install-recommends git ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    python -m venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    python -c "import tiktoken; tiktoken.get_encoding('o200k_base'); tiktoken.get_encoding('cl100k_base')"


FROM python:3.12-slim

ARG OPENMRS_AI_BUILD_REVISION=unknown

LABEL org.opencontainers.image.source="https://github.com/pmanko/openmrs-ai-engine" \
      org.opencontainers.image.licenses="MPL-2.0" \
      org.opencontainers.image.revision="${OPENMRS_AI_BUILD_REVISION}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:${PATH}" \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache \
    OPENMRS_AI_BUILD_REVISION=${OPENMRS_AI_BUILD_REVISION}

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/tiktoken_cache /opt/tiktoken_cache

RUN groupadd -g 65532 nonroot && \
    useradd -u 65532 -g 65532 -s /usr/sbin/nologin -M nonroot && \
    mkdir -p /app/models && \
    chown -R 65532:65532 /opt/tiktoken_cache /app/models

USER 65532:65532
EXPOSE 8080

ENTRYPOINT ["openmrs-ai-engine"]

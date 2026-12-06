FROM python:3.12-slim

ARG OPENMRS_AI_BUILD_REVISION=unknown
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken_cache \
    OPENMRS_AI_BUILD_REVISION=${OPENMRS_AI_BUILD_REVISION}

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir . && \
    python -c "import tiktoken; tiktoken.get_encoding('o200k_base'); tiktoken.get_encoding('cl100k_base')" && \
    groupadd -g 65532 nonroot && \
    useradd -u 65532 -g 65532 -s /usr/sbin/nologin -M nonroot && \
    chown -R 65532:65532 /opt/tiktoken_cache

USER 65532:65532
EXPOSE 8080

ENTRYPOINT ["openmrs-ai-engine"]

FROM python:3.12-slim

ARG OPENMRS_AI_BUILD_REVISION=unknown
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENMRS_AI_BUILD_REVISION=${OPENMRS_AI_BUILD_REVISION}

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir . && \
    groupadd -g 65532 nonroot && \
    useradd -u 65532 -g 65532 -s /usr/sbin/nologin -M nonroot

USER 65532:65532
EXPOSE 8080

ENTRYPOINT ["openmrs-ai-engine"]

# `openmrs-ai-engine`

Standalone OpenAI-compatible clinical chart reasoning, QueryStore context assembly, and in-process medication-safety engine for OpenMRS ChartSearchAI.

## Overview

`openmrs-ai-engine` sits between [`openmrs-module-chartsearchai`](https://github.com/openmrs/openmrs-module-chartsearchai) and any OpenAI-compatible inference backend.
It retrieves authorized patient projections from [`openmrs-module-querystore`](https://github.com/openmrs/openmrs-module-querystore), runs deterministic temporal and citation checks, and loads clinical safety extensions only when explicitly enabled.
Shared chart serialization, temporal verification, and southbound streaming primitives come from installable packages (`med-agent-core` and `med-agent-runtime`) in [`pmanko/med-agent-hub`](https://github.com/pmanko/med-agent-hub).

```mermaid
flowchart LR
  OMRS["OpenMRS 3 Backend<br/>(openmrs-module-chartsearchai)"]
  QS["OpenMRS QueryStore<br/>(/ws/rest/v1/querystore)"]

  subgraph Engine["openmrs-ai-engine"]
    direction TB
    Core["med_agent_core + openmrs_ai_core (python -S stdlib)<br/>Chart Serializer · Ranked Candidates · Temporal Verifier · Ports"]
    RT["med_agent_runtime + openmrs_ai_engine (FastAPI)<br/>Named-SSE Stream · QueryStoreClient · Ledger Cache · Southbound"]
    Ext["openmrs_ai_extensions (Lazy Opt-In)<br/>WHO SMART HIV KB · CIEL terminology_kb · DDInter drug_safety_packs"]
    RT --> Core
    Ext -.->|"OPENMRS_AI_ENABLED_ENRICHERS"| Core
  end

  LLM["Inference Backend<br/>(Ollama · llama.cpp · OpenRouter · vLLM)"]

  OMRS -->|"POST /v1/chat/completions (Named-SSE)"| Engine
  Engine -->|"GET /patientrecord + /context"| QS
  Engine -->|"OpenAI Chat Completions"| LLM
```

## Package Layout

- `src/openmrs_ai_core/`: Thin compatibility exports delegating to the pure-stdlib `med_agent_core` package (`python -S` verified in CI).
- `src/openmrs_ai_engine/`: FastAPI HTTP/SSE server, OpenMRS prompt templates, `profiles.yaml` catalog, `QueryStoreClient`, and background GGUF provisioning delegating shared pipeline mechanics to `med_agent_runtime`.
- `src/openmrs_ai_extensions/`: Opt-in clinical enrichment and medication-safety packs enabled via `OPENMRS_AI_ENABLED_ENRICHERS` (`who_smart_hiv_kb`, `terminology_kb`, `drug_safety_packs`).
- `src/openmrs_ai_devtools/`: Local developer utilities such as `openmrs-ai-export-chart`.

## Multi-Arch Container Image

Prebuilt images for both `linux/amd64` and `linux/arm64` are published to GitHub Container Registry:

```bash
docker pull ghcr.io/pmanko/openmrs-ai-engine:latest
```

When paired with a mounted `LLAMA_MODEL_DIR` volume (such as `/app/models` in OpenMRS Compose) and `OPENMRS_AI_PRELOAD_MODELS`, the engine downloads and SHA-256 verifies pinned GGUF weights on startup or first request.

## Local Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Run unit, boundary, and wire-contract suites
.venv/bin/pytest -q

# Start local engine on :8080
OPENMRS_AI_SOUTHBOUND_PROVIDER=ollama \
OPENMRS_AI_LLM_BASE_URL=http://127.0.0.1:11434/v1 \
OPENMRS_AI_QUERYSTORE_URL=http://127.0.0.1:8080/openmrs/ws/rest/v1/querystore \
.venv/bin/openmrs-ai-engine
```

## OpenMRS Docker Compose Integration

Point `CHARTSEARCH_HUB_ENDPOINT_URL` in `openmrs-contrib-ansible-docker-compose` (`files/emr-3-ai-hub/`) at:

```env
CHARTSEARCH_HUB_ENDPOINT_URL=http://openmrs-ai-engine:8080/v1/chat/completions
OPENMRS_AI_ENABLED_ENRICHERS=terminology_kb,who_smart_hiv_kb,drug_safety_packs
```

See [`openmrs-chartsearchai-evals`](https://github.com/pmanko/openmrs-chartsearchai-evals) for standalone validation scenarios and a step-by-step evaluation tutorial.

## License

Licensed under **MPL-2.0** (compatible with OpenMRS modules).

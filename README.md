# `openmrs-ai-engine`

Standalone OpenAI-compatible clinical chart reasoning, QueryStore context assembly, and
in-process medication-safety engine for **OpenMRS ChartSearchAI**.

## Overview

`openmrs-ai-engine` sits between [`openmrs-module-chartsearchai`](https://github.com/openmrs/openmrs-module-chartsearchai)
(`HubClinicalAnswerProvider`) and any OpenAI-compatible inference runtime (**Ollama**,
**llama.cpp** `llama-server` / `llama-router`, **OpenRouter**, or **Grata / vLLM**).
It retrieves authorized patient projections from [`openmrs-module-querystore`](https://github.com/openmrs/openmrs-module-querystore),
applies deterministic temporal and citation verification, and optionally loads lazy
in-process clinical enrichment packs—requiring **zero Java or frontend changes** in
OpenMRS.

```mermaid
flowchart LR
  OMRS["OpenMRS 3 Backend<br/>(openmrs-module-chartsearchai)"]
  QS["OpenMRS QueryStore<br/>(/ws/rest/v1/querystore)"]

  subgraph Engine["openmrs-ai-engine (4-Package Hexagonal Runtime)"]
    direction TB
    Core["openmrs_ai_core (python -S stdlib)<br/>Chart Serializer · Ranked Candidates · Temporal Verifier · Hexagonal Ports"]
    RT["openmrs_ai_engine (FastAPI)<br/>Named-SSE Stream · QueryStoreClient · PatientLedgerCache · Southbound Adapter"]
    Ext["openmrs_ai_extensions (Lazy Opt-In)<br/>WHO SMART HIV KB · CIEL terminology_kb.sqlite.gz · DDInter 2.0 drug_safety_packs"]
    RT --> Core
    Ext -.->|"OPENMRS_AI_ENABLED_ENRICHERS"| Core
  end

  LLM["Southbound Inference Host<br/>(Ollama · llama.cpp · OpenRouter · Grata)"]

  OMRS -->|"POST /v1/chat/completions (Named-SSE)"| Engine
  Engine -->|"GET /patientrecord + /context"| QS
  Engine -->|"OpenAI Chat Completions"| LLM
```

## Four-Package Layout

- `src/openmrs_ai_core/`: Pure Python standard library (`python -S` verified in CI, zero third-party dependencies):
  - `ports.py`: Hexagonal `ContextEnricher` and `MedicationSafetyChecker` `Protocol` definitions (`PEP 544`) and transparency disclosures.
  - Phase 2 extraction targets: `chart_serializer.py`, `ranked_candidates.py`, `temporal.py`, `table_blocks.py`.
- `src/openmrs_ai_engine/`: Slim FastAPI service, `QueryStoreClient`, bounded in-memory `PatientLedgerCache` (zero disk PHI persistence), execution-mode compiler (`quick`, `standard`, `fast_checked`, `verified`), Named-SSE streamer, and southbound model adapter.
- `src/openmrs_ai_extensions/`: Toggleable, lazy-loaded clinical knowledge and safety packs (`OPENMRS_AI_ENABLED_ENRICHERS`, unloaded by default):
  - `who_smart_hiv_kb`: Coded atomic WHO SMART HIV & primary-care guideline snippets (`KnowledgeReference`).
  - `terminology_kb`: Read-only CIEL `terminology_kb.sqlite.gz` + QueryStore concept glossary compiler.
  - `drug_safety_packs`: In-process DDInter 2.0 + RxNorm + CIEL drug-drug interaction, fixed-dose combination (`TLD`, `Combivir`, `Kaletra`, `Co-trimoxazole`, `RHZE`), and cross-reactivity checker—eliminating any separate DDI microservice container.
- `src/openmrs_ai_devtools/`: Local OpenMRS developer utilities (`openmrs-ai-export-chart`).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Verify pure-stdlib core boundary (zero site-packages or extensions)
PYTHONPATH=src .venv/bin/python -S -c "import openmrs_ai_core; print(openmrs_ai_core.__version__)"

# Run unit and wire-contract tests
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

## License

Licensed under **MPL-2.0 with Healthcare Disclaimer** (standard OpenMRS license, Apache-2.0 compatible).

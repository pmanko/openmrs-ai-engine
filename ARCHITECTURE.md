# `openmrs-ai-engine` Architecture

## 1. Design Principles

1. **Zero-Privilege Ephemeral Middleware:** Patient authorization, session history, rate
   limiting, and audit logging belong to OpenMRS (`openmrs-module-chartsearchai` and
   `openmrs-module-querystore`). `openmrs-ai-engine` never writes patient data to disk;
   `PatientLedgerCache` is strictly bounded in-RAM and keyed by `(patient_uuid, snapshot_version)`.
2. **Hexagonal Stdlib Core (`openmrs_ai_core`):** Record serialization, citation
   indexing, protected-tier candidate selection, table normalization, and deterministic
   temporal verification depend solely on the Python standard library (`python -S`
   enforced in CI).
3. **Lazy In-Process Extensions (`openmrs_ai_extensions`):** When
   `OPENMRS_AI_ENABLED_ENRICHERS` is unset, `create_app()` never imports
   `openmrs_ai_extensions`. Enabling `drug_safety_packs`, `terminology_kb`, or
   `who_smart_hiv_kb` loads read-only reference packs lazily in-process without
   requiring sidecar HTTP microservices.
4. **Drop-In OpenMRS Wire Compatibility:** Preserves exact HTTP and Named-SSE framing
   for `openmrs-module-chartsearchai` (`HubClinicalAnswerProvider`, `HubProfileService`,
   `HttpHubStreamTransport`).

## 2. Wire Contract

### HTTP Surface

| Route | Alias | Method | Description |
| --- | --- | --- | --- |
| `/health` | `/healthz` | `GET` | Unauthenticated container readiness probe (`{"status": "healthy", ...}`). |
| `/v1/models` | `/models` | `GET` | OpenAI model list + `execution_modes` (`quick`, `standard`, `fast_checked`, `verified`) + southbound `backend` metadata. |
| `/v1/chat/completions` | `/chat/stream` | `POST` | Buffered OpenAI completion (`stream=false`) or staged Named-SSE stream (`stream=true`, `/chat/stream`). |
| `/v1/warmup` | `/warmup` | `POST` | `202 Accepted` prewarm hook for `PatientLedgerCache` and local southbound model weights. |

### Named-SSE Event Lifecycle

On streaming turns (`POST /v1/chat/completions` with `"stream": true` or `POST /chat/stream`),
frames follow SSE `event: <name>\ndata: <json>\n\n` with `: hb\n\n` heartbeats:

- `reasoning_delta` -> optional chain-of-thought delta prior to answer commitment
- `answer_delta` -> incremental direct-answer delta (`{"delta": "..."}`)
- `answer_done` -> committed direct answer (`answer`, `blocks`, `references`, `answerValidation`, `safetyStatus`, `safetyCheck`)
- `answer_validation` / `evidence_updated` -> deterministic temporal & citation audit outcome
- `indepth_pending` -> `indepth_done` / `indepth_error` -> optional Pass-2 synthesis when `execution.indepth == true`
- `done` -> terminal settled `AnswerEnvelope` (or `error` with `{code, source, message}`)

## 3. Southbound Inference Providers

Configured via `OPENMRS_AI_SOUTHBOUND_PROVIDER` and `OPENMRS_AI_LLM_BASE_URL`:

- `ollama`: Local or remote Ollama daemon (`/v1/models`, `/v1/chat/completions`, optional model pull/preload).
- `llamacpp`: `llama-server` or `llama-router` (`/v1/models`, `/tokenize`, `/slots`, byte-budget LRU eviction).
- `openrouter`: Hosted open-weight routing (`https://openrouter.ai/api/v1`) with alias mapping.
- `grata` / `openai-compatible`: Hosted vLLM / Grata GPU inference endpoints.

See [`MIGRATION_CHECKLIST.md`](MIGRATION_CHECKLIST.md) for the Phase 2 module extraction sequence.

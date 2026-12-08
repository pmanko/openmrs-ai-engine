# `openmrs-ai-engine` Architecture

## 1. Design Principles

1. **Zero-Privilege Ephemeral Middleware:** Patient authorization, session history, rate limiting, and audit logging belong to OpenMRS (`openmrs-module-chartsearchai` and `openmrs-module-querystore`). `openmrs-ai-engine` never writes patient data to disk; `PatientLedgerCache` stays strictly in RAM and keys entries by `(patient_uuid, snapshot_version)`.
2. **Modular Pure-Stdlib Core (`med_agent_core`):** Record serialization, citation indexing, protected-tier candidate selection, table normalization, and deterministic temporal verification live in the zero-dependency `med-agent-core` package (`python -S` verified in CI). `src/openmrs_ai_core/` re-exports that core cleanly without duplicating code.
3. **Shared Inference Runtime (`med_agent_runtime`):** Token counting, bounded RAM ledger caching, southbound adapters, GGUF provisioning, and the staged clinical turn pipeline live in `med-agent-runtime`, while `src/openmrs_ai_engine/` owns OpenMRS-specific prompts, `profiles.yaml`, `QueryStoreClient`, and FastAPI routes.
4. **Lazy In-Process Extensions (`openmrs_ai_extensions`):** When `OPENMRS_AI_ENABLED_ENRICHERS` is unset, `create_app()` never imports `openmrs_ai_extensions`. Enabling `drug_safety_packs`, `terminology_kb`, or `who_smart_hiv_kb` loads read-only reference packs in-process without separate sidecar containers.
5. **Drop-In OpenMRS Wire Compatibility:** Preserves exact HTTP and Named-SSE framing for `openmrs-module-chartsearchai` (`HubClinicalAnswerProvider`, `HubProfileService`, `HttpHubStreamTransport`).

## 2. Wire Contract

### HTTP Surface

| Route | Alias | Method | Description |
| --- | --- | --- | --- |
| `/health` | `/healthz` | `GET` | Unauthenticated readiness probe (`status`, `version`, memory RSS, enabled enrichers). |
| `/v1/models` | `/models` | `GET` | OpenAI model list, `execution_modes` (`quick`, `standard`, `fast_checked`, `verified`), and southbound probe state. |
| `/v1/chat/completions` | `/chat/stream` | `POST` | Buffered OpenAI completion (`stream=false`) or staged Named-SSE stream (`stream=true`, `/chat/stream`). |
| `/v1/warmup` | `/warmup` | `POST` | Asynchronous `202 Accepted` prewarm hook for `PatientLedgerCache` and southbound model weights. |

### Named-SSE Event Lifecycle

On streaming turns (`POST /v1/chat/completions` with `"stream": true` or `POST /chat/stream`), frames follow SSE `event: <name>\ndata: <json>\n\n` with `: hb\n\n` heartbeats:

- `reasoning_delta`: incremental chain-of-thought delta before answer commitment
- `answer_delta`: incremental direct-answer delta (`{"delta": "..."}`)
- `answer_done`: committed direct answer with `blocks`, `references`, `answerValidation`, `safetyStatus`, and `safetyCheck`
- `answer_validation` / `evidence_updated`: deterministic temporal and citation audit outcome
- `indepth_pending` -> `indepth_done` / `indepth_error`: optional Pass-2 elaboration when `execution.indepth` is enabled
- `done`: terminal settled `AnswerEnvelope` (or `error` with `{code, source, message}`)

## 3. Southbound Inference Providers

Configured via `OPENMRS_AI_SOUTHBOUND_PROVIDER` and `OPENMRS_AI_LLM_BASE_URL`:

- `ollama`: Local or remote Ollama daemon (`/v1/models`, `/v1/chat/completions`, optional preload).
- `llamacpp`: `llama-server` or `llama-router` (`/v1/models`, dynamic LRU VRAM eviction, plus optional background GGUF provisioning when `LLAMA_MODEL_DIR` and `OPENMRS_AI_PRELOAD_MODELS` are configured).
- `openrouter`: Hosted open-weight and frontier routing (`https://openrouter.ai/api/v1`) with alias mapping.
- `grata` / `openai-compatible`: Hosted vLLM, Grata, or OpenAI-compatible GPU endpoints.

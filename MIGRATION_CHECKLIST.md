# Phase 2 Module Extraction Checklist

This checklist tracks the file-by-file module extraction into the four-package hexagonal
layout (`openmrs_ai_core`, `openmrs_ai_engine`, `openmrs_ai_extensions`, `openmrs_ai_devtools`).

## Phase 1: Repository Scaffold & Boundary Gates (Completed)

- [x] Initialize `pyproject.toml`, `Dockerfile`, `.github/workflows/ci.yml`, `README.md`, and `ARCHITECTURE.md`.
- [x] Author pure-stdlib `src/openmrs_ai_core/ports.py` (`ContextEnricher`, `MedicationSafetyChecker`, `EnrichmentDisclosure`, `EnrichmentInput`, `EnrichmentOutput`, `SafetyCheckOutcome`).
- [x] Scaffold `src/openmrs_ai_engine/` (`app.py`, `config.py`, `profiles.py`, `profiles.yaml`, `querystore_client.py`, `patient_ledger_cache.py`, `southbound.py`) serving `/health`, `/v1/models` (`/models`), `/v1/chat/completions` (`/chat/stream`), and `/v1/warmup` (`/warmup`).
- [x] Scaffold lazy `src/openmrs_ai_extensions/` (`who_smart_hiv_kb`, `terminology_kb`, `drug_safety_packs`) and `src/openmrs_ai_devtools/querystore_export.py`.
- [x] Enforce `python -S` stdlib boundary, lazy extension isolation, and repository hygiene in `tests/` and `.github/workflows/ci.yml`.

## Phase 2: Full Domain & Extension Extraction

### 2.1 `src/openmrs_ai_core/` (Must remain 100% stdlib, `python -S` clean)
- [x] Port `chart_serializer.py` (`QueryDocument` formatting, `[1]..[N]` numbering, citation provenance map) + unit tests under `tests/core/test_chart_serializer.py`.
- [x] Port `ranked_candidates.py` (QueryStore ranked-hit identity and version reconciliation with single-refetch retry) + `tests/core/test_ranked_candidates.py`.
- [x] Port `temporal.py` (deterministic clinical date/value binding, last-visit, upcoming-appointment, and numeric trend checks) + `tests/core/test_temporal.py`.
- [x] Extract `table_blocks.py` (`_normalize_product_blocks` structured table normalization, empty-column pruning, cell citation validation) + `tests/core/test_table_blocks.py`.

### 2.2 `src/openmrs_ai_engine/` (FastAPI & Async Transport)
- [x] Port full `QueryStoreClient` pagination, conditional ETag/version headers, and error normalization into `querystore_client.py`.
- [x] Port `context_assembler.py` wiring `QueryStoreClient`, `PatientLedgerCache`, exact `/tokenize` ceiling checks, and hexagonal `ContextEnricher` / `MedicationSafetyChecker` dispatch.
- [x] Port single-call and 2-stage `pipeline.py` (`answer_synth`, deterministic temporal/citation verification, optional `review`, capability-gated `indepth` pass, cancellation propagation).
- [x] Copy ChartSearchAI clinical prompts (`synthesis-answer.txt`, `synthesis-chartsearchai.txt`, `synthesis-cite-or-abstain.txt`, `synthesis-coverage.txt`, `synthesis-date-output-contract.txt`, `synthesis-indepth.txt`, `validation*.txt`, `review*.txt`) into `src/openmrs_ai_engine/prompts/`.
- [x] Port `llama-router` slot LRU eviction and Ollama preload helpers into `southbound.py`.

### 2.3 `src/openmrs_ai_extensions/` (Lazy In-Process Knowledge & Safety Packs)
- [x] Populate `who_smart_hiv_kb/assets/corpus.jsonl` (coded WHO SMART HIV & primary-care snippets with `CIEL`, `ICD-10-WHO`, `SNOMED-CT`, `WHO-ATC`, `LOINC`, section provenance, and WHO URLs) and hybrid chart-signal + lexical matcher.
- [x] Populate `terminology_kb/` concept metadata compiler + optional compressed `terminology_kb.sqlite.gz` CIEL/SNOMED/LOINC dictionary pack.
- [x] Port DDInter 2.0 + RxNorm + CIEL substance resolver, fixed-dose combination expansion (`TLD`, `Combivir`, `Kaletra`, `Co-trimoxazole`, `RHZE`), and cross-reactivity evaluator into `drug_safety_packs/` (`assets/ddi_kb.sqlite.gz` + `cross_reactivity_groups.json`), retiring external DDI HTTP calls.

### 2.4 `src/openmrs_ai_devtools/` & Compose Cutover
- [x] Port full `querystore_export.py` CLI for offline chart fixture capture.
- [x] Switch `CHARTSEARCH_HUB_ENDPOINT_URL=http://openmrs-ai-engine:8080/v1/chat/completions` in `openmrs-contrib-ansible-docker-compose` (`files/emr-3-ai-hub/`) and verify live OpenMRS 3 browser + evaluation smoke suite.

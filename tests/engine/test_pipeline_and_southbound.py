"""Unit tests for southbound OpenRouter/Ollama/llama-router adapters, tokenizers, prompts, and SSE pipeline."""

from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient
import httpx

from openmrs_ai_engine.app import create_app
from openmrs_ai_engine.config import EngineConfig
from openmrs_ai_engine.prompt_loader import load_prompt, prompt_names
from openmrs_ai_engine.southbound import (
    AnswerJsonDeltaExtractor,
    RouterVramTracker,
    SouthboundModelAdapter,
    normalize_envelope_json,
    strip_inline_thought_blocks,
)
from openmrs_ai_engine.tokenizers import count_chat_messages_tokens, infer_tokenizer_family


def test_prompts_and_offline_tokenizers() -> None:
    names = prompt_names()
    assert "synthesis-answer" in names
    assert "synthesis-indepth" in names
    assert "validation-label-answer" in names
    assert "OpenMRS" in load_prompt("synthesis-answer") or len(load_prompt("synthesis-answer")) > 500

    assert infer_tokenizer_family("gemma-4-12b") == "gemma4"
    assert infer_tokenizer_family("qwen/qwen4-35b-a3b") == "o200k_base"

    msgs = [
        {"role": "system", "content": "Patient records: [1] Weight 60 kg"},
        {"role": "user", "content": "What is the latest weight?"},
    ]
    gemma_tokens = count_chat_messages_tokens(msgs, tokenizer_family="gemma4")
    qwen_tokens = count_chat_messages_tokens(msgs, tokenizer_family="o200k_base")
    assert gemma_tokens > 10
    assert qwen_tokens > 10


def test_southbound_payload_rules_for_openrouter_and_ollama() -> None:
    or_cfg = EngineConfig(southbound_provider="openrouter", llm_api_key="or-key")
    or_adapter = SouthboundModelAdapter(or_cfg)

    p_gemma = or_adapter.build_chat_payload(
        backend_model="google/gemma-4-31b-it",
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert p_gemma["reasoning_effort"] == "none"
    assert "repeat_penalty" not in p_gemma

    for mandatory in ("anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5", "google/gemini-4-hydrogen"):
        p_front = or_adapter.build_chat_payload(
            backend_model=mandatory,
            messages=[{"role": "user", "content": "Hi"}],
        )
        assert p_front["reasoning_effort"] == "minimal"

    ol_cfg = EngineConfig(southbound_provider="ollama")
    ol_adapter = SouthboundModelAdapter(ol_cfg)
    p_ol = ol_adapter.build_chat_payload(
        backend_model="gemma4:12b",
        messages=[{"role": "user", "content": "Hi"}],
    )
    assert p_ol["repeat_penalty"] == 1.15
    assert p_ol["reasoning_effort"] == "none"


def test_thought_stripping_and_truncated_blocks_salvage() -> None:
    raw = (
        '<unused94>thought\nLet me inspect the chart.\n<unused95>\n'
        '{"answer": "Weight was 58 kg [12, 15].", "citations": [12, 15], '
        '"blocks": [{"kind": "table", "title": "Vitals", "columns": [], "rows": [{"cells": {"v": {"text": "58'
    )
    extractor = AnswerJsonDeltaExtractor()
    decoded = "".join(extractor.feed(c) for c in (raw[:20], raw[20:60], raw[60:95], raw[95:]))
    assert decoded == "Weight was 58 kg [12, 15]."

    norm = json.loads(normalize_envelope_json(raw))
    assert norm["answer"] == "Weight was 58 kg [12][15]."
    assert norm["citations"] == [12, 15]
    assert norm["blocks"] == []
    assert strip_inline_thought_blocks("<think>plan</think>Final [1]") == "Final [1]"


def test_router_vram_tracker_evicts_lru_models_when_over_budget() -> None:
    unloaded = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "gemma-4-12b", "status": {"value": "loaded"}},
                        {"id": "qwen3.5-9b", "status": {"value": "loaded"}},
                    ]
                },
            )
        if request.method == "POST" and request.url.path.endswith("/models/unload"):
            unloaded.append(json.loads(request.content)["model"])
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    tracker = RouterVramTracker()
    tracker._last_used["gemma-4-12b"] = 10.0
    tracker._last_used["qwen3.5-9b"] = 20.0

    async def _run() -> list[str]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await tracker.ensure_capacity(
                client,
                models_url="http://llama-router:8077/v1/models",
                unload_url="http://llama-router:8077/models/unload",
                headers={"Content-Type": "application/json"},
                target_model="qwen-4-35b",
                budget_mib=30500,
            )

    evicted = asyncio.run(_run())
    assert evicted == ["gemma-4-12b"]
    assert unloaded == ["gemma-4-12b"]


def test_streaming_pipeline_decodes_json_deltas_resolves_refs_and_runs_temporal_gate(monkeypatch) -> None:
    cfg = EngineConfig(
        api_key="tok",
        southbound_provider="openrouter",
        llm_api_key="or-key",
        reference_date="2026-11-26",
        enabled_enrichers=("who_smart_hiv_kb", "drug_safety_packs"),
    )
    app = create_app(cfg)

    json_envelope = json.dumps(
        {
            "answer": "Most recent weight is 64 kg on 2026-10-15 [1], and regimen is TLD with rifampicin [2].",
            "citations": [1, 2],
            "blocks": [],
        }
    )

    async def fake_stream_chunks(*, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
        yield ("reasoning", "Checking chart order...")
        for step in range(0, len(json_envelope), 18):
            yield ("content", json_envelope[step : step + 18])

    async def fake_complete(self, *, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
        return json.dumps(
            {
                "answer": "In-depth clinical note confirms weight is 64 kg on 2026-10-15 [1].",
                "citations": [1],
                "blocks": [],
            }
        )

    monkeypatch.setattr(app.state.southbound, "stream_chunks", fake_stream_chunks)
    # Keep southbound class complete untouched until after verifying stream path; use review/indepth via class override

    # Verify streaming JSON delta path via quick mode first (no indepth/review needed)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tok"},
            json={
                "model": "gemma-4-31b:quick",
                "patient": "p-hiv-1",
                "stream": True,
                "context": {
                    "records": [
                        {
                            "resourceType": "Observation",
                            "resourceUuid": "obs-w1",
                            "date": "2026-10-15",
                            "clinicalDate": "2026-10-15",
                            "dateKind": "clinical_event",
                            "text": "Finding — Weight (kg): 64.0 kg",
                        },
                        {
                            "resourceType": "DrugOrder",
                            "resourceUuid": "ord-1",
                            "date": "2026-10-15",
                            "clinicalDate": "2026-10-15",
                            "dateKind": "clinical_event",
                            "text": "Drug order: TLD once daily and Rifampicin 600mg",
                        },
                    ]
                },
                "messages": [{"role": "user", "content": "What is the patient's latest weight and HIV/TB regimen?"}],
            },
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: reasoning_delta" in body
        assert "event: answer_delta" in body
        assert "event: answer_done" in body
        assert "event: done" in body
        assert '"resolutionStatus": "resolved"' in body
        assert '"obs-w1"' in body
        assert '"ord-1"' in body
        assert "dolutegravir" in body.lower()
        assert '"safetyWarnings"' in body
        assert '"temporalGate"' in body

    # Non-streaming completion returns OpenAI chat.completion JSON
    monkeypatch.setattr(SouthboundModelAdapter, "complete", fake_complete)
    with TestClient(app) as client:
        ns = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tok"},
            json={
                "model": "qwen-4-35b",
                "stream": False,
                "context": {"records": [{"text": "Finding — Weight (kg): 64 kg", "date": "2026-10-15"}]},
                "messages": [{"role": "user", "content": "What is the weight?"}],
            },
        )
        assert ns.status_code == 200
        payload = json.loads(ns.json()["choices"][0]["message"]["content"])
        assert "64" in payload["answer"] or "active weight" in payload["answer"]


def test_budget_trim_rebuilds_temporal_and_kb_indices_and_verified_mode(monkeypatch) -> None:
    from openmrs_ai_core.ports import (
        EnrichmentDisclosure,
        EnrichmentInput,
        EnrichmentOutput,
    )
    from openmrs_ai_engine.context_assembler import assemble_turn_context
    from openmrs_ai_engine.patient_ledger_cache import PatientLedgerCache
    from openmrs_ai_engine.profiles import CompiledExecutionPlan, resolve_backend_model
    from openmrs_ai_engine.querystore_client import QueryStoreClient

    assert (
        resolve_backend_model("gemma-4-12b-q4", provider="openai-compatible")
        == "gemma-4-12b-q4"
    )
    assert resolve_backend_model("gemma-4-26b", provider="openai-compatible") == "gemma-26b"

    class DummyKbEnricher:
        enricher_id = "dummy_kb"
        disclosure = EnrichmentDisclosure(
            enricher_id="dummy_kb",
            version="0.1.0",
            kind="guideline_kb",
            scope_summary="test",
            limitations="test",
        )

        def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
            return EnrichmentOutput(
                enricher_id="dummy_kb",
                heading="Guidelines",
                prompt_block="Use DTG as preferred first-line anchor.",
                token_count=12,
                disclosure=self.disclosure,
                new_references=(
                    {
                        "sourceId": "who-dtg-1",
                        "title": "WHO DTG Anchor",
                        "text": "Dolutegravir is preferred in first-line ART.",
                    },
                ),
            )

    async def _run_trim() -> None:
        cfg = EngineConfig(southbound_provider="openrouter", llm_api_key="or-key")
        southbound = SouthboundModelAdapter(cfg)

        async def fake_count(model: str, msgs) -> int:
            sys_txt = str(msgs[0]["content"])
            return 2500 if "2024-01-01" in sys_txt else 400

        monkeypatch.setattr(southbound, "count_chat_tokens", fake_count)
        plan = CompiledExecutionPlan(
            model_alias="gemma-4-12b",
            resolved_backend_model="google/gemma-4-12b-it",
            mode="quick",
            staged=True,
            indepth=False,
            review_pass=False,
            temporal_check="deterministic",
            context_window=2048,
            reserved_output_tokens=1024,
        )
        assembled = await assemble_turn_context(
            patient_uuid="p-1",
            raw_messages=[{"role": "user", "content": "What was the latest weight?"}],
            request_context={
                "records": [
                    {
                        "resourceType": "Observation",
                        "resourceUuid": "obs-new",
                        "date": "2026-10-15",
                        "clinicalDate": "2026-10-15",
                        "dateKind": "clinical_event",
                        "text": "Finding — Weight (kg): 64 kg",
                    },
                    {
                        "resourceType": "Observation",
                        "resourceUuid": "obs-old",
                        "date": "2024-01-01",
                        "clinicalDate": "2024-01-01",
                        "dateKind": "clinical_event",
                        "text": "Finding — Weight (kg): 52 kg",
                    },
                ]
            },
            plan=plan,
            config=cfg,
            querystore=QueryStoreClient("http://example.org"),
            ledger_cache=PatientLedgerCache(),
            southbound=southbound,
            enabled_enrichers=(DummyKbEnricher(),),
            safety_checker=None,
        )
        assert assembled.excluded_record_count == 1
        assert "2024-01-01" not in assembled.chart_text
        assert "2024-01-01" not in assembled.compact_temporal_text
        kb_map = [m for m in assembled.mappings if m.get("resourceType") == "KnowledgeReference"]
        assert len(kb_map) == 1
        assert kb_map[0]["index"] == 2
        assert "[2] KnowledgeReference" in "\n".join(assembled.knowledge_lines)

    asyncio.run(_run_trim())

    # Verify verified mode: structured review flagging + indepth KnowledgeReference & claims parsing
    cfg = EngineConfig(
        api_key="tok",
        southbound_provider="openrouter",
        llm_api_key="or-key",
        reference_date="2026-11-26",
    )
    app = create_app(cfg)
    app.state.enabled_enrichers = (DummyKbEnricher(),)
    captured_indepth_prompts: list[str] = []

    async def fake_stream_chunks(*, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
        env = json.dumps(
            {
                "answer": "Most recent weight is 55 kg on 2026-10-15 [1].",
                "citations": [1],
                "blocks": [],
            }
        )
        yield ("content", env)

    async def fake_complete(*, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
        sys_txt = str(messages[0]["content"])
        if "clinical reviewer" in sys_txt.lower():
            return json.dumps(
                {
                    "answer_ok": False,
                    "errors": [{"wrong": "55 kg", "chart": "Weight 64 kg on 2026-10-15 [1]"}],
                }
            )
        if "in-depth elaboration" in sys_txt.lower():
            captured_indepth_prompts.append(sys_txt)
            return json.dumps({"claims": ["Dolutegravir is recommended per WHO guidance [2]."]})
        return json.dumps(
            {
                "answer": "Most recent weight is 55 kg on 2026-10-15 [1].",
                "citations": [1],
                "blocks": [],
            }
        )

    monkeypatch.setattr(app.state.southbound, "stream_chunks", fake_stream_chunks)
    monkeypatch.setattr(app.state.southbound, "complete", fake_complete)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer tok"},
            json={
                "model": "gemma-4-12b:verified",
                "patient": "p-1",
                "stream": True,
                "context": {
                    "records": [
                        {
                            "resourceType": "Observation",
                            "resourceUuid": "obs-w1",
                            "date": "2026-10-15",
                            "clinicalDate": "2026-10-15",
                            "dateKind": "clinical_event",
                            "text": "Finding — Weight (kg): 64 kg",
                        }
                    ]
                },
                "messages": [{"role": "user", "content": "What is the weight?"}],
            },
        )
        assert resp.status_code == 200
        body = resp.text
        assert "event: answer_validation" in body
        assert '"status": "needs_review"' in body
        assert '"grounded": null' in body
        assert "event: indepth_done" in body
        assert "- Dolutegravir is recommended per WHO guidance [2]." in body
        assert len(captured_indepth_prompts) == 1
        assert "Reference knowledge:" in captured_indepth_prompts[0]

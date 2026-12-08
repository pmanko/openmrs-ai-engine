"""Verify KV-cache prefix invariance, southbound sampling knobs, and non-destructive gates."""

from __future__ import annotations

import asyncio
import json

from openmrs_ai_core.context_selection import CHART_MARKER, TURN_RECORDS_HEADER
from openmrs_ai_engine.config import EngineConfig
from openmrs_ai_engine.context_assembler import assemble_turn_context
from openmrs_ai_engine.patient_ledger_cache import PatientLedgerCache
from openmrs_ai_engine.pipeline import FALLBACK_ANSWER, execute_clinical_turn
from openmrs_ai_engine.profiles import CompiledExecutionPlan
from openmrs_ai_engine.prompt_loader import load_prompt
from openmrs_ai_engine.querystore_client import QueryStoreClient
from openmrs_ai_engine.southbound import SouthboundModelAdapter
from openmrs_ai_extensions import load_enabled_enrichers, load_safety_checker


def test_openai_compatible_payload_sampling_and_budget() -> None:
    cfg = EngineConfig(southbound_provider="openai-compatible", llm_base_url="http://localhost:8077/v1")
    adapter = SouthboundModelAdapter(cfg)
    payload = adapter.build_chat_payload(
        backend_model="gemma-26b",
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=4096,
    )
    assert payload["model"] == "gemma-26b"
    assert payload["temperature"] == 0.0
    assert payload["repeat_penalty"] == 1.15
    assert payload["dry_multiplier"] == 0.0
    assert payload["max_tokens"] == 4096
    assert "reasoning_effort" not in payload


def test_kv_prefix_invariance_and_turn_supplement_placement() -> None:
    cfg = EngineConfig(
        southbound_provider="openai-compatible",
        reference_date="2026-11-26",
        enabled_enrichers=("who_smart_hiv_kb", "terminology_kb", "drug_safety_packs"),
    )
    southbound = SouthboundModelAdapter(cfg)
    enrichers = load_enabled_enrichers(cfg.enabled_enrichers)
    safety_checker = load_safety_checker(cfg.enabled_enrichers)
    plan = CompiledExecutionPlan(
        model_alias="gemma-4-26b",
        resolved_backend_model="gemma-26b",
        mode="quick",
        staged=True,
        indepth=False,
        review_pass=False,
        temporal_check="deterministic",
        context_window=65536,
        reserved_output_tokens=4096,
    )
    records = [
        {
            "resourceType": "Observation",
            "resourceUuid": "obs-cd4",
            "date": "2026-11-01",
            "clinicalDate": "2026-11-01",
            "dateKind": "clinical_event",
            "text": "Finding — CD4 count: 420 cells/uL",
            "metadata": {
                "concept_uuid": "5497AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                "concept_name": "CD4 count",
                "mapping_codes": ["CIEL:5497", "LOINC:24467-3"],
                "units": "cells/uL",
            },
        },
        {
            "resourceType": "Observation",
            "resourceUuid": "obs-wt",
            "date": "2026-10-15",
            "clinicalDate": "2026-10-15",
            "dateKind": "clinical_event",
            "text": "Finding — Weight (kg): 64 kg",
            "metadata": {
                "concept_uuid": "5089AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                "concept_name": "Weight (kg)",
                "mapping_codes": ["CIEL:5089"],
                "units": "kg",
            },
        },
        {
            "resourceType": "drug_order",
            "resourceUuid": "ord-tld",
            "date": "2026-10-01",
            "clinicalDate": "2026-10-01",
            "dateKind": "clinical_event",
            "text": "TLD once daily",
            "metadata": {"drug_name": "TLD", "action": "NEW"},
        },
        {
            "resourceType": "drug_order",
            "resourceUuid": "ord-rhze",
            "date": "2026-11-01",
            "clinicalDate": "2026-11-01",
            "dateKind": "clinical_event",
            "text": "RHZE once daily",
            "metadata": {"drug_name": "RHZE", "action": "NEW"},
        },
    ]

    async def _assemble_both():
        turn1 = await assemble_turn_context(
            patient_uuid="p-hiv-tb",
            raw_messages=[
                {
                    "role": "user",
                    "content": "Should dolutegravir dosing change during rifampicin TB therapy?",
                }
            ],
            request_context={"records": records},
            plan=plan,
            config=cfg,
            querystore=QueryStoreClient("http://example.org"),
            ledger_cache=PatientLedgerCache(),
            southbound=southbound,
            enabled_enrichers=enrichers,
            safety_checker=safety_checker,
        )
        turn2 = await assemble_turn_context(
            patient_uuid="p-hiv-tb",
            raw_messages=[
                {
                    "role": "user",
                    "content": "Should dolutegravir dosing change during rifampicin TB therapy?",
                },
                {
                    "role": "assistant",
                    "content": "Increase DTG to 50 mg twice daily with rifampicin [3][4][5].",
                },
                {
                    "role": "user",
                    "content": "What was the most recent recorded weight?",
                },
            ],
            request_context={"records": records},
            plan=plan,
            config=cfg,
            querystore=QueryStoreClient("http://example.org"),
            ledger_cache=PatientLedgerCache(),
            southbound=southbound,
            enabled_enrichers=enrichers,
            safety_checker=safety_checker,
        )
        return turn1, turn2

    turn1, turn2 = asyncio.run(_assemble_both())

    sys1 = turn1.messages[0]["content"]
    sys2 = turn2.messages[0]["content"]
    assert turn1.messages[0]["role"] == "system"
    assert sys1 == sys2

    # Check exact section order inside invariant system prefix:
    # compact temporal JSON -> Terminology context -> Patient records -> synthesis-answer prompt LAST
    idx_temp = sys1.find("Structured temporal facts")
    idx_term = sys1.find("Terminology context:")
    idx_chart = sys1.find(CHART_MARKER)
    idx_instr = sys1.find(load_prompt("synthesis-answer").strip()[:80])
    assert 0 <= idx_temp < idx_term < idx_chart < idx_instr
    sys_prefix_only = sys1[:idx_instr]
    assert "KnowledgeReference" not in sys_prefix_only
    assert "Drug reference" not in sys_prefix_only
    assert "Medication safety context" not in sys_prefix_only

    # Turn 1 user turn carries DDI facts + Question-specific records header
    u1 = turn1.messages[-1]["content"]
    assert "Medication safety context (DDInter 2.0 / RxNorm / CIEL):" in u1
    assert TURN_RECORDS_HEADER in u1
    assert "Drug reference" in u1

    # Turn 2 stripped [3][4][5] from prior assistant message, and pruned zero-relevance DDIs if unrelated
    prior_asst = turn2.messages[2]["content"]
    assert turn2.messages[2]["role"] == "assistant"
    assert "[3]" not in prior_asst and "[4]" not in prior_asst and "[5]" not in prior_asst
    assert turn2.messages[-1]["role"] == "user"


def test_non_destructive_temporal_gate_and_substance_retry() -> None:
    cfg = EngineConfig(southbound_provider="openai-compatible", reference_date="2026-11-26")
    southbound = SouthboundModelAdapter(cfg)
    plan = CompiledExecutionPlan(
        model_alias="gemma-4-12b",
        resolved_backend_model="gemma-4-12b",
        mode="quick",
        staged=True,
        indepth=False,
        review_pass=False,
        temporal_check="deterministic",
        context_window=65536,
        reserved_output_tokens=4096,
    )
    records = [
        {
            "resourceType": "Observation",
            "resourceUuid": "obs-1",
            "date": "2026-06-01",
            "clinicalDate": "2026-06-01",
            "dateKind": "clinical_event",
            "text": "Finding — Weight (kg): 60 kg",
        },
        {
            "resourceType": "Observation",
            "resourceUuid": "obs-2",
            "date": "2026-05-01",
            "clinicalDate": "2026-05-01",
            "dateKind": "clinical_event",
            "text": "Finding — Height (cm): 170 cm",
        },
    ]

    async def _run():
        assembled = await assemble_turn_context(
            patient_uuid="p-temp",
            raw_messages=[{"role": "user", "content": "When was the last visit?"}],
            request_context={"records": records},
            plan=plan,
            config=cfg,
            querystore=QueryStoreClient("http://example.org"),
            ledger_cache=PatientLedgerCache(),
            southbound=southbound,
            enabled_enrichers=(),
            safety_checker=None,
        )

        # 1. Temporal gate flags contradicting last-visit claim in validation without mutating prose
        async def fake_complete_hallucinated_date(*, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
            return json.dumps(
                {
                    "answer": "The last visit was 2026-06-01 [1].",
                    "citations": [1],
                    "blocks": [],
                }
            )

        southbound.complete = fake_complete_hallucinated_date  # type: ignore[method-assign]
        events = [
            ev
            async for ev in execute_clinical_turn(
                model_name="gemma-4-12b",
                plan=plan,
                assembled=assembled,
                southbound=southbound,
                stream_answer=False,
            )
        ]
        done = next(payload for name, payload in events if name == "answer_done")
        assert "[Temporal verification note:" not in done["answer"]
        assert done["temporalGate"]["status"] == "warn"
        assert done["answerValidation"]["status"] == "checked"
        assert any(i.get("status") == "warn" for i in done["answerValidation"]["issues"])

        # 2. Substance gate retries empty draft once, or fails closed if still empty
        calls: list[float] = []

        async def fake_complete_always_empty(*, backend_model, messages, temperature=0.0, max_tokens=None, response_format=None):
            calls.append(float(temperature))
            return ""

        southbound.complete = fake_complete_always_empty  # type: ignore[method-assign]
        events_empty = [
            ev
            async for ev in execute_clinical_turn(
                model_name="gemma-4-12b",
                plan=plan,
                assembled=assembled,
                southbound=southbound,
                stream_answer=False,
            )
        ]
        done_empty = next(payload for name, payload in events_empty if name == "answer_done")
        assert len(calls) == 2
        assert calls[1] >= 0.4
        assert done_empty["answer"] == FALLBACK_ANSWER
        assert done_empty["answerValidation"]["status"] == "needs_review"

    asyncio.run(_run())

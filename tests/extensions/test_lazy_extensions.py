"""Verify lazy clinical extensions satisfy hexagonal ports in-process."""

from __future__ import annotations

from openmrs_ai_core.ports import ContextEnricher, EnrichmentInput, MedicationSafetyChecker
from openmrs_ai_extensions import load_enabled_enrichers, load_safety_checker


def test_lazy_extensions_implement_hexagonal_ports() -> None:
    enrichers = load_enabled_enrichers(("who_smart_hiv_kb", "terminology_kb", "drug_safety_packs"))
    assert len(enrichers) == 2
    assert all(isinstance(e, ContextEnricher) for e in enrichers)

    term_enricher = [e for e in enrichers if e.enricher_id == "terminology_kb"][0]
    inp = EnrichmentInput(
        patient_uuid="p-1",
        question="What is the CD4 count?",
        records=[
            {
                "text": "CD4 count: 420 cells/uL",
                "metadata": {
                    "concept_uuid": "5497AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
                    "mapping_codes": ["CIEL:5497", "LOINC:24467-3"],
                    "units": "cells/uL",
                },
            }
        ],
        citation_map={},
        conversation=(),
        max_tokens=512,
        token_counter=lambda s: max(1, len(s) // 4),
    )
    out = term_enricher.enrich(inp)
    assert out is not None
    assert "CIEL:5497" in out.prompt_block

    checker = load_safety_checker(("drug_safety_packs",))
    assert isinstance(checker, MedicationSafetyChecker)
    safety = checker.evaluate(
        patient_uuid="p-1",
        question="Can this patient stay on TLD during rifampicin TB therapy?",
        records=[],
    )
    assert safety.status == "checked"
    assert len(safety.warnings) == 1
    assert safety.warnings[0].substances == ("dolutegravir", "rifampicin")

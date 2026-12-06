"""Verify lazy clinical extensions satisfy hexagonal ports and domain packs in-process."""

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
    assert len(safety.warnings) >= 1
    assert any(w.substances == ("dolutegravir", "rifampicin") for w in safety.warnings)


def test_who_smart_hiv_kb_hybrid_fts5_and_code_matching() -> None:
    enricher = load_enabled_enrichers(("who_smart_hiv_kb",))[0]
    inp = EnrichmentInput(
        patient_uuid="p-hiv",
        question="Should this patient continue dolutegravir during tuberculosis rifampicin therapy?",
        records=[
            {
                "resourceType": "Condition",
                "text": "Active diagnosis: Tuberculosis",
                "metadata": {
                    "concept_name": "Tuberculosis",
                    "mapping_codes": ["CIEL:112141", "ICD-10-WHO:A15"],
                },
            },
            {
                "resourceType": "DrugOrder",
                "text": "TLD once daily",
                "metadata": {
                    "drug_name": "Dolutegravir",
                    "mapping_codes": ["WHO-ATC:J05AJ03"],
                },
            },
        ],
        citation_map={},
        conversation=(),
        max_tokens=1024,
        token_counter=lambda s: max(1, len(s) // 4),
    )
    out = enricher.enrich(inp)
    assert out is not None
    assert "WHO Clinical Guideline Context" in out.heading
    assert len(out.new_references) >= 1
    assert all(r.get("resourceType") == "KnowledgeReference" for r in out.new_references)
    assert any(r.get("url", "").startswith("https://") for r in out.new_references)


def test_ddinter_pack_fdc_suppression_expiry_and_allergy_cross_reactivity() -> None:
    checker = load_safety_checker(("drug_safety_packs",))
    assert checker is not None

    # 1. Single TLD order must NOT flag intra-order DTG+3TC+TDF; adding active rifampicin MUST flag DTG+rifampicin
    outcome = checker.evaluate(
        patient_uuid="p-tb-hiv",
        question="Review current HIV and TB medications.",
        reference_date="2026-11-26",
        records=[
            {
                "resourceType": "drug_order",
                "date": "2026-10-01",
                "text": "TLD (tenofovir/lamivudine/dolutegravir) 300/300/50 mg once daily",
                "metadata": {"drug_name": "TLD", "action": "NEW"},
            },
            {
                "resourceType": "drug_order",
                "date": "2026-11-01",
                "text": "RHZE intensive phase TB regimen",
                "metadata": {"drug_name": "RHZE", "action": "NEW"},
            },
            # Expired 14-day ibuprofen course from 2026-01-01 should NOT be treated as active
            {
                "resourceType": "drug_order",
                "date": "2026-01-01",
                "text": "Ibuprofen 400 mg TID. Duration: 14 days",
                "metadata": {"drug_name": "Ibuprofen", "action": "NEW", "duration": 14, "duration_units": "days"},
            },
        ],
    )
    assert outcome.status == "checked"
    assert any(w.substances == ("dolutegravir", "rifampicin") for w in outcome.warnings)
    assert "Medication safety context" in outcome.prompt_facts_block
    assert len(outcome.drug_references) >= 1

    # 2. Sulfa allergy cross-reactivity on co-trimoxazole / sulfamethoxazole
    allergy_out = checker.evaluate(
        patient_uuid="p-sulfa",
        question="Can this patient start co-trimoxazole prophylaxis?",
        records=[
            {
                "resourceType": "allergy",
                "text": "Allergy to Sulfonamides (rash)",
                "metadata": {"allergen_name": "Sulfonamides", "verification_status": "CONFIRMED"},
            }
        ],
    )
    assert allergy_out.status == "checked"
    assert any(w.category == "drug_allergy" and "sulfamethoxazole" in w.substances for w in allergy_out.warnings)


def test_terminology_pack_sqlite_lookup_and_glossary() -> None:
    enricher = load_enabled_enrichers(("terminology_kb",))[0]
    row = enricher.lookup_concept("5497AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA")
    assert row is not None
    assert row["preferred_name"] == "CD4 count"
    assert "CIEL:5497" in row["mapping_codes"]


def test_extension_budget_caps_and_multi_mapping_structured_order() -> None:
    who, term = load_enabled_enrichers(("who_smart_hiv_kb", "terminology_kb"))
    tight_inp = EnrichmentInput(
        patient_uuid="p-tight",
        question="Should this patient stay on dolutegravir during tuberculosis rifampicin therapy?",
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
        max_tokens=5,
        token_counter=lambda s: max(1, len(s) // 4),
    )
    assert term.enrich(tight_inp) is None
    who_out = who.enrich(tight_inp)
    assert who_out is None or who_out.token_count <= 5

    # Structured drug_order with multiple CIEL mapping_codes in ONE order suppresses intra-order warnings
    checker = load_safety_checker(("drug_safety_packs",))
    assert checker is not None
    out = checker.evaluate(
        patient_uuid="p-combo",
        question="Review current ART regimen.",
        reference_date="2026-11-26",
        records=[
            {
                "resourceType": "drug_order",
                "date": "2026-10-01",
                "text": "Abacavir / lamivudine / dolutegravir fixed-dose tablet",
                "metadata": {
                    "mapping_codes": ["CIEL:165606", "CIEL:628", "CIEL:70056"],
                    "action": "NEW",
                },
            }
        ],
    )
    assert out.status == "checked"
    assert out.warnings == ()

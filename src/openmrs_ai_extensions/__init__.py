"""Lazy opt-in clinical enrichment and in-process medication-safety extensions.

Modules under this package are imported ONLY when named in
``OPENMRS_AI_ENABLED_ENRICHERS``.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from openmrs_ai_core.ports import ContextEnricher, MedicationSafetyChecker


def load_enabled_enrichers(enabled: Sequence[str]) -> Tuple[ContextEnricher, ...]:
    items = []
    for name in enabled:
        if name == "who_smart_hiv_kb":
            from .who_smart_hiv_kb import WhoSmartHivGuidelineEnricher

            items.append(WhoSmartHivGuidelineEnricher())
        elif name == "terminology_kb":
            from .terminology_kb import CielTerminologyEnricher

            items.append(CielTerminologyEnricher())
        elif name == "drug_safety_packs":
            continue
        else:
            raise ValueError(f"Unknown OpenMRS AI enricher: {name!r}")
    return tuple(items)


def load_safety_checker(enabled: Sequence[str]) -> MedicationSafetyChecker | None:
    if "drug_safety_packs" in enabled:
        from .drug_safety_packs import DdinterDrugSafetyChecker

        return DdinterDrugSafetyChecker()
    return None

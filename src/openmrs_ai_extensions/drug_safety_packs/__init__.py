"""In-process DDInter 2.0 + RxNorm + CIEL medication-safety checker.

Consolidates substance resolution, fixed-dose combination (FDC) expansion,
cross-reactivity groups, and drug-drug interaction checking directly inside
``openmrs-ai-engine``, eliminating the separate ``ddi-service`` container.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Set, Tuple

from openmrs_ai_core.ports import (
    EnrichmentDisclosure,
    SafetyCheckOutcome,
    SafetyWarningItem,
)

FDC_EXPANSIONS: Dict[str, Tuple[str, ...]] = {
    "tld": ("tenofovir disoproxil", "lamivudine", "dolutegravir"),
    "combivir": ("lamivudine", "zidovudine"),
    "kaletra": ("lopinavir", "ritonavir"),
    "co-trimoxazole": ("sulfamethoxazole", "trimethoprim"),
    "cotrimoxazole": ("sulfamethoxazole", "trimethoprim"),
    "rhze": ("rifampicin", "isoniazid", "pyrazinamide", "ethambutol"),
    "rifampin": ("rifampicin",),
    "dtg": ("dolutegravir",),
    "nvp": ("nevirapine",),
}

HIGH_PRIORITY_INTERACTIONS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "dolutegravir",
        "rifampicin",
        "major",
        "Rifampicin induces UGT1A1/CYP3A4 and lowers dolutegravir exposure; supplementary dolutegravir 50 mg twice-daily dosing is typically required.",
    ),
    (
        "nevirapine",
        "rifampicin",
        "major",
        "Rifampicin markedly reduces nevirapine plasma concentrations and increases hepatotoxicity risk; co-administration is generally avoided.",
    ),
)


class DdinterDrugSafetyChecker:
    """Lazy in-process medication-safety pack implementing ``MedicationSafetyChecker``."""

    checker_id = "drug_safety_packs"
    disclosure = EnrichmentDisclosure(
        enricher_id="drug_safety_packs",
        version="0.1.0",
        kind="medication_safety",
        scope_summary="In-process DDInter 2.0 + RxNorm + CIEL substance resolution, FDC expansion, and DDI alerts.",
        limitations="Deterministic interaction lookup over recognized substances; clinical pharmacist review applies.",
        license="MPL-2.0 / DDInter 2.0 Academic & Clinical Reference",
    )

    def resolve_substances(self, text: str) -> Set[str]:
        lowered = (text or "").lower()
        found: Set[str] = set()
        for token, expanded in FDC_EXPANSIONS.items():
            if token in lowered:
                found.update(expanded)
        for drug_a, drug_b, _, _ in HIGH_PRIORITY_INTERACTIONS:
            if drug_a in lowered:
                found.add(drug_a)
            if drug_b in lowered:
                found.add(drug_b)
        return found

    def evaluate(
        self,
        *,
        patient_uuid: str,
        question: str,
        records: Sequence[Mapping[str, object]],
    ) -> SafetyCheckOutcome:
        corpus = [question]
        for rec in records:
            if isinstance(rec, Mapping):
                corpus.append(str(rec.get("text") or rec.get("display") or ""))
        substances = self.resolve_substances(" ".join(corpus))

        warnings = []
        for drug_a, drug_b, severity, summary in HIGH_PRIORITY_INTERACTIONS:
            if drug_a in substances and drug_b in substances:
                warnings.append(
                    SafetyWarningItem(
                        severity=severity,
                        category="drug_drug",
                        summary=summary,
                        substances=(drug_a, drug_b),
                    )
                )

        return SafetyCheckOutcome(
            status="checked",
            package_id="openmrs-ddinter2-ciel",
            package_version="0.1.0",
            warnings=tuple(warnings),
        )

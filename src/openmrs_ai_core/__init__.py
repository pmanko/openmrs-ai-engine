"""Pure-stdlib domain core for OpenMRS ChartSearchAI clinical reasoning.

This package MUST remain importable under ``python -S`` with zero third-party
dependencies and zero imports from ``openmrs_ai_engine`` or ``openmrs_ai_extensions``.
"""

from __future__ import annotations

from .ports import (
    ContextEnricher,
    EnrichmentDisclosure,
    EnrichmentInput,
    EnrichmentOutput,
    MedicationSafetyChecker,
    SafetyCheckOutcome,
    SafetyWarningItem,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ContextEnricher",
    "EnrichmentDisclosure",
    "EnrichmentInput",
    "EnrichmentOutput",
    "MedicationSafetyChecker",
    "SafetyCheckOutcome",
    "SafetyWarningItem",
]

"""Pure-stdlib domain core for OpenMRS ChartSearchAI clinical reasoning.

This package MUST remain importable under ``python -S`` with zero third-party
dependencies and zero imports from ``openmrs_ai_engine`` or ``openmrs_ai_extensions``.
"""

from __future__ import annotations

from . import temporal
from .chart_serializer import render_chart
from .ports import (
    ContextEnricher,
    EnrichmentDisclosure,
    EnrichmentInput,
    EnrichmentOutput,
    MedicationSafetyChecker,
    SafetyCheckOutcome,
    SafetyWarningItem,
)
from .ranked_candidates import RefetchLedgerFn, resolve_ranked_hits_with_retry
from .table_blocks import (
    block_temporal_text_and_refs,
    citation_indices,
    enforce_product_citation_contract,
    normalize_product_blocks,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ContextEnricher",
    "EnrichmentDisclosure",
    "EnrichmentInput",
    "EnrichmentOutput",
    "MedicationSafetyChecker",
    "RefetchLedgerFn",
    "SafetyCheckOutcome",
    "SafetyWarningItem",
    "block_temporal_text_and_refs",
    "citation_indices",
    "enforce_product_citation_contract",
    "normalize_product_blocks",
    "render_chart",
    "resolve_ranked_hits_with_retry",
    "temporal",
]

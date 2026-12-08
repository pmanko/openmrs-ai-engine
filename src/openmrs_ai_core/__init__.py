"""Pure-stdlib domain core for OpenMRS ChartSearchAI clinical reasoning.

Re-exports the canonical stdlib-only core from ``med_agent_core`` while
preserving ``openmrs_ai_core`` import paths and ``python -S`` boundary checks.
"""

from __future__ import annotations

from med_agent_core import (
    CHART_MARKER,
    RECENT_CLINICAL_CORE_LIMIT,
    TURN_RECORDS_HEADER,
    ContextEnricher,
    EnrichmentDisclosure,
    EnrichmentInput,
    EnrichmentOutput,
    InconsistentSnapshotError,
    MedicationSafetyChecker,
    RefetchLedgerFn,
    SafetyCheckOutcome,
    SafetyWarningItem,
    block_temporal_text_and_refs,
    citation_indices,
    drop_oldest_completed_turns,
    enforce_product_citation_contract,
    is_mandatory_record,
    is_supplemental_record,
    normalize_product_blocks,
    rank_records_for_question,
    render_chart,
    requester_line,
    resolve_ranked_hits_with_retry,
    selection_query_text,
    split_chart_for_prefix,
    strip_citation_tokens,
    strip_prior_assistant_citations_and_coalesce,
    temporal,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CHART_MARKER",
    "ContextEnricher",
    "EnrichmentDisclosure",
    "EnrichmentInput",
    "EnrichmentOutput",
    "InconsistentSnapshotError",
    "MedicationSafetyChecker",
    "RECENT_CLINICAL_CORE_LIMIT",
    "RefetchLedgerFn",
    "SafetyCheckOutcome",
    "SafetyWarningItem",
    "TURN_RECORDS_HEADER",
    "block_temporal_text_and_refs",
    "citation_indices",
    "drop_oldest_completed_turns",
    "enforce_product_citation_contract",
    "is_mandatory_record",
    "is_supplemental_record",
    "normalize_product_blocks",
    "rank_records_for_question",
    "render_chart",
    "requester_line",
    "resolve_ranked_hits_with_retry",
    "selection_query_text",
    "split_chart_for_prefix",
    "strip_citation_tokens",
    "strip_prior_assistant_citations_and_coalesce",
    "temporal",
]

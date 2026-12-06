"""Per-turn QueryStore context assembly, token budgeting, and hexagonal enricher dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openmrs_ai_core import render_chart, resolve_ranked_hits_with_retry, temporal
from openmrs_ai_core.ports import ContextEnricher, EnrichmentInput, MedicationSafetyChecker

from .config import EngineConfig
from .patient_ledger_cache import PatientLedgerCache
from .profiles import CompiledExecutionPlan
from .prompt_loader import load_prompt
from .querystore_client import QueryStoreClient
from .southbound import SouthboundModelAdapter
from .tokenizers import get_exact_token_counter, infer_tokenizer_family


@dataclass
class AssembledTurnContext:
    patient_uuid: str
    question: str
    reference_date: str
    chart_text: str
    mappings: List[Dict[str, Any]]
    temporal_facts: Dict[str, Any]
    compact_temporal_text: str
    selected_records: List[Dict[str, Any]]
    excluded_record_count: int
    safety_status: str
    safety_wire: Dict[str, Any]
    messages: List[Dict[str, Any]]
    knowledge_lines: List[str] = field(default_factory=list)


def _normalize_inline_records(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records, 1):
        if not isinstance(rec, Mapping):
            continue
        item = dict(rec)
        if not item.get("resourceType"):
            item["resourceType"] = "InlineRecord"
        if not item.get("resourceUuid"):
            item["resourceUuid"] = f"inline-{idx}"
        normalized.append(item)
    return normalized


def _extract_last_user_question(messages: Sequence[Mapping[str, Any]]) -> str:
    for msg in reversed(messages):
        if str(msg.get("role") or "").lower() == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return "\n".join(
                    str(p.get("text") or "") for p in content if isinstance(p, Mapping)
                ).strip()
    return str(messages[-1].get("content") or "").strip() if messages else ""


def _render_extra_references(
    extra_ref_items: Sequence[Tuple[str, Mapping[str, Any]]],
    start_idx: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    knowledge_lines: List[str] = []
    extra_mappings: List[Dict[str, Any]] = []
    next_idx = start_idx
    for default_source, item in extra_ref_items:
        ref_idx = next_idx
        next_idx += 1
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("text") or "").strip()
        url = str(item.get("url") or (item.get("provenance") or {}).get("url") or "").strip()
        line = (
            f"[{ref_idx}] KnowledgeReference — {title}: {snippet}"
            if title
            else f"[{ref_idx}] KnowledgeReference — {snippet}"
        )
        if url:
            line += f" ({url})"
        knowledge_lines.append(line)
        extra_mappings.append(
            {
                "index": ref_idx,
                "source": item.get("source") or default_source,
                "sourceId": item.get("sourceId"),
                "resourceType": item.get("resourceType") or "KnowledgeReference",
                "resourceUuid": item.get("resourceUuid") or f"kb-{ref_idx}",
                "date": item.get("date"),
                "title": title,
                "text": snippet,
                "provenance": dict(item.get("provenance") or ({"url": url} if url else {})),
            }
        )
    return knowledge_lines, extra_mappings


def _build_system_prompt(
    *,
    prompt_name: str,
    chart_text: str,
    compact_temporal_text: str,
    enricher_blocks: Sequence[str],
    knowledge_lines: Sequence[str],
) -> str:
    sections = [load_prompt(prompt_name)]
    if chart_text:
        sections.append("Patient chart records:\n" + chart_text.rstrip())
    if knowledge_lines:
        sections.append("Reference knowledge:\n" + "\n".join(knowledge_lines))
    if compact_temporal_text:
        sections.append("Deterministic temporal facts:\n" + compact_temporal_text.strip())
    for blk in enricher_blocks:
        if blk and blk.strip():
            sections.append(blk.strip())
    return "\n\n".join(sections)


async def assemble_turn_context(
    *,
    patient_uuid: str,
    raw_messages: Sequence[Mapping[str, Any]],
    request_context: Optional[Mapping[str, Any]],
    plan: CompiledExecutionPlan,
    config: EngineConfig,
    querystore: QueryStoreClient,
    ledger_cache: PatientLedgerCache,
    southbound: SouthboundModelAdapter,
    enabled_enrichers: Sequence[ContextEnricher],
    safety_checker: Optional[MedicationSafetyChecker],
) -> AssembledTurnContext:
    ctx = dict(request_context or {})
    question = _extract_last_user_question(raw_messages)

    inline_raw = ctx.get("records")
    fetched_from_querystore = False
    if isinstance(inline_raw, list) and inline_raw:
        all_records = _normalize_inline_records(inline_raw)
    elif patient_uuid and (config.querystore_username or bool(ctx.get("use_querystore"))):
        ledger = await ledger_cache.get_or_fetch(patient_uuid, querystore)
        all_records = [dict(r) for r in ledger.records]
        fetched_from_querystore = True
    else:
        all_records = []

    selected_records = list(all_records)
    chart_text, mappings = render_chart(selected_records)

    effective_ref_date = (
        str(ctx.get("referenceDate") or ctx.get("reference_date") or config.reference_date or "").strip()
    )
    if not effective_ref_date and chart_text:
        effective_ref_date = temporal.resolve_anchor(
            "latest_record", chart_text, timezone_name=config.timezone
        ) or ""

    temporal_facts = (
        temporal.build_temporal_facts(chart_text, effective_ref_date or None)
        if chart_text
        else {}
    )
    compact_temporal_text = (
        temporal.render_temporal_facts(temporal_facts, profile="compact")
        if temporal_facts
        else ""
    )

    enricher_blocks: List[str] = []
    extra_ref_items: List[Tuple[str, Mapping[str, Any]]] = []
    citation_map = {str(m["index"]): m for m in mappings}
    tok_counter = get_exact_token_counter(infer_tokenizer_family(plan.resolved_backend_model))
    enrichment_input = EnrichmentInput(
        patient_uuid=patient_uuid,
        question=question,
        records=tuple(selected_records),
        citation_map=citation_map,
        conversation=tuple(
            {"role": str(m.get("role") or ""), "content": str(m.get("content") or "")}
            for m in raw_messages
        ),
        max_tokens=max(512, plan.context_window // 4),
        token_counter=tok_counter,
    )
    for enricher in enabled_enrichers:
        out = enricher.enrich(enrichment_input)
        if out is None:
            continue
        if out.prompt_block and out.prompt_block.strip():
            block_text = (
                f"{out.heading}:\n{out.prompt_block.strip()}"
                if out.heading and out.heading.strip()
                else out.prompt_block.strip()
            )
            enricher_blocks.append(block_text)
        for item in out.new_references:
            extra_ref_items.append((enricher.enricher_id, item))

    safety_wire: Dict[str, Any] = {
        "schema_version": "1.0",
        "status": "unavailable",
        "warnings": [],
        "issues": [],
    }
    safety_status = "unavailable"
    if safety_checker is not None:
        eval_kwargs: Dict[str, Any] = {
            "patient_uuid": patient_uuid,
            "question": question,
            "records": selected_records,
        }
        try:
            sig = inspect.signature(safety_checker.evaluate)
            if "reference_date" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                eval_kwargs["reference_date"] = effective_ref_date or None
        except (TypeError, ValueError):
            pass
        outcome = safety_checker.evaluate(**eval_kwargs)
        safety_wire = outcome.to_wire_dict()
        safety_status = outcome.status
        if outcome.prompt_facts_block and outcome.prompt_facts_block.strip():
            enricher_blocks.append(outcome.prompt_facts_block.strip())
        for item in outcome.drug_references:
            extra_ref_items.append((safety_checker.checker_id, item))

    knowledge_lines, extra_mappings = _render_extra_references(
        extra_ref_items, len(mappings) + 1
    )
    mappings = mappings + extra_mappings

    convo_messages = [
        dict(m) for m in raw_messages if str(m.get("role") or "").lower() != "system"
    ]
    if not convo_messages:
        convo_messages = [{"role": "user", "content": question}]

    input_budget = max(1024, plan.context_window - plan.reserved_output_tokens)
    sys_content = _build_system_prompt(
        prompt_name=plan.answer_prompt,
        chart_text=chart_text,
        compact_temporal_text=compact_temporal_text,
        enricher_blocks=enricher_blocks,
        knowledge_lines=knowledge_lines,
    )
    messages = [{"role": "system", "content": sys_content}, *convo_messages]

    excluded_count = 0
    estimated_tokens = await southbound.count_chat_tokens(plan.resolved_backend_model, messages)
    if estimated_tokens > input_budget and selected_records:
        # Step 1: if QueryStore hybrid ranked search is available, prioritize top hits first
        if fetched_from_querystore and question:
            try:
                hits = await querystore.search_patient_records(patient_uuid, question, limit=40)

                async def _refetch() -> List[Dict[str, Any]]:
                    fresh = await ledger_cache.get_or_fetch(patient_uuid, querystore)
                    return [dict(r) for r in fresh.records]

                prioritized = await resolve_ranked_hits_with_retry(hits, all_records, _refetch)
                if prioritized:
                    selected_records = prioritized
            except Exception:
                pass
        # Step 2: trim oldest trailing records until prompt fits budget cleanly, and always rebuild
        # chart, mappings, temporal facts, knowledge indices, and messages for selected_records.
        while True:
            trimmed_chart, trimmed_mappings = render_chart(selected_records)
            trimmed_temporal = (
                temporal.build_temporal_facts(trimmed_chart, effective_ref_date or None)
                if trimmed_chart
                else {}
            )
            trimmed_compact = (
                temporal.render_temporal_facts(trimmed_temporal, profile="compact")
                if trimmed_temporal
                else ""
            )
            reindexed_kb_lines, reindexed_kb_mappings = _render_extra_references(
                extra_ref_items, len(trimmed_mappings) + 1
            )
            sys_try = _build_system_prompt(
                prompt_name=plan.answer_prompt,
                chart_text=trimmed_chart,
                compact_temporal_text=trimmed_compact,
                enricher_blocks=enricher_blocks,
                knowledge_lines=reindexed_kb_lines,
            )
            try_msgs = [{"role": "system", "content": sys_try}, *convo_messages]
            if (
                len(selected_records) <= 1
                or await southbound.count_chat_tokens(plan.resolved_backend_model, try_msgs) <= input_budget
            ):
                chart_text = trimmed_chart
                temporal_facts = trimmed_temporal
                compact_temporal_text = trimmed_compact
                knowledge_lines = reindexed_kb_lines
                mappings = trimmed_mappings + reindexed_kb_mappings
                messages = try_msgs
                break
            selected_records = selected_records[:-1]
        excluded_count = max(0, len(all_records) - len(selected_records))

    return AssembledTurnContext(
        patient_uuid=patient_uuid,
        question=question,
        reference_date=effective_ref_date,
        chart_text=chart_text,
        mappings=mappings,
        temporal_facts=temporal_facts,
        compact_temporal_text=compact_temporal_text,
        selected_records=selected_records,
        excluded_record_count=excluded_count,
        safety_status=safety_status,
        safety_wire=safety_wire,
        messages=messages,
        knowledge_lines=knowledge_lines,
    )

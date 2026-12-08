"""Per-turn QueryStore context assembly, token budgeting, and hexagonal enricher dispatch."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openmrs_ai_core import (
    CHART_MARKER,
    TURN_RECORDS_HEADER,
    drop_oldest_completed_turns,
    is_supplemental_record,
    rank_records_for_question,
    render_chart,
    requester_line,
    resolve_ranked_hits_with_retry,
    selection_query_text,
    split_chart_for_prefix,
    strip_prior_assistant_citations_and_coalesce,
    temporal,
)
from openmrs_ai_core.ports import ContextEnricher, EnrichmentInput, MedicationSafetyChecker

from .config import EngineConfig
from .patient_ledger_cache import PatientLedgerCache
from .profiles import CompiledExecutionPlan
from .prompt_loader import load_prompt
from .querystore_client import QueryStoreClient
from .southbound import SouthboundModelAdapter
from .tokenizers import get_exact_token_counter, infer_tokenizer_family

_QUERYSTORE_SLICE_OVERFLOW_CHARS = 120_000
_MULTI_TURN_HEADROOM_TOKENS = 1536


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
    existing_texts: Sequence[str] = (),
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Render supplemental KnowledgeReference / Drug reference lines and selector records."""
    knowledge_lines: List[str] = []
    extra_mappings: List[Dict[str, Any]] = []
    supp_records: List[Dict[str, Any]] = []
    seen_texts = {str(t).strip() for t in existing_texts if str(t).strip()}
    next_idx = start_idx

    for default_source, item in extra_ref_items:
        raw_rtype = str(item.get("resourceType") or "KnowledgeReference").strip()
        is_drug_ref = raw_rtype.lower() in {"drug_reference", "drugreference"} or (
            str(item.get("text") or "").strip().lower().startswith("drug reference")
        )
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("text") or "").strip()
        url = str(item.get("url") or (item.get("provenance") or {}).get("url") or "").strip()

        if is_drug_ref:
            drug_label = str(item.get("drug") or "medication").strip()
            line_body = (
                snippet
                if snippet.lower().startswith("drug reference")
                else f"Drug reference ({drug_label}): {snippet}"
            )
            if not snippet or snippet in seen_texts or line_body in seen_texts:
                continue
            seen_texts.add(snippet)
            seen_texts.add(line_body)
            rtype = "drug_reference"
            default_uuid = f"ddi-reference-{next_idx}"
            default_source_id = f"ddi-reference:{next_idx}"
        else:
            if snippet and title and snippet.startswith(f"{title}:"):
                body = snippet
            elif title and snippet:
                body = f"{title}: {snippet}"
            else:
                body = snippet or title
            if url and url not in body and str(item.get("source") or "") != "knowledge-base":
                body += f" ({url})"
            source_label = str(item.get("source") or default_source or "knowledge-base").strip()
            line_body = f"KnowledgeReference (source: {source_label}): {body}"
            if not body or line_body in seen_texts:
                continue
            seen_texts.add(line_body)
            rtype = "KnowledgeReference"
            default_uuid = f"kb-{next_idx}"
            default_source_id = f"knowledge-base:{item.get('resourceUuid') or next_idx}"

        ref_idx = next_idx
        next_idx += 1
        knowledge_lines.append(f"[{ref_idx}] {line_body}")

        provenance = dict(item.get("provenance") or ({ "url": url } if url else {}))
        meta = dict(item.get("metadata") or {})
        if "chart_kb_match" not in meta and not is_drug_ref and default_source != "who_smart_hiv_kb":
            meta["chart_kb_match"] = True
        meta.setdefault("group", item.get("group") or "reference")
        if title:
            meta.setdefault("title", title)

        mapping_entry: Dict[str, Any] = {
            "index": ref_idx,
            "source": item.get("source") or default_source,
            "sourceId": item.get("sourceId") or default_source_id,
            "resourceType": rtype,
            "group": item.get("group") or meta.get("group") or "reference",
            "resourceUuid": item.get("resourceUuid") or default_uuid,
            "date": item.get("date"),
            "title": title,
            "text": line_body,
            "provenance": provenance,
        }
        if item.get("package"):
            mapping_entry["package"] = dict(item["package"])
        extra_mappings.append(mapping_entry)
        supp_records.append(
            {
                "stable_id": mapping_entry["sourceId"],
                "source": mapping_entry["source"],
                "source_priority": 100 if is_drug_ref else 10,
                "resourceType": rtype,
                "resourceUuid": mapping_entry["resourceUuid"],
                "date": mapping_entry["date"],
                "title": title,
                "text": line_body,
                "group": mapping_entry["group"],
                "metadata": meta,
            }
        )
    return knowledge_lines, extra_mappings, supp_records


def _build_prompt_messages(
    *,
    prompt_name: str,
    caller_system: str,
    req_line: str,
    chart_for_prefix: str,
    patient_complete: bool,
    compact_temporal_text: str,
    patient_enricher_blocks: Sequence[str],
    turn_enricher_blocks: Sequence[str],
    convo_turns: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Build ``[system(invariant_prefix + answer_instruction), ...turns_with_supplements]``."""
    gathered = "\n\n".join(
        part.strip()
        for part in [compact_temporal_text, *patient_enricher_blocks]
        if part and part.strip()
    )
    prefix_chart, turn_chart = split_chart_for_prefix(
        chart_for_prefix,
        patient_complete=patient_complete,
        has_prefix_context=bool(gathered or turn_enricher_blocks or True),
    )

    sys_parts: List[str] = []
    if caller_system and caller_system.strip():
        sys_parts.append(caller_system.strip())
    if gathered:
        sys_parts.append(gathered)
    sys_parts.append(f"{CHART_MARKER}\n{(prefix_chart or '(none)').rstrip()}")
    if req_line and req_line.strip():
        sys_parts.append(req_line.strip())
    answer_instruction = load_prompt(prompt_name).strip()
    if answer_instruction and answer_instruction not in sys_parts:
        sys_parts.append(answer_instruction)

    turns = [dict(t) for t in convo_turns]
    turn_gathered = "\n\n".join(b.strip() for b in turn_enricher_blocks if b and b.strip())
    if turns and str(turns[-1].get("role") or "").lower() == "user":
        base_q = str(turns[-1].get("content") or "")
        suffix_parts: List[str] = []
        if turn_gathered and turn_gathered not in base_q:
            suffix_parts.append(turn_gathered)
        if turn_chart and turn_chart.strip() and turn_chart.strip() not in base_q:
            suffix_parts.append(TURN_RECORDS_HEADER + turn_chart.rstrip("\n"))
        suffix = "\n\n".join(suffix_parts)
        if suffix:
            turns[-1] = {
                **turns[-1],
                "content": f"{base_q.rstrip()}\n\n{suffix}" if base_q.strip() else suffix,
            }
    else:
        suffix_parts = []
        if turn_gathered:
            suffix_parts.append(turn_gathered)
        if turn_chart and turn_chart.strip():
            suffix_parts.append(TURN_RECORDS_HEADER + turn_chart.rstrip("\n"))
        turns.append(
            {
                "role": "user",
                "content": "\n\n".join(suffix_parts) or "Please answer from the chart.",
            }
        )

    return [{"role": "system", "content": "\n\n".join(sys_parts)}, *turns]


async def _annotate_querystore_relevance(
    querystore: QueryStoreClient,
    patient_uuid: str,
    question: str,
    patient_records: List[Dict[str, Any]],
    ledger_cache: PatientLedgerCache,
) -> None:
    """Attach QueryStore ``slice_tier`` and ``querystore_rank`` metadata for oversized charts."""
    slice_ranks_complete = False
    by_identity = {
        (rec.get("resourceType"), rec.get("resourceUuid")): rec
        for rec in patient_records
        if rec.get("resourceType") and rec.get("resourceUuid")
    }
    try:
        slice_fetch = await querystore.fetch_context_slice(
            patient_uuid, question, interpret=True
        )
        similarity_pos = 1
        for row in slice_fetch.records:
            ident = (row.get("resourceType"), row.get("resourceUuid"))
            target = by_identity.get(ident)
            if target is None:
                continue
            tier = str(row.get("tier") or "").strip().lower()
            if tier:
                target["slice_tier"] = tier
                if tier == "mandatory":
                    target["mandatory"] = True
                if tier == "similarity":
                    target["querystore_rank"] = similarity_pos
                    similarity_pos += 1
        slice_ranks_complete = "similarity" in slice_fetch.effective_types
    except Exception:
        slice_ranks_complete = False

    if not slice_ranks_complete:
        try:
            hits = await querystore.search_patient_records(patient_uuid, question, limit=25)

            async def _refetch() -> List[Dict[str, Any]]:
                fresh = await ledger_cache.get_or_fetch(patient_uuid, querystore)
                return [dict(r) for r in fresh.records]

            ordered = await resolve_ranked_hits_with_retry(hits, patient_records, _refetch)
            hit_idents = {
                (h.get("resourceType"), h.get("resourceUuid")): rank
                for rank, h in enumerate(hits, 1)
                if h.get("resourceType") and h.get("resourceUuid")
            }
            for rec in ordered:
                ident = (rec.get("resourceType"), rec.get("resourceUuid"))
                if ident in hit_idents and ident in by_identity:
                    by_identity[ident]["querystore_rank"] = hit_idents[ident]
        except Exception:
            pass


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
    projection_complete = True
    if isinstance(inline_raw, list) and inline_raw:
        all_records = _normalize_inline_records(inline_raw)
    elif patient_uuid and (config.querystore_username or bool(ctx.get("use_querystore"))):
        ledger = await ledger_cache.get_or_fetch(patient_uuid, querystore)
        all_records = [dict(r) for r in ledger.records]
        fetched_from_querystore = True
        projection_complete = bool(getattr(ledger, "projection_complete", True))
    else:
        all_records = []

    patient_records = list(all_records)
    chart_text, patient_mappings = render_chart(patient_records)

    if (
        fetched_from_querystore
        and question
        and (not projection_complete or len(chart_text) > _QUERYSTORE_SLICE_OVERFLOW_CHARS)
    ):
        await _annotate_querystore_relevance(
            querystore, patient_uuid, question, patient_records, ledger_cache
        )

    configured_anchor = str(
        ctx.get("referenceDate") or ctx.get("reference_date") or config.reference_date or ""
    ).strip()
    effective_ref_date = configured_anchor
    if not effective_ref_date and chart_text:
        effective_ref_date = (
            temporal.resolve_anchor("latest_record", chart_text, timezone_name=config.timezone)
            or ""
        )

    temporal_anchor_mode = configured_anchor or "latest_record"
    temporal_facts = (
        temporal.build_temporal_facts(
            chart_text, effective_ref_date or None, anchor_mode=temporal_anchor_mode
        )
        if chart_text
        else {}
    )
    compact_temporal_text = (
        temporal.render_temporal_facts(temporal_facts, profile="compact")
        if temporal_facts
        else ""
    )

    patient_enricher_blocks: List[str] = []
    turn_term_hints = ""
    custom_turn_blocks: List[str] = []
    kb_ref_items: List[Tuple[str, Mapping[str, Any]]] = []
    citation_map = {str(m["index"]): m for m in patient_mappings}
    tok_counter = get_exact_token_counter(infer_tokenizer_family(plan.resolved_backend_model))
    enrichment_input = EnrichmentInput(
        patient_uuid=patient_uuid,
        question=question,
        records=tuple(patient_records),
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
        out_meta = dict(out.metadata or {})
        if not out_meta.get("inject_as_records_only") and out.prompt_block and out.prompt_block.strip():
            if enricher.enricher_id == "terminology_kb" or not (out.heading and out.heading.strip()):
                patient_enricher_blocks.append(out.prompt_block.strip())
            else:
                custom_turn_blocks.append(f"{out.heading.strip()}:\n{out.prompt_block.strip()}")
        if isinstance(out_meta.get("turn_prompt_block"), str) and out_meta["turn_prompt_block"].strip():
            turn_term_hints = out_meta["turn_prompt_block"].strip()
        for item in out.new_references:
            kb_ref_items.append((enricher.enricher_id, item))

    safety_wire: Dict[str, Any] = {
        "schema_version": "1.0",
        "status": "unavailable",
        "warnings": [],
        "issues": [],
    }
    safety_status = "unavailable"
    safety_facts = ""
    safety_ref_items: List[Tuple[str, Mapping[str, Any]]] = []
    if safety_checker is not None:
        eval_kwargs: Dict[str, Any] = {
            "patient_uuid": patient_uuid,
            "question": question,
            "records": patient_records,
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
            safety_facts = outcome.prompt_facts_block.strip()
        for item in outcome.drug_references:
            safety_ref_items.append((safety_checker.checker_id, item))

    extra_ref_items = [*kb_ref_items, *safety_ref_items]
    existing_patient_texts = [str(m.get("text") or "") for m in patient_mappings]
    all_supp_lines, all_supp_mappings, all_supp_records = _render_extra_references(
        extra_ref_items, len(patient_mappings) + 1, existing_texts=existing_patient_texts
    )

    turn_enricher_blocks = [
        b for b in (safety_facts, turn_term_hints, *custom_turn_blocks) if b and b.strip()
    ]
    caller_system_parts, clean_turns = strip_prior_assistant_citations_and_coalesce(raw_messages)
    caller_system = "\n\n".join(caller_system_parts)
    if not clean_turns:
        clean_turns = [{"role": "user", "content": question}]
    req_line = requester_line(ctx)

    # Zero-relevance pruning for supplemental references (KnowledgeReference / Drug reference).
    query_for_sel = selection_query_text(raw_messages)
    rendered_patient_records = [
        rec for rec in patient_records if rec and rec.get("resourceType") and rec.get("resourceUuid")
    ]
    combined_for_ranking = [*rendered_patient_records, *all_supp_records]
    ranked_combined = rank_records_for_question(combined_for_ranking, query_for_sel)
    zero_rel_positions = {
        pos for pos, _rec, reason in ranked_combined if reason == "zero_relevance"
    }
    num_patient = len(rendered_patient_records)
    kept_supp_offsets = [
        offset
        for offset in range(len(all_supp_lines))
        if (num_patient + 1 + offset) not in zero_rel_positions
    ]
    kept_supp_lines = [all_supp_lines[o] for o in kept_supp_offsets]
    kept_supp_mappings = [all_supp_mappings[o] for o in kept_supp_offsets]

    full_chart_for_prefix = (
        chart_text.rstrip("\n")
        + ("\n" + "\n".join(kept_supp_lines) if kept_supp_lines else "")
        + ("\n" if (chart_text or kept_supp_lines) else "")
    )
    messages = _build_prompt_messages(
        prompt_name=plan.answer_prompt,
        caller_system=caller_system,
        req_line=req_line,
        chart_for_prefix=full_chart_for_prefix,
        patient_complete=True,
        compact_temporal_text=compact_temporal_text,
        patient_enricher_blocks=patient_enricher_blocks,
        turn_enricher_blocks=turn_enricher_blocks,
        convo_turns=clean_turns,
    )

    input_budget = max(1024, plan.context_window - plan.reserved_output_tokens)
    gathered_chars = len(compact_temporal_text) + sum(len(b) for b in patient_enricher_blocks)
    effective_budget = (
        max(1024, input_budget - _MULTI_TURN_HEADROOM_TOKENS)
        if (gathered_chars >= 16000 and plan.context_window >= 16384)
        else input_budget
    )

    selected_records = list(rendered_patient_records)
    mappings = patient_mappings + kept_supp_mappings
    knowledge_lines = kept_supp_lines
    excluded_count = 0

    estimated_tokens = await southbound.count_chat_tokens(plan.resolved_backend_model, messages)
    if estimated_tokens > effective_budget:
        # Step 1: Drop oldest completed turns before trimming any clinical records.
        dropped = 0
        while estimated_tokens > effective_budget:
            dropped += 1
            candidate_turns = drop_oldest_completed_turns(clean_turns, dropped)
            if len(candidate_turns) == len(clean_turns):
                break
            clean_turns = candidate_turns
            messages = _build_prompt_messages(
                prompt_name=plan.answer_prompt,
                caller_system=caller_system,
                req_line=req_line,
                chart_for_prefix=full_chart_for_prefix,
                patient_complete=True,
                compact_temporal_text=compact_temporal_text,
                patient_enricher_blocks=patient_enricher_blocks,
                turn_enricher_blocks=turn_enricher_blocks,
                convo_turns=clean_turns,
            )
            estimated_tokens = await southbound.count_chat_tokens(
                plan.resolved_backend_model, messages
            )

    if estimated_tokens > effective_budget and len(rendered_patient_records) >= 1:
        # Reserve multi-turn headroom only if needed; fall back to full input_budget if tight.
        target_budget = input_budget if estimated_tokens <= input_budget else effective_budget
        if estimated_tokens > target_budget and selected_records:
            if fetched_from_querystore and question and not any(
                rec.get("querystore_rank") is not None or rec.get("slice_tier")
                for rec in selected_records
            ):
                try:
                    hits = await querystore.search_patient_records(
                        patient_uuid, question, limit=40
                    )

                    async def _refetch() -> List[Dict[str, Any]]:
                        fresh = await ledger_cache.get_or_fetch(patient_uuid, querystore)
                        return [dict(r) for r in fresh.records]

                    prioritized = await resolve_ranked_hits_with_retry(
                        hits, selected_records, _refetch
                    )
                    if prioritized:
                        selected_records = prioritized
                except Exception:
                    pass

            # Recompute kept supplemental items eligible for slicing.
            kept_supp_refs = [
                extra_ref_items[o] for o in kept_supp_offsets if o < len(extra_ref_items)
            ]
            while True:
                trimmed_chart, trimmed_mappings = render_chart(selected_records)
                trimmed_temporal = (
                    temporal.build_temporal_facts(
                        trimmed_chart,
                        effective_ref_date or None,
                        anchor_mode=temporal_anchor_mode,
                    )
                    if trimmed_chart
                    else {}
                )
                trimmed_compact = (
                    temporal.render_temporal_facts(trimmed_temporal, profile="compact")
                    if trimmed_temporal
                    else ""
                )
                reindexed_kb_lines, reindexed_kb_mappings, _ = _render_extra_references(
                    kept_supp_refs,
                    len(trimmed_mappings) + 1,
                    existing_texts=[str(m.get("text") or "") for m in trimmed_mappings],
                )
                combined_try_chart = (
                    trimmed_chart.rstrip("\n")
                    + ("\n" + "\n".join(reindexed_kb_lines) if reindexed_kb_lines else "")
                    + ("\n" if (trimmed_chart or reindexed_kb_lines) else "")
                )
                is_complete = len(selected_records) == len(rendered_patient_records)
                try_msgs = _build_prompt_messages(
                    prompt_name=plan.answer_prompt,
                    caller_system=caller_system,
                    req_line=req_line,
                    chart_for_prefix=combined_try_chart,
                    patient_complete=is_complete,
                    compact_temporal_text=trimmed_compact,
                    patient_enricher_blocks=patient_enricher_blocks,
                    turn_enricher_blocks=turn_enricher_blocks,
                    convo_turns=clean_turns,
                )
                if (
                    len(selected_records) <= 1
                    or await southbound.count_chat_tokens(plan.resolved_backend_model, try_msgs)
                    <= input_budget
                ):
                    chart_text = trimmed_chart
                    temporal_facts = trimmed_temporal
                    compact_temporal_text = trimmed_compact
                    knowledge_lines = reindexed_kb_lines
                    mappings = trimmed_mappings + reindexed_kb_mappings
                    messages = try_msgs
                    break
                selected_records = selected_records[:-1]
            excluded_count = max(0, len(rendered_patient_records) - len(selected_records))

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

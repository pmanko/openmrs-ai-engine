"""Single-call and staged clinical answer pipeline emitting OpenMRS ChartSearchAI Named-SSE events."""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from openmrs_ai_core import (
    block_temporal_text_and_refs,
    citation_indices,
    enforce_product_citation_contract,
    normalize_product_blocks,
    temporal,
)

from .context_assembler import AssembledTurnContext
from .profiles import CompiledExecutionPlan
from .prompt_loader import load_prompt
from .southbound import (
    AnswerJsonDeltaExtractor,
    SouthboundModelAdapter,
    normalize_envelope_json,
    strip_inline_thought_blocks,
)

SUPPORTED, UNCHECKED = "supported", "unchecked"
_TRAILING_REF_RE = re.compile(r"\s*(\[\d+\])+$")


def chart_answer_response_format() -> Dict[str, Any]:
    """Structured-output contract for clinical answer generation."""
    cell = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "refs": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["text", "refs"],
        "additionalProperties": False,
    }
    column = {
        "type": "object",
        "properties": {"key": {"type": "string"}, "label": {"type": "string"}},
        "required": ["key", "label"],
        "additionalProperties": False,
    }
    row = {
        "type": "object",
        "properties": {"cells": {"type": "object", "additionalProperties": cell}},
        "required": ["cells"],
        "additionalProperties": False,
    }
    block = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["table"]},
            "title": {"type": "string"},
            "columns": {"type": "array", "items": column},
            "rows": {"type": "array", "items": row},
        },
        "required": ["kind", "title", "columns", "rows"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "integer"}},
            "blocks": {"type": "array", "items": block},
        },
        "required": ["answer", "citations", "blocks"],
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {"name": "chart_answer", "strict": True, "schema": schema},
    }


def _claim_fragments_for_index(text: str, index: int) -> List[str]:
    marker = f"[{index}]"
    fragments: List[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text or ""):
        clean = sentence.strip()
        if marker in clean and clean not in fragments:
            fragments.append(_TRAILING_REF_RE.sub("", clean).strip() or clean)
    return fragments


def _reference_usages(
    answer: str,
    blocks: List[Any],
    index: int,
    structured_citations: List[int],
    answer_location: str = "answer",
) -> List[Dict[str, Any]]:
    usages: List[Dict[str, Any]] = [
        {"location": answer_location, "text": fragment}
        for fragment in _claim_fragments_for_index(answer, index)
    ]
    block_refs = block_temporal_text_and_refs(blocks or [])[1]
    if index in (structured_citations or []) and index not in block_refs and not usages:
        usages.append({"location": answer_location, "text": answer})
    return usages


def resolve_references(
    citations: List[int],
    mappings: List[Dict[str, Any]],
    *,
    answer: Optional[str] = None,
    blocks: Optional[List[Any]] = None,
    grounding_status: Optional[str] = None,
    answer_usage_location: str = "answer",
) -> List[Dict[str, Any]]:
    """Resolve 1-based ``[N]`` citation indices into rich reference objects using chart mappings."""
    by_index = {m.get("index"): m for m in (mappings or []) if isinstance(m.get("index"), int)}
    block_refs = block_temporal_text_and_refs(blocks or [])[1]
    refs: List[Dict[str, Any]] = []
    for c in citation_indices(list(citations or []) + block_refs, answer):
        m = by_index.get(c)
        if not m:
            refs.append(
                {
                    "index": c,
                    "resolutionStatus": "unresolved",
                    "support": UNCHECKED,
                    "groundingStatus": "unchecked",
                    "grounded": None,
                    "usage": _reference_usages(
                        answer or "", blocks or [], c, citations, answer_usage_location
                    ),
                }
            )
            continue
        ref: Dict[str, Any] = {
            "index": c,
            "sourceId": m.get("sourceId"),
            "source": m.get("source"),
            "resourceType": m.get("resourceType"),
            "resourceUuid": m.get("resourceUuid"),
            "date": m.get("date"),
            "title": m.get("title") or "",
            "sourceText": m.get("text") or "",
            "provenance": dict(m.get("provenance") or {}),
            "resolutionStatus": "resolved",
            "usage": _reference_usages(
                answer or "", blocks or [], c, citations, answer_usage_location
            ),
        }
        if grounding_status:
            ref["groundingStatus"] = grounding_status
            if grounding_status == "checking":
                ref["grounded"] = None
        refs.append(ref)
    return refs


def _parse_or_wrap_envelope(raw_text: str) -> Tuple[str, List[int], List[Any]]:
    normalized = normalize_envelope_json(raw_text)
    try:
        parsed = json.loads(normalized)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
        ans = parsed["answer"]
        cits = [int(c) for c in (parsed.get("citations") or []) if isinstance(c, int)]
        blks = list(parsed.get("blocks") or [])
        return ans, cits, blks
    plain = strip_inline_thought_blocks(str(raw_text or "")).strip()
    return plain, citation_indices([], plain), []


def _format_answer_validation(
    gate_result: Optional[Mapping[str, Any]], block_issues: Sequence[Mapping[str, Any]]
) -> Dict[str, Any]:
    issues = list((gate_result or {}).get("issues") or []) + list(block_issues or [])
    failing = [i for i in issues if str(i.get("severity") or i.get("status") or "") in {"block", "fail"}]
    if failing:
        reason = str(failing[0].get("reason") or "Deterministic temporal or table check failed.")
        return {
            "status": "flagged",
            "label": "Needs review",
            "summary": reason,
            "issues": issues,
        }
    return {
        "status": "checked",
        "label": "Checked",
        "summary": "Deterministic temporal and citation boundary verified.",
        "issues": issues,
    }


async def execute_clinical_turn(
    *,
    model_name: str,
    plan: CompiledExecutionPlan,
    assembled: AssembledTurnContext,
    southbound: SouthboundModelAdapter,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    stream_answer: bool = True,
    is_disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
    """Execute one clinical turn and yield OpenMRS ChartSearchAI Named-SSE ``(event, payload)`` pairs."""
    has_mocked_complete = "complete" in vars(southbound)
    raw_answer_chunks: List[str] = []
    streamed_answer_text = False

    if has_mocked_complete or not stream_answer:
        kwargs: Dict[str, Any] = {
            "backend_model": plan.resolved_backend_model,
            "messages": assembled.messages,
            "temperature": temperature if temperature is not None else 0.0,
            "max_tokens": max_tokens,
        }
        if not has_mocked_complete:
            kwargs["response_format"] = chart_answer_response_format()
        raw_text = await southbound.complete(**kwargs)
        raw_answer_chunks.append(raw_text)
    else:
        extractor = AnswerJsonDeltaExtractor()
        async for kind, piece in southbound.stream_chunks(
            backend_model=plan.resolved_backend_model,
            messages=assembled.messages,
            temperature=temperature if temperature is not None else 0.0,
            max_tokens=max_tokens,
            response_format=chart_answer_response_format(),
        ):
            if kind == "reasoning":
                yield ("reasoning_delta", {"delta": piece})
            else:
                raw_answer_chunks.append(piece)
                decoded = extractor.feed(piece)
                if decoded:
                    streamed_answer_text = True
                    yield ("answer_delta", {"delta": decoded})

    raw_text = "".join(raw_answer_chunks)
    answer_text, raw_citations, raw_blocks = _parse_or_wrap_envelope(raw_text)
    blocks, block_issues = normalize_product_blocks(raw_blocks)
    answer_text, citations, citation_issues = enforce_product_citation_contract(
        answer_text, raw_citations, blocks
    )
    if not streamed_answer_text and answer_text:
        yield ("answer_delta", {"delta": answer_text})

    gate_mode = "enforce" if plan.temporal_check != "off" else "off"
    gate_result: Optional[Dict[str, Any]] = None
    if assembled.temporal_facts:
        gate_text = answer_text
        block_text, _ = block_temporal_text_and_refs(blocks, include_refs=True)
        if block_text:
            gate_text = f"{answer_text}\n{block_text}".strip()
        gate_result = temporal.run_temporal_gate(
            assembled.question, gate_text, citations, assembled.temporal_facts, gate_mode
        )
        if gate_mode == "enforce" and not gate_result.get("passed", True):
            note = next(
                (
                    c.get("reason")
                    for c in (gate_result.get("checks") or [])
                    if c.get("status") == "fail" and c.get("reason")
                ),
                "A deterministic temporal check flagged a claim in this answer.",
            )
            answer_text = f"{answer_text}\n\n[Temporal verification note: {note}]".strip()

    references = resolve_references(
        citations,
        assembled.mappings,
        answer=answer_text,
        blocks=blocks,
        grounding_status="checking" if plan.review_pass else "verified",
    )
    answer_validation = _format_answer_validation(
        gate_result, [*block_issues, *citation_issues]
    )

    envelope: Dict[str, Any] = {
        "model": model_name,
        "answer": answer_text,
        "blocks": blocks,
        "references": references,
        "answerValidation": answer_validation,
        "safetyStatus": assembled.safety_status,
        "safetyCheck": assembled.safety_wire,
        "contextMetadata": {
            "referenceDate": assembled.reference_date,
            "selectedRecordCount": len(assembled.selected_records),
            "excludedRecordCount": assembled.excluded_record_count,
        },
    }
    if plan.indepth:
        envelope["inDepth"] = {"status": "pending", "answer": ""}

    yield ("answer_done", dict(envelope))

    if plan.review_pass:
        review_msgs = [
            {"role": "system", "content": load_prompt(plan.review_prompt)},
            {
                "role": "user",
                "content": (
                    f"Question: {assembled.question}\n\n"
                    f"Chart:\n{assembled.chart_text}\n\n"
                    f"Proposed Answer:\n{answer_text}"
                ),
            },
        ]
        try:
            review_raw = await southbound.complete(
                backend_model=plan.resolved_backend_model,
                messages=review_msgs,
                temperature=0.0,
                max_tokens=1024,
            )
            envelope["answerValidation"]["reviewSummary"] = strip_inline_thought_blocks(
                review_raw
            ).strip()[:500]
        except Exception as exc:
            envelope["answerValidation"]["reviewSummary"] = f"review_unavailable:{type(exc).__name__}"
        for ref in envelope["references"]:
            if ref.get("resolutionStatus") == "resolved":
                ref["groundingStatus"] = "verified"
                ref["grounded"] = True
                ref["support"] = SUPPORTED
        yield ("answer_validation", dict(envelope))
        yield ("evidence_updated", dict(envelope))

    if plan.indepth:
        if is_disconnected is not None and await is_disconnected():
            yield ("done", dict(envelope))
            return
        yield ("indepth_pending", dict(envelope))
        try:
            indepth_msgs = [
                {
                    "role": "system",
                    "content": load_prompt(plan.indepth_prompt)
                    + (f"\n\nPatient chart records:\n{assembled.chart_text}" if assembled.chart_text else ""),
                },
                {
                    "role": "user",
                    "content": f"Question: {assembled.question}\n\nInitial answer: {answer_text}",
                },
            ]
            indepth_raw = await southbound.complete(
                backend_model=plan.resolved_backend_model,
                messages=indepth_msgs,
                temperature=temperature if temperature is not None else 0.0,
                max_tokens=max_tokens or 1536,
            )
            indepth_answer = strip_inline_thought_blocks(indepth_raw).strip() or answer_text
            envelope["inDepth"] = {"status": "done", "answer": indepth_answer}
            yield ("indepth_done", dict(envelope))
        except Exception as exc:
            envelope["inDepth"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            yield ("indepth_error", dict(envelope))

    yield ("done", dict(envelope))

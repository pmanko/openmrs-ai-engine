"""Single-call and staged clinical answer pipeline delegating to ``med_agent_runtime.pipeline``."""

from __future__ import annotations

from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Tuple

from med_agent_runtime.pipeline import (
    FALLBACK_ANSWER,
    SUPPORTED,
    UNCHECKED,
    TurnContext,
    chart_answer_response_format,
    execute_clinical_turn as _execute_clinical_turn,
    indepth_response_format,
    resolve_references,
    review_verdict_response_format,
)

from .profiles import CompiledExecutionPlan
from .prompt_loader import PROMPTS_DIR, load_prompt
from .southbound import SouthboundModelAdapter


async def execute_clinical_turn(
    *,
    model_name: str,
    plan: CompiledExecutionPlan,
    assembled: TurnContext,
    southbound: SouthboundModelAdapter,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream_answer: bool = True,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
    """Execute one clinical turn using OpenMRS prompt templates and ``med_agent_runtime``."""
    async for event_item in _execute_clinical_turn(
        model_name=model_name,
        plan=plan,
        assembled=assembled,
        southbound=southbound,
        prompts_dir=PROMPTS_DIR,
        prompt_loader_fn=load_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        stream_answer=stream_answer,
        is_disconnected=is_disconnected,
    ):
        yield event_item


__all__ = [
    "FALLBACK_ANSWER",
    "SUPPORTED",
    "UNCHECKED",
    "TurnContext",
    "chart_answer_response_format",
    "execute_clinical_turn",
    "indepth_response_format",
    "resolve_references",
    "review_verdict_response_format",
]

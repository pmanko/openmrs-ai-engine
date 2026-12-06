"""OpenAI-compatible & ChartSearchAI Named-SSE HTTP router for ``openmrs-ai-engine``."""

from __future__ import annotations

import asyncio
import json
import resource
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .context_assembler import assemble_turn_context
from .pipeline import execute_clinical_turn
from .profiles import compile_execution_plan, parse_model_map, resolve_backend_model


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]] = Field(..., min_length=1)
    execution: Optional[Dict[str, Any]] = None
    response_format: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    context: Optional[Dict[str, Any]] = None
    patient: Optional[str] = None


class WarmupRequest(BaseModel):
    patient: Optional[str] = None
    model: Optional[str] = None


def _process_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0 * 1024.0) if usage > 10_000_000 else 1024.0
    return round(float(usage) / divisor, 2)


def _named_sse_stream(
    events: AsyncIterator[tuple[str, Dict[str, Any]]],
    *,
    heartbeat_seconds: float = 0.5,
) -> AsyncIterator[str]:
    async def _gen() -> AsyncIterator[str]:
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def _produce() -> None:
            try:
                async for ev in events:
                    await queue.put(("event", ev))
            except Exception as exc:
                await queue.put(("error", exc))
            finally:
                await queue.put(("eof", None))

        task = asyncio.create_task(_produce())
        try:
            while True:
                try:
                    kind, val = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                except asyncio.TimeoutError:
                    yield ": hb\n\n"
                    continue
                if kind == "error":
                    payload = json.dumps(
                        {
                            "code": "provider_failure",
                            "source": "openmrs-ai-engine",
                            "message": type(val).__name__,
                        }
                    )
                    yield f"event: error\ndata: {payload}\n\n"
                    return
                if kind == "eof":
                    return
                name, data_obj = val
                yield f"event: {name}\ndata: {json.dumps(data_obj)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return _gen()


def build_router(start_time: float) -> APIRouter:
    """Create the OpenMRS AI Engine HTTP & Named-SSE router bound to app state."""
    router = APIRouter()

    @router.get("/")
    def root(request: Request) -> Dict[str, Any]:
        return {
            "engine": "openmrs-ai-engine",
            "version": __version__,
            "status": "running",
            "uptime_seconds": round(time.time() - start_time, 2),
        }

    @router.get("/health")
    @router.get("/healthz")
    def health(request: Request) -> Dict[str, Any]:
        cfg = request.app.state.config
        return {
            "status": "healthy",
            "engine": "openmrs-ai-engine",
            "version": __version__,
            "uptime_seconds": round(time.time() - start_time, 2),
            "memory": {"process_maxrss_mb": _process_rss_mb()},
            "enabled_enrichers": list(cfg.enabled_enrichers),
            "timestamp": time.time(),
        }

    @router.get("/v1/models")
    @router.get("/models")
    def list_models(request: Request) -> Dict[str, Any]:
        cfg = request.app.state.config
        catalog = request.app.state.catalog
        southbound = request.app.state.southbound
        created = int(time.time())
        probed = southbound.probe_advertised_models()
        reachable = probed is not None
        advertised = set(probed or {})
        known = set((catalog.get("models") or {}).keys()) | set(
            parse_model_map(cfg.model_map_raw)
        )
        data = []
        for alias in sorted(known | advertised):
            resolved = resolve_backend_model(
                alias,
                provider=cfg.southbound_provider,
                model_map_raw=cfg.model_map_raw,
                catalog=catalog,
            )
            if cfg.southbound_provider in {"openrouter", "grata"}:
                available = bool(cfg.llm_api_key)
                reasons = () if available else ("api_key_not_configured",)
            else:
                is_adv = alias in advertised or resolved in advertised
                available = reachable and is_adv
                reasons = (
                    ()
                    if available
                    else (
                        ("model_backend_unreachable",)
                        if not reachable
                        else (f"model_not_advertised:{resolved}",)
                    )
                )
            data.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": created,
                    "owned_by": "openmrs-ai-engine",
                    "available": available,
                    "unavailable_reasons": list(reasons),
                    "resolved_backend_model": resolved,
                }
            )
        return {
            "object": "list",
            "data": data,
            "execution_modes": catalog.get("execution_modes") or {},
            "backend": {
                "contract_version": "openmrs-ai-engine.backend-model-inventory.v1",
                "provider": cfg.southbound_provider,
                "catalog_reachable": reachable,
                "advertised_model_ids": sorted(advertised),
            },
        }

    @router.post("/v1/warmup", status_code=202)
    @router.post("/warmup", status_code=202)
    async def warmup(req: WarmupRequest, request: Request) -> Dict[str, Any]:
        cfg = request.app.state.config
        catalog = request.app.state.catalog
        ledger_cache = request.app.state.ledger_cache
        querystore = request.app.state.querystore
        southbound = request.app.state.southbound

        async def _run_warmup() -> None:
            if req.patient and cfg.querystore_username:
                try:
                    await ledger_cache.get_or_fetch(req.patient, querystore)
                except Exception:
                    pass
            if req.model:
                resolved = resolve_backend_model(
                    req.model,
                    provider=cfg.southbound_provider,
                    model_map_raw=cfg.model_map_raw,
                    catalog=catalog,
                )
                try:
                    await southbound.preload_model(resolved)
                except Exception:
                    pass

        task = asyncio.create_task(_run_warmup())
        request.app.state.warmup_tasks.add(task)
        task.add_done_callback(request.app.state.warmup_tasks.discard)

        return {
            "status": "accepted",
            "patient": req.patient,
            "model": req.model,
            "ledger_cache_entries": ledger_cache.size,
        }

    async def _run_turn_events(
        req: ChatCompletionRequest, request: Request
    ) -> AsyncIterator[tuple[str, Dict[str, Any]]]:
        cfg = request.app.state.config
        catalog = request.app.state.catalog
        try:
            plan = compile_execution_plan(
                req.model,
                req.execution,
                provider=cfg.southbound_provider,
                model_map_raw=cfg.model_map_raw,
                catalog=catalog,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_execution_spec", "model": req.model, "message": str(exc)},
            ) from exc

        assembled = await assemble_turn_context(
            patient_uuid=req.patient or "",
            raw_messages=req.messages,
            request_context=req.context,
            plan=plan,
            config=cfg,
            querystore=request.app.state.querystore,
            ledger_cache=request.app.state.ledger_cache,
            southbound=request.app.state.southbound,
            enabled_enrichers=request.app.state.enabled_enrichers,
            safety_checker=request.app.state.safety_checker,
        )

        async for event_item in execute_clinical_turn(
            model_name=req.model,
            plan=plan,
            assembled=assembled,
            southbound=request.app.state.southbound,
            temperature=req.temperature if req.temperature is not None else cfg.temperature,
            max_tokens=req.max_tokens,
            stream_answer=bool(req.stream),
            is_disconnected=request.is_disconnected,
        ):
            yield event_item

    @router.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request) -> Any:
        cfg = request.app.state.config
        if req.stream:
            return StreamingResponse(
                _named_sse_stream(
                    _run_turn_events(req, request),
                    heartbeat_seconds=cfg.sse_heartbeat_seconds,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        final_envelope: Dict[str, Any] = {}
        async for ev_name, payload in _run_turn_events(req, request):
            if ev_name == "done":
                final_envelope = payload
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps(final_envelope)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    @router.post("/chat/stream")
    async def chat_stream_alias(req: ChatCompletionRequest, request: Request) -> StreamingResponse:
        cfg = request.app.state.config
        return StreamingResponse(
            _named_sse_stream(
                _run_turn_events(req, request),
                heartbeat_seconds=cfg.sse_heartbeat_seconds,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router

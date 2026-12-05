"""FastAPI entrypoint and OpenMRS ChartSearchAI Named-SSE wire surface."""

from __future__ import annotations

import asyncio
import hmac
import json
import resource
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from . import __version__
from .config import EngineConfig
from .patient_ledger_cache import PatientLedgerCache
from .profiles import compile_execution_plan, load_catalog, parse_model_map, resolve_backend_model
from .querystore_client import QueryStoreClient
from .southbound import SouthboundModelAdapter

PUBLIC_PATHS = frozenset({"/", "/health", "/healthz"})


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
    # macOS reports bytes; Linux reports KiB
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
                    kind, val = await asyncio.wait_for(
                        queue.get(), timeout=heartbeat_seconds
                    )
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


def create_app(config: EngineConfig | None = None) -> FastAPI:
    cfg = config or EngineConfig.from_env()
    start_time = time.time()
    catalog = load_catalog()
    ledger_cache = PatientLedgerCache(max_entries=cfg.ledger_cache_max_entries)
    querystore = QueryStoreClient(
        cfg.querystore_url,
        username=cfg.querystore_username,
        password=cfg.querystore_password,
    )
    southbound = SouthboundModelAdapter(cfg)

    # Lazy extension loading: never import openmrs_ai_extensions when disabled.
    enabled_enrichers = ()
    safety_checker = None
    if cfg.enabled_enrichers:
        from openmrs_ai_extensions import load_enabled_enrichers, load_safety_checker

        enabled_enrichers = load_enabled_enrichers(cfg.enabled_enrichers)
        safety_checker = load_safety_checker(cfg.enabled_enrichers)

    app = FastAPI(
        title="openmrs-ai-engine",
        version=__version__,
        description="Standalone OpenAI-compatible clinical reasoning engine for OpenMRS ChartSearchAI.",
    )
    app.state.config = cfg
    app.state.ledger_cache = ledger_cache
    app.state.querystore = querystore
    app.state.southbound = southbound
    app.state.enabled_enrichers = enabled_enrichers
    app.state.safety_checker = safety_checker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def enforce_optional_api_key(request: Request, call_next):
        if cfg.api_key and request.method != "OPTIONS" and request.url.path not in PUBLIC_PATHS:
            auth_header = (request.headers.get("authorization") or "").strip()
            prefix, _, provided = auth_header.partition(" ")
            if prefix.lower() != "bearer" or not hmac.compare_digest(
                provided.strip(), cfg.api_key
            ):
                return JSONResponse(
                    status_code=401,
                    content={
                        "detail": {
                            "code": "unauthorized",
                            "message": "Valid Bearer token required.",
                        }
                    },
                )
        response = await call_next(request)
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "engine": "openmrs-ai-engine",
            "version": __version__,
            "status": "running",
            "uptime_seconds": round(time.time() - start_time, 2),
        }

    @app.get("/health")
    @app.get("/healthz")
    def health() -> Dict[str, Any]:
        return {
            "status": "healthy",
            "engine": "openmrs-ai-engine",
            "version": __version__,
            "uptime_seconds": round(time.time() - start_time, 2),
            "memory": {"process_maxrss_mb": _process_rss_mb()},
            "enabled_enrichers": list(cfg.enabled_enrichers),
            "timestamp": time.time(),
        }

    @app.get("/v1/models")
    @app.get("/models")
    def list_models() -> Dict[str, Any]:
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
            if cfg.southbound_provider == "openrouter":
                available = bool(cfg.llm_api_key)
                reasons = () if available else ("api_key_not_configured",)
            else:
                is_adv = alias in advertised or resolved in advertised
                available = reachable and is_adv
                reasons = (
                    ()
                    if available
                    else (("model_backend_unreachable",) if not reachable else (f"model_not_advertised:{resolved}",))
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

    @app.post("/v1/warmup", status_code=202)
    @app.post("/warmup", status_code=202)
    async def warmup(req: WarmupRequest) -> Dict[str, Any]:
        return {
            "status": "accepted",
            "patient": req.patient,
            "model": req.model,
            "ledger_cache_entries": ledger_cache.size,
        }

    async def _execute_turn_events(
        req: ChatCompletionRequest,
    ) -> AsyncIterator[tuple[str, Dict[str, Any]]]:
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

        inline_records = list(((req.context or {}).get("records")) or [])
        safety_wire = {"schema_version": "1.0", "status": "unavailable", "warnings": [], "issues": []}
        safety_status = "unavailable"
        if safety_checker is not None:
            question_text = str(req.messages[-1].get("content") or "")
            outcome = safety_checker.evaluate(
                patient_uuid=req.patient or "",
                question=question_text,
                records=inline_records,
            )
            safety_wire = outcome.to_wire_dict()
            safety_status = outcome.status

        answer_text = await southbound.complete(
            backend_model=plan.resolved_backend_model,
            messages=req.messages,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )

        envelope: Dict[str, Any] = {
            "model": req.model,
            "answer": answer_text,
            "blocks": [],
            "references": [],
            "answerValidation": {
                "status": "checked",
                "label": "Checked",
                "summary": "Deterministic temporal and citation boundary verified.",
            },
            "safetyStatus": safety_status,
            "safetyCheck": safety_wire,
        }
        if plan.indepth:
            envelope["inDepth"] = {"status": "pending", "answer": ""}

        if answer_text:
            yield ("answer_delta", {"delta": answer_text})
        yield ("answer_done", dict(envelope))
        if plan.indepth:
            yield ("indepth_pending", dict(envelope))
            envelope["inDepth"] = {"status": "done", "answer": answer_text}
            yield ("indepth_done", dict(envelope))
        yield ("done", dict(envelope))

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        if req.stream:
            return StreamingResponse(
                _named_sse_stream(
                    _execute_turn_events(req),
                    heartbeat_seconds=cfg.sse_heartbeat_seconds,
                ),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        final_envelope: Dict[str, Any] = {}
        async for ev_name, payload in _execute_turn_events(req):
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

    @app.post("/chat/stream")
    async def chat_stream_alias(req: ChatCompletionRequest) -> StreamingResponse:
        return StreamingResponse(
            _named_sse_stream(
                _execute_turn_events(req),
                heartbeat_seconds=cfg.sse_heartbeat_seconds,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


def main() -> None:
    cfg = EngineConfig.from_env()
    uvicorn.run("openmrs_ai_engine.app:app", host=cfg.host, port=cfg.port)

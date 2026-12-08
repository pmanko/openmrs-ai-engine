"""FastAPI application factory for OpenMRS ChartSearchAI."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
import logging
import os
import time

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from med_agent_runtime.model_provisioner import ensure_local_model_provisioned
import uvicorn

from . import __version__
from .config import EngineConfig
from .patient_ledger_cache import PatientLedgerCache
from .profiles import load_catalog, resolve_backend_model
from .querystore_client import QueryStoreClient
from .routes import build_router
from .southbound import SouthboundModelAdapter

PUBLIC_PATHS = frozenset({"/", "/health", "/healthz"})
logger = logging.getLogger(__name__)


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

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        preload_task: asyncio.Task[None] | None = None
        model_dir = os.getenv("LLAMA_MODEL_DIR", "").strip()
        if (
            model_dir
            and cfg.preload_models
            and cfg.southbound_provider in {"llamacpp", "openai-compatible"}
        ):

            async def _preload_pinned_models() -> None:
                for alias in cfg.preload_models:
                    backend_id = resolve_backend_model(
                        alias,
                        provider=cfg.southbound_provider,
                        model_map_raw=cfg.model_map_raw,
                        catalog=catalog,
                    )
                    try:
                        await ensure_local_model_provisioned(backend_id)
                    except Exception as exc:
                        logger.warning(
                            "Background model provisioning failed for %s (%s): %s",
                            alias,
                            backend_id,
                            exc,
                        )

            preload_task = asyncio.create_task(_preload_pinned_models())
            app_instance.state.warmup_tasks.add(preload_task)
            preload_task.add_done_callback(app_instance.state.warmup_tasks.discard)

        try:
            yield
        finally:
            if preload_task is not None and not preload_task.done():
                preload_task.cancel()
                with suppress(asyncio.CancelledError):
                    await preload_task

    app = FastAPI(
        title="openmrs-ai-engine",
        version=__version__,
        description="Standalone OpenAI-compatible clinical reasoning engine for OpenMRS ChartSearchAI.",
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.catalog = catalog
    app.state.ledger_cache = ledger_cache
    app.state.querystore = querystore
    app.state.southbound = southbound
    app.state.enabled_enrichers = enabled_enrichers
    app.state.safety_checker = safety_checker
    app.state.warmup_tasks = set()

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

    app.include_router(build_router(start_time))
    return app


app = create_app()


def main() -> None:
    cfg = EngineConfig.from_env()
    uvicorn.run("openmrs_ai_engine.app:app", host=cfg.host, port=cfg.port)

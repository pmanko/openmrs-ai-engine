"""Environment configuration for ``openmrs-ai-engine``."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Tuple

SUPPORTED_SOUTHBOUND_PROVIDERS = frozenset(
    {"ollama", "llamacpp", "openrouter", "grata", "openai-compatible"}
)


def _split_csv(raw: str) -> Tuple[str, ...]:
    items = []
    for part in (raw or "").split(","):
        tok = part.strip()
        if tok and tok not in items:
            items.append(tok)
    return tuple(items)


@dataclass(frozen=True)
class EngineConfig:
    """Immutable runtime settings with seamless fallback for existing OpenMRS Compose vars."""

    host: str = "0.0.0.0"
    port: int = 8080
    api_key: str = ""
    querystore_url: str = "http://backend:8080/openmrs/ws/rest/v1/querystore"
    querystore_username: str = ""
    querystore_password: str = ""
    southbound_provider: str = "ollama"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = ""
    model_map_raw: str = ""
    enabled_enrichers: Tuple[str, ...] = ()
    ledger_cache_max_entries: int = 128
    sse_heartbeat_seconds: float = 0.5

    @classmethod
    def from_env(cls) -> "EngineConfig":
        provider = (
            os.getenv("OPENMRS_AI_SOUTHBOUND_PROVIDER")
            or os.getenv("LLM_PROVIDER")
            or "ollama"
        ).strip().lower()
        if provider not in SUPPORTED_SOUTHBOUND_PROVIDERS:
            provider = "openai-compatible"

        default_url = (
            "https://openrouter.ai/api/v1"
            if provider == "openrouter"
            else "http://127.0.0.1:11434/v1"
        )
        base_url = (
            os.getenv("OPENMRS_AI_LLM_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or default_url
        ).strip()

        api_key = (
            os.getenv("OPENMRS_AI_API_KEY")
            or os.getenv("HUB_API_KEY")
            or ""
        ).strip()
        llm_key = (
            os.getenv("OPENMRS_AI_LLM_API_KEY")
            or os.getenv("OPENROUTER_API_KEY")
            or os.getenv("LLM_API_KEY")
            or ""
        ).strip()

        return cls(
            host=os.getenv("OPENMRS_AI_HOST", "0.0.0.0").strip(),
            port=int(os.getenv("OPENMRS_AI_PORT", os.getenv("PORT", "8080"))),
            api_key=api_key,
            querystore_url=(
                os.getenv("OPENMRS_AI_QUERYSTORE_URL")
                or os.getenv("QUERYSTORE_BASE_URL")
                or "http://backend:8080/openmrs/ws/rest/v1/querystore"
            ).strip(),
            querystore_username=(
                os.getenv("OPENMRS_AI_QUERYSTORE_USER")
                or os.getenv("OPENMRS_USER")
                or ""
            ).strip(),
            querystore_password=(
                os.getenv("OPENMRS_AI_QUERYSTORE_PASSWORD")
                or os.getenv("OPENMRS_PASSWORD")
                or ""
            ).strip(),
            southbound_provider=provider,
            llm_base_url=base_url,
            llm_api_key=llm_key,
            model_map_raw=os.getenv("OPENMRS_AI_MODEL_MAP", os.getenv("LLM_MODEL_MAP", "")),
            enabled_enrichers=_split_csv(os.getenv("OPENMRS_AI_ENABLED_ENRICHERS", "")),
            ledger_cache_max_entries=max(
                1, int(os.getenv("OPENMRS_AI_LEDGER_CACHE_MAX_ENTRIES", "128"))
            ),
            sse_heartbeat_seconds=max(
                0.1, float(os.getenv("OPENMRS_AI_SSE_HEARTBEAT_SECONDS", "0.5"))
            ),
        )

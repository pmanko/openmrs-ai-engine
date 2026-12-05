"""Unified southbound OpenAI-compatible inference adapter (Ollama, llama.cpp, OpenRouter, Grata)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional
import httpx

from .config import EngineConfig


class SouthboundModelAdapter:
    """Thin OpenAI-compatible southbound transport across local and hosted runtimes."""

    def __init__(self, config: EngineConfig, *, timeout_seconds: float = 60.0) -> None:
        self.config = config
        self._timeout = timeout_seconds

    @property
    def models_url(self) -> str:
        clean = self.config.llm_base_url.rstrip("/")
        return f"{clean}/models" if clean.endswith("/v1") else f"{clean}/v1/models"

    @property
    def chat_completions_url(self) -> str:
        clean = self.config.llm_base_url.rstrip("/")
        return (
            f"{clean}/chat/completions"
            if clean.endswith("/v1")
            else f"{clean}/v1/chat/completions"
        )

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.llm_api_key:
            headers["Authorization"] = f"Bearer {self.config.llm_api_key}"
        return headers

    def probe_advertised_models(self, timeout_seconds: float = 2.5) -> Optional[Dict[str, Dict[str, Any]]]:
        if self.config.southbound_provider == "openrouter":
            return {} if self.config.llm_api_key else None
        try:
            resp = httpx.get(
                self.models_url, headers=self._headers(), timeout=timeout_seconds
            )
            resp.raise_for_status()
            out: Dict[str, Dict[str, Any]] = {}
            for item in resp.json().get("data") or []:
                if isinstance(item, Mapping) and item.get("id"):
                    out[str(item["id"])] = dict(item)
            return out
        except Exception:
            return None

    async def complete(
        self,
        *,
        backend_model: str,
        messages: List[Mapping[str, Any]],
        temperature: float | None = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        body: Dict[str, Any] = {
            "model": backend_model,
            "messages": list(messages),
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                self.chat_completions_url, headers=self._headers(), json=body
            )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        return str((choices[0].get("message") or {}).get("content") or "")

"""Verify OpenMRS ChartSearchAI wire contract, Named-SSE events, and PatientLedgerCache."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from openmrs_ai_engine.app import create_app
from openmrs_ai_engine.config import EngineConfig
from openmrs_ai_engine.patient_ledger_cache import PatientLedgerCache

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_default_startup_never_imports_extensions() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from openmrs_ai_engine.app import create_app; "
                "create_app(); "
                "assert 'openmrs_ai_extensions' not in sys.modules"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_health_models_warmup_and_named_sse_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = EngineConfig(
        api_key="secret-token",
        southbound_provider="openrouter",
        llm_api_key="or-test-key",
        enabled_enrichers=("drug_safety_packs",),
    )
    app = create_app(cfg)

    async def fake_complete(*, backend_model: str, messages, temperature=0.0, max_tokens=None) -> str:
        return f"Patient is on TLD and rifampicin ({backend_model}). [1]"

    monkeypatch.setattr(app.state.southbound, "complete", fake_complete)

    with TestClient(app) as client:
        # Public /health requires no Bearer token
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"
        assert h.headers.get("access-control-allow-private-network") == "true"

        # Protected /v1/models rejects missing Bearer token
        assert client.get("/v1/models").status_code == 401

        auth = {"Authorization": "Bearer secret-token"}
        for route in ("/v1/models", "/models"):
            m = client.get(route, headers=auth)
            assert m.status_code == 200
            body = m.json()
            assert body["object"] == "list"
            assert {"quick", "standard", "fast_checked", "verified"} <= set(body["execution_modes"])
            ids = {item["id"] for item in body["data"]}
            assert "gemma-4-12b" in ids

        for warm_route in ("/v1/warmup", "/warmup"):
            w = client.post(warm_route, headers=auth, json={"patient": "p-123", "model": "gemma-4-12b"})
            assert w.status_code == 202
            assert w.json()["status"] == "accepted"

        req_payload = {
            "model": "gemma-4-12b",
            "patient": "dd74bff5-1691-11df-97a5-7038c432aabf",
            "stream": True,
            "execution": {"mode": "standard", "indepth": True},
            "context": {"records": [{"text": "Active orders: TLD once daily; Rifampicin 600mg"}]},
            "messages": [{"role": "user", "content": "Check TB and HIV medications for interactions."}],
        }
        for stream_route in ("/v1/chat/completions", "/chat/stream"):
            s = client.post(stream_route, headers=auth, json=req_payload)
            assert s.status_code == 200
            assert "text/event-stream" in s.headers["content-type"]
            raw = s.text
            assert "event: answer_delta" in raw
            assert "event: answer_done" in raw
            assert "event: indepth_pending" in raw
            assert "event: indepth_done" in raw
            assert "event: done" in raw
            assert "dolutegravir" in raw.lower()


def test_patient_ledger_cache_version_isolation_and_lru() -> None:
    cache = PatientLedgerCache(max_entries=2)
    cache.put("p-1", "v1", [{"id": "r1"}])
    assert cache.get("p-1", "v1") is not None
    assert cache.get("p-1", "v2") is None

    # Updating version for p-1 purges stale v1 immediately
    cache.put("p-1", "v2", [{"id": "r2"}])
    assert cache.get("p-1", "v1") is None
    assert cache.get("p-1", "v2") is not None

    # LRU eviction at capacity 2
    cache.put("p-2", "v1", [{"id": "r3"}])
    cache.put("p-3", "v1", [{"id": "r4"}])
    assert cache.size == 2
    assert cache.get("p-1", "v2") is None
    assert cache.invalidate_patient("p-2") == 1

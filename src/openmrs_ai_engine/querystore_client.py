"""Async HTTP client for ``openmrs-module-querystore``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping
import httpx


@dataclass(frozen=True)
class QueryStoreSnapshot:
    patient_uuid: str
    snapshot_version: str
    records: List[Dict[str, Any]]
    completeness: Dict[str, Any]


class QueryStoreClient:
    """Authorized read client for OpenMRS QueryStore REST endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str = "",
        password: str = "",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._auth = (username, password) if username else None
        self._timeout = timeout_seconds

    async def fetch_patient_records(
        self, patient_uuid: str, *, limit: int = 500
    ) -> QueryStoreSnapshot:
        url = f"{self.base_url}/patientrecord"
        async with httpx.AsyncClient(timeout=self._timeout, auth=self._auth) as client:
            resp = await client.get(url, params={"patient": patient_uuid, "limit": limit})
            resp.raise_for_status()
            payload: Mapping[str, Any] = resp.json()
        results = list(payload.get("results") or [])
        version = str(
            payload.get("snapshotVersion")
            or resp.headers.get("ETag")
            or f"count:{len(results)}"
        )
        completeness = dict(payload.get("completeness") or {})
        return QueryStoreSnapshot(
            patient_uuid=patient_uuid,
            snapshot_version=version,
            records=results,
            completeness=completeness,
        )

    async def fetch_indexing_status(self) -> Dict[str, Any]:
        url = f"{self.base_url}/indexingstatus"
        async with httpx.AsyncClient(timeout=self._timeout, auth=self._auth) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return dict(resp.json())

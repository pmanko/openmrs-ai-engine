"""Async REST client for ``openmrs-module-querystore``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import httpx

from med_agent_core.ports import (
    InconsistentSnapshotError as _CoreInconsistentSnapshotError,
)


class InconsistentSnapshotError(_CoreInconsistentSnapshotError):
    """A chart mutated mid-pagination: pages within one acquisition disagreed on snapshot id."""


@dataclass(frozen=True)
class PatientLedgerFetch:
    """Result of one full-chart acquisition attempt."""

    not_modified: bool
    records: Optional[List[Dict[str, Any]]] = None
    snapshot_id: Optional[str] = None
    etag: Optional[str] = None
    projection_complete: bool = True


@dataclass(frozen=True)
class ContextSliceFetch:
    """Complete tiered selection plus the server's auditable selection metadata."""

    records: List[Dict[str, Any]]
    slice_id: str
    total_count: int
    chart_size: int
    chart_truncated: bool
    effective_types: tuple[str, ...]
    temporal_applied: bool
    chart_snapshot_id: str
    projection_complete: bool = True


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
        username: str = "",
        password: str = "",
        *,
        timeout: float = 30.0,
        timeout_seconds: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        clean = base_url.rstrip("/")
        if clean.endswith("/ws/rest/v1/querystore"):
            self.querystore_url = clean
            self.base_url = clean[: -len("/ws/rest/v1/querystore")] or clean
        else:
            self.base_url = clean
            self.querystore_url = f"{clean}/ws/rest/v1/querystore"
        self.username = username
        self._url = f"{self.querystore_url}/patientrecord"
        self._auth = httpx.BasicAuth(username, password) if username else None
        self._timeout = timeout_seconds if timeout_seconds is not None else timeout
        self._transport = transport

    def _async_client(self) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"timeout": self._timeout, "auth": self._auth}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def fetch_patient_ledger(
        self,
        patient_uuid: str,
        *,
        page_size: int = 500,
        if_none_match: Optional[str] = None,
    ) -> PatientLedgerFetch:
        """Fetch the materialized full patient chart from QueryStore, newest first."""
        records: List[Dict[str, Any]] = []
        start = 0
        expected_total: Optional[int] = None
        snapshot_id: Optional[str] = None
        etag: Optional[str] = None
        projection_complete_final = True
        seen_ids: set[tuple[str, str]] = set()
        async with self._async_client() as client:
            first_request = True
            while True:
                headers = (
                    {"If-None-Match": if_none_match}
                    if first_request and if_none_match
                    else None
                )
                resp = await client.get(
                    self._url,
                    params={"patient": patient_uuid, "limit": page_size, "startIndex": start},
                    headers=headers,
                )
                if first_request and resp.status_code == 304:
                    return PatientLedgerFetch(not_modified=True)
                first_request = False
                resp.raise_for_status()
                body = resp.json()
                page = body.get("results")
                if not isinstance(page, list):
                    raise ValueError("Querystore did not return a valid patient chart page")
                chart_truncated = body.get("chartTruncated")
                if not isinstance(chart_truncated, bool):
                    raise ValueError(
                        "Querystore did not return patient chart completeness metadata"
                    )
                if chart_truncated:
                    raise ValueError("Querystore returned an incomplete patient chart")
                projection_complete = body.get("projectionComplete")
                if not isinstance(projection_complete, bool):
                    raise ValueError(
                        "Querystore did not return projection completeness metadata"
                    )
                projection_complete_final = projection_complete
                for record in page:
                    if not isinstance(record, dict):
                        raise ValueError(
                            "Querystore returned a malformed patient chart record"
                        )
                    resource_type = record.get("resourceType")
                    resource_uuid = record.get("resourceUuid")
                    if (
                        not isinstance(resource_type, str)
                        or not resource_type.strip()
                        or not isinstance(resource_uuid, str)
                        or not resource_uuid.strip()
                    ):
                        raise ValueError(
                            "Querystore returned a patient chart record without a stable identity"
                        )
                    identity = (resource_type, resource_uuid)
                    if identity in seen_ids:
                        raise ValueError(
                            "Querystore returned a duplicate patient chart record while paging"
                        )
                    seen_ids.add(identity)
                records.extend(page)
                total = body.get("totalCount")
                if type(total) is not int or total < 0:
                    raise ValueError("Querystore did not return a valid patient chart total")
                if expected_total is None:
                    expected_total = total
                elif total != expected_total:
                    raise ValueError("Querystore changed the patient chart total while paging")
                page_snapshot = body.get("snapshotId")
                if snapshot_id is None:
                    if not page_snapshot:
                        raise ValueError(
                            "Querystore did not return a snapshot id for the full patient chart"
                        )
                    snapshot_id = page_snapshot
                    etag = resp.headers.get("ETag")
                    if not etag:
                        raise ValueError(
                            "Querystore did not return an ETag for the full patient chart"
                        )
                elif page_snapshot != snapshot_id:
                    raise InconsistentSnapshotError(
                        "Querystore changed the patient chart snapshot while paging"
                    )
                start += len(page)
                if not page or start >= expected_total:
                    break
        if expected_total is None or len(records) != expected_total:
            raise ValueError(
                "Querystore returned a truncated patient chart: "
                f"expected {expected_total} records, received {len(records)}"
            )
        return PatientLedgerFetch(
            not_modified=False,
            records=records,
            snapshot_id=snapshot_id,
            etag=etag,
            projection_complete=projection_complete_final,
        )

    async def fetch_patient_records(
        self, patient_uuid: str, *, limit: int = 500
    ) -> QueryStoreSnapshot:
        """Backward-compatible helper returning ``QueryStoreSnapshot``."""
        fetched = await self.fetch_patient_ledger(patient_uuid, page_size=limit)
        records = list(fetched.records or [])
        return QueryStoreSnapshot(
            patient_uuid=patient_uuid,
            snapshot_version=str(fetched.snapshot_id or fetched.etag or f"count:{len(records)}"),
            records=records,
            completeness={"projectionComplete": fetched.projection_complete},
        )

    async def fetch_context_slice(
        self,
        patient_uuid: str,
        question: str,
        *,
        types: set[str] | frozenset[str] | list[str] = frozenset(),
        temporal: bool = False,
        interpret: bool = False,
        limit: int = 500,
    ) -> ContextSliceFetch:
        """Fetch the tier-tagged context slice for one question."""
        base_params: dict[str, Any] = {
            "patient": patient_uuid,
            "mode": "context",
            "temporal": "true" if temporal else "false",
            "limit": limit,
        }
        if interpret:
            base_params["interpret"] = "true"
        if question:
            base_params["q"] = question
        if types:
            base_params["types"] = ",".join(sorted(types))

        records: list[dict[str, Any]] = []
        seen_ids: set[tuple[str, str]] = set()
        start = 0
        expected: Optional[
            tuple[str, str, int, int, bool, bool, tuple[str, ...], bool]
        ] = None
        async with self._async_client() as client:
            while True:
                params = {**base_params, "startIndex": start}
                resp = await client.get(self._url, params=params)
                resp.raise_for_status()
                body = resp.json()
                rows = body.get("results")
                if not isinstance(rows, list):
                    raise ValueError("Querystore did not return a valid context slice page")

                total = body.get("totalCount")
                chart_size = body.get("chartSize")
                chart_truncated = body.get("chartTruncated")
                projection_complete = body.get("projectionComplete")
                slice_id = body.get("sliceId")
                chart_snapshot_id = body.get("chartSnapshotId")
                effective_types = body.get("effectiveTypes")
                temporal_applied = body.get("temporalApplied")
                if (
                    type(total) is not int
                    or total < 0
                    or type(chart_size) is not int
                    or chart_size < 0
                    or not isinstance(chart_truncated, bool)
                    or not isinstance(projection_complete, bool)
                    or not isinstance(slice_id, str)
                    or not slice_id.strip()
                    or not isinstance(chart_snapshot_id, str)
                    or not chart_snapshot_id.strip()
                    or not isinstance(effective_types, list)
                    or any(not isinstance(item, str) or not item.strip() for item in effective_types)
                    or not isinstance(temporal_applied, bool)
                ):
                    raise ValueError("Querystore did not return valid context-slice metadata")
                page_identity = (
                    slice_id,
                    chart_snapshot_id,
                    total,
                    chart_size,
                    chart_truncated,
                    projection_complete,
                    tuple(effective_types),
                    temporal_applied,
                )
                if expected is None:
                    expected = page_identity
                elif page_identity != expected:
                    raise InconsistentSnapshotError(
                        "Querystore changed the context slice while paging"
                    )

                for row in rows:
                    if (
                        not isinstance(row, dict)
                        or not isinstance(row.get("tier"), str)
                        or not row["tier"].strip()
                    ):
                        raise ValueError("Querystore returned a context-slice record without a tier")
                    resource_type = row.get("resourceType")
                    resource_uuid = row.get("resourceUuid")
                    if (
                        not isinstance(resource_type, str)
                        or not resource_type.strip()
                        or not isinstance(resource_uuid, str)
                        or not resource_uuid.strip()
                    ):
                        raise ValueError(
                            "Querystore returned a context-slice record without a stable identity"
                        )
                    identity = (resource_type, resource_uuid)
                    if identity in seen_ids:
                        raise ValueError(
                            "Querystore returned a duplicate context-slice record while paging"
                        )
                    seen_ids.add(identity)
                records.extend(rows)
                start += len(rows)
                if not rows or start >= total:
                    break

        if expected is None or len(records) != expected[2]:
            expected_total = expected[2] if expected else None
            raise ValueError(
                "Querystore returned a truncated context slice: "
                f"expected {expected_total} records, received {len(records)}"
            )
        return ContextSliceFetch(
            records=records,
            slice_id=expected[0],
            chart_snapshot_id=expected[1],
            total_count=expected[2],
            chart_size=expected[3],
            chart_truncated=expected[4],
            projection_complete=expected[5],
            effective_types=expected[6],
            temporal_applied=expected[7],
        )

    async def search_patient_records(
        self, patient_uuid: str, query: str, *, limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Top-K ranked candidates for one question via QueryStore hybrid search."""
        async with self._async_client() as client:
            resp = await client.get(
                self._url, params={"patient": patient_uuid, "q": query, "limit": limit}
            )
            resp.raise_for_status()
            body: Mapping[str, Any] = resp.json()
        hits = body.get("results")
        if not isinstance(hits, list):
            raise ValueError("Querystore did not return a valid ranked search page")
        for hit in hits:
            if not isinstance(hit, dict):
                raise ValueError("Querystore returned a malformed ranked search record")
            resource_type = hit.get("resourceType")
            resource_uuid = hit.get("resourceUuid")
            if (
                not isinstance(resource_type, str)
                or not resource_type.strip()
                or not isinstance(resource_uuid, str)
                or not resource_uuid.strip()
            ):
                raise ValueError(
                    "Querystore returned a ranked search record without a stable identity"
                )
        return hits

    async def fetch_indexing_status(self) -> Dict[str, Any]:
        url = f"{self.querystore_url}/indexingstatus"
        async with self._async_client() as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return dict(resp.json())

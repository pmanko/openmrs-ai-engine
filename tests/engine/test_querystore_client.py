"""Unit tests for QueryStoreClient pagination, ETag revalidation, slices, and PatientLedgerCache."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from openmrs_ai_engine.patient_ledger_cache import PatientLedgerCache
from openmrs_ai_engine.querystore_client import InconsistentSnapshotError, QueryStoreClient


def _rec(uuid: str, rtype: str = "Observation", text: str = "Weight: 60 kg") -> dict:
    return {
        "resourceType": rtype,
        "resourceUuid": uuid,
        "date": "2026-10-01",
        "clinicalDate": "2026-10-01",
        "dateKind": "clinical_event",
        "text": text,
    }


def test_fetch_patient_ledger_paginates_and_revalidates_304() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((dict(request.url.params), request.headers.get("If-None-Match")))
        if request.headers.get("If-None-Match") == '"snap-1"':
            return httpx.Response(304)
        start = int(request.url.params.get("startIndex", "0"))
        if start == 0:
            return httpx.Response(
                200,
                headers={"ETag": '"snap-1"'},
                json={
                    "results": [_rec("u1"), _rec("u2")],
                    "totalCount": 3,
                    "chartTruncated": False,
                    "projectionComplete": True,
                    "snapshotId": "snap-1",
                },
            )
        return httpx.Response(
            200,
            headers={"ETag": '"snap-1"'},
            json={
                "results": [_rec("u3")],
                "totalCount": 3,
                "chartTruncated": False,
                "projectionComplete": True,
                "snapshotId": "snap-1",
            },
        )

    client = QueryStoreClient(
        "http://backend:8080/openmrs",
        username="svc",
        password="pw",
        transport=httpx.MockTransport(handler),
    )
    assert client.querystore_url == "http://backend:8080/openmrs/ws/rest/v1/querystore"

    cache = PatientLedgerCache(max_entries=4)
    first = asyncio.run(cache.get_or_fetch("p-1", client))
    assert first.snapshot_version == "snap-1"
    assert first.etag == '"snap-1"'
    assert [r["resourceUuid"] for r in first.records] == ["u1", "u2", "u3"]

    # Second fetch sends If-None-Match and reuses cached ledger on HTTP 304
    second = asyncio.run(cache.get_or_fetch("p-1", client))
    assert second == first
    assert len(calls) == 3
    assert calls[-1][1] == '"snap-1"'


def test_fetch_patient_ledger_retries_once_on_snapshot_drift() -> None:
    attempt = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params.get("startIndex", "0"))
        if attempt["n"] == 0:
            if start == 0:
                return httpx.Response(
                    200,
                    headers={"ETag": '"snap-a"'},
                    json={
                        "results": [_rec("u1")],
                        "totalCount": 2,
                        "chartTruncated": False,
                        "projectionComplete": True,
                        "snapshotId": "snap-a",
                    },
                )
            attempt["n"] = 1
            return httpx.Response(
                200,
                headers={"ETag": '"snap-b"'},
                json={
                    "results": [_rec("u2")],
                    "totalCount": 2,
                    "chartTruncated": False,
                    "projectionComplete": True,
                    "snapshotId": "snap-b",
                },
            )
        return httpx.Response(
            200,
            headers={"ETag": '"snap-b"'},
            json={
                "results": [_rec("u1"), _rec("u2")],
                "totalCount": 2,
                "chartTruncated": False,
                "projectionComplete": True,
                "snapshotId": "snap-b",
            },
        )

    client = QueryStoreClient(
        "http://backend:8080/openmrs/ws/rest/v1/querystore",
        username="svc",
        password="pw",
        transport=httpx.MockTransport(handler),
    )
    cache = PatientLedgerCache(max_entries=2)
    entry = asyncio.run(cache.get_or_fetch("p-2", client))
    assert entry.snapshot_version == "snap-b"
    assert len(entry.records) == 2


def test_fetch_patient_ledger_rejects_duplicate_and_truncated_responses() -> None:
    def dup_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"ETag": '"s1"'},
            json={
                "results": [_rec("u1"), _rec("u1")],
                "totalCount": 2,
                "chartTruncated": False,
                "projectionComplete": True,
                "snapshotId": "s1",
            },
        )

    dup_client = QueryStoreClient(
        "http://backend:8080/openmrs", transport=httpx.MockTransport(dup_handler)
    )
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(dup_client.fetch_patient_ledger("p-dup"))

    def trunc_handler(request: httpx.Request) -> httpx.Response:
        start = int(request.url.params.get("startIndex", "0"))
        return httpx.Response(
            200,
            headers={"ETag": '"s2"'},
            json={
                "results": [_rec("u1")] if start == 0 else [],
                "totalCount": 3,
                "chartTruncated": False,
                "projectionComplete": True,
                "snapshotId": "s2",
            },
        )

    trunc_client = QueryStoreClient(
        "http://backend:8080/openmrs", transport=httpx.MockTransport(trunc_handler)
    )
    with pytest.raises(ValueError, match="truncated"):
        asyncio.run(trunc_client.fetch_patient_ledger("p-trunc"))


def test_fetch_context_slice_and_search_patient_records() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("mode") == "context":
            return httpx.Response(
                200,
                json={
                    "results": [{**_rec("u1"), "tier": "mandatory"}],
                    "totalCount": 1,
                    "chartSize": 4,
                    "chartTruncated": False,
                    "projectionComplete": True,
                    "sliceId": "slice-1",
                    "chartSnapshotId": "snap-1",
                    "effectiveTypes": ["Observation"],
                    "temporalApplied": True,
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [{**_rec("u2"), "lastModified": "2026-10-01T12:00:00Z"}]
            },
        )

    client = QueryStoreClient(
        "http://backend:8080/openmrs", transport=httpx.MockTransport(handler)
    )
    ctx_slice = asyncio.run(
        client.fetch_context_slice("p-1", "Weight?", types={"Observation"}, temporal=True)
    )
    assert ctx_slice.slice_id == "slice-1"
    assert ctx_slice.records[0]["tier"] == "mandatory"

    hits = asyncio.run(client.search_patient_records("p-1", "Weight?", limit=5))
    assert len(hits) == 1
    assert hits[0]["resourceUuid"] == "u2"

"""Verify paginated QueryStore ledger exporter CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from openmrs_ai_devtools.querystore_export import export_ledger, main
from openmrs_ai_engine.querystore_client import QueryStoreClient


def test_export_ledger_paginates_and_renders_chart(tmp_path: Path, monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/openmrs/ws/rest/v1/querystore/patientrecord"
        start = int(request.url.params.get("startIndex", "0"))
        if start == 0:
            return httpx.Response(
                200,
                headers={"ETag": '"snap-1"'},
                json={
                    "snapshotId": "snap-1",
                    "chartSnapshotId": "snap-1",
                    "chartTruncated": False,
                    "totalCount": 2,
                    "projectionComplete": True,
                    "results": [
                        {
                            "resourceType": "Observation",
                            "resourceUuid": "obs-1",
                            "date": "2026-10-15",
                            "clinicalDate": "2026-10-15",
                            "dateKind": "clinical_event",
                            "text": "Finding — Weight (kg): 64.0 kg",
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            headers={"ETag": '"snap-1"'},
            json={
                "snapshotId": "snap-1",
                "chartSnapshotId": "snap-1",
                "chartTruncated": False,
                "totalCount": 2,
                "projectionComplete": True,
                "results": [
                    {
                        "resourceType": "Condition",
                        "resourceUuid": "cond-1",
                        "date": "2026-09-01",
                        "clinicalDate": "2026-09-01",
                        "dateKind": "clinical_event",
                        "text": "Condition: Hypertension",
                    }
                ],
            },
        )

    client = QueryStoreClient(
        "http://openmrs.local/openmrs",
        username="u",
        password="p",
        transport=httpx.MockTransport(handler),
    )
    payload = asyncio.run(export_ledger(client, "patient-uuid-1"))
    assert payload["patient"] == {"uuid": "patient-uuid-1"}
    assert payload["total"] == 2
    assert payload["snapshot_id"] == "snap-1"
    assert "[1]" in payload["chart_snapshot"]
    assert "[2]" in payload["chart_snapshot"]
    assert len(payload["mappings"]) == 2

    # Also test CLI main writing JSON file when QueryStoreClient is mocked
    async def fake_export(c, p):
        return payload

    monkeypatch.setattr("openmrs_ai_devtools.querystore_export.export_ledger", fake_export)
    monkeypatch.setenv("OPENMRS_AI_QUERYSTORE_USER", "u")
    out_file = tmp_path / "patient.json"
    rc = main(["--patient", "patient-uuid-1", "--out", str(out_file)])
    assert rc == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["patient"]["uuid"] == "patient-uuid-1"
    assert written["total"] == 2

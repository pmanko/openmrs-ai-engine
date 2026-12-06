"""CLI utility to export OpenMRS QueryStore patient ledgers for offline evaluation fixtures."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from openmrs_ai_core import render_chart
from openmrs_ai_engine import __version__
from openmrs_ai_engine.config import EngineConfig
from openmrs_ai_engine.querystore_client import QueryStoreClient


def _nonblank_patient(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise argparse.ArgumentTypeError("patient identifier must not be blank")
    return cleaned


def _positive_finite_timeout(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite number greater than 0")
    return parsed


def _resolve_engine_revision() -> str:
    return (os.getenv("OPENMRS_AI_BUILD_REVISION") or __version__).strip()


async def export_ledger(client: QueryStoreClient, patient: str) -> Dict[str, Any]:
    """Fetch a patient's full paginated QueryStore ledger and render chart + citation mappings."""
    cleaned_patient = (patient or "").strip()
    if not cleaned_patient:
        raise ValueError("patient identifier must not be blank")
    fetch = await client.fetch_patient_ledger(cleaned_patient)
    records = list(fetch.records or [])
    chart_snapshot, mappings = render_chart(records)
    return {
        "patient": {"uuid": cleaned_patient},
        "engine_revision": _resolve_engine_revision(),
        "snapshot_id": fetch.snapshot_id,
        "projection_complete": bool(fetch.projection_complete),
        "total": len(records),
        "records": records,
        "chart_snapshot": chart_snapshot,
        "mappings": mappings,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export OpenMRS QueryStore patient chart ledger JSON")
    parser.add_argument(
        "--patient",
        type=_nonblank_patient,
        action="append",
        required=True,
        help="OpenMRS patient UUID (repeatable)",
    )
    parser.add_argument("--timeout", type=_positive_finite_timeout, default=60.0)
    parser.add_argument("--out", help="Output JSON path (single patient) or JSONL (multi-patient)")
    args = parser.parse_args(argv)

    cfg = EngineConfig.from_env()
    if not cfg.querystore_url or not cfg.querystore_username:
        print(
            "ERROR: QueryStore is not configured (set OPENMRS_AI_QUERYSTORE_URL, "
            "OPENMRS_AI_QUERYSTORE_USER, OPENMRS_AI_QUERYSTORE_PASSWORD).",
            file=sys.stderr,
        )
        return 1

    client = QueryStoreClient(
        cfg.querystore_url,
        username=cfg.querystore_username,
        password=cfg.querystore_password,
        timeout=args.timeout,
    )

    async def _export_all() -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for patient_uuid in args.patient:
            results.append(await export_ledger(client, patient_uuid))
        return results

    exported = asyncio.run(_export_all())
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if len(exported) == 1:
            out_path.write_text(json.dumps(exported[0], indent=2) + "\n", encoding="utf-8")
        else:
            out_path.write_text(
                "\n".join(json.dumps(item) for item in exported) + "\n", encoding="utf-8"
            )
    else:
        for item in exported:
            sys.stdout.write(json.dumps(item) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

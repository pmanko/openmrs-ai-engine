"""CLI utility to export OpenMRS QueryStore patient snapshots for offline testing."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from openmrs_ai_engine.config import EngineConfig
from openmrs_ai_engine.querystore_client import QueryStoreClient


async def _export_one(cfg: EngineConfig, patient_uuid: str, limit: int) -> dict[str, object]:
    client = QueryStoreClient(
        cfg.querystore_url,
        username=cfg.querystore_username,
        password=cfg.querystore_password,
    )
    snap = await client.fetch_patient_records(patient_uuid, limit=limit)
    return {
        "patient_uuid": snap.patient_uuid,
        "snapshot_version": snap.snapshot_version,
        "completeness": snap.completeness,
        "records": snap.records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export OpenMRS QueryStore snapshot JSON")
    parser.add_argument("--patient", required=True, help="OpenMRS patient UUID")
    parser.add_argument("--limit", type=int, default=500, help="Record limit")
    parser.add_argument("--out", help="Output JSON path (stdout if omitted)")
    args = parser.parse_args(argv)

    cfg = EngineConfig.from_env()
    payload = asyncio.run(_export_one(cfg, args.patient, args.limit))
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

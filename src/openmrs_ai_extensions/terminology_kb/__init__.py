"""Lazy CIEL terminology_kb.sqlite.gz + QueryStore concept glossary enricher."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sqlite3
from typing import Dict, List

from openmrs_ai_core.ports import EnrichmentDisclosure, EnrichmentInput, EnrichmentOutput

DEFAULT_SQLITE_GZ_PATH = (
    Path(__file__).resolve().parent / "assets" / "terminology_kb.sqlite.gz"
)


class CielTerminologyEnricher:
    """Compiles deduplicated CIEL/SNOMED/LOINC concept glossaries from QueryStore metadata."""

    enricher_id = "terminology_kb"
    disclosure = EnrichmentDisclosure(
        enricher_id="terminology_kb",
        version="0.1.0",
        kind="terminology_glossary",
        scope_summary="CIEL concept dictionary mappings and QueryStore concept metadata glossary.",
        limitations="Covers coded OpenMRS concepts carrying UUID or reference-map metadata.",
        license="CC BY 4.0 / OpenMRS Concept Dictionary",
    )

    def __init__(self, sqlite_gz_path: Path = DEFAULT_SQLITE_GZ_PATH) -> None:
        self._sqlite_gz_path = sqlite_gz_path
        self._conn: sqlite3.Connection | None = None

    def _ensure_db(self) -> sqlite3.Connection | None:
        if self._conn is not None:
            return self._conn
        if not self._sqlite_gz_path.is_file():
            return None
        raw = gzip.decompress(self._sqlite_gz_path.read_bytes())
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.deserialize(raw)
        self._conn = conn
        return self._conn

    def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
        seen: Dict[str, Dict[str, object]] = {}
        for rec in inp.records:
            meta = rec.get("metadata") if isinstance(rec, dict) else None
            if not isinstance(meta, dict):
                continue
            cuuid = str(meta.get("concept_uuid") or "").strip()
            if not cuuid or cuuid in seen:
                continue
            entry: Dict[str, object] = {"concept_uuid": cuuid}
            if meta.get("mapping_codes"):
                entry["codes"] = meta["mapping_codes"]
            if meta.get("units"):
                entry["units"] = meta["units"]
            seen[cuuid] = entry

        if not seen:
            return None
        glossary: List[Dict[str, object]] = list(seen.values())
        block = json.dumps({"terminology_context": glossary}, sort_keys=True)
        return EnrichmentOutput(
            enricher_id=self.enricher_id,
            heading="OpenMRS Concept Terminology Glossary",
            prompt_block=block,
            token_count=inp.token_counter(block),
            disclosure=self.disclosure,
        )

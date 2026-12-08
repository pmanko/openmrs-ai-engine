"""Lazy CIEL terminology_kb.sqlite.gz + QueryStore concept glossary enricher."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Mapping, Optional

from openmrs_ai_core.ports import EnrichmentDisclosure, EnrichmentInput, EnrichmentOutput

from .compiler import (
    build_terminology_context,
    build_turn_terminology_hints,
    derive_ciel_code,
    extract_record_codes,
)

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
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        self._by_code: Dict[str, Dict[str, Any]] | None = None
        self._by_uuid: Dict[str, Dict[str, Any]] | None = None

    def _ensure_loaded(self) -> None:
        if self._by_code is not None and self._by_uuid is not None:
            return
        with self._lock:
            if self._by_code is not None and self._by_uuid is not None:
                return
            by_code: Dict[str, Dict[str, Any]] = {}
            by_uuid: Dict[str, Dict[str, Any]] = {}
            if not self._sqlite_gz_path.is_file():
                self._by_code = by_code
                self._by_uuid = by_uuid
                return
            raw = gzip.decompress(self._sqlite_gz_path.read_bytes())
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.deserialize(raw)
            cur = conn.execute(
                "SELECT code, concept_uuid, preferred_name, concept_class, units, "
                "mappings_json, synonyms_json, description FROM concepts"
            )
            for code, cuuid, name, cclass, units, mappings_json, synonyms_json, desc in cur.fetchall():
                row = {
                    "code": code,
                    "concept_uuid": cuuid or "",
                    "preferred_name": name or "",
                    "concept_class": cclass or "",
                    "units": units or "",
                    "mapping_codes": json.loads(mappings_json) if mappings_json else [],
                    "synonyms": json.loads(synonyms_json) if synonyms_json else [],
                    "description": desc or "",
                }
                if code:
                    by_code[str(code).upper()] = row
                if cuuid:
                    by_uuid[str(cuuid).upper()] = row
            self._conn = conn
            self._by_code = by_code
            self._by_uuid = by_uuid

    def lookup_concept(self, code_or_uuid: str) -> Optional[Dict[str, Any]]:
        """Look up a single CIEL code or UUID in the compressed SQLite concept pack."""
        self._ensure_loaded()
        key = str(code_or_uuid or "").strip().upper()
        if not key:
            return None
        if key in (self._by_code or {}):
            return dict(self._by_code[key])  # type: ignore[index]
        if key in (self._by_uuid or {}):
            return dict(self._by_uuid[key])  # type: ignore[index]
        derived = derive_ciel_code(key)
        if derived and derived.upper() in (self._by_code or {}):
            return dict(self._by_code[derived.upper()])  # type: ignore[index]
        return None

    def _augmented_records(self, records: Any) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        out: List[Dict[str, Any]] = []
        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            item = dict(rec)
            meta_raw = item.get("metadata")
            if isinstance(meta_raw, Mapping) and meta_raw:
                has_explicit_label = bool(
                    meta_raw.get("concept_name")
                    or meta_raw.get("drug_name")
                    or meta_raw.get("program_name")
                    or meta_raw.get("allergen_name")
                )
                if not has_explicit_label:
                    meta = dict(meta_raw)
                    cuuid = str(meta.get("concept_uuid") or "").strip().upper()
                    matched_row = (self._by_uuid or {}).get(cuuid)
                    if matched_row is None:
                        for code in extract_record_codes(meta):
                            matched_row = (self._by_code or {}).get(code.upper())
                            if matched_row is not None:
                                break
                    if matched_row is not None:
                        if not meta.get("concept_name") and matched_row.get("preferred_name"):
                            meta["concept_name"] = matched_row["preferred_name"]
                        if not meta.get("concept_class") and matched_row.get("concept_class"):
                            meta["concept_class"] = matched_row["concept_class"]
                        if not meta.get("units") and matched_row.get("units"):
                            meta["units"] = matched_row["units"]
                        if not meta.get("description") and matched_row.get("description"):
                            meta["description"] = matched_row["description"]
                        if not meta.get("synonyms") and matched_row.get("synonyms"):
                            meta["synonyms"] = matched_row["synonyms"]
                        existing_codes = list(meta.get("mapping_codes") or [])
                        for mc in matched_row.get("mapping_codes") or []:
                            if mc not in existing_codes:
                                existing_codes.append(mc)
                        if existing_codes:
                            meta["mapping_codes"] = existing_codes
                    item["metadata"] = meta
            out.append(item)
        return out

    def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
        augmented = self._augmented_records(inp.records)
        base_block, included = build_terminology_context(augmented, max_entries=12)
        if not base_block:
            return None
        if inp.token_counter(base_block) > inp.max_tokens:
            fitted = ""
            included = []
            for k in (8, 5, 3, 1):
                smaller, smaller_included = build_terminology_context(augmented, max_entries=k)
                if smaller and inp.token_counter(smaller) <= inp.max_tokens:
                    fitted = smaller
                    included = list(smaller_included)
                    break
            if not fitted:
                return None
            base_block = fitted

        bridge_block = build_turn_terminology_hints(
            augmented,
            inp.question,
            already_included_concepts=included,
            max_entries=4,
        )
        if bridge_block:
            candidate = "\n\n".join([base_block, bridge_block])
            if inp.token_counter(candidate) > inp.max_tokens:
                bridge_block = ""

        combined_tokens = inp.token_counter(
            "\n\n".join([base_block, bridge_block]) if bridge_block else base_block
        )
        return EnrichmentOutput(
            enricher_id=self.enricher_id,
            heading="",
            prompt_block=base_block,
            token_count=combined_tokens,
            disclosure=self.disclosure,
            metadata={
                "turn_prompt_block": bridge_block,
                "included_concepts": list(included),
            },
        )

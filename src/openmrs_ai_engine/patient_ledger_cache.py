"""Bounded in-memory per-patient QueryStore snapshot cache (zero disk persistence)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Any, Dict, Mapping, Sequence, Tuple

from .querystore_client import InconsistentSnapshotError, QueryStoreClient


@dataclass(frozen=True)
class CachedPatientLedger:
    patient_uuid: str
    snapshot_version: str
    records: Tuple[Mapping[str, Any], ...]
    completeness: Mapping[str, Any]
    etag: str = ""
    projection_complete: bool = True


class PatientLedgerCache:
    """Thread-safe bounded LRU cache keyed by ``(patient_uuid, snapshot_version)``.

    Never returns stale entries across snapshot versions and never persists PHI to disk.
    """

    def __init__(self, max_entries: int = 128) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._store: OrderedDict[Tuple[str, str], CachedPatientLedger] = OrderedDict()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)

    def get(self, patient_uuid: str, snapshot_version: str) -> CachedPatientLedger | None:
        if not patient_uuid or not snapshot_version:
            return None
        key = (patient_uuid, snapshot_version)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            self._store.move_to_end(key)
            return entry

    def get_latest_for_patient(self, patient_uuid: str) -> CachedPatientLedger | None:
        if not patient_uuid:
            return None
        with self._lock:
            for key in reversed(self._store):
                if key[0] == patient_uuid:
                    entry = self._store[key]
                    self._store.move_to_end(key)
                    return entry
        return None

    def put(
        self,
        patient_uuid: str,
        snapshot_version: str,
        records: Sequence[Mapping[str, Any]],
        completeness: Mapping[str, Any] | None = None,
        *,
        etag: str = "",
        projection_complete: bool = True,
    ) -> CachedPatientLedger:
        if not patient_uuid or not snapshot_version:
            raise ValueError("patient_uuid and snapshot_version are required")
        comp: Dict[str, Any] = dict(completeness or {})
        entry = CachedPatientLedger(
            patient_uuid=patient_uuid,
            snapshot_version=snapshot_version,
            records=tuple(dict(r) for r in records),
            completeness=comp,
            etag=etag,
            projection_complete=bool(comp.get("projection_complete", projection_complete)),
        )
        with self._lock:
            stale_keys = [
                k for k in self._store if k[0] == patient_uuid and k[1] != snapshot_version
            ]
            for stale in stale_keys:
                del self._store[stale]
            key = (patient_uuid, snapshot_version)
            self._store[key] = entry
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)
        return entry

    def invalidate_patient(self, patient_uuid: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k[0] == patient_uuid]
            for k in keys:
                del self._store[k]
            return len(keys)

    async def get_or_fetch(
        self, patient_uuid: str, client: QueryStoreClient
    ) -> CachedPatientLedger:
        """Revalidate against QueryStore with ``If-None-Match`` and retry once on snapshot drift."""
        current = self.get_latest_for_patient(patient_uuid)
        if_none_match = (current.etag or None) if current is not None else None
        try:
            fetched = await client.fetch_patient_ledger(
                patient_uuid, if_none_match=if_none_match
            )
        except InconsistentSnapshotError:
            fetched = await client.fetch_patient_ledger(
                patient_uuid, if_none_match=if_none_match
            )
        if fetched.not_modified and current is not None:
            return current
        records = list(fetched.records or [])
        version = str(fetched.snapshot_id or fetched.etag or f"count:{len(records)}")
        return self.put(
            patient_uuid,
            version,
            records,
            {"projection_complete": fetched.projection_complete},
            etag=str(fetched.etag or ""),
            projection_complete=fetched.projection_complete,
        )

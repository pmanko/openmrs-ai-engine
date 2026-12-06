"""In-process DDInter 2.0 + RxNorm + CIEL medication-safety checker.

Consolidates substance resolution, fixed-dose combination (FDC) expansion,
cross-reactivity groups, active-order duration filtering, and drug-drug /
drug-allergy / drug-condition checking directly inside ``openmrs-ai-engine``,
eliminating the separate ``ddi-service`` HTTP container.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import gzip
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from openmrs_ai_core.ports import (
    EnrichmentDisclosure,
    SafetyCheckOutcome,
    SafetyWarningItem,
)

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_DDI_SQLITE_GZ_PATH = ASSETS_DIR / "ddi_kb.sqlite.gz"
DEFAULT_CROSS_REACTIVITY_PATH = ASSETS_DIR / "cross_reactivity_groups.json"

AMPATH_LEGACY_CIEL_TO_DRUGS: Dict[str, Tuple[str, ...]] = {
    "625": ("stavudine",),
    "628": ("lamivudine",),
    "630": ("lamivudine", "zidovudine"),
    "631": ("nevirapine",),
    "633": ("efavirenz",),
    "656": ("isoniazid",),
    "794": ("lopinavir", "ritonavir"),
    "916": ("sulfamethoxazole", "trimethoprim"),
    "1131": ("rifampicin", "isoniazid", "pyrazinamide", "ethambutol"),
}

ALIAS_OVERRIDES: Dict[str, Tuple[str, ...]] = {
    "rifampin": ("rifampicin",),
    "acetaminophen": ("paracetamol",),
    "co-trimoxazole": ("sulfamethoxazole", "trimethoprim"),
    "cotrimoxazole": ("sulfamethoxazole", "trimethoprim"),
    "tmp-smx": ("sulfamethoxazole", "trimethoprim"),
    "bactrim": ("sulfamethoxazole", "trimethoprim"),
    "septra": ("sulfamethoxazole", "trimethoprim"),
    "combivir": ("lamivudine", "zidovudine"),
    "kaletra": ("lopinavir", "ritonavir"),
    "tenofovir": ("tenofovir disoproxil",),
    "tdf": ("tenofovir disoproxil",),
    "taf": ("tenofovir alafenamide",),
    "d4t": ("stavudine",),
    "3tc": ("lamivudine",),
    "azt": ("zidovudine",),
    "zdv": ("zidovudine",),
    "nvp": ("nevirapine",),
    "efv": ("efavirenz",),
    "dtg": ("dolutegravir",),
    "tld": ("tenofovir disoproxil", "lamivudine", "dolutegravir"),
    "rhze": ("rifampicin", "isoniazid", "pyrazinamide", "ethambutol"),
    "inh": ("isoniazid",),
}

CLINICAL_SHORT_ALIASES: frozenset[str] = frozenset(
    {"d4t", "3tc", "azt", "zdv", "nvp", "efv", "dtg", "tdf", "taf", "tld", "rhze", "inh"}
)

AMBIGUOUS_SINGLE_WORDS: frozenset[str] = frozenset(
    {
        "acid", "aid", "aim", "air", "all", "arm", "art", "ask", "base", "bed", "bit",
        "box", "can", "cap", "care", "case", "coal", "cold", "cut", "day", "diet",
        "dose", "drug", "dry", "due", "ear", "end", "eye", "fast", "fat", "fit",
        "fix", "flu", "for", "gas", "gel", "get", "gold", "gum", "had", "has",
        "heat", "her", "high", "him", "his", "hot", "ice", "ill", "iron", "key",
        "lab", "lead", "leg", "less", "lime", "line", "lip", "low", "man", "map",
        "may", "men", "met", "mint", "mix", "more", "most", "nap", "net", "new",
        "nil", "none", "nor", "not", "note", "now", "oil", "old", "one", "only",
        "oral", "out", "own", "pain", "pair", "pan", "part", "past", "patch", "per",
        "pill", "plan", "plus", "poor", "port", "post", "put", "rate", "raw", "red",
        "rest", "risk", "rod", "row", "run", "safe", "salt", "same", "scan", "see",
        "set", "she", "shot", "show", "side", "sign", "six", "skin", "slow", "some",
        "sort", "step", "stop", "sub", "such", "sum", "sun", "tab", "take", "tea",
        "ten", "test", "than", "that", "the", "them", "then", "they", "this", "time",
        "tip", "too", "top", "true", "two", "urea", "use", "very", "via", "wait",
        "war", "was", "water", "way", "weak", "week", "well", "were", "what", "when",
        "who", "why", "will", "with", "word", "work", "year", "your", "zero", "zinc",
    }
)

ALLERGY_CLASS_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "sulfa": ("sulfamethoxazole", "sulfadiazine", "sulfasalazine", "dapsone"),
    "sulfonamide": ("sulfamethoxazole", "sulfadiazine", "sulfasalazine", "dapsone"),
    "penicillin": ("amoxicillin", "ampicillin", "penicillin", "piperacillin", "flucloxacillin"),
    "beta-lactam": ("amoxicillin", "ampicillin", "penicillin", "ceftriaxone", "cefuroxime"),
    "nsaid": ("ibuprofen", "diclofenac", "naproxen", "indomethacin", "meloxicam", "aspirin"),
    "aspirin": ("aspirin", "acetylsalicylic"),
}

_CIEL_CODE_RE = re.compile(r"^(?:CIEL:)?(\d+)(?:A{20,})?$", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_DOSE_SUFFIX_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|ug|g|kg|ml|l|iu|units?|tablets?|tabs?|caps?|capsules?|solution|suspension|syrup|cream|ointment)\b.*$",
    re.IGNORECASE,
)
_ORDER_DURATION_RE = re.compile(
    r"\bDuration:\s*(\d+(?:\.\d+)?)\s*(days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
_SEVERITY_RANK = {"major": 0, "moderate": 1, "minor": 2, "unknown": 3}
_ACTIONABLE_SEVERITIES = frozenset({"major", "moderate"})


def _normalize_ciel(raw: Any) -> Optional[str]:
    text = str(raw or "").strip()
    if not text:
        return None
    m = _CIEL_CODE_RE.fullmatch(text)
    return m.group(1) if m else None


def _order_is_active(
    meta: Mapping[str, Any],
    text: str,
    reference_date: Optional[str],
    *,
    order_date: Optional[str] = None,
) -> bool:
    action = str(meta.get("action") or "").strip().upper()
    if action == "DISCONTINUE":
        return False
    stopped = str(meta.get("date_stopped") or "").strip()
    if stopped:
        if reference_date:
            try:
                if date.fromisoformat(stopped[:10]) <= date.fromisoformat(reference_date[:10]):
                    return False
            except ValueError:
                return False
        else:
            return False
    expire = str(meta.get("auto_expire_date") or "").strip()
    if expire and reference_date:
        try:
            if date.fromisoformat(expire[:10]) <= date.fromisoformat(reference_date[:10]):
                return False
        except ValueError:
            pass
    lower = text.lower()
    if "action: discontinue" in lower or "no longer in force" in lower or ". stopped:" in lower:
        return False
    if reference_date and order_date:
        raw_val = meta.get("duration")
        raw_unit = str(meta.get("duration_units") or "").strip()
        if raw_val is None or not raw_unit:
            match = _ORDER_DURATION_RE.search(text)
            if match:
                raw_val, raw_unit = match.group(1), match.group(2)
        if raw_val is not None and raw_unit:
            try:
                ref_dt = date.fromisoformat(reference_date[:10])
                start_dt = date.fromisoformat(str(order_date)[:10])
                val = float(raw_val)
                if val > 0:
                    ulow = raw_unit.lower()
                    if ulow.startswith("day"):
                        days = max(1, round(val))
                    elif ulow.startswith("week"):
                        days = max(1, round(val * 7))
                    elif ulow.startswith("month"):
                        days = max(1, round(val * 30.4375))
                    elif ulow.startswith("year"):
                        days = max(1, round(val * 365.25))
                    else:
                        days = 0
                    if days and (start_dt.toordinal() + days) <= ref_dt.toordinal():
                        return False
            except (TypeError, ValueError):
                pass
    return True


def _condition_is_active(meta: Mapping[str, Any], text: str) -> bool:
    status = str(meta.get("clinical_status") or "").strip().upper()
    if status in {"INACTIVE", "RESOLVED", "REMISSION"} or meta.get("end_date"):
        return False
    lower = text.lower()
    return "status: inactive" not in lower and "status: resolved" not in lower


@dataclass
class DdiKnowledgeIndex:
    schema_version: str
    provenance: Dict[str, Any]
    drugs_by_id: Dict[str, Dict[str, Any]]
    by_ciel_code: Dict[str, List[Dict[str, Any]]]
    by_ciel_uuid: Dict[str, List[Dict[str, Any]]]
    by_alias: Dict[str, List[Dict[str, Any]]]
    interactions: Dict[Tuple[str, str], Tuple[str, str]]
    mechanisms: Dict[str, str]
    disease_interactions: Dict[str, List[Tuple[str, str, str]]] = field(default_factory=dict)
    disease_notes: Dict[str, str] = field(default_factory=dict)
    searchable_aliases: frozenset[str] = field(default_factory=frozenset)
    cross_reactivity_groups: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        sqlite_gz_path: Path = DEFAULT_DDI_SQLITE_GZ_PATH,
        cross_reactivity_path: Path = DEFAULT_CROSS_REACTIVITY_PATH,
    ) -> "DdiKnowledgeIndex":
        raw = gzip.decompress(sqlite_gz_path.read_bytes())
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        conn.deserialize(raw)

        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        schema_version = str(meta.get("schema_version") or "1.5")
        provenance = json.loads(meta.get("provenance_json") or "{}")

        drugs_by_id: Dict[str, Dict[str, Any]] = {}
        by_ciel_code: Dict[str, List[Dict[str, Any]]] = {}
        by_ciel_uuid: Dict[str, List[Dict[str, Any]]] = {}
        by_alias: Dict[str, List[Dict[str, Any]]] = {}

        def add_unique(bucket: Dict[str, List[Dict[str, Any]]], key: str, drug: Dict[str, Any]) -> None:
            k = key.strip().casefold()
            if not k:
                return
            existing = bucket.setdefault(k, [])
            if all(d["id"] != drug["id"] for d in existing):
                existing.append(drug)

        cur = conn.execute(
            "SELECT id, name, rxcui, rxnorm_name, drugbank_id, atc_json, "
            "brand_names_json, international_names_json, abbreviations_json, ciel_json FROM drugs"
        )
        for did, name, rxcui, rxnorm_name, db_id, atc_j, brand_j, intl_j, abbr_j, ciel_j in cur.fetchall():
            drug = {
                "id": did,
                "name": name,
                "rxcui": rxcui or None,
                "rxnorm_name": rxnorm_name or "",
                "drugbank_id": db_id or "",
                "atc": json.loads(atc_j) if atc_j else [],
                "brand_names": json.loads(brand_j) if brand_j else [],
                "international_names": json.loads(intl_j) if intl_j else [],
                "abbreviations": json.loads(abbr_j) if abbr_j else [],
                "ciel": json.loads(ciel_j) if ciel_j else [],
            }
            drugs_by_id[did] = drug
            for raw_alias in (
                [drug["name"], drug["rxnorm_name"]]
                + list(drug["brand_names"])
                + list(drug["international_names"])
                + list(drug["abbreviations"])
            ):
                if isinstance(raw_alias, str) and raw_alias.strip():
                    add_unique(by_alias, raw_alias, drug)
            for ciel in drug["ciel"]:
                if not isinstance(ciel, Mapping):
                    continue
                code = _normalize_ciel(ciel.get("code"))
                if code:
                    add_unique(by_ciel_code, code, drug)
                cuuid = str(ciel.get("uuid") or "").strip().upper()
                if cuuid:
                    by_ciel_uuid.setdefault(cuuid, [])
                    if all(d["id"] != did for d in by_ciel_uuid[cuuid]):
                        by_ciel_uuid[cuuid].append(drug)
                cname = str(ciel.get("name") or "").strip()
                if cname and "/" not in cname:
                    add_unique(by_alias, cname, drug)

        for alias, targets in ALIAS_OVERRIDES.items():
            for target_name in targets:
                for matched in by_alias.get(target_name.casefold(), ()):
                    add_unique(by_alias, alias, matched)

        interactions: Dict[Tuple[str, str], Tuple[str, str]] = {}
        for a, b, sev, mid in conn.execute("SELECT drug_a, drug_b, severity, mechanism_id FROM interactions"):
            pair = (a, b) if a <= b else (b, a)
            interactions[pair] = (sev, mid)

        mechanisms = {
            mid: text
            for mid, text in conn.execute("SELECT id, text FROM mechanisms")
            if text
        }
        disease_interactions: Dict[str, List[Tuple[str, str, str]]] = {}
        for did, cond, sev, nid in conn.execute(
            "SELECT drug_id, condition, severity, note_id FROM disease_interactions"
        ):
            disease_interactions.setdefault(str(did), []).append((str(cond), str(sev), str(nid)))
        disease_notes = {
            str(nid): str(text)
            for nid, text in conn.execute("SELECT id, text FROM disease_notes")
            if text
        }
        conn.close()

        groups: List[Dict[str, Any]] = []
        if cross_reactivity_path.is_file():
            cr_data = json.loads(cross_reactivity_path.read_text(encoding="utf-8"))
            groups = list(cr_data.get("groups") or [])

        searchable = frozenset(
            k
            for k in by_alias
            if (len(k) >= 4 or k in CLINICAL_SHORT_ALIASES) and k not in AMBIGUOUS_SINGLE_WORDS
        )
        return cls(
            schema_version=schema_version,
            provenance=provenance,
            drugs_by_id=drugs_by_id,
            by_ciel_code=by_ciel_code,
            by_ciel_uuid=by_ciel_uuid,
            by_alias=by_alias,
            interactions=interactions,
            mechanisms=mechanisms,
            disease_interactions=disease_interactions,
            disease_notes=disease_notes,
            searchable_aliases=searchable,
            cross_reactivity_groups=groups,
        )

    def resolve_names_or_codes_grouped(self, tokens: Sequence[str]) -> List[List[Dict[str, Any]]]:
        groups: List[List[Dict[str, Any]]] = []
        for raw in tokens:
            s = str(raw or "").strip()
            if not s:
                continue
            code = _normalize_ciel(s)
            if code:
                grp: List[Dict[str, Any]] = []
                grp_seen: Set[str] = set()
                if code in AMPATH_LEGACY_CIEL_TO_DRUGS:
                    for name in AMPATH_LEGACY_CIEL_TO_DRUGS[code]:
                        for d in self.by_alias.get(name, ()):
                            if d["id"] not in grp_seen:
                                grp_seen.add(d["id"])
                                grp.append(d)
                for d in self.by_ciel_code.get(code, ()):
                    if d["id"] not in grp_seen:
                        grp_seen.add(d["id"])
                        grp.append(d)
                if grp:
                    groups.append(grp)
                continue
            cuuid = s.upper()
            if cuuid in self.by_ciel_uuid:
                grp = list(self.by_ciel_uuid[cuuid])
                if grp:
                    groups.append(grp)
                continue
            parts = [p.strip() for p in re.split(r"[/+,;]|\band\b", s, flags=re.I) if p.strip()]
            for part in (s, *parts):
                cleaned = _DOSE_SUFFIX_RE.sub("", part).strip(" .,:;()[]{}")
                matched_part: List[Dict[str, Any]] = []
                seen_part: Set[str] = set()
                for variant in (part, cleaned):
                    key = variant.casefold()
                    for d in self.by_alias.get(key, ()):
                        if d["id"] not in seen_part:
                            seen_part.add(d["id"])
                            matched_part.append(d)
                if matched_part:
                    groups.append(matched_part)
        return groups

    def resolve_names_or_codes(self, tokens: Sequence[str]) -> List[Dict[str, Any]]:
        seen_ids: Set[str] = set()
        resolved: List[Dict[str, Any]] = []
        for grp in self.resolve_names_or_codes_grouped(tokens):
            for d in grp:
                if d["id"] not in seen_ids:
                    seen_ids.add(d["id"])
                    resolved.append(d)
        return resolved

    def resolve_record_drug_groups(self, metadata: Mapping[str, Any]) -> List[List[Dict[str, Any]]]:
        tokens: List[str] = []
        for raw_code in metadata.get("mapping_codes") or ():
            code = _normalize_ciel(raw_code)
            if code:
                tokens.append(f"CIEL:{code}")
        for uuid_key in ("concept_uuid", "drug_uuid"):
            raw_u = metadata.get(uuid_key)
            if raw_u:
                tokens.append(str(raw_u))
        groups = self.resolve_names_or_codes_grouped(tokens)
        if groups:
            return groups
        name_tokens: List[str] = []
        for name_key in ("drug_name", "concept_name"):
            raw_n = metadata.get(name_key)
            if raw_n:
                name_tokens.append(str(raw_n))
        return self.resolve_names_or_codes_grouped(name_tokens)

    def resolve_record_drugs(self, metadata: Mapping[str, Any]) -> List[Dict[str, Any]]:
        seen_ids: Set[str] = set()
        out: List[Dict[str, Any]] = []
        for grp in self.resolve_record_drug_groups(metadata):
            for d in grp:
                if d["id"] not in seen_ids:
                    seen_ids.add(d["id"])
                    out.append(d)
        return out

    def scan_text_drug_groups(self, text: str) -> List[List[Dict[str, Any]]]:
        if not text:
            return []
        words = [w.casefold() for w in _TOKEN_RE.findall(text)]
        if not words:
            return []
        groups: List[List[Dict[str, Any]]] = []

        def collect(alias_key: str) -> None:
            if alias_key not in self.searchable_aliases:
                return
            grp = list(self.by_alias.get(alias_key, ()))
            if grp:
                groups.append(grp)

        n = len(words)
        for i in range(n):
            collect(words[i])
            if i + 1 < n:
                collect(f"{words[i]} {words[i + 1]}")
            if i + 2 < n:
                collect(f"{words[i]} {words[i + 1]} {words[i + 2]}")
        return groups

    def scan_text_drugs(self, text: str) -> List[Dict[str, Any]]:
        seen_ids: Set[str] = set()
        found: List[Dict[str, Any]] = []
        for grp in self.scan_text_drug_groups(text):
            for drug in grp:
                if drug["id"] not in seen_ids:
                    seen_ids.add(drug["id"])
                    found.append(drug)
        return found

    def lookup_interaction(self, drug_a: Mapping[str, Any], drug_b: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
        if drug_a["id"] == drug_b["id"]:
            return None
        pair = (drug_a["id"], drug_b["id"]) if drug_a["id"] <= drug_b["id"] else (drug_b["id"], drug_a["id"])
        hit = self.interactions.get(pair)
        if not hit:
            return None
        sev, mid = hit
        if sev.strip().casefold() not in _ACTIONABLE_SEVERITIES:
            return None
        return sev, self.mechanisms.get(mid, "")

    def match_allergy(self, drug: Mapping[str, Any], allergy_tokens: Sequence[str]) -> Optional[str]:
        drug_names = {
            str(drug.get("name") or "").casefold(),
            str(drug.get("rxnorm_name") or "").casefold(),
        }
        drug_names.update(str(a).casefold() for a in (drug.get("brand_names") or ()))
        drug_atc = {str(a).strip().upper() for a in (drug.get("atc") or ()) if str(a).strip()}

        for token in allergy_tokens:
            low = str(token or "").strip().casefold()
            if not low:
                continue
            if any(low in dn or dn in low for dn in drug_names if dn):
                return token
            for class_kw, members in ALLERGY_CLASS_SYNONYMS.items():
                if class_kw in low and any(m in dn for m in members for dn in drug_names if dn):
                    return token
            for group in self.cross_reactivity_groups:
                gtoks = [str(t).casefold() for t in (group.get("tokens") or ())]
                gmembers = [str(m).casefold() for m in (group.get("members") or ())]
                gprefixes = [str(p).upper() for p in (group.get("atcPrefixes") or ())]
                if any(t in low for t in gtoks):
                    if any(m in dn for m in gmembers for dn in drug_names if dn):
                        return token
                    if any(atc.startswith(pref) for atc in drug_atc for pref in gprefixes):
                        return token
        return None


def _infer_reference_date(records: Sequence[Mapping[str, Any]]) -> Optional[str]:
    dates: List[str] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        for key in ("clinicalDate", "date"):
            val = str(rec.get(key) or "").strip()
            if len(val) >= 10 and _ISO_DATE_RE.fullmatch(val[:10]):
                dates.append(val[:10])
    return max(dates) if dates else None


class DdinterDrugSafetyChecker:
    """Lazy in-process medication-safety pack implementing ``MedicationSafetyChecker``."""

    checker_id = "drug_safety_packs"
    disclosure = EnrichmentDisclosure(
        enricher_id="drug_safety_packs",
        version="1.5.0",
        kind="medication_safety",
        scope_summary="In-process DDInter 2.0 + RxNorm + CIEL substance resolution, FDC expansion, and DDI alerts.",
        limitations="Deterministic interaction lookup over recognized substances; clinical pharmacist review applies.",
        license="MPL-2.0 / DDInter 2.0 Academic & Clinical Reference",
    )

    def __init__(
        self,
        sqlite_gz_path: Path = DEFAULT_DDI_SQLITE_GZ_PATH,
        cross_reactivity_path: Path = DEFAULT_CROSS_REACTIVITY_PATH,
    ) -> None:
        self._sqlite_gz_path = sqlite_gz_path
        self._cross_reactivity_path = cross_reactivity_path
        self._lock = threading.Lock()
        self._index: Optional[DdiKnowledgeIndex] = None

    def _get_index(self) -> DdiKnowledgeIndex:
        with self._lock:
            if self._index is None:
                self._index = DdiKnowledgeIndex.load(
                    self._sqlite_gz_path, self._cross_reactivity_path
                )
            return self._index

    def resolve_substances(self, text: str) -> Set[str]:
        idx = self._get_index()
        drugs = idx.scan_text_drugs(text)
        return {str(d["name"]).lower() for d in drugs}

    def evaluate(
        self,
        *,
        patient_uuid: str,
        question: str,
        records: Sequence[Mapping[str, Any]],
        reference_date: Optional[str] = None,
    ) -> SafetyCheckOutcome:
        idx = self._get_index()
        ref_date = reference_date or _infer_reference_date(records)

        active_order_count = 0
        mapped_active_order_count = 0
        active_ids: List[str] = []
        seen_active_ids: Set[str] = set()
        order_sources: Dict[str, List[int]] = {}
        allergy_tokens: List[str] = []
        active_conditions: List[str] = []
        order_idx = 0

        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            raw_type = str(rec.get("resourceType") or "").strip().lower()
            norm_type = re.sub(r"[^a-z]", "", raw_type)
            meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
            text = str(rec.get("text") or rec.get("display") or "")

            if norm_type in {"drugorder", "medicationdispense"} or (
                not meta and norm_type in {"", "inlinerecord"} and idx.scan_text_drugs(text)
            ):
                if not _order_is_active(
                    meta, text, ref_date, order_date=str(rec.get("clinicalDate") or rec.get("date") or "") or None
                ):
                    continue
                active_order_count += 1
                is_structured_order = bool(meta and norm_type in {"drugorder", "medicationdispense"})
                matched_groups = idx.resolve_record_drug_groups(meta) if meta else []
                if not matched_groups:
                    matched_groups = idx.scan_text_drug_groups(text)
                    is_structured_order = False if not meta else is_structured_order
                if matched_groups:
                    mapped_active_order_count += 1
                if is_structured_order and matched_groups:
                    order_idx += 1
                    record_order_id = order_idx
                    for grp in matched_groups:
                        for drug in grp:
                            did = drug["id"]
                            if did not in seen_active_ids:
                                seen_active_ids.add(did)
                                active_ids.append(did)
                            order_sources.setdefault(did, []).append(record_order_id)
                else:
                    for grp in matched_groups:
                        order_idx += 1
                        for drug in grp:
                            did = drug["id"]
                            if did not in seen_active_ids:
                                seen_active_ids.add(did)
                                active_ids.append(did)
                            order_sources.setdefault(did, []).append(order_idx)
            elif norm_type in {"allergy", "allergyintolerance"}:
                if str(meta.get("verification_status") or "").strip().upper() == "REFUTED":
                    continue
                for key in ("allergen_name", "allergen_non_coded", "concept_name"):
                    val = str(meta.get(key) or "").strip()
                    if val and val not in allergy_tokens:
                        allergy_tokens.append(val)
                if not meta and text:
                    cleaned_allergy = re.sub(r"^\(\d{4}-\d{2}-\d{2}\)\s*Allergy(?:\s*to)?:\s*", "", text, flags=re.I).strip()
                    if cleaned_allergy and cleaned_allergy not in allergy_tokens:
                        allergy_tokens.append(cleaned_allergy)
            elif norm_type in {"condition", "diagnosis"}:
                if _condition_is_active(meta, text):
                    for key in ("concept_name", "non_coded"):
                        val = str(meta.get(key) or "").strip()
                        if val and val not in active_conditions:
                            active_conditions.append(val)
                    if not meta and text:
                        cleaned_cond = re.sub(
                            r"^\(\d{4}-\d{2}-\d{2}\)\s*(?:Condition|Diagnosis):\s*",
                            "",
                            text,
                            flags=re.I,
                        ).split(".", 1)[0].strip()
                        if cleaned_cond and cleaned_cond not in active_conditions:
                            active_conditions.append(cleaned_cond)

        question_drugs = idx.scan_text_drugs(question)
        extra_ids = [d["id"] for d in question_drugs if d["id"] not in seen_active_ids]
        candidate_ids = list(dict.fromkeys([*active_ids, *extra_ids]))
        active_set = set(active_ids)

        def same_single_combination_order(a_id: str, b_id: str) -> bool:
            sa = set(order_sources.get(a_id) or ())
            sb = set(order_sources.get(b_id) or ())
            return bool(sa) and sa == sb and len(sa) == 1

        warnings: List[SafetyWarningItem] = []
        drug_references: List[Dict[str, Any]] = []
        facts_lines: List[str] = []
        seen_keys: Set[Tuple[str, ...]] = set()

        # 1. Allergy cross-reactivity warnings
        for did in candidate_ids:
            drug = idx.drugs_by_id.get(did)
            if not drug:
                continue
            matched_allergy = idx.match_allergy(drug, allergy_tokens)
            if matched_allergy:
                key = ("allergy", did)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                dname = str(drug["name"])
                summary = f"{dname} conflicts with documented allergy '{matched_allergy}'."
                warnings.append(
                    SafetyWarningItem(
                        severity="major",
                        category="drug_allergy",
                        summary=summary,
                        substances=(dname.lower(),),
                        reference_ids=(f"ddi-allergy:{did}",),
                    )
                )
                drug_references.append(
                    {
                        "sourceId": f"ddi-allergy:{did}",
                        "source": "DDInter 2.0 / OpenMRS Cross-Reactivity Pack",
                        "resourceType": "KnowledgeReference",
                        "resourceUuid": f"ddi-allergy-{did}",
                        "title": f"Allergy Contraindication: {dname}",
                        "text": summary,
                        "provenance": dict(idx.provenance),
                    }
                )

        # 1b. Drug-condition warnings for active diagnoses
        if active_conditions:
            for did in candidate_ids:
                drug = idx.drugs_by_id.get(did)
                if not drug:
                    continue
                dname = str(drug["name"])
                for cond_label, sev, nid in idx.disease_interactions.get(did, ()):
                    sev_norm = sev.strip().lower()
                    if sev_norm not in _ACTIONABLE_SEVERITIES:
                        continue
                    cond_low = cond_label.strip().casefold()
                    if len(cond_low) < 4:
                        continue
                    matched_active = next(
                        (
                            ac
                            for ac in active_conditions
                            if len(ac.strip()) >= 4
                            and (ac.casefold() in cond_low or cond_low in ac.casefold())
                        ),
                        None,
                    )
                    if not matched_active:
                        continue
                    key = ("condition", did, cond_low)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    note = idx.disease_notes.get(nid, "")
                    summary = (
                        f"{dname} + active condition '{matched_active}' ({sev_norm}): {note}"
                        if note
                        else f"{dname} has a {sev_norm} disease precaution with '{matched_active}'."
                    )
                    ref_id = f"ddi-condition:{did}:{nid}"
                    warnings.append(
                        SafetyWarningItem(
                            severity=sev_norm,
                            category="drug_condition",
                            summary=summary[:500],
                            substances=(dname.lower(),),
                            reference_ids=(ref_id,),
                        )
                    )
                    if len(drug_references) < 5:
                        drug_references.append(
                            {
                                "sourceId": ref_id,
                                "source": "DDInter 2.0 (via openmrs-ddi-knowledge-base)",
                                "resourceType": "KnowledgeReference",
                                "resourceUuid": ref_id.replace(":", "-"),
                                "title": f"Condition Precaution: {dname} / {matched_active} ({sev_norm})",
                                "text": summary[:500],
                                "provenance": dict(idx.provenance),
                            }
                        )

        # 2. Pairwise DDIs across distinct orders and question-referenced drugs
        ddi_hits: List[Tuple[int, int, str, str, str, Tuple[str, str], str]] = []
        extra_set = set(extra_ids)
        for i, a_id in enumerate(candidate_ids):
            drug_a = idx.drugs_by_id.get(a_id)
            if not drug_a:
                continue
            for b_id in candidate_ids[i + 1 :]:
                drug_b = idx.drugs_by_id.get(b_id)
                if not drug_b:
                    continue
                if a_id in active_set and b_id in active_set and same_single_combination_order(a_id, b_id):
                    continue
                hit = idx.lookup_interaction(drug_a, drug_b)
                if not hit:
                    continue
                sev, mech = hit
                pair = tuple(sorted((a_id, b_id)))
                key = ("ddi", pair[0], pair[1])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                name_a = str(drug_a["name"])
                name_b = str(drug_b["name"])
                subs = tuple(sorted((name_a.lower(), name_b.lower())))
                is_delta = (a_id in extra_set) or (b_id in extra_set)
                sev_norm = sev.strip().lower()
                sev_rank = _SEVERITY_RANK.get(sev_norm, 9)
                summary = (
                    f"{subs[0].capitalize()} + {subs[1]} ({sev_norm} interaction): {mech}"
                    if mech
                    else f"{subs[0].capitalize()} + {subs[1]} ({sev_norm} interaction)."
                )
                ddi_hits.append(
                    (
                        0 if is_delta else 1,
                        sev_rank,
                        f"{subs[0]}:{subs[1]}",
                        sev_norm,
                        summary,
                        subs,
                        f"ddi-reference:{pair[0]}:{pair[1]}",
                    )
                )

        ddi_hits.sort(key=lambda item: (item[0], item[1], item[2]))
        for _delta, _rank, _key, sev_norm, summary, subs, ref_id in ddi_hits[:8]:
            warnings.append(
                SafetyWarningItem(
                    severity=sev_norm,
                    category="drug_drug",
                    summary=summary,
                    substances=subs,
                    reference_ids=(ref_id,),
                )
            )
            if len(drug_references) < 5:
                drug_references.append(
                    {
                        "sourceId": ref_id,
                        "source": "DDInter 2.0 (via openmrs-ddi-knowledge-base)",
                        "resourceType": "KnowledgeReference",
                        "resourceUuid": ref_id.replace(":", "-"),
                        "title": f"Interaction: {' + '.join(s.capitalize() for s in subs)} ({sev_norm})",
                        "text": summary,
                        "provenance": dict(idx.provenance),
                    }
                )

        active_names = [str(idx.drugs_by_id[did]["name"]) for did in active_ids if did in idx.drugs_by_id]
        if active_names or warnings:
            facts_lines.append("Medication safety context (DDInter 2.0 / RxNorm / CIEL):")
            if active_names:
                facts_lines.append(f"- Resolved active ingredients: {', '.join(active_names)}")
            if extra_ids:
                q_names = [str(idx.drugs_by_id[did]["name"]) for did in extra_ids if did in idx.drugs_by_id]
                if q_names:
                    facts_lines.append(f"- Question-referenced drugs: {', '.join(q_names)}")
            for w in warnings[:5]:
                facts_lines.append(f"- {w.severity.capitalize()} {w.category}: {w.summary}")

        issues: List[str] = []
        if mapped_active_order_count < active_order_count:
            issues.append("unmapped_active_medication")

        return SafetyCheckOutcome(
            status="limited" if issues else "checked",
            package_id="openmrs-ddinter2-ciel",
            package_version=idx.schema_version,
            warnings=tuple(warnings),
            prompt_facts_block="\n".join(facts_lines),
            drug_references=tuple(drug_references),
            issues=tuple(issues),
        )

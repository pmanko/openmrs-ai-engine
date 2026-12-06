"""Lazy WHO SMART HIV & primary-care clinical guideline enricher backed by SQLite FTS5 BM25."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openmrs_ai_core.ports import EnrichmentDisclosure, EnrichmentInput, EnrichmentOutput
from openmrs_ai_extensions.terminology_kb.compiler import extract_chart_clinical_signals

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "assets" / "corpus.jsonl"
_TERM = re.compile(r"[A-Za-z0-9]+")


def _expand_code_aliases(code: str) -> set[str]:
    cleaned = str(code or "").strip()
    if not cleaned:
        return set()
    upper = cleaned.upper()
    out = {upper}
    if upper.startswith("WHO-ATC:"):
        tail = upper[len("WHO-ATC:") :]
        out.update({f"ATC:{tail}", tail})
    elif upper.startswith("ATC:"):
        tail = upper[len("ATC:") :]
        out.update({f"WHO-ATC:{tail}", tail})
    elif upper.startswith("ICD-10-WHO:"):
        tail = upper[len("ICD-10-WHO:") :]
        out.update({f"ICD-10:{tail}", f"ICD10:{tail}"})
    elif upper.startswith("ICD-10:"):
        tail = upper[len("ICD-10:") :]
        out.update({f"ICD-10-WHO:{tail}", f"ICD10:{tail}"})
    elif upper.startswith("ICD10:"):
        tail = upper[len("ICD10:") :]
        out.update({f"ICD-10:{tail}", f"ICD-10-WHO:{tail}"})
    elif upper.startswith("SNOMED-CT:"):
        tail = upper[len("SNOMED-CT:") :]
        out.update({f"SNOMEDCT:{tail}", f"SNOMED:{tail}"})
    elif upper.startswith("SNOMEDCT:"):
        tail = upper[len("SNOMEDCT:") :]
        out.update({f"SNOMED-CT:{tail}", f"SNOMED:{tail}"})
    elif upper.startswith("SNOMED:"):
        tail = upper[len("SNOMED:") :]
        out.update({f"SNOMED-CT:{tail}", f"SNOMEDCT:{tail}"})
    return out


def _normalize_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    codes = [str(c) for c in (row.get("codes") or []) if c]
    expanded_codes: set[str] = set()
    for code in codes:
        expanded_codes.update(_expand_code_aliases(code))
    return {
        "id": str(row.get("id") or ""),
        "title": str(row.get("title") or ""),
        "text": str(row.get("text") or ""),
        "source": str(row.get("source") or ""),
        "version": str(row.get("version") or ""),
        "section": str(row.get("section") or ""),
        "strength": str(row.get("strength") or ""),
        "population": str(row.get("population") or ""),
        "url": str(row.get("url") or ""),
        "license": str(row.get("license") or ""),
        "codes": codes,
        "_code_variants": expanded_codes,
    }


def _result_payload(row: Mapping[str, Any], score: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "id": row["id"],
        "title": row["title"],
        "text": row["text"],
        "source": row["source"],
        "version": row["version"],
        "url": row["url"],
        "license": row["license"],
        "score": float(score),
    }
    for extra in ("section", "strength", "population"):
        if row.get(extra):
            out[extra] = row[extra]
    return out


class _FtsCorpusIndex:
    """SQLite FTS5 BM25 index with pure-Python keyword fallback and code-first hybrid ranking."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.mtime_ns: Optional[int] = None
        if path.is_file():
            try:
                self.mtime_ns = os.stat(path).st_mtime_ns
            except OSError:
                self.mtime_ns = None
        raw_rows: List[Dict[str, Any]] = []
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    raw_rows.append(json.loads(line))
        self.rows = [_normalize_row(r) for r in raw_rows]
        self._by_id = {r["id"]: r for r in self.rows if r["id"]}
        self.conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.execute(
                "CREATE VIRTUAL TABLE kb USING fts5("
                "id UNINDEXED, title, text, source UNINDEXED, version UNINDEXED, "
                "url UNINDEXED, license UNINDEXED, tokenize='porter')"
            )
            for r in self.rows:
                conn.execute(
                    "INSERT INTO kb (id,title,text,source,version,url,license) VALUES (?,?,?,?,?,?,?)",
                    (r["id"], r["title"], r["text"], r["source"], r["version"], r["url"], r["license"]),
                )
            conn.commit()
            self.conn = conn
        except sqlite3.OperationalError:
            self.conn = None

    def search(
        self,
        query: str,
        k: int = 3,
        *,
        codes: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        if k <= 0 or not self.rows:
            return []
        terms = [t.lower() for t in _TERM.findall(query or "")]
        ordered_codes = list(
            dict.fromkeys(str(c).strip() for c in (codes or []) if str(c).strip())
        )
        code_priority: Dict[str, int] = {}
        for idx, code in enumerate(ordered_codes):
            for variant in _expand_code_aliases(code):
                code_priority.setdefault(variant, idx)
        code_set = set(code_priority)
        if not terms and not code_set:
            return []

        fts_limit = max(len(self.rows), k * 3, 10) if code_set else max(k * 3, 10)
        fts_results: List[Dict[str, Any]] = []
        if terms and self.conn is not None:
            match_expr = " OR ".join(terms)
            try:
                cur = self.conn.execute(
                    "SELECT id, bm25(kb) AS score FROM kb WHERE kb MATCH ? ORDER BY score LIMIT ?",
                    (match_expr, fts_limit),
                )
                for row_id, score in cur.fetchall():
                    base = self._by_id.get(row_id)
                    if base is not None:
                        fts_results.append(_result_payload(base, float(score)))
            except sqlite3.OperationalError:
                fts_results = []
        elif terms:
            scored = []
            term_set = set(terms)
            for r in self.rows:
                hay = f"{r['title']} {r['text']}".lower()
                hits = sum(1 for t in term_set if t in hay)
                if hits:
                    scored.append((hits, r))
            scored.sort(key=lambda item: item[0], reverse=True)
            fts_results = [_result_payload(r, float(hits)) for hits, r in scored[:fts_limit]]

        if not code_set:
            return fts_results[:k]

        fts_rank_by_id = {r["id"]: idx for idx, r in enumerate(fts_results)}
        fts_score_by_id = {r["id"]: float(r["score"]) for r in fts_results}
        candidates: List[Tuple[int, int, int, int, Dict[str, Any]]] = []
        for idx, r in enumerate(self.rows):
            rid = r["id"]
            matched_variants = set(r.get("_code_variants") or ()) & code_set
            code_hits = len(matched_variants)
            best_code_prio = min((code_priority[v] for v in matched_variants), default=999999)
            in_fts = rid in fts_rank_by_id
            if code_hits == 0 and not in_fts:
                continue
            fts_pos = fts_rank_by_id.get(rid, 999999)
            if code_hits > 0 and in_fts:
                tier, primary_rank, secondary_rank = 1, fts_pos, best_code_prio
            elif code_hits > 0:
                tier, primary_rank, secondary_rank = 2, best_code_prio, -code_hits
            else:
                tier, primary_rank, secondary_rank = 3, fts_pos, 999999
            candidates.append(
                (
                    tier,
                    primary_rank,
                    secondary_rank,
                    idx,
                    _result_payload(r, fts_score_by_id.get(rid, -float(code_hits))),
                )
            )
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [item[4] for item in candidates[:k]]


class WhoSmartHivGuidelineEnricher:
    """Matches chart concept codes and clinical query terms against coded WHO guidelines."""

    enricher_id = "who_smart_hiv_kb"
    disclosure = EnrichmentDisclosure(
        enricher_id="who_smart_hiv_kb",
        version="0.1.0",
        kind="guideline_kb",
        scope_summary="Coded atomic WHO SMART HIV & primary-care guideline recommendations.",
        limitations="Reference aid only; local national ministry of health guidelines take precedence.",
        license="CC BY-NC-SA 3.0 IGO",
    )

    def __init__(self, corpus_path: Path = DEFAULT_CORPUS_PATH) -> None:
        self._corpus_path = corpus_path
        self._lock = threading.Lock()
        self._index: Optional[_FtsCorpusIndex] = None

    def _get_index(self) -> _FtsCorpusIndex:
        with self._lock:
            stale = (
                self._index is None
                or not self._index.rows
                or (
                    self._corpus_path.is_file()
                    and os.stat(self._corpus_path).st_mtime_ns != self._index.mtime_ns
                )
            )
            if stale:
                self._index = _FtsCorpusIndex(self._corpus_path)
            return self._index

    def search(
        self,
        query: str,
        *,
        k: int = 3,
        codes: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        return self._get_index().search(query, k=k, codes=codes)

    def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
        idx = self._get_index()
        if not idx.rows:
            return None
        chart_codes, chart_terms = extract_chart_clinical_signals(inp.records)
        query_parts = [inp.question.strip()] if inp.question.strip() else []
        if chart_terms:
            query_parts.append(" ".join(chart_terms[:6]))
        hits = idx.search(" ".join(query_parts), k=3, codes=chart_codes)
        if not hits:
            return None

        selected_hits: List[Dict[str, Any]] = []
        lines: List[str] = []
        for hit in hits:
            candidate_line = f"- {hit['title']} ({hit['source']}): {hit['text']}"
            candidate_block = "\n".join([*lines, candidate_line])
            if inp.token_counter(candidate_block) > inp.max_tokens:
                if lines:
                    break
                # First hit alone exceeds max_tokens: try word-trimmed snippet before skipping
                words = hit["text"].split()
                fitted_line = ""
                for keep in range(len(words) - 1, 3, -4):
                    snippet = " ".join(words[:keep]) + "..."
                    try_line = f"- {hit['title']} ({hit['source']}): {snippet}"
                    if inp.token_counter(try_line) <= inp.max_tokens:
                        fitted_line = try_line
                        hit = {**hit, "text": snippet}
                        break
                if not fitted_line:
                    continue
                candidate_line = fitted_line
            selected_hits.append(hit)
            lines.append(candidate_line)

        if not selected_hits:
            return None

        block = "\n".join(lines)
        refs = tuple(
            {
                "sourceId": f"who-kb:{h['id']}",
                "source": h["source"],
                "resourceType": "KnowledgeReference",
                "resourceUuid": f"who-kb-{h['id']}",
                "title": h["title"],
                "text": h["text"],
                "url": h["url"],
                "provenance": {
                    "source": h["source"],
                    "version": h["version"],
                    "section": h.get("section", ""),
                    "url": h["url"],
                    "license": h["license"],
                },
            }
            for h in selected_hits
        )
        return EnrichmentOutput(
            enricher_id=self.enricher_id,
            heading="WHO Clinical Guideline Context",
            prompt_block=block,
            token_count=inp.token_counter(block),
            disclosure=self.disclosure,
            new_references=refs,
            metadata={"matched_ids": [h["id"] for h in selected_hits]},
        )

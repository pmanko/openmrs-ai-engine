"""Lazy WHO SMART HIV & primary-care clinical guideline enricher."""

from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, List, Mapping

from openmrs_ai_core.ports import EnrichmentDisclosure, EnrichmentInput, EnrichmentOutput

DEFAULT_CORPUS_PATH = Path(__file__).resolve().parent / "assets" / "corpus.jsonl"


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
        self._entries: List[Dict[str, object]] | None = None

    def _ensure_loaded(self) -> List[Dict[str, object]]:
        if self._entries is None:
            entries: List[Dict[str, object]] = []
            if self._corpus_path.is_file():
                for line in self._corpus_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        entries.append(json.loads(line))
            self._entries = entries
        return self._entries

    def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
        entries = self._ensure_loaded()
        if not entries:
            return None
        q_lower = inp.question.lower()
        matched: List[Mapping[str, object]] = [
            e for e in entries if str(e.get("title") or "").lower() in q_lower
        ]
        if not matched:
            return None
        lines = [f"- {m.get('title')}: {m.get('text')}" for m in matched[:3]]
        block = "\n".join(lines)
        return EnrichmentOutput(
            enricher_id=self.enricher_id,
            heading="WHO Clinical Guideline Context",
            prompt_block=block,
            token_count=inp.token_counter(block),
            disclosure=self.disclosure,
        )

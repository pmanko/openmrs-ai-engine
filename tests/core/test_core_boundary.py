"""Verify hexagonal pure-stdlib boundary (`python -S`) and OpenMRS repository hygiene."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from openmrs_ai_core import (
    ContextEnricher,
    EnrichmentDisclosure,
    EnrichmentInput,
    EnrichmentOutput,
    MedicationSafetyChecker,
    SafetyCheckOutcome,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_python_dash_s_core_import_has_zero_site_or_extension_deps() -> None:
    spec = importlib.util.find_spec("med_agent_core")
    assert spec is not None and spec.origin is not None
    med_core_dir = Path(spec.origin).resolve().parent

    with tempfile.TemporaryDirectory() as tmpdir:
        staged_link = Path(tmpdir) / "med_agent_core"
        staged_link.symlink_to(med_core_dir, target_is_directory=True)
        cmd = [
            sys.executable,
            "-S",
            "-c",
            (
                f"import sys; sys.path.insert(0, 'src'); sys.path.insert(1, {tmpdir!r}); "
                "import openmrs_ai_core; "
                "assert 'site' not in sys.modules; "
                "assert 'med_agent_runtime' not in sys.modules; "
                "assert 'openmrs_ai_engine' not in sys.modules; "
                "assert 'openmrs_ai_extensions' not in sys.modules; "
                "print(openmrs_ai_core.__version__)"
            ),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "0.1.0"


def test_ports_protocols_are_runtime_checkable() -> None:
    class SampleEnricher:
        enricher_id = "sample"
        disclosure = EnrichmentDisclosure(
            enricher_id="sample",
            version="0.1.0",
            kind="guideline_kb",
            scope_summary="test",
            limitations="test",
        )

        def enrich(self, inp: EnrichmentInput) -> EnrichmentOutput | None:
            return None

    class SampleSafety:
        checker_id = "sample_safety"
        disclosure = SampleEnricher.disclosure

        def evaluate(self, *, patient_uuid: str, question: str, records):
            return SafetyCheckOutcome(
                status="checked", package_id="sample", package_version="0.1.0"
            )

    assert isinstance(SampleEnricher(), ContextEnricher)
    assert isinstance(SampleSafety(), MedicationSafetyChecker)


def test_repository_contains_zero_external_research_umbrella_tokens() -> None:
    # Hex-encoded non-OpenMRS identifiers so this file itself carries zero literal matches.
    forbidden_hex = (
        "6f70656e636c696e6169",
        "77616873",
        "636174616c797374",
        "6c617961",
        "646973736572746174696f6e",
        "706864",
    )
    words = [bytes.fromhex(h).decode("ascii") for h in forbidden_hex]
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)

    hits: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel.startswith((".git/", ".venv/", ".pytest_cache/", "src/openmrs_ai_engine.egg-info/")):
            continue
        if "__pycache__" in rel or rel.endswith(".gz"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in pat.finditer(text):
            hits.append(f"{rel}: {match.group(0)}")
    assert not hits, "Found non-OpenMRS identifiers:\n" + "\n".join(hits)

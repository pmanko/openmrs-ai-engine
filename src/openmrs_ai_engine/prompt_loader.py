"""File-backed clinical system prompts for ``openmrs-ai-engine``."""

from __future__ import annotations

from pathlib import Path

_DIR = Path(__file__).resolve().parent / "prompts"


def prompt_names() -> list[str]:
    """Return available prompt stems under ``openmrs_ai_engine/prompts``."""
    try:
        return sorted(p.stem for p in _DIR.glob("*.txt") if p.is_file())
    except FileNotFoundError:
        return []


def load_prompt(name: str) -> str:
    """Return the text of prompt ``name`` from ``prompts/<name>.txt`` with trailing newline stripped."""
    path = _DIR / f"{name}.txt"
    try:
        return path.read_text(encoding="utf-8").rstrip("\n")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"prompt {name!r} not found at {path} — every configured execution mode "
            f"must reference an existing file under {_DIR}"
        ) from exc

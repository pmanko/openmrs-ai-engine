"""File-backed clinical system prompts for ``openmrs-ai-engine``."""

from __future__ import annotations

from pathlib import Path

from med_agent_runtime.prompt_loader import (
    load_prompt as _load_prompt,
    prompt_names as _prompt_names,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


def prompt_names() -> list[str]:
    """Return available prompt stems under ``openmrs_ai_engine/prompts``."""
    return _prompt_names(prompts_dir=PROMPTS_DIR)


def load_prompt(name: str) -> str:
    """Return the text of prompt ``name`` from ``prompts/<name>.txt`` with trailing newline stripped."""
    return _load_prompt(name, prompts_dir=PROMPTS_DIR)

"""Declarative execution-mode and model-alias registry delegating to ``med_agent_runtime.profiles``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping

from med_agent_runtime.profiles import (
    CompiledExecutionPlan,
    compile_execution_plan as _compile_execution_plan,
    load_catalog as _load_catalog,
    parse_model_map,
    resolve_backend_model as _resolve_backend_model,
)

PROFILES_PATH = Path(__file__).resolve().parent / "profiles.yaml"


def load_catalog(path: Path = PROFILES_PATH) -> Dict[str, Any]:
    """Load the OpenMRS execution-mode and model-alias catalog."""
    return _load_catalog(path)


def resolve_backend_model(
    model_alias: str,
    *,
    provider: str,
    model_map_raw: str = "",
    catalog: Mapping[str, Any] | None = None,
) -> str:
    """Resolve a public model alias into a provider-specific backend model ID."""
    return _resolve_backend_model(
        model_alias,
        provider=provider,
        model_map_raw=model_map_raw,
        catalog=catalog,
        catalog_path=PROFILES_PATH,
    )


def compile_execution_plan(
    model_alias: str,
    execution: Mapping[str, Any] | None = None,
    *,
    provider: str,
    model_map_raw: str = "",
    catalog: Mapping[str, Any] | None = None,
) -> CompiledExecutionPlan:
    """Compile a request model + execution block into a ``CompiledExecutionPlan``."""
    return _compile_execution_plan(
        model_alias,
        execution,
        provider=provider,
        model_map_raw=model_map_raw,
        catalog=catalog,
        catalog_path=PROFILES_PATH,
    )


__all__ = [
    "CompiledExecutionPlan",
    "PROFILES_PATH",
    "compile_execution_plan",
    "load_catalog",
    "parse_model_map",
    "resolve_backend_model",
]

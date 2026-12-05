"""Declarative execution-mode and model-alias registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

PROFILES_PATH = Path(__file__).resolve().parent / "profiles.yaml"


@dataclass(frozen=True)
class CompiledExecutionPlan:
    model_alias: str
    resolved_backend_model: str
    mode: str
    staged: bool
    indepth: bool
    review_pass: bool
    temporal_check: str


def load_catalog(path: Path = PROFILES_PATH) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(data or {})


def parse_model_map(raw: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pair in (raw or "").split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        if k.strip() and v.strip():
            out[k.strip()] = v.strip()
    return out


def resolve_backend_model(
    model_alias: str,
    *,
    provider: str,
    model_map_raw: str = "",
    catalog: Mapping[str, Any] | None = None,
) -> str:
    overrides = parse_model_map(model_map_raw)
    if model_alias in overrides:
        return overrides[model_alias]
    cat = catalog or load_catalog()
    entry = (cat.get("models") or {}).get(model_alias) or {}
    key = "grata" if provider == "openai-compatible" else provider
    return str(entry.get(key) or entry.get("llamacpp") or model_alias)


def compile_execution_plan(
    model_alias: str,
    execution: Mapping[str, Any] | None,
    *,
    provider: str,
    model_map_raw: str = "",
    catalog: Mapping[str, Any] | None = None,
) -> CompiledExecutionPlan:
    cat = catalog or load_catalog()
    modes = cat.get("execution_modes") or {}
    default_mode = str(cat.get("default_mode") or "quick")
    exec_obj = dict(execution or {})
    mode = str(exec_obj.get("mode") or default_mode).strip()
    if mode not in modes:
        raise ValueError(f"Unsupported execution mode '{mode}'. Supported: {sorted(modes)}")
    spec = modes[mode]
    indepth = (
        bool(exec_obj["indepth"])
        if "indepth" in exec_obj and exec_obj["indepth"] is not None
        else bool(spec.get("indepth_default", False))
    )
    resolved = resolve_backend_model(
        model_alias, provider=provider, model_map_raw=model_map_raw, catalog=cat
    )
    return CompiledExecutionPlan(
        model_alias=model_alias,
        resolved_backend_model=resolved,
        mode=mode,
        staged=bool(spec.get("staged", True)),
        indepth=indepth,
        review_pass=bool(spec.get("review_pass", False)),
        temporal_check=str(spec.get("temporal_check", "deterministic")),
    )

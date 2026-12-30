"""Configuration loading and path resolution utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Resolve ml/ directory as project root
ML_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIGS_DIR: Path = ML_ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    p = Path(path)
    if not p.is_absolute():
        p = ML_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in YAML config: {p}")  # noqa: TRY004  # YAML config schema contract raises ValueError
    return data


def load_all_configs() -> dict[str, dict[str, Any]]:
    """Load data, features, training, and optimization configs."""
    return {
        "data": load_yaml(CONFIGS_DIR / "data.yaml"),
        "features": load_yaml(CONFIGS_DIR / "features.yaml"),
        "training": load_yaml(CONFIGS_DIR / "training.yaml"),
        "optimization": load_yaml(CONFIGS_DIR / "optimization.yaml"),
    }


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to ML_ROOT."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ML_ROOT / p)

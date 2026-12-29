"""Shared CLI, config, checksum, and hardware helpers for HUMAN.EXE training entry points.

Zero model training, zero estimator fitting, zero optimizer calls, zero GPU benchmarking.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Any

import yaml

ML_ROOT = Path(__file__).resolve().parent.parent


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = ML_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config mapping in {path}")
    return data


def resolve_ml_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (ML_ROOT / p)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_checksum(path: Path, expected_sha256: str | None) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "checksum_ok": False, "actual_sha256": None}
    actual = compute_sha256(path)
    ok = (expected_sha256 is None) or (actual == expected_sha256)
    return {"exists": True, "path": str(path), "checksum_ok": ok, "actual_sha256": actual, "expected_sha256": expected_sha256}


def resolve_hardware_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic CPU/GPU plan without executing any GPU training benchmarks."""
    hw = cfg.get("hardware", {})
    reserve = int(hw.get("reserve_cpu_threads", 2))
    total_threads = os.cpu_count() or 4
    usable_threads = max(1, total_threads - reserve)
    return {
        "requested_device": str(hw.get("device", "auto")),
        "gpu_fallback": str(hw.get("gpu_fallback", "cpu")),
        "total_cpu_threads": total_threads,
        "reserved_cpu_threads": reserve,
        "usable_cpu_threads": usable_threads,
        "dtype": str(hw.get("dtype", "float32")),
    }


def build_base_parser(description: str, default_config: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=default_config, help="Path to YAML training configuration")
    parser.add_argument("--check-readiness", action="store_true", help="Validate dataset, schema, checksums, and config (no training)")
    parser.add_argument("--dry-run", action="store_true", help="Print full execution plan without fitting/optimizing")
    parser.add_argument("--train", action="store_true", help="Explicitly request training (requires separate authorization)")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate existing saved candidate artifact without retraining")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint metadata when authorized")
    return parser

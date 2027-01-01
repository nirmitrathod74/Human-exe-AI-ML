"""Shared CLI, config, checksum, hardware, and training-authorization helpers for HUMAN.EXE.

Zero model training, zero estimator fitting, zero optimizer calls, zero GPU benchmarking.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ML_ROOT = Path(__file__).resolve().parent.parent

# Process-scoped unforgeable secret token ensuring authorization objects are minted
# exclusively via `authorize_training(..., confirm=True, source=...)`.
_AUTH_PROCESS_SECRET = secrets.token_bytes(32)


class TrainingAuthorizationError(RuntimeError):
    """Raised when training or pipeline execution is attempted without explicit authorization."""


@dataclass(frozen=True)
class TrainingAuthorization:
    """Explicit, task-scoped authorization token required before any training/cache write."""

    task_name: str
    explicit_opt_in: bool
    source: str
    _signature: str


def _sign_authorization(task_name: str, source: str) -> str:
    msg = f"human_exe_train_auth|{task_name}|{source}".encode()
    return hmac.new(_AUTH_PROCESS_SECRET, msg, hashlib.sha256).hexdigest()


def authorize_training(
    task_name: str,
    *,
    confirm: bool = False,
    source: str = "",
) -> TrainingAuthorization:
    """Mint an explicit task-scoped training authorization token."""
    if confirm is not True:
        raise TrainingAuthorizationError(
            f"Training for '{task_name}' is blocked: explicit confirm=True is required."
        )
    clean_task = task_name.strip() if isinstance(task_name, str) else ""
    clean_src = source.strip() if isinstance(source, str) else ""
    if not clean_task or not clean_src:
        raise TrainingAuthorizationError(
            "Training authorization requires non-empty task_name and source."
        )
    return TrainingAuthorization(
        task_name=clean_task,
        explicit_opt_in=True,
        source=clean_src,
        _signature=_sign_authorization(clean_task, clean_src),
    )


def require_training_authorization(
    expected_task_name: str,
    authorization: TrainingAuthorization | None,
) -> TrainingAuthorization:
    """Fail-closed check executed BEFORE any write, cache rebuild, or model fitting."""
    if not isinstance(authorization, TrainingAuthorization):
        raise TrainingAuthorizationError(
            f"Training for '{expected_task_name}' is blocked: missing explicit TrainingAuthorization."
        )
    if authorization.explicit_opt_in is not True:
        raise TrainingAuthorizationError(
            f"Training for '{expected_task_name}' is blocked: explicit_opt_in must be True."
        )
    if authorization.task_name != expected_task_name:
        raise TrainingAuthorizationError(
            f"Training for '{expected_task_name}' is blocked: authorization task mismatch ({authorization.task_name!r})."
        )
    if not authorization.source.strip():
        raise TrainingAuthorizationError(
            f"Training for '{expected_task_name}' is blocked: authorization source is empty."
        )
    expected_sig = _sign_authorization(authorization.task_name, authorization.source)
    if not hmac.compare_digest(authorization._signature, expected_sig):
        raise TrainingAuthorizationError(
            f"Training for '{expected_task_name}' is blocked: invalid authorization signature."
        )
    return authorization


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = ML_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config mapping in {path}")  # noqa: TRY004  # YAML config schema contract raises ValueError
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
        return {
            "exists": False,
            "path": str(path),
            "checksum_ok": False,
            "actual_sha256": None,
        }
    actual = compute_sha256(path)
    ok = (expected_sha256 is None) or (actual == expected_sha256)
    return {
        "exists": True,
        "path": str(path),
        "checksum_ok": ok,
        "actual_sha256": actual,
        "expected_sha256": expected_sha256,
    }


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
    parser.add_argument(
        "--config",
        type=str,
        default=default_config,
        help="Path to YAML training configuration",
    )
    parser.add_argument(
        "--check-readiness",
        action="store_true",
        help="Validate dataset, schema, checksums, and config (no training)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print full execution plan without fitting/optimizing",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Explicitly request training (requires --confirm-training)",
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Confirm authorization to execute real training and write artifacts",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate existing saved candidate artifact without retraining",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint metadata (requires --train --confirm-training)",
    )
    parser.add_argument(
        "--smoke-train",
        action="store_true",
        help="Explicitly request isolated controlled smoke training (requires --confirm-smoke-training)",
    )
    parser.add_argument(
        "--confirm-smoke-training",
        action="store_true",
        help="Confirm authorization to execute isolated smoke training (never registers production models)",
    )
    return parser


def validate_cli_flags(args: argparse.Namespace) -> None:
    """Fail closed on unsafe or contradictory training CLI flag combinations."""
    smoke_train = bool(getattr(args, "smoke_train", False))
    confirm_smoke = bool(getattr(args, "confirm_smoke_training", False))
    modes = sum(
        bool(x)
        for x in (
            args.train,
            smoke_train,
            args.evaluate,
            args.dry_run,
            args.check_readiness,
        )
    )
    if modes > 1:
        raise TrainingAuthorizationError(
            "Invalid flag combination: choose only one of --train, --smoke-train, --evaluate, --dry-run, or --check-readiness."
        )
    if args.resume and not args.train:
        raise TrainingAuthorizationError(
            "Flag --resume cannot run training on its own; requires --train --confirm-training."
        )
    if args.confirm_training and not args.train:
        raise TrainingAuthorizationError("Flag --confirm-training requires --train.")
    if args.train and not args.confirm_training:
        raise TrainingAuthorizationError(
            "Training blocked: --train requires explicit --confirm-training authorization."
        )
    if confirm_smoke and not smoke_train:
        raise TrainingAuthorizationError(
            "Flag --confirm-smoke-training requires --smoke-train."
        )
    if smoke_train and not confirm_smoke:
        raise TrainingAuthorizationError(
            "Smoke training blocked: --smoke-train requires explicit --confirm-smoke-training authorization."
        )

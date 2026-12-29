"""Versioned recovery manifest and sealed-test-evaluation receipt schemas (Issue 01).

Never stores passwords, API keys, credentials, or raw participant data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.recovery.integrity import atomic_write_json, load_json_verified

MANIFEST_SCHEMA_VERSION = "recovery_manifest_v1.0.0"

PIPELINE_STAGES: tuple[str, ...] = (
    "DATA_VALIDATION",
    "FEATURE_GENERATION",
    "CACHE_CREATION",
    "BASELINES",
    "MODEL_SCREENING",
    "FEATURE_ABLATION",
    "LIGHTGBM_TUNING",
    "XGBOOST_TUNING",
    "CATBOOST_TUNING",
    "FINAL_REFIT",
    "ENSEMBLE_SELECTION",
    "CALIBRATION",
    "FINAL_TEST",
    "ARTIFACT_EXPORT",
    "REPORT_GENERATION",
)

STAGE_STATES: tuple[str, ...] = (
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "INTERRUPTED",
    "FAILED",
    "INVALIDATED",
    "SKIPPED",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class SealedTestReceipt:
    """Prevents accidental repeated evaluation on the sealed final test partition."""

    status: str = "SEALED_NOT_EVALUATED"
    frozen_config_checksum: str | None = None
    eval_dataset_checksum: str | None = None
    evaluated_at_utc: str | None = None
    metrics_artifact_path: str | None = None
    metrics_artifact_checksum: str | None = None

    def is_finalized(self) -> bool:
        return self.status == "COMPLETED" and bool(self.metrics_artifact_checksum)


@dataclass
class RecoveryManifest:
    run_id: str
    pipeline_version: str
    dataset_checksum: str | None = None
    partition_checksum: str | None = None
    feature_schema_checksum: str | None = None
    configuration_checksum: str | None = None
    relevant_code_checksum: str | None = None
    dependency_versions: dict[str, str] = field(default_factory=dict)
    random_seed: int = 42
    model_family: str = "cpc18_individual_risky_choice"
    stage_status: dict[str, str] = field(
        default_factory=lambda: {s: "PENDING" for s in PIPELINE_STAGES}
    )
    completed_trials: dict[str, int] = field(default_factory=dict)
    failed_trials: dict[str, int] = field(default_factory=dict)
    pruned_trials: dict[str, int] = field(default_factory=dict)
    remaining_trials: dict[str, int] = field(default_factory=dict)
    best_trial: dict[str, int | None] = field(default_factory=dict)
    best_validation_metric: dict[str, float | None] = field(default_factory=dict)
    artifact_paths: dict[str, str] = field(default_factory=dict)
    artifact_checksums: dict[str, str] = field(default_factory=dict)
    sealed_test_receipt: dict[str, Any] = field(
        default_factory=lambda: asdict(SealedTestReceipt())
    )
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    last_successful_stage: str | None = None
    manifest_version: str = MANIFEST_SCHEMA_VERSION

    def set_stage(self, stage: str, state: str) -> None:
        if stage not in PIPELINE_STAGES:
            raise ValueError(f"Unknown pipeline stage: {stage!r}")
        if state not in STAGE_STATES:
            raise ValueError(f"Invalid stage state: {state!r}")
        self.stage_status[stage] = state
        self.updated_at = utc_now_iso()
        if state == "COMPLETED":
            self.last_successful_stage = stage

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_atomic(self, path: Path) -> str:
        self.updated_at = utc_now_iso()
        return atomic_write_json(path, self.to_dict(), keep_backup=True)

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None) -> "RecoveryManifest":
        data = load_json_verified(path, expected_sha256=expected_sha256)
        # Ensure all canonical stages exist even when loading older manifests
        stage_map = {s: "PENDING" for s in PIPELINE_STAGES}
        stage_map.update(data.get("stage_status", {}))
        data["stage_status"] = stage_map
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

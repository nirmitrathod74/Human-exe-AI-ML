"""Stage-level checkpoint manager with atomic writes, graceful pause, and sealed test guard."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.recovery.integrity import (
    RecoveryIntegrityError,
    atomic_save_npy,
    atomic_write_json,
    load_json_verified,
    sha256_file,
    validate_prediction_npy,
)
from src.recovery.manifest import RecoveryManifest, SealedTestReceipt, utc_now_iso


class CheckpointManager:
    """Coordinates versioned manifests, atomic predictions + sidecars, pause flags, and sealed test state."""

    def __init__(
        self, exp_dir: Path, manifest_name: str = "recovery_manifest.json"
    ) -> None:
        self.exp_dir = Path(exp_dir)
        self.ckpt_dir = self.exp_dir / "checkpoints"
        self.manifest_path = self.exp_dir / manifest_name
        self.pause_flag_path = self.exp_dir / "pause.requested"

    def load_or_create_manifest(
        self, run_id: str, pipeline_version: str = "issue08_cpc18_v1"
    ) -> RecoveryManifest:
        if self.manifest_path.exists():
            return RecoveryManifest.load(self.manifest_path)
        return RecoveryManifest(run_id=run_id, pipeline_version=pipeline_version)

    def save_manifest(self, manifest: RecoveryManifest) -> str:
        return manifest.save_atomic(self.manifest_path)

    def request_pause(self, reason: str = "user_requested") -> Path:
        atomic_write_json(
            self.pause_flag_path,
            {"requested_at_utc": utc_now_iso(), "reason": reason},
            keep_backup=False,
        )
        return self.pause_flag_path

    def is_pause_requested(self) -> bool:
        return self.pause_flag_path.exists()

    def clear_pause_request(self) -> None:
        self.pause_flag_path.unlink(missing_ok=True)

    def save_prediction_checkpoint(
        self,
        name: str,
        preds: np.ndarray,
        expected_len: int | None,
        schema_checksum: str | None = None,
        config_checksum: str | None = None,
        manifest: RecoveryManifest | None = None,
    ) -> dict[str, Any]:
        """Atomically persist prediction `.npy` AND a verified sidecar metadata JSON."""
        npy_path = self.ckpt_dir / f"val_pred_{name}.npy"
        sidecar_path = self.ckpt_dir / f"val_pred_{name}.meta.json"
        digest = atomic_save_npy(
            npy_path, preds, expected_len=expected_len, prob_bounds=(0.0, 1.0)
        )
        meta = {
            "name": name,
            "file": npy_path.name,
            "sha256": digest,
            "n_rows": len(preds),
            "dtype": str(np.asarray(preds).dtype),
            "min": float(np.min(preds)),
            "max": float(np.max(preds)),
            "schema_checksum": schema_checksum,
            "config_checksum": config_checksum,
            "saved_at_utc": utc_now_iso(),
        }
        atomic_write_json(sidecar_path, meta, keep_backup=True)
        if manifest is not None:
            manifest.artifact_paths[f"pred_{name}"] = str(npy_path)
            manifest.artifact_checksums[f"pred_{name}"] = digest
        return meta

    def load_verified_prediction(
        self,
        name: str,
        expected_len: int | None = None,
        expected_schema_checksum: str | None = None,
        expected_config_checksum: str | None = None,
    ) -> np.ndarray | None:
        """Load prediction array ONLY if `.npy` AND sidecar metadata both match strictly."""
        npy_path = self.ckpt_dir / f"val_pred_{name}.npy"
        sidecar_path = self.ckpt_dir / f"val_pred_{name}.meta.json"
        if not npy_path.exists() or not sidecar_path.exists():
            return None
        try:
            meta = load_json_verified(sidecar_path)
            if (
                expected_schema_checksum is not None
                and meta.get("schema_checksum") != expected_schema_checksum
            ):
                return None
            if (
                expected_config_checksum is not None
                and meta.get("config_checksum") != expected_config_checksum
            ):
                return None
            check = validate_prediction_npy(
                npy_path,
                expected_len=expected_len,
                prob_bounds=(0.0, 1.0),
                expected_sha256=meta.get("sha256"),
            )
            if not check["valid"]:
                return None
            return np.load(npy_path, allow_pickle=False)
        except RecoveryIntegrityError:
            return None

    def is_sealed_test_completed(
        self,
        manifest: RecoveryManifest,
        expected_config_checksum: str,
        expected_dataset_checksum: str,
    ) -> bool:
        rec = manifest.sealed_test_receipt
        if rec.get("status") != "COMPLETED":
            return False
        if rec.get("frozen_config_checksum") != expected_config_checksum:
            return False
        if rec.get("eval_dataset_checksum") != expected_dataset_checksum:
            return False
        metrics_path_str = rec.get("metrics_artifact_path")
        expected_sha = rec.get("metrics_artifact_checksum")
        if not metrics_path_str or not expected_sha:
            return False
        mpath = Path(metrics_path_str)
        return mpath.exists() and sha256_file(mpath) == expected_sha

    def record_sealed_test_completed(
        self,
        manifest: RecoveryManifest,
        frozen_config_checksum: str,
        eval_dataset_checksum: str,
        metrics_artifact_path: Path,
    ) -> None:
        if not metrics_artifact_path.exists():
            raise RecoveryIntegrityError(
                f"Metrics artifact missing: {metrics_artifact_path}"
            )
        receipt = SealedTestReceipt(
            status="COMPLETED",
            frozen_config_checksum=frozen_config_checksum,
            eval_dataset_checksum=eval_dataset_checksum,
            evaluated_at_utc=utc_now_iso(),
            metrics_artifact_path=str(metrics_artifact_path),
            metrics_artifact_checksum=sha256_file(metrics_artifact_path),
        )
        manifest.sealed_test_receipt = asdict(receipt)
        manifest.set_stage("FINAL_TEST", "COMPLETED")
        self.save_manifest(manifest)

    def reconcile_from_plan(
        self,
        plan: dict[str, Any],
        *,
        run_id: str = "cpc18_issue08_v1",
    ) -> RecoveryManifest:
        """Idempotently reconcile stage statuses & trial counts from verified read-only plan.

        Preserves existing valid `sealed_test_receipt`, `created_at`, and never fabricates
        timestamps, metrics, or checksums.
        """
        from src.recovery.process_lock import ProcessLock

        lock = ProcessLock(self.exp_dir / "manifest.lock", run_id=f"reconcile:{run_id}")
        with lock:
            mf = self.load_or_create_manifest(run_id=run_id)
            cache = plan.get("cache_validation", {})
            if cache.get("valid"):
                mf.dataset_checksum = mf.dataset_checksum or EXPECTED_RAW_SHA_IF_SET(
                    cache
                )
                mf.feature_schema_checksum = mf.feature_schema_checksum or cache.get(
                    "schema_version"
                )

            stage_map = plan.get("stage_status", {})
            for stage_name, st_val in stage_map.items():
                if (
                    stage_name == "FINAL_TEST"
                    and mf.sealed_test_receipt.get("status") == "COMPLETED"
                ):
                    # Never downgrade or alter a finalized sealed test receipt
                    mf.stage_status["FINAL_TEST"] = "COMPLETED"
                    continue
                if st_val in (
                    "COMPLETED",
                    "INTERRUPTED",
                    "PENDING",
                    "FAILED",
                    "SKIPPED",
                    "INVALIDATED",
                ):
                    mf.stage_status[stage_name] = st_val
                    if st_val == "COMPLETED":
                        mf.last_successful_stage = stage_name

            for fam_key, fp in plan.get("remaining_trials", {}).items():
                mf.completed_trials[fam_key] = int(fp.get("completed_trials", 0))
                mf.failed_trials[fam_key] = int(fp.get("failed_trials", 0))
                mf.pruned_trials[fam_key] = int(fp.get("pruned_trials", 0))
                mf.remaining_trials[fam_key] = int(
                    fp.get("remaining_successful_trials", 0)
                )
                if fp.get("best_validation_metric") is not None:
                    mf.best_validation_metric[fam_key] = fp["best_validation_metric"]

            # Keep last_successful_stage aligned to canonical stage order when complete
            from src.recovery.manifest import PIPELINE_STAGES

            done_ordered = [
                s for s in PIPELINE_STAGES if mf.stage_status.get(s) == "COMPLETED"
            ]
            if done_ordered:
                mf.last_successful_stage = done_ordered[-1]

            self.save_manifest(mf)
            return mf


def EXPECTED_RAW_SHA_IF_SET(cache: dict[str, Any]) -> str | None:
    if cache.get("raw_sha256_match"):
        from src.recovery.resume_planner import EXPECTED_RAW_SHA256

        return EXPECTED_RAW_SHA256
    return None

"""Failure-injection & recovery reliability test suite (Production Issue 01).

Uses isolated `tmp_path` directories and mocks ONLY.
Hard-blocks `scipy.optimize.minimize` and `optuna.Study.optimize`.
Never modifies existing Optuna studies, checkpoints, or sealed test labels.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
from pathlib import Path

import numpy as np
import optuna
import pytest
import scipy.optimize

from src.recovery.checkpoint_manager import CheckpointManager
from src.recovery.integrity import (
    RecoveryIntegrityError,
    atomic_save_npy,
    atomic_write_json,
    inspect_optuna_sqlite_readonly,
    load_json_verified,
    sha256_file,
    validate_prediction_npy,
)
from src.recovery.manifest import RecoveryManifest
from src.recovery.process_lock import ProcessLock, ProcessLockError
from src.recovery.resource_monitor import check_disk_space
from src.recovery.resume_planner import EXPECTED_TRIAL_TARGETS, build_resume_plan

ML_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def forbid_training_and_optimization(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked_opt(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("scipy.optimize.minimize is strictly forbidden in Issue 01 tests")

    def _blocked_study_opt(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("optuna.Study.optimize is strictly forbidden in Issue 01 tests")

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked_opt)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked_study_opt)


def test_1_to_6_atomic_writes_corruption_truncation_and_backup(tmp_path: Path) -> None:
    # 1. Valid checkpoint save & load
    cm = CheckpointManager(tmp_path)
    mf = cm.load_or_create_manifest("run_test_1")
    arr = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    meta = cm.save_prediction_checkpoint("m1", arr, expected_len=3, schema_checksum="s1", config_checksum="c1", manifest=mf)
    mf.set_stage("BASELINES", "COMPLETED")
    cm.save_manifest(mf)

    reloaded_mf = RecoveryManifest.load(cm.manifest_path)
    assert reloaded_mf.last_successful_stage == "BASELINES"
    loaded = cm.load_verified_prediction("m1", expected_len=3, expected_schema_checksum="s1", expected_config_checksum="c1")
    assert loaded is not None and np.allclose(loaded, arr)

    # 2. Missing checkpoint
    assert cm.load_verified_prediction("does_not_exist") is None

    # 3. Corrupted checksum
    npy_path = cm.ckpt_dir / "val_pred_m1.npy"
    chk_bad = validate_prediction_npy(npy_path, expected_len=3, expected_sha256="0" * 64)
    assert chk_bad["valid"] is False and "checksum_mismatch" in chk_bad["errors"]

    # 4. Truncated / invalid JSON
    bad_json = tmp_path / "trunc.json"
    bad_json.write_text('{"run_id": "abc", "stage_st', encoding="utf-8")
    with pytest.raises(RecoveryIntegrityError, match="Corrupted or truncated JSON"):
        load_json_verified(bad_json)

    # 5 & 6. Interrupted write preserves last known-good destination & backup
    dest = tmp_path / "config.json"
    atomic_write_json(dest, {"v": 1})
    with pytest.raises(RecoveryIntegrityError):
        # NaN array fails validation before os.replace, leaving valid file untouched!
        atomic_save_npy(npy_path, np.array([0.1, np.nan, 0.9], dtype=np.float32), expected_len=3)
    assert validate_prediction_npy(npy_path, expected_len=3, expected_sha256=meta["sha256"])["valid"] is True

    # Overwrite keeps `.bak` of last known-good version
    atomic_write_json(dest, {"v": 2})
    bak = tmp_path / "config.json.bak"
    assert bak.exists() and json.loads(bak.read_text(encoding="utf-8"))["v"] == 1
    assert json.loads(dest.read_text(encoding="utf-8"))["v"] == 2


def test_7_to_10_compatibility_and_completed_stage_skipping(tmp_path: Path) -> None:
    cm = CheckpointManager(tmp_path)
    arr = np.array([0.2, 0.8], dtype=np.float32)
    cm.save_prediction_checkpoint("base", arr, expected_len=2, schema_checksum="schema_v1", config_checksum="cfg_v1")

    # Changed schema or config rejects stale checkpoint reuse
    assert cm.load_verified_prediction("base", expected_len=2, expected_schema_checksum="schema_v2") is None
    assert cm.load_verified_prediction("base", expected_len=2, expected_config_checksum="cfg_v2") is None
    # Matching schema & config allows skipping recomputation
    assert cm.load_verified_prediction("base", expected_len=2, expected_schema_checksum="schema_v1", expected_config_checksum="cfg_v1") is not None


def test_11_to_13_optuna_trial_counting_failed_and_pruned(tmp_path: Path) -> None:
    # Create isolated temp SQLite study with COMPLETE, FAIL, and PRUNED trials
    db_file = tmp_path / "temp_optuna.db"
    storage = f"sqlite:///{db_file.as_posix()}"
    st = optuna.create_study(study_name="test_xgb", storage=storage, direction="minimize")
    for val in (0.40, 0.35, 0.38):
        t = st.ask()
        st.tell(t, val)
    t_fail = st.ask()
    st.tell(t_fail, state=optuna.trial.TrialState.FAIL)
    t_prune = st.ask()
    st.tell(t_prune, state=optuna.trial.TrialState.PRUNED)

    report = inspect_optuna_sqlite_readonly(db_file, target_completed={"xgb": 10})
    assert report["integrity_ok"] is True
    sd = report["studies"]["test_xgb"]
    assert sd["completed_trials"] == 3
    assert sd["failed_trials"] == 1
    assert sd["pruned_trials"] == 1
    # Failed & pruned MUST NOT reduce remaining successful trials!
    assert sd["remaining_successful_trials"] == 7
    assert abs(sd["best_validation_metric"] - 0.35) < 1e-6


def test_14_to_16_process_lock_duplicate_stale_and_pid_reuse(tmp_path: Path) -> None:
    lock_path = tmp_path / "run.lock"

    # 14. Active lock blocks duplicate acquisition
    with ProcessLock(lock_path, "run_A"):
        with pytest.raises(ProcessLockError, match="already locked"):
            ProcessLock(lock_path, "run_A").acquire()
    assert not lock_path.exists()

    # 15. Stale dead-PID lock is safely reclaimed
    stale_payload = {
        "run_id": "run_old",
        "pid": 999999,
        "pid_create_time": 1234.0,
        "hostname": socket.gethostname(),
        "acquired_at_utc": "2020-01-01T00:00:00+00:00",
    }
    lock_path.write_text(json.dumps(stale_payload), encoding="utf-8")
    with ProcessLock(lock_path, "run_B") as rec:
        assert rec.pid == os.getpid()

    # 16. PID reuse detected via mismatched create_time (same current PID, wrong birth timestamp!)
    reused_payload = {
        "run_id": "run_reused",
        "pid": os.getpid(),
        "pid_create_time": 1000.0,  # Guaranteed different from current process create_time
        "hostname": socket.gethostname(),
        "acquired_at_utc": "2020-01-01T00:00:00+00:00",
    }
    lock_path.write_text(json.dumps(reused_payload), encoding="utf-8")
    with ProcessLock(lock_path, "run_C") as rec:
        assert rec.run_id == "run_C"


def test_17_insufficient_disk_space_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_usage = shutil._ntuple_diskusage(total=100 * 1024**3, used=99.5 * 1024**3, free=int(0.5 * 1024**3))
    monkeypatch.setattr(shutil, "disk_usage", lambda p: fake_usage)
    chk = check_disk_space(tmp_path, min_free_gb=2.0)
    assert chk["ok"] is False
    assert chk["remediation"] is not None


def test_18_to_20_graceful_pause_interrupted_recovery_and_sealed_test(tmp_path: Path) -> None:
    cm = CheckpointManager(tmp_path)
    assert cm.is_pause_requested() is False
    cm.request_pause("unit_test")
    assert cm.is_pause_requested() is True
    cm.clear_pause_request()
    assert cm.is_pause_requested() is False

    # Interrupted recovery state preserved
    mf = cm.load_or_create_manifest("run_rec")
    mf.set_stage("XGBOOST_TUNING", "INTERRUPTED")
    cm.save_manifest(mf)
    assert RecoveryManifest.load(cm.manifest_path).stage_status["XGBOOST_TUNING"] == "INTERRUPTED"

    # Sealed test protection blocks re-eval once completed & checksum matches
    metrics_file = tmp_path / "TEST_METRICS.json"
    atomic_write_json(metrics_file, {"macro_user_log_loss": 0.34})
    assert cm.is_sealed_test_completed(mf, "cfg_sha", "data_sha") is False
    cm.record_sealed_test_completed(mf, "cfg_sha", "data_sha", metrics_file)
    assert cm.is_sealed_test_completed(mf, "cfg_sha", "data_sha") is True
    assert cm.is_sealed_test_completed(mf, "different_cfg", "data_sha") is False


def test_21_and_22_real_issue08_state_readonly_and_unmodified() -> None:
    db_path = ML_ROOT / "experiments" / "issue08" / "optuna_cpc18.db"
    before_sha = sha256_file(db_path)

    plan = build_resume_plan(ML_ROOT)
    assert plan["read_only"] is True
    assert plan["sealed_test_labels_accessed"] is False
    assert plan["optuna_db_integrity_ok"] is True
    assert plan["cache_validation"]["valid"] is True
    assert plan["remaining_trials"]["lgb"]["completed_trials"] == 20
    assert plan["remaining_trials"]["lgb"]["remaining_successful_trials"] == 0
    assert plan["remaining_trials"]["xgb"]["completed_trials"] == 8
    assert plan["remaining_trials"]["xgb"]["failed_trials"] == 1
    assert plan["remaining_trials"]["xgb"]["remaining_successful_trials"] == 7
    assert plan["remaining_trials"]["cb"]["completed_trials"] == 0
    assert plan["remaining_trials"]["cb"]["remaining_successful_trials"] == 10
    assert len(plan["invalid_checkpoints"]) == 0
    assert len(plan["legacy_valid_arrays_without_sidecar"]) == 21

    # Existing Optuna SQLite DB MUST remain byte-for-byte identical
    assert sha256_file(db_path) == before_sha

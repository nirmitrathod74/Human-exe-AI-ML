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
from src.recovery.resume_planner import (
    EXPECTED_ABLATION_PREDS,
    EXPECTED_BASELINE_PREDS,
    EXPECTED_SCREEN_PREDS,
    build_resume_plan,
)

ML_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def forbid_training_and_optimization(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked_opt(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 01 tests"
        )

    def _blocked_study_opt(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "optuna.Study.optimize is strictly forbidden in Issue 01 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked_opt)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked_study_opt)


def test_1_to_6_atomic_writes_corruption_truncation_and_backup(tmp_path: Path) -> None:
    # 1. Valid checkpoint save & load
    cm = CheckpointManager(tmp_path)
    mf = cm.load_or_create_manifest("run_test_1")
    arr = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    meta = cm.save_prediction_checkpoint(
        "m1",
        arr,
        expected_len=3,
        schema_checksum="s1",
        config_checksum="c1",
        manifest=mf,
    )
    mf.set_stage("BASELINES", "COMPLETED")
    cm.save_manifest(mf)

    reloaded_mf = RecoveryManifest.load(cm.manifest_path)
    assert reloaded_mf.last_successful_stage == "BASELINES"
    loaded = cm.load_verified_prediction(
        "m1",
        expected_len=3,
        expected_schema_checksum="s1",
        expected_config_checksum="c1",
    )
    assert loaded is not None and np.allclose(loaded, arr)

    # 2. Missing checkpoint
    assert cm.load_verified_prediction("does_not_exist") is None

    # 3. Corrupted checksum
    npy_path = cm.ckpt_dir / "val_pred_m1.npy"
    chk_bad = validate_prediction_npy(
        npy_path, expected_len=3, expected_sha256="0" * 64
    )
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
        atomic_save_npy(
            npy_path, np.array([0.1, np.nan, 0.9], dtype=np.float32), expected_len=3
        )
    assert (
        validate_prediction_npy(
            npy_path, expected_len=3, expected_sha256=meta["sha256"]
        )["valid"]
        is True
    )

    # Overwrite keeps `.bak` of last known-good version
    atomic_write_json(dest, {"v": 2})
    bak = tmp_path / "config.json.bak"
    assert bak.exists() and json.loads(bak.read_text(encoding="utf-8"))["v"] == 1
    assert json.loads(dest.read_text(encoding="utf-8"))["v"] == 2


def test_7_to_10_compatibility_and_completed_stage_skipping(tmp_path: Path) -> None:
    cm = CheckpointManager(tmp_path)
    arr = np.array([0.2, 0.8], dtype=np.float32)
    cm.save_prediction_checkpoint(
        "base",
        arr,
        expected_len=2,
        schema_checksum="schema_v1",
        config_checksum="cfg_v1",
    )

    # Changed schema or config rejects stale checkpoint reuse
    assert (
        cm.load_verified_prediction(
            "base", expected_len=2, expected_schema_checksum="schema_v2"
        )
        is None
    )
    assert (
        cm.load_verified_prediction(
            "base", expected_len=2, expected_config_checksum="cfg_v2"
        )
        is None
    )
    # Matching schema & config allows skipping recomputation
    assert (
        cm.load_verified_prediction(
            "base",
            expected_len=2,
            expected_schema_checksum="schema_v1",
            expected_config_checksum="cfg_v1",
        )
        is not None
    )


def test_11_to_13_optuna_trial_counting_failed_and_pruned(tmp_path: Path) -> None:
    # Create isolated temp SQLite study with COMPLETE, FAIL, and PRUNED trials
    db_file = tmp_path / "temp_optuna.db"
    storage = f"sqlite:///{db_file.as_posix()}"
    st = optuna.create_study(
        study_name="test_xgb", storage=storage, direction="minimize"
    )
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
    with (
        ProcessLock(lock_path, "run_A"),
        pytest.raises(ProcessLockError, match="already locked"),
    ):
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


def test_17_insufficient_disk_space_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_usage = shutil._ntuple_diskusage(
        total=100 * 1024**3, used=99.5 * 1024**3, free=int(0.5 * 1024**3)
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda p: fake_usage)
    chk = check_disk_space(tmp_path, min_free_gb=2.0)
    assert chk["ok"] is False
    assert chk["remediation"] is not None


def test_18_to_20_graceful_pause_interrupted_recovery_and_sealed_test(
    tmp_path: Path,
) -> None:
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
    assert (
        RecoveryManifest.load(cm.manifest_path).stage_status["XGBOOST_TUNING"]
        == "INTERRUPTED"
    )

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
    assert plan["unexpected_studies"] == []

    # Exact verified post-completion CPU + GPU trial breakdown
    lgb = plan["remaining_trials"]["lgb"]
    xgb = plan["remaining_trials"]["xgb"]
    cb = plan["remaining_trials"]["cb"]
    assert lgb["completed_trials"] == 20 and lgb["remaining_successful_trials"] == 0
    assert (
        lgb["unique_completed_trials"] == 20 and lgb["duplicate_completed_trials"] == 0
    )

    assert xgb["completed_trials"] == 15
    assert xgb["cpu_completed_trials"] == 12
    assert xgb["gpu_completed_trials"] == 3
    assert xgb["failed_trials"] == 1
    assert xgb["remaining_successful_trials"] == 0
    # 2 duplicate param sets in CPU study (trials 9 & 10 matched 0 & 1) -> 13 unique configs
    assert (
        xgb["unique_completed_trials"] == 13 and xgb["duplicate_completed_trials"] == 2
    )

    assert cb["completed_trials"] == 10
    assert cb["gpu_completed_trials"] == 10
    assert cb["remaining_successful_trials"] == 0
    assert cb["unique_completed_trials"] == 10 and cb["duplicate_completed_trials"] == 0

    assert len(plan["completed_stages"]) == 15
    assert len(plan["pending_downstream_stages"]) == 0
    assert len(plan["invalid_checkpoints"]) == 0

    # Invariant-based checkpoint verification (exact disjoint union, no hardcoded legacy count)
    expected_ids = (
        set(EXPECTED_BASELINE_PREDS)
        | set(EXPECTED_SCREEN_PREDS)
        | set(EXPECTED_ABLATION_PREDS)
    )
    legacy_ids = set(plan["legacy_valid_arrays_without_sidecar"])
    sidecar_ids = set(plan["reusable_checkpoints_with_sidecar"])
    assert legacy_ids.isdisjoint(sidecar_ids), (
        f"Overlap between legacy and sidecar checkpoints: {legacy_ids & sidecar_ids}"
    )
    assert (legacy_ids | sidecar_ids) == expected_ids, (
        f"Missing={expected_ids - (legacy_ids | sidecar_ids)} Extra={(legacy_ids | sidecar_ids) - expected_ids}"
    )
    assert len(expected_ids) == 21

    # Verify every sidecar's recorded SHA-256 matches its .npy file on disk
    ckpt_dir = ML_ROOT / "experiments" / "issue08" / "checkpoints"
    import json

    for cid in sorted(sidecar_ids):
        npy_path = ckpt_dir / f"val_pred_{cid}.npy"
        meta_path = ckpt_dir / f"val_pred_{cid}.meta.json"
        assert npy_path.exists() and meta_path.exists()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta.get("sha256") == sha256_file(npy_path), (
            f"Sidecar checksum mismatch for {cid}"
        )

    # Existing Optuna SQLite DB MUST remain byte-for-byte identical
    assert sha256_file(db_path) == before_sha


def _seed_optuna_study(
    db_file: Path,
    study_name: str,
    *,
    complete_vals: list[float] = (),
    dup_last: int = 0,
    failed: int = 0,
    pruned: int = 0,
    running: int = 0,
) -> None:
    storage = f"sqlite:///{db_file.as_posix()}"
    st = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
    )
    dist = {"x": optuna.distributions.FloatDistribution(0.0, 1.0)}
    for i, val in enumerate(complete_vals):
        t = optuna.trial.create_trial(
            params={"x": (i + 1) * 0.01},
            distributions=dist,
            value=val,
            state=optuna.trial.TrialState.COMPLETE,
        )
        st.add_trial(t)
    for _ in range(dup_last):
        t = optuna.trial.create_trial(
            params={"x": 0.01},
            distributions=dist,
            value=0.99,
            state=optuna.trial.TrialState.COMPLETE,
        )
        st.add_trial(t)
    for _ in range(failed):
        t = optuna.trial.create_trial(
            params={"x": 0.5}, distributions=dist, state=optuna.trial.TrialState.FAIL
        )
        st.add_trial(t)
    for _ in range(pruned):
        t = optuna.trial.create_trial(
            params={"x": 0.6}, distributions=dist, state=optuna.trial.TrialState.PRUNED
        )
        st.add_trial(t)
    if running > 0:
        conn = sqlite3.connect(str(db_file))
        sid = conn.execute(
            "SELECT study_id FROM studies WHERE study_name=?", (study_name,)
        ).fetchone()[0]
        max_num = conn.execute(
            "SELECT COALESCE(MAX(number), -1) FROM trials WHERE study_id=?", (sid,)
        ).fetchone()[0]
        for k in range(running):
            conn.execute(
                "INSERT INTO trials (number, study_id, state) VALUES (?, ?, 'RUNNING')",
                (max_num + 1 + k, sid),
            )
        conn.commit()
        conn.close()


def test_mixed_cpu_gpu_optuna_budget_and_edge_cases(tmp_path: Path) -> None:
    # Helper to build isolated exp_dir with fake cache_meta (110 features -> tag 'extended110')
    def _setup_exp(name: str) -> Path:
        ed = tmp_path / name
        (ed / "cache").mkdir(parents=True, exist_ok=True)
        (ed / "checkpoints").mkdir(parents=True, exist_ok=True)
        meta = {
            "raw_sha256": "deadbeef",
            "n_all_features": 110,
            "all_feature_cols": [f"f{i}" for i in range(110)],
        }
        (ed / "cache" / "cache_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        return ed

    # 1. No previous training (missing DB)
    ed0 = _setup_exp("none")
    p0 = build_resume_plan(ML_ROOT, exp_dir=ed0, rep_dir=ed0, art_dir=ed0)
    assert p0["remaining_trials"]["xgb"]["completed_trials"] == 0
    assert p0["remaining_trials"]["xgb"]["remaining_successful_trials"] == 15

    # 2. Exactly 8 CPU complete + 1 FAIL + 1 PRUNED + 1 stale RUNNING -> remaining == 7
    ed8 = _setup_exp("cpu8")
    _seed_optuna_study(
        ed8 / "optuna_cpc18.db",
        "cpc18_xgb_extended110",
        complete_vals=[0.4 - 0.005 * i for i in range(8)],
        failed=1,
        pruned=1,
        running=1,
    )
    p8 = build_resume_plan(ML_ROOT, exp_dir=ed8, rep_dir=ed8, art_dir=ed8)
    x8 = p8["remaining_trials"]["xgb"]
    assert (
        x8["completed_trials"] == 8
        and x8["cpu_completed_trials"] == 8
        and x8["gpu_completed_trials"] == 0
    )
    assert (
        x8["failed_trials"] == 1
        and x8["pruned_trials"] == 1
        and x8["running_trials"] == 1
    )
    assert x8["remaining_successful_trials"] == 7
    assert x8["stage_state"] == "INTERRUPTED"

    # 3. Exactly 12 CPU complete + 0 GPU -> remaining == 3
    ed12 = _setup_exp("cpu12")
    _seed_optuna_study(
        ed12 / "optuna_cpc18.db",
        "cpc18_xgb_extended110",
        complete_vals=[0.4 - 0.005 * i for i in range(12)],
    )
    p12 = build_resume_plan(ML_ROOT, exp_dir=ed12, rep_dir=ed12, art_dir=ed12)
    assert p12["remaining_trials"]["xgb"]["completed_trials"] == 12
    assert p12["remaining_trials"]["xgb"]["remaining_successful_trials"] == 3

    # 4. Mixed 12 CPU (with 1 dup) + 3 GPU (duplicate trial numbers 0..2 across studies!) -> 15 total, 0 remaining!
    ed_mix = _setup_exp("mixed")
    db_mix = ed_mix / "optuna_cpc18.db"
    _seed_optuna_study(
        db_mix,
        "cpc18_xgb_extended110",
        complete_vals=[0.35 - 0.002 * i for i in range(11)],
        dup_last=1,
        failed=1,
    )
    _seed_optuna_study(
        db_mix, "cpc18_xgb_gpu_extended110", complete_vals=[0.33, 0.32, 0.34]
    )
    _seed_optuna_study(
        db_mix,
        "cpc18_cb_gpu_extended110",
        complete_vals=[0.36 - 0.001 * i for i in range(10)],
    )
    # Unexpected incompatible feature-tag study MUST NOT be merged into extended110 budget!
    _seed_optuna_study(db_mix, "cpc18_xgb_core93", complete_vals=[0.50, 0.51])
    pm = build_resume_plan(ML_ROOT, exp_dir=ed_mix, rep_dir=ed_mix, art_dir=ed_mix)
    xm = pm["remaining_trials"]["xgb"]
    assert xm["cpu_completed_trials"] == 12 and xm["gpu_completed_trials"] == 3
    assert xm["completed_trials"] == 15 and xm["remaining_successful_trials"] == 0
    assert xm["unique_completed_trials"] == 14 and xm["duplicate_completed_trials"] == 1
    assert (
        xm["best_validation_metric"] == 0.32
        and xm["best_study_name"] == "cpc18_xgb_gpu_extended110"
    )
    assert "cpc18_xgb_core93" in pm["unexpected_studies"]
    assert pm["remaining_trials"]["cb"]["gpu_completed_trials"] == 10
    assert pm["remaining_trials"]["cb"]["remaining_successful_trials"] == 0
    assert pm["remaining_trials"]["lgb"]["study_name"] is None  # missing required study

    # 5. Completed exceeding budget -> remaining clamped at 0
    ed_over = _setup_exp("over")
    _seed_optuna_study(
        ed_over / "optuna_cpc18.db",
        "cpc18_cb_gpu_extended110",
        complete_vals=[0.35] * 12,
    )
    po = build_resume_plan(ML_ROOT, exp_dir=ed_over, rep_dir=ed_over, art_dir=ed_over)
    assert po["remaining_trials"]["cb"]["completed_trials"] == 12
    assert po["remaining_trials"]["cb"]["remaining_successful_trials"] == 0


def test_reconcile_manifest_idempotent_and_preserves_receipt_and_atomic_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cm = CheckpointManager(tmp_path)
    metrics_file = tmp_path / "TEST_METRICS.json"
    atomic_write_json(metrics_file, {"macro_user_log_loss": 0.31})
    mf = cm.load_or_create_manifest("run_rec_idem")
    cm.record_sealed_test_completed(mf, "cfg1", "ds1", metrics_file)
    orig_receipt = dict(mf.sealed_test_receipt)

    fake_plan = {
        "cache_validation": {
            "valid": True,
            "raw_sha256_match": True,
            "schema_version": "cpc18_combined_v1.0.0",
        },
        "stage_status": {s: "COMPLETED" for s in mf.stage_status},
        "remaining_trials": {
            "lgb": {
                "completed_trials": 20,
                "failed_trials": 0,
                "pruned_trials": 0,
                "remaining_successful_trials": 0,
                "best_validation_metric": 0.327,
            },
            "xgb": {
                "completed_trials": 15,
                "failed_trials": 1,
                "pruned_trials": 0,
                "remaining_successful_trials": 0,
                "best_validation_metric": 0.328,
            },
            "cb": {
                "completed_trials": 10,
                "failed_trials": 0,
                "pruned_trials": 0,
                "remaining_successful_trials": 0,
                "best_validation_metric": 0.329,
            },
        },
    }
    m1 = cm.reconcile_from_plan(fake_plan, run_id="run_rec_idem")
    m2 = cm.reconcile_from_plan(fake_plan, run_id="run_rec_idem")
    assert m1.stage_status == m2.stage_status
    assert m2.sealed_test_receipt == orig_receipt
    assert m2.last_successful_stage == "REPORT_GENERATION"

    # Simulated atomic write failure preserves existing valid manifest on disk
    before_bytes = cm.manifest_path.read_bytes()

    def _boom_replace(src, dst):  # type: ignore[no-untyped-def]
        raise OSError("Simulated write error")

    monkeypatch.setattr("os.replace", _boom_replace)
    with pytest.raises(OSError, match="Simulated write error"):
        cm.reconcile_from_plan(fake_plan, run_id="run_rec_idem")
    assert cm.manifest_path.read_bytes() == before_bytes

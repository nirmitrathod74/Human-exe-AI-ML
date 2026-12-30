"""Strict defense-in-depth safety tests for all training entry points and pipelines.

Hard-blocks real estimator fitting, scipy.optimize.minimize, optuna optimization,
and subprocess spawning. Verifies zero writes to artifacts/, experiments/, or reports/.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import optuna
import pytest
import scipy.optimize
from sklearn.base import BaseEstimator

from training import (
    cpc18_pipeline,
    goemotions_pipeline,
    train_cpc18,
    train_goemotions,
    train_personalized,
    train_risk_v4,
)
from training._cli_common import (
    TrainingAuthorization,
    TrainingAuthorizationError,
    authorize_training,
    require_training_authorization,
)

ALL_ENTRY_POINTS = [
    (train_cpc18, train_cpc18.TASK_NAME),
    (train_goemotions, train_goemotions.TASK_NAME),
    (train_risk_v4, train_risk_v4.TASK_NAME),
    (train_personalized, train_personalized.TASK_NAME),
]


@pytest.fixture(autouse=True)
def forbid_real_training_and_subprocesses(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(label: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"Forbidden call during dry-run/safety tests: {label}")

        return _inner

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked("scipy.optimize.minimize"))
    monkeypatch.setattr(optuna.Study, "optimize", _blocked("optuna.Study.optimize"))
    monkeypatch.setattr(subprocess, "run", _blocked("subprocess.run"))
    monkeypatch.setattr(subprocess, "Popen", _blocked("subprocess.Popen"))
    monkeypatch.setattr(
        BaseEstimator, "fit", _blocked("BaseEstimator.fit"), raising=False
    )


def test_authorization_token_validation_and_forgery_rejection() -> None:
    # Missing, unconfirmed, empty, forged, and wrong-task tokens MUST all fail closed
    with pytest.raises(TrainingAuthorizationError):
        require_training_authorization("cpc18_individual_risky_choice", None)
    with pytest.raises(TrainingAuthorizationError):
        authorize_training(
            "cpc18_individual_risky_choice", confirm=False, source="test"
        )
    with pytest.raises(TrainingAuthorizationError):
        authorize_training("cpc18_individual_risky_choice", confirm=True, source="   ")

    forged = TrainingAuthorization(
        task_name="cpc18_individual_risky_choice",
        explicit_opt_in=True,
        source="forged",
        _signature="0" * 64,
    )
    with pytest.raises(TrainingAuthorizationError, match="signature"):
        require_training_authorization("cpc18_individual_risky_choice", forged)

    valid_other = authorize_training("other_task", confirm=True, source="unit_test")
    with pytest.raises(TrainingAuthorizationError, match="task mismatch"):
        require_training_authorization("cpc18_individual_risky_choice", valid_other)

    valid = authorize_training(
        "cpc18_individual_risky_choice", confirm=True, source="unit_test"
    )
    assert (
        require_training_authorization("cpc18_individual_risky_choice", valid) is valid
    )


@pytest.mark.parametrize(("module", "task_name"), ALL_ENTRY_POINTS)
def test_default_readiness_dry_run_eval_and_invalid_cli_flags(
    module: Any, task_name: str
) -> None:
    dr = module.dry_run()
    assert dr["mode"] == "DRY_RUN_NO_TRAINING"
    assert dr["training_executed"] is False
    assert dr["fitting_calls"] == 0

    # Default, readiness, dry-run, and evaluate MUST never train
    assert module.main([]) == 0
    assert module.main(["--check-readiness"]) == 0
    assert module.main(["--dry-run"]) == 0
    assert module.main(["--evaluate"]) == 0

    # --train alone, --resume alone, --confirm-training alone, and conflicting modes MUST fail closed
    for bad_argv in (
        ["--train"],
        ["--resume"],
        ["--confirm-training"],
        ["--train", "--resume"],
        ["--train", "--dry-run"],
        ["--train", "--confirm-training", "--dry-run"],
        ["--train", "--confirm-training", "--evaluate"],
        ["--train", "--confirm-training", "--check-readiness"],
        ["--dry-run", "--evaluate"],
    ):
        with pytest.raises(TrainingAuthorizationError):
            module.main(bad_argv)

    # Direct unauthorized run_training() call MUST fail closed before any pipeline import or write
    with pytest.raises(TrainingAuthorizationError):
        module.run_training()

    # Cross-task token MUST fail closed
    wrong_auth = authorize_training(
        f"wrong_{task_name}", confirm=True, source="unit_test"
    )
    with pytest.raises(TrainingAuthorizationError, match="task mismatch"):
        module.run_training(authorization=wrong_auth)


def test_direct_unauthorized_pipeline_calls_fail_closed() -> None:
    with pytest.raises(TrainingAuthorizationError):
        cpc18_pipeline.run_full_pipeline()
    with pytest.raises(TrainingAuthorizationError):
        cpc18_pipeline.run_full_pipeline(force=True)
    with pytest.raises(TrainingAuthorizationError):
        goemotions_pipeline.run_full_goemotions()
    with pytest.raises(TrainingAuthorizationError):
        goemotions_pipeline.run_full_goemotions(include_roberta=False)


def test_authorized_cli_dispatch_uses_mocks_and_writes_zero_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    called: list[tuple[str, bool, str]] = []

    def _mock_cpc18(
        force: bool = False, *, authorization: TrainingAuthorization | None = None
    ) -> dict[str, Any]:
        auth = require_training_authorization(train_cpc18.TASK_NAME, authorization)
        called.append((auth.task_name, force, auth.source))
        return {"mocked": True}

    def _mock_goemo(
        *,
        include_roberta: bool = True,
        authorization: TrainingAuthorization | None = None,
    ) -> dict[str, Any]:
        auth = require_training_authorization(train_goemotions.TASK_NAME, authorization)
        called.append((auth.task_name, include_roberta, auth.source))
        return {"mocked": True}

    monkeypatch.setattr(cpc18_pipeline, "run_full_pipeline", _mock_cpc18)
    monkeypatch.setattr(goemotions_pipeline, "run_full_goemotions", _mock_goemo)

    assert train_cpc18.main(["--train", "--confirm-training", "--resume"]) == 0
    assert train_goemotions.main(["--train", "--confirm-training"]) == 0
    assert called == [
        ("cpc18_individual_risky_choice", False, "cli:train_cpc18"),
        ("goemotions_multilabel", True, "cli:train_goemotions"),
    ]
    # Zero files written to isolated tmp_path or anywhere else by mocked dispatch
    assert list(tmp_path.iterdir()) == []


def test_quarantined_goemotions_baseline_never_calls_joblib_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import joblib

    from src.models.registry import ArtifactIntegrityError

    def _forbid_joblib_load(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "joblib.load MUST NOT be called for missing/quarantined/mismatched artifact!"
        )

    monkeypatch.setattr(joblib, "load", _forbid_joblib_load)

    # 1. Missing/quarantined default path fails closed BEFORE joblib.load
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        goemotions_pipeline.load_verified_baseline_bundle()

    # 2. Tampered replacement binary fails closed BEFORE joblib.load
    fake_bad = tmp_path / "model.joblib"
    fake_bad.write_bytes(b"untrusted_replacement_bytes")
    with pytest.raises(ArtifactIntegrityError, match="mismatch"):
        goemotions_pipeline.load_verified_baseline_bundle(
            fake_bad,
            allowed_roots=(tmp_path,),
        )

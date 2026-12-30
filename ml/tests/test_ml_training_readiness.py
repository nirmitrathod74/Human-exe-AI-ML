"""Tests for ML training readiness, dataset checksums, configs, and artifact integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
import scipy.optimize

from training import train_cpc18, train_goemotions, train_personalized, train_risk_v4
from training._cli_common import load_yaml_config, resolve_ml_path

ML_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def forbid_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize is strictly forbidden in Issue 07 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)


def test_all_four_training_configs_parse_and_have_required_sections() -> None:
    required_keys = {
        "config_version",
        "task_name",
        "random_seed",
        "dataset",
        "features",
        "target",
        "splitting",
        "preprocessing",
        "models",
        "early_stopping",
        "evaluation_metrics",
        "artifacts",
        "hardware",
        "checkpointing",
    }
    for rel in (
        "configs/cpc18_individual.yaml",
        "configs/goemotions_multilabel.yaml",
        "configs/aggregate_risk_v4.yaml",
        "configs/personalized_hbd1.yaml",
    ):
        cfg = load_yaml_config(rel)
        missing = required_keys - set(cfg.keys())
        assert not missing, f"{rel} missing keys: {missing}"
        assert cfg["hardware"]["device"] in ("auto", "cpu")
        assert cfg["hardware"]["gpu_fallback"] == "cpu"
        assert int(cfg["hardware"]["reserve_cpu_threads"]) >= 2
        assert cfg["artifacts"]["overwrite_existing"] is False


def test_cpc18_and_goemotions_readiness_and_checksums() -> None:
    r_cpc = train_cpc18.check_readiness()
    assert r_cpc["ready"] is True
    assert r_cpc["status"] == "TRAINING_PIPELINE_READY"
    assert r_cpc["dataset_check"]["checksum_ok"] is True
    assert r_cpc["partition_manifest_ok"] is True

    r_geo = train_goemotions.check_readiness()
    assert r_geo["ready"] is True
    assert r_geo["status"] == "TRAINING_PIPELINE_READY"
    assert r_geo["num_labels"] == 28
    assert r_geo["normalization_version_ok"] is True
    assert all(v["checksum_ok"] for v in r_geo["file_checks"].values())


def test_risk_v4_readiness_preserves_existing_artifacts() -> None:
    r_v4 = train_risk_v4.check_readiness()
    assert r_v4["software_ready"] is True
    assert r_v4["status"] == "BLOCKED_BY_LICENCE"
    assert r_v4["schema_v4"]["n_features"] == 169
    assert r_v4["schema_v4"]["active_for_production"] is False
    assert r_v4["nested_cv"]["outer_splits"] == 5
    assert r_v4["nested_cv"]["inner_splits"] == 3
    assert r_v4["nested_cv"]["forbid_global_hyperparams"] is True

    # Existing V1, V2, V3 artifacts untouched
    for p in (
        "artifacts/models/risk_choice_model_v1.joblib",
        "artifacts/candidates/v2/risk_choice_catboost_v2_candidate.joblib",
        "artifacts/candidates/v3/risk_choice_v3_slsqp_ensemble.joblib",
    ):
        assert resolve_ml_path(p).exists()


def test_hbd1_readiness_honestly_awaits_consented_data() -> None:
    r_hbd = train_personalized.check_readiness()
    assert r_hbd["software_ready"] is True
    assert r_hbd["data_ready"] is False
    assert r_hbd["status"] == "AWAITING_CONSENTED_USER_DATA"


def test_header_only_csv_rejected_by_hbd1_loader(tmp_path: Path) -> None:
    import train_personalized as root_tp

    header_csv = tmp_path / "header_only.csv"
    header_csv.write_text(
        "decision_id,pseudonymous_user_id,scenario_id,option_a_features,option_b_features,actual_choice,choice_timestamp,shared_training_consent\n",
        encoding="utf-8",
    )
    records, stats = root_tp.load_and_validate_decisions(header_csv)
    assert records == []
    assert stats["raw_rows"] == 0
    assert stats["eligible_records"] == 0

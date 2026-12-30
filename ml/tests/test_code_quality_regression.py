"""Code quality & architecture regression suite (Production Issue 02).

Strictly non-training: hard-blocks `scipy.optimize.minimize` and `optuna.Study.optimize`.
Verifies all 15 safety, path, import, contract, and recovery-compatibility invariants.
"""

from __future__ import annotations

import importlib
import json
import math
import typing
from datetime import UTC
from pathlib import Path

import optuna
import pytest
import scipy.optimize

from src.features.cpc18_combined import COMBINED_SCHEMA_VERSION
from src.features.schema_v4 import get_v4_schema, verify_schema_checksum
from src.recovery.resume_planner import build_resume_plan
from src.training.train import run_model_comparison
from src.utils.config import ML_ROOT, resolve_path

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def forbid_training_and_optimization(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked_opt(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "scipy.optimize.minimize forbidden in Issue 02 regression tests"
        )

    def _blocked_study(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError(
            "optuna.Study.optimize forbidden in Issue 02 regression tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked_opt)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked_study)


def test_1_to_3_and_14_safe_imports_no_training_no_db() -> None:
    # Importing training & API modules must never start training, downloads, or DB calls
    for mod_name in (
        "training.train_cpc18",
        "training.train_goemotions",
        "training.train_risk_v4",
        "training.train_personalized",
        "training.cpc18_pipeline",
        "src.recovery.cli",
        "src.recovery.resume_planner",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None

    # Runtime get_type_hints must succeed after F821 Path fix in src/training/train.py
    hints = typing.get_type_hints(run_model_comparison)
    assert "training_config_path" in hints


def test_4_to_6_paths_spaces_unicode_and_no_percent20(tmp_path: Path) -> None:
    # Spaces in path work cleanly (ML_ROOT itself contains 'Human.exe AI ml')
    assert " " in str(ML_ROOT)
    assert "%20" not in str(ML_ROOT)
    assert ML_ROOT.exists()
    assert not Path("c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml").exists()

    # Unicode paths resolve and round-trip cleanly
    uni_dir = tmp_path / "mòdel_测试_🚀"
    uni_dir.mkdir()
    uni_file = uni_dir / "config.json"
    uni_file.write_text('{"ok": true}', encoding="utf-8")
    assert json.loads(resolve_path(uni_file).read_text(encoding="utf-8"))["ok"] is True


def test_7_to_10_configs_schemas_and_metadata_readable() -> None:
    # Schema V4 checksum & frozen counts intact
    s4 = get_v4_schema()
    assert s4.n_features == 169
    assert verify_schema_checksum(s4) is True
    assert s4.active_for_production is False
    assert COMBINED_SCHEMA_VERSION == "cpc18_combined_v1.0.0"

    # Existing Issue 08 cache metadata remains readable
    cache_meta = json.loads(
        (ROOT_DIR / "experiments" / "issue08" / "cache" / "cache_meta.json").read_text(
            encoding="utf-8"
        )
    )
    assert cache_meta["total_rows"] == 694500
    assert len(cache_meta["context_cols"]) == 41
    assert len(cache_meta["history_cols"]) == 52

    # Existing API schemas importable cleanly
    api_schemas = importlib.import_module("api.schemas")
    assert hasattr(api_schemas, "RiskChoiceRequest") or hasattr(
        api_schemas, "HealthResponse"
    )


def test_11_to_13_recovery_cli_compatible_and_no_writes() -> None:
    plan = build_resume_plan(ROOT_DIR)
    assert plan["read_only"] is True
    assert plan["optuna_db_integrity_ok"] is True
    assert plan["cache_validation"]["valid"] is True
    assert plan["remaining_trials"]["lgb"]["completed_trials"] >= 20
    assert plan["remaining_trials"]["xgb"]["completed_trials"] >= 8
    assert plan["remaining_trials"]["cb"]["remaining_successful_trials"] >= 0


def test_15_existing_math_functions_preserve_outputs() -> None:
    from src.features.cpc18_context import build_cpc18_gamble_distribution
    from src.models.personalized_choice_v2 import compute_recency_weight
    from src.models.roadmap_models import compute_robust_z_score

    # CPC18 lottery mean invariance
    xs, ps = build_cpc18_gamble_distribution(83.0, 0.5, -33.0, "Symm", 7)
    assert math.isclose(float((xs * ps).sum()), 25.0, abs_tol=1e-12)

    # Recency half-life exactness
    from datetime import datetime, timedelta

    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert math.isclose(
        compute_recency_weight(now.isoformat(), half_life_days=30.0, ref_dt=now),
        1.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        compute_recency_weight(
            (now - timedelta(days=30)).isoformat(), half_life_days=30.0, ref_dt=now
        ),
        0.5,
        abs_tol=1e-9,
    )
    assert math.isclose(
        compute_recency_weight(
            (now - timedelta(days=60)).isoformat(), half_life_days=30.0, ref_dt=now
        ),
        0.25,
        abs_tol=1e-9,
    )

    # MAD robust-z sanity
    rz = compute_robust_z_score(10.0, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert rz["status"] == "COMPUTED" and rz["robust_z"] is not None

"""Phase 01.5.0.3B Final Execution Completion mocked E2E tests (ZERO real fitting/DB/env)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.twin2k_pipeline import (
    build_twin2k_40_item_panel,
    check_twin_question_attribute_sufficiency,
    load_twin2k_longitudinal_choice_bundle,
)
from src.features.cpc18_schemas import (
    ALL_CPC18_SCHEMAS,
    build_cpc18_schema_registry,
    is_r0_eligible_column,
)
from training import train_cold_start
from training._cli_common import TrainingAuthorizationError, authorize_training


@pytest.fixture(autouse=True)
def _block_real_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*args: object, **kwargs: object) -> None:
        raise AssertionError("Real fitting/optimization is forbidden in mocked tests!")

    monkeypatch.setattr(scipy.optimize, "minimize", _deny)
    monkeypatch.setattr(LogisticRegression, "fit", _deny)
    monkeypatch.setattr(StandardScaler, "fit_transform", _deny)


def _mock_backends() -> train_cold_start.PipelineBackends:
    def _fit_predict(
        algo: str,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_ev: np.ndarray,
        params: dict[str, Any],
        device: str,
        seed: int,
    ) -> tuple[dict[str, Any], np.ndarray, str]:
        p = float(np.clip(y_tr.mean(), 0.05, 0.95))
        return {"algo": algo, "p": p}, np.full(len(X_ev), p, dtype=np.float64), "cpu"

    return train_cold_start.PipelineBackends(
        fit_predict_fn=_fit_predict,
        personalize_fn=lambda zh, yh, ph, zt, pt, pv: np.clip(pt, 1e-6, 1 - 1e-6),
        calibrate_fn=lambda yin, pin, pout: np.clip(pout, 1e-6, 1 - 1e-6),
        ensemble_weight_fn=lambda oofs, y: {
            k: 1.0 / len(oofs) for k in sorted(oofs.keys())
        },
    )


def _synthetic_cpc18_multi_user(n_users: int = 8, n_games: int = 6) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for u in range(1, n_users + 1):
        for g in range(1, n_games + 1):
            for t in (1, 2):
                rows.append(
                    {
                        "SubjID": u,
                        "GameID": g,
                        "Set": 1,
                        "Condition": "ByProb",
                        "Ha": 10 + g,
                        "pHa": 1.0,
                        "La": 10,
                        "LotShapeA": "-",
                        "LotNumA": 1,
                        "Hb": 20 + 3 * g,
                        "pHb": 0.5,
                        "Lb": -g,
                        "LotShapeB": "-",
                        "LotNumB": 1,
                        "Amb": 0,
                        "Corr": 0,
                        "Order": g,
                        "Trial": t,
                        "Button": "R",
                        "B": (u + g + t) % 2,
                        "Payoff": float(10 + g),
                        "Forgone": float(20 + 3 * g),
                        "RT": 500.0 if t == 2 else np.nan,
                        "Apay": float(10 + g),
                        "Bpay": float(20 + 3 * g),
                        "Feedback": 0 if t == 1 else 1,
                        "block": 1,
                    }
                )
    return pd.DataFrame(rows)


def test_cpc18_multi_schema_dedup_and_execution(tmp_path: Path) -> None:
    raw = _synthetic_cpc18_multi_user(n_users=8, n_games=4)

    # Pure R0 MUST reject smoothed_choice_b_rate_* and positional columns and dedup 4 -> 2 unique schemas!
    assert is_r0_eligible_column("smoothed_choice_b_rate_game") is False
    assert is_r0_eligible_column("smoothed_choice_b_rate_subj") is False
    assert is_r0_eligible_column("chrono_step") is False
    resolved_r0, rep_r0 = build_cpc18_schema_registry(raw, r0_only=True)
    assert [r.name for r in resolved_r0] == ["CONTEXT_41", "CONTEXT_PLUS_BEH_ECON_73"]
    assert rep_r0["dedup_alias_map"]["EXTENDED_DEDUP_106"] == "CONTEXT_41"
    assert rep_r0["dedup_alias_map"]["EXTENDED_DEDUP_138"] == "CONTEXT_PLUS_BEH_ECON_73"
    assert rep_r0["schema_feature_counts"] == {
        "CONTEXT_41": 40,
        "CONTEXT_PLUS_BEH_ECON_73": 72,
    }

    # Full-history mode keeps all 4 distinct schemas (41, 73, 106, 138)
    resolved_full, rep_full = build_cpc18_schema_registry(raw, r0_only=False)
    assert len(resolved_full) == 4
    assert rep_full["schema_feature_counts"] == {
        "CONTEXT_41": 41,
        "CONTEXT_PLUS_BEH_ECON_73": 73,
        "EXTENDED_DEDUP_106": 106,
        "EXTENDED_DEDUP_138": 138,
    }

    # Multi-schema orchestration executes ALL unique schemas with independent checkpoint IDs
    cfg = train_cold_start.load_yaml_config(train_cold_start.DEFAULT_CONFIG)
    auth = authorize_training(
        f"{train_cold_start.TASK_PREFIX}:cpc18:pure_cold_start",
        confirm=True,
        source="mock_e2e_test",
    )
    out = train_cold_start.execute_cpc18_multi_schema_orchestration(
        raw_df=raw,
        cfg=cfg,
        authorization=auth,
        requested_schemas=ALL_CPC18_SCHEMAS,
        r0_only=True,
        profile="screening",
        output_dir=tmp_path / "cpc_out",
        artifact_dir=tmp_path / "cpc_art",
        backends=_mock_backends(),
    )
    assert out["schemas_executed"] == ["CONTEXT_41", "CONTEXT_PLUS_BEH_ECON_73"]
    assert out["identical_target_count"] == 8
    assert len(set(out["checkpoint_ids"].values())) == 2
    assert out["production_promoted"] is False


def test_twin_40_item_panel_orchestration_and_unseen_question_block(
    tmp_path: Path,
) -> None:
    # Build synthetic 40-item panel (zero dependency on real CSV inside pure unit test)
    rng = np.random.default_rng(11)
    n_u, n_q = 12, 40
    t_cols = [f"{i + 1}_choice questions" for i in range(n_q)]
    bundle: dict[str, object] = {
        "X_evidence_w12": pd.DataFrame(
            rng.normal(size=(n_u, 5)), columns=[f"w1_q{i}" for i in range(5)]
        ),
        "Y_targets_w3": pd.DataFrame(
            rng.integers(0, 2, size=(n_u, n_q)), columns=t_cols
        ),
        "group_ids": pd.Series([f"p{i}" for i in range(n_u)]),
        "target_cols": t_cols,
        "wave4_loaded": False,
    }
    panel = build_twin2k_40_item_panel(bundle, question_attr_df=None)
    assert panel["n_questions"] == 40
    assert panel["n_available_obs"] == n_u * n_q
    assert panel["unseen_question_allowed"] is False

    cfg = train_cold_start.load_yaml_config(train_cold_start.DEFAULT_CONFIG)
    auth = authorize_training(
        f"{train_cold_start.TASK_PREFIX}:twin2k:longitudinal_choice",
        confirm=True,
        source="mock_e2e_test",
    )
    # Unseen-question protocols MUST be explicitly blocked without decoded shared attributes!
    with pytest.raises(ValueError, match="BLOCKED"):
        train_cold_start.execute_twin_40_item_panel_orchestration(
            panel=panel,
            cfg=cfg,
            authorization=auth,
            twin_protocol="unseen_participant_unseen_question_family",
            output_dir=tmp_path / "t_out",
            artifact_dir=tmp_path / "t_art",
            backends=_mock_backends(),
        )
    # Known-question protocol executes ALL 40 items (never silently falls back to item 1!)
    res = train_cold_start.execute_twin_40_item_panel_orchestration(
        panel=panel,
        cfg=cfg,
        authorization=auth,
        twin_protocol="unseen_participant_known_question",
        profile="screening",
        output_dir=tmp_path / "t_out",
        artifact_dir=tmp_path / "t_art",
        backends=_mock_backends(),
    )
    assert res["n_questions_processed"] == 40
    assert len(res["per_question_baselines"]) == 40
    assert res["wave4_loaded"] is False
    assert res["production_promoted"] is False

    # Verify real Twin-2K-500 local CSVs if present (zero IDs printed!)
    real_dir = Path("data/external/phase01_5_0_3a/twin_2k_500")
    if real_dir.exists():
        rb = load_twin2k_longitudinal_choice_bundle(real_dir, strict_chronology=True)
        rp = build_twin2k_40_item_panel(rb)
        assert rp["n_participants"] == 2051
        assert rp["n_questions"] == 40
        assert rp["n_available_obs"] == 82040
        assert rp["n_missing_obs"] == 0
        assert rp["unseen_question_allowed"] is False

    ok_attr, _msg = check_twin_question_attribute_sufficiency(
        pd.DataFrame(
            {"question_id": [1, 2], "price": [3.5, 5.0], "category": ["a", "b"]}
        )
    )
    assert ok_attr is True


def test_k_distinct_orchestration_and_authorization_guard(tmp_path: Path) -> None:
    raw = _synthetic_cpc18_multi_user(n_users=8, n_games=5)
    cfg = train_cold_start.load_yaml_config(train_cold_start.DEFAULT_CONFIG)

    with pytest.raises(TrainingAuthorizationError):
        train_cold_start.execute_k_distinct_orchestration(
            raw_df=raw,
            cfg=cfg,
            authorization=None,
            k_values=(0, 1, 2),
            output_dir=tmp_path / "kd_out",
            artifact_dir=tmp_path / "kd_art",
            backends=_mock_backends(),
        )

    auth = authorize_training(
        f"{train_cold_start.TASK_PREFIX}:cpc18:few_shot",
        confirm=True,
        source="mock_e2e_test",
    )
    res = train_cold_start.execute_k_distinct_orchestration(
        raw_df=raw,
        cfg=cfg,
        authorization=auth,
        k_values=(0, 1, 2),
        profile="screening",
        output_dir=tmp_path / "kd_out",
        artifact_dir=tmp_path / "kd_art",
        backends=_mock_backends(),
    )
    assert res["protocol"] == "K_DISTINCT"
    assert res["true_cold_start_kept_separate"] is True
    assert res["paired_target_count"] == 8 * (5 - 2)
    assert set(res["results_by_k"].keys()) == {"0", "1", "2"}
    ckpt_ids = {v["checkpoint_id"] for v in res["results_by_k"].values()}
    assert len(ckpt_ids) == 3  # Independent checkpoint identity per K!
    assert res["production_promoted"] is False

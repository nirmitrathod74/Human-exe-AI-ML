"""Comprehensive parity, leakage, security, concurrency, and failure-injection tests for CPC18Predictor (Phase 01.4).

Strictly zero training, zero sealed test label access, and zero modification of real artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features.cpc18_behavioral import compute_cpc18_extended_features
from src.features.cpc18_combined import build_cpc18_combined_features
from src.features.cpc18_context import (
    CPC18_CONTEXT_FEATURE_COLUMNS,
    PROBABILITY_MASKED_B_COLS,
    PROBABILITY_MASKED_PAIR_COLS,
    compute_cpc18_context_row,
)
from src.features.cpc18_temporal import assign_chronology, build_cpc18_temporal_features
from src.inference.cpc18_predictor import (
    DEFAULT_MODEL_ID,
    ArtifactIntegrityError,
    CPC18ArtifactError,
    CPC18FeedbackConsistencyError,
    CPC18HistoricalDecision,
    CPC18IncompleteHistoryError,
    CPC18InvalidHistoryError,
    CPC18InvalidModelOutputError,
    CPC18InvalidScenarioError,
    CPC18OptionSpec,
    CPC18Predictor,
    CPC18Scenario,
    CPC18UnsupportedConditionError,
    CPC18UnsupportedLotteryError,
    CPC18ValidationError,
    SchemaCompatibilityError,
)

ML_ROOT = Path(__file__).resolve().parents[1]
REAL_ART_DIR = ML_ROOT / "artifacts" / "cpc18_individual" / "v1"
REAL_MANIFEST = ML_ROOT / "configs" / "model_release_manifest.json"
QUARANTINED_BASELINE = (
    ML_ROOT / "artifacts" / "goemotions_multilabel" / "baseline_v1" / "model.joblib"
)


# ---------------------------------------------------------------------------
# Synthetic helpers
# ---------------------------------------------------------------------------


def _opt(
    h: float,
    ph: float,
    low: float,
    shape: str = "-",
    num: int = 1,
) -> CPC18OptionSpec:
    return CPC18OptionSpec(
        high_payoff=h,
        prob_high=ph,
        low_payoff=low,
        lot_shape=shape,  # type: ignore[arg-type]
        lot_num=num,
    )


def _base_games() -> dict[int, dict[str, Any]]:
    """Deterministic catalogue of diverse CPC18-valid gambles (including multi-outcome & ambiguous)."""
    return {
        1: {
            "opt_a": _opt(4.0, 1.0, 4.0),
            "opt_b": _opt(10.0, 0.5, -2.0),
            "amb": 0,
            "corr": 0.0,
        },
        2: {
            "opt_a": _opt(3.0, 0.8, 0.0, "Symm", 3),
            "opt_b": _opt(8.0, 0.6, -4.0, "R-skew", 3),
            "amb": 0,
            "corr": 0.25,
        },
        3: {
            "opt_a": _opt(5.0, 1.0, 5.0),
            "opt_b": _opt(12.0, 0.5, -1.0, "L-skew", 3),
            "amb": 1,  # Ambiguous Option B (probabilities hidden!)
            "corr": -0.2,
        },
        4: {
            "opt_a": _opt(2.0, 0.5, 2.0),
            "opt_b": _opt(2.0, 0.5, 2.0),
            "amb": 0,
            "corr": 0.0,
        },  # Equal EV / cert
        5: {
            "opt_a": _opt(-1.0, 0.5, -5.0),
            "opt_b": _opt(0.0, 0.4, -6.0),
            "amb": 0,
            "corr": 0.0,
        },
    }


def _build_offline_extended110(df: pd.DataFrame) -> pd.DataFrame:
    """Invoke the EXACT offline feature builders used during training (zero fitting!)."""
    ordered = assign_chronology(df)
    ctx_df = pd.DataFrame(
        [compute_cpc18_context_row(r) for r in ordered.to_dict(orient="records")],
        columns=list(CPC18_CONTEXT_FEATURE_COLUMNS),
    ).astype(np.float32)
    temp_res = build_cpc18_temporal_features(ordered, include_predecision_context=False)
    temp_df = temp_res.features.astype(np.float32)
    cold_df = pd.DataFrame(
        {
            "has_prior_game_obs": (temp_df["prior_trial_count_game"] > 0.0).astype(
                np.float32
            ),
            "has_prior_subj_obs": (temp_df["prior_trial_count_subj"] > 0.0).astype(
                np.float32
            ),
            "has_prior_game_feedback": temp_df["hist_displayed_payoff_mean_game"]
            .notna()
            .astype(np.float32),
            "has_prior_subj_feedback": temp_df["hist_displayed_payoff_mean_subj"]
            .notna()
            .astype(np.float32),
        }
    )
    ext_df = compute_cpc18_extended_features(ordered, ctx_df, alpha=1.0, beta=1.0)
    out = pd.concat([ctx_df, temp_df, cold_df, ext_df], axis=1)
    assert out.shape[1] == 110
    # Return alongside audit key columns so callers match rows deterministically
    out["_SubjID"] = ordered["SubjID"].to_numpy()
    out["_GameID"] = ordered["GameID"].to_numpy()
    out["_Order"] = ordered["Order"].to_numpy()
    out["_Trial"] = ordered["Trial"].to_numpy()
    out["_phase"] = ordered["chrono_phase"].to_numpy()
    return out


def _make_synthetic_participant_df(
    *,
    subj_id: str,
    condition: str,
    n_games: int,
    trials_per_game: int,
    choice_fn,
    payoff_fn,
    amb_games: set[int] | None = None,
    fb_split: int = 5,
    base_time: datetime | None = None,
) -> tuple[pd.DataFrame, list[CPC18HistoricalDecision], list[CPC18Scenario]]:
    games = _base_games()
    rows: list[dict[str, Any]] = []
    hist_all: list[CPC18HistoricalDecision] = []
    scenarios: list[CPC18Scenario] = []
    t0 = base_time or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

    seq: list[tuple[int, int, int, int]] = []  # (phase, order, game_id, trial)
    if condition == "ByProb":
        for order in range(1, n_games + 1):
            gid = order
            for tr in range(1, trials_per_game + 1):
                seq.append((0, order, gid, tr))
    else:
        for order in range(1, n_games + 1):
            gid = order
            for tr in range(1, min(fb_split, trials_per_game) + 1):
                seq.append((0, order, gid, tr))
        for order in range(1, n_games + 1):
            gid = order
            for tr in range(fb_split + 1, trials_per_game + 1):
                seq.append((1, order, gid, tr))

    for step_idx, (phase, order, gid, tr) in enumerate(seq):
        g = games[((gid - 1) % len(games)) + 1]
        fb = 0 if tr <= fb_split else 1
        block = 1 if tr <= 5 else (2 if tr <= 15 else 3)
        amb = 1 if (amb_games and gid in amb_games) else int(g["amb"])
        choice_b = int(choice_fn(step_idx, order, gid, tr, fb))
        pay_raw, forg_raw = payoff_fn(step_idx, order, gid, tr, fb, choice_b)
        ts = t0 + timedelta(seconds=step_idx)

        oa: CPC18OptionSpec = g["opt_a"]
        ob: CPC18OptionSpec = g["opt_b"]
        rows.append(
            {
                "SubjID": subj_id,
                "GameID": gid,
                "Set": 6,
                "Condition": condition,
                "Order": order,
                "Trial": tr,
                "block": block,
                "Feedback": fb,
                "Amb": amb,
                "Corr": float(g["corr"]),
                "Ha": oa.high_payoff,
                "pHa": oa.prob_high,
                "La": oa.low_payoff,
                "LotShapeA": oa.lot_shape,
                "LotNumA": oa.lot_num,
                "Hb": ob.high_payoff,
                "pHb": ob.prob_high,
                "Lb": ob.low_payoff,
                "LotShapeB": ob.lot_shape,
                "LotNumB": ob.lot_num,
                "B": choice_b,
                "Payoff": float(pay_raw),
                "Forgone": float(forg_raw),
            }
        )
        scenarios.append(
            CPC18Scenario(
                participant_id=subj_id,
                session_id=f"sess_{subj_id}",
                game_id=gid,
                condition=condition,  # type: ignore[arg-type]
                game_order=order,
                trial_position=tr,
                experimental_block=block,
                feedback_available=fb,  # type: ignore[arg-type]
                ambiguity=amb,  # type: ignore[arg-type]
                correlation=float(g["corr"]),
                option_a=oa,
                option_b=ob,
                timestamp=ts,
            )
        )
        hist_all.append(
            CPC18HistoricalDecision(
                event_id=f"{subj_id}:ev:{step_idx}",
                participant_id=subj_id,
                session_id=f"sess_{subj_id}",
                game_id=gid,
                condition=condition,  # type: ignore[arg-type]
                game_order=order,
                trial_position=tr,
                experimental_block=block,
                feedback_available=fb,  # type: ignore[arg-type]
                ambiguity=amb,  # type: ignore[arg-type]
                correlation=float(g["corr"]),
                option_a=oa,
                option_b=ob,
                selected_choice="B" if choice_b == 1 else "A",
                displayed_payoff=float(pay_raw) if fb == 1 else None,
                displayed_forgone=float(forg_raw) if fb == 1 else None,
                timestamp=ts,
            )
        )
    return pd.DataFrame(rows), hist_all, scenarios


def _assert_feature_dict_matches_offline(
    online: dict[str, float],
    offline_row: pd.Series,
    feature_cols: tuple[str, ...],
    atol: float = 1e-5,
) -> None:
    assert tuple(online.keys()) == feature_cols
    assert len(online) == 110
    for col in feature_cols:
        ov = float(online[col])
        fv = float(offline_row[col])
        if math.isnan(fv):
            assert math.isnan(ov), f"Feature {col}: offline=NaN, online={ov!r}"
        else:
            assert not math.isnan(ov), f"Feature {col}: offline={fv!r}, online=NaN"
            assert math.isclose(ov, fv, rel_tol=1e-5, abs_tol=atol), (
                f"Feature {col}: online={ov!r} vs offline={fv!r}"
            )


def _create_fake_ensemble_artifact(
    tmp_path: Path,
    *,
    feature_cols: list[str],
    weights: dict[str, float] | None = None,
    classes_map: dict[str, list[int]] | None = None,
    bad_probs: dict[str, Any] | None = None,
    threshold: float = 0.4,
    cal_method: str = "none",
    deployment_status: str = "CANDIDATE",
    n_features_override: int | None = None,
) -> tuple[Path, Path]:
    """Create an isolated temporary fake ensemble + trusted manifest for failure-injection tests."""
    art_dir = tmp_path / "artifacts" / "cpc18_test"
    art_dir.mkdir(parents=True, exist_ok=True)
    w = weights or {"lightgbm": 0.44, "xgboost": 0.16, "catboost": 0.40}
    cls_map = classes_map or {
        "lightgbm": [0, 1],
        "xgboost": [0, 1],
        "catboost": [0, 1],
    }

    members = {}
    for name in ("lightgbm", "xgboost", "catboost"):
        nf = (
            n_features_override
            if n_features_override is not None
            else len(feature_cols)
        )
        members[name] = _FakeProbEstimator(
            classes=cls_map[name],
            n_features_in=nf,
            fixed_p1=0.6
            if name == "catboost"
            else (0.5 if name == "lightgbm" else 0.3),
            bad_override=(bad_probs or {}).get(name),
        )
    bundle = {"type": "weighted_ensemble", "members": members, "weights": w}
    model_path = art_dir / "ensemble_model.joblib"
    joblib.dump(bundle, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    size = model_path.stat().st_size

    meta = {
        "model_name": "cpc18_individual_risky_choice",
        "model_version": "1.0.0",
        "champion_name": "ensemble_slsqp_3",
        "model_family": "Ensemble",
        "model_filename": "ensemble_model.joblib",
        "model_sha256": sha,
        "calibrator_filename": None,
        "calibration_method": cal_method,
        "decision_threshold": threshold,
        "feature_set": "extended110",
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
    }
    (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "manifest_version": "1.0.0",
        "active_model_id": None,
        "models": [
            {
                "model_id": DEFAULT_MODEL_ID,
                "model_version": "1.0.0",
                "artifact_path": "artifacts/cpc18_test/ensemble_model.joblib",
                "artifact_checksum": sha,
                "artifact_size_bytes": size,
                "feature_schema_version": "cpc18_combined_v1.0.0_extended110",
                "deployment_status": deployment_status,
                "licensing_status": "CC-BY-4.0",
            }
        ],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return art_dir, manifest_path


class _FakeProbEstimator:
    """Module-level picklable synthetic estimator for isolated failure-injection tests."""

    def __init__(
        self,
        classes: list[int],
        n_features_in: int,
        fixed_p1: float,
        bad_override: Any = None,
    ) -> None:
        self.classes_ = np.array(classes)
        self.n_features_in_ = n_features_in
        self._fixed_p1 = fixed_p1
        self._bad_override = bad_override

    def predict_proba(self, X: np.ndarray, **_kwargs: Any) -> np.ndarray:
        n = X.shape[0]
        if self._bad_override == "nan":
            return np.full((n, 2), np.nan)
        if self._bad_override == "inf":
            return np.full((n, 2), np.inf)
        if self._bad_override == "out_of_range":
            return np.tile(np.array([[-0.2, 1.2]]), (n, 1))
        if self._bad_override == "wrong_shape":
            return np.full((n,), 0.5)
        if self._bad_override == "empty":
            return np.empty((0, 2))
        cls_list = list(self.classes_)
        p1 = np.full(n, self._fixed_p1, dtype=np.float64)
        out = np.zeros((n, 2), dtype=np.float64)
        idx1 = cls_list.index(1)
        idx0 = cls_list.index(0)
        out[:, idx1] = p1
        out[:, idx0] = 1.0 - p1
        return out


@pytest.fixture(scope="module")
def real_predictor() -> CPC18Predictor:
    pred = CPC18Predictor.load(
        artifact_dir=REAL_ART_DIR,
        manifest_path=REAL_MANIFEST,
        allow_research_only=True,
        max_threads=1,
    )
    yield pred
    pred.close()


# ---------------------------------------------------------------------------
# 1. Real artifact verification & cold-start / historical contract checks
# ---------------------------------------------------------------------------


def test_real_artifact_load_metadata_and_weights(
    real_predictor: CPC18Predictor,
) -> None:
    assert real_predictor.is_ready()
    assert real_predictor.load_count == 1
    meta = real_predictor.get_metadata()
    assert meta["model_id"] == DEFAULT_MODEL_ID
    assert meta["model_version"] == "1.0.0"
    assert meta["n_features"] == 110
    assert meta["calibration_method"] == "none"
    assert math.isclose(meta["decision_threshold"], 0.4, abs_tol=1e-12)
    assert meta["deployment_status"] == "CANDIDATE"
    assert meta["research_only"] is True
    assert meta["prediction_scope"] == "experimental_risky_choice"
    assert "artifacts" not in json.dumps(meta).lower()
    assert "c:\\users" not in json.dumps(meta).lower()
    w = meta["ensemble_weights"]
    assert math.isclose(sum(w.values()), 1.0, abs_tol=1e-9)
    assert set(w.keys()) == {"lightgbm", "xgboost", "catboost"}


def test_research_only_gate_blocks_production_flag() -> None:
    with pytest.raises(CPC18ArtifactError, match="research candidate"):
        CPC18Predictor.load(
            artifact_dir=REAL_ART_DIR,
            manifest_path=REAL_MANIFEST,
            allow_research_only=False,
        )


def test_quarantined_model_id_and_artifact_isolation() -> None:
    assert not QUARANTINED_BASELINE.exists()
    with pytest.raises(CPC18ArtifactError, match="not found in release manifest"):
        CPC18Predictor.load(
            artifact_dir=REAL_ART_DIR,
            manifest_path=REAL_MANIFEST,
            model_id="goemotions_baseline_v1_quarantined",
        )


def test_import_time_has_no_training_or_model_loading_side_effects() -> None:
    code = (
        "import sys; "
        "import src.inference.cpc18_predictor as m; "
        "bad = [k for k in ('catboost','xgboost','lightgbm','optuna','shap','fastapi','sqlalchemy') if k in sys.modules]; "
        "assert not bad, f'Unexpected eager imports: {bad}'; "
        "print('CLEAN_IMPORT_OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ML_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN_IMPORT_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Comprehensive Training-Inference Parity (all 18 required scenarios!)
# ---------------------------------------------------------------------------


def test_parity_all_18_synthetic_scenarios(real_predictor: CPC18Predictor) -> None:
    fcols = real_predictor.feature_columns

    # Scenario 1-12: ByProb covering cold start, single prior, repeated, alternating,
    # consecutive losses/gains, deterministic, equal-EV, ambiguous, hidden & displayed FB, game boundaries
    def _choices(step, order, gid, tr, fb):
        if order == 1:
            return 1  # repeated B
        if order == 2:
            return tr % 2  # alternating
        if order == 3:
            return 0  # repeated A on ambiguous game
        return (step + gid) % 2

    def _payoffs(step, order, gid, tr, fb, choice_b):
        if order == 1:
            return (-5.0, 2.0)  # consecutive losses
        if order == 2:
            return (7.0, -1.0)  # consecutive gains
        return (3.0 if choice_b else 1.0, -2.0)

    df_bp, hist_bp, sc_bp = _make_synthetic_participant_df(
        subj_id="u_bp",
        condition="ByProb",
        n_games=5,
        trials_per_game=25,
        choice_fn=_choices,
        payoff_fn=_payoffs,
    )
    off_bp = _build_offline_extended110(df_bp)

    # Check key indices including: 0 (cold), 1 (single), 2, 3, 5 (FB switch), 6 (first displayed FB),
    # 9, 10 (roll10 boundary), 19, 20 (roll20 boundary), 25 (game 2 start), 49, 50 (ambiguous game 3),
    # 75 (equal-EV/deterministic game 4), 124 (last trial)
    check_indices = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        10,
        19,
        20,
        24,
        25,
        26,
        49,
        50,
        51,
        74,
        75,
        100,
        124,
    ]
    for i in check_indices:
        online = real_predictor.build_online_features(sc_bp[i], hist_bp[:i])
        row_off = off_bp.iloc[i]
        _assert_feature_dict_matches_offline(online, row_off, fcols)

        # Verify actual ensemble probabilities match offline matrix prediction!
        p_online = real_predictor.predict(sc_bp[i], hist_bp[:i])
        p_off = float(real_predictor.predict_batch(off_bp.iloc[[i]][list(fcols)])[0])
        assert math.isclose(p_online.probability_b, p_off, abs_tol=1e-6)
        assert math.isclose(
            p_online.probability_a + p_online.probability_b, 1.0, abs_tol=1e-12
        )
        assert p_online.cold_start is (i == 0)
        assert p_online.history_count == i

        # Ambiguity masking check on game 3 (indices 50..74)
        if sc_bp[i].ambiguity == 1:
            for c in PROBABILITY_MASKED_B_COLS + PROBABILITY_MASKED_PAIR_COLS:
                assert math.isnan(online[c]), f"Ambiguity leak on {c}"

    # Verify hidden feedback on trial 5 (index 4) never leaks payoff into trial 6 (index 5)
    f_idx5 = real_predictor.build_online_features(sc_bp[5], hist_bp[:5])
    assert math.isnan(f_idx5["prev_displayed_payoff_subj"])
    assert math.isnan(f_idx5["prev_displayed_forgone_subj"])
    assert f_idx5["has_prior_subj_feedback"] == 0.0
    assert f_idx5["has_prior_subj_obs"] == 1.0

    # Verify displayed feedback on trial 6 (index 5) enters trial 7 (index 6)
    f_idx6 = real_predictor.build_online_features(sc_bp[6], hist_bp[:6])
    assert math.isclose(f_idx6["prev_displayed_payoff_subj"], -5.0, abs_tol=1e-6)
    assert math.isclose(f_idx6["prev_displayed_forgone_subj"], 2.0, abs_tol=1e-6)
    assert f_idx6["has_prior_subj_feedback"] == 1.0

    # Verify exact cold-start semantics at index 0
    f0 = real_predictor.build_online_features(sc_bp[0], None)
    assert f0["has_prior_subj_obs"] == 0.0
    assert f0["has_prior_game_obs"] == 0.0
    assert math.isnan(f0["prev_choice_b_subj"])

    # Scenario 13-14: ByFB chronology (all no-FB phase precedes all FB phase)
    df_bf, hist_bf, sc_bf = _make_synthetic_participant_df(
        subj_id="u_bf",
        condition="ByFB",
        n_games=3,
        trials_per_game=10,
        choice_fn=lambda s, o, g, t, fb: (s + o) % 2,
        payoff_fn=lambda s, o, g, t, fb, b: (4.0 if b else -3.0, 1.0),
        fb_split=5,
    )
    off_bf = _build_offline_extended110(df_bf)
    for i in (0, 4, 5, 14, 15, 16, 20, 29):
        online = real_predictor.build_online_features(sc_bf[i], hist_bf[:i])
        _assert_feature_dict_matches_offline(online, off_bf.iloc[i], fcols)
        p_online = real_predictor.predict(sc_bf[i], hist_bf[:i])
        p_off = float(real_predictor.predict_batch(off_bf.iloc[[i]][list(fcols)])[0])
        assert math.isclose(p_online.probability_b, p_off, abs_tol=1e-6)

    # Scenario 15-17: Full 30-game x 25-trial = 750-trial participant (max supported history = 749!)
    df_max, hist_max, sc_max = _make_synthetic_participant_df(
        subj_id="u_max",
        condition="ByProb",
        n_games=30,
        trials_per_game=25,
        choice_fn=lambda s, o, g, t, fb: 1 if (s * 7 + g) % 3 == 0 else 0,
        payoff_fn=lambda s, o, g, t, fb, b: (float((s % 11) - 5), float((g % 7) - 3)),
    )
    off_max = _build_offline_extended110(df_max)
    for i in (249, 499, 748, 749):
        online = real_predictor.build_online_features(sc_max[i], hist_max[:i])
        _assert_feature_dict_matches_offline(online, off_max.iloc[i], fcols)
        p_online = real_predictor.predict(sc_max[i], hist_max[:i])
        assert p_online.history_count == i

    # Scenario 18: Independent second participant produces distinct history features & predictions
    df_u2, hist_u2, sc_u2 = _make_synthetic_participant_df(
        subj_id="u_two",
        condition="ByProb",
        n_games=2,
        trials_per_game=10,
        choice_fn=lambda s, o, g, t, fb: 0,
        payoff_fn=lambda s, o, g, t, fb, b: (-9.0, 9.0),
    )
    off_u2 = _build_offline_extended110(df_u2)
    _assert_feature_dict_matches_offline(
        real_predictor.build_online_features(sc_u2[15], hist_u2[:15]),
        off_u2.iloc[15],
        fcols,
    )
    p_u1 = real_predictor.predict(sc_bp[15], hist_bp[:15])
    p_u2 = real_predictor.predict(sc_u2[15], hist_u2[:15])
    assert p_u1.probability_b != p_u2.probability_b


# ---------------------------------------------------------------------------
# 3. Leakage perturbation tests & stateless predict-before-update
# ---------------------------------------------------------------------------


def test_current_and_future_perturbation_cannot_change_features(
    real_predictor: CPC18Predictor,
) -> None:
    df_orig, hist_orig, sc_orig = _make_synthetic_participant_df(
        subj_id="u_leak",
        condition="ByProb",
        n_games=2,
        trials_per_game=10,
        choice_fn=lambda s, o, g, t, fb: s % 2,
        payoff_fn=lambda s, o, g, t, fb, b: (2.0, -1.0),
    )
    # Perturb hidden-feedback outcomes in offline df and verify online + offline agree with zero leak
    df_mut = df_orig.copy()
    df_mut.loc[df_mut["Feedback"] == 0, "Payoff"] = 99999.0
    df_mut.loc[df_mut["Feedback"] == 0, "Forgone"] = -99999.0
    df_mut.loc[12:, "B"] = 1 - df_mut.loc[12:, "B"]
    df_mut.loc[12:, "Payoff"] = -77777.0

    off_orig = build_cpc18_combined_features(
        df_orig, mode="CONTEXT_PLUS_HISTORY"
    ).features
    off_mut = build_cpc18_combined_features(
        df_mut, mode="CONTEXT_PLUS_HISTORY"
    ).features
    pd.testing.assert_frame_equal(
        off_orig.iloc[:12].reset_index(drop=True),
        off_mut.iloc[:12].reset_index(drop=True),
        check_exact=True,
    )

    # Statelessness: predict() must NEVER mutate caller's history list
    history_slice = list(hist_orig[:12])
    before_len = len(history_slice)
    before_snap = [e.model_dump() for e in history_slice]
    _ = real_predictor.predict(sc_orig[12], history_slice)
    assert len(history_slice) == before_len
    assert [e.model_dump() for e in history_slice] == before_snap

    # Forbidden current post-decision fields must be rejected on pre-decision scenario
    sc_dict = sc_orig[0].model_dump()
    for bad_key in (
        "B",
        "Payoff",
        "Forgone",
        "RT",
        "actual_choice",
        "payoff",
        "response_time",
    ):
        bad = {**sc_dict, bad_key: 1}
        with pytest.raises(CPC18InvalidScenarioError, match="Forbidden post-decision"):
            real_predictor.predict(bad, None)


# ---------------------------------------------------------------------------
# 4. Strict input, chronology, feedback & isolation failure-injection tests
# ---------------------------------------------------------------------------


def test_input_validation_and_malformed_scenarios(
    real_predictor: CPC18Predictor,
) -> None:
    _, hist, sc = _make_synthetic_participant_df(
        subj_id="u_val",
        condition="ByProb",
        n_games=1,
        trials_per_game=6,
        choice_fn=lambda s, o, g, t, fb: 1,
        payoff_fn=lambda s, o, g, t, fb, b: (1.0, 0.0),
    )
    base = sc[0].model_dump(mode="json")

    # Empty scenario
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict({}, None)

    # Invalid probabilities & probability bounds
    bad_p = json.loads(json.dumps(base))
    bad_p["option_a"]["prob_high"] = 1.5
    with pytest.raises(CPC18UnsupportedLotteryError):
        real_predictor.predict(bad_p, None)

    bad_neg = json.loads(json.dumps(base))
    bad_neg["option_b"]["prob_high"] = -0.1
    with pytest.raises(CPC18UnsupportedLotteryError):
        real_predictor.predict(bad_neg, None)

    # Boolean numeric inputs rejected
    bad_bool = json.loads(json.dumps(base))
    bad_bool["option_a"]["high_payoff"] = True
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(bad_bool, None)

    bad_bool_int = json.loads(json.dumps(base))
    bad_bool_int["trial_position"] = True
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(bad_bool_int, None)

    # NaN and Infinity rejected
    for nonfin in (float("nan"), float("inf"), float("-inf")):
        bad_nf = {**base, "correlation": nonfin}
        with pytest.raises(CPC18InvalidScenarioError):
            real_predictor.predict(bad_nf, None)

    # Unknown lottery shape & mismatch lot_num
    bad_shape = json.loads(json.dumps(base))
    bad_shape["option_b"]["lot_shape"] = "UnknownSkew"
    with pytest.raises(CPC18UnsupportedLotteryError):
        real_predictor.predict(bad_shape, None)

    bad_lotnum = json.loads(json.dumps(base))
    bad_lotnum["option_b"]["lot_shape"] = "-"
    bad_lotnum["option_b"]["lot_num"] = 3
    with pytest.raises(CPC18UnsupportedLotteryError):
        real_predictor.predict(bad_lotnum, None)

    # Unsupported condition
    bad_cond = {**base, "condition": "RandomOrder"}
    with pytest.raises(CPC18UnsupportedConditionError):
        real_predictor.predict(bad_cond, None)

    # Naive timestamp rejected
    bad_ts = {**base, "timestamp": datetime(2026, 1, 1, 12, 0, 0)}
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(bad_ts, None)

    # History > max_history_length (749) rejected
    with pytest.raises(CPC18InvalidHistoryError, match="maximum supported bound"):
        real_predictor.predict(sc[0], hist * 150)

    # Batch size > max_batch_size rejected
    small_pred = CPC18Predictor.load(
        artifact_dir=REAL_ART_DIR,
        manifest_path=REAL_MANIFEST,
        max_batch_size=3,
    )
    try:
        with pytest.raises(CPC18ValidationError, match="max_batch_size"):
            small_pred.predict_many([(sc[0], None)] * 4)
    finally:
        small_pred.close()


def test_history_chronology_completeness_feedback_and_isolation(
    real_predictor: CPC18Predictor,
) -> None:
    _, hist, sc = _make_synthetic_participant_df(
        subj_id="u_hist",
        condition="ByProb",
        n_games=2,
        trials_per_game=6,
        choice_fn=lambda s, o, g, t, fb: s % 2,
        payoff_fn=lambda s, o, g, t, fb, b: (2.0, 0.0),
    )

    # Incomplete history when non-initial trial claims cold start
    with pytest.raises(CPC18IncompleteHistoryError):
        real_predictor.predict(sc[3], None)
    with pytest.raises(CPC18IncompleteHistoryError):
        real_predictor.predict(sc[6], None)

    # Gapped within-game history rejected (missing trial 2)
    with pytest.raises(CPC18IncompleteHistoryError):
        real_predictor.predict(sc[3], [hist[0], hist[2]])

    # Duplicate event_id & conflicting duplicate event_id
    with pytest.raises(CPC18InvalidHistoryError, match="Duplicate event_id"):
        real_predictor.predict(sc[2], [hist[0], hist[0]])

    conflict_ev = hist[0].model_copy(
        update={"selected_choice": "B" if hist[0].selected_choice == "A" else "A"}
    )
    with pytest.raises(
        CPC18InvalidHistoryError, match="Conflicting duplicate event_id"
    ):
        real_predictor.predict(sc[2], [hist[0], conflict_ev])

    # Unordered history rejected (must NOT silently sort)
    with pytest.raises(CPC18InvalidHistoryError):
        real_predictor.predict(sc[2], [hist[1], hist[0]])

    # Future observation in history rejected
    with pytest.raises(CPC18InvalidHistoryError, match="strictly before"):
        real_predictor.predict(sc[1], [hist[0], hist[2]])

    # Mixed user IDs & mixed sessions rejected
    other_user = hist[0].model_copy(update={"participant_id": "intruder"})
    with pytest.raises(CPC18InvalidHistoryError, match="cross-user"):
        real_predictor.predict(sc[1], [other_user])

    other_sess = hist[0].model_copy(update={"session_id": "other_sess"})
    with pytest.raises(CPC18InvalidHistoryError, match="cross-session"):
        real_predictor.predict(sc[1], [other_sess])

    # Hidden feedback exposure rejected (feedback_available=0 with non-None payoff/forgone)
    bad_fb_dict = hist[0].model_dump()
    bad_fb_dict["feedback_available"] = 0
    bad_fb_dict["displayed_payoff"] = 5.0
    with pytest.raises(CPC18FeedbackConsistencyError):
        real_predictor.predict(sc[1], [bad_fb_dict])

    # Missing displayed payoff when feedback_available=1 rejected
    bad_fb1 = hist[5].model_dump()
    bad_fb1["displayed_payoff"] = None
    with pytest.raises(CPC18FeedbackConsistencyError):
        real_predictor.predict(
            sc[6], [hist[0], hist[1], hist[2], hist[3], hist[4], bad_fb1]
        )


# ---------------------------------------------------------------------------
# 5. Artifact integrity, schema, weights, class mapping & output failure injection
# ---------------------------------------------------------------------------


def test_artifact_integrity_schema_weights_classes_and_outputs(tmp_path: Path) -> None:
    meta_real = json.loads((REAL_ART_DIR / "metadata.json").read_text(encoding="utf-8"))
    fcols = list(meta_real["feature_columns"])
    _, _, sc = _make_synthetic_participant_df(
        subj_id="u_art",
        condition="ByProb",
        n_games=1,
        trials_per_game=1,
        choice_fn=lambda *_: 0,
        payoff_fn=lambda *_: (0.0, 0.0),
    )

    # Valid synthetic fake ensemble works & handles reversed classes_ [1, 0] correctly!
    art_rev, man_rev = _create_fake_ensemble_artifact(
        tmp_path / "rev_cls",
        feature_cols=fcols,
        weights={"lightgbm": 0.5, "xgboost": 0.25, "catboost": 0.25},
        classes_map={"lightgbm": [1, 0], "xgboost": [0, 1], "catboost": [1, 0]},
    )
    p_rev = CPC18Predictor.load(
        artifact_dir=art_rev,
        manifest_path=man_rev,
        allowed_roots=[tmp_path / "rev_cls"],
    )
    try:
        res = p_rev.predict(sc[0], None)
        # 0.5*0.5 + 0.25*0.3 + 0.25*0.6 = 0.475
        assert math.isclose(res.probability_b, 0.475, abs_tol=1e-12)
        assert math.isclose(res.probability_a, 0.525, abs_tol=1e-12)
    finally:
        p_rev.close()

    # Missing artifact
    with pytest.raises(CPC18ArtifactError):
        CPC18Predictor.load(
            artifact_dir=tmp_path / "does_not_exist",
            manifest_path=man_rev,
            allowed_roots=[tmp_path],
        )

    # Checksum mismatch (tampered binary)
    art_tamper, man_tamper = _create_fake_ensemble_artifact(
        tmp_path / "tamper", feature_cols=fcols
    )
    with (art_tamper / "ensemble_model.joblib").open("ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor.load(
            artifact_dir=art_tamper,
            manifest_path=man_tamper,
            allowed_roots=[tmp_path / "tamper"],
        )

    # Wrong feature order
    swapped = list(fcols)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    art_ord, man_ord = _create_fake_ensemble_artifact(
        tmp_path / "order", feature_cols=swapped
    )
    with pytest.raises(SchemaCompatibilityError):
        CPC18Predictor.load(
            artifact_dir=art_ord,
            manifest_path=man_ord,
            allowed_roots=[tmp_path / "order"],
        )

    # Wrong member feature count
    art_nf, man_nf = _create_fake_ensemble_artifact(
        tmp_path / "nfeat", feature_cols=fcols, n_features_override=109
    )
    with pytest.raises(SchemaCompatibilityError):
        CPC18Predictor.load(
            artifact_dir=art_nf,
            manifest_path=man_nf,
            allowed_roots=[tmp_path / "nfeat"],
        )

    # Invalid ensemble weights (sum != 1.0 and negative)
    art_ws, man_ws = _create_fake_ensemble_artifact(
        tmp_path / "wsum",
        feature_cols=fcols,
        weights={"lightgbm": 0.5, "xgboost": 0.5, "catboost": 0.5},
    )
    with pytest.raises(SchemaCompatibilityError, match="sum"):
        CPC18Predictor.load(
            artifact_dir=art_ws,
            manifest_path=man_ws,
            allowed_roots=[tmp_path / "wsum"],
        )

    art_wn, man_wn = _create_fake_ensemble_artifact(
        tmp_path / "wneg",
        feature_cols=fcols,
        weights={"lightgbm": 0.7, "xgboost": -0.2, "catboost": 0.5},
    )
    with pytest.raises(SchemaCompatibilityError, match=">= 0"):
        CPC18Predictor.load(
            artifact_dir=art_wn,
            manifest_path=man_wn,
            allowed_roots=[tmp_path / "wneg"],
        )

    # Invalid class mapping
    art_cls, man_cls = _create_fake_ensemble_artifact(
        tmp_path / "badcls",
        feature_cols=fcols,
        classes_map={"lightgbm": [0, 2], "xgboost": [0, 1], "catboost": [0, 1]},
    )
    with pytest.raises(CPC18InvalidModelOutputError, match="classes_"):
        CPC18Predictor.load(
            artifact_dir=art_cls,
            manifest_path=man_cls,
            allowed_roots=[tmp_path / "badcls"],
        )

    # Invalid model outputs (NaN, Inf, out-of-range, wrong shape, empty)
    for bad_kind in ("nan", "inf", "out_of_range", "wrong_shape", "empty"):
        art_b, man_b = _create_fake_ensemble_artifact(
            tmp_path / f"bad_{bad_kind}",
            feature_cols=fcols,
            bad_probs={"lightgbm": bad_kind},
        )
        pb = CPC18Predictor.load(
            artifact_dir=art_b,
            manifest_path=man_b,
            allowed_roots=[tmp_path / f"bad_{bad_kind}"],
        )
        try:
            with pytest.raises(CPC18InvalidModelOutputError):
                pb.predict(sc[0], None)
        finally:
            pb.close()


# ---------------------------------------------------------------------------
# 6. Concurrency, independent users, release & reload
# ---------------------------------------------------------------------------


def test_concurrency_independence_and_release_reload(
    real_predictor: CPC18Predictor,
) -> None:
    _, hist_a, sc_a = _make_synthetic_participant_df(
        subj_id="u_conc_a",
        condition="ByProb",
        n_games=2,
        trials_per_game=10,
        choice_fn=lambda s, o, g, t, fb: 1,
        payoff_fn=lambda s, o, g, t, fb, b: (6.0, -2.0),
    )
    _, hist_b, sc_b = _make_synthetic_participant_df(
        subj_id="u_conc_b",
        condition="ByProb",
        n_games=2,
        trials_per_game=10,
        choice_fn=lambda s, o, g, t, fb: 0,
        payoff_fn=lambda s, o, g, t, fb, b: (-8.0, 4.0),
    )
    exp_a = real_predictor.predict(sc_a[15], hist_a[:15]).probability_b
    exp_b = real_predictor.predict(sc_b[15], hist_b[:15]).probability_b
    assert abs(exp_a - exp_b) > 1e-6

    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def _worker(idx: int) -> None:
        try:
            barrier.wait(timeout=10.0)
            for _ in range(15):
                if idx % 2 == 0:
                    r = real_predictor.predict(sc_a[15], hist_a[:15])
                    assert math.isclose(r.probability_b, exp_a, abs_tol=1e-12)
                else:
                    r = real_predictor.predict(sc_b[15], hist_b[:15])
                    assert math.isclose(r.probability_b, exp_b, abs_tol=1e-12)
        except Exception as exc:  # noqa: BLE001  # Collect worker thread failures for main-thread assertion
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
    assert not errors, f"Concurrency errors: {errors}"

    # Batch independence matches single predictions
    batch_res = real_predictor.predict_many(
        [(sc_a[15], hist_a[:15]), (sc_b[15], hist_b[:15]), (sc_a[0], None)]
    )
    assert math.isclose(batch_res[0].probability_b, exp_a, abs_tol=1e-12)
    assert math.isclose(batch_res[1].probability_b, exp_b, abs_tol=1e-12)
    assert batch_res[2].cold_start is True

    # Release and reload works cleanly
    p2 = CPC18Predictor.load(artifact_dir=REAL_ART_DIR, manifest_path=REAL_MANIFEST)
    assert p2.is_ready()
    p2.close()
    assert not p2.is_ready()
    p2.close()  # idempotent
    with pytest.raises(CPC18ArtifactError, match="closed"):
        p2.predict(sc_a[0], None)

    p3 = CPC18Predictor.load(artifact_dir=REAL_ART_DIR, manifest_path=REAL_MANIFEST)
    try:
        assert math.isclose(
            p3.predict(sc_a[15], hist_a[:15]).probability_b, exp_a, abs_tol=1e-12
        )
    finally:
        p3.close()


# ---------------------------------------------------------------------------
# 7. Phase 01.4.1 — Historical alignment regression, independent ref,
#    model_copy bypass hardening, cache invalidation, multilingual invariance
#    & V1 commercial eligibility block
# ---------------------------------------------------------------------------


def test_historical_groupby_misalignment_regression_and_independent_ref() -> None:
    """Demonstrably catches the historical pandas groupby().expanding().reset_index(drop=True) bug."""
    # Two users with reversed GameID encounter orders AND interleaved ByFB phases
    rows: list[dict[str, Any]] = []
    specs = [
        ("u1", "ByProb", [(1, 10), (2, 20)]),
        ("u2", "ByProb", [(1, 20), (2, 10)]),
        ("u3", "ByFB", [(1, 10), (2, 20)]),
    ]
    for subj, cond, pairs in specs:
        for order, gid in pairs:
            for tr in range(1, 7):
                fb = 0 if tr <= 3 else 1
                b_val = (
                    1
                    if (gid == 10 and subj != "u2") or (gid == 20 and subj == "u2")
                    else 0
                )
                pay = 10.0 if b_val == 1 else -4.0
                rows.append(
                    {
                        "SubjID": subj,
                        "GameID": gid,
                        "Set": 6,
                        "Condition": cond,
                        "Order": order,
                        "Trial": tr,
                        "block": 1 if tr <= 3 else 2,
                        "Feedback": fb,
                        "Amb": 0,
                        "Corr": 0.0,
                        "Ha": 4.0,
                        "pHa": 1.0,
                        "La": 4.0,
                        "LotShapeA": "-",
                        "LotNumA": 1,
                        "Hb": 10.0,
                        "pHb": 0.5,
                        "Lb": -2.0,
                        "LotShapeB": "-",
                        "LotNumB": 1,
                        "B": b_val,
                        "Payoff": pay,
                        "Forgone": 0.0,
                    }
                )
    df = pd.DataFrame(rows)
    ordered = assign_chronology(df)

    # Confirm the HISTORICAL buggy pattern DOES fail alignment (demonstrates real regression!)
    tmp = ordered[["SubjID", "GameID"]].copy()
    tmp["_prev_b"] = (
        ordered.groupby(["SubjID", "GameID"], sort=False)["B"]
        .shift(1)
        .astype(np.float64)
    )
    old_buggy = (
        tmp.groupby(["SubjID", "GameID"], sort=False)["_prev_b"]
        .expanding(min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .to_numpy(dtype=np.float64)
    )

    # Pure chronological Python reference (zero production rolling/expanding functions!)
    ref_hb: list[float] = []
    ref_hp: list[float] = []
    ref_sw: list[float] = []
    ref_r3: list[float] = []
    state: dict[tuple[str, int], dict[str, list[float]]] = {}
    for _, r in ordered.iterrows():
        key = (str(r["SubjID"]), int(r["GameID"]))
        st = state.setdefault(key, {"b": [], "p": [], "sw": []})
        ref_hb.append(float(np.mean(st["b"])) if st["b"] else float("nan"))
        vp = [x for x in st["p"] if math.isfinite(x)]
        ref_hp.append(float(np.mean(vp)) if vp else float("nan"))
        ref_sw.append(float(np.mean(st["sw"])) if st["sw"] else float("nan"))
        ref_r3.append(float(np.mean(st["b"][-3:])) if st["b"] else float("nan"))

        bv = float(r["B"])
        pv = float(r["Payoff"]) if int(r["Feedback"]) == 1 else float("nan")
        if st["b"]:
            st["sw"].append(1.0 if bv != st["b"][-1] else 0.0)
        st["b"].append(bv)
        st["p"].append(pv)

    # Historical buggy output demonstrably disagrees with independent chronological reference
    assert not np.allclose(old_buggy, np.array(ref_hb), equal_nan=True, atol=1e-6)

    # Fixed production implementation matches independent reference bit-for-bit!
    fixed = build_cpc18_temporal_features(df).features
    assert np.allclose(
        fixed["hist_choice_b_rate_game"].to_numpy(),
        np.array(ref_hb),
        equal_nan=True,
        atol=1e-12,
    )
    assert np.allclose(
        fixed["hist_displayed_payoff_mean_game"].to_numpy(),
        np.array(ref_hp),
        equal_nan=True,
        atol=1e-12,
    )
    assert np.allclose(
        fixed["hist_choice_switch_rate_game"].to_numpy(),
        np.array(ref_sw),
        equal_nan=True,
        atol=1e-12,
    )
    assert np.allclose(
        fixed["roll3_choice_b_rate_game"].to_numpy(),
        np.array(ref_r3),
        equal_nan=True,
        atol=1e-12,
    )


def test_model_copy_bypass_rejected_by_predictor(
    real_predictor: CPC18Predictor,
) -> None:
    """Pydantic v2 model_copy(update=...) skips validators; predict() MUST re-validate."""
    _, hist, sc = _make_synthetic_participant_df(
        subj_id="u_bypass",
        condition="ByProb",
        n_games=1,
        trials_per_game=6,
        choice_fn=lambda *_: 1,
        payoff_fn=lambda *_: (2.0, 0.0),
    )

    # Bypassed root fields on CPC18Scenario
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(sc[0].model_copy(update={"trial_position": -5}), None)
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(
            sc[0].model_copy(update={"experimental_block": 99}), None
        )
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(sc[0].model_copy(update={"feedback_available": 2}), None)
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(
            sc[0].model_copy(update={"timestamp": datetime(2026, 1, 1, 12, 0, 0)}), None
        )

    # Bypassed nested option fields
    bad_opt = sc[0].option_a.model_copy(update={"prob_high": 1.8})
    with pytest.raises(CPC18UnsupportedLotteryError):
        real_predictor.predict(sc[0].model_copy(update={"option_a": bad_opt}), None)

    bad_bool_opt = sc[0].option_b.model_copy(update={"high_payoff": True})
    with pytest.raises(CPC18InvalidScenarioError):
        real_predictor.predict(
            sc[0].model_copy(update={"option_b": bad_bool_opt}), None
        )

    # Bypassed historical feedback consistency
    bad_hist = hist[0].model_copy(update={"displayed_payoff": 100.0})
    with pytest.raises(CPC18FeedbackConsistencyError):
        real_predictor.predict(sc[1], [bad_hist])


def test_semantic_cache_invalidation_rejects_v1_and_mismatches() -> None:
    from src.features.cpc18_combined import (
        TEMPORAL_IMPL_VERSION,
        compute_semantic_feature_identity,
        validate_cache_compatibility,
    )

    meta_real = json.loads((REAL_ART_DIR / "metadata.json").read_text(encoding="utf-8"))
    fcols = list(meta_real["feature_columns"])
    expected = compute_semantic_feature_identity(
        feature_columns=fcols,
        dataset_sha256="abc123",
        partition_manifest_sha256="def456",
    )

    # Exact valid match accepted
    ok, reasons = validate_cache_compatibility(dict(expected), expected)
    assert ok and reasons == []

    # Historical V1 cache missing semantic fields rejected
    ok_v1, r_v1 = validate_cache_compatibility(
        {"schema_version": "cpc18_combined_v1.0.0", "raw_sha256": "abc123"}, expected
    )
    assert not ok_v1 and len(r_v1) >= 3

    # Missing/corrupted metadata rejected
    ok_none, _ = validate_cache_compatibility(None, expected)
    assert not ok_none

    # Wrong temporal impl version rejected
    bad_impl = {**expected, "temporal_impl_version": "cpc18_temporal_v1.0.0_buggy"}
    ok_impl, r_impl = validate_cache_compatibility(bad_impl, expected)
    assert not ok_impl and any("temporal_impl_version" in x for x in r_impl)
    assert "reindexed" in TEMPORAL_IMPL_VERSION

    # Wrong ordered feature list / window / prior rejected
    swapped = list(fcols)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    ok_ord, _ = validate_cache_compatibility(
        {**expected, "ordered_feature_columns": swapped}, expected
    )
    assert not ok_ord
    ok_win, _ = validate_cache_compatibility(
        {**expected, "history_windows": [3, 5, 10]}, expected
    )
    assert not ok_win
    ok_prior, _ = validate_cache_compatibility(
        {**expected, "beta_prior": {"alpha": 2.0, "beta": 1.0}}, expected
    )
    assert not ok_prior


def test_multilingual_invariance_and_display_order_decoupling(
    real_predictor: CPC18Predictor,
) -> None:
    """Predictions and all 110 features MUST be invariant across en/hi/gu/Hinglish/Gujlish & display order."""
    from src.inference.localization import get_localized_error_message

    _, hist, sc = _make_synthetic_participant_df(
        subj_id="u_ml",
        condition="ByProb",
        n_games=2,
        trials_per_game=8,
        choice_fn=lambda s, o, g, t, fb: s % 2,
        payoff_fn=lambda s, o, g, t, fb, b: (5.0 if b else 2.0, -1.0),
    )
    base_feats = real_predictor.build_online_features(sc[10], hist[:10])
    base_res = real_predictor.predict(sc[10], hist[:10], presentation_locale="en")

    locales_and_labels = [
        (
            "en",
            "Option A — Guaranteed 500 points",
            "Option B — Uncertain outcome",
            "AB",
        ),
        ("hi", "विकल्प A — निश्चित 500 अंक।", "विकल्प B — अनिश्चित परिणाम।", "BA"),
        ("gu", "વિકલ્પ A — ખાતરીપૂર્વક 500 પોઇન્ટ.", "વિકલ્પ B — અનિશ્ચિત પરિણામ.", "AB"),
        ("hi-Latn", "Vikalp A — pakka 500 points", "Vikalp B — risky chance", "BA"),
        (
            "gu-Latn",
            "Vikalp A — pakka 500 points",
            "Vikalp B — jokhim bharo chance",
            "BA",
        ),
    ]
    for loc, lbl_a, lbl_b, disp_order in locales_and_labels:
        sc_loc = sc[10].model_copy(
            update={
                "option_a": sc[10].option_a.model_copy(update={"display_label": lbl_a}),
                "option_b": sc[10].option_b.model_copy(update={"display_label": lbl_b}),
                "presentation_order": disp_order,
            }
        )
        feats_loc = real_predictor.build_online_features(sc_loc, hist[:10])
        for k in real_predictor.feature_columns:
            a, b = base_feats[k], feats_loc[k]
            assert (math.isnan(a) and math.isnan(b)) or (a == b)

        res_loc = real_predictor.predict(sc_loc, hist[:10], presentation_locale=loc)
        assert math.isclose(
            res_loc.probability_b, base_res.probability_b, abs_tol=1e-12
        )
        assert math.isclose(
            res_loc.probability_a, base_res.probability_a, abs_tol=1e-12
        )
        assert res_loc.predicted_choice == base_res.predicted_choice
        assert res_loc.history_count == base_res.history_count
        assert res_loc.effective_locale == loc
        assert res_loc.locale_fallback_used is False
        # Unicode round-trip JSON serialization
        decoded = json.loads(res_loc.model_dump_json())
        assert decoded["summary_text"] == res_loc.summary_text
        assert decoded["predicted_choice"] == base_res.predicted_choice
        assert len(decoded["limitations"]) == 4

    # Unsupported mixed/unknown locale falls back explicitly to English without altering numbers
    res_fb = real_predictor.predict(sc[10], hist[:10], presentation_locale="xx-MIXED")
    assert res_fb.presentation_locale == "xx-MIXED"
    assert res_fb.effective_locale == "en"
    assert res_fb.locale_fallback_used is True
    assert math.isclose(res_fb.probability_b, base_res.probability_b, abs_tol=1e-12)

    # Error message localization uses stable code
    assert get_localized_error_message(
        "INCOMPLETE_HISTORY", "hi"
    ) != get_localized_error_message("INCOMPLETE_HISTORY", "en")


def test_v1_commercial_eligibility_blocked_despite_valid_sha(
    real_predictor: CPC18Predictor,
) -> None:
    from src.models.registry import LocalModelRegistry, evaluate_deployment_eligibility

    meta = real_predictor.get_metadata()
    assert (
        meta["semantic_feature_validity"]
        == "INVALIDATED_HISTORICAL_GROUPBY_MISALIGNMENT"
    )
    assert meta["commercial_eligible"] is False
    assert meta["research_only"] is True
    assert "future leakage" in str(meta["commercial_block_reason"]).lower()

    manifest = LocalModelRegistry.load_release_manifest(REAL_MANIFEST)
    v1_entry = next(m for m in manifest["models"] if m["model_id"] == DEFAULT_MODEL_ID)
    elig = evaluate_deployment_eligibility(v1_entry)
    assert elig["research_eligible"] is True
    assert elig["development_eligible"] is False
    assert elig["commercial_eligible"] is False
    assert elig["commercial_block_reason"] is not None

    # Even if status were falsely promoted to ACTIVE, semantic invalidation MUST block commercial use!
    fake_active = {
        **v1_entry,
        "deployment_status": "ACTIVE",
        "commercial_eligible": True,
    }
    elig_forced = evaluate_deployment_eligibility(fake_active)
    assert elig_forced["commercial_eligible"] is False


# ---------------------------------------------------------------------------
# Phase 01.4.6 — Artifact security, calibrator SHA-256 enforcement & shared
# Platt logit numerical boundary / failure-injection / concurrency tests
# ---------------------------------------------------------------------------


class _DummyBinaryMember:
    """Module-level picklable constant-probability binary estimator (zero fitting)."""

    def __init__(self, p: float, n_features: int) -> None:
        self.classes_ = np.array([0, 1])
        self._p = float(p)
        self.n_features_in_ = int(n_features)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        return np.column_stack([np.full(n, 1.0 - self._p), np.full(n, self._p)])


class _DummyPlattCal:
    """Module-level picklable Platt calibrator mock (zero fitting)."""

    def __init__(
        self,
        coef: float = 1.04566172,
        intercept: float = 0.00716247,
        classes: list[int] | None = None,
        n_features_in: int = 1,
    ) -> None:
        self.classes_ = np.array([0, 1] if classes is None else classes)
        self.coef_ = np.array([[float(coef)]], dtype=np.float64)
        self.intercept_ = np.array([float(intercept)], dtype=np.float64)
        self.n_features_in_ = int(n_features_in)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self.coef_[0, 0] * X[:, 0] + self.intercept_[0]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -700.0, 700.0)))
        return np.column_stack([1.0 - p, p])


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _build_temp_v2_bundle(
    tmp_path: Path,
    *,
    cal_obj: Any = None,
    embedded_cal: Any = None,
    cal_filename: str = "calibrator.joblib",
    cal_bytes_override: bytes | None = None,
    cal_sha_override: str | None = None,
    omit_cal_sha: bool = False,
) -> tuple[Path, Path, str, str]:
    import joblib

    meta_src = json.loads(
        (ML_ROOT / "artifacts" / "cpc18_individual" / "v2" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    fcols = list(meta_src["feature_columns"])
    n_f = len(fcols)
    art_dir = tmp_path / "art"
    art_dir.mkdir(parents=True, exist_ok=True)

    cal = _DummyPlattCal() if cal_obj is None else cal_obj
    bundle: dict[str, Any] = {
        "type": "weighted_ensemble",
        "members": {
            "lightgbm": _DummyBinaryMember(0.6, n_f),
            "xgboost": _DummyBinaryMember(0.5, n_f),
            "catboost": _DummyBinaryMember(0.4, n_f),
        },
        "weights": {"lightgbm": 0.4, "xgboost": 0.3, "catboost": 0.3},
    }
    if embedded_cal is not None:
        bundle["calibrator"] = embedded_cal
    mpath = art_dir / "ensemble_model.joblib"
    joblib.dump(bundle, mpath)
    m_bytes = mpath.read_bytes()
    m_sha = _sha256_bytes(m_bytes)

    cpath = art_dir / cal_filename
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if cal_bytes_override is not None:
        cpath.write_bytes(cal_bytes_override)
    else:
        joblib.dump(cal, cpath)
    c_bytes = cpath.read_bytes() if cpath.exists() else b""
    c_sha = _sha256_bytes(c_bytes) if c_bytes else ""

    meta = {
        "model_id": "test_v2_hardened",
        "model_version": "2.0.0",
        "model_filename": "ensemble_model.joblib",
        "model_sha256": m_sha,
        "model_size_bytes": len(m_bytes),
        "feature_schema_version": "cpc18_combined_v1.0.0",
        "feature_columns": fcols,
        "n_features": n_f,
        "calibration_method": "platt",
        "calibrator_filename": cal_filename,
        "decision_threshold": 0.48,
    }
    if not omit_cal_sha:
        meta["calibrator_sha256"] = (
            cal_sha_override if cal_sha_override is not None else c_sha
        )
    (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": "1.0.0",
                "active_model_id": "test_v2_hardened",
                "models": [
                    {
                        "model_id": "test_v2_hardened",
                        "model_version": "2.0.0",
                        "artifact_path": str(mpath),
                        "artifact_checksum": m_sha,
                        "artifact_size_bytes": len(m_bytes),
                        "calibrator_checksum": c_sha,
                        "calibrator_size_bytes": len(c_bytes),
                        "deployment_status": "CANDIDATE",
                        "semantic_feature_validity": "VALIDATED",
                        "commercial_eligible": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return art_dir, manifest_path, m_sha, c_sha


def test_shared_calibration_math_numerical_boundaries_and_invalid_inputs() -> None:
    from src.utils.calibration_math import (
        DEFAULT_PLATT_EPS,
        apply_platt_logit,
        prob_to_logit,
        stable_sigmoid,
        validate_probabilities_strict,
    )
    from training.cpc18_v2_pipeline import _apply_calibrator, _prob_to_logit

    assert DEFAULT_PLATT_EPS == 1e-12
    coef, intercept = 1.04566172, 0.00716247
    grid = np.array(
        [
            0.0,
            1e-15,
            1e-12,
            1e-10,
            1e-8,
            1e-7,
            0.0001,
            0.01,
            0.10,
            0.25,
            0.49,
            0.50,
            0.51,
            0.75,
            0.90,
            0.99,
            0.9999,
            1.0 - 1e-7,
            1.0 - 1e-10,
            1.0 - 1e-12,
            1.0,
        ],
        dtype=np.float64,
    )
    # Independent pure-float64 reference
    p_safe = np.clip(grid, 1e-12, 1.0 - 1e-12)
    z_ref = coef * (np.log(p_safe) - np.log1p(-p_safe)) + intercept
    y_ref = 1.0 / (1.0 + np.exp(-z_ref))

    y_shared = apply_platt_logit(grid, coef=coef, intercept=intercept)
    assert np.all(np.isfinite(y_shared))
    assert np.all((y_shared >= 0.0) & (y_shared <= 1.0))
    assert float(np.max(np.abs(y_shared - y_ref))) <= 1e-15
    # Monotonic non-decreasing for positive Platt coefficient
    assert np.all(np.diff(y_shared) >= 0.0)
    # Training _prob_to_logit & _apply_calibrator match shared utility exactly
    cal_mock = _DummyPlattCal(coef=coef, intercept=intercept)
    assert np.allclose(prob_to_logit(grid), _prob_to_logit(grid), atol=1e-15, rtol=0.0)
    assert np.allclose(
        y_shared, _apply_calibrator("platt", cal_mock, grid), atol=1e-15, rtol=0.0
    )
    # Scalar vs batch consistency + float32 input support
    for i, val in enumerate(grid):
        ys = float(apply_platt_logit([val], coef=coef, intercept=intercept)[0])
        assert math.isclose(ys, float(y_shared[i]), abs_tol=1e-15)
    y_f32 = apply_platt_logit(
        np.array([0.1, 0.5, 0.9], dtype=np.float32), coef=coef, intercept=intercept
    )
    assert y_f32.dtype == np.float64 and np.all(np.isfinite(y_f32))
    # Stable sigmoid handles extreme magnitudes without overflow
    assert math.isclose(float(stable_sigmoid([-1000.0])[0]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(stable_sigmoid([1000.0])[0]), 1.0, abs_tol=1e-15)

    # Invalid inputs rejected strictly BEFORE clipping
    for bad in (
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([-np.inf]),
        np.array([-0.01]),
        np.array([1.01]),
        np.array([True, False]),
        np.array([], dtype=np.float64),
        np.array([[0.5, 0.5]]),
    ):
        with pytest.raises(ValueError):
            validate_probabilities_strict(bad)


def test_calibrator_failure_injection_and_pre_deserialization_spy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import joblib

    from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError

    # 1. Modified calibrator bytes (spy confirms joblib.load NOT called for calibrator!)
    art1, man1, _m1, c1 = _build_temp_v2_bundle(tmp_path / "c1")
    (art1 / "calibrator.joblib").write_bytes(
        (art1 / "calibrator.joblib").read_bytes() + b"X"
    )
    orig_load = joblib.load
    load_calls: list[str] = []

    def _spy_load(obj: Any, *args: Any, **kwargs: Any) -> Any:
        load_calls.append(type(obj).__name__)
        return orig_load(obj, *args, **kwargs)

    monkeypatch.setattr(joblib, "load", _spy_load)
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art1,
            model_id="test_v2_hardened",
            manifest_path=man1,
            trusted_calibrator_checksum=c1,
            allowed_roots=(tmp_path,),
        )
    # Only the verified ensemble BytesIO loaded; corrupted calibrator NEVER deserialized!
    assert len(load_calls) == 1
    monkeypatch.setattr(joblib, "load", orig_load)

    # 2. Truncated calibrator
    art2, man2, _m2, c2 = _build_temp_v2_bundle(tmp_path / "c2")
    raw2 = (art2 / "calibrator.joblib").read_bytes()
    (art2 / "calibrator.joblib").write_bytes(raw2[: max(1, len(raw2) // 2)])
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art2,
            model_id="test_v2_hardened",
            manifest_path=man2,
            trusted_calibrator_checksum=c2,
            allowed_roots=(tmp_path,),
        )

    # 3. Empty calibrator
    art3, man3, _m3, _c3 = _build_temp_v2_bundle(
        tmp_path / "c3", cal_bytes_override=b""
    )
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art3,
            model_id="test_v2_hardened",
            manifest_path=man3,
            allowed_roots=(tmp_path,),
        )

    # 4. Missing calibrator file
    art4, man4, _m4, c4 = _build_temp_v2_bundle(tmp_path / "c4")
    (art4 / "calibrator.joblib").unlink()
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art4,
            model_id="test_v2_hardened",
            manifest_path=man4,
            trusted_calibrator_checksum=c4,
            allowed_roots=(tmp_path,),
        )

    # 5. Missing calibrator checksum
    art5, man5, _m5, _c5 = _build_temp_v2_bundle(tmp_path / "c5", omit_cal_sha=True)
    m5_data = json.loads(man5.read_text(encoding="utf-8"))
    m5_data["models"][0].pop("calibrator_checksum", None)
    man5.write_text(json.dumps(m5_data), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art5,
            model_id="test_v2_hardened",
            manifest_path=man5,
            allowed_roots=(tmp_path,),
        )

    # 6. Malformed checksum format (uppercase / short)
    art6, man6, _m6, _c6 = _build_temp_v2_bundle(
        tmp_path / "c6", cal_sha_override="NOT_A_SHA256"
    )
    with pytest.raises(ArtifactIntegrityError):
        CPC18Predictor(
            art6,
            model_id="test_v2_hardened",
            manifest_path=man6,
            trusted_calibrator_checksum="NOT_A_SHA256",
            allowed_roots=(tmp_path,),
        )

    # 7. Path traversal calibrator filename
    art7, man7, _m7, _c7 = _build_temp_v2_bundle(tmp_path / "c7")
    meta7 = json.loads((art7 / "metadata.json").read_text(encoding="utf-8"))
    meta7["calibrator_filename"] = "../calibrator.joblib"
    (art7 / "metadata.json").write_text(json.dumps(meta7), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="traversal"):
        CPC18Predictor(
            art7,
            model_id="test_v2_hardened",
            manifest_path=man7,
            allowed_roots=(tmp_path,),
        )

    # 8. Unauthorized file extension
    art8, man8, _m8, _c8 = _build_temp_v2_bundle(
        tmp_path / "c8", cal_filename="calibrator.pkl"
    )
    with pytest.raises(ArtifactIntegrityError, match="extension"):
        CPC18Predictor(
            art8,
            model_id="test_v2_hardened",
            manifest_path=man8,
            allowed_roots=(tmp_path,),
        )

    # 9. Modified artifact AND modified adjacent metadata with unchanged trusted hash
    art9, man9, _m9, c9 = _build_temp_v2_bundle(tmp_path / "c9")
    bad_cal = _DummyPlattCal(coef=2.5, intercept=-0.5)
    joblib.dump(bad_cal, art9 / "calibrator.joblib")
    new_sha = _sha256_bytes((art9 / "calibrator.joblib").read_bytes())
    meta9 = json.loads((art9 / "metadata.json").read_text(encoding="utf-8"))
    meta9["calibrator_sha256"] = new_sha  # attacker updates adjacent metadata
    (art9 / "metadata.json").write_text(json.dumps(meta9), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="disagrees"):
        CPC18Predictor(
            art9,
            model_id="test_v2_hardened",
            manifest_path=man9,
            trusted_calibrator_checksum=c9,
            allowed_roots=(tmp_path,),
        )

    # 10. Swapped / disagreeing sidecar vs embedded calibrator
    art10, man10, _m10, _c10 = _build_temp_v2_bundle(
        tmp_path / "c10",
        cal_obj=_DummyPlattCal(coef=1.05, intercept=0.01),
        embedded_cal=_DummyPlattCal(coef=1.99, intercept=-0.20),
    )
    with pytest.raises(SchemaCompatibilityError, match="disagree"):
        CPC18Predictor(
            art10,
            model_id="test_v2_hardened",
            manifest_path=man10,
            allowed_roots=(tmp_path,),
        )

    # 11. Wrong class orientation
    art11, man11, _m11, _c11 = _build_temp_v2_bundle(
        tmp_path / "c11",
        cal_obj=_DummyPlattCal(classes=[1, 0]),
    )
    with pytest.raises(SchemaCompatibilityError, match="classes_"):
        CPC18Predictor(
            art11,
            model_id="test_v2_hardened",
            manifest_path=man11,
            allowed_roots=(tmp_path,),
        )

    # 12. Wrong feature shape
    art12, man12, _m12, _c12 = _build_temp_v2_bundle(
        tmp_path / "c12",
        cal_obj=_DummyPlattCal(n_features_in=3),
    )
    with pytest.raises(SchemaCompatibilityError, match="1 feature"):
        CPC18Predictor(
            art12,
            model_id="test_v2_hardened",
            manifest_path=man12,
            allowed_roots=(tmp_path,),
        )

    # 13. Double calibration attempt rejected
    art13, man13, _m13, _c13 = _build_temp_v2_bundle(
        tmp_path / "c13",
        cal_obj=_DummyPlattCal(),
        embedded_cal=_DummyPlattCal(),
    )
    pred13 = CPC18Predictor(
        art13,
        model_id="test_v2_hardened",
        manifest_path=man13,
        allowed_roots=(tmp_path,),
    )
    assert pred13._load_count == 1
    with pytest.raises(CPC18InvalidModelOutputError, match="Double calibration"):
        pred13._apply_calibration(np.array([0.5]), already_calibrated=True)
    # 14. Public error message must NOT leak full tmp_path directory path
    try:
        CPC18Predictor(
            art1,
            model_id="test_v2_hardened",
            manifest_path=man1,
            trusted_calibrator_checksum=c1,
            allowed_roots=(tmp_path,),
        )
    except ArtifactIntegrityError as exc:
        assert str(tmp_path) not in str(exc)
    pred13.close()


def test_real_v2_hardened_load_with_trusted_calibrator_and_concurrency() -> None:
    from concurrent.futures import ThreadPoolExecutor

    v2_dir = ML_ROOT / "artifacts" / "cpc18_individual" / "v2"
    trusted_cal_sha = "520e31763f268a99404df08056a5b00d9d3d1e676c35e7abdf9e390d013d3fd8"
    pred = CPC18Predictor(
        v2_dir,
        model_id="cpc18_individual_v2_candidate",
        verify_checksums=False,
        trusted_calibrator_checksum=trusted_cal_sha,
        allow_research_only=True,
        max_threads=1,
    )
    try:
        assert pred._load_count == 1
        assert pred._platt_eps == 1e-12
        oa = CPC18OptionSpec(
            high_payoff=10.0, prob_high=1.0, low_payoff=10.0, lot_shape="-", lot_num=1
        )
        ob = CPC18OptionSpec(
            high_payoff=20.0, prob_high=0.5, low_payoff=0.0, lot_shape="-", lot_num=1
        )
        sc = CPC18Scenario(
            participant_id="u_conc",
            session_id="s_conc",
            game_id=1,
            condition="ByProb",
            game_order=1,
            trial_position=1,
            experimental_block=1,
            feedback_available=0,
            ambiguity=0,
            correlation=0.0,
            option_a=oa,
            option_b=ob,
        )
        with ThreadPoolExecutor(max_workers=4) as ex:
            vals = list(ex.map(lambda _: pred.predict(sc, []).probability_b, range(40)))
        assert len({round(v, 15) for v in vals}) == 1
        assert pred._load_count == 1
    finally:
        pred.close()


# ---------------------------------------------------------------------------
# Phase 01.4.7 — Cold-start, uncertainty, domain & selective prediction tests
# ---------------------------------------------------------------------------


def test_uncertainty_math_boundaries_symmetry_and_disagreement() -> None:
    from src.inference.uncertainty_policy import (
        SelectivePredictionPolicyConfig,
        classify_history_stage,
        compute_normalized_binary_entropy,
        compute_uncertainty_metrics,
        compute_weighted_ensemble_disagreement,
        evaluate_selective_prediction_policy,
    )

    grid = [
        0.0,
        0.01,
        0.10,
        0.20,
        0.30,
        0.47,
        0.48,
        0.49,
        0.50,
        0.51,
        0.70,
        0.80,
        0.90,
        0.95,
        0.99,
        1.0,
    ]
    for p in grid:
        u = compute_uncertainty_metrics(p)
        assert (
            math.isfinite(u.normalized_entropy) and 0.0 <= u.normalized_entropy <= 1.0
        )
        assert math.isclose(
            u.normalized_entropy,
            compute_normalized_binary_entropy(1.0 - p),
            abs_tol=1e-12,
        )
        assert math.isclose(u.probability_a + u.probability_b, 1.0, abs_tol=1e-12)
        assert math.isclose(
            u.probability_margin, abs(u.probability_a - u.probability_b), abs_tol=1e-12
        )
        assert u.ensemble_disagreement is None

    assert compute_normalized_binary_entropy(0.5) == 1.0
    assert compute_normalized_binary_entropy(0.0) == 0.0
    assert compute_normalized_binary_entropy(1.0) == 0.0

    # Threshold 0.48 vs argmax 0.50 explicit separation!
    res_49 = evaluate_selective_prediction_policy(
        calibrated_probability_b=0.49,
        decision_threshold=0.48,
        evidence=None,
        config=SelectivePredictionPolicyConfig(),
    )
    assert res_49.most_probable_choice == "A"
    assert res_49.threshold_selected_choice == "B"
    assert math.isclose(res_49.selected_choice_probability or 0.0, 0.49, abs_tol=1e-12)
    assert math.isclose(res_49.maximum_class_probability or 0.0, 0.51, abs_tol=1e-12)
    assert "THRESHOLD_DIFFERS_FROM_ARGMAX" in res_49.reason_codes

    # Exact threshold equality (0.48 >= 0.48 -> B)
    res_48 = evaluate_selective_prediction_policy(
        calibrated_probability_b=0.48,
        decision_threshold=0.48,
        evidence=None,
    )
    assert res_48.threshold_selected_choice == "B"
    assert math.isclose(res_48.selected_choice_probability or 0.0, 0.48, abs_tol=1e-12)

    # Identical vs strongly disagreeing ensemble members
    w = {"lightgbm": 0.4, "xgboost": 0.3, "catboost": 0.3}
    assert (
        compute_weighted_ensemble_disagreement(
            {"lightgbm": 0.7, "xgboost": 0.7, "catboost": 0.7}, w
        )
        == 0.0
    )
    d_high = compute_weighted_ensemble_disagreement(
        {"lightgbm": 0.1, "xgboost": 0.9, "catboost": 0.5}, w
    )
    assert d_high is not None and d_high > 0.30
    assert compute_weighted_ensemble_disagreement(None, w) is None

    # Exact descriptive history stage boundaries
    for cnt, exp_stage in (
        (0, "NEW_USER"),
        (1, "EARLY_HISTORY"),
        (4, "EARLY_HISTORY"),
        (5, "DEVELOPING_HISTORY"),
        (24, "DEVELOPING_HISTORY"),
        (25, "ESTABLISHING_HISTORY"),
        (99, "ESTABLISHING_HISTORY"),
        (100, "ESTABLISHED_HISTORY"),
    ):
        assert classify_history_stage(cnt) == exp_stage


def test_selective_policy_precedence_domains_locales_and_predictor_integration() -> (
    None
):
    from concurrent.futures import ThreadPoolExecutor

    from src.inference.localization import (
        SUPPORTED_LOCALES,
        get_localized_policy_explanation,
    )
    from src.inference.uncertainty_policy import (
        UNSUPPORTED_REAL_WORLD_DOMAINS,
        SelectivePredictionPolicyConfig,
    )

    # All 5 supported locales return non-empty templates for all statuses + honest fallback
    for loc in SUPPORTED_LOCALES:
        for st in (
            "PREDICTION_AVAILABLE",
            "INSUFFICIENT_HISTORY",
            "UNCERTAIN_PREFERENCE",
            "INSUFFICIENT_EVIDENCE",
            "UNSUPPORTED_CONTEXT",
            "MODEL_UNAVAILABLE",
            "INVALID_INPUT",
        ):
            txt, eff, fb, _ts = get_localized_policy_explanation(st, loc)
            assert txt.strip() and eff == loc and fb is False
    txt_fb, eff_fb, fb_used, _ = get_localized_policy_explanation(
        "INSUFFICIENT_HISTORY", "xx-UNKNOWN"
    )
    assert txt_fb.strip() and eff_fb == "en" and fb_used is True

    # Real V2 candidate predictor integration (zero artifact modification!)
    v2_dir = ML_ROOT / "artifacts" / "cpc18_individual" / "v2"
    pred = CPC18Predictor(
        v2_dir,
        model_id="cpc18_individual_v2_candidate",
        verify_checksums=False,
        trusted_calibrator_checksum="520e31763f268a99404df08056a5b00d9d3d1e676c35e7abdf9e390d013d3fd8",
        allow_research_only=True,
        max_threads=1,
    )
    try:
        oa = CPC18OptionSpec(
            high_payoff=10.0, prob_high=1.0, low_payoff=10.0, lot_shape="-", lot_num=1
        )
        ob = CPC18OptionSpec(
            high_payoff=20.0, prob_high=0.5, low_payoff=0.0, lot_shape="-", lot_num=1
        )
        sc = CPC18Scenario(
            participant_id="u_pol",
            session_id="s_pol",
            game_id=1,
            condition="ByProb",
            game_order=1,
            trial_position=1,
            experimental_block=1,
            feedback_available=0,
            ambiguity=0,
            correlation=0.0,
            option_a=oa,
            option_b=ob,
        )
        # 1. Cold-start abstention with explicit Hindi locale override & user-facing suppression
        cfg_hist = SelectivePredictionPolicyConfig(min_history_count=5)
        r_hi = pred.predict_with_policy(
            sc, [], policy_config=cfg_hist, presentation_locale="hi"
        )
        assert r_hi.prediction_status == "INSUFFICIENT_HISTORY"
        assert r_hi.abstained is True and r_hi.should_display_prediction is False
        assert r_hi.cold_start is True and r_hi.history_stage == "NEW_USER"
        assert r_hi.explanation_locale == "hi"
        assert r_hi.suggested_next_action == "CONTINUE_SUPPORTED_GAME"
        uf = r_hi.to_user_facing_dict()
        assert uf["displayed_choice"] is None and uf["probability_b"] is None
        assert "u_pol" not in json.dumps(uf) and str(v2_dir) not in json.dumps(uf)

        # 2. Unsupported real-world domains rejected cleanly (zero fabricated probabilities)
        for bad_dom in UNSUPPORTED_REAL_WORLD_DOMAINS:
            r_dom = pred.predict_with_policy(sc, [], domain=bad_dom)
            assert r_dom.prediction_status == "UNSUPPORTED_CONTEXT"
            assert r_dom.probability_b is None and r_dom.abstained is True

        # 3. Missing feedback evidence abstention
        ev_nofb = CPC18HistoricalDecision(
            event_id="ev1",
            participant_id="u_pol",
            session_id="s_pol",
            game_id=1,
            condition="ByProb",
            game_order=1,
            trial_position=1,
            experimental_block=1,
            feedback_available=0,
            ambiguity=0,
            correlation=0.0,
            option_a=oa,
            option_b=ob,
            selected_choice="B",
        )
        sc2 = sc.model_copy(update={"trial_position": 2})
        hist_snap = [ev_nofb]
        r_fb = pred.predict_with_policy(
            sc2,
            hist_snap,
            policy_config=SelectivePredictionPolicyConfig(
                require_feedback_for_display=True
            ),
        )
        assert r_fb.prediction_status == "INSUFFICIENT_EVIDENCE"
        assert hist_snap == [ev_nofb]  # history never mutated

        # 4. Concurrent deterministic calls + zero state mutation
        with ThreadPoolExecutor(max_workers=4) as ex:
            outs = list(
                ex.map(
                    lambda _: pred.predict_with_policy(sc2, hist_snap).probability_b,
                    range(24),
                )
            )
        assert len({round(float(x), 15) for x in outs}) == 1
        assert pred._load_count == 1
    finally:
        pred.close()

    # 5. Closed predictor returns MODEL_UNAVAILABLE without raising or fabricating probs
    r_closed = pred.predict_with_policy(sc, [])
    assert r_closed.prediction_status == "MODEL_UNAVAILABLE"
    assert r_closed.probability_b is None and r_closed.abstained is True

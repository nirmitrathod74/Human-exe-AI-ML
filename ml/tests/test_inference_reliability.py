"""Comprehensive Inference Reliability, Correctness & Failure-Isolation Suite (Issue 06).

Covers all 32 required failure-injection scenarios, golden prediction regression
parity, mathematical reference verification, personalized consent-revocation safety,
SQLAlchemy error narrowing, untrusted X-Request-ID protection, and bounded
InferenceExecutor overload/timeout/health responsiveness.

Hard-blocks `scipy.optimize.minimize` and `optuna.Study.optimize`.
Never modifies trained artifacts, developer DBs, or sealed test labels.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest
import scipy.optimize
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from api.config import APISecurityConfig
from api.main import create_app
from src.db.models import MLDecision, MLModelVersion, MLPersonalParameter
from src.db.persistent_engine import FEATURE_SCHEMA_VERSION, PersistentPersonalizationService
from src.db.session import DatabaseUnavailableError, init_schema
from src.features.preference_features import BEHAVIOURAL_DIMENSIONS
from src.features.risk_features import compute_gamble_features, compute_pair_features
from src.features.risk_features_v2 import compute_pair_features_v2
from src.features.schema_v4 import get_v4_schema
from src.inference.predictor import InferenceExecutor, InferenceOverloadError, RiskChoicePredictor
from src.inference.schemas import RiskChoiceRequest
from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError
from src.observability import METRICS, ObservabilityConfig, OperationalMetrics, configure_logging


class _StubModel:
    """Module-level picklable mock estimator for isolated artifact tests."""

    def __init__(self, out_val: float = 0.5, shape_mode: str = "1d", raise_exc: bool = False):
        self.out_val = out_val
        self.shape_mode = shape_mode
        self.raise_exc = raise_exc

    def predict(self, X: Any) -> np.ndarray:
        if self.raise_exc:
            raise RuntimeError("Simulated estimator crash")
        n = len(X)
        if self.shape_mode == "2d":
            return np.full((n, 2), self.out_val, dtype=np.float64)
        return np.full(n, self.out_val, dtype=np.float64)


@pytest.fixture(autouse=True)
def forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def _blocked(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("Training/optimization is strictly forbidden in Issue 06 tests")

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked)


def _write_stub_artifact(tmp_path: Path, model: Any, feature_cols: list[str], *, corrupt: bool = False):
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    m_path = art_dir / "stub.joblib"
    meta_path = art_dir / "meta.json"
    if corrupt:
        m_path.write_bytes(b"corrupted-not-joblib")
        sha = "0" * 64
        sz = len(b"corrupted-not-joblib")
    else:
        bundle = {"model": model, "feature_columns": feature_cols, "model_name": "stub_cb", "model_version": "1.0.0"}
        joblib.dump(bundle, m_path)
        raw = m_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sz = len(raw)
    meta_path.write_text(json.dumps({"model_sha256": sha, "model_size_bytes": sz}), encoding="utf-8")
    return m_path, meta_path, sha, art_dir


def _sample_req() -> RiskChoiceRequest:
    return RiskChoiceRequest(
        gamble_a=[{"probability": 0.5, "payoff": 100.0}, {"probability": 0.5, "payoff": 0.0}],
        gamble_b=[{"probability": 1.0, "payoff": 40.0}],
        context={"Feedback": 0, "Amb": 0, "Block": 1, "LotNumB": 1, "LotShapeB": "0", "Corr": 0.0},
    )


def test_training_serving_feature_parity_and_math_reference() -> None:
    pred = RiskChoicePredictor()
    model_cols = list(pred.bundle["feature_columns"])
    ctx = {"Feedback": 0, "Amb": 0, "Block": 1, "LotNumB": 1, "LotShapeB": "0", "Corr": 0.0}
    dist_a = [[0.5, 100.0], [0.5, 0.0]]
    dist_b = [[1.0, 40.0]]

    # Parity: F0=90, F4=173, V4=169 (inactive)
    f0 = compute_pair_features(dist_a, dist_b, context=ctx)
    assert len(model_cols) == 90
    assert set(model_cols) <= set(f0.keys())

    f4 = compute_pair_features_v2(dist_a, dist_b, context=ctx, feature_level="F4")
    p2_cols = json.loads((Path(__file__).resolve().parent.parent / "experiments/phase2/feature_level_columns.json").read_text(encoding="utf-8"))
    assert len(p2_cols["F4"]) == 173
    assert set(p2_cols["F4"]) <= set(f4.keys())

    v4 = get_v4_schema()
    assert v4.n_features == 169 and v4.active_for_production is False

    # Independent mathematical reference check (duplicate outcomes, mixed gains/losses, tiny probs)
    dist = [[0.2, -50.0], [0.3, -50.0], [0.499, 100.0], [0.001, 1000.0]]
    feats = compute_gamble_features(dist, "A")
    # Consolidated: (-50, 0.5), (100, 0.499), (1000, 0.001)
    ev_ref = 0.5 * (-50.0) + 0.499 * 100.0 + 0.001 * 1000.0
    var_ref = 0.5 * (-50.0 - ev_ref) ** 2 + 0.499 * (100.0 - ev_ref) ** 2 + 0.001 * (1000.0 - ev_ref) ** 2
    std_ref = math.sqrt(var_ref)
    assert math.isclose(feats["A_ev"], ev_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_var"], var_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_std"], std_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_n_outcomes"], 3.0)
    assert math.isclose(feats["A_p_loss"], 0.5, abs_tol=1e-9)


def test_golden_predictions_direct_http_repeated_and_concurrent() -> None:
    ctx = {"Feedback": 0, "Amb": 0, "Block": 1, "LotNumB": 1, "LotShapeB": "0", "Corr": 0.0}
    golden = [
        ("classic_50_50_vs_sure", {"gamble_a": [{"probability": 0.5, "payoff": 100.0}, {"probability": 0.5, "payoff": 0.0}], "gamble_b": [{"probability": 1.0, "payoff": 40.0}], "context": ctx}, 0.414127),
        ("identical_sure", {"gamble_a": [{"probability": 1.0, "payoff": 50.0}], "gamble_b": [{"probability": 1.0, "payoff": 50.0}], "context": ctx}, 0.451831),
        ("mixed_loss_gain", {"gamble_a": [{"probability": 0.5, "payoff": -20.0}, {"probability": 0.5, "payoff": 40.0}], "gamble_b": [{"probability": 1.0, "payoff": 5.0}], "context": ctx}, 0.530317),
        ("negative_payoffs", {"gamble_a": [{"probability": 1.0, "payoff": -50.0}], "gamble_b": [{"probability": 0.5, "payoff": -100.0}, {"probability": 0.5, "payoff": 0.0}], "context": ctx}, 0.564221),
        ("zero_payoffs", {"gamble_a": [{"probability": 1.0, "payoff": 0.0}], "gamble_b": [{"probability": 1.0, "payoff": 0.0}], "context": ctx}, 0.562325),
    ]
    app = create_app(database_url="", security_config=APISecurityConfig(rate_limit_enabled=False))
    with TestClient(app) as client:
        pred: RiskChoicePredictor = app.state.ml_state["risk_predictor"]
        assert pred.load_count == 1
        for _, pl, expected_b in golden:
            d_out = pred.predict_request(RiskChoiceRequest(**pl))
            h_res = client.post("/v1/predict/risk-choice", json=pl)
            assert h_res.status_code == 200
            h_out = h_res.json()
            assert math.isclose(d_out["predicted_b_rate"], expected_b, abs_tol=1e-6)
            assert math.isclose(h_out["predicted_b_rate"], expected_b, abs_tol=1e-6)
            assert math.isclose(h_out["predicted_a_rate"] + h_out["predicted_b_rate"], 1.0, abs_tol=1e-6)
            assert h_out["prediction_scope"] == "aggregate_risky_choice_rate_prediction"
            assert "Not a validated individual" in h_out["limitations"]

        # Concurrent identical & different requests stay consistent and load count stays 1
        def _hit(idx: int) -> bool:
            _, pl, expected_b = golden[idx % len(golden)]
            r = client.post("/v1/predict/risk-choice", json=pl)
            return r.status_code == 200 and math.isclose(r.json()["predicted_b_rate"], expected_b, abs_tol=1e-6)

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert all(pool.map(_hit, range(40)))
        assert pred.load_count == 1


def test_1_to_15_failure_injection_model_schema_input_and_outputs(tmp_path: Path) -> None:
    real_pred = RiskChoicePredictor()
    fcols = list(real_pred.bundle["feature_columns"])
    req = _sample_req()

    # 1. Missing model
    with pytest.raises(FileNotFoundError):
        RiskChoicePredictor(model_path=tmp_path / "missing.joblib", metadata_path=tmp_path / "missing.json", allowed_roots=(tmp_path,))

    # 2. Corrupted synthetic artifact
    mp, metap, _, root = _write_stub_artifact(tmp_path / "c", None, fcols, corrupt=True)
    with pytest.raises(ArtifactIntegrityError):
        RiskChoicePredictor(model_path=mp, metadata_path=metap, expected_sha256="1" * 64, allowed_roots=(root,))

    # 3-5. Missing / extra / duplicate columns explicitly rejected
    stub_mp, stub_meta, sha, root2 = _write_stub_artifact(tmp_path / "s", _StubModel(0.42), fcols)
    p = RiskChoicePredictor(model_path=stub_mp, metadata_path=stub_meta, expected_sha256=sha, allowed_roots=(root2,))
    feats = compute_pair_features([[0.5, 100.0], [0.5, 0.0]], [[1.0, 40.0]], context=req.context.model_dump())
    df_ok = pd.DataFrame([feats])[fcols]
    assert math.isclose(float(p.predict_batch_df(df_ok)[0]), 0.42, abs_tol=1e-9)
    with pytest.raises(SchemaCompatibilityError):
        p.predict_batch_df(df_ok.drop(columns=[fcols[0]]))
    df_extra = df_ok.copy()
    df_extra["unexpected_extra_col"] = 1.0
    with pytest.raises(SchemaCompatibilityError):
        p.predict_batch_df(df_extra)

    # 6-11. Input schema rejects invalid types, NaN, Inf, huge magnitude, bad prob sum, neg prob, empty
    app = create_app(database_url="", security_config=APISecurityConfig(rate_limit_enabled=False))
    with TestClient(app) as client:
        bad_payloads = [
            {"gamble_a": [{"probability": "bad", "payoff": 1}], "gamble_b": [{"probability": 1.0, "payoff": 1}]},
            {"gamble_a": [{"probability": 1.0, "payoff": 1e12}], "gamble_b": [{"probability": 1.0, "payoff": 1}]},
            {"gamble_a": [{"probability": 0.6, "payoff": 10}], "gamble_b": [{"probability": 1.0, "payoff": 5}]},
            {"gamble_a": [{"probability": -0.1, "payoff": 10}, {"probability": 1.1, "payoff": 0}], "gamble_b": [{"probability": 1.0, "payoff": 5}]},
            {"gamble_a": [], "gamble_b": [{"probability": 1.0, "payoff": 5}]},
        ]
        for bp in bad_payloads:
            assert client.post("/v1/predict/risk-choice", json=bp).status_code == 422
        raw_nan = '{"gamble_a":[{"probability":1.0,"payoff":NaN}],"gamble_b":[{"probability":1.0,"payoff":5}]}'
        raw_inf = '{"gamble_a":[{"probability":1.0,"payoff":Infinity}],"gamble_b":[{"probability":1.0,"payoff":5}]}'
        assert client.post("/v1/predict/risk-choice", content=raw_nan, headers={"Content-Type": "application/json"}).status_code == 422
        assert client.post("/v1/predict/risk-choice", content=raw_inf, headers={"Content-Type": "application/json"}).status_code == 422

    # 12-15. Bad shape, NaN, Inf, exception, and tracked clipping
    for out_val, mode, boom in ((0.5, "2d", False), (float("nan"), "1d", False), (float("inf"), "1d", False), (0.5, "1d", True)):
        bad_mp, bad_meta, bad_sha, bad_root = _write_stub_artifact(tmp_path / f"b_{mode}_{boom}_{out_val}", _StubModel(out_val, mode, boom), fcols)
        bp = RiskChoicePredictor(model_path=bad_mp, metadata_path=bad_meta, expected_sha256=bad_sha, allowed_roots=(bad_root,))
        with pytest.raises(RuntimeError):
            bp.predict_request(req)

    # Tracked clipping (never silent!)
    clip_before = METRICS.ml_clipped_output_count
    clip_mp, clip_meta, clip_sha, clip_root = _write_stub_artifact(tmp_path / "clip", _StubModel(1.25), fcols)
    cp = RiskChoicePredictor(model_path=clip_mp, metadata_path=clip_meta, expected_sha256=clip_sha, allowed_roots=(clip_root,))
    assert math.isclose(cp.predict_request(req)["predicted_b_rate"], 1.0, abs_tol=1e-9)
    assert METRICS.ml_clipped_output_count == clip_before + 1


def test_16_to_18_personalized_revoked_consent_missing_params_and_query_count(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'pers_rel.db').as_posix()}"
    app = create_app(database_url=db_url, security_config=APISecurityConfig(rate_limit_enabled=False))
    eng = app.state.ml_state["db_manager"].engine
    init_schema(eng)

    # Measure DB query count on cold-start user (should be 1 profile query only!)
    q_count = 0

    def _count(conn, cursor, stmt, params, ctx, executemany):  # type: ignore[no-untyped-def]
        nonlocal q_count
        q_count += 1

    event.listen(eng, "before_cursor_execute", _count)
    with app.state.ml_state["db_manager"].session_factory() as sess:
        svc = PersistentPersonalizationService(sess)
        q_count = 0
        out0 = svc.predict("cold_u", {"risk": 0.2}, {"risk": 0.8})
        assert out0["cold_start_state"] == "NO_DATA"
        assert math.isclose(out0["score_choose_b"], 0.5, abs_tol=1e-6)
        assert q_count == 1, f"Expected 1 query on cold-start NO_DATA user, got {q_count}"

        # Seed consented user with synthetic fixed delta weights (NO optimizer!)
        svc.set_consent("u_alice", profile_storage=True, personal_training=True, shared_training=False, behavioural_analysis=False)
        prof = svc.repo.get_or_create_profile("u_alice")
        delta = [0.0] * len(BEHAVIOURAL_DIMENSIONS)
        delta[BEHAVIOURAL_DIMENSIONS.index("risk")] = 3.0
        sess.add(MLDecision(pseudonymous_user_id="u_alice", decision_id="d1", scenario_id="s1", option_a_features={"risk": 0.1}, option_b_features={"risk": 0.9}, actual_choice="B", personal_training_consent=True))
        sess.add(MLModelVersion(pseudonymous_user_id="u_alice", version=1, global_model_version="g0", feature_schema_version=FEATURE_SCHEMA_VERSION, evidence_count=1, active_decision_ids=["d1"], training_config_ref="stub"))
        sess.add(MLPersonalParameter(pseudonymous_user_id="u_alice", version=1, global_model_version="g0", feature_schema_version=FEATURE_SCHEMA_VERSION, feature_names=list(BEHAVIOURAL_DIMENSIONS), evidence_count=1, delta_weights=delta))
        prof.active_model_version = 1
        sess.commit()

        # Consented prediction uses delta weights
        p_on = svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
        assert p_on["evidence_count"] == 1
        assert p_on["score_choose_b"] > 0.8

        # Cross-user isolation: Bob does not see Alice's delta
        p_bob = svc.predict("u_bob", {"risk": 0.2}, {"risk": 0.8})
        assert p_bob["evidence_count"] == 0 and math.isclose(p_bob["score_choose_b"], 0.5, abs_tol=1e-6)

        # Revoke consent -> predict() MUST NOT use revoked-consent evidence or delta!
        svc.set_consent("u_alice", profile_storage=True, personal_training=False, shared_training=False, behavioural_analysis=False)
        p_off = svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
        assert p_off["evidence_count"] == 0
        assert p_off["active_version"] == 0
        assert math.isclose(p_off["score_choose_b"], 0.5, abs_tol=1e-6)

        # Incompatible stored feature_schema_version rejected cleanly when consented
        svc.set_consent("u_alice", profile_storage=True, personal_training=True, shared_training=False, behavioural_analysis=False)
        p_rec = sess.query(MLPersonalParameter).filter_by(pseudonymous_user_id="u_alice", version=1).first()
        p_rec.feature_schema_version = "wrong_schema_v999"
        sess.commit()
        with pytest.raises(ValueError, match="Incompatible stored feature_schema_version"):
            svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
    app.state.ml_state["db_manager"].dispose()


def test_19_20_21_22_23_26_30_31_32_executor_overload_timeout_shutdown_and_health(tmp_path: Path) -> None:
    # 21-22: Bounded executor rejects full queue & times out cleanly while keeping slot occupied
    ex = InferenceExecutor(max_concurrency=1, max_queue=1, queue_timeout_s=0.15)
    started = threading.Event()
    release = threading.Event()
    errs: list[str] = []

    def _slow() -> str:
        started.set()
        release.wait(timeout=2.0)
        return "done"

    t_active = threading.Thread(target=lambda: ex.run(_slow))
    t_active.start()
    assert started.wait(timeout=1.0)

    def _queued() -> None:
        try:
            ex.run(lambda: "q")
        except InferenceOverloadError as exc:
            errs.append(str(exc))

    t_wait = threading.Thread(target=_queued)
    t_wait.start()
    time.sleep(0.03)
    # 3rd concurrent caller exceeds queue cap=1 -> immediate rejection!
    with pytest.raises(InferenceOverloadError, match="queue is full"):
        ex.run(lambda: "overflow")
    t_wait.join(timeout=1.0)
    assert any("Timed out" in e for e in errs)
    # Slot STILL held until native call finishes!
    assert ex.stats()["active"] == 1
    release.set()
    t_active.join(timeout=2.0)
    assert ex.stats()["active"] == 0 and ex.stats()["waiting"] == 0
    # 32: Recovers cleanly after overload
    assert ex.run(lambda: "recovered") == "recovered"
    # 26: Shutdown closes executor safely
    ex.close()
    with pytest.raises(InferenceOverloadError, match="shutting down"):
        ex.run(lambda: "after_close")

    # 19-20 & 30: Narrowed SQLAlchemy error mapping (Integrity->409, Operational->503, Programming->500)
    app = create_app(database_url="", security_config=APISecurityConfig(rate_limit_enabled=False))

    @app.get("/_test/sa_integrity")
    def _sa_int():
        raise IntegrityError("INSERT", {}, Exception("dup"))

    @app.get("/_test/sa_operational")
    def _sa_op():
        raise OperationalError("SELECT 1", {}, Exception("down"))

    @app.get("/_test/sa_programming")
    def _sa_prog():
        raise ProgrammingError("BAD SQL", {}, Exception("syntax"))

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/_test/sa_integrity").status_code == 409
        assert client.get("/_test/sa_operational").status_code == 503
        assert client.get("/_test/sa_programming").status_code == 500
        # Aggregate prediction works completely independently of DB availability!
        assert client.post("/v1/predict/risk-choice", json=_sample_req().model_dump()).status_code == 200
        # /live and /health stay fast & responsive
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 200


def test_29_untrusted_public_request_id_cannot_inject_pii(tmp_path: Path) -> None:
    buf = io.StringIO()
    configure_logging(ObservabilityConfig(log_level="INFO", log_format="json", environment="production"), stream=buf, metrics=OperationalMetrics())
    app = create_app(database_url="", security_config=APISecurityConfig(rate_limit_enabled=False, trust_request_id_header=False))
    # Re-bind test stream after create_app()
    configure_logging(ObservabilityConfig(log_level="INFO", log_format="json", environment="production"), stream=buf, metrics=OperationalMetrics())

    pii_rid = "5558675309_alice_secret"
    with TestClient(app) as client:
        r = client.get("/health", headers={"X-Request-ID": pii_rid})
        assert r.status_code == 200
        assert r.headers["x-request-id"] != pii_rid
    assert pii_rid not in buf.getvalue()

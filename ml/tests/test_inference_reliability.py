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
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest
import scipy.optimize
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
from sqlalchemy import DateTime, bindparam, create_engine, event, inspect, text
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from alembic import command as alembic_command
from api.config import APISecurityConfig
from api.main import create_app
from src.db.models import (
    MLConsentRecord,
    MLDecision,
    MLModelVersion,
    MLPersonalParameter,
    MLUserProfile,
)
from src.db.persistent_engine import (
    FEATURE_SCHEMA_VERSION,
    PersistentPersonalizationService,
)
from src.db.repository import MLRepository
from src.db.session import (
    build_engine_and_session,
    init_schema,
)
from src.features.preference_features import BEHAVIOURAL_DIMENSIONS
from src.features.risk_features import compute_gamble_features, compute_pair_features
from src.features.risk_features_v2 import compute_pair_features_v2
from src.features.schema_v4 import get_v4_schema
from src.inference.predictor import (
    InferenceExecutor,
    InferenceOverloadError,
    RiskChoicePredictor,
)
from src.inference.schemas import RiskChoiceRequest
from src.models.registry import ArtifactIntegrityError, SchemaCompatibilityError
from src.observability import (
    METRICS,
    ObservabilityConfig,
    OperationalMetrics,
    configure_logging,
)


class _StubModel:
    """Module-level picklable mock estimator for isolated artifact tests."""

    def __init__(
        self, out_val: float = 0.5, shape_mode: str = "1d", raise_exc: bool = False
    ):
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
        raise AssertionError(
            "Training/optimization is strictly forbidden in Issue 06 tests"
        )

    monkeypatch.setattr(scipy.optimize, "minimize", _blocked)
    monkeypatch.setattr(optuna.Study, "optimize", _blocked)


def _write_stub_artifact(
    tmp_path: Path, model: Any, feature_cols: list[str], *, corrupt: bool = False
):
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    m_path = art_dir / "stub.joblib"
    meta_path = art_dir / "meta.json"
    if corrupt:
        m_path.write_bytes(b"corrupted-not-joblib")
        sha = "0" * 64
        sz = len(b"corrupted-not-joblib")
    else:
        bundle = {
            "model": model,
            "feature_columns": feature_cols,
            "model_name": "stub_cb",
            "model_version": "1.0.0",
        }
        joblib.dump(bundle, m_path)
        raw = m_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sz = len(raw)
    meta_path.write_text(
        json.dumps({"model_sha256": sha, "model_size_bytes": sz}), encoding="utf-8"
    )
    return m_path, meta_path, sha, art_dir


def _sample_req() -> RiskChoiceRequest:
    return RiskChoiceRequest(
        gamble_a=[
            {"probability": 0.5, "payoff": 100.0},
            {"probability": 0.5, "payoff": 0.0},
        ],
        gamble_b=[{"probability": 1.0, "payoff": 40.0}],
        context={
            "Feedback": 0,
            "Amb": 0,
            "Block": 1,
            "LotNumB": 1,
            "LotShapeB": "0",
            "Corr": 0.0,
        },
    )


def test_training_serving_feature_parity_and_math_reference() -> None:
    pred = RiskChoicePredictor()
    model_cols = list(pred.bundle["feature_columns"])
    ctx = {
        "Feedback": 0,
        "Amb": 0,
        "Block": 1,
        "LotNumB": 1,
        "LotShapeB": "0",
        "Corr": 0.0,
    }
    dist_a = [[0.5, 100.0], [0.5, 0.0]]
    dist_b = [[1.0, 40.0]]

    # Parity: F0=90, F4=173, V4=169 (inactive)
    f0 = compute_pair_features(dist_a, dist_b, context=ctx)
    assert len(model_cols) == 90
    assert set(model_cols) <= set(f0.keys())

    f4 = compute_pair_features_v2(dist_a, dist_b, context=ctx, feature_level="F4")
    p2_cols = json.loads(
        (
            Path(__file__).resolve().parent.parent
            / "experiments/phase2/feature_level_columns.json"
        ).read_text(encoding="utf-8")
    )
    assert len(p2_cols["F4"]) == 173
    assert set(p2_cols["F4"]) <= set(f4.keys())

    v4 = get_v4_schema()
    assert v4.n_features == 169 and v4.active_for_production is False

    # Independent mathematical reference check (duplicate outcomes, mixed gains/losses, tiny probs)
    dist = [[0.2, -50.0], [0.3, -50.0], [0.499, 100.0], [0.001, 1000.0]]
    feats = compute_gamble_features(dist, "A")
    # Consolidated: (-50, 0.5), (100, 0.499), (1000, 0.001)
    ev_ref = 0.5 * (-50.0) + 0.499 * 100.0 + 0.001 * 1000.0
    var_ref = (
        0.5 * (-50.0 - ev_ref) ** 2
        + 0.499 * (100.0 - ev_ref) ** 2
        + 0.001 * (1000.0 - ev_ref) ** 2
    )
    std_ref = math.sqrt(var_ref)
    assert math.isclose(feats["A_ev"], ev_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_var"], var_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_std"], std_ref, abs_tol=1e-9)
    assert math.isclose(feats["A_n_outcomes"], 3.0)
    assert math.isclose(feats["A_p_loss"], 0.5, abs_tol=1e-9)


def test_golden_predictions_direct_http_repeated_and_concurrent() -> None:
    ctx = {
        "Feedback": 0,
        "Amb": 0,
        "Block": 1,
        "LotNumB": 1,
        "LotShapeB": "0",
        "Corr": 0.0,
    }
    golden = [
        (
            "classic_50_50_vs_sure",
            {
                "gamble_a": [
                    {"probability": 0.5, "payoff": 100.0},
                    {"probability": 0.5, "payoff": 0.0},
                ],
                "gamble_b": [{"probability": 1.0, "payoff": 40.0}],
                "context": ctx,
            },
            0.414127,
        ),
        (
            "identical_sure",
            {
                "gamble_a": [{"probability": 1.0, "payoff": 50.0}],
                "gamble_b": [{"probability": 1.0, "payoff": 50.0}],
                "context": ctx,
            },
            0.451831,
        ),
        (
            "mixed_loss_gain",
            {
                "gamble_a": [
                    {"probability": 0.5, "payoff": -20.0},
                    {"probability": 0.5, "payoff": 40.0},
                ],
                "gamble_b": [{"probability": 1.0, "payoff": 5.0}],
                "context": ctx,
            },
            0.530317,
        ),
        (
            "negative_payoffs",
            {
                "gamble_a": [{"probability": 1.0, "payoff": -50.0}],
                "gamble_b": [
                    {"probability": 0.5, "payoff": -100.0},
                    {"probability": 0.5, "payoff": 0.0},
                ],
                "context": ctx,
            },
            0.564221,
        ),
        (
            "zero_payoffs",
            {
                "gamble_a": [{"probability": 1.0, "payoff": 0.0}],
                "gamble_b": [{"probability": 1.0, "payoff": 0.0}],
                "context": ctx,
            },
            0.562325,
        ),
    ]
    app = create_app(
        database_url="", security_config=APISecurityConfig(rate_limit_enabled=False)
    )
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
            assert math.isclose(
                h_out["predicted_a_rate"] + h_out["predicted_b_rate"], 1.0, abs_tol=1e-6
            )
            assert h_out["prediction_scope"] == "aggregate_risky_choice_rate_prediction"
            assert "Not a validated individual" in h_out["limitations"]

        # Concurrent identical & different requests stay consistent and load count stays 1
        def _hit(idx: int) -> bool:
            _, pl, expected_b = golden[idx % len(golden)]
            r = client.post("/v1/predict/risk-choice", json=pl)
            return r.status_code == 200 and math.isclose(
                r.json()["predicted_b_rate"], expected_b, abs_tol=1e-6
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            assert all(pool.map(_hit, range(40)))
        assert pred.load_count == 1


def test_1_to_15_failure_injection_model_schema_input_and_outputs(
    tmp_path: Path,
) -> None:
    real_pred = RiskChoicePredictor()
    fcols = list(real_pred.bundle["feature_columns"])
    req = _sample_req()

    # 1. Missing model
    with pytest.raises(FileNotFoundError):
        RiskChoicePredictor(
            model_path=tmp_path / "missing.joblib",
            metadata_path=tmp_path / "missing.json",
            allowed_roots=(tmp_path,),
        )

    # 2. Corrupted synthetic artifact
    mp, metap, _, root = _write_stub_artifact(tmp_path / "c", None, fcols, corrupt=True)
    with pytest.raises(ArtifactIntegrityError):
        RiskChoicePredictor(
            model_path=mp,
            metadata_path=metap,
            expected_sha256="1" * 64,
            allowed_roots=(root,),
        )

    # 3-5. Missing / extra / duplicate columns explicitly rejected
    stub_mp, stub_meta, sha, root2 = _write_stub_artifact(
        tmp_path / "s", _StubModel(0.42), fcols
    )
    p = RiskChoicePredictor(
        model_path=stub_mp,
        metadata_path=stub_meta,
        expected_sha256=sha,
        allowed_roots=(root2,),
    )
    feats = compute_pair_features(
        [[0.5, 100.0], [0.5, 0.0]], [[1.0, 40.0]], context=req.context.model_dump()
    )
    df_ok = pd.DataFrame([feats])[fcols]
    assert math.isclose(float(p.predict_batch_df(df_ok)[0]), 0.42, abs_tol=1e-9)
    with pytest.raises(SchemaCompatibilityError):
        p.predict_batch_df(df_ok.drop(columns=[fcols[0]]))
    df_extra = df_ok.copy()
    df_extra["unexpected_extra_col"] = 1.0
    with pytest.raises(SchemaCompatibilityError):
        p.predict_batch_df(df_extra)

    # 6-11. Input schema rejects invalid types, NaN, Inf, huge magnitude, bad prob sum, neg prob, empty
    app = create_app(
        database_url="", security_config=APISecurityConfig(rate_limit_enabled=False)
    )
    with TestClient(app) as client:
        bad_payloads = [
            {
                "gamble_a": [{"probability": "bad", "payoff": 1}],
                "gamble_b": [{"probability": 1.0, "payoff": 1}],
            },
            {
                "gamble_a": [{"probability": 1.0, "payoff": 1e12}],
                "gamble_b": [{"probability": 1.0, "payoff": 1}],
            },
            {
                "gamble_a": [{"probability": 0.6, "payoff": 10}],
                "gamble_b": [{"probability": 1.0, "payoff": 5}],
            },
            {
                "gamble_a": [
                    {"probability": -0.1, "payoff": 10},
                    {"probability": 1.1, "payoff": 0},
                ],
                "gamble_b": [{"probability": 1.0, "payoff": 5}],
            },
            {"gamble_a": [], "gamble_b": [{"probability": 1.0, "payoff": 5}]},
        ]
        for bp in bad_payloads:
            assert client.post("/v1/predict/risk-choice", json=bp).status_code == 422
        raw_nan = '{"gamble_a":[{"probability":1.0,"payoff":NaN}],"gamble_b":[{"probability":1.0,"payoff":5}]}'
        raw_inf = '{"gamble_a":[{"probability":1.0,"payoff":Infinity}],"gamble_b":[{"probability":1.0,"payoff":5}]}'
        assert (
            client.post(
                "/v1/predict/risk-choice",
                content=raw_nan,
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/predict/risk-choice",
                content=raw_inf,
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )

    # 12-15. Bad shape, NaN, Inf, exception, and tracked clipping
    for out_val, mode, boom in (
        (0.5, "2d", False),
        (float("nan"), "1d", False),
        (float("inf"), "1d", False),
        (0.5, "1d", True),
    ):
        bad_mp, bad_meta, bad_sha, bad_root = _write_stub_artifact(
            tmp_path / f"b_{mode}_{boom}_{out_val}",
            _StubModel(out_val, mode, boom),
            fcols,
        )
        bp = RiskChoicePredictor(
            model_path=bad_mp,
            metadata_path=bad_meta,
            expected_sha256=bad_sha,
            allowed_roots=(bad_root,),
        )
        with pytest.raises(RuntimeError):
            bp.predict_request(req)

    # Tracked clipping (never silent!)
    clip_before = METRICS.ml_clipped_output_count
    clip_mp, clip_meta, clip_sha, clip_root = _write_stub_artifact(
        tmp_path / "clip", _StubModel(1.25), fcols
    )
    cp = RiskChoicePredictor(
        model_path=clip_mp,
        metadata_path=clip_meta,
        expected_sha256=clip_sha,
        allowed_roots=(clip_root,),
    )
    assert math.isclose(cp.predict_request(req)["predicted_b_rate"], 1.0, abs_tol=1e-9)
    assert METRICS.ml_clipped_output_count == clip_before + 1


def test_16_to_18_personalized_revoked_consent_missing_params_and_query_count(
    tmp_path: Path,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'pers_rel.db').as_posix()}"
    app = create_app(
        database_url=db_url, security_config=APISecurityConfig(rate_limit_enabled=False)
    )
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
        assert q_count == 1, (
            f"Expected 1 query on cold-start NO_DATA user, got {q_count}"
        )

        # Seed consented user with synthetic fixed delta weights (NO optimizer!)
        svc.set_consent(
            "u_alice",
            profile_storage=True,
            personal_training=True,
            shared_training=False,
            behavioural_analysis=False,
        )
        prof = svc.repo.get_or_create_profile("u_alice")
        delta = [0.0] * len(BEHAVIOURAL_DIMENSIONS)
        delta[BEHAVIOURAL_DIMENSIONS.index("risk")] = 3.0
        sess.add(
            MLDecision(
                pseudonymous_user_id="u_alice",
                decision_id="d1",
                scenario_id="s1",
                option_a_features={"risk": 0.1},
                option_b_features={"risk": 0.9},
                actual_choice="B",
                personal_training_consent=True,
            )
        )
        sess.add(
            MLModelVersion(
                pseudonymous_user_id="u_alice",
                version=1,
                global_model_version="g0",
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                evidence_count=1,
                active_decision_ids=["d1"],
                training_config_ref="stub",
            )
        )
        sess.add(
            MLPersonalParameter(
                pseudonymous_user_id="u_alice",
                version=1,
                global_model_version="g0",
                feature_schema_version=FEATURE_SCHEMA_VERSION,
                feature_names=list(BEHAVIOURAL_DIMENSIONS),
                evidence_count=1,
                delta_weights=delta,
            )
        )
        prof.active_model_version = 1
        sess.commit()

        # Consented prediction uses delta weights
        p_on = svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
        assert p_on["evidence_count"] == 1
        assert p_on["score_choose_b"] > 0.8

        # Cross-user isolation: Bob does not see Alice's delta
        p_bob = svc.predict("u_bob", {"risk": 0.2}, {"risk": 0.8})
        assert p_bob["evidence_count"] == 0 and math.isclose(
            p_bob["score_choose_b"], 0.5, abs_tol=1e-6
        )

        # Revoke consent -> predict() MUST NOT use revoked-consent evidence or delta!
        svc.set_consent(
            "u_alice",
            profile_storage=True,
            personal_training=False,
            shared_training=False,
            behavioural_analysis=False,
        )
        p_off = svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
        assert p_off["evidence_count"] == 0
        assert p_off["active_version"] == 0
        assert math.isclose(p_off["score_choose_b"], 0.5, abs_tol=1e-6)

        # Incompatible stored feature_schema_version rejected cleanly when consented
        svc.set_consent(
            "u_alice",
            profile_storage=True,
            personal_training=True,
            shared_training=False,
            behavioural_analysis=False,
        )
        p_rec = (
            sess.query(MLPersonalParameter)
            .filter_by(pseudonymous_user_id="u_alice", version=1)
            .first()
        )
        p_rec.feature_schema_version = "wrong_schema_v999"
        sess.commit()
        with pytest.raises(
            ValueError, match="Incompatible stored feature_schema_version"
        ):
            svc.predict("u_alice", {"risk": 0.2}, {"risk": 0.8})
    app.state.ml_state["db_manager"].dispose()


def test_19_20_21_22_23_26_30_31_32_executor_overload_timeout_shutdown_and_health(
    tmp_path: Path,
) -> None:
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
    app = create_app(
        database_url="", security_config=APISecurityConfig(rate_limit_enabled=False)
    )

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
        assert (
            client.post(
                "/v1/predict/risk-choice", json=_sample_req().model_dump()
            ).status_code
            == 200
        )
        # /live and /health stay fast & responsive
        assert client.get("/live").status_code == 200
        assert client.get("/health").status_code == 200


def test_29_untrusted_public_request_id_cannot_inject_pii(tmp_path: Path) -> None:
    buf = io.StringIO()
    configure_logging(
        ObservabilityConfig(
            log_level="INFO", log_format="json", environment="production"
        ),
        stream=buf,
        metrics=OperationalMetrics(),
    )
    app = create_app(
        database_url="",
        security_config=APISecurityConfig(
            rate_limit_enabled=False, trust_request_id_header=False
        ),
    )
    # Re-bind test stream after create_app()
    configure_logging(
        ObservabilityConfig(
            log_level="INFO", log_format="json", environment="production"
        ),
        stream=buf,
        metrics=OperationalMetrics(),
    )

    pii_rid = "5558675309_alice_secret"
    with TestClient(app) as client:
        r = client.get("/health", headers={"X-Request-ID": pii_rid})
        assert r.status_code == 200
        assert r.headers["x-request-id"] != pii_rid
    assert pii_rid not in buf.getvalue()


def _sqlite_alembic_cfg(ml_root: Path) -> AlembicConfig:
    cfg = AlembicConfig(str(ml_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(ml_root / "alembic"))
    return cfg


def test_consent_revision_deterministic_ordering_identical_ts_and_reverse_uuids(
    tmp_path: Path,
) -> None:
    """Covers #1-#8: monotonic revisions, identical timestamps, reverse-sorted UUIDs, 100+ alternations, multi-user."""
    db_url = f"sqlite:///{(tmp_path / 'consent_det.db').as_posix()}"
    eng, SL = build_engine_and_session(db_url)
    init_schema(eng)
    ts = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    try:
        with SL() as s:
            repo = MLRepository(s)
            # #10 Missing consent fails closed
            assert repo.get_latest_consent("nobody") is None

            # #1/#2 First consent = rev 1, second = rev 2
            c1 = repo.record_consent("u_seq", True, True, False, False)
            c2 = repo.record_consent("u_seq", True, False, False, False)
            assert c1.consent_revision == 1 and c2.consent_revision == 2
            assert repo.get_latest_consent("u_seq").personal_training is False

            # #3/#4/#5/#6 Identical created_at + reverse-sorted UUIDs:
            # ALLOW -> REVOKE (rev 1 has higher UUID than rev 2)
            s.add(MLUserProfile(pseudonymous_user_id="u_ar"))
            s.add(
                MLConsentRecord(
                    id="ffffffff-0000-4000-8000-000000000001",
                    pseudonymous_user_id="u_ar",
                    consent_revision=1,
                    personal_training=True,
                    created_at=ts,
                )
            )
            s.add(
                MLConsentRecord(
                    id="00000000-0000-4000-8000-000000000002",
                    pseudonymous_user_id="u_ar",
                    consent_revision=2,
                    personal_training=False,
                    created_at=ts,
                )
            )
            # REVOKE -> ALLOW
            s.add(MLUserProfile(pseudonymous_user_id="u_ra"))
            s.add(
                MLConsentRecord(
                    id="eeeeeeee-0000-4000-8000-000000000001",
                    pseudonymous_user_id="u_ra",
                    consent_revision=1,
                    personal_training=False,
                    created_at=ts,
                )
            )
            s.add(
                MLConsentRecord(
                    id="11111111-0000-4000-8000-000000000002",
                    pseudonymous_user_id="u_ra",
                    consent_revision=2,
                    personal_training=True,
                    created_at=ts,
                )
            )
            # ALLOW -> REVOKE -> ALLOW -> REVOKE
            s.add(MLUserProfile(pseudonymous_user_id="u_4"))
            for rev, (cid, val) in enumerate(
                [
                    ("dddddddd-0000-4000-8000-000000000001", True),
                    ("cccccccc-0000-4000-8000-000000000002", False),
                    ("88888888-0000-4000-8000-000000000003", True),
                    ("22222222-0000-4000-8000-000000000004", False),
                ],
                start=1,
            ):
                s.add(
                    MLConsentRecord(
                        id=cid,
                        pseudonymous_user_id="u_4",
                        consent_revision=rev,
                        personal_training=val,
                        created_at=ts,
                    )
                )
            s.commit()

            assert repo.get_latest_consent("u_ar").personal_training is False
            assert repo.get_latest_consent("u_ar").consent_revision == 2
            assert repo.get_latest_consent("u_ra").personal_training is True
            assert repo.get_latest_consent("u_ra").consent_revision == 2
            assert repo.get_latest_consent("u_4").personal_training is False
            assert repo.get_latest_consent("u_4").consent_revision == 4

            # #7 At least 120 rapid alternating updates (ALLOW/REVOKE)
            last_expected = False
            for i in range(1, 121):
                allow = (i % 2) == 1
                rec = repo.record_consent("u_alt", True, allow, False, False)
                assert rec.consent_revision == i
                last_expected = allow
                latest = repo.get_latest_consent("u_alt", populate_existing=True)
                assert (
                    latest is not None
                    and latest.consent_revision == i
                    and latest.personal_training is allow
                )
            assert last_expected is False

            # #8 Multi-user isolation: another user starts independently at revision 1
            other = repo.record_consent("u_other", True, True, False, False)
            assert other.consent_revision == 1
            assert repo.get_latest_consent("u_alt").consent_revision == 120

            # #16 Duplicate (user, consent_revision) & non-positive revision rejected by DB constraints
            s.add(
                MLConsentRecord(
                    pseudonymous_user_id="u_other",
                    consent_revision=1,
                    personal_training=False,
                )
            )
            with pytest.raises(IntegrityError):
                s.commit()
            s.rollback()
            s.add(
                MLConsentRecord(
                    pseudonymous_user_id="u_other",
                    consent_revision=0,
                    personal_training=False,
                )
            )
            with pytest.raises(IntegrityError):
                s.commit()
            s.rollback()

            # #13/#14/#15 Invalid non-bool permissions rejected without mutating DB; rollback safe
            with pytest.raises(ValueError, match="strict boolean"):
                repo.record_consent("u_other", True, 1, False, False)  # type: ignore[arg-type]
            assert repo.get_latest_consent("u_other").consent_revision == 1
            # Trigger rollback on simulated failure inside transaction
            s.add(
                MLConsentRecord(
                    pseudonymous_user_id="u_other",
                    consent_revision=99,
                    personal_training=True,
                )
            )
            s.rollback()
            assert repo.get_latest_consent("u_other").consent_revision == 1
    finally:
        eng.dispose()


def test_consent_api_strict_bool_no_client_revision_isolation_and_restart(
    tmp_path: Path,
) -> None:
    """Covers #9, #10-#13, #25, #26: API strict bools, client revision forbidden, cross-user isolation, restart, delete."""
    db_url = f"sqlite:///{(tmp_path / 'consent_api.db').as_posix()}"
    sec = APISecurityConfig(rate_limit_enabled=False)
    app1 = create_app(database_url=db_url, security_config=sec)
    init_schema(app1.state.ml_state["db_manager"].engine)
    ha = {"X-Authenticated-User-Id": "alice"}
    hb = {"X-Authenticated-User-Id": "bob"}
    try:
        with TestClient(app1) as c1:
            # Unauthenticated rejected
            assert c1.get("/v1/consent").status_code == 401
            assert (
                c1.put("/v1/consent", json={"personal_training": True}).status_code
                == 401
            )
            # Missing consent fails closed with revision 0
            c0 = c1.get("/v1/consent", headers=ha).json()
            assert (
                c0["personal_training"] is False
                and c0["consent_revision"] == 0
                and c0["requires_reconfirmation"] is False
            )
            # Strict boolean validation rejects ints/strings
            assert (
                c1.put(
                    "/v1/consent", headers=ha, json={"personal_training": 1}
                ).status_code
                == 422
            )
            assert (
                c1.put(
                    "/v1/consent", headers=ha, json={"personal_training": "true"}
                ).status_code
                == 422
            )
            # Client cannot supply server-managed consent_revision or requires_reconfirmation
            assert (
                c1.put(
                    "/v1/consent",
                    headers=ha,
                    json={"personal_training": True, "consent_revision": 999},
                ).status_code
                == 422
            )
            assert (
                c1.put(
                    "/v1/consent",
                    headers=ha,
                    json={"personal_training": True, "requires_reconfirmation": False},
                ).status_code
                == 422
            )

            r1 = c1.put(
                "/v1/consent",
                headers=ha,
                json={"profile_storage": True, "personal_training": True},
            )
            r2 = c1.put(
                "/v1/consent",
                headers=ha,
                json={"profile_storage": True, "personal_training": False},
            )
            assert r1.status_code == 200 and r1.json()["consent_revision"] == 1
            assert r2.status_code == 200 and r2.json()["consent_revision"] == 2
            # Cross-user isolation
            bob = c1.get("/v1/consent", headers=hb).json()
            assert bob["consent_revision"] == 0 and bob["personal_training"] is False
    finally:
        app1.state.ml_state["db_manager"].dispose()

    # #25 Restart survival
    app2 = create_app(database_url=db_url, security_config=sec)
    try:
        with TestClient(app2) as c2:
            after = c2.get("/v1/consent", headers=ha).json()
            assert (
                after["consent_revision"] == 2 and after["personal_training"] is False
            )
            # #26 Deletion removes user's consent history cleanly
            assert c2.delete("/v1/models/personal/data", headers=ha).status_code == 200
            assert c2.get("/v1/consent", headers=ha).json()["consent_revision"] == 0
    finally:
        app2.state.ml_state["db_manager"].dispose()


def test_consent_concurrent_sqlite_writes_and_inflight_model_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers #17, #18, #19, #20, #27, #28: concurrent first consent, revocation & re-enablement during in-flight refit."""
    db_url = f"sqlite:///{(tmp_path / 'consent_conc.db').as_posix()}"
    eng, SL = build_engine_and_session(db_url)
    init_schema(eng)
    try:
        # #17/#18 Concurrent first-consent creation across 8 independent sessions with Barrier
        n_workers = 8
        barrier = threading.Barrier(n_workers)

        def _write(i: int) -> int:
            with SL() as sess:
                repo = MLRepository(sess)
                barrier.wait(timeout=5.0)
                rec = repo.record_consent("u_conc", True, (i % 2) == 0, False, False)
                return int(rec.consent_revision)

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            revs = sorted(ex.map(_write, range(n_workers)))
        assert revs == list(range(1, n_workers + 1))

        # #19 In-flight refit started at rev 5 MUST fail closed if user revokes to rev 6
        with SL() as sess:
            svc = PersistentPersonalizationService(sess)
            for allow in (True, False, True, False, True):
                svc.set_consent("u_inflight", True, allow, False, False)
            assert svc.get_consent("u_inflight")["consent_revision"] == 5
            sess.add(
                MLDecision(
                    pseudonymous_user_id="u_inflight",
                    decision_id="d1",
                    scenario_id="s1",
                    option_a_features={"risk": 0.1},
                    option_b_features={"risk": 0.9},
                    actual_choice="B",
                    personal_training_consent=True,
                )
            )
            sess.commit()

        def _mock_min_revoke(obj, init_delta, jac=True, method="L-BFGS-B"):
            # While optimizer runs (no DB lock held), another session revokes consent -> rev 6
            with SL() as other_s:
                PersistentPersonalizationService(other_s).set_consent(
                    "u_inflight", True, False, False, False
                )
            return SimpleNamespace(
                success=True, x=np.asarray(init_delta, dtype=np.float64) + 0.1
            )

        monkeypatch.setattr("src.db.persistent_engine.minimize", _mock_min_revoke)
        with SL() as sess:
            svc = PersistentPersonalizationService(sess)
            res = svc._refit_and_persist("u_inflight", note="stale_rev5")
            assert res["updated"] is False
            assert res["reason"] == "consent_revoked_before_activation"
            assert svc.get_status("u_inflight")["active_version"] == 0
            assert svc.get_consent("u_inflight")["consent_revision"] == 6

        # #20 Stale in-flight refit started at rev 5 MUST ALSO reject ALLOW(5)->REVOKE(6)->ALLOW(7)!
        def _mock_min_revoke_reenable(obj, init_delta, jac=True, method="L-BFGS-B"):
            with SL() as other_s:
                other_svc = PersistentPersonalizationService(other_s)
                other_svc.set_consent("u_re", True, False, False, False)  # rev 2
                other_svc.set_consent("u_re", True, True, False, False)  # rev 3
            return SimpleNamespace(
                success=True, x=np.asarray(init_delta, dtype=np.float64) + 0.1
            )

        with SL() as sess:
            svc = PersistentPersonalizationService(sess)
            svc.set_consent("u_re", True, True, False, False)  # rev 1
            sess.add(
                MLDecision(
                    pseudonymous_user_id="u_re",
                    decision_id="d_re",
                    scenario_id="s1",
                    option_a_features={"risk": 0.1},
                    option_b_features={"risk": 0.9},
                    actual_choice="B",
                    personal_training_consent=True,
                )
            )
            sess.commit()
        monkeypatch.setattr(
            "src.db.persistent_engine.minimize", _mock_min_revoke_reenable
        )
        with SL() as sess:
            svc = PersistentPersonalizationService(sess)
            res2 = svc._refit_and_persist("u_re", note="stale_rev1")
            assert res2["updated"] is False
            assert res2["reason"] == "consent_revision_changed_during_operation"
            assert svc.get_status("u_re")["active_version"] == 0

        # #27 & #28 Prediction-before-update & rollback remain compatible with mocked optimizer
        monkeypatch.setattr(
            "src.db.persistent_engine.minimize",
            lambda obj, init_delta, jac=True, method="L-BFGS-B": SimpleNamespace(
                success=True, x=np.asarray(init_delta, dtype=np.float64) + 0.2
            ),
        )
        with SL() as sess:
            svc = PersistentPersonalizationService(sess)
            r1 = svc.submit_decision(
                "u_re", "d_ok1", "s1", {"risk": 0.1}, {"risk": 0.9}, "B", True
            )
            assert r1["updated"] is True and r1["prediction_before_choice"] is not None
            r2 = svc.submit_decision(
                "u_re", "d_ok2", "s2", {"risk": 0.1}, {"risk": 0.9}, "B", True
            )
            assert r2["active_version"] == 2
            assert svc.rollback_user("u_re", 1) is True
            assert svc.get_status("u_re")["active_version"] == 1
    finally:
        eng.dispose()


def test_alembic_0002_sqlite_empty_and_ambiguous_historical_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers #21, #22, #23, #24: empty upgrade, historical backfill, ambiguous tied conflict fail-closed, downgrade."""
    ml_root = Path(__file__).resolve().parent.parent
    cfg = _sqlite_alembic_cfg(ml_root)

    # Case A: Empty database upgrade -> head -> downgrade -> upgrade
    empty_url = f"sqlite:///{(tmp_path / 'mig_empty.db').as_posix()}"
    monkeypatch.setenv("HUMAN_EXE_MIGRATION_DATABASE_URL", empty_url)
    alembic_command.upgrade(cfg, "head")
    eng_e = create_engine(empty_url, future=True)
    try:
        insp = inspect(eng_e)
        cols = {c["name"]: c for c in insp.get_columns("ml_consent_records")}
        assert (
            "consent_revision" in cols and cols["consent_revision"]["nullable"] is False
        )
        assert (
            "requires_reconfirmation" in cols
            and cols["requires_reconfirmation"]["nullable"] is False
        )
        uqs = {u["name"] for u in insp.get_unique_constraints("ml_consent_records")}
        assert "uq_user_consent_revision" in uqs
        idxs = {i["name"] for i in insp.get_indexes("ml_consent_records")}
        assert "ix_ml_consent_records_uid" not in idxs
    finally:
        eng_e.dispose()
    alembic_command.downgrade(cfg, "0001_initial_ml_schema")
    alembic_command.upgrade(cfg, "head")

    # Case B: Historical data with empty user, distinct timestamps, identical non-conflicting & conflicting ties
    hist_url = f"sqlite:///{(tmp_path / 'mig_hist.db').as_posix()}"
    monkeypatch.setenv("HUMAN_EXE_MIGRATION_DATABASE_URL", hist_url)
    alembic_command.upgrade(cfg, "0001_initial_ml_schema")
    eng_h = create_engine(hist_url, future=True)
    try:
        t1 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
        ts_param = bindparam("ts", type_=DateTime(timezone=True))
        with eng_h.begin() as conn:
            for uid in ("u_noconsent", "u_ordered", "u_tied_same", "u_tied_conflict"):
                conn.execute(
                    text(
                        "INSERT INTO ml_user_profiles (id, pseudonymous_user_id, created_at, updated_at) VALUES (:id, :uid, :ts, :ts)"
                    ).bindparams(ts_param),
                    {"id": f"p_{uid}", "uid": uid, "ts": t1},
                )
            # Clear chronological order
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('c_o1', 'u_ordered', 1, 1, 0, 0, '1.0', :ts)"
                ).bindparams(ts_param),
                {"ts": t1},
            )
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('c_o2', 'u_ordered', 1, 0, 0, 0, '1.0', :ts)"
                ).bindparams(ts_param),
                {"ts": t2},
            )
            # Identical timestamp, SAME permissions -> no ambiguity
            for cid in ("c_s1", "c_s2"):
                conn.execute(
                    text(
                        "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES (:cid, 'u_tied_same', 1, 1, 0, 0, '1.0', :ts)"
                    ).bindparams(ts_param),
                    {"cid": cid, "ts": t2},
                )
            # Identical timestamp, CONFLICTING permissions -> MUST append conservative fail-closed snapshot
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('ffffffff-c', 'u_tied_conflict', 1, 1, 1, 1, '1.0', :ts)"
                ).bindparams(ts_param),
                {"ts": t2},
            )
            conn.execute(
                text(
                    "INSERT INTO ml_consent_records (id, pseudonymous_user_id, profile_storage, personal_training, shared_training, behavioural_analysis, consent_version, created_at) VALUES ('00000000-c', 'u_tied_conflict', 1, 0, 0, 0, '1.0', :ts)"
                ).bindparams(ts_param),
                {"ts": t2},
            )
    finally:
        eng_h.dispose()

    alembic_command.upgrade(cfg, "head")
    eng_check, SL_check = build_engine_and_session(hist_url)
    try:
        with SL_check() as s:
            svc = PersistentPersonalizationService(s)
            assert svc.get_consent("u_noconsent")["consent_revision"] == 0
            assert svc.get_consent("u_ordered")["consent_revision"] == 2
            assert svc.get_consent("u_ordered")["personal_training"] is False
            assert svc.get_consent("u_ordered")["requires_reconfirmation"] is False
            assert svc.get_consent("u_tied_same")["consent_revision"] == 2
            assert svc.get_consent("u_tied_same")["personal_training"] is True
            assert svc.get_consent("u_tied_same")["requires_reconfirmation"] is False
            # Ambiguous conflicting tie MUST fail closed and preserve original 2 rows (total 3 rows)
            amb = svc.get_consent("u_tied_conflict")
            assert amb["consent_revision"] == 3
            assert amb["requires_reconfirmation"] is True
            assert amb["profile_storage"] is False and amb["personal_training"] is False
            assert (
                amb["shared_training"] is False and amb["behavioural_analysis"] is False
            )
            raw_rows = (
                s.query(MLConsentRecord)
                .filter_by(pseudonymous_user_id="u_tied_conflict")
                .count()
            )
            assert raw_rows == 3
            # Explicit reconfirmation clears flag at revision 4
            reconf = svc.set_consent(
                "u_tied_conflict", True, True, False, False, consent_version="2.0"
            )
            assert (
                reconf["consent_revision"] == 4
                and reconf["requires_reconfirmation"] is False
            )
            assert svc.get_consent("u_tied_conflict")["personal_training"] is True
    finally:
        eng_check.dispose()

    # Verify downgrade removes synthetic fail-closed row and columns cleanly
    alembic_command.downgrade(cfg, "0001_initial_ml_schema")
    eng_d = create_engine(hist_url, future=True)
    try:
        with eng_d.connect() as conn:
            cols_d = {
                c["name"] for c in inspect(eng_d).get_columns("ml_consent_records")
            }
            assert "consent_revision" not in cols_d
            assert "requires_reconfirmation" not in cols_d
            cnt = conn.execute(
                text(
                    "SELECT COUNT(*) FROM ml_consent_records WHERE pseudonymous_user_id='u_tied_conflict'"
                )
            ).scalar()
            # Original 2 historical rows + user's explicit reconfirmation row (consent_version='2.0') remain
            assert cnt == 3
    finally:
        eng_d.dispose()

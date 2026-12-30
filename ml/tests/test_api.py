"""FastAPI TestClient tests covering health, models, validation errors, and response schemas."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_health_and_models_endpoints():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert "personalized_model_status" in body

        rm = client.get("/v1/models")
        assert rm.status_code == 200
        ids = {m["id"] for m in rm.json()["models"]}
        assert "risk-choice-aggregate-v1" in ids
        assert "personalized-choice-v1" in ids


def test_risk_choice_endpoint_validation_errors():
    with TestClient(app) as client:
        # Invalid probability sum
        bad_payload = {
            "gamble_a": [
                {"probability": 0.7, "payoff": 10},
                {"probability": 0.7, "payoff": 0},
            ],
            "gamble_b": [{"probability": 1.0, "payoff": 5}],
        }
        r = client.post("/v1/predict/risk-choice", json=bad_payload)
        assert r.status_code == 422

        # Empty distribution
        empty_payload = {
            "gamble_a": [],
            "gamble_b": [{"probability": 1.0, "payoff": 5}],
        }
        r2 = client.post("/v1/predict/risk-choice", json=empty_payload)
        assert r2.status_code == 422

        # Unknown extra field forbidden
        extra_payload = {
            "gamble_a": [{"probability": 1.0, "payoff": 10}],
            "gamble_b": [{"probability": 1.0, "payoff": 5}],
            "unexpected_field": 123,
        }
        r3 = client.post("/v1/predict/risk-choice", json=extra_payload)
        assert r3.status_code == 422


def test_personalized_and_personality_endpoints(tmp_path):
    from api.main import create_app
    from src.db.session import init_schema
    from src.profiling.personality_scoring import BIG_FIVE_DOMAINS
    from src.profiling.personality_scoring_v2 import load_verified_ipip50_spec

    db_url = f"sqlite:///{(tmp_path / 'test_api.db').as_posix()}"
    test_app = create_app(database_url=db_url)
    init_schema(test_app.state.ml_state["db_manager"].engine)

    with TestClient(test_app) as client:
        p_req = {
            "pseudonymous_user_id": "test_user_api",
            "option_a_features": {"risk": 0.2, "financial_security": 0.8},
            "option_b_features": {"risk": 0.8, "financial_security": 0.2},
            "stated_questionnaire_prior": {"risk": 1.0},
        }
        rp = client.post(
            "/v1/predict/personalized-choice",
            headers={"X-Authenticated-User-Id": "test_user_api"},
            json=p_req,
        )
        assert rp.status_code == 200
        body = rp.json()
        assert 0.0 <= body["score_choose_b"] <= 1.0
        assert body["status"] == "AWAITING_CONSENTED_USER_DATA"

        # Verified IPIP-50 scoring check with all 50 valid item identifiers
        spec = load_verified_ipip50_spec()
        pers_req = {
            "responses": {
                it.item_id: ((idx % 5) + 1) for idx, it in enumerate(spec.items)
            }
        }
        r_pers = client.post("/v1/profile/personality", json=pers_req)
        assert r_pers.status_code == 200
        p_body = r_pers.json()
        assert p_body["scale_id"] == "ipip_big5_50_goldberg_1992"
        assert p_body["scale_version"] == "1.0.0"
        assert p_body["verification_status"] == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"
        assert (
            p_body["score_type"] == "normalized_scale_score_NOT_population_percentile"
        )
        assert set(p_body["domains"].keys()) == set(BIG_FIVE_DOMAINS)
        for dom_name in BIG_FIVE_DOMAINS:
            dom = p_body["domains"][dom_name]
            assert dom["status"] == "SCORED"
            assert dom["answered_count"] == 10
            assert dom["missing_count"] == 0
            assert dom["expected_count"] == 10
            assert 0.0 <= dom["normalized_0_100"] <= 100.0
            assert 1.0 <= dom["raw_mean"] <= 5.0

        models = client.get("/v1/models").json()["models"]
        p_entry = next(m for m in models if m["id"] == "personality-scoring-ipip-50")
        assert p_entry["loaded"] is True
        assert p_entry["verification_status"] == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"
        assert "items" not in p_entry


def test_personality_endpoint_unavailable_config_returns_503(tmp_path):
    from api.main import create_app

    missing_cfg = tmp_path / "does_not_exist_ipip.json"
    degraded_app = create_app(database_url="", ipip_config_path=str(missing_cfg))
    with TestClient(degraded_app) as client:
        assert client.get("/health").status_code == 200
        models = client.get("/v1/models").json()["models"]
        p_entry = next(m for m in models if m["id"] == "personality-scoring-ipip-50")
        assert p_entry["loaded"] is False
        assert p_entry["verification_status"] == "UNAVAILABLE_INVALID_CONFIG"
        assert (
            client.post(
                "/v1/profile/personality", json={"responses": {"E1": 3}}
            ).status_code
            == 503
        )


def test_risk_choice_valid_prediction_when_model_present():
    with TestClient(app) as client:
        h = client.get("/health").json()
        if not h["risk_choice_model_loaded"]:
            return
        payload = {
            "gamble_a": [
                {"probability": 0.5, "payoff": 100.0},
                {"probability": 0.5, "payoff": 0.0},
            ],
            "gamble_b": [{"probability": 1.0, "payoff": 40.0}],
            "context": {
                "Feedback": 0,
                "Amb": 0,
                "Block": 1,
                "LotNumB": 1,
                "LotShapeB": "0",
                "Corr": 0.0,
            },
        }
        r = client.post("/v1/predict/risk-choice", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["predicted_b_rate"] <= 1.0
        assert 0.0 <= body["predicted_a_rate"] <= 1.0
        assert body["prediction_scope"] == "aggregate_risky_choice_rate_prediction"

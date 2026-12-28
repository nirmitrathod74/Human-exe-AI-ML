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
            "gamble_a": [{"probability": 0.7, "payoff": 10}, {"probability": 0.7, "payoff": 0}],
            "gamble_b": [{"probability": 1.0, "payoff": 5}],
        }
        r = client.post("/v1/predict/risk-choice", json=bad_payload)
        assert r.status_code == 422

        # Empty distribution
        empty_payload = {"gamble_a": [], "gamble_b": [{"probability": 1.0, "payoff": 5}]}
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


def test_personalized_and_personality_endpoints():
    with TestClient(app) as client:
        p_req = {
            "pseudonymous_user_id": "test_user_api",
            "option_a_features": {"risk": 0.2, "financial_security": 0.8},
            "option_b_features": {"risk": 0.8, "financial_security": 0.2},
            "stated_questionnaire_prior": {"risk": 1.0},
        }
        rp = client.post("/v1/predict/personalized-choice", json=p_req)
        assert rp.status_code == 200
        body = rp.json()
        assert 0.0 <= body["score_choose_b"] <= 1.0
        assert body["status"] == "AWAITING_CONSENTED_USER_DATA"

        pers_req = {"responses": {"E1": 4}}
        r_pers = client.post("/v1/profile/personality", json=pers_req)
        assert r_pers.status_code == 200
        assert r_pers.json()["verification_status"] == "PENDING_OFFICIAL_KEY_VERIFICATION"


def test_risk_choice_valid_prediction_when_model_present():
    with TestClient(app) as client:
        h = client.get("/health").json()
        if not h["risk_choice_model_loaded"]:
            return
        payload = {
            "gamble_a": [{"probability": 0.5, "payoff": 100.0}, {"probability": 0.5, "payoff": 0.0}],
            "gamble_b": [{"probability": 1.0, "payoff": 40.0}],
            "context": {"Feedback": 0, "Amb": 0, "Block": 1, "LotNumB": 1, "LotShapeB": "0", "Corr": 0.0},
        }
        r = client.post("/v1/predict/risk-choice", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["predicted_b_rate"] <= 1.0
        assert 0.0 <= body["predicted_a_rate"] <= 1.0
        assert body["prediction_scope"] == "aggregate_risky_choice_rate_prediction"

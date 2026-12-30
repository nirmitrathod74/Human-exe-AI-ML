"""Integration & mathematical tests for ML BUG FIX 03: verified IPIP-50 API integration.

Strictly non-training tests (zero ML model training/retraining).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, create_app
from src.profiling.personality_scoring import BIG_FIVE_DOMAINS
from src.profiling.personality_scoring_v2 import (
    load_verified_ipip50_spec,
    score_questionnaire_v2,
)


def test_1_and_2_exactly_50_unique_items_and_5_dimensions():
    spec = load_verified_ipip50_spec()
    assert len(spec.items) == 50
    assert len({it.item_id for it in spec.items}) == 50
    domains_found = {it.domain for it in spec.items}
    assert domains_found == set(BIG_FIVE_DOMAINS)
    assert len(domains_found) == 5
    for d in BIG_FIVE_DOMAINS:
        assert sum(1 for it in spec.items if it.domain == d) == 10
    assert spec.verification_status == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"


def test_3_and_4_positive_and_reverse_scoring():
    spec = load_verified_ipip50_spec()
    # Extraversion has 5 + keyed (E1, E3, E5, E7, E9) and 5 - keyed (E2, E4, E6, E8, E10)
    # Give 4 to all positive items (score=4) and 2 to all negative items (score=6-2=4) -> mean=4, norm=75
    responses = {it.item_id: (2 if it.reverse_keyed else 4) for it in spec.items}
    res = score_questionnaire_v2(responses, spec, strict_item_ids=True)
    for d in BIG_FIVE_DOMAINS:
        dom = res["domains"][d]
        assert dom["status"] == "SCORED"
        assert math.isclose(dom["raw_mean"], 4.0, abs_tol=1e-6)
        assert math.isclose(dom["raw_sum"], 40.0, abs_tol=1e-6)
        assert math.isclose(dom["normalized_0_100"], 75.0, abs_tol=1e-6)


def test_5_neutral_responses_produce_50():
    spec = load_verified_ipip50_spec()
    res = score_questionnaire_v2(
        {it.item_id: 3 for it in spec.items}, spec, strict_item_ids=True
    )
    for d in BIG_FIVE_DOMAINS:
        assert math.isclose(res["domains"][d]["raw_mean"], 3.0, abs_tol=1e-6)
        assert math.isclose(res["domains"][d]["normalized_0_100"], 50.0, abs_tol=1e-6)


def test_6_maximum_keyed_responses_produce_100():
    spec = load_verified_ipip50_spec()
    resp = {it.item_id: (1 if it.reverse_keyed else 5) for it in spec.items}
    res = score_questionnaire_v2(resp, spec, strict_item_ids=True)
    for d in BIG_FIVE_DOMAINS:
        assert math.isclose(res["domains"][d]["raw_mean"], 5.0, abs_tol=1e-6)
        assert math.isclose(res["domains"][d]["normalized_0_100"], 100.0, abs_tol=1e-6)


def test_7_minimum_keyed_responses_produce_0():
    spec = load_verified_ipip50_spec()
    resp = {it.item_id: (5 if it.reverse_keyed else 1) for it in spec.items}
    res = score_questionnaire_v2(resp, spec, strict_item_ids=True)
    for d in BIG_FIVE_DOMAINS:
        assert math.isclose(res["domains"][d]["raw_mean"], 1.0, abs_tol=1e-6)
        assert math.isclose(res["domains"][d]["normalized_0_100"], 0.0, abs_tol=1e-6)


def test_8_missing_response_handling_never_treats_missing_as_zero():
    spec = load_verified_ipip50_spec()
    # 8/10 answered for extraversion (meets 0.8 threshold) -> missing_count=2, mean computed over 8 ONLY
    resp = {
        it.item_id: (1 if it.reverse_keyed else 5)
        for it in spec.items
        if it.item_id not in ("E1", "E2")
    }
    # 7/10 answered for agreeableness (below 0.8 threshold) -> INSUFFICIENT_RESPONSES
    for drop_id in ("A1", "A2", "A3"):
        resp.pop(drop_id)

    res = score_questionnaire_v2(resp, spec, strict_item_ids=True)
    ext = res["domains"]["extraversion"]
    assert ext["status"] == "SCORED"
    assert ext["answered_count"] == 8
    assert ext["missing_count"] == 2
    assert ext["expected_count"] == 10
    assert math.isclose(ext["raw_mean"], 5.0, abs_tol=1e-6)
    assert math.isclose(ext["raw_sum"], 40.0, abs_tol=1e-6)
    assert math.isclose(ext["normalized_0_100"], 100.0, abs_tol=1e-6)

    agr = res["domains"]["agreeableness"]
    assert agr["status"] == "INSUFFICIENT_RESPONSES"
    assert agr["answered_count"] == 7
    assert agr["missing_count"] == 3
    assert agr["normalized_0_100"] is None


def test_9_invalid_response_rejection():
    spec = load_verified_ipip50_spec()
    base = {it.item_id: 3 for it in spec.items}
    for bad_val in (0, 6, -1, 5.5, True, float("nan"), float("inf")):
        bad = dict(base)
        bad["E1"] = bad_val
        with pytest.raises(ValueError):
            score_questionnaire_v2(bad, spec, strict_item_ids=True)


def test_10_duplicate_item_rejection_in_config(tmp_path: Path):
    raw = json.loads(
        Path("configs/ipip_50_verified_key.json").read_text(encoding="utf-8")
    )
    raw["items"][1]["item_id"] = raw["items"][0]["item_id"]  # Introduce duplicate E1
    bad_cfg = tmp_path / "dup_ipip.json"
    bad_cfg.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate item_id"):
        load_verified_ipip50_spec(bad_cfg)

    # API must start cleanly with personality scoring disabled (503), NOT crash unrelated routes!
    broken_app = create_app(database_url="", ipip_config_path=str(bad_cfg))
    with TestClient(broken_app) as client:
        assert client.get("/health").status_code == 200
        models = client.get("/v1/models").json()["models"]
        p_model = next(m for m in models if m["id"] == "personality-scoring-ipip-50")
        assert p_model["loaded"] is False
        assert p_model["verification_status"] == "UNAVAILABLE_INVALID_CONFIG"
        assert (
            client.post(
                "/v1/profile/personality", json={"responses": {"E1": 3}}
            ).status_code
            == 503
        )


def test_11_unknown_item_rejection_via_api():
    with TestClient(app) as client:
        r = client.post(
            "/v1/profile/personality", json={"responses": {"UNKNOWN_99": 3}}
        )
        assert r.status_code == 422


def test_12_and_13_api_loads_verified_config_no_placeholder():
    with TestClient(app) as client:
        models = client.get("/v1/models").json()["models"]
        p_entry = next(m for m in models if m["id"] == "personality-scoring-ipip-50")
        assert p_entry["loaded"] is True
        assert p_entry["scale_id"] == "ipip_big5_50_goldberg_1992"
        assert p_entry["scale_version"] == "1.0.0"
        assert p_entry["verification_status"] == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"
        # Internal scoring keys must NOT be exposed
        assert "items" not in p_entry

        r = client.post("/v1/profile/personality", json={"responses": {"E1": 5}})
        assert r.status_code == 200
        body = r.json()
        assert body["verification_status"] == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"
        assert body["scale_id"] == "ipip_big5_50_goldberg_1992"
        assert "PENDING" not in body["verification_status"]
        assert "items" not in body
        assert "NOT_population_percentile" in body["score_type"]


def test_14_hand_calculated_reference_example():
    load_verified_ipip50_spec()
    # Emotional Stability: 2 positive (ES2, ES4), 8 reverse (ES1, ES3, ES5..ES10)
    # Give all 10 items raw response = 2:
    #   ES2=2, ES4=2 -> sum = 4
    #   8 reverse items -> 6-2 = 4 each -> sum = 32
    #   Total = 36, mean = 3.6, normalized = ((3.6 - 1) / 4) * 100 = 65.0
    es_resp = {f"ES{i}": 2 for i in range(1, 11)}
    with TestClient(app) as client:
        r = client.post("/v1/profile/personality", json={"responses": es_resp})
        assert r.status_code == 200
        es = r.json()["domains"]["emotional_stability"]
        assert es["status"] == "SCORED"
        assert es["answered_count"] == 10
        assert es["missing_count"] == 0
        assert math.isclose(es["raw_sum"], 36.0, abs_tol=1e-6)
        assert math.isclose(es["raw_mean"], 3.6, abs_tol=1e-6)
        assert math.isclose(es["normalized_0_100"], 65.0, abs_tol=1e-6)


def test_15_consistent_scoring_across_app_restarts():
    spec = load_verified_ipip50_spec()
    payload = {
        "responses": {it.item_id: ((idx % 5) + 1) for idx, it in enumerate(spec.items)}
    }
    app_a = create_app(database_url="")
    app_b = create_app(database_url="")
    with TestClient(app_a) as ca, TestClient(app_b) as cb:
        ra = ca.post("/v1/profile/personality", json=payload).json()
        rb = cb.post("/v1/profile/personality", json=payload).json()
    assert ra == rb

"""Phase 3 regression tests covering all manual-audit fixes and new verified components."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from run_phase3 import _solve_slsqp_simplex
from src.db.persistent_engine import PersistentPersonalizationService
from src.db.session import build_engine_and_session, init_schema
from src.profiling.personality_scoring_v2 import (
    load_verified_ipip50_spec,
    score_questionnaire_v2,
)
from src.utils.config import resolve_path
from train_personalized import (
    check_readiness,
    evaluate_global_model,
    train_global_model,
)


def test_ipip50_official_key_loaded_and_mathematically_exact():
    spec = load_verified_ipip50_spec()
    assert spec.verification_status == "VERIFIED_OFFICIAL_IPIP_ORI_ORG"
    assert len(spec.items) == 50
    for dom in (
        "extraversion",
        "agreeableness",
        "conscientiousness",
        "emotional_stability",
        "intellect_imagination",
    ):
        assert sum(1 for it in spec.items if it.domain == dom) == 10

    # All-max true trait: + keyed = 5, - keyed = 1 -> mean = 5.0, normalized = 100.0
    all_max_trait = {it.item_id: (1 if it.reverse_keyed else 5) for it in spec.items}
    res_max = score_questionnaire_v2(all_max_trait, spec, strict_item_ids=True)
    for dom in res_max["domains"].values():
        assert dom["status"] == "SCORED"
        assert math.isclose(dom["raw_mean"], 5.0, abs_tol=1e-6)
        assert math.isclose(dom["normalized_0_100"], 100.0, abs_tol=1e-6)

    # All-min true trait: + keyed = 1, - keyed = 5 -> mean = 1.0, normalized = 0.0
    all_min_trait = {it.item_id: (5 if it.reverse_keyed else 1) for it in spec.items}
    res_min = score_questionnaire_v2(all_min_trait, spec, strict_item_ids=True)
    for dom in res_min["domains"].values():
        assert math.isclose(dom["normalized_0_100"], 0.0, abs_tol=1e-6)

    # All-neutral (3) -> mean = 3.0, normalized = 50.0
    all_mid = {it.item_id: 3 for it in spec.items}
    res_mid = score_questionnaire_v2(all_mid, spec, strict_item_ids=True)
    for dom in res_mid["domains"].values():
        assert math.isclose(dom["normalized_0_100"], 50.0, abs_tol=1e-6)

    # Missing >20% triggers INSUFFICIENT_RESPONSES
    partial = {it.item_id: 4 for it in spec.items if it.domain != "extraversion"}
    res_part = score_questionnaire_v2(partial, spec, strict_item_ids=True)
    assert res_part["domains"]["extraversion"]["status"] == "INSUFFICIENT_RESPONSES"
    assert res_part["domains"]["agreeableness"]["status"] == "SCORED"


@pytest.mark.real_training
def test_train_personalized_rejects_header_only_and_trains_on_non_empty(tmp_path: Path):
    # Header-only CSV MUST NOT be considered ready
    header_csv = tmp_path / "header_only.csv"
    header_csv.write_text(
        "decision_id,pseudonymous_user_id,scenario_id,option_a_features,option_b_features,actual_choice,shared_training_consent,choice_timestamp\n",
        encoding="utf-8",
    )
    r_hdr = check_readiness(header_csv, min_records=2, min_users=1)
    assert r_hdr["data_ready_bool"] is False
    assert r_hdr["validation_stats"]["eligible_records"] == 0

    # Valid non-empty synthetic JSONL fixture (test-only!) MUST actually train non-empty weights
    jsonl = tmp_path / "decisions.jsonl"
    rows = [
        {
            "decision_id": "d1",
            "pseudonymous_user_id": "u1",
            "scenario_id": "s1",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "assistance_shown": False,
            "shared_training_consent": True,
            "personal_training_consent": True,
            "choice_timestamp": "2026-12-01T10:00:00+00:00",
        },
        {
            "decision_id": "d2",
            "pseudonymous_user_id": "u2",
            "scenario_id": "s2",
            "option_a_features": {"risk": 0.9},
            "option_b_features": {"risk": 0.1},
            "actual_choice": "A",
            "assistance_shown": False,
            "shared_training_consent": True,
            "personal_training_consent": True,
            "choice_timestamp": "2026-12-01T11:00:00+00:00",
        },
        # Excluded cases: assisted, skipped, no shared consent, duplicate d1
        {
            "decision_id": "d3",
            "pseudonymous_user_id": "u1",
            "scenario_id": "s3",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "assistance_shown": True,
            "shared_training_consent": True,
            "choice_timestamp": "2026-12-01T12:00:00+00:00",
        },
        {
            "decision_id": "d4",
            "pseudonymous_user_id": "u1",
            "scenario_id": "s4",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "SKIPPED",
            "assistance_shown": False,
            "shared_training_consent": True,
            "choice_timestamp": "2026-12-01T13:00:00+00:00",
        },
        {
            "decision_id": "d5",
            "pseudonymous_user_id": "u3",
            "scenario_id": "s5",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "assistance_shown": False,
            "shared_training_consent": False,
            "choice_timestamp": "2026-12-01T14:00:00+00:00",
        },
        {
            "decision_id": "d1",
            "pseudonymous_user_id": "u1",
            "scenario_id": "s1",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "B",
            "assistance_shown": False,
            "shared_training_consent": True,
            "personal_training_consent": True,
            "choice_timestamp": "2026-12-01T10:05:00+00:00",
        },
        # Third valid record with opposite choice to ensure both A & B classes exist
        {
            "decision_id": "d6",
            "pseudonymous_user_id": "u1",
            "scenario_id": "s6",
            "option_a_features": {"risk": 0.1},
            "option_b_features": {"risk": 0.9},
            "actual_choice": "A",
            "assistance_shown": False,
            "shared_training_consent": True,
            "personal_training_consent": True,
            "choice_timestamp": "2026-12-01T15:00:00+00:00",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    tr_res = train_global_model(
        jsonl, artifact_dir=tmp_path / "art", min_records=2, min_users=2
    )
    assert tr_res["trained"] is True
    assert tr_res["fit_meta"]["eligible_records"] == 3
    assert tr_res["fit_meta"]["unique_users"] == 2
    assert tr_res["validation_stats"]["excluded_assisted"] == 1
    assert tr_res["validation_stats"]["excluded_skipped"] == 1
    assert tr_res["validation_stats"]["excluded_no_shared_consent"] == 1
    assert tr_res["validation_stats"]["dedup_or_superseded"] == 1

    ev_res = evaluate_global_model(jsonl, artifact_dir=tmp_path / "art")
    assert ev_res["evaluated"] is True
    assert 0.0 <= ev_res["brier_score"] <= 1.0


@pytest.mark.real_training
def test_persistent_service_survives_session_restart_and_rollback(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'test_ml.db').as_posix()}"
    eng, SessionLocal = build_engine_and_session(db_url)
    init_schema(eng)

    # Worker / Session 1 writes consent, preferences, decisions
    with SessionLocal() as s1:
        svc1 = PersistentPersonalizationService(s1)
        svc1.repo.record_consent("u_persist", True, True, False, False)
        svc1.repo.save_preferences("u_persist", {"risk": 1.2})
        r1 = svc1.submit_decision(
            "u_persist", "dec1", "sc1", {"risk": 0.1}, {"risk": 0.9}, "B", True
        )
        assert r1["accepted"] is True and r1["active_version"] == 1
        r_dup = svc1.submit_decision(
            "u_persist", "dec1", "sc1", {"risk": 0.1}, {"risk": 0.9}, "B", True
        )
        assert r_dup["duplicate"] is True
        r2 = svc1.submit_decision(
            "u_persist", "dec2", "sc2", {"risk": 0.1}, {"risk": 0.9}, "B", True
        )
        assert r2["active_version"] == 2

    # Fresh engine & session (simulating complete API restart / second worker)
    _eng2, SessionLocal2 = build_engine_and_session(db_url)
    with SessionLocal2() as s2:
        svc2 = PersistentPersonalizationService(s2)
        pred = svc2.predict("u_persist", {"risk": 0.1}, {"risk": 0.9})
        assert pred["active_version"] == 2 and pred["evidence_count"] == 2
        assert pred["score_choose_b"] > 0.5
        assert svc2.rollback_user("u_persist", 1) is True
        pred_after = svc2.predict("u_persist", {"risk": 0.1}, {"risk": 0.9})
        assert pred_after["active_version"] == 1 and pred_after["evidence_count"] == 1
        # Cross-user isolation check
        other = svc2.predict("u_other", {"risk": 0.1}, {"risk": 0.9})
        assert other["active_version"] == 0 and other["evidence_count"] == 0


@pytest.mark.real_training
def test_slsqp_fixed_solver_finds_true_optimum():
    rng = np.random.default_rng(42)
    y = rng.normal(0.5, 0.2, size=1000)
    # Model 0 is almost exact; models 1 & 2 are noisy
    P = np.column_stack(
        [
            y + rng.normal(0, 0.01, 1000),
            y + rng.normal(0, 0.3, 1000),
            y + rng.normal(0, 0.4, 1000),
        ]
    )
    w, ok = _solve_slsqp_simplex(P, y)
    assert ok is True
    assert w[0] > 0.95, f"Expected SLSQP to heavily favor accurate model 0, got {w}"
    assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-6)


def test_scenario_bank_v3_diversity():
    p = resolve_path("data/scenarios/hbd1_scenario_bank_300.json")
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["count"] == 300
    assert data["exact_duplicates"] == 0
    assert data["near_duplicates_ge_0_80"] == 0
    assert data["max_tfidf_cosine_similarity"] < 0.5
    assert data["contains_human_labels"] is False

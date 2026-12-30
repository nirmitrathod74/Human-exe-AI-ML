"""Tests for personalized choice isolation, consent enforcement, cold-start, and corrections."""

from __future__ import annotations

import numpy as np
import pytest

from src.models.adaptive_learning import AdaptiveChoiceEngine
from src.models.personalized_choice import (
    MODEL_STATUS_NO_DATA,
    DecisionObservation,
    PersonalizedChoiceModel,
)
from src.profiling.personality_scoring import (
    PersonalityScaleSpec,
    ScaleKeyItem,
    score_questionnaire,
)


def test_cold_start_and_explicit_labelling():
    model = PersonalizedChoiceModel()
    opt_a = {"financial_security": 0.9, "risk": 0.1}
    opt_b = {"financial_security": 0.3, "risk": 0.9}

    pred_neutral = model.predict("user_001", opt_a, opt_b)
    assert pred_neutral["status"] == MODEL_STATUS_NO_DATA
    assert pred_neutral["evidence_count"] == 0
    assert pred_neutral["score_choose_b"] == 0.5

    model.set_questionnaire_prior("user_001", {"risk": 2.0, "financial_security": -1.0})
    pred_prior = model.predict("user_001", opt_a, opt_b)
    assert "heuristic_preference_score" in pred_prior["output_type"]
    assert pred_prior["score_choose_b"] > 0.5


def test_consent_and_assisted_choice_enforcement():
    model = PersonalizedChoiceModel()
    opt_a = {"financial_security": 0.8}
    opt_b = {"financial_security": 0.2}

    no_consent = DecisionObservation(
        decision_id="d1",
        pseudonymous_user_id="u1",
        option_a_features=opt_a,
        option_b_features=opt_b,
        actual_choice="B",
        personal_training_consent=False,
    )
    assert model.record_and_update(no_consent)["updated"] is False

    assisted = DecisionObservation(
        decision_id="d2",
        pseudonymous_user_id="u1",
        option_a_features=opt_a,
        option_b_features=opt_b,
        actual_choice="B",
        personal_training_consent=True,
        assistance_shown=True,
    )
    assert model.record_and_update(assisted)["updated"] is False

    skipped = DecisionObservation(
        decision_id="d3",
        pseudonymous_user_id="u1",
        option_a_features=opt_a,
        option_b_features=opt_b,
        actual_choice="SKIPPED",
        personal_training_consent=True,
    )
    assert model.record_and_update(skipped)["updated"] is False
    assert model.get_evidence_count("u1") == 0


@pytest.mark.real_training
def test_per_user_isolation_correction_rollback_and_deletion():
    engine = AdaptiveChoiceEngine()
    opt_a = {"risk": 0.1, "independence": 0.2}
    opt_b = {"risk": 0.9, "independence": 0.9}

    # Update user A to strongly prefer B
    for i in range(4):
        obs = DecisionObservation(
            decision_id=f"a_{i}",
            pseudonymous_user_id="user_A",
            option_a_features=opt_a,
            option_b_features=opt_b,
            actual_choice="B",
            personal_training_consent=True,
        )
        engine.predict_then_log_choice(obs)

    # User B must remain completely unaffected
    pred_b = engine.model.predict("user_B", opt_a, opt_b)
    assert pred_b["evidence_count"] == 0
    assert pred_b["score_choose_b"] == 0.5

    # Correction changes version & stays valid
    corr = engine.apply_user_correction(
        decision_id="a_corr",
        pseudonymous_user_id="user_A",
        option_a_features=opt_a,
        option_b_features=opt_b,
        corrected_choice="A",
        personal_training_consent=True,
    )
    assert corr["updated"] is True
    assert corr["model_version"] == 5

    # Rollback to version 2
    assert engine.model.rollback_user("user_A", 2) is True
    assert engine.model.get_evidence_count("user_A") == 2

    # User data deletion hook
    deleted = engine.model.delete_user_data("user_A")
    assert deleted["deleted"] is True
    assert engine.model.get_evidence_count("user_A") == 0


def test_deterministic_personality_scoring_with_reverse_key():
    spec = PersonalityScaleSpec(
        scale_id="test_mini_bf",
        scale_version="1.0",
        verification_status="SYNTHETIC_TEST_ONLY",
        min_value=1,
        max_value=5,
        items=(
            ScaleKeyItem("E1", "extraversion", False),
            ScaleKeyItem("E2", "extraversion", True),
        ),
    )
    # E1=5 (5), E2=1 reversed (5) -> raw_mean=5.0, norm=1.0
    res = score_questionnaire({"E1": 5, "E2": 1}, spec)
    ext = res["domains"]["extraversion"]
    assert ext["status"] == "SCORED"
    assert np.isclose(ext["raw_mean"], 5.0)
    assert np.isclose(ext["normalized_0_1"], 1.0)

"""Adaptive learning orchestration wrapper for prediction-before-update loops."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.models.personalized_choice import DecisionObservation, PersonalizedChoiceModel


class AdaptiveChoiceEngine:
    """Enforces strict prediction-before-update ordering and user correction handling."""

    def __init__(self, model: PersonalizedChoiceModel | None = None):
        self.model = model or PersonalizedChoiceModel()

    def predict_then_log_choice(
        self,
        obs: DecisionObservation,
        allow_assisted: bool = False,
    ) -> dict[str, Any]:
        """Generate prediction using pre-choice state, then optionally update on actual choice."""
        pre_prediction = self.model.predict(
            pseudonymous_user_id=obs.pseudonymous_user_id,
            option_a_features=obs.option_a_features,
            option_b_features=obs.option_b_features,
        )
        update_result = self.model.record_and_update(obs, allow_assisted=allow_assisted)
        return {
            "prediction_before_choice": pre_prediction,
            "update_result": update_result,
        }

    def apply_user_correction(
        self,
        decision_id: str,
        pseudonymous_user_id: str,
        option_a_features: Mapping[str, float | None],
        option_b_features: Mapping[str, float | None],
        corrected_choice: str,
        personal_training_consent: bool,
        correction_weight: float = 1.5,
    ) -> dict[str, Any]:
        """Apply an explicit user correction with slightly higher weight and audit trail."""
        obs = DecisionObservation(
            decision_id=decision_id,
            pseudonymous_user_id=pseudonymous_user_id,
            option_a_features=option_a_features,
            option_b_features=option_b_features,
            actual_choice=corrected_choice,
            personal_training_consent=personal_training_consent,
            assistance_shown=False,
            is_correction=True,
            weight=correction_weight,
        )
        return self.model.record_and_update(obs)

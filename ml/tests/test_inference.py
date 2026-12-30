"""Serialization reload verification and inference bounds tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference.predictor import RiskChoicePredictor
from src.inference.schemas import GambleContext, OutcomePair, RiskChoiceRequest
from src.models.registry import SchemaCompatibilityError
from src.utils.config import resolve_path


def test_saved_model_reload_and_prediction_bounds():
    model_path = resolve_path("artifacts/models/risk_choice_model_v1.joblib")
    if not model_path.exists():
        # Skip only before final training artifact exists
        return
    p1 = RiskChoicePredictor(model_path=model_path)
    p2 = RiskChoicePredictor(model_path=model_path)

    req = RiskChoiceRequest(
        gamble_a=[
            OutcomePair(probability=0.5, payoff=100.0),
            OutcomePair(probability=0.5, payoff=0.0),
        ],
        gamble_b=[OutcomePair(probability=1.0, payoff=40.0)],
        context=GambleContext(
            Feedback=0, Amb=0, Block=1, LotNumB=1, LotShapeB="0", Corr=0.0
        ),
    )
    r1 = p1.predict_request(req)
    r2 = p2.predict_request(req)

    assert 0.0 <= r1["predicted_b_rate"] <= 1.0
    assert 0.0 <= r1["predicted_a_rate"] <= 1.0
    assert abs((r1["predicted_b_rate"] + r1["predicted_a_rate"]) - 1.0) < 1e-5
    assert abs(r1["predicted_b_rate"] - r2["predicted_b_rate"]) < 1e-9

    # Batch consistency (must pass exact model feature columns; extra target/ID columns rejected)
    sample_path = resolve_path("data/sample/choices13k_features_sample.csv")
    if sample_path.exists():
        df = pd.read_csv(sample_path)
        with pytest.raises(SchemaCompatibilityError):
            p1.predict_batch_df(df)
        assert p1.bundle is not None
        x_df = df[p1.bundle["feature_columns"]]
        b1 = p1.predict_batch_df(x_df)
        b2 = p2.predict_batch_df(x_df)
        assert np.allclose(b1, b2, atol=1e-9)
        assert np.all((b1 >= 0.0) & (b1 <= 1.0))

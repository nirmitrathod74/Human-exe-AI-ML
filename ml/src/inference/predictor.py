"""Local predictor loading trusted generated artifacts for aggregate risky choice inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features.feature_pipeline import sanitize_feature_frame
from src.features.risk_features import compute_pair_features
from src.inference.schemas import RiskChoiceRequest
from src.utils.config import resolve_path


class RiskChoicePredictor:
    """Thread-safe inference wrapper around the persisted risk-choice model bundle."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/models/risk_choice_model_v1.joblib",
        metadata_path: str | Path = "artifacts/metadata/model_metadata.json",
    ):
        self.model_path = resolve_path(model_path)
        self.metadata_path = resolve_path(metadata_path)
        self.bundle: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at {self.model_path}. Run `python run_pipeline.py --all` first."
            )
        # Load ONLY trusted locally generated artifacts
        self.bundle = joblib.load(self.model_path)
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def predict_request(self, req: RiskChoiceRequest) -> dict[str, Any]:
        if self.bundle is None:
            raise RuntimeError("Model bundle is not loaded.")

        dist_a = [[o.probability, o.payoff] for o in req.gamble_a]
        dist_b = [[o.probability, o.payoff] for o in req.gamble_b]
        context = req.context.model_dump()

        feats = compute_pair_features(dist_a, dist_b, context=context)
        feature_cols: list[str] = self.bundle["feature_columns"]
        row_df = pd.DataFrame([feats])
        X = sanitize_feature_frame(row_df, feature_cols)

        raw_pred = float(self.bundle["model"].predict(X)[0])
        b_rate = float(np.clip(raw_pred, self.bundle.get("clip_min", 0.0), self.bundle.get("clip_max", 1.0)))

        return {
            "predicted_b_rate": round(b_rate, 6),
            "predicted_a_rate": round(1.0 - b_rate, 6),
            "model_name": str(self.bundle.get("model_name", "unknown")),
            "model_version": str(self.bundle.get("model_version", "1.0.0")),
            "prediction_scope": "aggregate_risky_choice_rate_prediction",
            "key_features": {
                "A_ev": round(float(feats["A_ev"]), 4),
                "B_ev": round(float(feats["B_ev"]), 4),
                "ev_diff": round(float(feats["ev_diff"]), 4),
                "A_std": round(float(feats["A_std"]), 4),
                "B_std": round(float(feats["B_std"]), 4),
                "std_diff": round(float(feats["std_diff"]), 4),
                "p_loss_diff": round(float(feats["p_loss_diff"]), 4),
                "b_fosd_a": float(feats["b_fosd_a"]),
                "a_fosd_b": float(feats["a_fosd_b"]),
            },
            "limitations": (
                "Predicts aggregate proportion choosing Gamble B (Choices13K experimental lotteries). "
                "Not a validated individual career, financial, or life decision prediction."
            ),
        }

    def predict_batch_df(self, X_df: pd.DataFrame) -> np.ndarray:
        """Predict directly on a pre-featurized DataFrame (used for serialization verification)."""
        if self.bundle is None:
            raise RuntimeError("Model bundle is not loaded.")
        X = sanitize_feature_frame(X_df, self.bundle["feature_columns"])
        preds = np.asarray(self.bundle["model"].predict(X), dtype=np.float64)
        return np.clip(preds, self.bundle.get("clip_min", 0.0), self.bundle.get("clip_max", 1.0))

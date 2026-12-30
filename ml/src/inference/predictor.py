"""Hardened risk-choice predictor with integrity checks, strict schema validation & bounded concurrency (Issues 04 & 06)."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from src.features.feature_pipeline import (
    CATEGORICAL_FEATURE_COLS,
    sanitize_feature_frame,
)
from src.features.risk_features import compute_pair_features
from src.inference.schemas import RiskChoiceRequest
from src.models.registry import (
    ArtifactIntegrityError,
    SchemaCompatibilityError,
    _safe_load_bytes_to_model,
    validate_probability_output,
    verify_artifact_file,
)
from src.observability import METRICS, log_event
from src.utils.config import ML_ROOT, resolve_path

T = TypeVar("T")


class InferenceOverloadError(RuntimeError):
    """Raised when bounded inference capacity/queue is saturated or wait times out (HTTP 503 + Retry-After)."""


class InferenceExecutor:
    """Bounded concurrency + bounded waiting queue guard for CPU-bound in-process inference.

    Does NOT spawn a thread/process per request and ensures any abandoned or timed-out
    work continues counting against resource capacity until the native call actually exits.
    """

    def __init__(
        self,
        max_concurrency: int = 4,
        max_queue: int = 32,
        queue_timeout_s: float = 2.0,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        if max_queue < 0:
            raise ValueError("max_queue must be >= 0.")
        if queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be > 0.")
        self.max_concurrency = int(max_concurrency)
        self.max_queue = int(max_queue)
        self.queue_timeout_s = float(queue_timeout_s)
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0
        self._closed = False
        self.rejected_count = 0
        self.timeout_count = 0

    def stats(self) -> dict[str, int | bool]:
        with self._cond:
            return {
                "max_concurrency": self.max_concurrency,
                "max_queue": self.max_queue,
                "active": self._active,
                "waiting": self._waiting,
                "closed": self._closed,
                "rejected_count": self.rejected_count,
                "timeout_count": self.timeout_count,
            }

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def run(self, fn: Callable[[], T]) -> T:
        deadline = time.monotonic() + self.queue_timeout_s
        with self._cond:
            if self._closed:
                raise InferenceOverloadError("Inference service is shutting down.")
            if self._active >= self.max_concurrency:
                if self._waiting >= self.max_queue:
                    self.rejected_count += 1
                    raise InferenceOverloadError(
                        "Inference queue is full; please retry shortly."
                    )
                self._waiting += 1
                try:
                    while self._active >= self.max_concurrency and not self._closed:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            self.timeout_count += 1
                            raise InferenceOverloadError(
                                "Timed out waiting for inference capacity."
                            )
                        self._cond.wait(timeout=remaining)
                    if self._closed:
                        raise InferenceOverloadError(
                            "Inference service is shutting down."
                        )
                finally:
                    self._waiting -= 1
            self._active += 1

        try:
            return fn()
        finally:
            # Slot is released ONLY when the underlying native inference call has truly exited
            with self._cond:
                self._active -= 1
                self._cond.notify()


def _validate_dataframe_columns(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Explicitly reject missing, duplicate, or extra feature columns instead of silent coercion."""
    cols = list(df.columns)
    if len(cols) != len(set(cols)):
        raise SchemaCompatibilityError(
            "Inference DataFrame contains duplicate feature columns."
        )
    expected_set = set(feature_cols)
    actual_set = set(cols)
    missing = expected_set - actual_set
    extra = actual_set - expected_set
    if missing:
        raise SchemaCompatibilityError(
            f"Missing {len(missing)} required inference feature(s): {sorted(missing)[:5]}"
        )
    if extra:
        raise SchemaCompatibilityError(
            f"Unexpected {len(extra)} extra inference feature(s): {sorted(extra)[:5]}"
        )


def _validate_numeric_feature_values(X: pd.DataFrame, feature_cols: list[str]) -> None:
    """Ensure engineered features entering the estimator contain no NaN/Inf from bad inputs."""
    for c in feature_cols:
        if c not in CATEGORICAL_FEATURE_COLS:
            arr = X[c].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise SchemaCompatibilityError(
                    f"Non-finite feature value computed for '{c}'."
                )


class RiskChoicePredictor:
    """Thread-safe inference wrapper verifying artifact integrity BEFORE deserialization."""

    def __init__(
        self,
        model_path: str | Path = "artifacts/models/risk_choice_model_v1.joblib",
        metadata_path: str | Path = "artifacts/metadata/model_metadata.json",
        expected_sha256: str | None = None,
        allowed_roots: tuple[Path, ...] | None = None,
        max_concurrency: int = 4,
        max_queue: int = 32,
        queue_timeout_s: float = 2.0,
    ):
        self.model_path = resolve_path(model_path)
        self.metadata_path = resolve_path(metadata_path)
        self._explicit_sha = expected_sha256
        self._allowed_roots = allowed_roots or (ML_ROOT / "artifacts",)
        self._lock = threading.Lock()
        self.bundle: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}
        self.load_count: int = 0
        self.executor = InferenceExecutor(
            max_concurrency=max_concurrency,
            max_queue=max_queue,
            queue_timeout_s=queue_timeout_s,
        )
        self.load()

    def load(self) -> None:
        with self._lock:
            t0 = time.perf_counter_ns()
            try:
                if not self.model_path.exists():
                    raise FileNotFoundError(
                        f"Trained model artifact not found at {self.model_path}. Run `python run_pipeline.py --all` first."
                    )
                if self.metadata_path.exists():
                    self.metadata = json.loads(
                        self.metadata_path.read_text(encoding="utf-8")
                    )

                trusted_sha = self._explicit_sha or self.metadata.get("model_sha256")
                expected_size = self.metadata.get("model_size_bytes")
                canonical = verify_artifact_file(
                    self.model_path,
                    allowed_roots=self._allowed_roots,
                    expected_sha256=trusted_sha,
                    expected_size_bytes=expected_size,
                )
                bundle = _safe_load_bytes_to_model(canonical, str(trusted_sha))
                if (
                    not isinstance(bundle, dict)
                    or "model" not in bundle
                    or "feature_columns" not in bundle
                ):
                    raise ArtifactIntegrityError(
                        "Loaded risk-choice bundle lacks required 'model'/'feature_columns' keys."
                    )
                if not hasattr(bundle["model"], "predict"):
                    raise ArtifactIntegrityError(
                        "Loaded estimator does not expose a .predict() interface."
                    )
                fcols = bundle["feature_columns"]
                if (
                    not isinstance(fcols, list)
                    or not fcols
                    or len(fcols) != len(set(fcols))
                ):
                    raise SchemaCompatibilityError(
                        "Loaded bundle has invalid or duplicate 'feature_columns'."
                    )
                self.bundle = bundle
                self.load_count += 1
                METRICS.record_ml_load(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, success=True
                )
            except ArtifactIntegrityError:
                METRICS.record_ml_error("integrity")
                METRICS.record_ml_load(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, success=False
                )
                raise
            except SchemaCompatibilityError:
                METRICS.record_ml_error("schema_mismatch")
                METRICS.record_ml_load(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, success=False
                )
                raise
            except Exception:
                METRICS.record_ml_load(
                    (time.perf_counter_ns() - t0) / 1_000_000.0, success=False
                )
                raise

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def release(self) -> None:
        """Close executor queue and release model reference cleanly on shutdown."""
        self.executor.close()
        with self._lock:
            self.bundle = None

    def _validate_and_clip(
        self,
        raw_arr: np.ndarray,
        bundle: dict[str, Any],
        *,
        expected_size: int | None = None,
    ) -> np.ndarray:
        if raw_arr.ndim != 1 or (
            expected_size is not None and raw_arr.size != expected_size
        ):
            METRICS.record_ml_error("invalid_output")
            log_event(
                "ml_invalid_output",
                level="ERROR",
                component="inference",
                model_id=str(bundle.get("model_name", "risk_choice_v1")),
                error_code="INVALID_MODEL_OUTPUT",
                reason="unexpected_output_shape",
            )
            raise RuntimeError("Risk model produced unexpected output shape.")
        if not np.all(np.isfinite(raw_arr)):
            METRICS.record_ml_error("invalid_output")
            log_event(
                "ml_invalid_output",
                level="ERROR",
                component="inference",
                model_id=str(bundle.get("model_name", "risk_choice_v1")),
                error_code="INVALID_MODEL_OUTPUT",
                reason="non_finite_output",
            )
            raise RuntimeError("Risk model produced invalid or non-finite output.")

        clip_min = float(bundle.get("clip_min", 0.0))
        clip_max = float(bundle.get("clip_max", 1.0))
        if np.any((raw_arr < clip_min) | (raw_arr > clip_max)):
            # Track clipping events explicitly — never conceal out-of-range regression outputs silently
            METRICS.record_ml_error("clipped_output")
            log_event(
                "ml_output_clipped",
                level="WARNING",
                component="inference",
                model_id=str(bundle.get("model_name", "risk_choice_v1")),
                model_version=str(bundle.get("model_version", "1.0.0")),
            )
        return validate_probability_output(np.clip(raw_arr, clip_min, clip_max))

    def predict_request(self, req: RiskChoiceRequest) -> dict[str, Any]:
        """Direct single-request inference using one immutable bundle snapshot (no cross-request cache)."""
        t0 = time.perf_counter_ns()
        bundle = self.bundle
        if bundle is None:
            raise RuntimeError("Model bundle is not loaded.")

        dist_a = [[o.probability, o.payoff] for o in req.gamble_a]
        dist_b = [[o.probability, o.payoff] for o in req.gamble_b]
        context = req.context.model_dump()

        feats = compute_pair_features(dist_a, dist_b, context=context)
        feature_cols: list[str] = bundle["feature_columns"]
        row_df = pd.DataFrame([feats])
        _validate_dataframe_columns(row_df, feature_cols)
        X = sanitize_feature_frame(row_df, feature_cols)
        _validate_numeric_feature_values(X, feature_cols)

        raw_out = bundle["model"].predict(X)
        raw_arr = np.asarray(raw_out, dtype=np.float64)
        b_rate = float(self._validate_and_clip(raw_arr, bundle, expected_size=1)[0])
        if not math.isfinite(b_rate):
            raise RuntimeError("Risk model produced non-finite probability.")
        METRICS.record_ml_inference((time.perf_counter_ns() - t0) / 1_000_000.0)

        return {
            "predicted_b_rate": round(b_rate, 6),
            "predicted_a_rate": round(1.0 - b_rate, 6),
            "model_name": str(bundle.get("model_name", "unknown")),
            "model_version": str(bundle.get("model_version", "1.0.0")),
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

    def predict_request_bounded(self, req: RiskChoiceRequest) -> dict[str, Any]:
        """Run single-request inference under bounded concurrency, queue depth, and timeout."""
        return self.executor.run(lambda: self.predict_request(req))

    def predict_batch_df(self, X_df: pd.DataFrame) -> np.ndarray:
        """Predict directly on a pre-featurized DataFrame with strict schema & output validation."""
        bundle = self.bundle
        if bundle is None:
            raise RuntimeError("Model bundle is not loaded.")
        feature_cols: list[str] = bundle["feature_columns"]
        _validate_dataframe_columns(X_df, feature_cols)
        X = sanitize_feature_frame(X_df, feature_cols)
        raw = np.asarray(bundle["model"].predict(X), dtype=np.float64)
        return self._validate_and_clip(raw, bundle, expected_size=len(X_df))

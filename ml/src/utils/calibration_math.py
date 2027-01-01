"""Lightweight shared probability validation & calibration math (Phase 01.4.6).

Strictly pure-NumPy (zero FastAPI, PyTorch, joblib, or training pipeline imports).
Provides a single authoritative source of truth for BOTH training and inference so
Platt logit clipping, numerical stability, invalid-output rejection, and calibrator
structure/consistency checks can never drift apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Historical CPC18 V2 training contract: _prob_to_logit() clips with 1e-12.
DEFAULT_PLATT_EPS = 1e-12
# Tiny IEEE-754 boundary rounding tolerance ONLY (never masks NaN/Inf/real OOB values).
FP_BOUND_TOL = 1e-9
SUPPORTED_CALIBRATION_METHODS: frozenset[str] = frozenset({"none", "platt", "isotonic"})


def validate_probabilities_strict(
    probs: Any,
    *,
    expected_len: int | None = None,
    label: str = "probabilities",
    bound_tol: float = FP_BOUND_TOL,
) -> np.ndarray:
    """Reject booleans, empty arrays, bad dims, NaN/Inf, and OOB probabilities BEFORE clipping."""
    raw = np.asarray(probs)
    if raw.dtype == np.bool_:
        raise ValueError(f"{label} must be numeric, not boolean.")
    if raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{label} must have a real numeric dtype, got {raw.dtype}.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{label} cannot be empty.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(
            f"{label} returned shape {arr.shape}, expected ({expected_len},)."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values (NaN/Inf).")
    if bool((arr < -bound_tol).any() or (arr > 1.0 + bound_tol).any()):
        raise ValueError(f"{label} contains probabilities outside [0, 1].")
    # Fix only tiny IEEE-754 boundary rounding within bound_tol
    return np.where(arr < 0.0, 0.0, np.where(arr > 1.0, 1.0, arr))


def stable_sigmoid(z: Any) -> np.ndarray:
    """Overflow-safe float64 sigmoid: 1/(1+exp(-z)) for z>=0, exp(z)/(1+exp(z)) for z<0."""
    arr = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("sigmoid input contains non-finite values (NaN/Inf).")
    out = np.empty_like(arr, dtype=np.float64)
    pos = arr >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[neg])
    out[neg] = ez / (1.0 + ez)
    return out


def prob_to_logit(
    probs: Any,
    *,
    eps: float = DEFAULT_PLATT_EPS,
    label: str = "probabilities",
) -> np.ndarray:
    """Convert validated probabilities into shape (n, 1) float64 logits.

    Uses `log(p_safe) - log1p(-p_safe)` for full precision near 0 and 1.
    """
    if not (0.0 < float(eps) < 0.5):
        raise ValueError(f"Platt clipping epsilon must be in (0, 0.5), got {eps!r}.")
    p = validate_probabilities_strict(probs, label=label)
    p_safe = np.clip(p, float(eps), 1.0 - float(eps))
    logit = np.log(p_safe) - np.log1p(-p_safe)
    return logit.reshape(-1, 1)


def apply_platt_logit(
    probs: Any,
    *,
    coef: float,
    intercept: float,
    eps: float = DEFAULT_PLATT_EPS,
    label: str = "calibration:platt",
) -> np.ndarray:
    """Apply float64 Platt scaling `sigmoid(coef * logit(p) + intercept)` safely."""
    a = float(coef)
    b = float(intercept)
    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError(
            f"{label} parameters must be finite (coef={a!r}, intercept={b!r})."
        )
    logits = prob_to_logit(probs, eps=eps, label=label)[:, 0]
    cal = stable_sigmoid(a * logits + b)
    return validate_probabilities_strict(cal, expected_len=len(logits), label=label)


def extract_platt_params(calibrator: Any) -> tuple[float, float]:
    """Validate a binary Platt LogisticRegression calibrator and return (coef, intercept)."""
    classes = getattr(calibrator, "classes_", None)
    if classes is None:
        raise ValueError("Platt calibrator is missing classes_ mapping.")
    cls_list = list(classes)
    if cls_list != [0, 1]:
        raise ValueError(
            f"Platt calibrator must have classes_ == [0, 1], got {cls_list!r}."
        )
    n_in = getattr(calibrator, "n_features_in_", None)
    if n_in is not None and int(n_in) != 1:
        raise ValueError(
            f"Platt calibrator must expect exactly 1 feature (logit), got {n_in!r}."
        )
    coef_arr = np.asarray(getattr(calibrator, "coef_", None), dtype=np.float64)
    int_arr = np.asarray(getattr(calibrator, "intercept_", None), dtype=np.float64)
    if coef_arr.shape != (1, 1) or int_arr.shape != (1,):
        raise ValueError(
            f"Platt calibrator parameter shapes invalid: coef={coef_arr.shape}, intercept={int_arr.shape}."
        )
    a = float(coef_arr[0, 0])
    b = float(int_arr[0])
    if not np.isfinite(a) or not np.isfinite(b):
        raise ValueError("Platt calibrator contains non-finite coef or intercept.")
    if a <= 0.0:
        raise ValueError(
            f"Platt calibrator coefficient must be positive to preserve probability monotonicity, got {a!r}."
        )
    return a, b


def validate_calibrator_object(method: str, calibrator: Any) -> None:
    """Validate structure, class orientation, feature count, and finiteness of a calibrator."""
    if method not in SUPPORTED_CALIBRATION_METHODS:
        raise ValueError(f"Unsupported calibration method: {method!r}.")
    if method == "none":
        if calibrator is not None:
            raise ValueError("Calibrator object must be None when method is 'none'.")
        return
    if calibrator is None:
        raise ValueError(f"Calibrator object is required when method is {method!r}.")
    if method == "platt":
        extract_platt_params(calibrator)
        return
    # isotonic
    if not callable(getattr(calibrator, "predict", None)):
        raise TypeError("Isotonic calibrator must expose predict().")
    y_min = getattr(calibrator, "y_min", None)
    y_max = getattr(calibrator, "y_max", None)
    if y_min is not None and float(y_min) < 0.0:
        raise ValueError(f"Isotonic calibrator y_min must be >= 0, got {y_min!r}.")
    if y_max is not None and float(y_max) > 1.0:
        raise ValueError(f"Isotonic calibrator y_max must be <= 1, got {y_max!r}.")


def check_calibrators_consistent(
    method: str,
    primary: Any,
    embedded: Any,
    *,
    tol: float = 1e-12,
) -> None:
    """Ensure sidecar calibrator.joblib and embedded bundle calibrator agree identically."""
    if primary is None or embedded is None:
        return
    validate_calibrator_object(method, primary)
    validate_calibrator_object(method, embedded)
    if method == "platt":
        a1, b1 = extract_platt_params(primary)
        a2, b2 = extract_platt_params(embedded)
        if abs(a1 - a2) > tol or abs(b1 - b2) > tol:
            raise ValueError(
                "Sidecar calibrator parameters disagree with embedded bundle calibrator."
            )
    elif method == "isotonic":
        grid = np.linspace(0.0, 1.0, 21, dtype=np.float64)
        p1 = np.asarray(primary.predict(grid), dtype=np.float64)
        p2 = np.asarray(embedded.predict(grid), dtype=np.float64)
        if not np.allclose(p1, p2, atol=tol, rtol=0.0):
            raise ValueError(
                "Sidecar isotonic calibrator outputs disagree with embedded bundle calibrator."
            )


__all__ = [
    "DEFAULT_PLATT_EPS",
    "FP_BOUND_TOL",
    "SUPPORTED_CALIBRATION_METHODS",
    "apply_platt_logit",
    "check_calibrators_consistent",
    "extract_platt_params",
    "prob_to_logit",
    "stable_sigmoid",
    "validate_calibrator_object",
    "validate_probabilities_strict",
]

"""Feature-space personalized logit-residual model `fit_delta` (antisymmetric under A<->B swap).

Phase 01.5.0.3A extensions:
    - Default clipping epsilon unified to `1e-7`.
    - Pure `delta_objective_and_grad()` supporting isotropic Gaussian prior, group-level
      diagonal prior, per-feature diagonal prior, full SPD precision matrix, and optional
      recency weighting (testable via finite differences WITHOUT executing optimization).
    - Permanent Step 3 fix: `collect_eligible_user_history()` enforces
      H(u, t) = {i : user_i == u and time_i < t} across ALL eligible earlier gamble
      signatures (never silently dropping earlier `train_sigs` trials in Protocol C!),
      while enforcing consent, deletion, skip, supersession, duplicate, future-time,
      current-target, and zero-user-overlap population model isolation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

DEFAULT_CLIP_EPS = 1e-7
DEFAULT_PRIOR_VAR = 0.01
PRIOR_VAR_GRID: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1)
GROUP_VAR_BOUNDS: tuple[float, float] = (0.0001, 0.25)


@dataclass(frozen=True)
class HistoryEvent:
    """Minimal immutable pre-decision history event for H(u, t) eligibility filtering."""

    decision_id: str
    user_id: str
    timestamp_order: float  # Strictly increasing numeric order or epoch timestamp
    gamble_signature: str
    actual_choice: Literal["A", "B", "SKIPPED"]
    personal_training_consent: bool = True
    is_active: bool = True
    deleted: bool = False
    feedback_available: bool = False
    displayed_payoff: float | None = None
    population_prob_b: float | None = None
    reversed_signature: str | None = None


def collect_eligible_user_history_with_audit(
    records: Sequence[HistoryEvent],
    *,
    target_user_id: str,
    target_time: float,
    target_decision_id: str | None = None,
    target_gamble_signature: str | None = None,
    target_reversed_signature: str | None = None,
    exclude_same_signature: bool = False,
    population_model_training_users: set[str] | frozenset[str] = frozenset(),
    require_population_prob: bool = False,
    fail_on_missing_population_prob: bool = False,
) -> tuple[list[HistoryEvent], dict[str, int]]:
    """Return `(eligible_events, rejection_audit)` for H(u, t) = {i : user_i == u, time_i < t}.

    Unlike silent filtering, tracks exact rejection counts by reason AND can fail loudly
    (`fail_on_missing_population_prob=True`) if an otherwise eligible historical event is
    missing its population probability — preventing silent 81.1% evidence loss!
    """
    if not target_user_id or not str(target_user_id).strip():
        raise ValueError("target_user_id must be a non-empty string.")
    if target_user_id in population_model_training_users:
        raise ValueError(
            f"Leakage detected: target_user_id {target_user_id!r} appears in population model training users."
        )

    blocked_sigs: set[str] = set()
    if exclude_same_signature:
        if target_gamble_signature:
            blocked_sigs.add(target_gamble_signature)
        if target_reversed_signature:
            blocked_sigs.add(target_reversed_signature)

    audit: dict[str, int] = {
        "total_scanned": len(records),
        "accepted": 0,
        "eligible_before_prob_check": 0,
        "rejected_other_user": 0,
        "rejected_target_self": 0,
        "rejected_future_or_current_time": 0,
        "rejected_deleted_or_inactive": 0,
        "rejected_no_consent": 0,
        "rejected_skipped": 0,
        "rejected_duplicate_id": 0,
        "rejected_same_signature": 0,
        "rejected_missing_population_prob": 0,
    }
    seen_ids: set[str] = set()
    eligible: list[HistoryEvent] = []
    for rec in records:
        if rec.user_id != target_user_id:
            audit["rejected_other_user"] += 1
            continue
        if target_decision_id is not None and rec.decision_id == target_decision_id:
            audit["rejected_target_self"] += 1
            continue
        if rec.timestamp_order >= target_time:
            audit["rejected_future_or_current_time"] += 1
            continue
        if rec.deleted or not rec.is_active:
            audit["rejected_deleted_or_inactive"] += 1
            continue
        if not rec.personal_training_consent:
            audit["rejected_no_consent"] += 1
            continue
        if rec.actual_choice == "SKIPPED":
            audit["rejected_skipped"] += 1
            continue
        if rec.actual_choice not in ("A", "B"):
            raise ValueError(f"Invalid actual_choice {rec.actual_choice!r}")
        if rec.decision_id in seen_ids:
            audit["rejected_duplicate_id"] += 1
            continue
        if blocked_sigs and (
            rec.gamble_signature in blocked_sigs
            or (rec.reversed_signature and rec.reversed_signature in blocked_sigs)
        ):
            audit["rejected_same_signature"] += 1
            continue
        audit["eligible_before_prob_check"] += 1
        prob_missing = rec.population_prob_b is None or not np.isfinite(
            rec.population_prob_b
        )
        if prob_missing and fail_on_missing_population_prob:
            raise ValueError(
                f"Missing population_prob_b for eligible historical event {rec.decision_id!r} "
                f"(user={target_user_id!r}, time={rec.timestamp_order} < {target_time}). "
                "Generate population probabilities from a user-excluded model before fitting; "
                "never silently discard eligible history or substitute 0.5."
            )
        if require_population_prob and prob_missing:
            audit["rejected_missing_population_prob"] += 1
            continue
        seen_ids.add(rec.decision_id)
        eligible.append(rec)

    eligible.sort(key=lambda r: (r.timestamp_order, r.decision_id))
    audit["accepted"] = len(eligible)
    return eligible, audit


def collect_eligible_user_history(
    records: Sequence[HistoryEvent],
    *,
    target_user_id: str,
    target_time: float,
    target_decision_id: str | None = None,
    target_gamble_signature: str | None = None,
    target_reversed_signature: str | None = None,
    exclude_same_signature: bool = False,
    population_model_training_users: set[str] | frozenset[str] = frozenset(),
    require_population_prob: bool = False,
    fail_on_missing_population_prob: bool = False,
) -> list[HistoryEvent]:
    """Return strictly eligible prior history H(u, t) = {i : user_i == u and time_i < t}.

    Permanent fix for the Phase 01.4.9 Protocol C history-loss bug (where 81.1% of a
    held-out user's earlier `train_sigs` trials were silently dropped because `p_pop` was
    only computed on `val_sigs`). Includes ALL eligible earlier decisions from the same
    user regardless of gamble signature (unless `exclude_same_signature=True` is explicitly
    requested for new-game / onboarding evaluations).
    """
    eligible, _ = collect_eligible_user_history_with_audit(
        records,
        target_user_id=target_user_id,
        target_time=target_time,
        target_decision_id=target_decision_id,
        target_gamble_signature=target_gamble_signature,
        target_reversed_signature=target_reversed_signature,
        exclude_same_signature=exclude_same_signature,
        population_model_training_users=population_model_training_users,
        require_population_prob=require_population_prob,
        fail_on_missing_population_prob=fail_on_missing_population_prob,
    )
    return eligible


def build_diagonal_sigma_inv(
    n_features: int,
    *,
    prior_var: float = DEFAULT_PRIOR_VAR,
    feature_vars: Sequence[float] | None = None,
    group_map: dict[str, Sequence[int]] | None = None,
    group_vars: dict[str, float] | None = None,
    bounds: tuple[float, float] = GROUP_VAR_BOUNDS,
) -> np.ndarray:
    """Build positive diagonal precision vector `diag(Sigma^-1)` with variance bounds."""
    lo, hi = bounds
    if feature_vars is not None:
        v = np.asarray(feature_vars, dtype=np.float64)
        if v.shape != (n_features,) or not np.all(np.isfinite(v)):
            raise ValueError(f"feature_vars must be finite shape ({n_features},).")
        if bool((v < lo).any()) or bool((v > hi).any()):
            raise ValueError(f"feature_vars must lie within bounds [{lo}, {hi}].")
        return 1.0 / v

    vars_vec = np.full(n_features, float(prior_var), dtype=np.float64)
    if group_map is not None or group_vars is not None:
        if not (group_map is not None and group_vars is not None):
            raise ValueError("group_map and group_vars must both be provided.")
        if set(group_map.keys()) != set(group_vars.keys()):
            raise ValueError("group_map and group_vars keys must match.")
        for gname, idxs in group_map.items():
            gv = float(group_vars[gname])
            if not np.isfinite(gv) or gv < lo or gv > hi:
                raise ValueError(
                    f"group var for {gname!r}={gv} outside bounds [{lo}, {hi}]."
                )
            for idx in idxs:
                vars_vec[int(idx)] = gv
    if not np.all(np.isfinite(vars_vec)) or bool((vars_vec <= 0.0).any()):
        raise ValueError("All prior variances must be finite and positive.")
    return 1.0 / vars_vec


def fit_sd_scale(Z_train: np.ndarray, *, min_std: float = 1e-8) -> np.ndarray:
    """Compute column standard deviations on training data ONLY (no mean subtraction)."""
    arr = np.asarray(Z_train, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    stds = arr.std(axis=0)
    return np.where(stds > min_std, stds, 1.0)


def scale_antisymmetric_diff(Z: np.ndarray, train_stds: np.ndarray) -> np.ndarray:
    """Apply SD-only scaling with missing values mapped to 0.0 (preserves Z(B,A) = -Z(A,B))."""
    arr = np.asarray(Z, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr / train_stds


def delta_objective_and_grad(
    delta: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    p_pop: np.ndarray,
    *,
    prior_var: float = DEFAULT_PRIOR_VAR,
    sigma_inv: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    eps: float = DEFAULT_CLIP_EPS,
) -> tuple[float, np.ndarray]:
    """Pure evaluation of weighted regularized logistic residual objective & gradient.

    L(delta) = sum_i w_i * [logaddexp(0, eta_i) - y_i * eta_i] + 0.5 * delta^T Sigma^-1 delta
    eta_i    = logit(clip(p_pop_i, eps, 1 - eps)) + Z_i . delta

    Executes NO optimization — safe for pre-training mathematical verification.
    """
    d = np.asarray(delta, dtype=np.float64)
    z_mat = np.asarray(Z, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(p_pop, dtype=np.float64)

    if z_mat.ndim != 2:
        raise ValueError("Z must be 2-dimensional.")
    n_rows, n_feat = z_mat.shape
    if d.shape != (n_feat,):
        raise ValueError(f"delta shape {d.shape} does not match Z columns ({n_feat},).")
    if yv.shape != (n_rows,) or pv.shape != (n_rows,):
        raise ValueError("y and p_pop must match Z row count.")
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(z_mat)):
        raise ValueError("delta and Z must be finite.")
    if not np.all(np.isfinite(pv)) or bool((pv < 0.0).any()) or bool((pv > 1.0).any()):
        raise ValueError("p_pop must contain finite probabilities in [0, 1].")
    if not np.all(np.isin(yv, [0.0, 1.0])):
        raise ValueError("y must contain binary values in {0, 1}.")

    if sigma_inv is None:
        if prior_var <= 0.0 or not np.isfinite(prior_var):
            raise ValueError(f"prior_var must be finite and > 0, got {prior_var}")
        reg_val = 0.5 * float(d @ d) / float(prior_var)
        reg_grad = d / float(prior_var)
    else:
        sinv = np.asarray(sigma_inv, dtype=np.float64)
        if sinv.ndim == 1:
            if sinv.shape != (n_feat,) or bool((sinv <= 0.0).any()):
                raise ValueError("1D sigma_inv must be positive shape (n_features,).")
            reg_grad = sinv * d
            reg_val = 0.5 * float(d @ reg_grad)
        elif sinv.ndim == 2:
            if sinv.shape != (n_feat, n_feat) or not np.allclose(
                sinv, sinv.T, atol=1e-10
            ):
                raise ValueError(
                    "2D sigma_inv must be symmetric shape (n_features, n_features)."
                )
            reg_grad = sinv @ d
            reg_val = 0.5 * float(d @ reg_grad)
        else:
            raise ValueError("sigma_inv must be 1D diagonal or 2D SPD matrix.")

    if n_rows == 0:
        return reg_val, reg_grad

    if sample_weight is None:
        w = np.ones(n_rows, dtype=np.float64)
    else:
        w = np.asarray(sample_weight, dtype=np.float64)
        if w.shape != (n_rows,) or not np.all(np.isfinite(w)) or bool((w < 0.0).any()):
            raise ValueError(
                "sample_weight must be finite, non-negative, shape (n_rows,)."
            )

    offset = logit(np.clip(pv, float(eps), 1.0 - float(eps)))
    eta = offset + z_mat @ d
    nll = float(np.sum(w * (np.logaddexp(0.0, eta) - yv * eta)))
    grad = z_mat.T @ (w * (expit(eta) - yv)) + reg_grad
    return nll + reg_val, grad


def fit_delta(
    Z: np.ndarray,
    y: np.ndarray,
    p_pop: np.ndarray,
    prior_var: float = DEFAULT_PRIOR_VAR,
    *,
    sigma_inv: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Fit per-user L2-regularized delta correction on STRICTLY PAST decisions only.

    Zero evidence returns exact zero vector (so p_user == p_pop identically).
    """
    z_mat = np.asarray(Z, dtype=np.float64)
    if len(y) == 0:
        return np.zeros(z_mat.shape[1], dtype=np.float64)

    def _loss(d: np.ndarray) -> tuple[float, np.ndarray]:
        return delta_objective_and_grad(
            d,
            z_mat,
            y,
            p_pop,
            prior_var=prior_var,
            sigma_inv=sigma_inv,
            sample_weight=sample_weight,
        )

    res = minimize(
        _loss,
        np.zeros(z_mat.shape[1], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
    )
    return np.asarray(res.x, dtype=np.float64)


def predict_with_delta(
    Z_new: np.ndarray,
    p_pop_new: np.ndarray,
    delta: np.ndarray,
    *,
    eps: float = DEFAULT_CLIP_EPS,
) -> np.ndarray:
    """Predict `expit(logit(p_pop_new) + Z_new @ delta)` cleanly clipped."""
    z_mat = np.asarray(Z_new, dtype=np.float64)
    p_arr = np.asarray(p_pop_new, dtype=np.float64)
    d_arr = np.asarray(delta, dtype=np.float64)
    if (
        not np.all(np.isfinite(p_arr))
        or bool((p_arr < 0.0).any())
        or bool((p_arr > 1.0).any())
    ):
        raise ValueError("p_pop_new must contain finite probabilities in [0, 1].")
    if np.all(d_arr == 0.0):
        return p_arr.copy()
    offset = logit(np.clip(p_arr, float(eps), 1.0 - float(eps)))
    return expit(offset + z_mat @ d_arr)


def next_question_d_optimal(
    Z_candidates: np.ndarray,
    p_probs: np.ndarray,
    Sigma: np.ndarray,
    asked: set[int] | list[int],
) -> int:
    """D-optimal Bayesian active question selector maximizing predictive variance reduction."""
    p = np.asarray(p_probs, dtype=np.float64)
    score = p * (1.0 - p) * np.einsum("ij,jk,ik->i", Z_candidates, Sigma, Z_candidates)
    if asked:
        score[list(asked)] = -np.inf
    return int(np.argmax(score))


def update_sigma_laplace(Sigma: np.ndarray, z: np.ndarray, p: float) -> np.ndarray:
    """Rank-1 Laplace posterior covariance update after observing a single binary choice."""
    r = float(p) * (1.0 - float(p))
    Sz = Sigma @ z
    return Sigma - r * np.outer(Sz, Sz) / (1.0 + r * float(z @ Sz))

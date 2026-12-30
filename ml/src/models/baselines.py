"""Baseline and fractional-response models for aggregate risky choice prediction."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin


class MeanBaselineRegressor(BaseEstimator, RegressorMixin):
    """MODEL 0: Predicts the training-set mean of bRate."""

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=np.float64)
        self.mean_ = float(np.mean(y_arr))
        return self

    def predict(self, X):
        n = len(X)
        return np.full(n, self.mean_, dtype=np.float64)


class EVHeuristicRegressor(BaseEstimator, RegressorMixin):
    """MODEL 1: Expected-value heuristic baseline (predicts 1 if EV_B > EV_A, 0 if <, 0.5 if tie).

    Fits a single temperature-scaled logistic curve over `ev_diff_symlog` OR uses pure
    hard EV choice when temperature=None. Default is pure hard heuristic (no learned params).
    """

    def __init__(self, ev_diff_col: str = "ev_diff", tie_tol: float = 1e-6):
        self.ev_diff_col = ev_diff_col
        self.tie_tol = tie_tol

    def fit(self, X, y):
        self.is_fitted_ = True
        return self

    def predict(self, X):
        if hasattr(X, "__getitem__") and self.ev_diff_col in getattr(X, "columns", []):
            ev_diff = np.asarray(X[self.ev_diff_col], dtype=np.float64)
        else:
            ev_diff = np.asarray(X, dtype=np.float64)[:, 0]
        preds = np.where(
            ev_diff > self.tie_tol, 1.0, np.where(ev_diff < -self.tie_tol, 0.0, 0.5)
        )
        return preds.astype(np.float64)


class FractionalLogisticRegressor(BaseEstimator, RegressorMixin):
    """MODEL 3: L2-regularized fractional logistic response model (quasi-binomial / soft-label log-loss).

    Minimizes:
        -mean(y * log(p) + (1 - y) * log(1 - p)) + 0.5 * l2_alpha * ||w||^2
    where p = sigmoid(X @ w + b). Outputs are naturally bounded in (0, 1).
    """

    def __init__(self, l2_alpha: float = 1e-2, max_iter: int = 500):
        self.l2_alpha = l2_alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
        n_samples, n_features = X_arr.shape

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            z = np.clip(X_arr @ w + b, -30.0, 30.0)
            p = expit(z)
            eps = 1e-12
            p_clip = np.clip(p, eps, 1.0 - eps)
            loss = -np.mean(
                y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)
            )
            loss += 0.5 * self.l2_alpha * float(np.dot(w, w))

            diff = (p - y_arr) / n_samples
            grad_w = X_arr.T @ diff + self.l2_alpha * w
            grad_b = float(np.sum(diff))
            return float(loss), np.append(grad_w, grad_b)

        init_params = np.zeros(n_features + 1, dtype=np.float64)
        # Initialize intercept at log-odds of training mean
        mean_y = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
        init_params[-1] = np.log(mean_y / (1.0 - mean_y))

        res = minimize(
            loss_and_grad,
            init_params,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x[:-1].copy()
        self.intercept_ = float(res.x[-1])
        self.converged_ = bool(res.success)
        self.n_iter_ = int(getattr(res, "nit", 0))
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        z = np.clip(X_arr @ self.coef_ + self.intercept_, -30.0, 30.0)
        return expit(z)
